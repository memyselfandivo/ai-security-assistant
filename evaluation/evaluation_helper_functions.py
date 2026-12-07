import ast
import io
import time
import tokenize
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset
from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.chat_engine.types import AgentChatResponse
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.query_engine import BaseQueryEngine
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from ragas import evaluate
from ragas.dataset_schema import EvaluationResult
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.executor import Executor
from ragas.llms.base import LlamaIndexLLMWrapper
from ragas.metrics.base import Metric

from evaluation.evaluation_config import (
    EVALUATION_MAX_RETRIES,
    EVALUATION_METRICS,
    EVALUATION_RESULTS_PATH,
    EXPERIMENTAL_VECTOR_STORES_PATH,
    SLEEP_PER_EVALUATION,
    SLEEP_PER_QUESTION,
)
from evaluation.evaluation_questions import EVALUATION_DATA

# Nur diese Spalten gehen an Ragas. Zusätzliche Spalten (z. B. die
# Antwortzeit) bleiben in unseren Dateien, stören aber Ragas nicht.
RAGAS_INPUT_COLUMNS: tuple[str, ...] = ("question", "answer", "contexts", "ground_truth")
from src.config import INDEX_NAME_SUFFIX
from src.document_loader import load_documents
from src.index_fingerprint import (
    compute_fingerprint,
    fingerprint_matches,
    index_settings,
    save_fingerprint,
)


def get_evaluation_data() -> tuple[list[str], list[str]]:
    """Teilt EVALUATION_DATA in Fragen und Musterantworten auf."""

    # Ohne Fragen würde erst Ragas mit einer unklaren Meldung abbrechen
    if not EVALUATION_DATA:
        raise ValueError(
            "EVALUATION_DATA ist leer. Trage mindestens eine Frage in "
            "evaluation/evaluation_questions.py ein.",
        )

    return [item["question"] for item in EVALUATION_DATA], [
        item["ground_truth"] for item in EVALUATION_DATA
    ]


def get_or_build_index(
    chunk_size: int, chunk_overlap: int, embed_model: HuggingFaceEmbedding
) -> VectorStoreIndex:
    """
    Lädt den Vector Store für dieses Experiment, falls vorhanden und
    aktuell; sonst wird er erstellt und gespeichert.
    """

    # Modellname gehört in den Ordnernamen: Ein Index passt nur zu dem
    # Embedding-Modell, mit dem er gebaut wurde.
    # "ibm-granite/granite-..." -> "granite-..." (nur der Teil nach dem /)
    model_slug: str = embed_model.model_name.split("/")[-1]
    # INDEX_NAME_SUFFIX = Loader-Version (bei Version 1 leer, alte Namen)
    vector_store_id: str = (
        f"vs_{model_slug}_chunk_{chunk_size}_overlap_{chunk_overlap}"
        f"{INDEX_NAME_SUFFIX}"
    )
    specific_vector_store_path: Path = (
        EXPERIMENTAL_VECTOR_STORES_PATH
        / vector_store_id
    )

    # Passt der gespeicherte Index noch zu data/ und den Einstellungen?
    # Sonst würde die Evaluation unbemerkt alte Daten testen.
    settings: dict[str, object] = index_settings(
        embed_model.model_name, chunk_size, chunk_overlap,
    )
    fingerprint: str = compute_fingerprint(settings)
    is_current: bool = (
        specific_vector_store_path.exists()
        and fingerprint_matches(specific_vector_store_path, fingerprint)
    )
    if specific_vector_store_path.exists() and not is_current:
        # Der Neubau unten überschreibt die alten Index-Dateien
        print(f"--- Daten oder Einstellungen geändert: {vector_store_id} wird neu gebaut ---")

    if is_current:
        print(f"--- Loading existing index from: {vector_store_id} ---")
        storage_context: StorageContext = StorageContext.from_defaults(
            persist_dir=str(specific_vector_store_path),
        )
        index: VectorStoreIndex = load_index_from_storage(
            storage_context,
            embed_model=embed_model,
        )
    else:
        print(f"--- Creating new index for: {vector_store_id} ---")
        # Derselbe Loader wie im Chatbot; bricht selbst mit einer klaren
        # Meldung ab, wenn der Ordner fehlt oder leer ist
        documents: list[Document] = load_documents()

        text_splitter: SentenceSplitter = SentenceSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        )

        index: VectorStoreIndex = VectorStoreIndex.from_documents(
            documents, transformations=[text_splitter], embed_model=embed_model,
        )

        index.storage_context.persist(
            persist_dir=str(specific_vector_store_path),
        )
        # Erst nach dem erfolgreichen Speichern: Fingerabdruck dazulegen
        save_fingerprint(specific_vector_store_path, fingerprint, settings)
        print(f"--- Saved new index to: {vector_store_id} ---")
    return index


def generate_qa_dataset(
    query_engine: BaseQueryEngine,
    questions: list[str],
    ground_truths: list[str]
) -> Dataset:
    """
    Stellt der Query-Engine alle Fragen und sammelt Antworten und
    gefundene Textabschnitte in einem HuggingFace-Dataset.
    """

    responses: list[str] = []
    contexts: list[list[str]] = []
    for question_index, question in enumerate(questions):
        print(
            "Fetching context and synthesising response for question "
            f"{question_index + 1}/{len(questions)}: '{question[:30]}...'",
        )
        response_object = query_engine.query(question)
        responses.append(str(response_object))
        contexts.append(
            [node.get_content() for node in response_object.source_nodes],
        )

        # Bei Problemen mit API-Limits hier Pausen einkommentieren:
        #
        # if question_index + 1 < len(questions):
        #     print(
        #         f"Taking a {SLEEP_PER_QUESTION} second breather "
        #         "to keep the API happy 🐢"
        #     )
        #     time.sleep(SLEEP_PER_QUESTION)
        # else:
        #     continue

    response_data: dict[str, list[Any]] = {
        "question": questions,
        "answer": responses,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }

    return Dataset.from_dict(response_data)


def generate_qa_dataset_from_chat_engine(
    chat_engine: CondensePlusContextChatEngine,
    questions: list[str],
    ground_truths: list[str]
) -> Dataset:
    """
    Wie generate_qa_dataset, aber mit der echten Chat-Engine des Chatbots
    (inkl. System-Prompt). Jede Frage wird als neues Gespräch gestellt.
    """

    responses: list[str] = []
    contexts: list[list[str]] = []
    response_seconds: list[float] = []
    for question_index, question in enumerate(questions):
        print(
            "Asking the chatbot question "
            f"{question_index + 1}/{len(questions)}: '{question[:30]}...'",
        )

        # Gedächtnis leeren: Sonst schleppt Frage 5 den Verlauf von
        # Frage 1–4 mit, und die Fragen wären nicht mehr unabhängig
        chat_engine.reset()

        # Bei einem Fehler (Netzwerk, API-Limit) abbrechen und sagen, bei
        # welcher Frage: Ein Lauf mit Lücken wäre nicht vergleichbar
        # Zeitmessung: Suche, Reranker, ggf. HyDE und Antwort zusammen,
        # also die Wartezeit, die ein Nutzer im Chat erlebt.
        # perf_counter() ist eine Stoppuhr, keine Uhrzeit.
        start: float = time.perf_counter()
        try:
            response_object: AgentChatResponse = chat_engine.chat(question)
        except Exception as error:
            raise RuntimeError(
                f"Frage {question_index + 1} ist fehlgeschlagen: {error}"
            ) from error

        response_seconds.append(round(time.perf_counter() - start, 2))
        responses.append(str(response_object))
        question_contexts: list[str] = [
            node.get_content() for node in response_object.source_nodes
        ]

        # Ohne gefundene Chunks sind context_precision/-recall bedeutungslos
        if not question_contexts:
            print(f"⚠️ Frage {question_index + 1}: keine Chunks gefunden")
        contexts.append(question_contexts)

    response_data: dict[str, list[Any]] = {
        "question": questions,
        "answer": responses,
        "contexts": contexts,
        "ground_truth": ground_truths,
        "response_seconds": response_seconds,
    }

    return Dataset.from_dict(response_data)


def evaluate_without_rate_limit(
    qa_dataset: Dataset,
    ragas_llm: LlamaIndexLLMWrapper,
    ragas_embeddings: HuggingFaceEmbeddings,
) -> pd.DataFrame:
    """
    Bewertet das ganze Dataset auf einmal.
    Geeignet für lokale Modelle oder APIs ohne strenge Limits.
    """

    print("--- ⚡ Running evaluation without rate limiting... ---")

    # raise_exceptions=True: Bei einem Fehler abbrechen,
    # statt stillschweigend leere Noten (NaN) einzutragen
    result: EvaluationResult | Executor = evaluate(
        dataset=qa_dataset,
        metrics=EVALUATION_METRICS,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        raise_exceptions=True,
    )

    # Ergebnis in eine pandas-Tabelle umwandeln
    results_df: pd.DataFrame = result.to_pandas()

    print("--- ✅ Evaluation complete! ---")

    return results_df


def evaluate_with_rate_limit(
    qa_dataset: Dataset,
    ragas_llm: LlamaIndexLLMWrapper,
    ragas_embeddings: HuggingFaceEmbeddings,
    metrics: list[Metric] | None = None,
) -> pd.DataFrame:
    """
    Bewertet das Dataset Zeile für Zeile und pausiert dazwischen,
    damit das API-Limit (Anfragen pro Minute) nicht überschritten wird.

    metrics: ohne Angabe die vier Standard-Metriken (EVALUATION_METRICS)
    """

    # None statt Liste als Standardwert: Eine Liste als Standardwert
    # würde in Python von allen Aufrufen geteilt
    metrics_to_use: list[Metric] = EVALUATION_METRICS if metrics is None else metrics

    print("--- 🐢 Running evaluation with rate limiting... ---")
    number_of_questions: int = len(qa_dataset)

    partial_results_list: list[pd.DataFrame] = []
    row: dict[str, Any]
    for i, row in enumerate(qa_dataset):
        print(
            f"Evaluating response for question {i + 1}/{number_of_questions}: "
            f"'{row['question'][:50]}...'"
        )

        # Mini-Dataset mit nur dieser einen Zeile bauen
        single_row_dataset: Dataset = Dataset.from_dict(
            {
                key: [value] for key, value in row.items()
                if key in RAGAS_INPUT_COLUMNS
            }
        )

        # Nur diese eine Zeile bewerten.
        # raise_exceptions=True: Bei einem Fehler abbrechen statt NaN eintragen.
        # Vorher bis zu EVALUATION_MAX_RETRIES neue Versuche, denn Fehler wie
        # "Feld fehlt im JSON des Judges" sind meist Zufall.
        total_attempts: int = EVALUATION_MAX_RETRIES + 1
        for attempt in range(1, total_attempts + 1):
            try:
                result: EvaluationResult | Executor = evaluate(
                    dataset=single_row_dataset,
                    metrics=metrics_to_use,
                    llm=ragas_llm,
                    embeddings=ragas_embeddings,
                    raise_exceptions=True,
                )
                break  # geklappt: Schleife verlassen
            except Exception as error:
                # Letzter Versuch auch fehlgeschlagen: Lauf mit klarer
                # Meldung abbrechen, statt eine Lücke zu speichern
                if attempt == total_attempts:
                    # "Field required" beim Parsen heißt fast immer: Die
                    # Ausgabe des Judges wurde am Token-Limit abgeschnitten
                    hint: str = ""
                    if "Field required" in str(error):
                        hint = (
                            "\nHinweis: Vermutlich wurde die Ausgabe des Judges "
                            "am Token-Limit abgeschnitten. Prüfe "
                            "EVALUATION_LLM_MAX_NEW_TOKENS in evaluation_config.py."
                        )
                    raise RuntimeError(
                        f"Bewertung von Frage {i + 1} ist nach "
                        f"{total_attempts} Versuchen fehlgeschlagen: {error}{hint}"
                    ) from error
                print(
                    f"⚠️ Frage {i + 1}, Versuch {attempt}/{total_attempts} "
                    f"fehlgeschlagen ({type(error).__name__}). "
                    f"Neuer Versuch in {SLEEP_PER_EVALUATION} Sekunden..."
                )
                time.sleep(SLEEP_PER_EVALUATION)

        # Ergebnis als Tabelle sammeln
        partial_results_list.append(result.to_pandas())

        # Pause für das API-Limit, aber nicht nach der letzten Frage
        if i + 1 < number_of_questions:
            print(
                f"Taking a {SLEEP_PER_EVALUATION} second breather "
                "to keep the API happy."
            )
            time.sleep(SLEEP_PER_EVALUATION)

    # Alle Einzel-Tabellen zu einer Tabelle zusammenfügen
    results_df: pd.DataFrame = pd.concat(
        partial_results_list,
        ignore_index=True
    )

    print("--- ✅ Evaluation complete! ---")

    return results_df


def save_answers(qa_dataset: Dataset, filename_prefix: str) -> Path:
    """
    Speichert Fragen, Antworten und gefundene Chunks VOR der Bewertung.
    Bricht die Bewertung ab, sind die (bezahlten) Antworten nicht verloren.
    """

    results_dir: Path = EVALUATION_RESULTS_PATH
    results_dir.mkdir(exist_ok=True, parents=True)
    timestamp: str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    answers_path: Path = (
        results_dir
        / f"{filename_prefix}_answers_{timestamp}.csv"
    )
    answers_df: pd.DataFrame = qa_dataset.to_pandas()
    # to_pandas() macht aus den Chunk-Listen NumPy-Arrays. Deren Text in
    # der CSV hat keine Kommas zwischen den Chunks und wäre beim Einlesen
    # nicht mehr sauber trennbar. list() macht echte Listen daraus.
    answers_df["contexts"] = answers_df["contexts"].apply(list)
    answers_df.to_csv(answers_path, index=False)
    print(f"--- 💾 Answers saved to {answers_path} ---")
    return answers_path


def _parse_contexts(raw: str) -> list[str]:
    """
    Liest die Chunk-Liste aus einer Antwortdatei, in beiden Formaten:
    neu: "['Chunk 1', 'Chunk 2']"     (Python-Liste)
    alt: "['Chunk 1'\n 'Chunk 2']"   (NumPy-Array, ohne Kommas)

    ast.literal_eval allein reicht nicht: Zwei Texte OHNE Komma dazwischen
    klebt Python zu EINEM Text zusammen. Der tokenize-Modul zerlegt den
    Text dagegen wie Python-Code in Bausteine; jeder Text-Baustein (STRING)
    ist genau ein Chunk, egal ob Komma oder Zeilenumbruch dazwischen steht.
    """

    chunks: list[str] = []
    for token in tokenize.generate_tokens(io.StringIO(raw).readline):
        if token.type == tokenize.STRING:
            # literal_eval nur auf EINEN Text-Baustein: führt keinen Code aus
            chunks.append(ast.literal_eval(token.string))
    return chunks


def load_answers(answers_filename: str) -> Dataset:
    """
    Liest eine mit save_answers() gespeicherte Antwortdatei wieder ein.
    So lassen sich schon bezahlte Antworten erneut bewerten, ohne sie
    neu zu erzeugen (z. B. nach einem Abbruch in der Bewertung).
    """

    answers_path: Path = EVALUATION_RESULTS_PATH / answers_filename
    if not answers_path.is_file():
        raise FileNotFoundError(f"Antwortdatei nicht gefunden: {answers_path}")

    answers_df: pd.DataFrame = pd.read_csv(answers_path)

    missing: set[str] = set(RAGAS_INPUT_COLUMNS) - set(answers_df.columns)
    if missing:
        raise ValueError(
            f"{answers_filename} ist keine Antwortdatei, es fehlen: {sorted(missing)}",
        )

    # Die Chunks stehen in der CSV als Text und werden wieder zur Liste
    contexts: list[list[str]] = []
    for row_number, raw in enumerate(answers_df["contexts"], start=1):
        try:
            parsed: list[str] = _parse_contexts(str(raw))
        except (ValueError, SyntaxError, tokenize.TokenError) as error:
            raise ValueError(
                f"{answers_filename}, Frage {row_number}: Chunks nicht lesbar ({error})",
            ) from error
        if not parsed:
            raise ValueError(
                f"{answers_filename}, Frage {row_number}: keine Chunks gefunden",
            )
        contexts.append(parsed)
    answers_df["contexts"] = contexts

    print(f"--- {len(answers_df)} gespeicherte Antworten geladen: {answers_filename} ---")
    return Dataset.from_pandas(answers_df, preserve_index=False)


def save_results(results_df: pd.DataFrame, filename_prefix: str) -> None:
    """Speichert Einzelergebnisse und Zusammenfassung als CSV-Dateien."""

    results_dir: Path = EVALUATION_RESULTS_PATH
    results_dir.mkdir(exist_ok=True, parents=True)
    # Zeitstempel im Dateinamen, damit nichts überschrieben wird
    timestamp: str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    detailed_path: Path = (
        results_dir
        / f"{filename_prefix}_detailed_{timestamp}.csv"
    )
    results_df.to_csv(detailed_path, index=False)
    print(f"--- 💾 Detailed results saved to {detailed_path} ---")

    summary_path: Path = (
        results_dir
        / f"{filename_prefix}_summary_{timestamp}.csv"
    )
    # Nur die Parameter-Spalten nutzen, die es in der Tabelle gibt
    param_cols: list[str] = [
        col
        for col in [
            'chunk_size',
            'chunk_overlap',
            'retriever_k',
            'reranker_n',
            'use_hyde',
            # Bei evaluate_answer_quality: ein Durchschnitt pro Antwortdatei
            'answers_file']
        if col in results_df.columns
    ]

    if param_cols:
        # Durchschnittsnoten pro Parameter-Kombination
        avg_scores: pd.DataFrame = results_df.groupby(param_cols).mean(
            numeric_only=True
        )
        avg_scores.to_csv(summary_path)
        print(f"--- 💾 Summary of average scores saved to {summary_path} ---")
