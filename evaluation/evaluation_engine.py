import pandas as pd
from datasets import Dataset
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.indices import VectorStoreIndex
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.query_engine import (
    BaseQueryEngine,
    RetrieverQueryEngine,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms.base import LlamaIndexLLMWrapper

from evaluation.evaluation_config import (
    CHUNKING_STRATEGY_CONFIGS,
    RERANKER_CONFIGS,
    RERANKER_MODEL_NAME,
)
from evaluation.evaluation_helper_functions import (
    evaluate_without_rate_limit,
    evaluate_with_rate_limit,
    generate_qa_dataset,
    generate_qa_dataset_from_chat_engine,
    get_evaluation_data,
    get_or_build_index,
    save_answers,
    save_results,
)
from evaluation.evaluation_model_loader import load_ragas_models
from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCUMENT_LOADER_VERSION,
    SIMILARITY_TOP_K,
)
from src.engine import build_chat_engine
from src.model_loader import get_embedding_model, initialise_llm


def evaluate_chatbot_baseline() -> None:
    """
    Bewertet den echten Chatbot: dieselbe Chat-Engine wie in main.py,
    inklusive System-Prompt. Einstellungen aus src/config.py.
    """

    print("--- 🚀 Stage 1b: Evaluating the Real Chatbot (with System Prompt) ---")

    # Phase 1: Den Chatbot aufbauen und Fragen beantworten lassen
    llm_to_test: Anthropic = initialise_llm()

    embed_model_to_test: HuggingFaceEmbedding = get_embedding_model()

    questions: list[str]
    ground_truths: list[str]
    questions, ground_truths = get_evaluation_data()

    # Eigener Evaluations-Index (nicht local_storage/), damit Chatbot und
    # Experimente sich nicht gegenseitig die Indizes überschreiben
    index: VectorStoreIndex = get_or_build_index(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        embed_model=embed_model_to_test,
    )

    # Dieselbe Funktion, mit der auch main.py den Chatbot baut
    chat_engine: CondensePlusContextChatEngine = build_chat_engine(
        index,
        llm_to_test,
        similarity_top_k=SIMILARITY_TOP_K,
    )

    qa_dataset: Dataset = generate_qa_dataset_from_chat_engine(
        chat_engine,
        questions,
        ground_truths,
    )

    # Antworten sofort sichern: Bricht die Bewertung ab, sind sie nicht weg
    save_answers(qa_dataset, "chatbot_baseline_evaluation")

    # Phase 2: Der Judge benotet die Antworten
    print("--- Running Ragas evaluation for the chatbot... ---")

    ragas_llm: LlamaIndexLLMWrapper
    ragas_embeddings: HuggingFaceEmbeddings
    ragas_llm, ragas_embeddings = load_ragas_models()

    results_df: pd.DataFrame = evaluate_with_rate_limit(
        qa_dataset,
        ragas_llm,
        ragas_embeddings,
    )

    # Phase 3: Einstellungen notieren und Ergebnisse speichern
    results_df['chunk_size'] = CHUNK_SIZE
    results_df['chunk_overlap'] = CHUNK_OVERLAP
    results_df['retriever_k'] = SIMILARITY_TOP_K
    # Damit Läufe mit altem und neuem Loader unterscheidbar bleiben
    results_df['loader_version'] = DOCUMENT_LOADER_VERSION

    save_results(results_df, "chatbot_baseline_evaluation")

    print("--- ✅ Chatbot Baseline Evaluation Complete ---")


def evaluate_baseline() -> None:
    """Bewertet das RAG-System mit den Einstellungen aus src/config.py."""

    print("--- 🚀 Stage 1: Evaluating Baseline Configuration ---")

    # Phase 1: Das zu testende System aufbauen und Fragen beantworten lassen
    llm_to_test: Anthropic = initialise_llm()

    embed_model_to_test: HuggingFaceEmbedding = get_embedding_model()

    questions: list[str]
    ground_truths: list[str]
    questions, ground_truths = get_evaluation_data()

    index: VectorStoreIndex = get_or_build_index(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        embed_model=embed_model_to_test,
    )

    # Hinweis: Die Query-Engine nutzt nicht den System-Prompt des Chatbots
    query_engine: BaseQueryEngine = index.as_query_engine(
        similarity_top_k=SIMILARITY_TOP_K,
        llm=llm_to_test,
    )

    qa_dataset: Dataset = generate_qa_dataset(
        query_engine,
        questions,
        ground_truths,
    )

    # Phase 2: Der Judge benotet die Antworten
    print("--- Running Ragas evaluation for baseline... ---")

    ragas_llm: LlamaIndexLLMWrapper
    ragas_embeddings: HuggingFaceEmbeddings
    ragas_llm, ragas_embeddings = load_ragas_models()

    # --- Ohne Limit für Anfragen pro Minute (bei 6 Fragen ging das gut) ---
    # results_df: pd.DataFrame = evaluate_without_rate_limit(
    #     qa_dataset,
    #     ragas_llm,
    #     ragas_embeddings,
    # )

    # --- Mit Limit für Anfragen pro Minute (sicherer ab 20 Fragen) ---
    results_df: pd.DataFrame = evaluate_with_rate_limit(
        qa_dataset,
        ragas_llm,
        ragas_embeddings,
    )

    # Phase 3: Chunk-Einstellungen notieren und Ergebnisse speichern
    results_df['chunk_size'] = CHUNK_SIZE
    results_df['chunk_overlap'] = CHUNK_OVERLAP

    save_results(results_df, "baseline_evaluation")

    print("--- ✅ Baseline Evaluation Complete ---")


def evaluate_chunking_strategies() -> None:
    """Bewertet verschiedene Chunk-Größen und Überlappungen."""

    print("\n--- 🚀 Stage 2: Evaluating Chunking Strategies ---")

    # Modelle nur einmal laden, nicht pro Variante (spart Zeit)
    llm_to_test: Anthropic = initialise_llm()

    embed_model_to_test: HuggingFaceEmbedding = get_embedding_model()

    questions: list[str]
    ground_truths: list[str]
    questions, ground_truths = get_evaluation_data()

    ragas_llm: LlamaIndexLLMWrapper
    ragas_embeddings: HuggingFaceEmbeddings
    ragas_llm, ragas_embeddings = load_ragas_models()

    all_results: list[pd.DataFrame] = []

    for config in CHUNKING_STRATEGY_CONFIGS:

        chunk_size, chunk_overlap = config['size'], config['overlap']

        print(f"--- Testing Chunk Config: size={chunk_size}, "
              f"overlap={chunk_overlap} ---")

        # Eigener Index pro Variante; ist er schon gespeichert, wird er geladen
        index: VectorStoreIndex = get_or_build_index(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            embed_model=embed_model_to_test,
        )

        query_engine: BaseQueryEngine = index.as_query_engine(
            similarity_top_k=SIMILARITY_TOP_K,
            llm=llm_to_test,
        )

        qa_dataset: Dataset = generate_qa_dataset(
            query_engine,
            questions,
            ground_truths,
        )

        print("--- Running Ragas evaluation for chunking... ---")

        # --- Ohne Limit für Anfragen pro Minute ---
        # results_df: pd.DataFrame = evaluate_without_rate_limit(
        #     qa_dataset,
        #     ragas_llm,
        #     ragas_embeddings,
        # )

        # --- Mit Limit für Anfragen pro Minute (sicherer) ---
        results_df: pd.DataFrame = evaluate_with_rate_limit(
            qa_dataset,
            ragas_llm,
            ragas_embeddings,
        )

        # Chunk-Werte als Spalten ergänzen, damit man die Varianten
        # in der Tabelle auseinanderhalten kann
        results_df['chunk_size'] = chunk_size
        results_df['chunk_overlap'] = chunk_overlap

        all_results.append(results_df)

    # Ergebnisse aller Varianten untereinander zu einer Tabelle zusammenfügen
    final_df: pd.DataFrame = pd.concat(all_results, ignore_index=True)

    save_results(final_df, "chunking_evaluation")

    print("--- ✅ Chunking Strategy Evaluation Complete ---")


def evaluate_reranker_strategies() -> None:
    """
    Bewertet verschiedene Reranker-Einstellungen auf Basis der
    Chunk-Einstellungen aus src/config.py.
    """

    print("\n--- 🚀 Stage 3: Evaluating Reranker Strategies ---")

    # Modelle nur einmal laden, nicht pro Variante (spart Zeit)
    llm_to_test: Anthropic = initialise_llm()

    embed_model_to_test: HuggingFaceEmbedding = get_embedding_model()

    questions: list[str]
    ground_truths: list[str]
    questions, ground_truths = get_evaluation_data()

    ragas_llm: LlamaIndexLLMWrapper
    ragas_embeddings: HuggingFaceEmbeddings
    ragas_llm, ragas_embeddings = load_ragas_models()

    # Ein Index für alle Varianten: Nur die Suche danach ändert sich
    index: VectorStoreIndex = get_or_build_index(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        embed_model=embed_model_to_test,
    )

    all_results: list[pd.DataFrame] = []

    for config in RERANKER_CONFIGS:

        retriever_k, reranker_n = config['retriever_k'], config['reranker_n']

        # Ohne diese Prüfung hätte der Reranker nichts auszusortieren,
        # und das Ergebnis wäre ein stiller Doppel-Test ohne Reranking.
        # reranker_n = 0 ist erlaubt: Das ist der Kontrolllauf ohne Reranker.
        if reranker_n < 0 or (reranker_n > 0 and retriever_k <= reranker_n):
            raise ValueError(
                f"Ungültige Variante retriever_k={retriever_k}, "
                f"reranker_n={reranker_n}: reranker_n muss 0 (kein Reranker) "
                "oder kleiner als retriever_k sein. Prüfe RERANKER_CONFIGS.",
            )

        print(f"--- Testing Reranker Config: retrieve_k={retriever_k}, "
              f"rerank_n={reranker_n} ---")

        # Stufe 1: Grobe Suche holt viele Kandidaten
        retriever: BaseRetriever = index.as_retriever(
            similarity_top_k=retriever_k,
        )

        # Stufe 2 (nur wenn reranker_n > 0): Der Cross-Encoder sortiert
        # die Kandidaten neu und behält nur die besten reranker_n.
        # trust_remote_code=False: Das Modell darf beim Laden keinen
        # fremden Python-Code ausführen (Standard wäre True).
        node_postprocessors: list[SentenceTransformerRerank] = []
        if reranker_n > 0:
            node_postprocessors.append(
                SentenceTransformerRerank(
                    top_n=reranker_n,
                    model=RERANKER_MODEL_NAME,
                    trust_remote_code=False,
                )
            )
        else:
            print("--- Kontrolllauf: ohne Reranker ---")

        # Engine aus beiden Stufen zusammensetzen. Der Reranker ist ein
        # "node_postprocessor": Er läuft nach der Suche, vor der Antwort.
        query_engine: BaseQueryEngine = RetrieverQueryEngine.from_args(
            retriever=retriever,
            node_postprocessors=node_postprocessors,
            llm=llm_to_test,
        )

        qa_dataset: Dataset = generate_qa_dataset(
            query_engine,
            questions,
            ground_truths,
        )

        print("--- Running Ragas evaluation for reranker... ---")

        # --- Ohne Limit für Anfragen pro Minute ---
        # results_df: pd.DataFrame = evaluate_without_rate_limit(
        #     qa_dataset,
        #     ragas_llm,
        #     ragas_embeddings,
        # )

        # --- Mit Limit für Anfragen pro Minute (sicherer) ---
        results_df: pd.DataFrame = evaluate_with_rate_limit(
            qa_dataset,
            ragas_llm,
            ragas_embeddings,
        )

        # Alle Einstellungen als Spalten ergänzen, damit man die Varianten
        # in der Tabelle auseinanderhalten kann
        results_df['chunk_size'] = CHUNK_SIZE
        results_df['chunk_overlap'] = CHUNK_OVERLAP
        results_df['retriever_k'] = retriever_k
        results_df['reranker_n'] = reranker_n

        all_results.append(results_df)

    # Ergebnisse aller Varianten untereinander zu einer Tabelle zusammenfügen
    final_df: pd.DataFrame = pd.concat(all_results, ignore_index=True)

    save_results(final_df, "reranker_evaluation")

    print("--- ✅ Reranker Strategy Evaluation Complete ---")
