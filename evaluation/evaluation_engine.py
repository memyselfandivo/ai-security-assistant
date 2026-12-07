import pandas as pd
from datasets import Dataset
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.indices import VectorStoreIndex
from llama_index.core.postprocessor.types import BaseNodePostprocessor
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
    RERANKER_TOP_N,
    SIMILARITY_TOP_K,
)
from src.engine import (
    build_chat_engine,
    build_node_postprocessors,
    validate_reranker_config,
)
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
    # Ohne weitere Angaben: Einstellungen aus src/config.py (inkl. Reranker)
    chat_engine: CondensePlusContextChatEngine = build_chat_engine(
        index,
        llm_to_test,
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
    results_df['reranker_n'] = RERANKER_TOP_N
    # Damit Läufe mit altem und neuem Loader unterscheidbar bleiben
    results_df['loader_version'] = DOCUMENT_LOADER_VERSION

    save_results(results_df, "chatbot_baseline_evaluation")

    print("--- ✅ Chatbot Baseline Evaluation Complete ---")


def evaluate_chatbot_reranker_strategies() -> None:
    """
    Bewertet Reranker-Varianten mit dem echten Chatbot (inkl. System-Prompt).
    Varianten aus RERANKER_CONFIGS, Chunks aus src/config.py.
    """

    print("\n--- 🚀 Stage 3b: Evaluating Reranker Strategies (Real Chatbot) ---")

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

    # Alle Varianten VOR dem ersten bezahlten Aufruf prüfen: Ein Tippfehler
    # in der letzten Variante soll nicht erst nach 20 Minuten auffallen
    for config in RERANKER_CONFIGS:
        validate_reranker_config(config['retriever_k'], config['reranker_n'])

    all_results: list[pd.DataFrame] = []

    try:
        for config in RERANKER_CONFIGS:

            retriever_k, reranker_n = config['retriever_k'], config['reranker_n']

            print(f"--- Testing Chatbot Config: retrieve_k={retriever_k}, "
                  f"rerank_n={reranker_n} ---")

            if reranker_n == 0:
                print("--- Kontrolllauf: ohne Reranker ---")

            # Dieselbe Funktion, mit der auch main.py den Chatbot baut,
            # nur mit den Zahlen dieser Variante
            chat_engine: CondensePlusContextChatEngine = build_chat_engine(
                index,
                llm_to_test,
                retriever_k=retriever_k,
                reranker_n=reranker_n,
            )

            qa_dataset: Dataset = generate_qa_dataset_from_chat_engine(
                chat_engine,
                questions,
                ground_truths,
            )

            # Antworten pro Variante sofort sichern
            save_answers(
                qa_dataset,
                f"chatbot_reranker_k{retriever_k}_n{reranker_n}",
            )

            print("--- Running Ragas evaluation for chatbot reranker... ---")

            results_df: pd.DataFrame = evaluate_with_rate_limit(
                qa_dataset,
                ragas_llm,
                ragas_embeddings,
            )

            # Alle Einstellungen als Spalten ergänzen, damit man die
            # Varianten in der Tabelle auseinanderhalten kann
            results_df['chunk_size'] = CHUNK_SIZE
            results_df['chunk_overlap'] = CHUNK_OVERLAP
            results_df['retriever_k'] = retriever_k
            results_df['reranker_n'] = reranker_n
            results_df['loader_version'] = DOCUMENT_LOADER_VERSION

            all_results.append(results_df)

    except Exception:
        # Bricht eine spätere Variante ab, sollen die schon bezahlten
        # Bewertungen der früheren Varianten nicht verloren gehen.
        # Danach wird der Fehler weitergereicht (raise), damit der
        # Abbruch sichtbar bleibt.
        if all_results:
            print("⚠️ Abbruch: Speichere die bereits fertigen Varianten...")
            save_results(
                pd.concat(all_results, ignore_index=True),
                "chatbot_reranker_evaluation_teilweise",
            )
        raise

    # Ergebnisse aller Varianten untereinander zu einer Tabelle zusammenfügen
    final_df: pd.DataFrame = pd.concat(all_results, ignore_index=True)

    save_results(final_df, "chatbot_reranker_evaluation")

    print("--- ✅ Chatbot Reranker Evaluation Complete ---")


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

    # Hinweis: Die Query-Engine nutzt nicht den System-Prompt des Chatbots,
    # aber dieselbe zweistufige Suche (inkl. Reranker) aus src/config.py
    query_engine: BaseQueryEngine = index.as_query_engine(
        similarity_top_k=SIMILARITY_TOP_K,
        node_postprocessors=build_node_postprocessors(
            SIMILARITY_TOP_K, RERANKER_TOP_N,
        ),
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
    results_df['retriever_k'] = SIMILARITY_TOP_K
    results_df['reranker_n'] = RERANKER_TOP_N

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

        # Dieselbe zweistufige Suche (inkl. Reranker) aus src/config.py
        query_engine: BaseQueryEngine = index.as_query_engine(
            similarity_top_k=SIMILARITY_TOP_K,
            node_postprocessors=build_node_postprocessors(
                SIMILARITY_TOP_K, RERANKER_TOP_N,
            ),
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
        results_df['retriever_k'] = SIMILARITY_TOP_K
        results_df['reranker_n'] = RERANKER_TOP_N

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

        print(f"--- Testing Reranker Config: retrieve_k={retriever_k}, "
              f"rerank_n={reranker_n} ---")

        # Stufe 1: Grobe Suche holt viele Kandidaten
        retriever: BaseRetriever = index.as_retriever(
            similarity_top_k=retriever_k,
        )

        # Stufe 2 (nur wenn reranker_n > 0): Der Cross-Encoder sortiert
        # die Kandidaten neu und behält nur die besten reranker_n.
        # Die Hilfsfunktion prüft die Variante auch gleich.
        if reranker_n == 0:
            print("--- Kontrolllauf: ohne Reranker ---")
        node_postprocessors: list[BaseNodePostprocessor] = (
            build_node_postprocessors(retriever_k, reranker_n)
        )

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
