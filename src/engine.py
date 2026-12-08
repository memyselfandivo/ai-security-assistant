from llama_index.core import (
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.chat_engine.types import AgentChatResponse
from llama_index.core.indices.query.query_transform import HyDEQueryTransform
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.prompts import PromptTemplate
from llama_index.core.retrievers import TransformRetriever
from llama_index.core.schema import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic

from src.config import (
    CHAT_MEMORY_TOKEN_LIMIT,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    HYDE_PROMPT,
    LLM_SYSTEM_PROMPT,
    RERANKER_MODEL_NAME,
    RERANKER_TOP_N,
    SIMILARITY_TOP_K,
    SYSTEM_PROMPT_CONTEXT_PLACEHOLDER,
    USE_HYDE,
    VECTOR_STORE_PATH,
)
from src.document_loader import load_documents
from src.index_fingerprint import (
    compute_fingerprint,
    fingerprint_matches,
    index_settings,
    save_fingerprint,
)
from src.model_loader import (
    get_embedding_model,
    initialise_llm,
)


# --- Schritt 1: Vector Store neu erstellen ---
def _create_new_vector_store(
        embed_model: HuggingFaceEmbedding,
        fingerprint: str,
        settings: dict[str, object],
) -> VectorStoreIndex:
    """Erstellt einen neuen Vector Store aus den Dokumenten, speichert ihn und gibt ihn zurück."""

    print(
        "Creating new vector store from all files in the 'data' directory...",
    )

    # Liest alle Dateien im data-Ordner ein (gemeinsamer Loader für
    # Chatbot und Evaluation; meldet selbst, wenn nichts gefunden wird)
    documents: list[Document] = load_documents()

    # Zerlegt lange Dokumente in kleinere Abschnitte (Chunks)
    text_splitter: SentenceSplitter = SentenceSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    # Herzstück: Chunks mit dem Embedding-Modell in Vektoren umwandeln
    # und im Index ablegen
    index: VectorStoreIndex = VectorStoreIndex.from_documents(
        documents,
        transformations=[text_splitter],
        embed_model=embed_model,
    )

    # Index auf der Festplatte speichern, damit er beim nächsten Start
    # nur geladen statt neu berechnet werden muss
    index.storage_context.persist(persist_dir=VECTOR_STORE_PATH.as_posix())
    # Erst jetzt, wenn alles gespeichert ist: Fingerabdruck dazulegen
    save_fingerprint(VECTOR_STORE_PATH, fingerprint, settings)
    print("Vector store created and saved.")
    return index


# --- Schritt 2: Vector Store laden (oder neu erstellen) ---
def get_vector_store(embed_model: HuggingFaceEmbedding) -> VectorStoreIndex:
    """
    Lädt den Vector Store von der Festplatte, falls vorhanden und aktuell;
    sonst wird ein neuer erstellt.
    """

    # Ordner anlegen, falls er noch nicht existiert
    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)

    # Fingerabdruck der aktuellen Daten und Einstellungen
    settings: dict[str, object] = index_settings(
        embed_model.model_name, CHUNK_SIZE, CHUNK_OVERLAP,
    )
    fingerprint: str = compute_fingerprint(settings)

    # Ordner mit Dateien, aber anderem Fingerabdruck: Daten oder
    # Einstellungen haben sich geändert -> neu bauen statt veraltet laden.
    # Der Neubau überschreibt die alten Index-Dateien im selben Ordner.
    has_files: bool = any(VECTOR_STORE_PATH.iterdir())
    if has_files and not fingerprint_matches(VECTOR_STORE_PATH, fingerprint):
        print("Daten oder Einstellungen haben sich geändert: Index wird neu gebaut...")
        return _create_new_vector_store(embed_model, fingerprint, settings)

    if has_files:
        print("Loading existing vector store from disk...")
        storage_context: StorageContext = StorageContext.from_defaults(
            persist_dir=VECTOR_STORE_PATH.as_posix()
        )
        # Beim Laden muss dasselbe Embedding-Modell übergeben werden,
        # mit dem der Index erstellt wurde
        return load_index_from_storage(
            storage_context,
            embed_model=embed_model,
        )
    else:
        # Ordner ist leer: Index neu aufbauen
        return _create_new_vector_store(embed_model, fingerprint, settings)


# --- Hilfsfunktion: System-Prompt als Vorlage für die Dokumente ---
def _build_context_prompt(system_prompt: str) -> str:
    """
    Macht aus dem System-Prompt eine Vorlage, in die LlamaIndex
    die gefundenen Dokumente einsetzt.
    """

    # Ohne Platzhalter wüsste LlamaIndex nicht, wohin die Dokumente sollen
    if SYSTEM_PROMPT_CONTEXT_PLACEHOLDER not in system_prompt:
        raise ValueError(
            f"Der System-Prompt enthält den Platzhalter "
            f"{SYSTEM_PROMPT_CONTEXT_PLACEHOLDER} nicht.",
        )

    # {context_str} ist der Name, unter dem LlamaIndex die Dokumente einsetzt
    return system_prompt.replace(
        SYSTEM_PROMPT_CONTEXT_PLACEHOLDER,
        "{context_str}",
    )


# --- Hilfsfunktionen: Reranker ---
def validate_reranker_config(retriever_k: int, reranker_n: int) -> None:
    """Bricht mit klarer Meldung ab, wenn eine Reranker-Einstellung ungültig ist."""

    # Ohne diese Prüfung hätte der Reranker nichts auszusortieren,
    # und man würde unbemerkt ohne echtes Reranking arbeiten.
    # reranker_n = 0 ist erlaubt: Das heißt "ohne Reranker".
    if retriever_k < 1 or reranker_n < 0 or (
        reranker_n > 0 and retriever_k <= reranker_n
    ):
        raise ValueError(
            f"Ungültige Einstellung retriever_k={retriever_k}, "
            f"reranker_n={reranker_n}: retriever_k muss mindestens 1 sein, "
            "reranker_n muss 0 (kein Reranker) oder kleiner als retriever_k sein.",
        )


def build_node_postprocessors(
        retriever_k: int,
        reranker_n: int,
) -> list[BaseNodePostprocessor]:
    """
    Baut die Zwischenschritte nach der Suche.
    reranker_n = 0 ergibt eine leere Liste (kein Reranker).
    """

    validate_reranker_config(retriever_k, reranker_n)

    if reranker_n == 0:
        return []

    # Der Cross-Encoder sortiert die Kandidaten neu und behält nur die
    # besten reranker_n.
    # trust_remote_code=False: Das Modell darf beim Laden keinen
    # fremden Python-Code ausführen (Standard wäre True).
    return [
        SentenceTransformerRerank(
            top_n=reranker_n,
            model=RERANKER_MODEL_NAME,
            trust_remote_code=False,
        )
    ]


# --- Schritt 3: RAG-Chat-Engine zusammenbauen ---
def build_chat_engine(
        vector_index: VectorStoreIndex,
        llm: Anthropic,
        retriever_k: int = SIMILARITY_TOP_K,
        reranker_n: int = RERANKER_TOP_N,
        use_hyde: bool = USE_HYDE,
        node_postprocessors: list[BaseNodePostprocessor] | None = None,
) -> CondensePlusContextChatEngine:
    """
    Baut die Chat-Engine aus einem fertigen Index.

    Chatbot, Web-App UND Evaluation nutzen diese Funktion. So testet die
    Evaluation garantiert denselben Bot, den die Nutzer bekommen.
    Ohne Angaben gelten die Einstellungen aus src/config.py.

    node_postprocessors: optional ein schon geladener Reranker (aus
    build_node_postprocessors). Die Web-App baut pro Frage eine frische
    Engine und soll das Reranker-Modell nicht jedes Mal neu laden.
    """

    # Zuerst prüfen und den Reranker laden: Ein Fehler soll vor der
    # ersten Frage auffallen, nicht mitten im Gespräch
    if node_postprocessors is None:
        node_postprocessors = build_node_postprocessors(retriever_k, reranker_n)

    # Stufe 1 der Suche: holt die retriever_k passendsten Chunks
    retriever: BaseRetriever = vector_index.as_retriever(
        similarity_top_k=retriever_k,
    )

    # Optional davor: HyDE. TransformRetriever ist eine Hülle um die Suche:
    # Erst schreibt Claude die ausgedachte Antwort, dann wird gesucht.
    # include_original=True: Gesucht wird mit dem Mittelwert aus
    # ausgedachter Antwort UND Originalfrage. Das dämpft Fehler, wenn die
    # ausgedachte Antwort in die falsche Richtung geht.
    # Der Reranker bewertet danach weiter gegen die Originalfrage.
    # Kein stiller Rückfall: Scheitert der HyDE-Aufruf, wird der Fehler
    # gemeldet (im Chat pro Nachricht, in der Evaluation mit Fragenummer).
    if use_hyde:
        hyde_transform: HyDEQueryTransform = HyDEQueryTransform(
            llm=llm,
            hyde_prompt=PromptTemplate(HYDE_PROMPT),
            include_original=True,
        )
        retriever = TransformRetriever(
            retriever=retriever,
            query_transform=hyde_transform,
        )

    # Gedächtnis für den Gesprächsverlauf
    memory: ChatMemoryBuffer = ChatMemoryBuffer.from_defaults(
        token_limit=CHAT_MEMORY_TOKEN_LIMIT,
    )

    # CondensePlusContextChatEngine: Ab der zweiten Nachricht formuliert das
    # LLM die Frage mit dem Verlauf zu einer eigenständigen Frage um
    # ("condensing"), dann wird gesucht. Bei der ersten Nachricht wird
    # direkt mit der Frage gesucht.
    # Das ist dieselbe Engine, die as_chat_engine() vorher automatisch
    # gewählt hat – jetzt nur sichtbar statt versteckt.
    chat_engine: CondensePlusContextChatEngine = (
        CondensePlusContextChatEngine.from_defaults(
            retriever=retriever,
            llm=llm,
            memory=memory,
            # context_prompt ersetzt LlamaIndex' englischen Standardtext
            # komplett durch unseren System-Prompt (inkl. Platzhalter)
            context_prompt=_build_context_prompt(LLM_SYSTEM_PROMPT),
            # Stufe 2 der Suche: der Reranker (leere Liste = ohne)
            node_postprocessors=node_postprocessors,
        )
    )
    return chat_engine


def get_chat_engine(
        llm: Anthropic,
        embed_model: HuggingFaceEmbedding
) -> CondensePlusContextChatEngine:
    """Erstellt die RAG-Chat-Engine des Chatbots und gibt sie zurück."""

    vector_index: VectorStoreIndex = get_vector_store(embed_model)
    return build_chat_engine(vector_index, llm)


# --- Schritt 4: Hauptschleife ---
def main_chat_loop() -> None:
    """Hauptschleife des RAG-Chatbots."""

    print("--- Initialising models... ---")
    llm: Anthropic = initialise_llm()
    embed_model: HuggingFaceEmbedding = get_embedding_model()

    chat_engine: CondensePlusContextChatEngine = get_chat_engine(
        llm=llm,
        embed_model=embed_model,
    )
    print("--- RAG Chatbot Initialised. ---")

    # Eigene Schleife statt chat_engine.chat_repl(), damit Fehler
    # den Chat nicht beenden
    print("Type 'exit' or 'quit' to end the conversation.")
    print("--------------------")

    while True:
        # Ctrl+C oder Ctrl+D beenden den Chat sauber statt mit Fehlermeldung
        try:
            user_input: str = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBot: Goodbye!")
            break

        if user_input.lower() in ["quit", "exit"]:
            print("\nBot: Goodbye!")
            break

        if not user_input:
            continue

        # API-Fehler (z. B. Netzwerk, Rate Limit) sollen den Chat nicht beenden
        try:
            response: AgentChatResponse = chat_engine.chat(user_input)
        except Exception as error:
            print(f"\n[Fehler bei der Anfrage: {error}]")
            continue

        print(f"\nBot: {response}")
