from llama_index.core import (
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.chat_engine import CondensePlusContextChatEngine
from llama_index.core.chat_engine.types import AgentChatResponse
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic

from src.config import (
    CHAT_MEMORY_TOKEN_LIMIT,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_PATH,
    LLM_SYSTEM_PROMPT,
    SIMILARITY_TOP_K,
    SYSTEM_PROMPT_CONTEXT_PLACEHOLDER,
    VECTOR_STORE_PATH,
)
from src.model_loader import (
    get_embedding_model,
    initialise_llm,
)


# --- Schritt 1: Vector Store neu erstellen ---
def _create_new_vector_store(
        embed_model: HuggingFaceEmbedding
) -> VectorStoreIndex:
    """Erstellt einen neuen Vector Store aus den Dokumenten, speichert ihn und gibt ihn zurück."""

    print(
        "Creating new vector store from all files in the 'data' directory...",
    )

    # Liest alle Textdateien im data-Ordner ein
    documents: list[Document] = SimpleDirectoryReader(
        input_dir=DATA_PATH,
    ).load_data()

    if not documents:
        raise ValueError(
            f"No documents found in {DATA_PATH}. Cannot create vector store.",
        )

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
    print("Vector store created and saved.")
    return index


# --- Schritt 2: Vector Store laden (oder neu erstellen) ---
def get_vector_store(embed_model: HuggingFaceEmbedding) -> VectorStoreIndex:
    """
    Lädt den Vector Store von der Festplatte, falls vorhanden;
    sonst wird ein neuer erstellt.
    """

    # Ordner anlegen, falls er noch nicht existiert
    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)

    # Prüfen, ob der Ordner schon Dateien enthält
    if any(VECTOR_STORE_PATH.iterdir()):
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
        return _create_new_vector_store(embed_model)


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


# --- Schritt 3: RAG-Chat-Engine zusammenbauen ---
def build_chat_engine(
        vector_index: VectorStoreIndex,
        llm: Anthropic,
        similarity_top_k: int = SIMILARITY_TOP_K,
        node_postprocessors: list[BaseNodePostprocessor] | None = None,
) -> CondensePlusContextChatEngine:
    """
    Baut die Chat-Engine aus einem fertigen Index.

    Chatbot UND Evaluation nutzen diese Funktion. So testet die
    Evaluation garantiert denselben Bot, den die Nutzer bekommen.
    """

    # Die Suche: holt die similarity_top_k passendsten Chunks
    retriever: BaseRetriever = vector_index.as_retriever(
        similarity_top_k=similarity_top_k,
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
            # Optionale Zwischenschritte nach der Suche, z. B. ein Reranker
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
