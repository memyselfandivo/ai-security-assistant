from pathlib import Path


# --- LLM-Modell-Konfiguration ---
LLM_MODEL: str = "claude-haiku-5-5"
LLM_MAX_NEW_TOKENS: int = 4096
LLM_EFFORT: str = "low"
#LLM_QUESTION: str = "What is the capital of France?"
# Der System-Prompt wird ganz unten aus einer eigenen Datei geladen


# --- Embedding-Modell-Konfiguration ---
# Mehrsprachiges Modell (kann Deutsch), Fenster: 512 Tokens.
# Ersetzt all-MiniLM-L6-v2 (nur Englisch, Fenster: 256 Tokens).
# Nach einem Modellwechsel muss local_storage/vector_store/ neu gebaut werden.
EMBEDDING_MODEL_NAME: str = "ibm-granite/granite-embedding-278m-multilingual"
# EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"


# --- RAG/VectorStore-Konfiguration ---
# Wie viele der passendsten Textabschnitte pro Frage geholt werden
SIMILARITY_TOP_K: int = 2
# Größe eines Textabschnitts (Chunk) in Tokens
CHUNK_SIZE: int = 512
# Überlappung zwischen benachbarten Chunks in Tokens
CHUNK_OVERLAP: int = 50


# --- Chat-Gedächtnis ---
# Maximale Token-Menge des Gesprächsverlaufs, die mitgeschickt wird
CHAT_MEMORY_TOKEN_LIMIT: int = 3900


# --- Speicherorte (pathlib funktioniert auf jedem Betriebssystem) ---
ROOT_PATH: Path = Path(__file__).parent.parent
DATA_PATH: Path = ROOT_PATH / "data/"
EMBEDDING_CACHE_PATH: Path = ROOT_PATH / "local_storage/embedding_model/"
VECTOR_STORE_PATH: Path = ROOT_PATH / "local_storage/vector_store/"


# --- System-Prompt ---
# Liegt in einer eigenen Datei, damit er dort bequem bearbeitet werden kann
SYSTEM_PROMPT_PATH: Path = ROOT_PATH / "systemprompt_ki_sicherheitsassistent.md"
# An dieser Stelle im Prompt werden die gefundenen Dokumente eingefügt
SYSTEM_PROMPT_CONTEXT_PLACEHOLDER: str = "{{KONTEXT}}"

try:
    LLM_SYSTEM_PROMPT: str = SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
except FileNotFoundError:
    # Klare Meldung statt eines langen Tracebacks
    raise FileNotFoundError(
        f"System-Prompt-Datei nicht gefunden: {SYSTEM_PROMPT_PATH}"
    ) from None
