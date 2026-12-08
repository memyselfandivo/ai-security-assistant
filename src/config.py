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
# Suche in zwei Stufen (gemessen in Schritt 3, Commit e0e1737):
# 1. Die Embedding-Suche holt SIMILARITY_TOP_K Kandidaten.
# 2. Der Reranker liest Frage und Kandidat zusammen und gibt die besten
#    RERANKER_TOP_N an Claude weiter.
# RERANKER_TOP_N = 0 schaltet den Reranker ab: Dann bekommt Claude
# alle SIMILARITY_TOP_K Kandidaten direkt.
SIMILARITY_TOP_K: int = 10
RERANKER_TOP_N: int = 5
# Mehrsprachiger Cross-Encoder (inkl. Deutsch), ca. 0,47 GB.
# Wird beim ersten Start nach ~/.cache/huggingface/ heruntergeladen.
RERANKER_MODEL_NAME: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


# --- Query Rewriting: HyDE (Hypothetical Document Embeddings) ---
# Vor der Suche schreibt Claude eine ausgedachte Antwort. Gesucht wird mit
# dem Mittelwert aus ausgedachter Antwort und Originalfrage. Die Antwort
# sieht niemand, sie dient nur der Suche.
# Kostet einen zusätzlichen Claude-Aufruf pro Nachricht.
# Gemessen in Schritt 4 (2026-12-07, 26 Fragen, gleicher Lauf):
# Recall +0,05, aber Correctness −0,015 und +3 s Wartezeit pro Antwort.
# Bessere Suche, keine besseren Antworten -> bleibt aus.
USE_HYDE: bool = False
# {context_str} ist der Platzhalter, an dem LlamaIndex die Frage einsetzt.
# Kurz halten: Das Embedding-Modell liest nur 512 Tokens.
# Version 2: Claude soll von dem Ereignis ausgehen statt auszuweichen.
# Grund (Vortest): Bei aktuellen Vorfällen, die Claude nicht kennt
# (z. B. F26, NSA-Warnung), schrieb es "ist mir nicht bekannt ..." und
# lenkte die Suche weg vom richtigen Dokument. Die ausgedachte Antwort
# sieht niemand; sie bestimmt nur, WO gesucht wird.
HYDE_PROMPT: str = (
    "Du hilfst einer Suchmaschine, passende Ratgebertexte zu finden. "
    "Die Frage kann sich auf aktuelle Ereignisse beziehen, die du nicht "
    "kennst. Das ist in Ordnung: Gehe davon aus, dass das genannte "
    "Ereignis tatsächlich stattgefunden hat. Schreibe einen kurzen Absatz "
    "(höchstens 100 Wörter), wie ihn ein deutschsprachiger Ratgeber zur "
    "IT-Sicherheit für Privatpersonen dazu schreiben würde. Verwende "
    "passende Fachbegriffe. Schreibe nur den Absatz, ohne Hinweise darauf, "
    "was du weißt oder nicht weißt, und ohne Rückfragen.\n\n"
    "Frage: {context_str}\n\n"
    "Absatz:"
)
# Größe eines Textabschnitts (Chunk) in Tokens
CHUNK_SIZE: int = 512
# Überlappung zwischen benachbarten Chunks in Tokens
CHUNK_OVERLAP: int = 50


# --- Dokument-Loader (siehe src/document_loader.py) ---
# 1 = jede Datei 1:1 als Text (altes Verhalten)
# 2 = Hilfsabschnitte als Metadaten bzw. entfernt, kein lokaler Pfad
DOCUMENT_LOADER_VERSION: int = 2

if DOCUMENT_LOADER_VERSION not in (1, 2):
    raise ValueError(
        f"DOCUMENT_LOADER_VERSION muss 1 oder 2 sein, ist aber {DOCUMENT_LOADER_VERSION}.",
    )

# Die Version gehört in die Namen der Index-Ordner: Ein Index passt nur zu
# dem Loader, mit dem er gebaut wurde. Version 1 behält die alten Namen,
# damit die vorhandenen Indizes weiter gefunden werden.
INDEX_NAME_SUFFIX: str = (
    "" if DOCUMENT_LOADER_VERSION == 1 else f"_loader_v{DOCUMENT_LOADER_VERSION}"
)


# --- Chat-Gedächtnis ---
# Maximale Token-Menge des Gesprächsverlaufs, die mitgeschickt wird
CHAT_MEMORY_TOKEN_LIMIT: int = 3900


# --- Speicherorte (pathlib funktioniert auf jedem Betriebssystem) ---
ROOT_PATH: Path = Path(__file__).parent.parent
DATA_PATH: Path = ROOT_PATH / "data/"
EMBEDDING_CACHE_PATH: Path = ROOT_PATH / "local_storage/embedding_model/"
VECTOR_STORE_PATH: Path = ROOT_PATH / f"local_storage/vector_store{INDEX_NAME_SUFFIX}/"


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
