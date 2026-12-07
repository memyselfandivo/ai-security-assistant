from pathlib import Path

from ragas.metrics import (
    AnswerCorrectness,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from ragas.metrics.base import Metric

# --- LLM-Modell-Konfiguration (der "Judge", der die Antworten benotet) ---
EVALUATION_LLM_MODEL: str = "claude-haiku-5-5"
# Obergrenze für die Ausgabe des Judges, Claudes Nachdenken zählt mit.
# 4096 war zu knapp: Bei langen Antworten (über 25 Aussagen) wurde die
# Faithfulness-Bewertung mitten im JSON abgeschnitten.
# Kostet nichts extra: Bezahlt werden nur tatsächlich erzeugte Tokens.
# ~16000 ist Anthropics Empfehlung für Anfragen ohne Streaming.
EVALUATION_LLM_MAX_NEW_TOKENS: int = 16000
EVALUATION_LLM_EFFORT: str = "low"

# --- Embedding-Modell-Konfiguration ---
# Hinweis: Dieses Modell ist auf Englisch trainiert
EVALUATION_EMBEDDING_MODEL_NAME: str = "BAAI/bge-large-en-v1.5"

# --- Speicherorte für die Evaluation ---
EVALUATION_ROOT_PATH: Path = Path(__file__).parent
EVALUATION_RESULTS_PATH: Path = EVALUATION_ROOT_PATH / "evaluation_results/"
EXPERIMENTAL_VECTOR_STORES_PATH: Path = (
    EVALUATION_ROOT_PATH
    / "evaluation_vector_stores/"
)
EVALUATION_EMBEDDING_CACHE_PATH: Path = (
    EVALUATION_ROOT_PATH
    / "evaluation_embedding_models/"
)

# --- Ragas-Metriken ---
EVALUATION_METRICS: list[Metric] = [
    Faithfulness(),
    AnswerCorrectness(),
    ContextPrecision(),
    ContextRecall(),
]

# --- Pausen (in Sekunden) für API-Limits ---
# Für die Anthropic-API reichen wenige Sekunden. Andere Anbieter,
# vor allem kostenlose, brauchen eventuell eine Minute oder mehr.
SLEEP_PER_EVALUATION: int = 5
SLEEP_PER_QUESTION: int = 2

# --- Wiederholungen bei Fehlern in der Bewertung ---
# Helfen bei echten Zufallsfehlern (z. B. kurze Netzwerkprobleme).
# Helfen NICHT bei abgeschnittener Judge-Ausgabe: Die ist bei derselben
# Antwort jedes Mal gleich lang. Dann EVALUATION_LLM_MAX_NEW_TOKENS prüfen.
EVALUATION_MAX_RETRIES: int = 2

# --- Chunk-Varianten für den Vergleich (Notebook 5) ---
# Jede Variante bekommt einen eigenen Vector Store.
# size = Chunk-Größe in Tokens, overlap = Überlappung in Tokens
CHUNKING_STRATEGY_CONFIGS: list[dict[str, int]] = [
    {'size': 256, 'overlap': 30},
    {'size': 512, 'overlap': 50},
    {'size': 768, 'overlap': 115},
    {'size': 1024, 'overlap': 200},
]

# --- Reranker-Varianten für den Vergleich ---
# Das Reranker-Modell selbst steht in src/config.py (RERANKER_MODEL_NAME),
# weil auch der Chatbot es nutzt. Es ersetzt das Kurs-Modell
# "cross-encoder/ms-marco-MiniLM-L-6-v2" (nur Englisch).
# retriever_k = so viele Chunks holt die grobe Suche
# reranker_n  = so viele davon gehen nach dem Umsortieren an das LLM
# retriever_k muss größer sein als reranker_n, sonst gibt es nichts auszuwählen
# reranker_n = 0 bedeutet: Kontrolllauf OHNE Reranker, das LLM bekommt
# einfach die retriever_k besten Chunks der Embedding-Suche
RERANKER_CONFIGS: list[dict[str, int]] = [
    # Schon gemessen mit Query-Engine und 6 Fragen
    # (reranker_evaluation_*_2026-12-03_21-28-38 und _21-54-00):
    # {'retriever_k': 10, 'reranker_n': 2},
    # {'retriever_k': 20, 'reranker_n': 5},
    # Mit dem echten Chatbot und 26 Fragen (Schritt 3, Commit a0e57ff):
    # A – Kontrolllauf: Was bringen 5 Chunks allein?
    {'retriever_k': 5, 'reranker_n': 0},
    # B – Was bringt der Reranker zusätzlich? -> Gewinner, jetzt im Chatbot
    {'retriever_k': 10, 'reranker_n': 5},
    # 15→5, 15→6, 20→5, 20→6 nur kostenlos geprüft (reine Suche):
    # Keine Variante fand mehr erwartete Dokumente als 10→5.
]
