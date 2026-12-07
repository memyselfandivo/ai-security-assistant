from evaluation.evaluation_engine import (
    # evaluate_baseline,
    # evaluate_chatbot_baseline,
    evaluate_chatbot_reranker_strategies,
    # evaluate_chunking_strategies,
    # evaluate_reranker_strategies,
)

# Läuft nur, wenn die Datei direkt gestartet wird (python evaluate.py)
if __name__ == "__main__":

    # Stufe 1: Ausgangswert (Baseline) mit Query-Engine, OHNE System-Prompt
    # – erledigt (26 Fragen, 2026-12-04_11-18-24)
    # evaluate_baseline()

    # Stufe 1b: Der echte Chatbot (dieselbe Engine wie main.py, MIT System-Prompt)
    # – Loader v1 erledigt (2026-12-04_12-53-09, Commit b35655c)
    # – Loader v2 erledigt (2026-12-04_17-13-22, Commit 2d1c8b7)
    # evaluate_chatbot_baseline()

    # Stufe 2: Verschiedene Chunk-Größen vergleichen – erledigt (6 Fragen)
    # evaluate_chunking_strategies()

    # Stufe 3: Reranker-Einstellungen vergleichen – erledigt (6 Fragen)
    # evaluate_reranker_strategies()

    # Stufe 3b: Reranker-Varianten mit dem echten Chatbot (26 Fragen)
    evaluate_chatbot_reranker_strategies()
