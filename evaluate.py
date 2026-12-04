from evaluation.evaluation_engine import (
    evaluate_baseline,
    # evaluate_chunking_strategies,
    # evaluate_reranker_strategies,
)

# Läuft nur, wenn die Datei direkt gestartet wird (python evaluate.py)
if __name__ == "__main__":

    # Stufe 1: Ausgangswert (Baseline) mit den Einstellungen aus src/config.py
    # (Granite, Chunks 512/50, k=2). Neu gemessen mit 20 statt 6 Testfragen.
    evaluate_baseline()

    # Stufe 2: Verschiedene Chunk-Größen vergleichen – erledigt (6 Fragen)
    # evaluate_chunking_strategies()

    # Stufe 3: Reranker-Einstellungen vergleichen – erledigt (6 Fragen)
    # evaluate_reranker_strategies()
