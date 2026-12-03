from evaluation.evaluation_engine import (
    # evaluate_baseline,
    # evaluate_chunking_strategies,
    evaluate_reranker_strategies,
)

# Läuft nur, wenn die Datei direkt gestartet wird (python evaluate.py)
if __name__ == "__main__":

    # Stufe 1: Ausgangswert (Baseline) messen – schon erledigt
    # evaluate_baseline()

    # Stufe 2: Verschiedene Chunk-Größen vergleichen – schon erledigt
    # evaluate_chunking_strategies()

    # Stufe 3: Reranker-Einstellungen vergleichen
    evaluate_reranker_strategies()
