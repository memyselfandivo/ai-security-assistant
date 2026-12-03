from evaluation.evaluation_engine import (
    # evaluate_baseline,
    evaluate_chunking_strategies,
)

# Läuft nur, wenn die Datei direkt gestartet wird (python evaluate.py)
if __name__ == "__main__":

    # Stufe 1: Ausgangswert (Baseline) messen – schon erledigt
    # evaluate_baseline()

    # Stufe 2: Verschiedene Chunk-Größen vergleichen
    evaluate_chunking_strategies()
