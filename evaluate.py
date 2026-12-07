# Zum Starten einer Stufe: die Zeilen "from ... (" und ")" sowie die
# passende Funktion hier UND den Aufruf unten einkommentieren.
# (Ein Import ganz ohne Namen in den Klammern wäre ein Syntaxfehler.)
# from evaluation.evaluation_engine import (
#     evaluate_baseline,
#     evaluate_chatbot_baseline,
#     evaluate_chatbot_query_rewriting,
#     evaluate_chatbot_reranker_strategies,
#     evaluate_chunking_strategies,
#     evaluate_reranker_strategies,
#     evaluate_saved_answers,
# )

# Läuft nur, wenn die Datei direkt gestartet wird (python evaluate.py)
if __name__ == "__main__":

    # Alle Stufen kosten Geld (API-Aufrufe). Nach einem Lauf die Stufe
    # wieder auskommentieren.

    # Stufe 1: Ausgangswert (Baseline) mit Query-Engine, OHNE System-Prompt
    # – erledigt (26 Fragen, 2026-12-04_11-18-24, damals k=2 ohne Reranker)
    # evaluate_baseline()

    # Stufe 1b: Der echte Chatbot (dieselbe Engine wie main.py, MIT System-Prompt)
    # – Loader v1 erledigt (2026-12-04_12-53-09, Commit b35655c)
    # – Loader v2 erledigt (2026-12-04_17-13-22, Commit 2d1c8b7)
    # Nutzt automatisch die Einstellungen aus src/config.py (jetzt 10→5).
    # – Datenpflege L04/L07 erledigt (2026-12-07_14-40-00, Commit 6bbd1c9):
    #   neue Referenz 0,63/0,84/0,92 (Faithfulness/Precision/Recall),
    #   Correctness 0,54 unverändert. Vergleichsläufe 10→5 ohne Datenpflege:
    #   2026-12-04_22-49-13 und 2026-12-07_11-13-35.
    # evaluate_chatbot_baseline()

    # Stufe 2: Verschiedene Chunk-Größen vergleichen – erledigt (6 Fragen)
    # evaluate_chunking_strategies()

    # Stufe 3: Reranker-Einstellungen vergleichen – erledigt (6 Fragen)
    # evaluate_reranker_strategies()

    # Stufe 3b: Reranker-Varianten mit dem echten Chatbot – erledigt
    # (26 Fragen, 2026-12-04_22-49-13, Commit a0e57ff; Gewinner 10→5)
    # evaluate_chatbot_reranker_strategies()

    # Stufe 4: Query Rewriting (HyDE) mit dem echten Chatbot (26 Fragen)
    # Zwei Varianten: ohne HyDE (Wiederholung der Referenz) und mit HyDE
    # – Lauf am 07.12. brach in der Bewertung der HyDE-Variante ab
    #   (Judge-Ausgabe am Token-Limit abgeschnitten). Ohne HyDE ist fertig.
    # evaluate_chatbot_query_rewriting()

    # Stufe 4, Teil 2: Die schon gespeicherten HyDE-Antworten nur noch
    # bewerten und mit der fertigen Variante ohne HyDE zusammenführen
    # – erledigt (2026-12-07_11-13-35): HyDE bleibt aus.
    # Vorlage für künftige Abbrüche: Dateinamen anpassen.
    # evaluate_saved_answers(
    #     answers_filename="chatbot_query_rewrite_k10_n5_hyde_answers_2026-12-07_10-30-07.csv",
    #     variant={'retriever_k': 10, 'reranker_n': 5, 'use_hyde': True},
    #     result_prefix="chatbot_query_rewrite",
    #     merge_with_detailed_filename=(
    #         "chatbot_query_rewrite_evaluation_teilweise_detailed_2026-12-07_10-37-21.csv"
    #     ),
    # )
    # Wenn eine Stufe aktiv ist, diese Zeile auskommentieren:
    print("Keine Evaluations-Stufe aktiv. Siehe evaluate.py.")
