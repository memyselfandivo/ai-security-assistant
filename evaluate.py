# Zum Starten einer Stufe: die Zeilen "from ... (" und ")" sowie die
# passende Funktion hier UND den Aufruf unten einkommentieren.
# (Ein Import ganz ohne Namen in den Klammern wäre ein Syntaxfehler.)
# from evaluation.evaluation_config import EVALUATION_RESULTS_PATH
# from evaluation.evaluation_engine import (
#     evaluate_answer_quality,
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
    # – Loader v1 erledigt (2026-12-04_12-53-09, Commit ec69f8e)
    # – Loader v2 erledigt (2026-12-04_17-13-22, Commit 50d6c33)
    # Nutzt automatisch die Einstellungen aus src/config.py (jetzt 10→5).
    # – Datenpflege L04/L07 erledigt (2026-12-07_14-40-00, Commit e117a65):
    #   neue Referenz 0,63/0,84/0,92 (Faithfulness/Precision/Recall),
    #   Correctness 0,54 unverändert. Vergleichsläufe 10→5 ohne Datenpflege:
    #   2026-12-04_22-49-13 und 2026-12-07_11-13-35.
    # evaluate_chatbot_baseline()

    # Stufe 2: Verschiedene Chunk-Größen vergleichen – erledigt (6 Fragen)
    # evaluate_chunking_strategies()

    # Stufe 3: Reranker-Einstellungen vergleichen – erledigt (6 Fragen)
    # evaluate_reranker_strategies()

    # Stufe 3b: Reranker-Varianten mit dem echten Chatbot – erledigt
    # (26 Fragen, 2026-12-04_22-49-13, Commit e0e1737; Gewinner 10→5)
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
    # Stufe 6: Antwortqualität gespeicherter Antworten (kein neuer Chatbot-
    # Lauf, nur Judge-Aufrufe): Kernaussagen abgedeckt + Verhaltensregeln
    # – Teil 1 erledigt (2026-12-07_16-45-35): nur die aktuelle Referenz.
    #   Kernaussagen 0,70 (Correctness 0,54); Stichprobe zeigt aber zu
    #   niedrige Noten bei F4, F13, F25 -> Metrik erst prüfen
    # – Diagnose erledigt (2026-12-07_17-03-13): F4, F9, F13, F19, F25, F26
    #   mit gespeicherten Aussagen und Urteilen. Befund: Die automatische
    #   Zerlegung zählt ein fehlendes Detail mehrfach, und die Noten
    #   schwanken bei gleicher Antwort um bis zu 0,24. Regeln F19/F26 erfüllt.
    #   -> Kernaussagen jetzt von Hand (KERNAUSSAGEN in evaluation_questions.py)
    # – Kontroll-Lauf erledigt (2026-12-07_20-09-49): dieselben 6 Fragen mit
    #   festen Kernaussagen. Mittel 0,74; Fehler durch Zerlegung weg. Von 7
    #   "nicht belegt" fehlen 2 wirklich (F13, F25), 4 lagen an zu engen
    #   Formulierungen der Aussagen (F4, F9, F26 x2), 1 am Judge (F19 "oder").
    # evaluate_answer_quality(
    #     ["chatbot_baseline_evaluation_answers_2026-12-07_14-25-54.csv"],
    #     only_questions=[4, 9, 13, 19, 25, 26],
    # )
    #   -> Aussagen F2, F4, F7, F8, F9, F19, F21, F26 nachgebessert
    # – Referenz mit allen 26 Fragen erledigt (2026-12-07_20-25-34):
    #   Kernaussagen 0,80, alle 4 Regeln erfüllt. Von 24 "nicht belegt"
    #   fehlen ~13 wirklich; 5 entstehen, weil der Judge "oder"/"etwa" wie
    #   "und" liest (F7, F11, F17, F19, F21), 4 ist er zu streng bzw.
    #   schwankt (F6, F7, F13, F26), 2 sind zu allgemein formuliert (F1, F2).
    #   -> Prüf-Anweisung ergänzt (EXTRA_NLI_RULES), F1/F2 nachgebessert
    # – Wiederholung mit Zusatzregeln. Vorab festgelegt:
    #   a) Die 5 Fälle F7, F11, F17, F19, F21 ("oder"/"etwa") gelten als belegt
    #   b) Die 13 echten Lücken bleiben "nicht belegt". Kippen mehr als 2
    #      davon, ist der Judge zu großzügig -> Zusatzregeln zurücknehmen
    #   Erledigt (2026-12-07_20-51-22): Kernaussagen 0,85, Regeln 4/4.
    #   a) 4 von 5 belegt (F11 nicht), b) 0 von 13 gekippt -> Regeln bleiben.
    #   Rauschen: 2 unveränderte Aussagen kippten auf 0 (F10, F21).
    # evaluate_answer_quality(
    #     ["chatbot_baseline_evaluation_answers_2026-12-07_14-25-54.csv"],
    # )
    # – Teil 2: alle 7 Chatbot-Läufe mit demselben Maßstab (Commit 3288bbb),
    #   ~210 Judge-Aufrufe. Die Referenz ist zum dritten Mal dabei und
    #   zeigt nebenbei das Rauschen des Judges.
    # – Erledigt (2026-12-07_21-33-34). Kernaussagen / Regeln:
    #   Loader v1 0,73 | Loader v2 0,74 | k=5 ohne Reranker 0,80 |
    #   10→5 0,78 und 0,74 | HyDE 0,76 | Datenpflege 0,84 | Regeln 28/28.
    #   Rauschen: Judge allein ±0,01 (Referenz 0,835 statt 0,845),
    #   zwei Chatbot-Läufe gleicher Einstellung 0,03. Nur die Datenpflege
    #   liegt deutlich darüber, und zwar genau bei F9 (L04) und F11 (L07).
    # evaluate_answer_quality([
    #     # Loader v1, k=2 ohne Reranker (Commit ec69f8e)
    #     "chatbot_baseline_evaluation_answers_2026-12-04_12-40-08.csv",
    #     # Loader v2, k=2 ohne Reranker (Commit 50d6c33)
    #     "chatbot_baseline_evaluation_answers_2026-12-04_16-57-30.csv",
    #     # 5 Chunks ohne Reranker (Kontrolllauf, Commit e0e1737)
    #     "chatbot_reranker_k5_n0_answers_2026-12-04_22-11-56.csv",
    #     # Reranker 10→5 (Gewinner, Commit e0e1737)
    #     "chatbot_reranker_k10_n5_answers_2026-12-04_22-29-44.csv",
    #     # 10→5 ohne HyDE (Wiederholung vor der Datenpflege)
    #     "chatbot_query_rewrite_k10_n5_answers_2026-12-07_10-10-38.csv",
    #     # 10→5 mit HyDE (verworfen)
    #     "chatbot_query_rewrite_k10_n5_hyde_answers_2026-12-07_10-30-07.csv",
    #     # Aktuelle Referenz: 10→5 + Datenpflege L04/L07 (Commit e117a65)
    #     "chatbot_baseline_evaluation_answers_2026-12-07_14-25-54.csv",
    # ])

    # Stufe 7: System-Prompt nachgebessert (F18 Begründung, F22 worauf sich
    # eine Warnung bezieht, F13 Vorbeugung nach einem Vorfall).
    # Vorab festgelegt: Eine Änderung zählt nur, wenn die Kernaussagen
    # deutlich über dem Rauschen (~0,04) liegen; die Regeln müssen 4/4
    # bleiben; keine andere Frage darf um mehr als 0,25 fallen, ohne dass
    # es sich am Judge erklären lässt.
    # – Erledigt: Antworten 2026-12-07_21-49-21, Ragas 22-03-39 (0,64/0,55/
    #   0,85/0,92, unverändert), Antwortqualität 22-12-28: neu 0,80 gegen
    #   Referenz 0,83 im selben Lauf (im Rauschen), Regeln 4/4.
    #   F18 0,67 -> 1,0 (nennt jetzt einen Grund). F22 und F13 unverändert.
    #   F4 1,0 -> 0,5 bei gleichen Chunks: Antwort verdrängt Token-Schritte
    #   durch allgemeine Vorbeugung -> mögliche Nebenwirkung des F13-Satzes.
    #   Entscheidung: F18-Satz bleibt, F22- und F13-Satz wieder entfernt.
    #   Besserer Hebel für F22/F13 vermutlich Datenpflege (V22/G04, L11).
    # Schritt 1: neue Antworten + die vier Ragas-Metriken (wie Stufe 1b)
    # evaluate_chatbot_baseline()
    # Schritt 2: Antwortqualität der neuen Antworten, zusammen mit der
    # Referenz im selben Lauf (gleicher Judge, direkt vergleichbar).
    # Der Zeitstempel im Namen sortiert richtig: letzte Datei = neueste.
    # newest_answers: str = sorted(
    #     EVALUATION_RESULTS_PATH.glob("chatbot_baseline_evaluation_answers_*.csv")
    # )[-1].name
    # evaluate_answer_quality([
    #     "chatbot_baseline_evaluation_answers_2026-12-07_14-25-54.csv",
    #     newest_answers,
    # ])

    # Wenn eine Stufe aktiv ist, diese Zeile auskommentieren:
    print("Keine Evaluations-Stufe aktiv. Siehe evaluate.py.")
