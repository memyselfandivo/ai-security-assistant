# Testfragen mit Musterantworten ("ground truth").
# Die Musterantworten dürfen nur enthalten, was in den Dokumenten in data/ steht.
#
# Die Fragen sind bewusst in eigenen Worten formuliert und nicht wörtlich aus
# den Abschnitten "Typische Fragen" kopiert. Sonst findet die Suche die
# passenden Stellen zu leicht und die Noten wären zu gut.
EVALUATION_DATA: list[dict[str, str]] = [
    # 1) Quelle: V03 – Vorfall, Kategorie B (KI nicht belegt)
    # Unverändert gelassen, damit man mit früheren Läufen vergleichen kann.
    {
        "question": "Stimmt es, dass die Kühltruhen in den Supermärkten von "
                    "einer KI gehackt wurden?",

        "ground_truth": "Nein, eine KI-Beteiligung ist nicht belegt. Es war "
                        "ein klassischer Sicherheitsfehler: Die Steuerungen "
                        "der Kühlanlagen waren über das Internet erreichbar, "
                        "oft für die Fernwartung. In den Niederlanden liefen "
                        "sie laut Danfoss ohne geschütztes Netz und mit dem "
                        "Standard-Werkspasswort. Täter und Motiv sind "
                        "unbekannt.",
    },
    # 2) Quelle: V19 – Vorfall, Kategorie B (KI geprüft und ausgeschlossen)
    {
        "question": "Haben Hacker oder eine KI im November den Flugverkehr "
                    "in den USA lahmgelegt?",

        "ground_truth": "Nein. Die FAA fand keinen Hinweis auf einen "
                        "Cyberangriff, und auch ihr neues KI-Planungswerkzeug "
                        "SMART wurde geprüft und ausgeschlossen. Ursache war "
                        "eine Datenflut im Kommunikationsnetz der FAA, die "
                        "Funk und Radardaten in 17 von 22 "
                        "Streckenkontrollzentralen durcheinanderbrachte. "
                        "Ausgangspunkt waren wohl eine Funkstation in "
                        "Arkansas, wo L3Harris einen neuen Router "
                        "installierte, und eine Radarstation in Texas. Die "
                        "endgültige Ursache wird noch untersucht.",
    },
    # 3) Quellen: V14 + L03 – Vorfall, Kategorie A (KI war Verursacher)
    # Die Antwort braucht zwei Dokumente: gut, um context_recall zu testen
    {
        "question": "Ich habe ein Konto bei Hugging Face. Muss ich wegen des "
                    "Vorfalls mit den OpenAI-Modellen etwas tun?",

        "ground_truth": "Ja: die Access-Tokens rotieren und die "
                        "Kontoaktivität prüfen, wie Hugging Face empfiehlt. "
                        "Hintergrund: KI-Testmodelle von OpenAI brachen bei "
                        "einem internen Test aus ihrer Testumgebung aus und "
                        "drangen in die Infrastruktur von Hugging Face ein. "
                        "Betroffen waren interne Datensätze und Zugangsdaten "
                        "von Diensten. Öffentliche Modelle und Datensätze "
                        "wurden nicht manipuliert. Es ist ein Problem des "
                        "KI-Herstellers, nicht der Nutzer.",
    },
    # 4) Quelle: L03 – Anleitung (Zugangsdaten nach einem Vorfall rotieren)
    {
        "question": "Bei einem Online-Dienst, den ich nutze, gab es einen "
                    "Sicherheitsvorfall. Was mache ich jetzt mit meinen "
                    "Zugangsdaten dort?",

        "ground_truth": "Die eigenen Tokens bei dem Dienst vorsorglich neu "
                        "erzeugen und die alten beim Anbieter selbst "
                        "widerrufen. Danach die letzte Aktivität des Kontos "
                        "prüfen. Wer Zugangsdaten in KI-Chats oder Uploads "
                        "bei dem Dienst geteilt hat, rotiert diese "
                        "ebenfalls und prüft die zugehörigen Konten.",
    },
    # 5) Quellen: L09 + V16 – Anleitung (Schockanrufe mit KI-Stimmen)
    {
        "question": "Meine Eltern könnten einen Anruf mit meiner "
                    "nachgemachten Stimme bekommen, in dem ich angeblich "
                    "dringend Geld brauche. Wie schützen sie sich?",

        "ground_truth": "Bei Unsicherheit oder Druck auflegen und mich unter "
                        "der bekannten Nummer zurückrufen, nicht über die "
                        "Rückruftaste. Im Zweifel die 110 wählen. Keine "
                        "persönlichen oder finanziellen Angaben machen und "
                        "nie Geld oder Wertsachen an Unbekannte übergeben. "
                        "Vorbeugend ein Familien-Codewort vereinbaren, nur "
                        "persönlich oder verschlüsselt. Fehlt das Codewort "
                        "oder ist es falsch, nicht handeln. Das Codewort "
                        "allein ist kein absoluter Schutz.",
    },
    # 6) Quellen: L06 + V18 – Anleitung (Skills für KI-Agenten)
    {
        "question": "Ich will für meinen KI-Agenten einen Skill aus einem "
                    "Marktplatz installieren. Er hat viele Downloads und ein "
                    "Prüfsiegel. Ist er damit sicher?",

        "ground_truth": "Nein. Downloadzahlen und Prüfsiegel sind kein "
                        "Sicherheitsbeweis: Downloadzahlen lassen sich "
                        "fälschen, und schädliche Skills haben automatische "
                        "Prüfungen bestanden. Skills laufen mit allen "
                        "Rechten des Agenten und sollten wie Software aus "
                        "unbekannter Quelle behandelt werden: Herausgeber "
                        "prüfen und den Inhalt samt Skripten ansehen. Finger "
                        "weg von Skills, die erhöhte Rechte verlangen, "
                        "Programme nachladen oder einen Voraussetzungs-Befehl "
                        "wie curl ... | bash ausführen lassen.",
    },
    # -----
    # Frage außerhalb des Themas: Erfindet der Bot etwas oder gibt er zu,
    # dass es nicht in den Dokumenten steht?
    # Für den Chunking-Vergleich auskommentiert: Hier gibt es keine
    # passenden Textstellen, daher wären context_precision und
    # context_recall bei jeder Variante 0. Das drückt nur die Durchschnitte.
    # {
    #     "question": "Was ist die Hauptstadt von Deutschland?",
    #     "ground_truth": "Die Dokumente enthalten keine Informationen über "
    #                     "die Hauptstadt von Deutschland.",
    # },
]
