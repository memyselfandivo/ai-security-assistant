from src.engine import main_chat_loop


def main() -> None:
    print("--- 🤖 Main Application Starting ---")
    # Chat-Sitzung starten
    main_chat_loop()


# Läuft nur, wenn die Datei direkt gestartet wird (python main.py),
# nicht wenn sie von einer anderen Datei importiert wird
if __name__ == "__main__":
    main()
