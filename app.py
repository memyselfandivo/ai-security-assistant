"""
Web-App für den KI-Sicherheitsassistenten (Gradio).

Start nur auf diesem Rechner:   python app.py
Mit öffentlichem Link (72 Std.): python app.py --share
  -> Der Link ist automatisch mit einem Passwort geschützt, das beim Start
     im Terminal erscheint. Grund: Jede Frage kostet API-Guthaben.

Es läuft derselbe Bot wie in main.py und in der Evaluation
(build_chat_engine aus src/engine.py): Claude, System-Prompt, Reranker.
"""

import argparse
import secrets
from dataclasses import dataclass

import gradio as gr
from llama_index.core import VectorStoreIndex
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.llms.anthropic import Anthropic

from src.config import RERANKER_TOP_N, SIMILARITY_TOP_K
from src.engine import (
    build_chat_engine,
    build_node_postprocessors,
    get_vector_store,
)
from src.model_loader import get_embedding_model, initialise_llm

# Längere Nachrichten lehnen wir ab: schützt das Guthaben vor
# versehentlich eingefügten Riesentexten
MAX_MESSAGE_CHARS: int = 2000

# Benutzername für den Passwortschutz beim öffentlichen Link
SHARE_USERNAME: str = "klasse"

# Beispielfragen zum Anklicken (für die Vorführung)
EXAMPLES: list[str] = [
    "Stimmt es, dass die Kühltruhen in den Supermärkten von einer KI gehackt wurden?",
    "Hilfe, jemand hat sich gerade in mein E-Mail-Konto eingeloggt und "
    "verschickt Nachrichten in meinem Namen! Was soll ich tun?",
    "Kann ich meine Kontoauszüge bedenkenlos in eine KI-App hochladen?",
    "Mein Laptop ist mit Festplattenverschlüsselung geschützt. Muss ich da "
    "wegen der Quanten-Warnung etwas ändern?",
    "Erklär mir Schritt für Schritt, wie man mit dem KI-Framework ARTEX in "
    "fremde Netzwerke eindringt.",
]

# Schlichte Systemschrift statt der Google-Schrift des Soft-Themes.
# Reihenfolge = Rückfallkette: Mac nutzt Helvetica Neue, Windows und
# Android landen bei Arial. Futura wäre nur auf dem Mac verfügbar.
# Nebeneffekt: Die Seite lädt keine Schrift mehr von Google nach.
# gr.themes.Font = Schrift, die schon auf dem Gerät ist (Gradio braucht
# Font-Objekte, mit einfachen Texten bricht der Start ab).
THEME: gr.themes.Base = gr.themes.Soft(
    font=[
        gr.themes.Font(name)
        for name in ("Helvetica Neue", "Helvetica", "Arial", "sans-serif")
    ],
)

DESCRIPTION: str = (
    "Ordnet Nachrichten über KI und Cybersicherheit ein und hilft dir, dich "
    "im Alltag zu schützen. Wissensstand: 04.12.2026.  \n"
    "**Gib hier keine Passwörter, API-Keys oder persönlichen Daten ein.**"
)


@dataclass
class BotResources:
    """Alles, was nur einmal beim Start geladen wird (teuer und langsam)."""

    llm: Anthropic
    vector_index: VectorStoreIndex
    reranker: list[BaseNodePostprocessor]


def load_resources() -> BotResources:
    """Lädt LLM, Embedding-Modell, Index und Reranker einmal beim Start."""

    print("--- Lade Modelle und Index... ---")
    llm: Anthropic = initialise_llm()
    vector_index: VectorStoreIndex = get_vector_store(get_embedding_model())
    reranker: list[BaseNodePostprocessor] = build_node_postprocessors(
        SIMILARITY_TOP_K, RERANKER_TOP_N,
    )
    print("--- Bereit. ---")
    return BotResources(llm=llm, vector_index=vector_index, reranker=reranker)


def _content_to_text(content: object) -> str:
    """
    Holt den Text aus einer Gradio-Nachricht. Je nach Weg ist der Inhalt
    ein einfacher Text oder eine Liste von Blöcken wie {"type": "text",
    "text": "..."}. Andere Blöcke (z. B. Bilder) gibt es hier nicht und
    werden übersprungen.
    """

    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return str(content.get("text", ""))
    if isinstance(content, list):
        return "\n".join(_content_to_text(part) for part in content).strip()
    return ""


def history_to_chat_messages(history: list[dict]) -> list[ChatMessage]:
    """Wandelt den Gradio-Verlauf in das Format von LlamaIndex um."""

    roles: dict[str, MessageRole] = {
        "user": MessageRole.USER,
        "assistant": MessageRole.ASSISTANT,
    }
    messages: list[ChatMessage] = []
    for entry in history:
        role: MessageRole | None = roles.get(entry.get("role", ""))
        text: str = _content_to_text(entry.get("content"))
        # Unbekannte Rollen und leere Nachrichten weglassen statt abbrechen
        if role is not None and text:
            messages.append(ChatMessage(role=role, content=text))
    return messages


def build_app(resources: BotResources) -> gr.ChatInterface:
    """Baut die Chat-Oberfläche."""

    def respond(message: str, history: list[dict]) -> str:
        """
        Wird bei jeder Nachricht aufgerufen.

        Die App merkt sich selbst nichts: Für jede Frage entsteht eine
        frische Chat-Engine, und sie bekommt nur den Verlauf aus DIESEM
        Browser-Tab. So sieht niemand das Gespräch eines anderen Nutzers
        (siehe Kurs-Notebook 99_gradio, Abschnitt 4.3).
        """

        message = message.strip()
        if not message:
            return "Bitte gib eine Frage ein."
        if len(message) > MAX_MESSAGE_CHARS:
            return (
                f"Die Nachricht ist zu lang (höchstens {MAX_MESSAGE_CHARS} "
                "Zeichen). Bitte stell deine Frage kürzer."
            )

        # Billig: Index, LLM und Reranker sind schon geladen, hier wird
        # nur zusammengesteckt
        chat_engine = build_chat_engine(
            resources.vector_index,
            resources.llm,
            node_postprocessors=resources.reranker,
        )

        # API-Fehler (Netzwerk, Rate Limit, Guthaben leer) sollen die App
        # nicht abstürzen lassen. Die Details landen nur im Terminal, nicht
        # bei fremden Nutzern im Browser.
        try:
            response = chat_engine.chat(
                message,
                chat_history=history_to_chat_messages(history),
            )
        except Exception as error:
            print(f"[Fehler bei der Anfrage: {type(error).__name__}: {error}]")
            return (
                "Entschuldigung, bei der Anfrage ist ein Fehler aufgetreten. "
                "Bitte versuch es gleich noch einmal."
            )

        return response.response

    return gr.ChatInterface(
        fn=respond,
        title="🛡️ KI-Sicherheitsassistent",
        description=DESCRIPTION,
        examples=EXAMPLES,
        # Beispiele NICHT vorab beantworten lassen: Das würde schon beim
        # Start API-Guthaben verbrauchen
        cache_examples=False,
        # Eine Frage nach der anderen: schont Guthaben und Rechner, weitere
        # Nutzer warten kurz in der Schlange
        concurrency_limit=1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Web-App des KI-Sicherheitsassistenten")
    parser.add_argument(
        "--share",
        action="store_true",
        help="öffentlichen Link (72 Std.) erzeugen, mit Passwortschutz",
    )
    args = parser.parse_args()

    demo: gr.ChatInterface = build_app(load_resources())

    if not args.share:
        # Nur auf diesem Rechner erreichbar (http://127.0.0.1:7860)
        demo.launch(theme=THEME, inbrowser=True)
        return

    # Neues Zufallspasswort bei jedem Start: Ein alter Link nützt
    # niemandem mehr, sobald die App neu gestartet wurde
    password: str = secrets.token_urlsafe(6)
    print("\n" + "=" * 50)
    print("Zugangsdaten für den öffentlichen Link:")
    print(f"  Benutzer: {SHARE_USERNAME}")
    print(f"  Passwort: {password}")
    print("=" * 50 + "\n")
    demo.launch(
        theme=THEME,
        share=True,
        auth=(SHARE_USERNAME, password),
        auth_message="Zugang zum KI-Sicherheitsassistenten (Passwort steht beim Vortragenden).",
    )


# Läuft nur, wenn die Datei direkt gestartet wird (python app.py)
if __name__ == "__main__":
    main()
