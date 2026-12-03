import os

from dotenv import load_dotenv
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.anthropic import Anthropic

from src.config import (
    EMBEDDING_CACHE_PATH,
    EMBEDDING_MODEL_NAME,
    LLM_EFFORT,
    LLM_MAX_NEW_TOKENS,
    LLM_MODEL,
)

# Umgebungsvariablen aus der .env-Datei laden
load_dotenv()


def initialise_llm() -> Anthropic:
    """Erstellt das Anthropic-LLM mit den Einstellungen aus config.py."""

    api_key: str | None = os.getenv("ANTHROPIC_API_KEY")

    # Fehlt der Key, brechen wir mit einer verständlichen Meldung ab
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY not found. Make sure it's set in your .env file.",
        )

    return Anthropic(
        api_key=api_key,
        model=LLM_MODEL,
        # Claudes "Nachdenken" zählt zu diesem Limit, genauso wie die Antwort
        max_tokens=LLM_MAX_NEW_TOKENS,
        # Wie gründlich Claude an einer Anfrage arbeitet (siehe Challenges)
        additional_kwargs={"output_config": {"effort": LLM_EFFORT}},
    )


def get_embedding_model() -> HuggingFaceEmbedding:
    """Erstellt das HuggingFace-Embedding-Modell und gibt es zurück."""

    # Cache-Ordner anlegen, falls er noch nicht existiert
    EMBEDDING_CACHE_PATH.mkdir(parents=True, exist_ok=True)

    return HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL_NAME,
        cache_folder=EMBEDDING_CACHE_PATH.as_posix(),
    )
