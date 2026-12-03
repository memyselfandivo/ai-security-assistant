import os

from dotenv import load_dotenv
from llama_index.llms.anthropic import Anthropic
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms.base import LlamaIndexLLMWrapper

from evaluation.evaluation_config import (
    EVALUATION_EMBEDDING_CACHE_PATH,
    EVALUATION_EMBEDDING_MODEL_NAME,
    EVALUATION_LLM_EFFORT,
    EVALUATION_LLM_MAX_NEW_TOKENS,
    EVALUATION_LLM_MODEL,
)

# Umgebungsvariablen aus der .env-Datei laden
load_dotenv()


def initialise_evaluation_llm() -> Anthropic:
    """Erstellt das Judge-LLM mit den Einstellungen aus evaluation_config.py."""

    api_key: str | None = os.getenv("ANTHROPIC_API_KEY")

    # Fehlt der Key, brechen wir mit einer verständlichen Meldung ab
    if not api_key:
        raise ValueError(
            "ANTHROPIC_API_KEY not found. "
            "Make sure it's set in your .env file."
        )

    return Anthropic(
        api_key=api_key,
        model=EVALUATION_LLM_MODEL,
        max_tokens=EVALUATION_LLM_MAX_NEW_TOKENS,
        additional_kwargs={"output_config": {"effort": EVALUATION_LLM_EFFORT}},
    )


def load_ragas_models(
) -> tuple[LlamaIndexLLMWrapper, HuggingFaceEmbeddings]:
    """Lädt das LLM und das Embedding-Modell für die Ragas-Evaluation."""

    print("--- 🧠 Loading Ragas LLM and Embeddings ---")

    llm_for_evaluation: Anthropic = initialise_evaluation_llm()

    # LlamaIndex-LLM "verpacken", damit Ragas damit umgehen kann.
    # bypass_temperature: Aktuelle Claude-Modelle lehnen den
    # temperature-Wert ab, den Ragas sonst mitschickt.
    ragas_llm = LlamaIndexLLMWrapper(
        llm=llm_for_evaluation,
        bypass_temperature=True,
    )

    # Embedding-Modell, das Ragas für seine Metriken nutzt
    ragas_embeddings = HuggingFaceEmbeddings(
        model=EVALUATION_EMBEDDING_MODEL_NAME,
        cache_folder=EVALUATION_EMBEDDING_CACHE_PATH.as_posix(),
    )

    return ragas_llm, ragas_embeddings
