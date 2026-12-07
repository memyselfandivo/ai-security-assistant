"""
Erkennt, ob ein gespeicherter Index noch zu den Daten passt.

Problem: Ein Index wird einmal gebaut und danach nur noch geladen. Ändert
sich danach eine Datei in data/ (oder die Chunk-Größe, das Modell ...),
würde der alte Index still weiterbenutzt.

Lösung: Beim Bauen wird ein "Fingerabdruck" im Index-Ordner gespeichert.
Das ist eine Prüfsumme über alle Dateien in data/ und die Einstellungen.
Beim Laden wird er neu berechnet und verglichen. Passt er nicht mehr,
wird der Index neu gebaut.

Chatbot UND Evaluation nutzen diese Datei.
"""

import hashlib
import json
from pathlib import Path

from src.config import DATA_PATH, DOCUMENT_LOADER_VERSION

# Liegt im Index-Ordner neben den Dateien von LlamaIndex
FINGERPRINT_FILE_NAME: str = "data_fingerprint.json"


def index_settings(embedding_model_name: str, chunk_size: int, chunk_overlap: int) -> dict[str, object]:
    """
    Alles außer den Daten, wovon der Inhalt eines Index abhängt.
    Eine gemeinsame Funktion für Chatbot und Evaluation, damit beide
    dieselben Einstellungen gleich beschreiben.
    """

    return {
        "embedding_model": embedding_model_name,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "loader_version": DOCUMENT_LOADER_VERSION,
    }


def compute_fingerprint(settings: dict[str, object], data_path: Path = DATA_PATH) -> str:
    """
    Berechnet eine Prüfsumme (SHA-256) über alle Dateien in data/ und die
    übergebenen Einstellungen. Ändert sich ein einziges Zeichen, ändert
    sich die ganze Prüfsumme.
    """

    if not data_path.is_dir():
        raise FileNotFoundError(f"Datenordner nicht gefunden: {data_path}")

    digest = hashlib.sha256()

    # Einstellungen zuerst; sort_keys: gleiche Einstellungen = gleicher Text
    digest.update(json.dumps(settings, sort_keys=True).encode("utf-8"))

    # sorted(): immer dieselbe Reihenfolge. Versteckte Dateien (.DS_Store)
    # zählen nicht, sie ändern sich ohne inhaltlichen Grund.
    files: list[Path] = sorted(
        path for path in data_path.iterdir()
        if path.is_file() and not path.name.startswith(".")
    )
    for path in files:
        # Name UND Inhalt: Auch Umbenennen ergibt einen neuen Fingerabdruck.
        # Das Nullbyte trennt die Teile, damit "ab"+"c" nicht wie "a"+"bc" zählt.
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(path.read_bytes() + b"\0")

    return digest.hexdigest()


def fingerprint_matches(index_dir: Path, fingerprint: str) -> bool:
    """True, wenn im Index-Ordner genau dieser Fingerabdruck gespeichert ist."""

    path: Path = index_dir / FINGERPRINT_FILE_NAME

    # Fehlt die Datei (z. B. bei Indizes von vor dieser Prüfung), ist
    # unklar, aus welchen Daten der Index stammt -> lieber neu bauen
    if not path.exists():
        return False

    try:
        stored: dict = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        # Kaputte Datei nicht verschweigen, aber auch nicht abbrechen:
        # Ein Neubau repariert sie
        print(f"⚠️ {path} ist nicht lesbar ({error}), Index wird neu gebaut.")
        return False

    return stored.get("fingerprint") == fingerprint


def save_fingerprint(index_dir: Path, fingerprint: str, settings: dict[str, object]) -> None:
    """
    Speichert den Fingerabdruck im Index-Ordner.
    Erst NACH dem erfolgreichen Speichern des Index aufrufen: Bricht der
    Bau ab, fehlt der Fingerabdruck, und der Index wird beim nächsten
    Start neu gebaut statt halb fertig benutzt.
    """

    # Einstellungen lesbar mitspeichern: So sieht man in der Datei,
    # wofür der Index gebaut wurde
    content: dict[str, object] = {"fingerprint": fingerprint, "settings": settings}
    (index_dir / FINGERPRINT_FILE_NAME).write_text(
        json.dumps(content, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
