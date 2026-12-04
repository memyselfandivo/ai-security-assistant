"""
Liest die Dokumente aus dem data-Ordner ein.

Chatbot UND Evaluation nutzen diese Datei. So arbeiten beide garantiert
mit denselben Dokumenten.

Version 1: SimpleDirectoryReader, jede Datei 1:1 als Text (altes Verhalten).
Version 2: Jede Datei wird an ihren "## "-Überschriften zerlegt.
           Hilfsabschnitte (Suchbegriffe, interne Verweise) werden zu
           Metadaten oder entfernt, damit sie keine eigenen Chunks bilden.
"""

import re
from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_index.core.schema import Document

from src.config import DATA_PATH, DOCUMENT_LOADER_VERSION


# --- Abschnitte, die nur beim FINDEN helfen ---
# Sie wandern in die Metadaten jedes Chunks: Die Suche sieht sie,
# Claude nicht.
SEARCH_ONLY_SECTIONS: set[str] = {"Typische Fragen", "Auch gesucht als"}

# --- Abschnitte, die weder Suche noch Claude brauchen ---
# Sie enthalten nur Dokument-IDs und interne Hinweise für die Datenpflege.
REMOVED_SECTIONS: set[str] = {"Anlass", "Passende Anleitungen", "Verwendung im Bot"}

# Dateitypen, die eingelesen werden
SUPPORTED_SUFFIXES: set[str] = {".txt", ".md"}

# Eine Zeile, die mit "## " beginnt, startet einen neuen Abschnitt.
# re.MULTILINE: ^ passt am Anfang JEDER Zeile, nicht nur am Textanfang.
SECTION_HEADING_PATTERN: re.Pattern[str] = re.compile(r"^## +(.+?)\s*$", re.MULTILINE)


def _split_into_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """
    Zerlegt einen Text in den Kopf (alles vor dem ersten "## ") und
    eine Liste aus (Überschrift, Abschnitt inkl. Überschriftzeile).
    """

    headings: list[re.Match[str]] = list(SECTION_HEADING_PATTERN.finditer(text))

    # Ohne "## "-Überschriften ist der ganze Text der Kopf
    if not headings:
        return text, []

    head: str = text[: headings[0].start()]
    sections: list[tuple[str, str]] = []
    for position, heading in enumerate(headings):
        # Ein Abschnitt reicht bis zur nächsten Überschrift oder bis zum Textende
        end: int = (
            headings[position + 1].start()
            if position + 1 < len(headings)
            else len(text)
        )
        sections.append((heading.group(1), text[heading.start():end]))
    return head, sections


def _section_body_as_line(section: str) -> str:
    """
    Macht aus einem Abschnitt eine kompakte Zeile für die Metadaten:
    Überschrift weg, Aufzählungszeichen weg, Einträge mit "; " verbunden.
    """

    lines: list[str] = section.splitlines()[1:]  # [1:] = ohne Überschriftzeile
    items: list[str] = [line.strip().lstrip("-*").strip() for line in lines]
    return "; ".join(item for item in items if item)


def _build_document(file_path: Path) -> Document | None:
    """Liest eine Datei und baut daraus ein Document mit Metadaten (Version 2)."""

    try:
        text: str = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        # Klare Meldung mit Dateiname statt eines kryptischen Byte-Fehlers
        raise ValueError(
            f"{file_path.name} ist nicht als UTF-8 gespeichert: {error}",
        ) from error

    if not text.strip():
        print(f"⚠️ {file_path.name} ist leer und wird übersprungen.")
        return None

    # Titel = erste Zeile, wenn sie mit "# " beginnt; sonst der Dateiname
    first_line: str = text.lstrip().splitlines()[0]
    if first_line.startswith("# "):
        title: str = first_line[2:].strip()
    else:
        title = file_path.stem
        print(f"⚠️ {file_path.name} hat keine '# '-Titelzeile, nutze den Dateinamen.")

    head, sections = _split_into_sections(text)

    kept_parts: list[str] = [head]
    search_terms: list[str] = []
    for heading, section in sections:
        if heading in SEARCH_ONLY_SECTIONS:
            search_terms.append(_section_body_as_line(section))
        elif heading not in REMOVED_SECTIONS:
            kept_parts.append(section)

    # Dokument-ID = Teil vor dem ersten "_", z. B. "L05"
    document_id: str = file_path.stem.split("_")[0]

    metadata: dict[str, str] = {"titel": title, "dokument": document_id}
    if search_terms:
        metadata["suchbegriffe"] = "; ".join(term for term in search_terms if term)

    return Document(
        # Feste ID statt Zufallszahl: gleiche Datei = gleiche ID
        id_=file_path.stem,
        text="".join(kept_parts).strip(),
        metadata=metadata,
        # Was die SUCHE (das Embedding) nicht sehen soll:
        # Die Dokument-ID ist für die Bedeutung nur Rauschen.
        excluded_embed_metadata_keys=["dokument"],
        # Was CLAUDE nicht sehen soll:
        # Die Suchbegriffe helfen beim Finden, nicht beim Antworten.
        excluded_llm_metadata_keys=["suchbegriffe"],
    )


def _load_documents_v2(data_path: Path) -> list[Document]:
    """Liest alle unterstützten Dateien im Ordner und baut Documents (Version 2)."""

    if not data_path.is_dir():
        raise FileNotFoundError(f"Datenordner nicht gefunden: {data_path}")

    # sorted(): immer dieselbe Reihenfolge, egal wie das Dateisystem sortiert.
    # Versteckte Dateien (z. B. .DS_Store) werden ausgelassen.
    all_files: list[Path] = sorted(
        path for path in data_path.iterdir()
        if path.is_file() and not path.name.startswith(".")
    )
    files: list[Path] = [p for p in all_files if p.suffix in SUPPORTED_SUFFIXES]

    # Andere Dateitypen nicht stillschweigend ignorieren, sondern melden
    for skipped in sorted(set(all_files) - set(files)):
        print(f"⚠️ {skipped.name} wird übersprungen (kein .txt/.md).")

    documents: list[Document] = []
    for file_path in files:
        document: Document | None = _build_document(file_path)
        if document is not None:
            documents.append(document)
    return documents


def load_documents(data_path: Path = DATA_PATH) -> list[Document]:
    """Liest die Dokumente mit der eingestellten Loader-Version ein."""

    if DOCUMENT_LOADER_VERSION == 1:
        # Altes Verhalten. Achtung: hängt den lokalen Dateipfad als
        # Metadatum an, der dann an Embedding und Claude geht.
        documents: list[Document] = SimpleDirectoryReader(
            input_dir=data_path,
        ).load_data()
    else:
        documents = _load_documents_v2(data_path)

    if not documents:
        raise ValueError(f"Keine Dokumente in {data_path} gefunden.")

    print(f"--- {len(documents)} Dokumente geladen (Loader v{DOCUMENT_LOADER_VERSION}) ---")
    return documents
