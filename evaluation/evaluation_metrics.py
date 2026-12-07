"""
Eigene Metrik für die Antwortqualität: "Kernaussagen abgedeckt".

Warum nicht answer_correctness? Sie bestraft jede Aussage der Antwort, die
nicht in der Musterantwort steht. Unser Chatbot darf aber bewusst
allgemeine Schutztipps ergänzen (Produktentscheidung). Diese Tipps senken
answer_correctness, obwohl die Antwort gut ist.

Warum nicht FactualCorrectness(mode="recall") aus Ragas? Laut Quellcode
(ragas 0.3.3) zählt sie oben die belegten Aussagen der ANTWORT und unten
zusätzlich die fehlenden Aussagen der MUSTERANTWORT. Das mischt zwei
Zählweisen: Lange Antworten mit vielen Wiederholungen bekommen bessere
Noten.

Diese Metrik fragt nur: Welcher Anteil der Kernaussagen der Musterantwort
steht in der Antwort? Zusätzliche Tipps kosten nichts.

Die Kernaussagen kommen von Hand aus evaluation_questions.py (KERNAUSSAGEN).
Nur wenn eine Frage dort fehlt, zerlegt der Judge die Musterantwort selbst.
Das war die erste Fassung, aber sie zählte Details mehrfach und schwankte
von Lauf zu Lauf (Diagnose-Lauf 2026-12-07_17-03-13).
"""

from dataclasses import dataclass, field

from langchain_core.callbacks import Callbacks
from ragas.dataset_schema import SingleTurnSample
from ragas.metrics._factual_correctness import FactualCorrectness
from ragas.metrics._faithfulness import NLIStatementInput

# Zusatz zur Prüf-Anweisung des Judges (ergänzt 2026-12-07 nach dem
# Referenzlauf 2026-12-07_20-25-34). Die Ragas-Anweisung sagt nur "direkt
# ableitbar". Ohne diese Regeln las der Judge "oder" und "etwa" wie "und"
# und verlangte jede genannte Möglichkeit (F7, F11, F17, F19, F21).
# Auf Englisch, weil auch die übrige Anweisung von Ragas englisch ist.
EXTRA_NLI_RULES: str = (
    "\n\nAdditional rules for reading the statements (they are written in German):"
    "\n- 'oder' (or): the statement is supported if at least one of the "
    "alternatives is supported."
    "\n- Lists introduced by 'etwa', 'z. B.' or 'wie' (for example, such as) "
    "are examples: the statement is supported if its main point and at least "
    "one of the examples are supported."
    "\n- A paraphrase with the same meaning counts as supported. Content that "
    "is missing from the context still counts as not supported."
)


@dataclass
class ReferenceClaimCoverage(FactualCorrectness):
    """
    Anteil der Aussagen aus der Musterantwort, die die Antwort belegt.

    Erbt von FactualCorrectness, um deren zwei Prompts wiederzuverwenden:
    1. Musterantwort in einzelne Aussagen zerlegen
    2. Jede Aussage gegen die Antwort prüfen (belegt ja/nein)
    """

    name: str = "kernaussagen_abgedeckt"

    # Von Hand festgelegte Kernaussagen: Musterantwort -> Liste der Aussagen.
    # Wird in evaluation_config.py aus KERNAUSSAGEN befüllt. Hat eine
    # Musterantwort hier einen Eintrag, entfällt die automatische Zerlegung.
    fixed_claims: dict[str, list[str]] = field(default_factory=dict, repr=False)

    # Ersatzweg ohne feste Aussagen: Merkt sich die zerlegten Musterantworten. Werden mehrere Läufe in
    # einem Aufruf bewertet, nutzen alle dieselben Aussagen: gleicher
    # Maßstab für alle Läufe und ein Judge-Aufruf weniger pro Frage.
    _claims_cache: dict[str, list[str]] = field(default_factory=dict, repr=False)

    # Zwischenschritte jeder Bewertung, damit man eine Note nachprüfen kann:
    # Schlüssel (Musterantwort, Antwort) -> Liste aus Aussage, Urteil, Begründung
    _details: dict[tuple[str, str], list[dict[str, object]]] = field(
        default_factory=dict, repr=False,
    )

    def __post_init__(self) -> None:
        # Erst die Einrichtung von FactualCorrectness (Beispiele, Prüfungen)
        super().__post_init__()
        # Dann die Zusatzregeln anhängen. nli_prompt ist ein eigenes Objekt
        # pro Metrik (default_factory): Faithfulness & Co. bleiben unberührt.
        # Die Abfrage verhindert ein doppeltes Anhängen.
        if EXTRA_NLI_RULES not in self.nli_prompt.instruction:
            self.nli_prompt.instruction += EXTRA_NLI_RULES

    def details_for(self, reference: str, response: str) -> list[dict[str, object]]:
        """Aussagen und Urteile zur Bewertung dieser Antwort (leer, falls unbekannt)."""
        return self._details.get((reference, response), [])

    async def _single_turn_ascore(
        self, sample: SingleTurnSample, callbacks: Callbacks
    ) -> float:
        if self.llm is None:
            raise ValueError("Für kernaussagen_abgedeckt fehlt das Judge-LLM.")
        if not sample.reference or not sample.response:
            raise ValueError("Musterantwort oder Antwort ist leer.")

        reference: str = sample.reference

        # Schritt 1: Kernaussagen holen. Zuerst die von Hand festgelegten,
        # sonst die Musterantwort zerlegen (oder aus dem Zwischenspeicher)
        claims: list[str]
        if reference in self.fixed_claims:
            claims = self.fixed_claims[reference]
        else:
            if reference not in self._claims_cache:
                decomposed: list[str] = await self.decompose_claims(reference, callbacks)
                # Leere Liste nicht speichern und nicht als Note 0 werten:
                # Das wäre ein Fehler des Judges, kein Fehler der Antwort
                if not decomposed:
                    raise ValueError("Judge hat die Musterantwort in 0 Aussagen zerlegt.")
                self._claims_cache[reference] = decomposed
            claims = self._claims_cache[reference]

        # Schritt 2: Jede Aussage gegen die Antwort prüfen. Direkt über den
        # Prompt statt über verify_claims(), denn verify_claims() wirft die
        # Begründungen des Judges weg. context = das, was als Beleg dient,
        # hier die Antwort des Chatbots.
        judged = await self.nli_prompt.generate(
            data=NLIStatementInput(context=sample.response, statements=claims),
            llm=self.llm,
            callbacks=callbacks,
        )

        # Lässt der Judge Aussagen aus, wäre die Note verfälscht. Ein Fehler
        # löst stattdessen einen neuen Versuch aus (EVALUATION_MAX_RETRIES).
        if len(judged.statements) != len(claims):
            raise ValueError(
                f"Judge hat {len(judged.statements)} statt {len(claims)} Aussagen geprüft."
            )

        details: list[dict[str, object]] = [
            {"aussage": claim, "belegt": int(item.verdict), "begruendung": item.reason}
            for claim, item in zip(claims, judged.statements)
        ]
        self._details[(reference, sample.response)] = details

        covered: int = sum(item["belegt"] for item in details)
        return round(covered / len(details), 2)
