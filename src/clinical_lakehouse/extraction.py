"""Structured clinical entity extraction with validated schemas.

Two extractor versions simulate a prompt/model upgrade path:

- ``v1`` — baseline phrase matching. Misses abbreviations and treats
  negated mentions as positive findings.
- ``v2`` — abbreviation expansion, negation handling, and lab parsing.
  The eval harness requires v2 to beat v1 by a regression margin.

Both emit :class:`ExtractedEntities` only; output that fails schema
validation or citation grounding is quarantined by the pipeline. A router
runs the primary version and falls back on validation failure, logging the
route taken (model routing + fallback, Databricks Model Serving pattern).
"""

from __future__ import annotations

import re

from .retrieval import TfidfIndex, citation_supported
from .schemas import Diagnosis, ExtractedEntities, LabResult, Medication
from .synthetic import DIAGNOSES, LABS, MEDICATIONS

_NEGATION_CUES = ("denies", "no history of", "no signs of", "no ", "negative for")
_ABBREVIATIONS = {"htn": "I10", "dm2": "E11.9", "hf": "I50.9", "ckd": "N18.9"}


def _find_citation(index: TfidfIndex, note_id: str, query: str, fallback: str) -> str:
    sentence, score = index.best_sentence(note_id, query)
    return sentence if score > 0 else fallback


def _extract_v1(note_id: str, encounter_id: str, text: str, index: TfidfIndex) -> ExtractedEntities:
    lowered = text.lower()
    diagnoses: list[Diagnosis] = []
    for label, code, phrases, _neg in DIAGNOSES:
        for phrase in phrases:
            # v1 only matches full labels, not abbreviations, and ignores negation
            if phrase.lower() == label.lower() and phrase.lower() in lowered:
                diagnoses.append(
                    Diagnosis(
                        code=code,
                        label=label,
                        negated=False,
                        citation=_find_citation(index, note_id, phrase, phrase),
                        confidence=0.7,
                    )
                )
                break
    medications: list[Medication] = []
    for name, _doses in MEDICATIONS:
        m = re.search(rf"{re.escape(name)}\s+(\d+(?:\.\d+)?)\s*mg", lowered)
        if m:
            medications.append(
                Medication(
                    name=name,
                    dose_mg=float(m.group(1)),
                    citation=_find_citation(index, note_id, name, name),
                    confidence=0.75,
                )
            )
    return ExtractedEntities(
        note_id=note_id,
        encounter_id=encounter_id,
        diagnoses=diagnoses,
        medications=medications,
        labs=[],  # v1 does not parse labs
        extractor_version="v1",
        model_route="primary:v1",
    )


def _extract_v2(note_id: str, encounter_id: str, text: str, index: TfidfIndex) -> ExtractedEntities:
    lowered = text.lower()
    diagnoses: list[Diagnosis] = []
    seen: set[str] = set()
    for label, code, phrases, neg_phrases in DIAGNOSES:
        negated_hit = any(p.lower() in lowered for p in neg_phrases)
        positive_phrase = None
        for phrase in phrases:
            if phrase.lower() in lowered:
                positive_phrase = phrase
                break
        if positive_phrase is None:
            for abbr, abbr_code in _ABBREVIATIONS.items():
                if abbr_code == code and re.search(rf"\b{abbr}\b", lowered):
                    positive_phrase = abbr
                    break
        if positive_phrase is None or code in seen:
            continue
        # Negation scope: a negated mention of this diagnosis overrides the
        # bare phrase match (e.g. "denies chest pain" contains "chest pain").
        negated = negated_hit
        if not negated:
            citation = _find_citation(index, note_id, positive_phrase, positive_phrase)
            if any(cue in citation.lower() for cue in _NEGATION_CUES):
                negated = True
        seen.add(code)
        diagnoses.append(
            Diagnosis(
                code=code,
                label=label,
                negated=negated,
                citation=_find_citation(index, note_id, positive_phrase, positive_phrase),
                confidence=0.92,
            )
        )
    medications: list[Medication] = []
    for name, _doses in MEDICATIONS:
        m = re.search(rf"{re.escape(name)}\s+(\d+(?:\.\d+)?)\s*mg", lowered)
        if m:
            medications.append(
                Medication(
                    name=name,
                    dose_mg=float(m.group(1)),
                    citation=_find_citation(index, note_id, name, name),
                    confidence=0.95,
                )
            )
    labs: list[LabResult] = []
    for test, unit, _range in LABS:
        m = re.search(rf"{re.escape(test)}\s+(\d+(?:\.\d+)?)\s*{re.escape(unit)}", text)
        if m:
            labs.append(
                LabResult(
                    test=test,
                    value=float(m.group(1)),
                    unit=unit,
                    citation=_find_citation(index, note_id, test, test),
                    confidence=0.95,
                )
            )
    return ExtractedEntities(
        note_id=note_id,
        encounter_id=encounter_id,
        diagnoses=diagnoses,
        medications=medications,
        labs=labs,
        extractor_version="v2",
        model_route="primary:v2",
    )


_EXTRACTORS = {"v1": _extract_v1, "v2": _extract_v2}


def extract(
    note_id: str,
    encounter_id: str,
    text: str,
    index: TfidfIndex,
    version: str,
) -> ExtractedEntities:
    return _EXTRACTORS[version](note_id, encounter_id, text, index)


def groundedness(entities: ExtractedEntities, source_text: str) -> float:
    """Share of entities whose citation occurs verbatim in the source note."""
    citations = (
        [d.citation for d in entities.diagnoses]
        + [m.citation for m in entities.medications]
        + [lab.citation for lab in entities.labs]
    )
    if not citations:
        return 1.0
    supported = sum(1 for c in citations if citation_supported(c, source_text))
    return supported / len(citations)


def extract_with_routing(
    note_id: str,
    encounter_id: str,
    text: str,
    index: TfidfIndex,
    primary: str = "v2",
    fallback: str = "v1",
) -> tuple[ExtractedEntities, str]:
    """Run the primary extractor; fall back if its output is ungrounded.

    Returns (entities, route_taken). Raises ValueError if both fail
    grounding, which the pipeline routes to the quarantine table.
    """
    result = extract(note_id, encounter_id, text, index, primary)
    if groundedness(result, text) >= 0.5:
        return result, f"primary:{primary}"
    result = extract(note_id, encounter_id, text, index, fallback)
    result.model_route = f"fallback:{fallback}"
    if groundedness(result, text) >= 0.5:
        return result, f"fallback:{fallback}"
    raise ValueError(f"extraction ungrounded for note {note_id} on both routes")
