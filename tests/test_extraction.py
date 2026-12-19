"""Structured extraction: schema validation, negation, grounding, routing."""

import pytest
from pydantic import ValidationError

from clinical_lakehouse.extraction import extract, extract_with_routing, groundedness
from clinical_lakehouse.retrieval import TfidfIndex, citation_supported
from clinical_lakehouse.schemas import Diagnosis

NOTE = (
    "Assessment: HTN. Patient denies chest pain. Continue lisinopril 10 mg daily. "
    "HbA1c 7.4 %."
)


def _index() -> TfidfIndex:
    return TfidfIndex({"NOTE-1": NOTE})


def test_v2_expands_abbreviations_and_handles_negation():
    entities = extract("NOTE-1", "ENC-1", NOTE, _index(), "v2")
    positive = {d.code for d in entities.diagnoses if not d.negated}
    negated = {d.code for d in entities.diagnoses if d.negated}
    assert "I10" in positive  # HTN expanded
    assert "R07.9" in negated  # chest pain denied, not a positive finding
    assert {m.name for m in entities.medications} == {"lisinopril"}
    assert {lab.test for lab in entities.labs} == {"HbA1c"}


def test_v1_misses_abbreviation_and_negation():
    entities = extract("NOTE-1", "ENC-1", NOTE, _index(), "v1")
    positive = {d.code for d in entities.diagnoses if not d.negated}
    assert "I10" not in positive  # v1 cannot expand HTN
    assert entities.labs == []  # v1 does not parse labs


def test_citations_are_verbatim():
    entities = extract("NOTE-1", "ENC-1", NOTE, _index(), "v2")
    assert groundedness(entities, NOTE) == 1.0
    for d in entities.diagnoses:
        assert citation_supported(d.citation, NOTE)


def test_schema_rejects_bad_code_and_confidence():
    with pytest.raises(ValidationError):
        Diagnosis(code="not-a-code", label="x", citation="y", confidence=0.5)
    with pytest.raises(ValidationError):
        Diagnosis(code="I10", label="x", citation="y", confidence=1.5)


def test_routing_reports_primary():
    entities, route = extract_with_routing("NOTE-1", "ENC-1", NOTE, _index())
    assert route == "primary:v2"
    assert entities.model_route == "primary:v2"
