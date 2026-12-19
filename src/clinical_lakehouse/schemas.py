"""Validated schemas for every layer.

Bronze keeps raw records; silver enforces these models on write; extraction
output must validate against :class:`ExtractedEntities` or it is quarantined.
"""

from __future__ import annotations

from datetime import date
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class EncounterType(str, Enum):
    INPATIENT = "inpatient"
    OUTPATIENT = "outpatient"
    EMERGENCY = "emergency"
    TELEHEALTH = "telehealth"


class Encounter(BaseModel):
    encounter_id: str
    patient_id: str  # synthetic identifier, e.g. SYN-P-0001
    encounter_date: date
    encounter_type: EncounterType
    department: str
    attending_id: str

    @field_validator("encounter_id", "patient_id")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("identifier must be non-empty")
        return v


class ClinicalNote(BaseModel):
    note_id: str
    encounter_id: str
    note_text: str
    author_id: str


class Diagnosis(BaseModel):
    code: str = Field(pattern=r"^[A-Z][0-9]{2}(\.[0-9]{1,2})?$")  # ICD-10-like
    label: str
    negated: bool = False
    citation: str  # verbatim span from the source note that supports this entity
    confidence: float = Field(ge=0.0, le=1.0)


class Medication(BaseModel):
    name: str
    dose_mg: float | None = None
    citation: str
    confidence: float = Field(ge=0.0, le=1.0)


class LabResult(BaseModel):
    test: str
    value: float
    unit: str
    citation: str
    confidence: float = Field(ge=0.0, le=1.0)


class ExtractedEntities(BaseModel):
    """Structured extraction output for one note. Free text is not accepted."""

    note_id: str
    encounter_id: str
    diagnoses: list[Diagnosis] = []
    medications: list[Medication] = []
    labs: list[LabResult] = []
    extractor_version: str
    model_route: str  # which extractor actually ran (primary or fallback)


class GroundTruth(BaseModel):
    """Generator-known truth for the eval dataset. Never fed to extraction."""

    note_id: str
    diagnoses: list[str] = []  # positive (non-negated) ICD-10-like codes
    medications: list[str] = []  # medication names, lower-cased
    labs: list[str] = []  # lab test names


class CheckResult(BaseModel):
    check_id: str
    table: str
    check_name: str
    passed: bool
    failed_rows: int
    detail: str


class AgentProposal(BaseModel):
    proposal_id: str
    check_id: str
    action: str  # e.g. impute_encounter_type, normalize_dates, drop_duplicates
    rationale: str
    affected_rows: int
    status: str = "pending"  # pending | approved | rejected | applied | escalated


class ApprovalRecord(BaseModel):
    proposal_id: str
    reviewer: str
    decision: str  # approved | rejected
    rationale: str
    decided_at: str  # ISO timestamp


class AuditEvent(BaseModel):
    event_id: str
    stage: str  # bronze_ingest | silver_clean | extraction | eval | agent | approval
    actor: str  # system | agent:dq-agent | human:<reviewer>
    action: str
    table: str
    rows_affected: int
    detail: str
    occurred_at: str  # ISO timestamp
