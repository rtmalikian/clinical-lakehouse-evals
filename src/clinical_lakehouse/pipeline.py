"""Medallion pipeline: bronze -> silver -> gold.

Bronze lands raw synthetic records. Silver enforces schemas, parses dates,
deduplicates, and redacts PHI (failures go to quarantine tables, never
silently dropped). Gold builds encounter features, runs structured
extraction with citation grounding, and materializes the eval dataset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from . import extraction as extraction_mod
from .catalog import Catalog, TableRecord
from .config import BRONZE, GOLD, OPS, SILVER, LakehouseConfig, table_id
from .lakehouse import DeltaLayer
from .observability import AuditLog
from .quality import run_checks
from .redaction import contains_phi, redact
from .retrieval import TfidfIndex
from .schemas import CheckResult
from .synthetic import generate


@dataclass
class PipelineResult:
    engine: str
    counts: dict[str, int]
    checks: list[CheckResult]
    quarantine: dict[str, int]


def _parse_date(value: str) -> str | None:
    for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
        try:
            return pd.to_datetime(value, format=fmt).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            continue
    return None


class Pipeline:
    def __init__(self, config: LakehouseConfig, layer: DeltaLayer) -> None:
        self.config = config
        self.layer = layer
        self.catalog = Catalog(config.root)
        self.audit = AuditLog()

    # -- helpers ---------------------------------------------------------
    def _write(self, schema: str, table: str, df: pd.DataFrame, description: str,
               inputs: list[str], tags: dict[str, str] | None = None) -> None:
        path = self.config.table_path(schema, table)
        self.layer.write(df, path)
        self.catalog.register(
            TableRecord(
                table_id=table_id(schema, table),
                path=str(path),
                description=description,
                tags=tags or {"layer": schema},
                inputs=inputs,
                row_count=len(df),
            )
        )

    def read(self, schema: str, table: str) -> pd.DataFrame:
        return self.layer.read(self.config.table_path(schema, table))

    # -- stages ----------------------------------------------------------
    def run(self) -> PipelineResult:
        data = generate(seed=self.config.seed, n_encounters=self.config.n_encounters)
        counts: dict[str, int] = {}
        quarantine: dict[str, int] = {}

        # Bronze: raw landing, exactly as generated
        bronze_enc = pd.DataFrame(data.encounters)
        bronze_notes = pd.DataFrame(data.notes)
        self._write(BRONZE, "encounters", bronze_enc, "Raw synthetic encounters", [])
        self._write(BRONZE, "notes", bronze_notes, "Raw synthetic clinical notes", [])
        counts["bronze.encounters"] = len(bronze_enc)
        counts["bronze.notes"] = len(bronze_notes)
        self.audit.log("bronze_ingest", "system", "land_raw", table_id(BRONZE, "encounters"),
                       len(bronze_enc), "synthetic encounters landed")

        # Silver encounters: parse dates, dedupe, quarantine unparseable
        enc = bronze_enc.copy()
        enc["encounter_date_parsed"] = enc["encounter_date"].map(_parse_date)
        bad_dates = enc[enc["encounter_date_parsed"].isna()].copy()
        bad_dates["quarantine_reason"] = "unparseable encounter_date"
        enc = enc[enc["encounter_date_parsed"].notna()].copy()
        enc["encounter_date"] = enc["encounter_date_parsed"]
        enc = enc.drop(columns=["encounter_date_parsed"])
        dupes = enc[enc.duplicated(subset=["encounter_id"], keep=False)].copy()
        enc = enc.drop_duplicates(subset=["encounter_id"], keep="first")
        # Missing encounter_type stays null here: the DQ agent proposes the fix.
        enc["encounter_type"] = enc["encounter_type"].replace("", None)
        silver_enc = enc.reset_index(drop=True)
        quarantine_enc = pd.concat(
            [bad_dates.drop(columns=["encounter_date_parsed"], errors="ignore")],
            ignore_index=True,
        ) if len(bad_dates) else pd.DataFrame(
            columns=list(bronze_enc.columns) + ["quarantine_reason"]
        )
        self._write(SILVER, "encounters", silver_enc, "Cleaned encounters, dates parsed, deduped",
                    [table_id(BRONZE, "encounters")])
        self._write(SILVER, "encounters_quarantine", quarantine_enc,
                    "Encounters failing silver schema checks", [table_id(BRONZE, "encounters")])
        counts["silver.encounters"] = len(silver_enc)
        quarantine["silver.encounters_quarantine"] = len(quarantine_enc)
        quarantine["duplicates_removed"] = len(dupes)
        self.audit.log("silver_clean", "system", "clean_encounters", table_id(SILVER, "encounters"),
                       len(silver_enc), f"{len(quarantine_enc)} quarantined, {len(dupes)} duplicate rows removed")

        # Silver notes: redact PHI, quarantine leaks
        note_rows, leak_rows = [], []
        for row in data.notes:
            redacted, matched = redact(row["note_text"])
            out = dict(row)
            out["note_text"] = redacted
            out["redactions_applied"] = ",".join(matched)
            if contains_phi(redacted):
                out["quarantine_reason"] = "phi_survived_redaction"
                leak_rows.append(out)
            else:
                note_rows.append(out)
        silver_notes = pd.DataFrame(note_rows)
        quarantine_notes = pd.DataFrame(leak_rows) if leak_rows else pd.DataFrame(
            columns=list(silver_notes.columns) + ["quarantine_reason"]
        )
        self._write(SILVER, "notes", silver_notes, "PHI-redacted clinical notes",
                    [table_id(BRONZE, "notes")], tags={"layer": SILVER, "pii": "redacted"})
        self._write(SILVER, "notes_quarantine", quarantine_notes,
                    "Notes quarantined by the PHI guardrail", [table_id(BRONZE, "notes")])
        counts["silver.notes"] = len(silver_notes)
        quarantine["silver.notes_quarantine"] = len(quarantine_notes)
        self.audit.log("silver_clean", "system", "redact_notes", table_id(SILVER, "notes"),
                       len(silver_notes), f"{len(quarantine_notes)} quarantined for PHI leakage")

        # Data-quality checks over silver
        checks = run_checks(silver_enc, silver_notes)
        checks_df = pd.DataFrame([c.model_dump() for c in checks])
        self._write(OPS, "quality_checks", checks_df, "Silver data-quality check results",
                    [table_id(SILVER, "encounters"), table_id(SILVER, "notes")])
        failed = sum(1 for c in checks if not c.passed)
        self.audit.log("quality", "system", "run_checks", table_id(OPS, "quality_checks"),
                       len(checks), f"{failed} checks failed")

        # Gold: encounter features
        note_counts = silver_notes.groupby("encounter_id").size().rename("note_count")
        features = silver_enc.set_index("encounter_id").join(note_counts).reset_index()
        features["note_count"] = features["note_count"].fillna(0).astype(int)
        features["has_missing_type"] = features["encounter_type"].isna()
        self._write(GOLD, "encounter_features", features, "Encounter-level features for analytics",
                    [table_id(SILVER, "encounters"), table_id(SILVER, "notes")])
        counts["gold.encounter_features"] = len(features)

        # Gold: structured extraction (primary extractor + routing)
        index = TfidfIndex({r["note_id"]: r["note_text"] for r in note_rows})
        extraction_rows, extraction_quarantine = [], []
        for row in note_rows:
            try:
                entities, route = extraction_mod.extract_with_routing(
                    row["note_id"], row["encounter_id"], row["note_text"], index,
                    primary=self.config.primary_extractor,
                    fallback=self.config.fallback_extractor,
                )
                extraction_rows.append(
                    {
                        "note_id": entities.note_id,
                        "encounter_id": entities.encounter_id,
                        "extractor_version": entities.extractor_version,
                        "model_route": route,
                        "diagnoses": json.dumps([d.model_dump() for d in entities.diagnoses]),
                        "medications": json.dumps([m.model_dump() for m in entities.medications]),
                        "labs": json.dumps([lab.model_dump() for lab in entities.labs]),
                        "groundedness": extraction_mod.groundedness(entities, row["note_text"]),
                    }
                )
            except Exception as exc:  # validation / grounding failure -> quarantine
                extraction_quarantine.append(
                    {"note_id": row["note_id"], "encounter_id": row["encounter_id"],
                     "quarantine_reason": str(exc)}
                )
        gold_extractions = pd.DataFrame(extraction_rows)
        gold_quarantine = pd.DataFrame(extraction_quarantine) if extraction_quarantine else pd.DataFrame(
            columns=["note_id", "encounter_id", "quarantine_reason"]
        )
        self._write(GOLD, "extracted_entities", gold_extractions,
                    "Validated structured extractions with citations", [table_id(SILVER, "notes")])
        self._write(GOLD, "extraction_quarantine", gold_quarantine,
                    "Extractions failing validation or grounding", [table_id(SILVER, "notes")])
        counts["gold.extracted_entities"] = len(gold_extractions)
        quarantine["gold.extraction_quarantine"] = len(gold_quarantine)
        self.audit.log("extraction", "system", "extract_entities", table_id(GOLD, "extracted_entities"),
                       len(gold_extractions), f"{len(gold_quarantine)} quarantined")

        # Gold: eval dataset (ground truth kept apart from extraction inputs)
        eval_labels = pd.DataFrame(
            [
                {
                    "note_id": t["note_id"],
                    "diagnoses": json.dumps(t["diagnoses"]),
                    "medications": json.dumps(t["medications"]),
                    "labs": json.dumps(t["labs"]),
                }
                for t in data.ground_truth
            ]
        )
        self._write(GOLD, "eval_labels", eval_labels,
                    "Generator ground truth for evaluation only", [table_id(BRONZE, "notes")],
                    tags={"layer": GOLD, "purpose": "evaluation"})
        counts["gold.eval_labels"] = len(eval_labels)

        # Ops: audit trail
        self._write(OPS, "audit_events", self.audit.to_frame(), "Pipeline audit trail", [])
        counts["ops.audit_events"] = len(self.audit.events)

        return PipelineResult(
            engine=self.layer.name, counts=counts, checks=checks, quarantine=quarantine
        )
