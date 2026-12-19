"""Data-quality checks (the local equivalent of Delta Live Tables
expectations / Databricks data-quality monitoring). Each check returns a
structured result the DQ agent can act on.
"""

from __future__ import annotations

import pandas as pd

from .schemas import CheckResult


def run_checks(silver_encounters: pd.DataFrame, silver_notes: pd.DataFrame) -> list[CheckResult]:
    checks: list[CheckResult] = []

    def add(name: str, table: str, failed: int, detail: str) -> None:
        checks.append(
            CheckResult(
                check_id=f"chk-{name}",
                table=table,
                check_name=name,
                passed=failed == 0,
                failed_rows=int(failed),
                detail=detail,
            )
        )

    enc_table = "clinical_dev.silver.encounters"
    note_table = "clinical_dev.silver.notes"

    missing_type = int(silver_encounters["encounter_type"].isna().sum()) if len(silver_encounters) else 0
    add(
        "encounter_type_present",
        enc_table,
        missing_type,
        f"{missing_type} silver encounters missing encounter_type",
    )

    dupes = int(silver_encounters.duplicated(subset=["encounter_id"]).sum()) if len(silver_encounters) else 0
    add("encounter_id_unique", enc_table, dupes, f"{dupes} duplicate encounter_id rows")

    bad_dates = int(silver_encounters["encounter_date"].isna().sum()) if len(silver_encounters) else 0
    add("encounter_date_valid", enc_table, bad_dates, f"{bad_dates} unparseable encounter dates")

    if len(silver_notes) and len(silver_encounters):
        orphans = int((~silver_notes["encounter_id"].isin(set(silver_encounters["encounter_id"]))).sum())
    else:
        orphans = 0
    add("note_encounter_referential", note_table, orphans, f"{orphans} notes without a silver encounter")

    empty_notes = int((silver_notes["note_text"].str.strip() == "").sum()) if len(silver_notes) else 0
    add("note_text_nonempty", note_table, empty_notes, f"{empty_notes} empty notes")

    return checks
