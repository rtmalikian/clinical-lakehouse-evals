"""Medallion transforms: bronze -> silver -> gold, quarantine, Delta features."""

import pandas as pd

from clinical_lakehouse.config import GOLD, SILVER
from clinical_lakehouse.redaction import contains_phi


def test_silver_dates_parsed_and_deduped(built):
    config, layer, _ = built
    silver = layer.read(config.table_path(SILVER, "encounters"))
    assert silver["encounter_date"].notna().all()
    assert silver["encounter_id"].is_unique


def test_bad_dates_quarantined_not_dropped(built):
    config, layer, result = built
    quarantine = layer.read(config.table_path(SILVER, "encounters_quarantine"))
    assert len(quarantine) == result.quarantine["silver.encounters_quarantine"]
    assert len(quarantine) > 0  # the generator injects impossible dates
    assert (quarantine["quarantine_reason"] == "unparseable encounter_date").all()


def test_silver_notes_have_no_phi(built):
    config, layer, _ = built
    notes = layer.read(config.table_path(SILVER, "notes"))
    assert not notes["note_text"].map(contains_phi).any()


def test_gold_extractions_grounded(built):
    config, layer, _ = built
    gold = layer.read(config.table_path(GOLD, "extracted_entities"))
    assert len(gold) > 0
    assert gold["groundedness"].mean() >= 0.95
    assert set(gold["model_route"]) <= {"primary:v2", "fallback:v1"}


def test_delta_time_travel_and_merge(built):
    config, layer, _ = built
    path = config.table_path(SILVER, "encounters")
    before = layer.read(path)
    history = layer.history(path)
    assert len(history) >= 1

    update = before.head(1).copy()
    update["department"] = "cardiology"
    layer.merge_upsert(update, path, key="encounter_id")
    after = layer.read(path)
    assert len(after) == len(before)
    row = after[after["encounter_id"] == update.iloc[0]["encounter_id"]]
    assert row.iloc[0]["department"] == "cardiology"

    v0 = layer.read(path, version=0)
    assert len(v0) == len(before)


def test_catalog_lineage(built):
    config, _layer, _ = built
    from clinical_lakehouse.catalog import Catalog

    catalog = Catalog(config.root)
    gold = catalog.get("clinical_dev.gold.extracted_entities")
    assert gold is not None
    assert "clinical_dev.silver.notes" in gold.inputs
    assert "clinical_dev.bronze.notes" in catalog.lineage("clinical_dev.gold.extracted_entities")
