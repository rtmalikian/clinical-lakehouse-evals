"""Configuration: catalog layout, thresholds, and model routing.

Table names use three-part Unity-Catalog-style identifiers
(catalog.schema.table). Locally each table is a Delta Lake directory under
``<lakehouse_root>/<catalog>/<schema>/<table>``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

CATALOG = "clinical_dev"

# Medallion schemas (Unity Catalog schema equivalents)
BRONZE = "bronze"
SILVER = "silver"
GOLD = "gold"
OPS = "ops"  # audit, approvals, metrics — the governance layer


def table_id(schema: str, table: str) -> str:
    return f"{CATALOG}.{schema}.{table}"


@dataclass(frozen=True)
class EvalThresholds:
    """Pass/fail gates enforced by the eval harness and tests."""

    min_entity_f1: float = 0.85
    min_groundedness: float = 0.95  # share of extracted entities with a verified citation
    max_phi_leakage_rate: float = 0.0  # any PHI token surviving redaction fails the run
    min_regression_gain: float = 0.05  # v2 F1 must beat v1 F1 by at least this margin
    min_extraction_coverage: float = 0.90  # share of notes producing a valid extraction


@dataclass(frozen=True)
class LakehouseConfig:
    root: Path = field(
        default_factory=lambda: Path(os.environ.get("LAKEHOUSE_ROOT", "lakehouse"))
    )
    engine: str = field(default_factory=lambda: os.environ.get("LAKEHOUSE_ENGINE", "auto"))
    seed: int = 42
    n_encounters: int = 240
    thresholds: EvalThresholds = EvalThresholds()
    # Model routing: primary extractor version, with fallback on validation failure.
    primary_extractor: str = "v2"
    fallback_extractor: str = "v1"

    def table_path(self, schema: str, table: str) -> Path:
        return self.root / CATALOG / schema / table
