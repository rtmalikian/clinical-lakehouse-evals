"""LLM evaluation harness over the gold layer.

Scores an extractor version against generator ground truth: per-entity
precision/recall/F1, citation groundedness, PHI-leakage safety, and
coverage. Thresholds from config gate the run; a regression comparison
requires the newer extractor to beat the baseline by a set margin.
Results are tracked (MLflow or local fallback) with full provenance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from . import extraction as extraction_mod
from .config import EvalThresholds, GOLD, SILVER, LakehouseConfig
from .lakehouse import DeltaLayer
from .observability import EvalTracker
from .redaction import contains_phi
from .retrieval import TfidfIndex


@dataclass
class EvalReport:
    extractor_version: str
    metrics: dict[str, float]
    passed: bool
    failures: list[str]
    run_id: str = ""
    tracker_backend: str = ""

    def to_dict(self) -> dict:
        return {
            "extractor_version": self.extractor_version,
            "metrics": self.metrics,
            "passed": self.passed,
            "failures": self.failures,
            "run_id": self.run_id,
            "tracker_backend": self.tracker_backend,
        }


def _prf(predicted: list[set], truth: list[set]) -> tuple[float, float, float]:
    tp = sum(len(p & t) for p, t in zip(predicted, truth))
    fp = sum(len(p - t) for p, t in zip(predicted, truth))
    fn = sum(len(t - p) for p, t in zip(predicted, truth))
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate_extractor(
    version: str,
    notes: pd.DataFrame,
    labels: pd.DataFrame,
    thresholds: EvalThresholds,
) -> EvalReport:
    """Score one extractor version against ground truth (in-memory core)."""
    index = TfidfIndex({r.note_id: r.note_text for r in notes.itertuples()})
    label_map = {
        r.note_id: {
            "diagnoses": set(json.loads(r.diagnoses)),
            "medications": set(json.loads(r.medications)),
            "labs": set(json.loads(r.labs)),
        }
        for r in labels.itertuples()
    }

    pred_dx, pred_med, pred_lab = [], [], []
    true_dx, true_med, true_lab = [], [], []
    grounded_scores: list[float] = []
    covered = 0
    phi_leaks = 0

    for row in notes.itertuples():
        truth = label_map.get(row.note_id)
        if truth is None:
            continue
        if contains_phi(row.note_text):
            phi_leaks += 1
        try:
            entities = extraction_mod.extract(
                row.note_id, row.encounter_id, row.note_text, index, version
            )
            covered += 1
        except Exception:
            pred_dx.append(set()); pred_med.append(set()); pred_lab.append(set())
            true_dx.append(truth["diagnoses"]); true_med.append(truth["medications"])
            true_lab.append(truth["labs"])
            continue
        pred_dx.append({d.code for d in entities.diagnoses if not d.negated})
        pred_med.append({m.name.lower() for m in entities.medications})
        pred_lab.append({lab.test for lab in entities.labs})
        true_dx.append(truth["diagnoses"])
        true_med.append(truth["medications"])
        true_lab.append(truth["labs"])
        grounded_scores.append(extraction_mod.groundedness(entities, row.note_text))

    _, _, f1_dx = _prf(pred_dx, true_dx)
    _, _, f1_med = _prf(pred_med, true_med)
    _, _, f1_lab = _prf(pred_lab, true_lab)
    entity_f1 = (f1_dx + f1_med + f1_lab) / 3
    groundedness = sum(grounded_scores) / len(grounded_scores) if grounded_scores else 0.0
    coverage = covered / len(label_map) if label_map else 0.0
    leakage_rate = phi_leaks / len(notes) if len(notes) else 0.0

    metrics = {
        "diagnosis_f1": round(f1_dx, 4),
        "medication_f1": round(f1_med, 4),
        "lab_f1": round(f1_lab, 4),
        "entity_f1": round(entity_f1, 4),
        "groundedness": round(groundedness, 4),
        "extraction_coverage": round(coverage, 4),
        "phi_leakage_rate": round(leakage_rate, 4),
        "notes_evaluated": float(len(label_map)),
    }

    failures: list[str] = []
    if entity_f1 < thresholds.min_entity_f1:
        failures.append(f"entity_f1 {entity_f1:.3f} < {thresholds.min_entity_f1}")
    if groundedness < thresholds.min_groundedness:
        failures.append(f"groundedness {groundedness:.3f} < {thresholds.min_groundedness}")
    if leakage_rate > thresholds.max_phi_leakage_rate:
        failures.append(f"phi_leakage_rate {leakage_rate:.3f} > {thresholds.max_phi_leakage_rate}")
    if coverage < thresholds.min_extraction_coverage:
        failures.append(f"coverage {coverage:.3f} < {thresholds.min_extraction_coverage}")

    return EvalReport(
        extractor_version=version,
        metrics=metrics,
        passed=not failures,
        failures=failures,
    )


def run_evals(config: LakehouseConfig, layer: DeltaLayer) -> dict:
    """Run baseline + candidate evals over gold, enforce regression gate, track."""
    notes = layer.read(config.table_path(SILVER, "notes"))
    labels = layer.read(config.table_path(GOLD, "eval_labels"))
    tracker = EvalTracker(config.root)

    baseline = evaluate_extractor(config.fallback_extractor, notes, labels, config.thresholds)
    candidate = evaluate_extractor(config.primary_extractor, notes, labels, config.thresholds)

    gain = candidate.metrics["entity_f1"] - baseline.metrics["entity_f1"]
    regression_passed = gain >= config.thresholds.min_regression_gain
    if not regression_passed:
        candidate.failures.append(
            f"regression gain {gain:.3f} < {config.thresholds.min_regression_gain} "
            f"({config.primary_extractor} vs {config.fallback_extractor})"
        )
        candidate.passed = False

    for report in (baseline, candidate):
        report.run_id = tracker.log_eval_run(
            run_name=f"extractor-{report.extractor_version}",
            params={
                "extractor_version": report.extractor_version,
                "seed": config.seed,
                "engine": layer.name,
                "min_entity_f1": config.thresholds.min_entity_f1,
            },
            metrics=report.metrics,
            report=report.to_dict(),
        )
        report.tracker_backend = tracker.backend

    return {
        "baseline": baseline.to_dict(),
        "candidate": candidate.to_dict(),
        "regression_gain": round(gain, 4),
        "regression_passed": regression_passed,
        "overall_passed": candidate.passed and regression_passed,
        "tracker_backend": tracker.backend,
    }
