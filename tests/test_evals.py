"""Eval harness: scoring, thresholds, and the regression gate."""

from clinical_lakehouse.config import GOLD, SILVER
from clinical_lakehouse.evals import evaluate_extractor, run_evals


def test_v2_meets_thresholds(built):
    config, layer, _ = built
    notes = layer.read(config.table_path(SILVER, "notes"))
    labels = layer.read(config.table_path(GOLD, "eval_labels"))
    report = evaluate_extractor("v2", notes, labels, config.thresholds)
    assert report.passed, report.failures
    assert report.metrics["entity_f1"] >= config.thresholds.min_entity_f1
    assert report.metrics["phi_leakage_rate"] == 0.0


def test_v2_beats_v1_by_regression_margin(built):
    config, layer, _ = built
    notes = layer.read(config.table_path(SILVER, "notes"))
    labels = layer.read(config.table_path(GOLD, "eval_labels"))
    v1 = evaluate_extractor("v1", notes, labels, config.thresholds)
    v2 = evaluate_extractor("v2", notes, labels, config.thresholds)
    gain = v2.metrics["entity_f1"] - v1.metrics["entity_f1"]
    assert gain >= config.thresholds.min_regression_gain, (
        f"v2 F1 {v2.metrics['entity_f1']} vs v1 {v1.metrics['entity_f1']}"
    )


def test_run_evals_tracks_and_passes(built):
    config, layer, _ = built
    summary = run_evals(config, layer)
    assert summary["overall_passed"], summary
    assert summary["candidate"]["run_id"]
    assert summary["tracker_backend"] in {"mlflow", "local-json"}
