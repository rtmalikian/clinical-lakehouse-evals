"""Pipeline metrics dashboard data (Databricks Apps pattern).

``build_dashboard_data`` assembles everything the app renders from the
lakehouse ops/gold tables. The app in ``app/`` serves it; tests exercise
the data builder directly.
"""

from __future__ import annotations

import json

from .catalog import Catalog
from .config import GOLD, OPS, LakehouseConfig
from .lakehouse import DeltaLayer


def build_dashboard_data(config: LakehouseConfig, layer: DeltaLayer, eval_summary: dict | None = None) -> dict:
    catalog = Catalog(config.root)
    tables = [
        {
            "table_id": rec.table_id,
            "rows": rec.row_count,
            "description": rec.description,
            "lineage": catalog.lineage(rec.table_id),
        }
        for rec in catalog.all()
    ]

    checks: list[dict] = []
    try:
        checks_df = layer.read(config.table_path(OPS, "quality_checks"))
        checks = checks_df.to_dict("records")
    except Exception:
        checks = []

    extraction_stats: dict = {}
    try:
        extractions = layer.read(config.table_path(GOLD, "extracted_entities"))
        extraction_stats = {
            "notes_extracted": int(len(extractions)),
            "mean_groundedness": round(float(extractions["groundedness"].mean()), 4)
            if len(extractions)
            else 0.0,
            "routes": extractions["model_route"].value_counts().to_dict() if len(extractions) else {},
        }
    except Exception:
        extraction_stats = {}

    return {
        "engine": layer.name,
        "tables": tables,
        "quality_checks": checks,
        "extraction": extraction_stats,
        "evals": eval_summary or {},
    }


def render_html(data: dict) -> str:
    """Static HTML rendering of the dashboard (also used for the app preview)."""
    table_rows = "".join(
        f"<tr><td>{t['table_id']}</td><td>{t['rows']}</td><td>{t['description']}</td></tr>"
        for t in data["tables"]
    )
    check_rows = "".join(
        f"<tr><td>{c['check_name']}</td><td>{'PASS' if c['passed'] else 'FAIL'}</td>"
        f"<td>{c['failed_rows']}</td><td>{c['detail']}</td></tr>"
        for c in data["quality_checks"]
    )
    evals = data.get("evals", {})
    candidate = evals.get("candidate", {}).get("metrics", {})
    eval_rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in candidate.items())
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Clinical Lakehouse — Pipeline Dashboard</title></head>
<body>
<h1>Clinical Lakehouse — Pipeline Dashboard</h1>
<p>Engine: {data['engine']}</p>
<h2>Catalog tables</h2>
<table border="1" cellspacing="0" cellpadding="4"><tr><th>Table</th><th>Rows</th><th>Description</th></tr>{table_rows}</table>
<h2>Data-quality checks</h2>
<table border="1" cellspacing="0" cellpadding="4"><tr><th>Check</th><th>Status</th><th>Failed rows</th><th>Detail</th></tr>{check_rows}</table>
<h2>Extraction</h2>
<pre>{json.dumps(data.get('extraction', {}), indent=2)}</pre>
<h2>Candidate eval metrics</h2>
<table border="1" cellspacing="0" cellpadding="4"><tr><th>Metric</th><th>Value</th></tr>{eval_rows}</table>
<p>Overall eval gate: {'PASS' if evals.get('overall_passed') else 'FAIL'}</p>
</body></html>"""
