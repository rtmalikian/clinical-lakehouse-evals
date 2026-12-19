"""Run the full medallion pipeline, evals, and the DQ agent demo loop.

Usage:
    python scripts/run_pipeline.py [--engine auto|spark|local] [--root lakehouse]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_lakehouse.agent import DQAgent
from clinical_lakehouse.config import LakehouseConfig
from clinical_lakehouse.dashboard import build_dashboard_data, render_html
from clinical_lakehouse.evals import run_evals
from clinical_lakehouse.lakehouse import get_layer
from clinical_lakehouse.pipeline import Pipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="auto", choices=["auto", "spark", "local"])
    parser.add_argument("--root", default="lakehouse")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = LakehouseConfig(root=Path(args.root), engine=args.engine, seed=args.seed)
    layer = get_layer(args.engine)
    print(f"Execution layer: {layer.name}")

    result = Pipeline(config, layer).run()
    print("Row counts:", json.dumps(result.counts, indent=2))
    print("Quarantine:", json.dumps(result.quarantine, indent=2))
    for check in result.checks:
        print(f"  check {check.check_name}: {'PASS' if check.passed else 'FAIL'} ({check.detail})")

    eval_summary = run_evals(config, layer)
    print("Evals:", json.dumps(eval_summary, indent=2))

    # DQ agent demo: propose fixes, a named human reviewer approves them,
    # the agent applies and self-checks. In production the reviewer is a
    # person in the approval UI; here the script plays that role explicitly.
    agent = DQAgent(config, layer)
    failed = agent.list_failed_checks()
    proposals = agent.propose_fixes(failed)
    for proposal in proposals:
        print(f"  proposal {proposal.action} ({proposal.affected_rows} rows): {proposal.rationale}")
        agent.record_decision(
            proposal.proposal_id,
            reviewer="demo-reviewer",
            decision="approved",
            rationale="Fix is reversible via Delta time travel; source fault is synthetic and understood.",
        )
        outcome = agent.apply_fix(proposal.proposal_id)
        print(f"    applied -> {outcome}")
    agent.persist()

    dashboard = build_dashboard_data(config, layer, eval_summary)
    out = config.root / "dashboard.html"
    out.write_text(render_html(dashboard))
    print(f"Dashboard written to {out}")
    print(f"Eval gate: {'PASS' if eval_summary['overall_passed'] else 'FAIL'}")
    return 0 if eval_summary["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
