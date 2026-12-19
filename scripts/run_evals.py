"""Run only the evaluation harness against an existing lakehouse build.

Exits non-zero when any threshold or the regression gate fails — the same
gate CI would enforce.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinical_lakehouse.config import LakehouseConfig
from clinical_lakehouse.evals import run_evals
from clinical_lakehouse.lakehouse import get_layer


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="auto", choices=["auto", "spark", "local"])
    parser.add_argument("--root", default="lakehouse")
    args = parser.parse_args()

    config = LakehouseConfig(root=Path(args.root), engine=args.engine)
    layer = get_layer(args.engine)
    summary = run_evals(config, layer)
    print(json.dumps(summary, indent=2))
    return 0 if summary["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
