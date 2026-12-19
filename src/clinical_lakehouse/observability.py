"""Audit trail + experiment tracking.

Every pipeline stage writes audit events to the ops layer. Eval runs are
tracked with MLflow when it is installed (Databricks MLflow pattern:
params, metrics, artifacts per run); otherwise a local JSON tracker with
the same record shape is used so the workflow never hard-depends on one
hosted service.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .schemas import AuditEvent


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AuditLog:
    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    def log(self, stage: str, actor: str, action: str, table: str, rows: int, detail: str) -> None:
        self.events.append(
            AuditEvent(
                event_id=f"evt-{uuid.uuid4().hex[:12]}",
                stage=stage,
                actor=actor,
                action=action,
                table=table,
                rows_affected=rows,
                detail=detail,
                occurred_at=now_iso(),
            )
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([e.model_dump() for e in self.events])


class EvalTracker:
    """MLflow tracking with a local JSON fallback (same record shape)."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.backend = "local-json"
        self._mlflow = None
        try:
            import mlflow

            # MLflow 3.x: the file store is maintenance-mode; use sqlite.
            db_path = (root / "mlflow.db").resolve()
            db_path.parent.mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri(f"sqlite:///{db_path}")
            mlflow.set_experiment("clinical-lakehouse-evals")
            self._mlflow = mlflow
            self.backend = "mlflow"
        except Exception:
            self._mlflow = None

    def log_eval_run(self, run_name: str, params: dict, metrics: dict, report: dict) -> str:
        if self._mlflow is not None:
            with self._mlflow.start_run(run_name=run_name) as run:
                self._mlflow.log_params(params)
                self._mlflow.log_metrics(metrics)
                artifact = self.root / f"{run_name}-report.json"
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_text(json.dumps(report, indent=2))
                self._mlflow.log_artifact(str(artifact))
                return run.info.run_id
        run_id = f"local-{uuid.uuid4().hex[:12]}"
        record = {
            "run_id": run_id,
            "run_name": run_name,
            "params": params,
            "metrics": metrics,
            "report": report,
            "logged_at": now_iso(),
        }
        path = self.root / "eval_runs" / f"{run_name}-{run_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2))
        return run_id
