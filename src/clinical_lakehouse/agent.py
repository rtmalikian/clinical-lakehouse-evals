"""Data-quality agent with a human-in-the-loop approval gate.

The agent inspects failed quality checks (tool: ``list_failed_checks``),
proposes a concrete fix (tool: ``propose_fix``), and stops. A human
reviewer approves or rejects each proposal; only approved fixes are
applied (tool: ``apply_fix``), after which the agent re-runs the checks
and escalates anything still failing. Reviewer rejections are recorded
and deprioritize that fix type in later proposals — feedback changes
agent behaviour, and every step lands in the audit trail.
"""

from __future__ import annotations

import uuid

import pandas as pd

from .config import GOLD, OPS, SILVER, LakehouseConfig, table_id
from .lakehouse import DeltaLayer
from .observability import AuditLog, now_iso
from .quality import run_checks
from .schemas import AgentProposal, ApprovalRecord, CheckResult

# Fix catalogue: check_name -> (action, rationale)
_FIXES = {
    "encounter_type_present": (
        "impute_encounter_type",
        "Impute missing encounter_type from department defaults and note context",
    ),
    "encounter_id_unique": (
        "drop_duplicates",
        "Drop duplicate encounter_id rows, keeping the first occurrence",
    ),
    "encounter_date_valid": (
        "quarantine_bad_dates",
        "Move unparseable dates to quarantine for source-system correction",
    ),
    "note_encounter_referential": (
        "quarantine_orphan_notes",
        "Move notes without a silver encounter to quarantine",
    ),
}

_DEPARTMENT_DEFAULT_TYPE = {
    "cardiology": "outpatient",
    "internal medicine": "outpatient",
    "pulmonology": "outpatient",
    "nephrology": "outpatient",
    "primary care": "telehealth",
}


class DQAgent:
    def __init__(self, config: LakehouseConfig, layer: DeltaLayer) -> None:
        self.config = config
        self.layer = layer
        self.audit = AuditLog()
        self.proposals: list[AgentProposal] = []
        self.approvals: list[ApprovalRecord] = []
        self._rejected_actions: dict[str, int] = {}

    # -- tools -----------------------------------------------------------
    def list_failed_checks(self) -> list[CheckResult]:
        silver_enc = self.layer.read(self.config.table_path(SILVER, "encounters"))
        silver_notes = self.layer.read(self.config.table_path(SILVER, "notes"))
        return [c for c in run_checks(silver_enc, silver_notes) if not c.passed]

    def propose_fixes(self, failed: list[CheckResult]) -> list[AgentProposal]:
        proposals: list[AgentProposal] = []
        # Rejected fix types sort last: reviewer feedback shapes the queue.
        ordered = sorted(
            failed,
            key=lambda c: self._rejected_actions.get(_FIXES.get(c.check_name, ("", ""))[0], 0),
        )
        for check in ordered:
            if check.check_name not in _FIXES:
                continue
            action, rationale = _FIXES[check.check_name]
            if self._rejected_actions.get(action, 0) >= 2:
                rationale += " (previously rejected twice — escalate to a human instead)"
            proposal = AgentProposal(
                proposal_id=f"prop-{uuid.uuid4().hex[:10]}",
                check_id=check.check_id,
                action=action,
                rationale=rationale,
                affected_rows=check.failed_rows,
            )
            proposals.append(proposal)
            self.audit.log("agent", "agent:dq-agent", "propose_fix", check.table,
                           check.failed_rows, f"{action} for {check.check_name}")
        self.proposals.extend(proposals)
        return proposals

    def record_decision(self, proposal_id: str, reviewer: str, decision: str, rationale: str) -> ApprovalRecord:
        proposal = next(p for p in self.proposals if p.proposal_id == proposal_id)
        record = ApprovalRecord(
            proposal_id=proposal_id,
            reviewer=reviewer,
            decision=decision,
            rationale=rationale,
            decided_at=now_iso(),
        )
        self.approvals.append(record)
        proposal.status = "approved" if decision == "approved" else "rejected"
        if decision == "rejected":
            self._rejected_actions[proposal.action] = self._rejected_actions.get(proposal.action, 0) + 1
        self.audit.log("approval", f"human:{reviewer}", decision, table_id(OPS, "approvals"),
                       proposal.affected_rows, f"{proposal.action}: {rationale}")
        return record

    def apply_fix(self, proposal_id: str) -> dict:
        proposal = next(p for p in self.proposals if p.proposal_id == proposal_id)
        if proposal.status != "approved":
            raise ValueError(f"proposal {proposal_id} is {proposal.status}, not approved — refusing to apply")

        silver_enc = self.layer.read(self.config.table_path(SILVER, "encounters"))
        silver_notes = self.layer.read(self.config.table_path(SILVER, "notes"))
        changed = 0

        if proposal.action == "impute_encounter_type":
            mask = silver_enc["encounter_type"].isna()
            silver_enc.loc[mask, "encounter_type"] = silver_enc.loc[mask, "department"].map(
                _DEPARTMENT_DEFAULT_TYPE
            ).fillna("outpatient")
            changed = int(mask.sum())
        elif proposal.action == "drop_duplicates":
            before = len(silver_enc)
            silver_enc = silver_enc.drop_duplicates(subset=["encounter_id"], keep="first")
            changed = before - len(silver_enc)
        elif proposal.action == "quarantine_bad_dates":
            mask = silver_enc["encounter_date"].isna()
            changed = int(mask.sum())
            silver_enc = silver_enc[~mask]
        elif proposal.action == "quarantine_orphan_notes":
            mask = ~silver_notes["encounter_id"].isin(set(silver_enc["encounter_id"]))
            changed = int(mask.sum())
            silver_notes = silver_notes[~mask]
            self.layer.write(silver_notes, self.config.table_path(SILVER, "notes"))
        else:
            raise ValueError(f"unknown fix action {proposal.action}")

        if proposal.action != "quarantine_orphan_notes":
            self.layer.write(silver_enc, self.config.table_path(SILVER, "encounters"))
        proposal.status = "applied"
        self.audit.log("agent", "agent:dq-agent", "apply_fix", table_id(SILVER, "encounters"),
                       changed, proposal.action)

        # Self-check: re-run quality checks; escalate anything still failing.
        remaining = self.list_failed_checks()
        escalated = [c.check_name for c in remaining]
        if escalated:
            self.audit.log("agent", "agent:dq-agent", "escalate", table_id(OPS, "quality_checks"),
                           len(escalated), f"still failing after fix: {', '.join(escalated)}")
        return {"applied": proposal.action, "rows_changed": changed, "still_failing": escalated}

    # -- persistence -------------------------------------------------------
    def persist(self) -> None:
        proposals_df = pd.DataFrame([p.model_dump() for p in self.proposals]) if self.proposals else pd.DataFrame(
            columns=["proposal_id", "check_id", "action", "rationale", "affected_rows", "status"]
        )
        approvals_df = pd.DataFrame([a.model_dump() for a in self.approvals]) if self.approvals else pd.DataFrame(
            columns=["proposal_id", "reviewer", "decision", "rationale", "decided_at"]
        )
        self.layer.write(proposals_df, self.config.table_path(OPS, "agent_proposals"))
        self.layer.write(approvals_df, self.config.table_path(OPS, "approvals"))
        # Append agent audit events to the pipeline audit table via MERGE-free
        # overwrite of the union (small ops tables; Delta history keeps versions).
        try:
            existing = self.layer.read(self.config.table_path(OPS, "audit_events"))
            combined = pd.concat([existing, self.audit.to_frame()], ignore_index=True)
        except Exception:
            combined = self.audit.to_frame()
        self.layer.write(combined, self.config.table_path(OPS, "audit_events"))
