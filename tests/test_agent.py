"""DQ agent: proposal -> human decision -> apply/escalate loop."""

import pytest

from clinical_lakehouse.agent import DQAgent
from clinical_lakehouse.config import OPS, SILVER


def test_agent_proposes_fix_for_missing_type(built):
    config, layer, _ = built
    agent = DQAgent(config, layer)
    failed = agent.list_failed_checks()
    names = {c.check_name for c in failed}
    assert "encounter_type_present" in names  # generator injects missing types
    proposals = agent.propose_fixes(failed)
    assert any(p.action == "impute_encounter_type" for p in proposals)
    assert all(p.status == "pending" for p in proposals)


def test_unapproved_fix_refused(built):
    config, layer, _ = built
    agent = DQAgent(config, layer)
    proposals = agent.propose_fixes(agent.list_failed_checks())
    with pytest.raises(ValueError, match="not approved"):
        agent.apply_fix(proposals[0].proposal_id)


def test_approved_fix_applies_and_self_checks(built):
    config, layer, _ = built
    agent = DQAgent(config, layer)
    proposals = agent.propose_fixes(agent.list_failed_checks())
    target = next(p for p in proposals if p.action == "impute_encounter_type")
    agent.record_decision(target.proposal_id, "reviewer-a", "approved", "Reversible via time travel")
    outcome = agent.apply_fix(target.proposal_id)
    assert outcome["rows_changed"] > 0
    assert "encounter_type_present" not in outcome["still_failing"]
    silver = layer.read(config.table_path(SILVER, "encounters"))
    assert silver["encounter_type"].notna().all()


def test_rejection_recorded_and_persisted(built):
    config, layer, _ = built
    agent = DQAgent(config, layer)
    proposals = agent.propose_fixes(agent.list_failed_checks())
    target = proposals[0]
    agent.record_decision(target.proposal_id, "reviewer-b", "rejected", "Fix at source instead")
    assert target.status == "rejected"
    agent.persist()
    approvals = layer.read(config.table_path(OPS, "approvals"))
    assert (approvals["proposal_id"] == target.proposal_id).any()
    audit = layer.read(config.table_path(OPS, "audit_events"))
    assert (audit["actor"] == "human:reviewer-b").any()
