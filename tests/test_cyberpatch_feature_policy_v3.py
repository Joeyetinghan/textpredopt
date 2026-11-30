"""Tests for the CyberPatch decision v2 feature policy v3 binding."""

from __future__ import annotations

import pytest

from textpredopt.benchmark.schemas import Instance, TextDocument
from textpredopt.prediction import cyberpatch_feature_policy_v3 as v3


def _instance(instance_id: str, sku_extra: dict | None = None, context_extra: dict | None = None,
              split: str = "train") -> Instance:
    sku = {
        "sku_id": f"VID-{instance_id:0>16}",
        "age_days_at_decision": 19.0,
        "cvss_base_score": 7.5,
        "cvss_attack_complexity": "LOW",
        "cvss_attack_vector": "NETWORK",
        "cvss_privileges_required": "NONE",
        "cvss_user_interaction": "NONE",
        "cwe_id": "CWE-79",
        "has_cwe": True,
        "missing_cvss": False,
    }
    sku.update(sku_extra or {})
    context = {"anchor_date": "2023-12-31", "horizon_days": 180, "task_type": "cyber_threshold_act_wait"}
    context.update(context_extra or {})
    return Instance(
        instance_id=instance_id, split=split,
        text_docs=[TextDocument(doc_id="d" + instance_id, text="t", doc_type="cve_description")],
        structured_covariates={"context": context, "skus": [sku]},
        semantic_targets_optional=None,
        uncertainty_targets={"sku_targets": [{
            "sku_id": sku["sku_id"], "realized_demand": 0.0, "realized_risk_event": 0,
            "oracle_quantiles": {"q10": 0.0, "q50": 0.0, "q90": 0.0},
        }]},
        optimization_metadata={"optimizer_type": "threshold_act_wait"},
    )


def test_age_at_decision_and_cvss_score_are_features() -> None:
    policy = v3.CyberPatchFeaturePolicyV3()
    state, table = policy.fit_transform([_instance("a"), _instance("b")])
    assert "sku.age_days_at_decision" in state.feature_names
    assert "sku.cvss_base_score" in state.feature_names
    assert "sku.cwe_id=CWE-79" in state.feature_names
    assert not any(name.startswith("context.") and "=" not in name for name in state.feature_names)


@pytest.mark.parametrize("field", ["epss_score", "epss_percentile", "epss_date", "published_age_days", "remaining_horizon_days"])
def test_forbidden_sku_field_is_refused(field: str) -> None:
    policy = v3.CyberPatchFeaturePolicyV3()
    with pytest.raises(v3.CyberPatchFeaturePolicyV3Error, match=field):
        policy.fit([_instance("a", sku_extra={field: 0.5})])


@pytest.mark.parametrize("field", ["epss_score", "published_age_days", "remaining_horizon_days"])
def test_forbidden_context_field_is_refused(field: str) -> None:
    policy = v3.CyberPatchFeaturePolicyV3()
    with pytest.raises(v3.CyberPatchFeaturePolicyV3Error, match=field):
        policy.fit([_instance("a", context_extra={field: 3})])


def test_unlisted_numeric_never_becomes_a_coordinate() -> None:
    policy = v3.CyberPatchFeaturePolicyV3()
    state = policy.fit([_instance("a", sku_extra={"num_references": 4.0})])
    assert "sku.num_references" not in state.feature_names


def test_pinned_v2_policy_would_have_admitted_the_forbidden_numeric() -> None:
    """Documents why the binding exists: the pinned v2 policy flattens any finite number."""

    from textpredopt.prediction.task_eligible_feature_policy import TaskEligibleFeaturePolicy

    state = TaskEligibleFeaturePolicy("cyberpatch").fit([_instance("a", sku_extra={"epss_score": 0.5})])
    assert "sku.epss_score" in state.feature_names


def test_state_applies_to_validation_and_identity_binds_v3() -> None:
    policy = v3.CyberPatchFeaturePolicyV3()
    state = policy.fit([_instance("a"), _instance("b")])
    table = policy.transform([_instance("c", split="val")], None, state)
    assert table.matrix.shape == (1, len(state.feature_names))
    identity = v3.v3_identity(state)
    assert identity["feature_policy_id"] == "task_eligible_feature_policy_v3"
    assert identity["feature_policy_version"] == "v3"
    assert identity["feature_policy_v3_registry_digest"] == v3.v3_registry_digest()


def test_other_tasks_are_rejected() -> None:
    with pytest.raises(v3.CyberPatchFeaturePolicyV3Error):
        v3.CyberPatchFeaturePolicyV3("stocknet_portfolio")
