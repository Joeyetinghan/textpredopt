"""CyberPatch decision v2 binding of the task-eligible feature policy (v3).

``task_eligible_feature_policy.py`` is pinned by published artifacts and is not
edited. This module wraps its fit and transform and adds the v3 rules declared
in ``configs/task_eligible_feature_policy_v3.json`` for the cyberpatch task:

* numeric coordinates are limited to ``cvss_base_score`` and
  ``age_days_at_decision`` (days from NVD publication to the decision date D);
* a SKU or context field named ``epss_*``, ``published_age_days`` or
  ``remaining_horizon_days`` is refused, not silently dropped, so a builder
  regression cannot turn into a feature;
* the five registered categorical fields are unchanged and no entity
  vocabulary exists (the routing id is a pseudonym and never a feature).

The state returned by ``fit`` is the pinned ``TaskFeatureState``. Use
:func:`v3_identity` to bind a cache or result identity to v3.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from textpredopt.prediction.task_eligible_feature_policy import (
    TaskEligibleFeaturePolicy,
    TaskFeatureState,
    _leaf_name,
)

FEATURE_POLICY_ID_V3 = "task_eligible_feature_policy_v3"
FEATURE_POLICY_VERSION_V3 = "v3"
TASK = "cyberpatch"

ALLOWED_NUMERIC = ("cvss_base_score", "age_days_at_decision")
CATEGORICAL = (
    "cwe_id",
    "cvss_attack_vector",
    "cvss_attack_complexity",
    "cvss_privileges_required",
    "cvss_user_interaction",
)
FORBIDDEN_EXACT = ("published_age_days", "remaining_horizon_days")
FORBIDDEN_PREFIX = ("epss",)


class CyberPatchFeaturePolicyV3Error(ValueError):
    """A forbidden field reached the feature policy."""


def is_forbidden_field(name: str) -> bool:
    leaf = _leaf_name(name)
    return leaf in FORBIDDEN_EXACT or any(leaf.startswith(prefix) for prefix in FORBIDDEN_PREFIX)


def _refuse_forbidden(payload: Mapping[str, Any], where: str) -> None:
    for key, value in payload.items():
        if is_forbidden_field(str(key)):
            raise CyberPatchFeaturePolicyV3Error(f"{where} carries forbidden field {key!r}")
        if isinstance(value, Mapping):
            _refuse_forbidden(value, f"{where}.{key}")


def v3_registry_digest() -> str:
    payload = {
        "policy_id": FEATURE_POLICY_ID_V3,
        "task": TASK,
        "allowed_numeric": list(ALLOWED_NUMERIC),
        "categorical": list(CATEGORICAL),
        "forbidden_exact": list(FORBIDDEN_EXACT),
        "forbidden_prefix": list(FORBIDDEN_PREFIX),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class CyberPatchFeaturePolicyV3(TaskEligibleFeaturePolicy):
    """v2 policy plus the v3 numeric allowlist and forbidden-field refusal."""

    def __init__(self, task: str = TASK) -> None:
        super().__init__(task)
        if self.task_id != TASK:
            raise CyberPatchFeaturePolicyV3Error(f"v3 binding is for {TASK!r}, got {self.task_id!r}")

    def _skus(self, instance: Any) -> list[Mapping[str, Any]]:
        skus = super()._skus(instance)
        context = instance.structured_covariates.get("context", {})
        if isinstance(context, Mapping):
            _refuse_forbidden(context, "structured_covariates.context")
        for sku in skus:
            _refuse_forbidden(sku, "structured_covariates.skus")
        return skus

    def _row_features(self, instance: Any, extraction: Any, **kwargs: Any) -> dict[str, float]:
        row = super()._row_features(instance, extraction, **kwargs)
        allowed = {f"sku.{name}" for name in ALLOWED_NUMERIC}
        output: dict[str, float] = {}
        for name, value in row.items():
            if name.startswith("context.") and "=" not in name:
                continue
            if name.startswith("sku.") and "=" not in name and name not in allowed:
                continue
            output[name] = value
        return output


def v3_identity(state: TaskFeatureState, *, source_config_identity: Any | None = None) -> dict[str, Any]:
    """Identity fields for a cache or result bound to the v3 binding."""

    identity = dict(state.identity())
    identity["feature_policy_id"] = FEATURE_POLICY_ID_V3
    identity["feature_policy_version"] = FEATURE_POLICY_VERSION_V3
    identity["feature_policy_v3_registry_digest"] = v3_registry_digest()
    identity["feature_policy_base_id"] = state.policy_id
    if source_config_identity is not None:
        identity["source_config_identity"] = source_config_identity
    return identity


__all__ = [
    "ALLOWED_NUMERIC",
    "CATEGORICAL",
    "CyberPatchFeaturePolicyV3",
    "CyberPatchFeaturePolicyV3Error",
    "FEATURE_POLICY_ID_V3",
    "FEATURE_POLICY_VERSION_V3",
    "is_forbidden_field",
    "v3_identity",
    "v3_registry_digest",
]
