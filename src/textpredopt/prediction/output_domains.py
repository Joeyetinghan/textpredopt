"""Versioned, shared target-support postprocessing.

The historical benchmark records use the prediction contracts that were in
place when they were produced.  ``shared_target_domain_v1`` is an explicit
opt-in policy for new direct-versus-fitted comparisons.  It projects valid,
finite, ordered quantiles onto the support declared by the task, while keeping
the pre-projection values and the number of projected values auditable.

Parsing, finiteness, target coverage, and quantile ordering remain validation
responsibilities of the caller.  This module never repairs malformed output;
its projection functions reject non-finite or crossed quantiles before doing
any support projection.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from textpredopt.compat import dataclass


SHARED_TARGET_DOMAIN_POLICY_ID = "shared_target_domain_v1"
"""Stable identity of the opt-in output-support policy."""


SHARED_TARGET_DOMAIN_SCHEMA_SUFFIX = "_direct_domain_v1"
"""Suffix required by direct schemas that opt into the shared policy."""


_TASK_ALIASES = {
    "demandshift": "demandshift_inventory",
    "demandshift_inventory": "demandshift_inventory",
    "demandshift_inventory_v1": "demandshift_inventory",
    "demandshift_inventory_v2": "demandshift_inventory",
    "timemmd": "timemmd_energy",
    "timemmd_energy": "timemmd_energy",
    "timemmd_energy_v1": "timemmd_energy",
    "amazon": "amazon_assortment",
    "amazon_assortment": "amazon_assortment",
    "amazon_reviews": "amazon_assortment",
    "amazon_reviews_v1": "amazon_assortment",
    "cyber": "cyberpatch",
    "cyberpatch": "cyberpatch",
    "cyberactwait": "cyberpatch",
    "cyberactwait_v1": "cyberpatch",
    "stocknet": "stocknet_portfolio",
    "stocknet_portfolio": "stocknet_portfolio",
    "stocknet_portfolio_continuous_v1": "stocknet_portfolio",
}

_BINARY_TASKS = frozenset({"timemmd_energy", "cyberpatch"})
_DEMAND_TASKS = frozenset({"demandshift_inventory", "amazon_assortment"})


def canonical_output_task(task: str) -> str:
    """Normalize a task name without importing the direct predictor registry."""

    key = str(task).strip().lower().replace("-", "_")
    try:
        return _TASK_ALIASES[key]
    except KeyError as exc:
        raise ValueError(f"Unknown output-domain task: {task!r}") from exc


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite numeric")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite numeric") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite numeric")
    return converted


def _task_from_instance(instance: Any) -> str | None:
    structured = getattr(instance, "structured_covariates", None)
    if not isinstance(structured, Mapping):
        return None
    context = structured.get("context")
    if not isinstance(context, Mapping):
        return None
    raw = context.get("task_type")
    if raw is None:
        return None
    try:
        return canonical_output_task(str(raw))
    except ValueError:
        return None


def _stocknet_contract_from_instance(instance: Any) -> str | None:
    structured = getattr(instance, "structured_covariates", None)
    if isinstance(structured, Mapping):
        context = structured.get("context")
        if isinstance(context, Mapping) and context.get("label_type") is not None:
            return str(context["label_type"])
    targets = getattr(instance, "uncertainty_targets", None)
    if isinstance(targets, Mapping):
        rows = targets.get("sku_targets")
        if isinstance(rows, Sequence) and rows:
            first = rows[0]
            if isinstance(first, Mapping) and first.get("label_type") is not None:
                return str(first["label_type"])
    return None


def _stocknet_cash_rate_from_instance(instance: Any) -> float | None:
    metadata = getattr(instance, "optimization_metadata", None)
    if not isinstance(metadata, Mapping) or "cash_rate_daily" not in metadata:
        return None
    try:
        return _finite_number(metadata["cash_rate_daily"], "cash_rate_daily")
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class TargetDomainPolicy:
    """One fully resolved target-support policy."""

    policy_id: str
    task: str
    target_contract: str
    lower: float
    upper: float | None
    cash_rate_daily: float | None = None

    def identity(self) -> dict[str, Any]:
        """Return the canonical identity included in configs and reports."""

        return {
            "policy_id": self.policy_id,
            "task": self.task,
            "target_contract": self.target_contract,
            "lower": float(self.lower),
            "upper": None if self.upper is None else float(self.upper),
            "cash_rate_daily": (
                None if self.cash_rate_daily is None else float(self.cash_rate_daily)
            ),
        }

    def validate_instances(self, instances: Sequence[Any]) -> None:
        """Reject unknown StockNet contracts before any prediction request."""

        if self.task != "stocknet_portfolio":
            return
        for instance in instances:
            observed = _stocknet_contract_from_instance(instance)
            if observed != self.target_contract:
                raise ValueError(
                    "shared_target_domain_v1 refuses unknown StockNet target "
                    f"contract: expected {self.target_contract!r}, observed {observed!r}"
                )
            observed_cash_rate = _stocknet_cash_rate_from_instance(instance)
            if observed_cash_rate is None or not math.isclose(
                observed_cash_rate,
                float(self.cash_rate_daily),
                rel_tol=0.0,
                abs_tol=1e-15,
            ):
                raise ValueError(
                    "shared_target_domain_v1 refuses StockNet cash-rate mismatch: "
                    f"expected {self.cash_rate_daily!r}, observed {observed_cash_rate!r}"
                )


def resolve_target_domain_policy(
    config: Mapping[str, Any] | None,
    *,
    task: str | None = None,
    instances: Sequence[Any] | None = None,
) -> TargetDomainPolicy | None:
    """Resolve an opt-in policy from a predictor config.

    The policy is deliberately absent unless a config names it.  StockNet
    requires an explicit ``next_day_excess_return`` contract and cash rate;
    the resolver never guesses that a historical binary StockNet instance is
    the public continuous formulation.
    """

    raw_config = dict(config or {})
    raw_spec = raw_config.get("output_policy")
    if raw_spec is None and raw_config.get("output_policy_id") is None:
        return None
    if isinstance(raw_spec, str):
        spec: dict[str, Any] = {"policy_id": raw_spec}
    elif isinstance(raw_spec, Mapping):
        spec = dict(raw_spec)
    elif raw_spec is None:
        spec = {}
    else:
        raise ValueError("output_policy must be a string or mapping")
    if raw_config.get("output_policy_id") is not None:
        spec.setdefault("policy_id", raw_config["output_policy_id"])
    policy_id = str(spec.get("policy_id", "")).strip()
    if policy_id != SHARED_TARGET_DOMAIN_POLICY_ID:
        raise ValueError(
            "Only shared_target_domain_v1 is supported for new target-domain runs"
        )

    candidates = list(instances or [])
    normalized_task: str | None = None
    if task is not None:
        normalized_task = canonical_output_task(task)
    if normalized_task is None:
        raw_task = raw_config.get("output_task") or spec.get("task")
        if raw_task is not None:
            normalized_task = canonical_output_task(str(raw_task))
    if normalized_task is None and candidates:
        observed_tasks = {
            observed
            for instance in candidates
            if (observed := _task_from_instance(instance)) is not None
        }
        if len(observed_tasks) == 1:
            normalized_task = next(iter(observed_tasks))
        elif len(observed_tasks) > 1:
            raise ValueError(
                "shared_target_domain_v1 requires one target task per predictor"
            )
    if normalized_task is None:
        raise ValueError(
            "shared_target_domain_v1 requires output_task or a resolvable instance task"
        )

    if normalized_task in _BINARY_TASKS:
        target_contract = str(spec.get("target_contract", "binary_event"))
        if target_contract != "binary_event":
            raise ValueError(
                f"Unexpected target contract for {normalized_task}: {target_contract!r}"
            )
        policy = TargetDomainPolicy(
            policy_id=policy_id,
            task=normalized_task,
            target_contract=target_contract,
            lower=0.0,
            upper=1.0,
        )
    elif normalized_task in _DEMAND_TASKS:
        target_contract = str(spec.get("target_contract", "nonnegative_demand"))
        if target_contract != "nonnegative_demand":
            raise ValueError(
                f"Unexpected target contract for {normalized_task}: {target_contract!r}"
            )
        policy = TargetDomainPolicy(
            policy_id=policy_id,
            task=normalized_task,
            target_contract=target_contract,
            lower=0.0,
            upper=None,
        )
    elif normalized_task == "stocknet_portfolio":
        target_contract = str(spec.get("target_contract", ""))
        if target_contract != "next_day_excess_return":
            raise ValueError(
                "StockNet shared_target_domain_v1 requires the explicit "
                "next_day_excess_return contract"
            )
        if "cash_rate_daily" not in spec:
            raise ValueError(
                "StockNet shared_target_domain_v1 requires cash_rate_daily"
            )
        cash_rate = _finite_number(spec["cash_rate_daily"], "cash_rate_daily")
        policy = TargetDomainPolicy(
            policy_id=policy_id,
            task=normalized_task,
            target_contract=target_contract,
            lower=-1.0 - cash_rate,
            upper=None,
            cash_rate_daily=cash_rate,
        )
    else:  # pragma: no cover - canonical_output_task currently closes the set.
        raise ValueError(f"No shared target-domain support for {normalized_task!r}")

    policy.validate_instances(candidates)
    return policy


def project_quantiles(
    values: Sequence[float] | np.ndarray,
    policy: TargetDomainPolicy,
) -> tuple[np.ndarray, int]:
    """Project one valid quantile triplet and return changed-value count."""

    raw = np.asarray(values, dtype=float)
    if raw.shape != (3,):
        raise ValueError("Quantiles must contain exactly q10, q50, and q90")
    if not np.all(np.isfinite(raw)):
        raise ValueError("Quantiles must be finite before target-domain projection")
    if not (raw[0] <= raw[1] <= raw[2]):
        raise ValueError("Quantiles must be ordered before target-domain projection")
    projected = np.maximum(raw, float(policy.lower))
    if policy.upper is not None:
        projected = np.minimum(projected, float(policy.upper))
    if not np.all(np.isfinite(projected)) or not (
        projected[0] <= projected[1] <= projected[2]
    ):
        raise ValueError("Target-domain projection produced invalid quantiles")
    changed = int(np.count_nonzero(projected != raw))
    return projected, changed


def project_prediction_matrix(
    predictions: Sequence[Sequence[float]] | np.ndarray,
    policy: TargetDomainPolicy,
) -> tuple[np.ndarray, tuple[int, ...], int]:
    """Project an ``n x 3`` matrix, returning per-row and total counts."""

    raw = np.asarray(predictions, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("Predictions must be a non-empty n x 3 quantile matrix")
    projected = np.empty_like(raw, dtype=float)
    counts: list[int] = []
    for index, row in enumerate(raw):
        values, count = project_quantiles(row, policy)
        projected[index] = values
        counts.append(count)
    return projected, tuple(counts), int(sum(counts))


def project_probability(
    value: float,
    policy: TargetDomainPolicy,
) -> tuple[float, int]:
    """Project one scalar event probability and return its changed count.

    Probability records use the same resolved target-domain identity as direct
    and fitted quantile records.  The binary contract is intentionally
    checked here so a demand or signed-return policy cannot accidentally be
    attached to a probability head.
    """

    if policy.target_contract != "binary_event":
        raise ValueError(
            "Scalar probability projection requires target_contract='binary_event'"
        )
    raw = _finite_number(value, "probability")
    lower = _finite_number(policy.lower, "probability policy lower")
    upper = _finite_number(policy.upper, "probability policy upper")
    if lower < 0.0 or upper > 1.0 or lower > upper:
        raise ValueError("Binary probability policy must have finite bounds in [0, 1]")
    projected = min(max(raw, lower), upper)
    if not math.isfinite(projected) or not 0.0 <= projected <= 1.0:
        raise ValueError("Probability projection produced an invalid value")
    return float(projected), int(projected != raw)


def project_probability_vector(
    probabilities: Sequence[float] | np.ndarray,
    policy: TargetDomainPolicy,
) -> tuple[np.ndarray, tuple[int, ...], int]:
    """Project a one-dimensional probability vector with per-row counts."""

    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1:
        raise ValueError("Probabilities must be a one-dimensional vector")
    projected = np.empty_like(values, dtype=float)
    counts: list[int] = []
    for index, value in enumerate(values):
        projected[index], count = project_probability(float(value), policy)
        counts.append(count)
    return projected, tuple(counts), int(sum(counts))


# Descriptive alias for callers that use the matrix naming convention for a
# vector of scalar probabilities.
project_probability_matrix = project_probability_vector


def policy_projection_summary(
    records: Sequence[Any], policy: TargetDomainPolicy | None
) -> dict[str, Any] | None:
    """Summarize projection counts from serialized prediction records."""

    if policy is None:
        return None
    values = [
        int(
            getattr(
                record,
                "probability_projection_count"
                if getattr(record, "prediction_kind", None) == "binary_probability"
                else "projection_count",
                0,
            )
        )
        for record in records
    ]
    return {
        "policy": policy.identity(),
        "projected_record_count": int(sum(value > 0 for value in values)),
        "projected_value_count": int(sum(values)),
        "record_count": int(len(values)),
    }


def probability_projection_summary(
    records: Sequence[Any], policy: TargetDomainPolicy | None
) -> dict[str, Any] | None:
    """Summarize only explicit probability-record projections."""

    if policy is None:
        return None
    values: list[int] = []
    for record in records:
        if getattr(record, "prediction_kind", None) != "binary_probability":
            raise ValueError("probability projection summary received a quantile record")
        values.append(int(getattr(record, "probability_projection_count", 0)))
    return {
        "policy": policy.identity(),
        "projected_record_count": int(sum(value > 0 for value in values)),
        "projected_value_count": int(sum(values)),
        "record_count": int(len(values)),
    }


__all__ = [
    "SHARED_TARGET_DOMAIN_POLICY_ID",
    "SHARED_TARGET_DOMAIN_SCHEMA_SUFFIX",
    "TargetDomainPolicy",
    "canonical_output_task",
    "policy_projection_summary",
    "probability_projection_summary",
    "project_prediction_matrix",
    "project_probability",
    "project_probability_matrix",
    "project_probability_vector",
    "project_quantiles",
    "resolve_target_domain_policy",
]
