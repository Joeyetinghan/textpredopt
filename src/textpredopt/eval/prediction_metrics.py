"""Prediction and calibration metrics."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from textpredopt.benchmark.schemas import Instance, PredictionRecord


def _target_map(instances: list[Instance]) -> dict[tuple[str, str], dict[str, float]]:
    output: dict[tuple[str, str], dict[str, float]] = {}
    for instance in instances:
        for item in instance.uncertainty_targets["sku_targets"]:
            output[(instance.instance_id, item["sku_id"])] = {
                "realized": float(item["realized_demand"]),
                "q10": float(item["oracle_quantiles"]["q10"]),
                "q50": float(item["oracle_quantiles"]["q50"]),
                "q90": float(item["oracle_quantiles"]["q90"]),
            }
    return output


def _pinball(prediction: float, target: float, quantile: float) -> float:
    error = target - prediction
    return max(quantile * error, (quantile - 1.0) * error)


def _prediction_kind(record: PredictionRecord) -> str:
    """Resolve the explicit record kind while retaining legacy compatibility."""

    kind = getattr(record, "prediction_kind", None)
    if kind is None:
        return "quantile"
    if kind in {"quantile", "quantiles"}:
        return "quantile"
    if kind == "binary_probability":
        return kind
    raise ValueError(f"Unknown prediction_kind: {kind!r}")


def _binary_target_map(
    instances: list[Instance],
) -> dict[tuple[str, str], float]:
    targets: dict[tuple[str, str], float] = {}
    for instance in instances:
        for item in instance.uncertainty_targets["sku_targets"]:
            if "realized_risk_event" not in item:
                raise ValueError(
                    "binary_probability evaluation requires realized_risk_event targets"
                )
            value = float(item["realized_risk_event"])
            if not np.isfinite(value) or value not in (0.0, 1.0):
                raise ValueError("realized_risk_event targets must be finite binary values")
            key = (instance.instance_id, str(item["sku_id"]))
            if key in targets:
                raise ValueError(f"Duplicate binary target for {key!r}")
            targets[key] = value
    return targets


def _evaluate_binary_predictions(
    instances: list[Instance], records: list[PredictionRecord]
) -> dict[str, Any]:
    targets = _binary_target_map(instances)
    brier: list[float] = []
    log_losses: list[float] = []
    raw_probabilities: list[float] = []
    projection_counts: list[int] = []
    output_policies: set[str] = set()
    output_policy_values: dict[str, dict[str, Any]] = {}
    policy_presence: list[bool] = []
    seen_targets: set[tuple[str, str]] = set()
    for record in records:
        if not hasattr(record, "probability"):
            raise ValueError(
                "binary_probability prediction record requires probability"
            )
        probability = getattr(record, "probability")
        if isinstance(probability, bool):
            raise ValueError("binary probability must be numeric")
        probability = float(probability)
        if not np.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("binary probability must be finite and in [0, 1]")
        key = (record.instance_id, str(record.sku_id))
        if key not in targets:
            raise ValueError(f"Prediction has no matching binary target: {key!r}")
        if key in seen_targets:
            raise ValueError(f"Duplicate binary prediction for {key!r}")
        seen_targets.add(key)
        realized = targets[key]
        brier.append((probability - realized) ** 2)
        # Stable Bernoulli log loss with a bounded probability.  The clipping
        # only handles exact endpoints; it does not affect ordinary values.
        epsilon = np.finfo(float).eps
        clipped = min(1.0 - epsilon, max(epsilon, probability))
        log_losses.append(
            -(realized * np.log(clipped) + (1.0 - realized) * np.log1p(-clipped))
        )
        raw = getattr(record, "raw_probability", None)
        raw_value = probability if raw is None else float(raw)
        if not np.isfinite(raw_value):
            raise ValueError("raw_probability must be finite")
        raw_probabilities.append(raw_value)
        count = getattr(record, "probability_projection_count", 0)
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise ValueError("probability_projection_count must be a non-negative integer")
        if int(count) < 0:
            raise ValueError("probability_projection_count must be a non-negative integer")
        projection_counts.append(int(count))
        policy = getattr(record, "output_policy", None)
        policy_presence.append(policy is not None)
        if isinstance(policy, dict):
            policy_id = policy.get("policy_id")
            if policy_id is not None:
                policy_payload = dict(policy)
                output_policies.add(str(policy_id))
                output_policy_values.setdefault(
                    json.dumps(policy_payload, sort_keys=True, separators=(",", ":")),
                    policy_payload,
                )
        elif policy is not None:
            policy_id = getattr(policy, "policy_id", None)
            if policy_id is not None:
                identity = getattr(policy, "identity", None)
                policy_payload = identity() if callable(identity) else {"policy_id": str(policy_id)}
                if not isinstance(policy_payload, dict):
                    raise ValueError("Prediction record output_policy must be a mapping")
                output_policies.add(str(policy_id))
                output_policy_values.setdefault(
                    json.dumps(policy_payload, sort_keys=True, separators=(",", ":")),
                    dict(policy_payload),
                )
    if seen_targets != set(targets):
        raise ValueError(
            "binary_probability predictions must cover every binary target exactly once"
        )
    mean_brier = float(np.mean(brier)) if brier else 0.0
    mean_log_loss = float(np.mean(log_losses)) if log_losses else 0.0
    output: dict[str, Any] = {
        "prediction_kind": "binary_probability",
        "metric": "brier_loss",
        "brier_loss": mean_brier,
        "mean_brier_loss": mean_brier,
        "log_loss": mean_log_loss,
        "mean_log_loss": mean_log_loss,
        "record_count": len(records),
        "per_record_brier_loss": brier,
        "per_record_log_loss": log_losses,
        "raw_probability_mean": (
            float(np.mean(raw_probabilities)) if raw_probabilities else 0.0
        ),
        "projected_record_count": int(sum(count > 0 for count in projection_counts)),
        "projected_value_count": int(sum(projection_counts)),
    }
    if len(output_policies) > 1 or len(output_policy_values) > 1 or (
        output_policies and not all(policy_presence)
    ):
        raise ValueError("One prediction group cannot mix output policies")
    if output_policies:
        output["output_policy_id"] = next(iter(output_policies))
        output["output_policy"] = next(iter(output_policy_values.values()))
    return output


def evaluate_predictions(
    instances: list[Instance], records: list[PredictionRecord]
) -> dict[str, Any]:
    kinds = {_prediction_kind(record) for record in records}
    if len(kinds) > 1:
        raise ValueError("One prediction group cannot mix Brier and pinball records")
    if kinds == {"binary_probability"}:
        return _evaluate_binary_predictions(instances, records)
    targets = _target_map(instances)
    pinball_losses = []
    median_errors = []
    squared_errors = []
    coverage_hits = []
    widths = []
    interval_scores = []
    oracle_mae = []
    for record in records:
        target = targets[(record.instance_id, record.sku_id)]
        realized = target["realized"]
        q10 = float(record.quantiles["q10"])
        q50 = float(record.quantiles["q50"])
        q90 = float(record.quantiles["q90"])
        pinball_losses.extend(
            [
                _pinball(q10, realized, 0.10),
                _pinball(q50, realized, 0.50),
                _pinball(q90, realized, 0.90),
            ]
        )
        median_errors.append(abs(q50 - realized))
        squared_errors.append((q50 - realized) ** 2)
        coverage_hits.append(float(q10 <= realized <= q90))
        widths.append(max(0.0, q90 - q10))
        width = max(0.0, q90 - q10)
        score = width
        if realized < q10:
            score += (2 / 0.8) * (q10 - realized)
        elif realized > q90:
            score += (2 / 0.8) * (realized - q90)
        interval_scores.append(score)
        oracle_mae.append(abs(q50 - target["q50"]))
    return {
        "prediction_kind": "quantile",
        "metric": "mean_pinball_loss",
        "mean_pinball_loss": float(np.mean(pinball_losses)) if pinball_losses else 0.0,
        "median_mae": float(np.mean(median_errors)) if median_errors else 0.0,
        "median_rmse": float(np.sqrt(np.mean(squared_errors))) if squared_errors else 0.0,
        "interval_coverage": float(np.mean(coverage_hits)) if coverage_hits else 0.0,
        "interval_width": float(np.mean(widths)) if widths else 0.0,
        "interval_score": float(np.mean(interval_scores)) if interval_scores else 0.0,
        "oracle_q50_mae": float(np.mean(oracle_mae)) if oracle_mae else 0.0,
    }
