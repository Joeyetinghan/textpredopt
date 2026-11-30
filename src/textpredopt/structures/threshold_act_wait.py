"""Threshold act-vs-wait optimizer for vulnerability prioritization."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from textpredopt.harness.schemas import PredictionRecord
from textpredopt.compat import dataclass
from textpredopt.structures.base import DecisionStructure


@dataclass(slots=True)
class ActWaitSolution:
    actions: dict[str, float]
    objective_value: float
    expected_cost: float
    realized_cost: float
    oracle_cost: float
    regret: float


def predicted_probability_from_record(record: PredictionRecord) -> float:
    """Return the event probability used by the act/wait optimizers.

    Probability records introduced by the binary-primary path carry an
    explicit ``prediction_kind`` and ``probability`` field.  They must be
    dispatched by that kind so a missing probability cannot silently fall back
    to a default or to a quantile field.  Historical quantile records retain
    the old clipped-q50 behaviour (records predating ``prediction_kind`` are
    treated as legacy quantile records).
    """

    prediction_kind = getattr(record, "prediction_kind", None)
    if prediction_kind in (None, "quantile", "quantiles"):
        quantiles = getattr(record, "quantiles", None)
        if not isinstance(quantiles, Mapping) or "q50" not in quantiles:
            raise ValueError(
                "Legacy quantile prediction record must contain quantiles.q50"
            )
        value = float(quantiles["q50"])
        if not math.isfinite(value):
            raise ValueError("Legacy quantile q50 must be finite")
        return max(0.0, min(1.0, value))
    if prediction_kind == "binary_probability":
        if not hasattr(record, "probability"):
            raise ValueError(
                "binary_probability prediction record requires probability"
            )
        value = getattr(record, "probability")
        if isinstance(value, bool):
            raise ValueError("binary probability must be numeric")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("binary probability must be numeric") from exc
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("binary probability must be finite and in [0, 1]")
        return value
    raise ValueError(f"Unknown prediction_kind: {prediction_kind!r}")


def degenerate_policy_reason(actions: Mapping[str, float]) -> str | None:
    """Return why a solved act/wait policy is degenerate, or ``None``.

    ``"never_act"`` reproduces the always-wait trivial anchor exactly, so it
    scores a normalized regret of exactly 1.000 whatever the predictions rank
    like; ``"always_act"`` is the other constant policy. Both are worth flagging
    beside a reported metric, because a constant policy and a policy that
    decides badly are indistinguishable from the number alone.
    """

    values = [float(action) >= 0.5 for action in actions.values()]
    if not values:
        return None
    if not any(values):
        return "never_act"
    if all(values):
        return "always_act"
    return None


def expected_cost_for_action(
    *,
    action: float,
    probability: float,
    patch_cost: float,
    wait_cost: float,
    loss_if_exploited: float,
    residual_loss_if_patched: float,
) -> float:
    """Expected cost for one act/wait decision."""

    if float(action) >= 0.5:
        return float(patch_cost) + float(probability) * float(residual_loss_if_patched)
    return float(wait_cost) + float(probability) * float(loss_if_exploited)


def realized_cost_for_action(
    *,
    action: float,
    realized_event: float,
    patch_cost: float,
    wait_cost: float,
    loss_if_exploited: float,
    residual_loss_if_patched: float,
) -> float:
    """Realized cost for one act/wait decision."""

    if float(action) >= 0.5:
        return float(patch_cost) + float(realized_event) * float(residual_loss_if_patched)
    return float(wait_cost) + float(realized_event) * float(loss_if_exploited)


def oracle_action_for_realization(
    *,
    realized_event: float,
    patch_cost: float,
    wait_cost: float,
    loss_if_exploited: float,
    residual_loss_if_patched: float,
) -> float:
    """Choose the hindsight-minimum action for a realized event."""

    act_cost = realized_cost_for_action(
        action=1.0,
        realized_event=realized_event,
        patch_cost=patch_cost,
        wait_cost=wait_cost,
        loss_if_exploited=loss_if_exploited,
        residual_loss_if_patched=residual_loss_if_patched,
    )
    wait_cost_value = realized_cost_for_action(
        action=0.0,
        realized_event=realized_event,
        patch_cost=patch_cost,
        wait_cost=wait_cost,
        loss_if_exploited=loss_if_exploited,
        residual_loss_if_patched=residual_loss_if_patched,
    )
    return 1.0 if act_cost <= wait_cost_value else 0.0


def choose_action(
    *,
    probability: float,
    patch_cost: float,
    wait_cost: float,
    loss_if_exploited: float,
    residual_loss_if_patched: float,
    threshold_override: float | None = None,
) -> float:
    """Choose act=1.0 or wait=0.0 using the threshold rule."""

    p = max(0.0, min(1.0, float(probability)))
    if threshold_override is not None:
        return 1.0 if p >= float(threshold_override) else 0.0
    if float(loss_if_exploited) <= float(residual_loss_if_patched):
        return 0.0
    threshold = (float(patch_cost) - float(wait_cost)) / (
        float(loss_if_exploited) - float(residual_loss_if_patched)
    )
    threshold = max(0.0, min(1.0, threshold))
    return 1.0 if p >= threshold else 0.0


def solve_threshold_act_wait(
    *,
    sku_params: dict[str, dict[str, Any]],
    predicted_probabilities: dict[str, float],
    threshold_override: float | None = None,
) -> dict[str, float]:
    """Return actions by SKU: 1.0 means act, 0.0 means wait."""

    actions: dict[str, float] = {}
    for sku_id, params in sku_params.items():
        actions[sku_id] = choose_action(
            probability=float(predicted_probabilities.get(sku_id, 0.0)),
            patch_cost=float(params["patch_cost"]),
            wait_cost=float(params.get("wait_cost", 0.0)),
            loss_if_exploited=float(params["loss_if_exploited"]),
            residual_loss_if_patched=float(params["residual_loss_if_patched"]),
            threshold_override=threshold_override,
        )
    return actions


class ThresholdActWaitStructure(
    DecisionStructure[float, dict[str, float], float]
):
    """Independent binary act/wait decisions with cost minimization.

    Summaries map item identifiers to event probabilities. Parameters contain
    ``sku_params`` keyed by item identifier and may contain
    ``threshold_override``. Decisions map identifiers to ``1.0`` (act) or
    ``0.0`` (wait); realized outcomes are binary event indicators.
    """

    structure_id = "threshold_act_wait"

    def solve(
        self,
        predicted_summaries: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> dict[str, float]:
        threshold = instance_parameters.get("threshold_override")
        return solve_threshold_act_wait(
            sku_params=dict(instance_parameters["sku_params"]),
            predicted_probabilities={
                str(item_id): float(probability)
                for item_id, probability in predicted_summaries.items()
            },
            threshold_override=None if threshold is None else float(threshold),
        )

    def oracle(
        self,
        oracle_summaries: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> dict[str, float]:
        return solve_threshold_act_wait(
            sku_params=dict(instance_parameters["sku_params"]),
            predicted_probabilities={
                str(item_id): float(probability)
                for item_id, probability in oracle_summaries.items()
            },
            threshold_override=None,
        )

    def trivial_policy(
        self, instance_parameters: Mapping[str, Any]
    ) -> dict[str, float]:
        return {
            str(item_id): 0.0
            for item_id in dict(instance_parameters["sku_params"])
        }

    def realized_objective(
        self,
        decision: dict[str, float],
        realized_outcomes: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> float:
        sku_parameters = dict(instance_parameters["sku_params"])
        if set(decision) != set(sku_parameters):
            raise ValueError("Decision actions must cover every configured item")
        if set(realized_outcomes) != set(sku_parameters):
            raise ValueError("Realized events must cover every configured item")
        return float(
            sum(
                realized_cost_for_action(
                    action=float(decision[item_id]),
                    realized_event=float(realized_outcomes[item_id]),
                    patch_cost=float(parameters["patch_cost"]),
                    wait_cost=float(parameters.get("wait_cost", 0.0)),
                    loss_if_exploited=float(parameters["loss_if_exploited"]),
                    residual_loss_if_patched=float(
                        parameters["residual_loss_if_patched"]
                    ),
                )
                for item_id, parameters in sku_parameters.items()
            )
        )

    def normalize_metric(
        self,
        *,
        achieved_value: float,
        oracle_value: float,
        trivial_value: float,
    ) -> float | None:
        if not all(
            math.isfinite(value)
            for value in (achieved_value, oracle_value, trivial_value)
        ):
            raise ValueError("Metric anchors and achieved value must be finite")
        denominator = trivial_value - oracle_value
        if denominator == 0.0:
            return None
        return float((trivial_value - achieved_value) / denominator)


STRUCTURE = ThresholdActWaitStructure()
