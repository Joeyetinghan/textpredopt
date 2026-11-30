"""Fixed-capacity patching knapsack (CyberPatch decision amendment v3).

A successor to :mod:`textpredopt.structures.threshold_act_wait` and
:mod:`textpredopt.structures.budget_knapsack` for the CyberPatch decision
task. Those two modules are unchanged.

Decision
    Choose a patch set ``S`` that maximizes ``sum_{i in S} p_i * (L_i - r_i)``
    subject to ``sum_{i in S} c_i <= B``, where ``p_i`` is the predicted event
    probability, ``L_i`` the loss if exploited, ``r_i`` the residual loss if
    patched, ``c_i`` the patch cost and ``B`` a fixed capacity equal to a
    stated fraction of the cohort's total patch cost. Patch cost is capacity
    use only: it is not subtracted from an item's value. The wait cost must be
    zero (a nonzero wait cost is refused, not ignored).

Why not a threshold. ``budget_knapsack`` maximizes the net value
``p (L - r) - c``, which is negative for most rows at a low base rate, so that
structure drops those rows and reduces to the threshold rule whenever the
budget does not bind. Here patch cost is not subtracted, so a weak forecast
still ranks rows by predicted avoided loss per unit of capacity and is not
forced to patch nothing. This removes that one source of identical regret. It
does not guarantee distinct results: a row with predicted value 0 is never
patched, indivisible costs can leave capacity unused, and different plans can
catch the same positives, so regret ties remain possible and are reported.

Realized loss
    ``sum over positives not patched of L_i`` plus ``sum over positives
    patched of r_i``. Negatives contribute nothing. The oracle solves the same
    knapsack with the realized 0/1 labels as probabilities, so it is the exact
    minimizer of realized loss under the same capacity and regret is
    non-negative for every feasible plan.

Solver
    Exact dynamic programming over integer cost units (costs times
    ``cost_precision``, divided by their greatest common divisor), the same
    sizing as the registered ``budget_knapsack`` and the v2 builder's Option B
    preflight. A size guard (``max_dp_cells``) refuses a table of
    ``n * (capacity + 1)`` cells at or above the limit.

Floating point and tie rule
    Values are float64 and the DP adds them in ascending sorted item id
    order. The returned plan attains the exact maximum of the DP table (no
    tolerance). Two plans tie only when their float64 sums are bit-equal.
    Among tied plans the one with the least capacity use is returned, and an
    update replaces a stored plan only on strict improvement, so on equal value
    the plan found earlier in sorted id order is kept. The plan is rebuilt from
    the take table, its value is re-summed in the same order and must equal the
    table maximum exactly, otherwise an error is raised.

Scoring rules
    Realized events must be exactly 0 or 1, actions exactly 0 or 1, item keys
    must match exactly, and ``0 <= r_i <= L_i``. Spend and the permitted
    capacity are recomputed from the actions and the instance parameters, never
    taken from a plan's own report. A regret below ``-FEASIBLE_TOLERANCE``
    raises; a negative value of smaller magnitude is floating-point noise and is
    clamped to 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import reduce
from math import gcd
from typing import Any

import numpy as np

from textpredopt.compat import dataclass
from textpredopt.structures.base import DecisionStructure

DEFAULT_COST_PRECISION = 1000
DEFAULT_MAX_DP_CELLS = 50_400_000
FEASIBLE_TOLERANCE = 1e-9
#: Fixed positive probability used by the constant-probability comparator.
CONSTANT_COMPARATOR_PROBABILITY = 0.5

BASELINE_POLICIES = frozenset(
    {"always_wait", "random_under_budget", "cvss_ranked", "constant_probability"}
)


class CapacityDPGuard(ValueError):
    """The exact-DP table would reach the configured size limit."""


@dataclass(slots=True)
class CapacityPlan:
    """A binary patch plan under a fixed capacity.

    ``objective_value`` is the sum of predicted avoided loss over the patched
    rows at whichever probabilities the plan was solved on. A baseline that
    was not solved for value reports ``0.0``. ``patch_cost`` and ``budget`` are
    the plan's own report; scoring recomputes both (see :func:`verify_plan`).
    """

    actions: dict[str, float]
    objective_value: float
    budget: float
    patch_cost: float
    capacity_units: int
    cost_divisor: int
    dp_cells: int


def avoided_loss(parameters: Mapping[str, Any]) -> float:
    """``L - r`` for one item (non-negative once the parameters are validated)."""

    return float(parameters["loss_if_exploited"]) - float(parameters["residual_loss_if_patched"])


def _validate_params(sku_params: Mapping[str, Mapping[str, Any]]) -> list[str]:
    item_ids = sorted(str(item_id) for item_id in sku_params)
    if not item_ids:
        raise ValueError("A cohort needs at least one item")
    if len(item_ids) != len(sku_params):
        raise ValueError("Item ids collide after string conversion")
    for item_id in item_ids:
        params = sku_params[item_id]
        cost = float(params["patch_cost"])
        if not math.isfinite(cost) or cost <= 0.0:
            raise ValueError("Patch costs must be finite and positive")
        loss = float(params["loss_if_exploited"])
        residual = float(params["residual_loss_if_patched"])
        if not math.isfinite(loss) or not math.isfinite(residual):
            raise ValueError("Loss parameters must be finite")
        if not 0.0 <= residual <= loss:
            raise ValueError("Loss parameters must satisfy 0 <= residual <= loss")
        wait = float(params.get("wait_cost", 0.0))
        if not math.isfinite(wait) or wait != 0.0:
            raise ValueError("capacity_knapsack requires wait_cost equal to 0")
    return item_ids


def validate_binary_mapping(
    values: Mapping[str, float], item_ids: Sequence[str], what: str
) -> dict[str, float]:
    """Exact key coverage and values exactly 0 or 1."""

    if set(str(k) for k in values) != set(item_ids) or len(values) != len(item_ids):
        raise ValueError(f"{what} must cover every configured item exactly once")
    out: dict[str, float] = {}
    for item_id in item_ids:
        value = float(values[item_id])
        if not math.isfinite(value) or value not in (0.0, 1.0):
            raise ValueError(f"{what} must be exactly 0 or 1")
        out[item_id] = value
    return out


def scaled_weights(
    costs: Sequence[float], precision: int = DEFAULT_COST_PRECISION
) -> tuple[list[int], int]:
    """Integer cost units at ``precision``, divided by their gcd."""

    if precision <= 0:
        raise ValueError("cost_precision must be positive")
    scaled = [int(round(cost * precision)) for cost in costs]
    if any(abs(value / precision - cost) > 1e-9 for value, cost in zip(scaled, costs)):
        raise ValueError("Patch costs exceed the configured integer cost precision")
    if any(value < 1 for value in scaled):
        raise ValueError("Scaled patch costs must be positive integers")
    divisor = reduce(gcd, scaled)
    return [value // divisor for value in scaled], divisor


def capacity_units(weights: Sequence[int], fraction: float) -> int:
    """Capacity in integer units: floor of ``fraction`` of the total weight."""

    value = float(fraction)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("budget_fraction must be finite and in [0, 1]")
    total = sum(weights)
    return min(total, int(math.floor(total * value + 1e-12)))


def dp_size(
    costs: Sequence[float],
    fraction: float,
    precision: int = DEFAULT_COST_PRECISION,
) -> dict[str, Any]:
    """Size of the exact-DP table for a cohort and capacity fraction."""

    weights, divisor = scaled_weights(costs, precision)
    capacity = capacity_units(weights, fraction)
    return {
        "n": len(weights),
        "gcd_divisor": divisor,
        "total_weight_units": sum(weights),
        "capacity_units": capacity,
        "budget_cost": capacity * divisor / precision,
        "dp_cells": len(weights) * (capacity + 1),
    }


def clip_probabilities(
    item_ids: Sequence[str], predicted_probabilities: Mapping[str, float]
) -> tuple[dict[str, float], int, int]:
    """Probabilities clipped to [0, 1] with the number clipped below and above."""

    if set(item_ids) != {str(item_id) for item_id in predicted_probabilities}:
        raise ValueError("Predicted probabilities must cover every configured item")
    clipped: dict[str, float] = {}
    below = above = 0
    for item_id in item_ids:
        probability = float(predicted_probabilities[item_id])
        if not math.isfinite(probability):
            raise ValueError("Predicted probabilities must be finite")
        if probability < 0.0:
            below += 1
        elif probability > 1.0:
            above += 1
        clipped[item_id] = max(0.0, min(1.0, probability))
    return clipped, below, above


def solve_capacity_knapsack(
    *,
    sku_params: Mapping[str, Mapping[str, Any]],
    predicted_probabilities: Mapping[str, float],
    budget_fraction: float,
    cost_precision: int = DEFAULT_COST_PRECISION,
    max_dp_cells: int = DEFAULT_MAX_DP_CELLS,
) -> CapacityPlan:
    """Solve the capacity knapsack exactly by dynamic programming."""

    item_ids = _validate_params(sku_params)
    clipped, _, _ = clip_probabilities(item_ids, predicted_probabilities)
    values = np.asarray(
        [clipped[item_id] * avoided_loss(sku_params[item_id]) for item_id in item_ids],
        dtype=float,
    )
    costs = [float(sku_params[item_id]["patch_cost"]) for item_id in item_ids]
    weights, divisor = scaled_weights(costs, int(cost_precision))
    capacity = capacity_units(weights, budget_fraction)
    cells = len(item_ids) * (capacity + 1)
    if cells >= int(max_dp_cells):
        raise CapacityDPGuard(
            f"exact-DP guard reached: n={len(item_ids)}, B={capacity}, nB={cells}"
        )
    best = np.full(capacity + 1, -np.inf, dtype=float)
    best[0] = 0.0
    take = np.zeros((len(item_ids), capacity + 1), dtype=bool)
    for index, (weight, value) in enumerate(zip(weights, values)):
        if weight > capacity:
            continue
        previous = best.copy()
        candidate = previous[:-weight] + value
        improves = candidate > best[weight:]
        chosen = improves & np.isfinite(candidate)
        best[weight:][chosen] = candidate[chosen]
        take[index, weight:][chosen] = True
    # Exact maximum, no tolerance. The smallest capacity use that attains it.
    maximum = float(np.max(best))
    spend = int(np.flatnonzero(best == maximum)[0])
    actions = {item_id: 0.0 for item_id in item_ids}
    chosen_indices: list[int] = []
    cursor = spend
    for index in range(len(item_ids) - 1, -1, -1):
        if take[index, cursor]:
            actions[item_ids[index]] = 1.0
            chosen_indices.append(index)
            cursor -= weights[index]
    if cursor != 0:
        raise RuntimeError("capacity_knapsack reconstruction did not return to capacity 0")
    chosen_indices.sort()
    # Re-sum in DP order. Bit-equal to the table maximum by construction.
    rebuilt = 0.0
    for index in chosen_indices:
        rebuilt += float(values[index])
    if rebuilt != maximum:
        raise RuntimeError(
            f"capacity_knapsack reconstruction objective {rebuilt!r} differs from table maximum {maximum!r}"
        )
    spent_units = sum(weights[index] for index in chosen_indices)
    if spent_units != spend or spent_units > capacity:
        raise RuntimeError("capacity_knapsack reconstruction spend is inconsistent")
    patch_cost = sum(c for item_id, c in zip(item_ids, costs) if actions[item_id] >= 0.5)
    return CapacityPlan(
        actions=actions,
        objective_value=maximum,
        budget=capacity * divisor / int(cost_precision),
        patch_cost=float(patch_cost),
        capacity_units=capacity,
        cost_divisor=divisor,
        dp_cells=cells,
    )


def _budget(sku_params: Mapping[str, Mapping[str, Any]], fraction: float, precision: int):
    item_ids = _validate_params(sku_params)
    costs = [float(sku_params[item_id]["patch_cost"]) for item_id in item_ids]
    weights, divisor = scaled_weights(costs, precision)
    capacity = capacity_units(weights, fraction)
    return item_ids, costs, weights, divisor, capacity


def verify_plan(
    actions: Mapping[str, float],
    sku_params: Mapping[str, Mapping[str, Any]],
    budget_fraction: float,
    cost_precision: int = DEFAULT_COST_PRECISION,
) -> dict[str, Any]:
    """Recompute spend and the permitted capacity from authoritative inputs.

    Raises when the actions are not binary, do not cover the cohort, or spend
    more than the capacity implied by ``budget_fraction``.
    """

    item_ids, costs, weights, divisor, capacity = _budget(
        sku_params, budget_fraction, int(cost_precision)
    )
    checked = validate_binary_mapping(actions, item_ids, "Actions")
    spent = sum(w for item_id, w in zip(item_ids, weights) if checked[item_id] >= 0.5)
    if spent > capacity:
        raise ValueError("Plan spends more than the permitted capacity")
    return {
        "spent_units": spent,
        "capacity_units": capacity,
        "patch_cost": sum(c for item_id, c in zip(item_ids, costs) if checked[item_id] >= 0.5),
        "budget": capacity * divisor / int(cost_precision),
        "rows_patched": sum(1 for v in checked.values() if v >= 0.5),
    }


def _check_reported(plan: CapacityPlan, recomputed: Mapping[str, Any]) -> None:
    if (
        abs(float(plan.patch_cost) - float(recomputed["patch_cost"])) > FEASIBLE_TOLERANCE
        or abs(float(plan.budget) - float(recomputed["budget"])) > FEASIBLE_TOLERANCE
    ):
        raise ValueError("Plan's reported spend or budget disagrees with the recomputed values")


def fill_in_order(
    order: Sequence[str],
    sku_params: Mapping[str, Mapping[str, Any]],
    budget_fraction: float,
    cost_precision: int = DEFAULT_COST_PRECISION,
) -> CapacityPlan:
    """Cost-feasible greedy: walk ``order`` and patch every row that still fits.

    A row that does not fit is skipped and the walk continues. The budget is
    the same integer capacity the exact solver uses, so every plan in this
    amendment is held to one capacity.
    """

    item_ids, costs, weights, divisor, capacity = _budget(
        sku_params, budget_fraction, int(cost_precision)
    )
    by_id = dict(zip(item_ids, weights))
    if set(order) != set(item_ids) or len(order) != len(item_ids):
        raise ValueError("Order must list every configured item exactly once")
    actions = {item_id: 0.0 for item_id in item_ids}
    spent = 0
    for item_id in order:
        weight = by_id[item_id]
        if spent + weight <= capacity:
            actions[item_id] = 1.0
            spent += weight
    patch_cost = sum(
        float(sku_params[item_id]["patch_cost"]) for item_id in item_ids if actions[item_id] >= 0.5
    )
    return CapacityPlan(
        actions=actions,
        objective_value=0.0,
        budget=capacity * divisor / int(cost_precision),
        patch_cost=float(patch_cost),
        capacity_units=capacity,
        cost_divisor=divisor,
        dp_cells=0,
    )


def random_under_budget(
    sku_params: Mapping[str, Mapping[str, Any]],
    budget_fraction: float,
    seed: int,
    cost_precision: int = DEFAULT_COST_PRECISION,
) -> CapacityPlan:
    """Seeded random order, cost-feasible fill. Reads no probability or label."""

    item_ids = sorted(str(item_id) for item_id in sku_params)
    rng = np.random.default_rng(int(seed))
    order = [item_ids[int(index)] for index in rng.permutation(len(item_ids))]
    return fill_in_order(order, sku_params, budget_fraction, cost_precision)


def cvss_ranked(
    sku_params: Mapping[str, Mapping[str, Any]],
    cvss_base_scores: Mapping[str, float],
    missing_cvss: Mapping[str, bool],
    budget_fraction: float,
    cost_precision: int = DEFAULT_COST_PRECISION,
) -> CapacityPlan:
    """Practitioner heuristic: CVSS base score descending, cost-feasible fill.

    Rows with an observed score come first, ordered by score descending. Rows
    flagged ``missing_cvss`` come after every observed row, whatever the stored
    score value, and the stored value of a missing row is ignored. Remaining
    ties are broken by item id. This is the frozen interpretation.
    """

    item_ids = sorted(str(item_id) for item_id in sku_params)
    expected = set(item_ids)
    if (
        {str(k) for k in cvss_base_scores} != expected
        or {str(k) for k in missing_cvss} != expected
    ):
        raise ValueError("CVSS scores and missing flags must cover every configured item")

    def key(item_id: str) -> tuple[int, float, str]:
        if bool(missing_cvss[item_id]):
            return (1, 0.0, item_id)
        score = float(cvss_base_scores[item_id])
        if not math.isfinite(score):
            raise ValueError("Observed CVSS scores must be finite")
        return (0, -score, item_id)

    return fill_in_order(sorted(item_ids, key=key), sku_params, budget_fraction, cost_precision)


def constant_probability_plan(
    sku_params: Mapping[str, Mapping[str, Any]],
    budget_fraction: float,
    cost_precision: int = DEFAULT_COST_PRECISION,
    max_dp_cells: int = DEFAULT_MAX_DP_CELLS,
) -> CapacityPlan:
    """Exact knapsack with one fixed positive probability for every row.

    Isolates what loss and cost fields alone buy under this capacity, with no
    learned signal and no label.
    """

    item_ids = _validate_params(sku_params)
    return solve_capacity_knapsack(
        sku_params=sku_params,
        predicted_probabilities={i: CONSTANT_COMPARATOR_PROBABILITY for i in item_ids},
        budget_fraction=budget_fraction,
        cost_precision=cost_precision,
        max_dp_cells=max_dp_cells,
    )


def selection_overlap(plan_a: CapacityPlan, plan_b: CapacityPlan) -> dict[str, Any]:
    """Overlap of the patched sets of two plans on the same cohort."""

    if set(plan_a.actions) != set(plan_b.actions):
        raise ValueError("Plans must cover the same items")
    a = {k for k, v in plan_a.actions.items() if v >= 0.5}
    b = {k for k, v in plan_b.actions.items() if v >= 0.5}
    union = a | b
    return {
        "rows_a": len(a),
        "rows_b": len(b),
        "shared_rows": len(a & b),
        "union_rows": len(union),
        "jaccard": (len(a & b) / len(union)) if union else None,
        "identical": a == b,
    }


def realized_loss(
    actions: Mapping[str, float],
    realized_events: Mapping[str, float],
    sku_params: Mapping[str, Mapping[str, Any]],
) -> float:
    """Loss on the realized positives only; negatives and patch cost add nothing."""

    item_ids = _validate_params(sku_params)
    checked_actions = validate_binary_mapping(actions, item_ids, "Actions")
    checked_events = validate_binary_mapping(realized_events, item_ids, "Realized events")
    total = 0.0
    for item_id in item_ids:
        if checked_events[item_id] < 0.5:
            continue
        params = sku_params[item_id]
        if checked_actions[item_id] >= 0.5:
            total += float(params["residual_loss_if_patched"])
        else:
            total += float(params["loss_if_exploited"])
    return float(total)


def cohort_diagnostics(
    *,
    plan: CapacityPlan,
    realized_events: Mapping[str, float],
    sku_params: Mapping[str, Mapping[str, Any]],
    oracle_plan: CapacityPlan,
    budget_fraction: float,
    cost_precision: int = DEFAULT_COST_PRECISION,
    predicted_probabilities: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Score one plan on one cohort and report degeneracy diagnostics.

    Spend and capacity are recomputed for the plan and for the oracle from the
    actions, ``sku_params`` and ``budget_fraction``.
    """

    item_ids = _validate_params(sku_params)
    events = validate_binary_mapping(realized_events, item_ids, "Realized events")
    plan_check = verify_plan(plan.actions, sku_params, budget_fraction, cost_precision)
    oracle_check = verify_plan(oracle_plan.actions, sku_params, budget_fraction, cost_precision)
    _check_reported(plan, plan_check)
    _check_reported(oracle_plan, oracle_check)
    loss = realized_loss(plan.actions, events, sku_params)
    oracle_loss = realized_loss(oracle_plan.actions, events, sku_params)
    wait_loss = realized_loss({k: 0.0 for k in item_ids}, events, sku_params)
    positives = [k for k in item_ids if events[k] >= 0.5]
    avoidable = sum(avoided_loss(sku_params[k]) for k in positives)
    captured = sum(avoided_loss(sku_params[k]) for k in positives if plan.actions[k] >= 0.5)
    oracle_captured = sum(
        avoided_loss(sku_params[k]) for k in positives if oracle_plan.actions[k] >= 0.5
    )
    regret = loss - oracle_loss
    if regret < -FEASIBLE_TOLERANCE:
        raise ValueError("Regret is negative: the oracle is not optimal under this capacity")
    caught = sum(1 for k in positives if plan.actions[k] >= 0.5)
    distinct = clipped_below = clipped_above = None
    if predicted_probabilities is not None:
        clipped, clipped_below, clipped_above = clip_probabilities(
            item_ids, predicted_probabilities
        )
        distinct = len({round(clipped[k], 12) for k in item_ids})
    return {
        "rows": len(item_ids),
        "positives": len(positives),
        "realized_loss": loss,
        "oracle_loss": oracle_loss,
        "always_wait_loss": wait_loss,
        "regret": max(regret, 0.0),
        "loss_weighted_capture": (captured / avoidable) if avoidable > 0 else None,
        "oracle_loss_weighted_capture": (oracle_captured / avoidable) if avoidable > 0 else None,
        "positives_caught_within_budget": caught,
        "zero_capture": bool(positives) and caught == 0,
        "rows_patched": plan_check["rows_patched"],
        "budget": plan_check["budget"],
        "patch_cost": plan_check["patch_cost"],
        "budget_share_used": (
            plan_check["patch_cost"] / plan_check["budget"] if plan_check["budget"] > 0 else None
        ),
        "never_patches": plan_check["rows_patched"] == 0,
        "distinct_probabilities": distinct,
        "constant_probabilities": None if distinct is None else distinct <= 1,
        "probabilities_clipped_below": clipped_below,
        "probabilities_clipped_above": clipped_above,
    }


def random_baseline_runs(
    *,
    sku_params: Mapping[str, Mapping[str, Any]],
    realized_events: Mapping[str, float],
    oracle_plan: CapacityPlan,
    budget_fraction: float,
    seeds: Sequence[int],
    cost_precision: int = DEFAULT_COST_PRECISION,
) -> dict[str, Any]:
    """Per-seed diagnostics of the random baseline plus seed summaries.

    Seeds are Monte Carlo repetitions on one month, not independent months.
    """

    runs = []
    for seed in seeds:
        diag = cohort_diagnostics(
            plan=random_under_budget(sku_params, budget_fraction, seed, cost_precision),
            realized_events=realized_events,
            sku_params=sku_params,
            oracle_plan=oracle_plan,
            budget_fraction=budget_fraction,
            cost_precision=cost_precision,
        )
        runs.append({"seed": int(seed), **diag})
    if not runs:
        raise ValueError("At least one random seed is required")

    def summary(name: str) -> dict[str, float | None]:
        present = [float(r[name]) for r in runs if r[name] is not None]
        if not present:
            return {"mean": None, "sd": None, "min": None, "max": None}
        arr = np.asarray(present, dtype=float)
        return {
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    return {
        "seeds": [int(s) for s in seeds],
        "runs": runs,
        "regret": summary("regret"),
        "realized_loss": summary("realized_loss"),
        "loss_weighted_capture": summary("loss_weighted_capture"),
        "positives_caught_within_budget": summary("positives_caught_within_budget"),
        "rows_patched": summary("rows_patched"),
        "budget_share_used": summary("budget_share_used"),
        "zero_capture_seeds": sum(1 for r in runs if r["zero_capture"]),
        "seed_note": "seeds are Monte Carlo repetitions within one month, not independent months",
    }


class CapacityKnapsackStructure(DecisionStructure[float, CapacityPlan, float]):
    """Fixed-capacity patch prioritization scored by realized loss (minimized).

    Parameters: ``sku_params`` (item id to ``loss_if_exploited``,
    ``residual_loss_if_patched``, ``patch_cost``, ``wait_cost`` equal to 0),
    ``budget_fraction``, optional ``cost_precision`` and ``max_dp_cells``.
    Summaries map item ids to event probabilities; realized outcomes map item
    ids to 0/1 events. The zero floor for :meth:`normalize_metric` is the
    always-wait plan.
    """

    structure_id = "capacity_knapsack"

    def solve(
        self,
        predicted_summaries: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> CapacityPlan:
        return solve_capacity_knapsack(
            sku_params=dict(instance_parameters["sku_params"]),
            predicted_probabilities=predicted_summaries,
            budget_fraction=float(instance_parameters["budget_fraction"]),
            cost_precision=int(instance_parameters.get("cost_precision", DEFAULT_COST_PRECISION)),
            max_dp_cells=int(instance_parameters.get("max_dp_cells", DEFAULT_MAX_DP_CELLS)),
        )

    def oracle(
        self,
        oracle_summaries: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> CapacityPlan:
        return self.solve(oracle_summaries, instance_parameters)

    def trivial_policy(self, instance_parameters: Mapping[str, Any]) -> CapacityPlan:
        parameters = dict(instance_parameters["sku_params"])
        item_ids = _validate_params(parameters)
        precision = int(instance_parameters.get("cost_precision", DEFAULT_COST_PRECISION))
        _, _, _, divisor, capacity = _budget(
            parameters, float(instance_parameters["budget_fraction"]), precision
        )
        return CapacityPlan(
            actions={item_id: 0.0 for item_id in item_ids},
            objective_value=0.0,
            budget=capacity * divisor / precision,
            patch_cost=0.0,
            capacity_units=capacity,
            cost_divisor=divisor,
            dp_cells=0,
        )

    def realized_objective(
        self,
        decision: CapacityPlan,
        realized_outcomes: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> float:
        parameters = dict(instance_parameters["sku_params"])
        recomputed = verify_plan(
            decision.actions,
            parameters,
            float(instance_parameters["budget_fraction"]),
            int(instance_parameters.get("cost_precision", DEFAULT_COST_PRECISION)),
        )
        _check_reported(decision, recomputed)
        return realized_loss(decision.actions, realized_outcomes, parameters)

    def normalize_metric(
        self,
        *,
        achieved_value: float,
        oracle_value: float,
        trivial_value: float,
    ) -> float | None:
        if not all(
            math.isfinite(value) for value in (achieved_value, oracle_value, trivial_value)
        ):
            raise ValueError("Metric anchors and achieved value must be finite")
        denominator = trivial_value - oracle_value
        if denominator == 0.0:
            return None
        return float((trivial_value - achieved_value) / denominator)


STRUCTURE = CapacityKnapsackStructure()
