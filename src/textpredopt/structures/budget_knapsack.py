"""Exact budget-coupled knapsack structure for vulnerability patching."""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import reduce
from math import gcd
from typing import Any

import numpy as np

from textpredopt.compat import dataclass
from textpredopt.structures.base import DecisionStructure


RANDOM_UNDER_BUDGET_POLICIES = frozenset(
    {
        "random_under_budget",
        "random_selection_under_budget",
        "random-selection-under-budget",
    }
)
"""Every name the random budget-filling floor is declared under."""

TRIVIAL_POLICY_NAMES = RANDOM_UNDER_BUDGET_POLICIES | {"always_wait", "always_act"}
"""Every floor name :meth:`BudgetKnapsackStructure.trivial_policy` accepts."""


@dataclass(slots=True)
class BudgetKnapsackSolution:
    """A binary patch plan and its net-value objective.

    ``objective_value`` is the sum of :func:`net_value_if_patched` over the
    patched items, at whichever probabilities the plan was solved on. A
    trivial floor reports ``0.0`` here: it was not solved for value, so the
    field carries no comparable number.
    """

    actions: dict[str, float]
    objective_value: float
    budget: float
    patch_cost: float


def expected_loss_avoided(probability: float, parameters: Mapping[str, Any]) -> float:
    """Return gross expected exploit loss avoided by patching one item.

    This is gross: it does not subtract the patch cost or add the wait cost a
    patched item no longer pays. It is not, by itself, the quantity the
    solver, the oracle, or ``realized_objective`` maximizes; see
    :func:`net_value_if_patched` for that.
    """

    probability_value = max(0.0, min(1.0, float(probability)))
    loss = float(parameters["loss_if_exploited"])
    residual = float(parameters["residual_loss_if_patched"])
    return probability_value * max(loss - residual, 0.0)


def net_value_if_patched(probability: float, parameters: Mapping[str, Any]) -> float:
    """Return one item's net contribution to the scored patching objective.

    This is ``expected_loss_avoided`` plus the wait cost a patched item no
    longer pays, minus its patch cost -- the same three terms
    :meth:`BudgetKnapsackStructure.realized_objective` sums over patched
    items (with ``probability`` replaced by the realized 0/1 event there). A
    solver that maximizes the sum of this quantity over a budget-feasible
    subset is therefore maximizing exactly what the harness scores, which
    gross expected loss avoided alone is not: two items can rank one way on
    gross avoided loss and the other way on net value once their patch costs
    differ.

    The result can be negative when an item's expected loss avoided is
    smaller than its patch cost. Callers must not floor it at zero: an item
    with negative net value should be left unpatched even when the budget has
    room left for it.
    """

    wait_cost = float(parameters.get("wait_cost", 0.0))
    patch_cost = float(parameters["patch_cost"])
    return wait_cost + expected_loss_avoided(probability, parameters) - patch_cost


def _fill_budget_in_order(
    order: list[str], parameters: Mapping[str, Mapping[str, Any]], budget: float
) -> dict[str, float]:
    """Patch items in ``order`` until the next one would exceed the budget.

    This is a no-information, budget-feasible floor: it never looks at a
    probability or a realized event, and it never spends past the budget it
    is given. ``always_act`` and ``random_under_budget`` differ only in the
    order they walk.
    """

    actions = {item_id: 0.0 for item_id in order}
    spent = 0.0
    for item_id in order:
        cost = float(parameters[item_id]["patch_cost"])
        if spent + cost <= budget + 1e-12:
            actions[item_id] = 1.0
            spent += cost
    return actions


def _scaled_weights(costs: list[float], precision: int) -> tuple[list[int], int]:
    if precision <= 0:
        raise ValueError("cost_precision must be positive")
    scaled = [int(round(cost * precision)) for cost in costs]
    if any(abs(integer / precision - cost) > 1e-9 for integer, cost in zip(scaled, costs)):
        raise ValueError("Patch costs exceed the configured integer cost precision")
    divisor = reduce(gcd, scaled)
    return [value // divisor for value in scaled], divisor


def solve_budget_knapsack(
    *,
    sku_params: Mapping[str, Mapping[str, Any]],
    predicted_probabilities: Mapping[str, float],
    budget_fraction: float,
    cost_precision: int = 1000,
) -> BudgetKnapsackSolution:
    """Solve the 0-1 patching knapsack exactly by dynamic programming.

    Patch costs are converted to exact integer units at ``cost_precision`` and
    divided by their greatest common divisor. A one-dimensional value table and
    a per-item take matrix then enumerate every attainable cost up to the
    budget in ``O(nB)`` time and ``O(nB)`` reconstruction memory. This is exact
    for costs representable at the configured precision and is tractable for
    the roughly 128 items in a CyberActWait evaluation split.

    Each item's value in the table is :func:`net_value_if_patched`, not gross
    expected loss avoided, so the plan this function returns is the argmax of
    what :meth:`BudgetKnapsackStructure.realized_objective` scores. Net value
    can be negative, and the table is read off as the maximum over every
    attainable spend from 0 up to the budget rather than only at the budget
    itself, so an item whose net value is negative is left unpatched even when
    the budget has room left for it: spending on it would only lower the
    total.

    Among equally valuable plans, the solver chooses the plan using the most
    budget. This only matters between plans that are genuinely tied on net
    value, for example two items with equal, exactly zero net value; it never
    prefers a plan that spends more for a lower or equal net value than a
    plan that spends less.
    """

    fraction = float(budget_fraction)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("budget_fraction must be finite and in [0, 1]")
    item_ids = sorted(str(item_id) for item_id in sku_params)
    if set(item_ids) != {str(item_id) for item_id in predicted_probabilities}:
        raise ValueError("Predicted probabilities must cover every configured item")
    costs = [float(sku_params[item_id]["patch_cost"]) for item_id in item_ids]
    if any(not math.isfinite(cost) or cost <= 0.0 for cost in costs):
        raise ValueError("Patch costs must be finite and positive")
    values = np.asarray(
        [
            net_value_if_patched(
                float(predicted_probabilities[item_id]), sku_params[item_id]
            )
            for item_id in item_ids
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(values)):
        raise ValueError("Net patching values must be finite")
    weights, divisor = _scaled_weights(costs, int(cost_precision))
    total_scaled = sum(weights)
    capacity = min(total_scaled, int(math.floor(total_scaled * fraction + 1e-12)))
    unreachable = -np.inf
    best = np.full(capacity + 1, unreachable, dtype=float)
    best[0] = 0.0
    take = np.zeros((len(item_ids), capacity + 1), dtype=bool)
    for item_index, (weight, value) in enumerate(zip(weights, values)):
        previous = best.copy()
        if weight <= capacity:
            candidate = previous[:-weight] + value
            improves = candidate > best[weight:]
            reachable = np.isfinite(candidate)
            chosen = improves & reachable
            best[weight:][chosen] = candidate[chosen]
            take[item_index, weight:][chosen] = True
    # The optimum can sit below full spend: a subset spending less can score
    # higher than any superset of it once an added item's net value is
    # negative, so the maximum is taken over every attainable spend up to the
    # budget rather than only at the budget itself.
    maximum = float(np.max(best))
    tied = np.flatnonzero(np.isclose(best, maximum, rtol=0.0, atol=1e-12))
    selected_weight = int(tied[-1])
    actions = {item_id: 0.0 for item_id in item_ids}
    cursor = selected_weight
    for item_index in range(len(item_ids) - 1, -1, -1):
        if take[item_index, cursor]:
            actions[item_ids[item_index]] = 1.0
            cursor -= weights[item_index]
    selected_cost = sum(
        cost for item_id, cost in zip(item_ids, costs) if actions[item_id] >= 0.5
    )
    budget = capacity * divisor / int(cost_precision)
    return BudgetKnapsackSolution(
        actions=actions,
        objective_value=maximum,
        budget=float(budget),
        patch_cost=float(selected_cost),
    )


class BudgetKnapsackStructure(
    DecisionStructure[float, BudgetKnapsackSolution, float]
):
    """Budget-coupled binary patch prioritization.

    Summaries map CVE identifiers to event probabilities. Parameters contain
    ``sku_params`` and ``budget_fraction``; optional ``cost_precision`` controls
    exact cost scaling. The solve objective is net value if patched -- expected
    exploit loss avoided plus wait cost saved, minus patch cost -- with total
    patch cost constrained to the configured fraction of the all-item patch
    cost. Realized scoring sums the same net quantity, with the realized event
    in place of the predicted probability, over the items actually patched, so
    the solver, the oracle and the realized score agree on one definition of
    value and an oracle solved on realized labels is the exact argmax of what
    gets scored.

    ``trivial_policy`` accepts ``trivial_policy`` equal to ``always_wait``,
    ``always_act``, or ``random_under_budget`` in the parameter mapping, and
    every one of them is budget-feasible: ``always_wait`` spends nothing,
    ``always_act`` patches items in sorted item-id order until the next one
    would exceed the budget, and ``random_under_budget`` does the same over a
    seeded random order. A floor that could not itself be executed inside the
    declared budget is not a policy a decision-maker could have chosen, and
    scoring the oracle against it overstates the oracle's advantage by
    whatever the infeasible floor overspent. The random floor is reproducible
    from optional ``random_seed``.
    """

    structure_id = "budget_knapsack"

    def solve(
        self,
        predicted_summaries: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> BudgetKnapsackSolution:
        """Return the exact budget-feasible plan for predicted risks."""

        return solve_budget_knapsack(
            sku_params=dict(instance_parameters["sku_params"]),
            predicted_probabilities=predicted_summaries,
            budget_fraction=float(instance_parameters["budget_fraction"]),
            cost_precision=int(instance_parameters.get("cost_precision", 1000)),
        )

    def oracle(
        self,
        oracle_summaries: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> BudgetKnapsackSolution:
        """Return the exact plan when realized binary labels are the risks."""

        return self.solve(oracle_summaries, instance_parameters)

    def trivial_policy(
        self, instance_parameters: Mapping[str, Any]
    ) -> BudgetKnapsackSolution:
        """Return one declared no-model floor policy."""

        parameters = dict(instance_parameters["sku_params"])
        item_ids = sorted(str(item_id) for item_id in parameters)
        policy = str(instance_parameters.get("trivial_policy", "always_wait"))
        if policy == "always_wait":
            actions = {item_id: 0.0 for item_id in item_ids}
        elif policy == "always_act":
            fraction = float(instance_parameters["budget_fraction"])
            if not 0.0 <= fraction <= 1.0:
                raise ValueError("budget_fraction must be in [0, 1]")
            budget = fraction * sum(
                float(parameters[item_id]["patch_cost"]) for item_id in item_ids
            )
            actions = _fill_budget_in_order(item_ids, parameters, budget)
        elif policy in RANDOM_UNDER_BUDGET_POLICIES:
            fraction = float(instance_parameters["budget_fraction"])
            if not 0.0 <= fraction <= 1.0:
                raise ValueError("budget_fraction must be in [0, 1]")
            budget = fraction * sum(
                float(parameters[item_id]["patch_cost"]) for item_id in item_ids
            )
            rng = np.random.default_rng(int(instance_parameters.get("random_seed", 0)))
            order = [item_ids[int(index)] for index in rng.permutation(len(item_ids))]
            actions = _fill_budget_in_order(order, parameters, budget)
        else:
            raise ValueError(f"Unknown knapsack trivial policy: {policy!r}")
        patch_cost = sum(
            float(parameters[item_id]["patch_cost"]) * actions[item_id]
            for item_id in item_ids
        )
        return BudgetKnapsackSolution(
            actions=actions,
            objective_value=0.0,
            budget=float(instance_parameters["budget_fraction"])
            * sum(float(parameters[item_id]["patch_cost"]) for item_id in item_ids),
            patch_cost=float(patch_cost),
        )

    def trivial_policies(
        self, instance_parameters: Mapping[str, Any]
    ) -> dict[str, BudgetKnapsackSolution]:
        """Return all mandatory no-model floor policies by stable name."""

        return {
            policy: self.trivial_policy(
                {**dict(instance_parameters), "trivial_policy": policy}
            )
            for policy in (
                "always_wait",
                "always_act",
                "random_selection_under_budget",
            )
        }

    def realized_objective(
        self,
        decision: BudgetKnapsackSolution,
        realized_outcomes: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> float:
        """Return the realized net value summed over the patched items.

        Each patched item contributes :func:`net_value_if_patched` evaluated
        at its realized 0/1 event in place of a predicted probability -- the
        same per-item quantity the solver and the oracle maximize the sum of.
        A decision whose actions match the oracle's therefore scores exactly
        the oracle's own objective value. An unpatched item contributes
        nothing: it costs the same under this decision as it would have
        under the always-wait floor, so relative to that floor its net
        contribution is zero.
        """

        parameters = dict(instance_parameters["sku_params"])
        if set(decision.actions) != set(parameters):
            raise ValueError("Decision actions must cover every configured item")
        if set(realized_outcomes) != set(parameters):
            raise ValueError("Realized events must cover every configured item")
        total = 0.0
        for item_id, action in decision.actions.items():
            if float(action) < 0.5:
                continue
            total += net_value_if_patched(
                float(realized_outcomes[item_id]), parameters[item_id]
            )
        return float(total)

    def normalize_metric(
        self,
        *,
        achieved_value: float,
        oracle_value: float,
        trivial_value: float,
    ) -> float | None:
        """Scale a maximization objective to trivial=0 and oracle=1."""

        if not all(
            math.isfinite(value)
            for value in (achieved_value, oracle_value, trivial_value)
        ):
            raise ValueError("Metric anchors and achieved value must be finite")
        denominator = oracle_value - trivial_value
        if denominator == 0.0:
            return None
        return float((achieved_value - trivial_value) / denominator)


STRUCTURE = BudgetKnapsackStructure()
