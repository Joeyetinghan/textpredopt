"""Tests for the exact budget-coupled vulnerability structure."""

import itertools
import random as random_module

import pytest

from textpredopt.structures.base import DecisionStructure
from textpredopt.structures.budget_knapsack import (
    BudgetKnapsackStructure,
    net_value_if_patched,
)


def _parameters(costs: dict[str, float]) -> dict[str, dict[str, float]]:
    return {
        item_id: {
            "patch_cost": cost,
            "wait_cost": 0.0,
            "loss_if_exploited": 100.0,
            "residual_loss_if_patched": 0.0,
        }
        for item_id, cost in costs.items()
    }


def test_exact_knapsack_couples_items_and_maximizes_net_value_not_gross() -> None:
    """The oracle weighs patch cost against avoided loss, not avoided loss alone.

    ``large`` has the largest gross avoided loss (0.12 * 100 = 12) but its net
    value (12 - 6 = 6) is below ``left`` and ``right`` combined (10 - 5 = 5
    each, 10 total), and the two of them fit the budget together, so the
    oracle buys both of them and leaves ``large`` unpatched.
    """

    structure = BudgetKnapsackStructure()
    parameters = {
        "sku_params": _parameters({"large": 6.0, "left": 5.0, "right": 5.0}),
        "budget_fraction": 0.625,
    }

    solution = structure.solve(
        {"large": 0.12, "left": 0.10, "right": 0.10}, parameters
    )

    assert isinstance(structure, DecisionStructure)
    assert solution.actions == {"large": 0.0, "left": 1.0, "right": 1.0}
    assert solution.patch_cost == 10.0
    assert solution.objective_value == 10.0


def test_oracle_never_spends_budget_on_a_negative_net_item() -> None:
    """A wider budget must not make the oracle buy patches that lose money.

    Two of ten items are exploited; patching either of them nets 100 - 10 =
    90, and patching any of the other eight nets 0 - 10 = -10. A budget that
    can buy more than the two profitable items must not be spent on the rest,
    so the realized gap plateaus at 180 rather than falling as the leftover
    budget gets spent on patches that were never going to pay for themselves.
    """

    structure = BudgetKnapsackStructure()
    sku_params = _parameters({f"item-{index}": 10.0 for index in range(10)})
    labels = {item_id: float(index < 2) for index, item_id in enumerate(sku_params)}
    gaps = []
    for fraction in (0.1, 0.2, 0.5, 1.0):
        parameters = {"sku_params": sku_params, "budget_fraction": fraction}
        oracle = structure.oracle(labels, parameters)
        gaps.append(structure.realized_objective(oracle, labels, parameters))

    assert gaps == [90.0, 180.0, 180.0, 180.0]


def test_knapsack_supplies_all_required_floor_policies() -> None:
    structure = BudgetKnapsackStructure()
    base = {
        "sku_params": _parameters({"a": 10.0, "b": 10.0, "c": 10.0}),
        "budget_fraction": 1 / 3,
        "random_seed": 7,
    }

    wait = structure.trivial_policy({**base, "trivial_policy": "always_wait"})
    act = structure.trivial_policy({**base, "trivial_policy": "always_act"})
    random = structure.trivial_policy(
        {**base, "trivial_policy": "random_under_budget"}
    )

    assert sum(wait.actions.values()) == 0.0
    # The budget only buys one of the three equally priced items, so a
    # budget-feasible always_act patches exactly one -- the first by sorted
    # item id, deterministically -- rather than every item regardless of cost.
    assert act.actions == {"a": 1.0, "b": 0.0, "c": 0.0}
    assert act.patch_cost <= act.budget
    assert sum(random.actions.values()) == 1.0
    assert random.patch_cost <= random.budget
    assert set(structure.trivial_policies(base)) == {
        "always_wait",
        "always_act",
        "random_selection_under_budget",
    }


def _random_knapsack_group(
    rng: random_module.Random, budget_fraction: float
) -> tuple[dict[str, dict[str, float]], dict[str, float], float]:
    """Return one random group's item parameters, realized labels and budget."""

    count = rng.randint(1, 8)
    sku_params: dict[str, dict[str, float]] = {}
    realized: dict[str, float] = {}
    for index in range(count):
        item_id = f"item-{index}"
        loss = round(rng.uniform(0.0, 20.0), 3)
        residual = round(rng.uniform(0.0, loss), 3)
        # Costs are rounded to the solver's default cost_precision (1000) so
        # the exact-integer conversion in solve_budget_knapsack accepts them.
        cost = round(rng.uniform(0.1, 15.0), 3)
        sku_params[item_id] = {
            "patch_cost": cost,
            "loss_if_exploited": loss,
            "residual_loss_if_patched": residual,
            "wait_cost": 0.0,
        }
        realized[item_id] = float(rng.random() < 0.5)
    return sku_params, realized, budget_fraction


def _brute_force_best_net(
    sku_params: dict[str, dict[str, float]],
    realized: dict[str, float],
    budget_fraction: float,
) -> float:
    """Return the largest net value any budget-feasible subset attains."""

    item_ids = sorted(sku_params)
    total_cost = sum(sku_params[item_id]["patch_cost"] for item_id in item_ids)
    budget = budget_fraction * total_cost
    best = 0.0  # The empty subset is always feasible and nets zero.
    for size in range(1, len(item_ids) + 1):
        for subset in itertools.combinations(item_ids, size):
            cost = sum(sku_params[item_id]["patch_cost"] for item_id in subset)
            if cost > budget + 1e-9:
                continue
            net = sum(
                net_value_if_patched(realized[item_id], sku_params[item_id])
                for item_id in subset
            )
            best = max(best, net)
    return best


def test_oracle_matches_brute_force_over_five_hundred_random_groups() -> None:
    """The exact DP must agree with an exhaustive search over every group.

    Item counts, costs, losses, residuals and realized labels are all
    randomized, and the budget fraction is forced to the two endpoints on the
    first two groups and drawn uniformly from ``[0, 1]`` otherwise, so the
    sweep covers a spend-nothing budget, a spend-everything budget, and
    everything between.
    """

    structure = BudgetKnapsackStructure()
    rng = random_module.Random(20240517)
    trials = 500
    for trial in range(trials):
        if trial == 0:
            budget_fraction = 0.0
        elif trial == 1:
            budget_fraction = 1.0
        else:
            budget_fraction = rng.uniform(0.0, 1.0)
        sku_params, realized, budget_fraction = _random_knapsack_group(
            rng, budget_fraction
        )
        parameters = {"sku_params": sku_params, "budget_fraction": budget_fraction}

        oracle = structure.oracle(realized, parameters)
        oracle_value = structure.realized_objective(oracle, realized, parameters)
        brute_force_value = _brute_force_best_net(sku_params, realized, budget_fraction)

        assert oracle_value == pytest.approx(brute_force_value, abs=1e-6), (
            f"trial {trial}: oracle {oracle_value} vs brute force "
            f"{brute_force_value} at budget_fraction={budget_fraction}"
        )
