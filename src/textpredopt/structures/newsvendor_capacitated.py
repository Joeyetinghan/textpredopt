"""Exact solver for the capacitated continuous newsvendor objective."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from textpredopt.compat import dataclass
from textpredopt.structures.base import DecisionStructure


@dataclass(slots=True)
class NewsvendorSolution:
    orders: dict[str, float]
    objective_value: float


def expected_profit(
    quantity: float,
    *,
    scenarios: list[tuple[float, float]],
    sell_price: float,
    unit_cost: float,
    salvage_value: float,
) -> float:
    total = 0.0
    for demand, probability in scenarios:
        sold = min(quantity, demand)
        leftover = max(quantity - demand, 0.0)
        total += probability * (sell_price * sold + salvage_value * leftover - unit_cost * quantity)
    return total


def realized_profit(
    quantity: float,
    *,
    realized_demand: float,
    sell_price: float,
    unit_cost: float,
    salvage_value: float,
) -> float:
    sold = min(quantity, realized_demand)
    leftover = max(quantity - realized_demand, 0.0)
    return sell_price * sold + salvage_value * leftover - unit_cost * quantity


def solve_capacitated_newsvendor(
    *,
    sku_params: dict[str, dict[str, Any]],
    scenarios_by_sku: dict[str, list[tuple[float, float]]],
    capacity: float,
) -> NewsvendorSolution:
    segments: list[tuple[float, str, float, float]] = []
    for sku_id, scenarios in scenarios_by_sku.items():
        params = sku_params[sku_id]
        breakpoints = sorted({0.0, *[float(demand) for demand, _ in scenarios]})
        for start, end in zip(breakpoints[:-1], breakpoints[1:]):
            if end <= start:
                continue
            sale_probability = sum(prob for demand, prob in scenarios if demand >= end)
            slope = (
                sale_probability * float(params["sell_price"])
                + (1.0 - sale_probability) * float(params["salvage_value"])
                - float(params["unit_cost"])
            )
            if slope > 0.0:
                segments.append((slope, sku_id, start, end))
    segments.sort(key=lambda item: (-item[0], item[1], item[2]))
    remaining = float(capacity)
    orders = {sku_id: 0.0 for sku_id in sku_params}
    for _, sku_id, start, end in segments:
        if remaining <= 0.0:
            break
        if orders[sku_id] < start:
            orders[sku_id] = start
        allocation = min(end - orders[sku_id], remaining)
        if allocation > 0.0:
            orders[sku_id] += allocation
            remaining -= allocation
    objective = 0.0
    for sku_id, quantity in orders.items():
        params = sku_params[sku_id]
        objective += expected_profit(
            quantity,
            scenarios=scenarios_by_sku[sku_id],
            sell_price=float(params["sell_price"]),
            unit_cost=float(params["unit_cost"]),
            salvage_value=float(params["salvage_value"]),
        )
    return NewsvendorSolution(orders=orders, objective_value=objective)


class NewsvendorCapacitatedStructure(
    DecisionStructure[list[tuple[float, float]], NewsvendorSolution, float]
):
    """Shared-capacity continuous newsvendor decision structure.

    Summaries map SKU identifiers to ``(demand, probability)`` scenarios.
    Parameters contain ``sku_params`` and a scalar ``capacity``. Decisions are
    :class:`NewsvendorSolution` objects, and realized outcomes map each SKU to
    realized demand.
    """

    structure_id = "newsvendor_capacitated"

    def solve(
        self,
        predicted_summaries: Mapping[str, list[tuple[float, float]]],
        instance_parameters: Mapping[str, Any],
    ) -> NewsvendorSolution:
        return solve_capacitated_newsvendor(
            sku_params=dict(instance_parameters["sku_params"]),
            scenarios_by_sku={
                str(sku_id): list(scenarios)
                for sku_id, scenarios in predicted_summaries.items()
            },
            capacity=float(instance_parameters["capacity"]),
        )

    def oracle(
        self,
        oracle_summaries: Mapping[str, list[tuple[float, float]]],
        instance_parameters: Mapping[str, Any],
    ) -> NewsvendorSolution:
        return self.solve(oracle_summaries, instance_parameters)

    def trivial_policy(
        self, instance_parameters: Mapping[str, Any]
    ) -> NewsvendorSolution:
        sku_parameters = dict(instance_parameters["sku_params"])
        return NewsvendorSolution(
            orders={str(sku_id): 0.0 for sku_id in sku_parameters},
            objective_value=0.0,
        )

    def realized_objective(
        self,
        decision: NewsvendorSolution,
        realized_outcomes: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> float:
        sku_parameters = dict(instance_parameters["sku_params"])
        if set(decision.orders) != set(sku_parameters):
            raise ValueError("Decision orders must cover every configured SKU")
        if set(realized_outcomes) != set(sku_parameters):
            raise ValueError("Realized demand must cover every configured SKU")
        return float(
            sum(
                realized_profit(
                    float(quantity),
                    realized_demand=float(realized_outcomes[sku_id]),
                    sell_price=float(sku_parameters[sku_id]["sell_price"]),
                    unit_cost=float(sku_parameters[sku_id]["unit_cost"]),
                    salvage_value=float(sku_parameters[sku_id]["salvage_value"]),
                )
                for sku_id, quantity in decision.orders.items()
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
        denominator = oracle_value - trivial_value
        if denominator == 0.0:
            return None
        return float((achieved_value - trivial_value) / denominator)


STRUCTURE = NewsvendorCapacitatedStructure()
