"""Decision metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from textpredopt.benchmark.schemas import DecisionRecord
from textpredopt.optimization.oracle import negative_regret_fraction


def decision_skill_score(regret_method: float, regret_reference: float) -> float | None:
    """Return relative regret reduction, with undefined zero-reference cases explicit."""

    if not np.isfinite(regret_method) or not np.isfinite(regret_reference):
        raise ValueError("regrets must be finite")
    if regret_reference == 0.0:
        return None
    return float(1.0 - regret_method / regret_reference)


def event_weighted_mean(
    values: Sequence[float], event_keys: Sequence[Any] | None = None
) -> float:
    """Average within each decision event, then over the events.

    A coupled structure solves one decision per event and writes the same
    result onto every row of that event. Averaging the rows then weights an
    event by how many rows it happens to hold, so a portfolio day with
    fourteen assets counts more than a day with ten. Averaging events instead
    gives each decision the weight it has in the objective. Without
    ``event_keys`` every value is its own event and this is the plain mean.
    """

    if not len(values):
        return 0.0
    if event_keys is None:
        return float(np.mean(np.asarray(values, dtype=float)))
    if len(event_keys) != len(values):
        raise ValueError("Decision event keys must cover every record")
    totals: dict[Any, list[float]] = {}
    for key, value in zip(event_keys, values):
        totals.setdefault(key, []).append(float(value))
    return float(np.mean([float(np.mean(group)) for group in totals.values()]))


def evaluate_decisions(
    records: list[DecisionRecord], *, event_keys: Sequence[Any] | None = None
) -> dict[str, Any]:
    """Summarise one run's decisions, weighting each decision event equally."""

    if not records:
        return {
            "average_objective_value": 0.0,
            "average_realized_profit": 0.0,
            "average_regret": 0.0,
            "negative_regret_fraction": 0.0,
        }
    return {
        "average_objective_value": event_weighted_mean(
            [record.objective_value for record in records], event_keys
        ),
        "average_realized_profit": event_weighted_mean(
            [record.realized_profit for record in records], event_keys
        ),
        "average_regret": event_weighted_mean(
            [record.regret for record in records], event_keys
        ),
        "negative_regret_fraction": negative_regret_fraction(record.regret for record in records),
    }
