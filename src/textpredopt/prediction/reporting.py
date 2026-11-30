"""Prediction loss used for the benchmark's per-period score."""

from __future__ import annotations

from math import isfinite

_MEDIAN_TASKS = frozenset({"amazon", "assortment", "stocknet", "portfolio"})


def headline_prediction_loss(
    task: str, *, predictive: float | str | None, mae: float | str | None = None,
) -> float:
    """Require median MAE for Retail and Stock and predictive loss elsewhere."""
    median = task in _MEDIAN_TASKS
    value = mae if median else predictive
    statistic = "median MAE" if median else "prediction loss"
    if value in (None, ""):
        raise ValueError(f"{task} requires {statistic}")
    loss = float(value)
    if not isfinite(loss) or loss < 0:
        raise ValueError(f"{task} has invalid {statistic}: {value}")
    return loss / 2 if median else loss
