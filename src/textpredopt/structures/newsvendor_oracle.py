"""Oracle decision helpers."""

from __future__ import annotations

import hashlib
import math
import warnings
from collections.abc import Iterable
from statistics import NormalDist

import numpy as np

from textpredopt.harness.schemas import Instance
from textpredopt.structures.newsvendor_capacitated import (
    NewsvendorSolution,
    solve_capacitated_newsvendor,
)
from textpredopt.structures.scenarios import (
    oracle_scenarios_from_instance,
    sku_params,
)


def discretized_oracle_solution(
    instance: Instance, probabilities: tuple[float, float, float]
) -> NewsvendorSolution:
    """Solve the historical three-quantile oracle ablation."""

    params = sku_params(instance)
    scenarios = oracle_scenarios_from_instance(instance, probabilities)
    capacity = float(instance.optimization_metadata["capacity"])
    return solve_capacitated_newsvendor(
        sku_params=params,
        scenarios_by_sku=scenarios,
        capacity=capacity,
    )


def oracle_solution(instance: Instance, probabilities: tuple[float, float, float]) -> NewsvendorSolution:
    """Deprecated alias for :func:`discretized_oracle_solution`."""

    warnings.warn(
        "oracle_solution is the discretized oracle ablation; use saa_oracle_solution for evaluation",
        DeprecationWarning,
        stacklevel=2,
    )
    return discretized_oracle_solution(instance, probabilities)


def _instance_rng(seed: int, instance_id: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{instance_id}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little", signed=False))


def saa_oracle_solution(
    instance: Instance,
    *,
    n_scenarios: int = 200,
    seed: int,
) -> NewsvendorSolution:
    """Solve an SAA oracle using the exact lognormal law encoded by q10/q50/q90."""

    if n_scenarios <= 0:
        raise ValueError("n_scenarios must be a positive integer")
    normal = NormalDist()
    z10 = normal.inv_cdf(0.10)
    z90 = normal.inv_cdf(0.90)
    rng = _instance_rng(seed, instance.instance_id)
    probability = 1.0 / float(n_scenarios)
    scenarios: dict[str, list[tuple[float, float]]] = {}
    for target in instance.uncertainty_targets.get("sku_targets", []):
        sku_id = str(target["sku_id"])
        quantiles = target["oracle_quantiles"]
        q10 = float(quantiles["q10"])
        q50 = float(quantiles["q50"])
        q90 = float(quantiles["q90"])
        if not all(math.isfinite(value) and value > 0.0 for value in (q10, q50, q90)):
            raise ValueError(f"Lognormal quantiles for {sku_id} must be finite and positive")
        if q10 > q50 or q50 > q90:
            raise ValueError(f"Lognormal quantiles for {sku_id} must be nondecreasing")
        mu = math.log(q50)
        sigma = (math.log(q90) - math.log(q10)) / (z90 - z10)
        demands = rng.lognormal(mean=mu, sigma=sigma, size=n_scenarios)
        scenarios[sku_id] = [(float(demand), probability) for demand in demands]
    params = sku_params(instance)
    if set(scenarios) != set(params):
        raise ValueError("Every SKU must have stored oracle quantiles")
    return solve_capacitated_newsvendor(
        sku_params=params,
        scenarios_by_sku=scenarios,
        capacity=float(instance.optimization_metadata["capacity"]),
    )


def negative_regret_fraction(regrets: Iterable[float]) -> float:
    """Return the fraction of finite regrets below zero, or zero for an empty input."""

    values = np.asarray(list(regrets), dtype=float)
    if values.ndim != 1:
        raise ValueError("regrets must be a one-dimensional iterable")
    if not np.all(np.isfinite(values)):
        raise ValueError("regrets must contain only finite values")
    return float(np.mean(values < 0.0)) if values.size else 0.0
