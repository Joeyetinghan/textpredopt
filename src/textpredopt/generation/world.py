"""Synthetic latent-world generator for DemandShift-Inventory."""

from __future__ import annotations

from statistics import NormalDist
from typing import Any

import numpy as np

from textpredopt.benchmark.registry import CATEGORY_KEYS, EVENT_TYPES, VOLATILITY_REGIMES
from textpredopt.compat import dataclass

OOD_REGIME_COMBOS = {(2, "festival"), (-2, "weather")}
NORMAL = NormalDist()


@dataclass(frozen=True, slots=True)
class LatentState:
    demand_regime: int
    trend_score: int
    volatility_regime: str
    event_type: str
    category_shifts: dict[str, float]
    supply_risk: float
    text_reliability: float
    style_key: str
    spread_driver: float = 1.0


def _volatility_scale(regime: str) -> float:
    return {"low": 0.08, "medium": 0.16, "high": 0.28}[regime]


def sample_latent_state(split: str, rng: np.random.Generator) -> LatentState:
    """Sample a v1 latent state with the historical reliability defaults."""

    return sample_latent_state_with_config(split, rng, text_reliability_range=(0.60, 0.98))


def sample_latent_state_with_config(
    split: str,
    rng: np.random.Generator,
    *,
    text_reliability_range: tuple[float, float],
    generation_version: str = "v1",
) -> LatentState:
    """Sample one latent state without changing the historical v1 RNG stream."""

    if generation_version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported generation_version: {generation_version}")
    demand_choices = np.array([-2, -1, 0, 1, 2])
    event_choices = np.array(EVENT_TYPES)
    volatility_choices = np.array(VOLATILITY_REGIMES)
    reliability_min, reliability_max = text_reliability_range
    reliability_min = float(np.clip(reliability_min, 0.0, 1.0))
    reliability_max = float(np.clip(reliability_max, reliability_min, 1.0))
    while True:
        demand_regime = int(rng.choice(demand_choices))
        event_type = str(rng.choice(event_choices))
        is_ood_combo = (demand_regime, event_type) in OOD_REGIME_COMBOS
        if split == "test_ood_regime" and not is_ood_combo:
            continue
        if split != "test_ood_regime" and is_ood_combo:
            continue
        break
    trend_score = int(rng.choice(np.array([-1, 0, 1])))
    volatility_regime = str(rng.choice(volatility_choices, p=[0.35, 0.4, 0.25]))
    category_shifts = {
        category: float(
            np.clip(
                0.10 * demand_regime + 0.08 * trend_score + rng.normal(0.0, 0.18),
                -0.55,
                0.55,
            )
        )
        for category in CATEGORY_KEYS
    }
    supply_risk = float(np.clip(rng.uniform(0.05, 0.75), 0.0, 1.0))
    text_reliability = float(np.clip(rng.uniform(reliability_min, reliability_max), 0.0, 1.0))
    style_key = "ood_style" if split == "test_ood_style" else "id_style"
    spread_driver = (
        float(rng.uniform(0.72, 1.28)) if generation_version == "v2" else 1.0
    )
    return LatentState(
        demand_regime=demand_regime,
        trend_score=trend_score,
        volatility_regime=volatility_regime,
        event_type=event_type,
        category_shifts=category_shifts,
        supply_risk=supply_risk,
        text_reliability=text_reliability,
        style_key=style_key,
        spread_driver=spread_driver,
    )


def semantic_targets_from_latent(latent: LatentState) -> dict[str, Any]:
    """Return the unchanged public semantic schema for a latent state."""

    return {
        "global_state": {
            "demand_regime": latent.demand_regime,
            "trend_score": latent.trend_score,
            "volatility_regime": latent.volatility_regime,
            "event_type": latent.event_type,
        },
        "group_or_item_effects": {key: float(value) for key, value in latent.category_shifts.items()},
        "risk_signals": {"supply_risk": float(latent.supply_risk)},
        "confidence": float(latent.text_reliability),
    }


def generate_structured_covariates(
    latent: LatentState,
    rng: np.random.Generator,
    season_week: int,
    region: str,
    num_skus_per_category: int,
) -> dict[str, Any]:
    """Generate the structured covariates observed by every representation arm."""

    skus = []
    for category_index, category in enumerate(CATEGORY_KEYS):
        for sku_index in range(num_skus_per_category):
            base_demand = 26.0 + 8.0 * category_index + 5.0 * sku_index + rng.uniform(-2.0, 2.0)
            price = 9.5 + 1.8 * category_index + 0.7 * sku_index + rng.uniform(-0.2, 0.4)
            unit_cost = float(price * rng.uniform(0.42, 0.63))
            promo_flag = float(rng.random() < 0.28)
            lagged_sales_mean = float(base_demand * (1.0 + 0.04 * latent.trend_score) + rng.normal(0, 1.8))
            lagged_sales_std = float(max(0.5, base_demand * (0.05 + 0.02 * category_index)))
            skus.append(
                {
                    "sku_id": f"{category}_sku_{sku_index + 1}",
                    "category": category,
                    "base_demand": float(base_demand),
                    "price": float(price),
                    "unit_cost": unit_cost,
                    "margin": float(price - unit_cost),
                    "promo_flag": promo_flag,
                    "lagged_sales_mean": lagged_sales_mean,
                    "lagged_sales_std": lagged_sales_std,
                    "season_week": float(season_week),
                    "store_index": float(0.85 + 0.25 * rng.random()),
                    "region_bucket": region,
                }
            )
    return {
        "context": {"region": region, "season_week": season_week},
        "skus": skus,
    }


def _event_effect(event_type: str, category: str) -> float:
    if event_type == "festival":
        return {"cat_1": 0.18, "cat_2": 0.12, "cat_3": 0.03, "cat_4": -0.02}[category]
    if event_type == "weather":
        return {"cat_1": -0.05, "cat_2": -0.08, "cat_3": 0.08, "cat_4": 0.14}[category]
    if event_type == "competitor_launch":
        return {"cat_1": -0.12, "cat_2": -0.10, "cat_3": -0.04, "cat_4": 0.02}[category]
    if event_type == "supply_disruption":
        return {"cat_1": -0.08, "cat_2": -0.06, "cat_3": -0.02, "cat_4": -0.04}[category]
    return 0.0


def _lognormal_parameters(mean: float, std: float) -> tuple[float, float]:
    variance = max(std * std, 1e-6)
    sigma2 = np.log(1.0 + variance / max(mean * mean, 1e-6))
    sigma = float(np.sqrt(sigma2))
    mu = float(np.log(max(mean, 1e-6)) - 0.5 * sigma2)
    return mu, sigma


def generate_targets_and_metadata(
    latent: LatentState,
    structured_covariates: dict[str, Any],
    rng: np.random.Generator,
    *,
    capacity_multiplier: float = 0.58,
    generation_version: str = "v1",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate lognormal targets and optimization metadata for one instance."""

    if generation_version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported generation_version: {generation_version}")
    sku_targets = []
    sku_params = []
    q50_total = 0.0
    for sku in structured_covariates["skus"]:
        category = str(sku["category"])
        promo_effect = 0.12 if float(sku["promo_flag"]) else 0.0
        demand_factor = (
            1.0
            + 0.07 * latent.demand_regime
            + 0.04 * latent.trend_score
            + latent.category_shifts[category]
            + _event_effect(latent.event_type, category)
            + promo_effect
        )
        mean = max(2.0, float(sku["base_demand"]) * max(0.35, demand_factor))
        if generation_version == "v2":
            spread_by_regime = {"low": 2.8, "medium": 6.4, "high": 11.2}
            std = max(
                0.8,
                latent.spread_driver * spread_by_regime[latent.volatility_regime]
                + 3.6 * latent.supply_risk,
            )
        else:
            std = max(0.8, mean * _volatility_scale(latent.volatility_regime) + 0.1 * mean * latent.supply_risk)
        mu, sigma = _lognormal_parameters(mean, std)
        q10 = float(np.exp(mu + sigma * NORMAL.inv_cdf(0.10)))
        q50 = float(np.exp(mu + sigma * NORMAL.inv_cdf(0.50)))
        q90 = float(np.exp(mu + sigma * NORMAL.inv_cdf(0.90)))
        realized = float(rng.lognormal(mean=mu, sigma=sigma))
        sku_targets.append(
            {
                "sku_id": sku["sku_id"],
                "realized_demand": realized,
                "oracle_quantiles": {"q10": q10, "q50": q50, "q90": q90},
            }
        )
        q50_total += q50
        sku_params.append(
            {
                "sku_id": sku["sku_id"],
                "sell_price": float(sku["price"]),
                "unit_cost": float(sku["unit_cost"]),
                "salvage_value": float(max(0.05, 0.18 * sku["unit_cost"])),
            }
        )
    capacity = float(capacity_multiplier) * q50_total
    return {"sku_targets": sku_targets}, {"capacity": float(capacity), "sku_params": sku_params}
