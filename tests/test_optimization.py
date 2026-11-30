"""Tests for decision optimizers."""

from __future__ import annotations

from textpredopt.benchmark.schemas import PredictionRecord
from textpredopt.data.synthetic_provider import SyntheticLatentProvider
from textpredopt.optimization.newsvendor_lp import solve_capacitated_newsvendor
from textpredopt.optimization.oracle import oracle_solution
from textpredopt.optimization.scenario import (
    oracle_scenarios_from_instance,
    scenarios_from_predictions,
    sku_params,
)


def test_newsvendor_respects_capacity_and_matches_oracle_inputs() -> None:
    provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 1, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
    )
    instance = provider.build("test_id", seed=4)[0]
    probabilities = (0.25, 0.5, 0.25)
    oracle = oracle_solution(instance, probabilities)
    prediction_records = []
    for item in instance.uncertainty_targets["sku_targets"]:
        prediction_records.append(
            PredictionRecord(
                instance_id=instance.instance_id,
                sku_id=item["sku_id"],
                predictor_id="oracle_copy",
                quantiles=item["oracle_quantiles"],
                split=instance.split,
                seed=4,
            )
        )
    solution = solve_capacitated_newsvendor(
        sku_params=sku_params(instance),
        scenarios_by_sku=scenarios_from_predictions(prediction_records, probabilities),
        capacity=float(instance.optimization_metadata["capacity"]),
    )
    assert sum(solution.orders.values()) <= float(instance.optimization_metadata["capacity"]) + 1e-9
    assert solution.objective_value == oracle.objective_value
    assert solution.orders == oracle.orders
