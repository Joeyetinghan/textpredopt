"""Offline end-to-end pipeline smoke test for the StockNet cells."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pytest

from textpredopt.experiments.common import (
    generate_instances,
    load_experiment_bundle,
    run_extraction,
    run_optimization,
    run_prediction,
)


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/experiment/stocknet_tiny_knapsack.yaml",
        "configs/experiment/stocknet_tiny_act_wait.yaml",
    ],
)
def test_stocknet_full_offline_smoke_pipeline(tmp_path: Path, config_path: str) -> None:
    """Extraction, prediction and both optimizers run on the fixture corpus."""

    bundle = load_experiment_bundle(config_path)
    bundle["experiment"]["artifact_dir"] = str(tmp_path / Path(config_path).stem)
    bundle["predictor"]["epochs"] = 60
    instances_by_split = generate_instances(bundle)
    extractions_by_split = run_extraction(bundle, instances_by_split)
    predictions_by_split = run_prediction(
        bundle, instances_by_split, extractions_by_split
    )
    decisions_by_split = run_optimization(
        bundle, instances_by_split, predictions_by_split, extractions_by_split
    )

    assert decisions_by_split["test_id"]
    for records in decisions_by_split.values():
        for record in records:
            assert len(record.orders_by_sku) == 1
            assert set(record.orders_by_sku.values()).issubset({0.0, 1.0})
            assert math.isfinite(record.objective_value)
            assert math.isfinite(record.realized_profit)
    summary_files = sorted(
        (Path(bundle["experiment"]["artifact_dir"]) / "summaries").glob("*.json")
    )
    assert summary_files
    payload = json.loads(summary_files[0].read_text())
    assert "prediction" in payload
    assert "decision" in payload


def test_the_knapsack_arm_never_exceeds_a_days_capital_budget(tmp_path: Path) -> None:
    """The registered budget binds per trading day, end to end through the runner.

    The knapsack may hold fewer positions than the budget allows -- it holds
    none on a day where no candidate's predicted return clears the
    transaction cost, since entering a money-losing position is never worth
    it -- but it must never hold more than the budget-feasible count.
    """

    config_path = "configs/experiment/stocknet_tiny_knapsack.yaml"
    bundle = load_experiment_bundle(config_path)
    bundle["experiment"]["artifact_dir"] = str(tmp_path / "budget")
    bundle["predictor"]["epochs"] = 60
    instances_by_split = generate_instances(bundle)
    extractions_by_split = run_extraction(bundle, instances_by_split)
    predictions_by_split = run_prediction(
        bundle, instances_by_split, extractions_by_split
    )
    decisions_by_split = run_optimization(
        bundle, instances_by_split, predictions_by_split, extractions_by_split
    )
    fraction = float(bundle["optimizer"]["budget_fraction"])
    for split, records in decisions_by_split.items():
        by_id = {record.instance_id: record for record in records}
        candidates: Counter[str] = Counter()
        held: Counter[str] = Counter()
        for instance in instances_by_split[split]:
            day = instance.optimization_metadata["coupling_key"]
            candidates[day] += 1
            if sum(by_id[instance.instance_id].orders_by_sku.values()) > 0.5:
                held[day] += 1
        assert candidates
        for day, count in candidates.items():
            assert held[day] <= int(count * fraction)


def test_the_act_wait_arm_enters_only_when_the_predicted_return_clears_the_cost(
    tmp_path: Path,
) -> None:
    """The threshold the structure derives is 0.5 + k on the centered scale."""

    bundle = load_experiment_bundle("configs/experiment/stocknet_tiny_act_wait.yaml")
    bundle["experiment"]["artifact_dir"] = str(tmp_path / "threshold")
    bundle["predictor"]["epochs"] = 60
    instances_by_split = generate_instances(bundle)
    extractions_by_split = run_extraction(bundle, instances_by_split)
    predictions_by_split = run_prediction(
        bundle, instances_by_split, extractions_by_split
    )
    decisions_by_split = run_optimization(
        bundle, instances_by_split, predictions_by_split, extractions_by_split
    )
    cost = float(
        instances_by_split["test_id"][0].structured_covariates["context"][
            "transaction_cost_rate"
        ]
    )
    predicted = {
        record.instance_id: float(record.quantiles["q50"])
        for record in predictions_by_split["test_id"]
    }
    for record in decisions_by_split["test_id"]:
        acted = sum(record.orders_by_sku.values()) > 0.5
        assert acted is (predicted[record.instance_id] >= 0.5 + cost)
