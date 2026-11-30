"""Tests for mean-variance portfolio optimization."""

from __future__ import annotations

import math

import numpy as np
import pytest

from textpredopt.harness.schemas import Instance, PredictionRecord, TextDocument
from textpredopt.prediction.selection import coupled_mean_variance_decisions
from textpredopt.prediction.quantile_models import NumpyQuantileRegressor
from textpredopt.structures.mean_variance_portfolio import (
    MeanVariancePortfolioStructure,
    portfolio_objective,
    solve_mean_variance_portfolio,
)


def _parameters() -> dict[str, object]:
    return {
        "assets": ["A", "B"],
        "covariance": [[0.04, 0.01], [0.01, 0.09]],
        "previous_weights": {"A": 0.5, "B": 0.5},
        "position_limit": 0.8,
        "risk_aversion": 1.0,
        "turnover_cost": 0.01,
    }


def test_mean_variance_solver_is_feasible_and_reports_same_objective() -> None:
    parameters = _parameters()
    solution = solve_mean_variance_portfolio({"A": 0.1, "B": 0.02}, parameters)

    assert sum(solution.weights.values()) == pytest.approx(1.0)
    assert all(0.0 <= value <= 0.8 for value in solution.weights.values())
    assert solution.objective_value == pytest.approx(
        portfolio_objective(solution.weights, {"A": 0.1, "B": 0.02}, parameters)
    )


def test_structure_oracle_uses_identical_objective_and_trivial_policies_are_finite() -> None:
    parameters = _parameters()
    structure = MeanVariancePortfolioStructure()
    oracle = structure.oracle({"A": 0.1, "B": -0.04}, parameters)
    assert oracle.weights["A"] > oracle.weights["B"]
    for policy, solution in structure.trivial_policies(parameters).items():
        assert set(solution.weights) == {"A", "B"}, policy
        assert sum(solution.weights.values()) == pytest.approx(1.0)
        assert math.isfinite(solution.objective_value)


def test_invalid_covariance_is_rejected() -> None:
    with pytest.raises(ValueError, match="positive semidefinite"):
        solve_mean_variance_portfolio(
            {"A": 0.1, "B": 0.0},
            {**_parameters(), "covariance": [[1.0, 2.0], [2.0, 1.0]]},
        )


def _instance(asset: str, realized: float) -> Instance:
    return Instance(
        instance_id=f"{asset}-day",
        split="test_id",
        text_docs=[TextDocument(doc_id=f"doc-{asset}", text="post", doc_type="tweet")],
        structured_covariates={"skus": [{"sku_id": asset}]},
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": asset,
                    "realized_demand": realized,
                    "oracle_quantiles": {"q10": realized, "q50": realized, "q90": realized},
                }
            ]
        },
        optimization_metadata={
            "coupling_key": "day",
            "sku_params": [{"sku_id": asset}],
            "covariance_assets": ["A", "B"],
            "covariance_row": [0.04, 0.01] if asset == "A" else [0.01, 0.09],
            "previous_weight": 0.5,
            "position_limit": 0.8,
            "risk_aversion": 1.0,
            "turnover_cost": 0.01,
        },
    )


def test_group_records_preserve_instance_order_and_full_portfolio_values() -> None:
    instances = [_instance("B", -0.04), _instance("A", 0.1)]
    predictions = [
        PredictionRecord(
            instance_id=instance.instance_id,
            sku_id=instance.instance_id.split("-")[0],
            predictor_id="fixture",
            quantiles={"q10": 0.0, "q50": 0.1 if instance.instance_id.startswith("A") else 0.02, "q90": 0.0},
            split="test_id",
            seed=1,
        )
        for instance in instances
    ]
    records = coupled_mean_variance_decisions(
        instances,
        {instance.instance_id: [prediction] for instance, prediction in zip(instances, predictions)},
        {"optimizer": "mean_variance_portfolio", "optimizer_id": "fixture"},
        coupling_key="coupling_key",
    )
    assert [record.instance_id for record in records] == [instance.instance_id for instance in instances]
    assert records[0].orders_by_sku == records[1].orders_by_sku
    assert records[0].objective_value == records[1].objective_value
    assert records[0].realized_profit == records[1].realized_profit
    assert records[0].regret == records[1].regret


def test_signed_target_preserves_negative_predictions() -> None:
    model = NumpyQuantileRegressor(
        quantiles=[0.1, 0.5, 0.9],
        learning_rate=0.01,
        epochs=1,
        l2_penalty=0.0,
        signed_target=True,
    )
    model.fit(np.zeros((4, 1)), np.asarray([-0.3, -0.2, -0.1, -0.4]))
    assert np.all(model.predict(np.zeros((1, 1))) < 0.0)
