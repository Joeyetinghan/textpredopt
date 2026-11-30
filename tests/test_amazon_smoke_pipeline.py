"""Offline end-to-end pipeline smoke test for the Amazon Reviews cells."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from textpredopt.experiments.common import (
    generate_instances,
    load_experiment_bundle,
    run_extraction,
    run_optimization,
    run_prediction,
)

REPLENISHMENT = "configs/experiment/amazon_reviews_tiny_structured.yaml"
ASSORTMENT = "configs/experiment/amazon_reviews_tiny_knapsack.yaml"


def _run(tmp_path: Path, config_path: str, **optimizer_overrides: float) -> dict:
    bundle = load_experiment_bundle(config_path)
    bundle["experiment"]["artifact_dir"] = str(tmp_path / Path(config_path).stem)
    bundle["predictor"]["epochs"] = 60
    bundle["optimizer"].update(optimizer_overrides)
    instances_by_split = generate_instances(bundle)
    extractions_by_split = run_extraction(bundle, instances_by_split)
    predictions_by_split = run_prediction(
        bundle, instances_by_split, extractions_by_split
    )
    decisions = run_optimization(
        bundle, instances_by_split, predictions_by_split, extractions_by_split
    )
    return {"bundle": bundle, "decisions": decisions}


def test_replenishment_newsvendor_runs_on_the_fixture(tmp_path: Path) -> None:
    """Extraction, prediction and the capacitated newsvendor run offline."""

    result = _run(tmp_path, REPLENISHMENT)
    decisions_by_split = result["decisions"]
    assert decisions_by_split["test_id"]
    for records in decisions_by_split.values():
        for record in records:
            assert len(record.orders_by_sku) == 1
            quantity = next(iter(record.orders_by_sku.values()))
            assert quantity >= 0.0
            assert math.isfinite(record.objective_value)
            assert math.isfinite(record.realized_profit)
            # The oracle has perfect foresight under the same capacity cap, so
            # no arm can beat it on any single instance.
            assert record.regret >= -1e-8
    summary_files = sorted(
        (Path(result["bundle"]["experiment"]["artifact_dir"]) / "summaries").glob(
            "*.json"
        )
    )
    assert summary_files
    payload = json.loads(summary_files[0].read_text())
    assert "prediction" in payload
    assert "decision" in payload


def test_assortment_knapsack_runs_over_the_same_instances(tmp_path: Path) -> None:
    """The same materialized instances also solve as one coupled knapsack.

    The tiny fixture holds a handful of items per split, so the registered 10%
    shelf budget cannot admit even the cheapest one; the smoke test raises the
    budget rather than asserting that an empty plan is a decision.
    """

    decisions_by_split = _run(tmp_path, ASSORTMENT, budget_fraction=0.5)["decisions"]
    for split, records in decisions_by_split.items():
        carried = [
            record
            for record in records
            if next(iter(record.orders_by_sku.values())) >= 0.5
        ]
        assert carried, split
        assert all(
            set(record.orders_by_sku.values()) <= {0.0, 1.0} for record in records
        )
        # The split is one coupled decision, so only its total is bounded below.
        assert sum(record.regret for record in records) >= -1e-8


def test_both_cells_read_one_prediction_target(tmp_path: Path) -> None:
    """The newsvendor and the knapsack consume the same demand label."""

    instances = generate_instances(load_experiment_bundle(REPLENISHMENT))
    for rows in instances.values():
        for instance in rows:
            target = instance.uncertainty_targets["sku_targets"][0]
            parameters = instance.optimization_metadata["sku_params"][0]
            assert target["realized_risk_event"] == pytest.approx(
                min(1.0, target["realized_demand"])
            )
            assert set(parameters) >= {
                "sell_price",
                "unit_cost",
                "salvage_value",
                "patch_cost",
                "wait_cost",
                "loss_if_exploited",
                "residual_loss_if_patched",
            }
