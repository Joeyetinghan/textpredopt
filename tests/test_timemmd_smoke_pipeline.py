"""Offline end-to-end pipeline smoke test for the Time-MMD Energy cell."""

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


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/experiment/timemmd_energy_tiny_structured.yaml",
        "configs/experiment/timemmd_energy_tiny_tfidf.yaml",
    ],
)
def test_timemmd_full_offline_smoke_pipeline(tmp_path: Path, config_path: str) -> None:
    """Extraction, prediction and act/wait optimization run on the fixtures."""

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
            assert len(record.orders_by_sku) == 9
            assert set(record.orders_by_sku.values()).issubset({0.0, 1.0})
            assert math.isfinite(record.objective_value)
            assert math.isfinite(record.realized_profit)
            assert record.regret >= -1e-8
    summary_files = sorted(
        (Path(bundle["experiment"]["artifact_dir"]) / "summaries").glob("*.json")
    )
    assert summary_files
    payload = json.loads(summary_files[0].read_text())
    assert "prediction" in payload
    assert "decision" in payload
