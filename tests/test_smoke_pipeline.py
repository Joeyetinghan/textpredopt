"""Smoke tests for the offline inventory pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from textpredopt.experiments.common import (
    generate_instances,
    run_extraction,
    run_optimization,
    run_prediction,
)


def test_full_offline_smoke_pipeline(tmp_path: Path) -> None:
    bundle = {
        "experiment": {
            "seed": 7,
            "artifact_dir": str(tmp_path),
            "evaluation_splits": ["test_id", "test_ood_style", "test_ood_regime"],
        },
        "dataset": {
            "provider": "synthetic_latent",
            "dataset_id": "smoke",
            "split_sizes": {
                "train": 12,
                "val": 3,
                "test_id": 3,
                "test_ood_style": 3,
                "test_ood_regime": 3,
            },
            "season_week": 12,
            "region": "metro",
            "num_skus_per_category": 2,
        },
        "extractor": {
            "extractor": "structured_only",
            "extractor_id": "structured_only",
            "schema_version": "demandshift_inventory_v1",
        },
        "predictor": {
            "predictor_id": "quantile_linear_auto",
            "backend": "numpy",
            "quantiles": [0.1, 0.5, 0.9],
            "learning_rate": 0.05,
            "epochs": 150,
            "l2_penalty": 0.0005,
        },
        "optimizer": {"optimizer_id": "newsvendor_saa", "scenario_probabilities": [0.25, 0.5, 0.25]},
    }
    instances_by_split = generate_instances(bundle)
    extractions_by_split = run_extraction(bundle, instances_by_split)
    predictions_by_split = run_prediction(bundle, instances_by_split, extractions_by_split)
    decisions_by_split = run_optimization(
        bundle, instances_by_split, predictions_by_split, extractions_by_split
    )
    assert decisions_by_split["test_id"]
    summary_files = sorted((Path(tmp_path) / "summaries").glob("*.json"))
    assert len(summary_files) == 3
    payload = json.loads(summary_files[0].read_text())
    assert "prediction" in payload
    assert "decision" in payload
    assert payload["prediction"]["backend"] == "numpy"
    assert payload["prediction"]["log_target"] is False
    assert "negative_regret_fraction" in payload["decision"]
