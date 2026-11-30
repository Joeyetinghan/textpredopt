"""Smoke tests for the offline cybersecurity pipeline."""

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
from textpredopt.extraction import build_extractor
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.prediction.features import (
    INTERACTION_PREFIX,
    build_feature_table,
)
from textpredopt.prediction.selection import fit_arm


def _bundle(tmp_path: Path, extractor: str) -> dict:
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(json.dumps({
        "provider": "cyber_act_wait",
        "dataset_id": "cyber_smoke",
        "nvd_path": "tests/fixtures/cyber/nvd_tiny.json",
        "kev_path": "tests/fixtures/cyber/kev_tiny.json",
        "epss_path": "tests/fixtures/cyber/epss_tiny.csv",
        "split_sizes": dict(zip(VALID_SPLITS, (12, 3, 3, 3, 3))),
        "label_observation_date": "2021-12-31",
        "max_records": 100,
    }))
    configs = Path("configs").resolve()
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(json.dumps({
        "name": f"cyber_smoke_{extractor}",
        "dataset": dataset.name,
        "extractor": str(configs / "extractor" / f"{extractor}.yaml"),
        "predictor": str(configs / "predictor/quantile_torch.yaml"),
        "optimizer": str(configs / "optimizer/threshold_act_wait.yaml"),
        "artifact_dir": str(tmp_path / "artifacts"),
        "evaluation_splits": ["test_id", "test_ood_style", "test_ood_regime"],
        "seed": 13,
    }))
    return load_experiment_bundle(experiment)


@pytest.mark.parametrize(
    "extractor", ["structured_only", "tfidf", "cyber_lexicon"],
)
def test_cyber_full_offline_smoke_pipeline(tmp_path: Path, extractor: str) -> None:
    bundle = _bundle(tmp_path, extractor)
    bundle["predictor"]["epochs"] = 80
    instances_by_split = generate_instances(bundle)
    extractions_by_split = run_extraction(bundle, instances_by_split)
    predictions_by_split = run_prediction(bundle, instances_by_split, extractions_by_split)
    decisions_by_split = run_optimization(
        bundle, instances_by_split, predictions_by_split, extractions_by_split
    )
    assert decisions_by_split["test_id"]
    for records in decisions_by_split.values():
        for record in records:
            assert set(record.orders_by_sku.values()).issubset({0.0, 1.0})
            assert math.isfinite(record.objective_value)
            assert math.isfinite(record.realized_profit)
            assert record.regret >= -1e-8
    summary_files = sorted((Path(bundle["experiment"]["artifact_dir"]) / "summaries").glob("*.json"))
    assert summary_files
    payload = json.loads(summary_files[0].read_text())
    assert "prediction" in payload
    assert "decision" in payload


@pytest.mark.parametrize(
    "extractor_id", ["structured_only", "cyber_lexicon"],
)
def test_interaction_features_are_empty_on_cyber_arms(tmp_path: Path, extractor_id: str) -> None:
    """The interaction block needs DemandShift semantics, so it adds no column.

    This pins why ``linear_interact`` is excluded from the binary-target model
    class roster: with no interaction column it is exactly ``linear_raw``.
    """

    bundle = _bundle(tmp_path, extractor_id)
    instances = generate_instances(bundle)["train"]
    extractor = build_extractor(bundle["extractor"])
    extractor.fit(instances)
    extractions = extractor.extract_all(instances)
    without, _ = build_feature_table(instances, extractions, interactions=False)
    with_interactions, _ = build_feature_table(
        instances, extractions, interactions=True
    )

    assert with_interactions.feature_names == without.feature_names
    assert not [
        name
        for name in with_interactions.feature_names
        if name.startswith(INTERACTION_PREFIX)
    ]


def test_binary_event_targets_disable_the_log_target_in_the_cyber_pipeline(tmp_path: Path) -> None:
    """The shipped cyber predictor requests a log target on a 0/1 label."""

    bundle = _bundle(tmp_path, "structured_only")
    assert bundle["predictor"]["log_target"] is True
    predictor_config = dict(bundle["predictor"])
    predictor_config["epochs"] = 20
    predictor_config["backend"] = "numpy"
    instances = generate_instances(bundle)["train"]
    fitted = fit_arm(
        instances, bundle["extractor"], predictor_config, {}, seed=13
    )

    parameters = fitted.artifact.parameters
    assert parameters["log_target"] is False
    assert parameters["log_target_requested"] is True
    assert parameters["log_target_override_reason"] == "binary_target"
    assert parameters["interaction_feature_count"] == 0
