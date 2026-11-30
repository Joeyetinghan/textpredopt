"""Tests for the prediction pipeline."""

from __future__ import annotations

import numpy as np

from textpredopt.data.synthetic_provider import SyntheticLatentProvider
from textpredopt.extraction.base import build_extractor
from textpredopt.prediction.features import FeatureTable, build_feature_table
from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.prediction.train import train_quantile_model


def test_quantile_model_predicts_monotonic_outputs() -> None:
    provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 12, "val": 2, "test_id": 3, "test_ood_style": 2, "test_ood_regime": 2},
    )
    train_instances = provider.build("train", seed=21)
    test_instances = provider.build("test_id", seed=21)
    extractor = build_extractor(
        {"extractor": "structured_only", "extractor_id": "structured_only", "schema_version": "demandshift_inventory_v1"}
    )
    train_extractions = extractor.extract_all(train_instances)
    test_extractions = extractor.extract_all(test_instances)
    train_table, vectorizer = build_feature_table(train_instances, train_extractions)
    model, artifact = train_quantile_model(
        train_table,
        {
            "predictor_id": "quantile_linear_auto",
            "backend": "numpy",
            "quantiles": [0.1, 0.5, 0.9],
            "learning_rate": 0.05,
            "epochs": 200,
            "l2_penalty": 0.0005,
        },
    )
    test_table, _ = build_feature_table(test_instances, test_extractions, vectorizer=vectorizer)
    predictions = model.predict(test_table.matrix)
    assert artifact.backend in {"numpy", "torch"}
    assert predictions.shape[1] == 3
    assert np.all(predictions[:, 0] <= predictions[:, 1])
    assert np.all(predictions[:, 1] <= predictions[:, 2])


def _binary_feature_table(realized: list[float]) -> FeatureTable:
    """Build a minimal table whose targets are a rare binary event."""

    matrix = np.asarray(
        [[float(index), float(index % 3)] for index in range(len(realized))],
        dtype=float,
    )
    return FeatureTable(
        row_keys=[(f"i{index}", "s") for index in range(len(realized))],
        splits=["train"] * len(realized),
        feature_names=["sku.a", "sku.b"],
        feature_dicts=[
            {"sku.a": row[0], "sku.b": row[1]} for row in matrix.tolist()
        ],
        matrix=matrix,
        realized=np.asarray(realized, dtype=float),
        oracle_quantiles=np.asarray(
            [[value, value, value] for value in realized], dtype=float
        ),
    )


def _linear_config(log_target: bool) -> dict[str, object]:
    return {
        "predictor_id": "quantile_linear_auto",
        "backend": "numpy",
        "quantiles": [0.1, 0.5, 0.9],
        "learning_rate": 0.05,
        "epochs": 200,
        "l2_penalty": 0.0005,
        "log_target": log_target,
    }


def test_log_target_is_disabled_and_recorded_for_binary_event_targets() -> None:
    """log(max(y, 1e-3)) pins a rare 0/1 target near exp(-6.908) = 0.001."""

    realized = [0.0] * 18 + [1.0, 1.0]
    table = _binary_feature_table(realized)
    logged_model, logged_artifact = train_quantile_model(table, _linear_config(True))
    raw_model, raw_artifact = train_quantile_model(table, _linear_config(False))

    assert logged_artifact.parameters["log_target"] is False
    assert logged_artifact.parameters["log_target_requested"] is True
    assert logged_artifact.parameters["log_target_override_reason"] == "binary_target"
    assert raw_artifact.parameters["log_target_override_reason"] is None
    assert np.array_equal(
        logged_model.predict(table.matrix), raw_model.predict(table.matrix)
    )
    assert logged_model.predict(table.matrix)[:, 1].max() > 0.01


def test_log_target_is_preserved_for_continuous_targets() -> None:
    table = _binary_feature_table([4.0, 9.0, 16.0, 25.0, 36.0, 49.0])
    _, artifact = train_quantile_model(table, _linear_config(True))

    assert artifact.parameters["log_target"] is True
    assert artifact.parameters["log_target_requested"] is True
    assert artifact.parameters["log_target_override_reason"] is None


def test_interaction_feature_count_is_recorded() -> None:
    table = _binary_feature_table([1.0, 2.0, 3.0, 4.0])
    _, artifact = train_quantile_model(table, _linear_config(False))

    assert artifact.parameters["interaction_feature_count"] == 0


def test_split_semantic_never_reaches_the_model() -> None:
    """A model that reads which split it is in is reading the experiment design.

    `structured_covariates.context.split_semantic` names the split. Flattened,
    it became a one-hot column that was constant across training and out of
    vocabulary at evaluation, so it trained an intercept that then vanished.
    """

    from textpredopt.prediction.features import _model_context_features

    instance = Instance(
        instance_id="i",
        split="train",
        text_docs=[TextDocument(doc_id="d", text="t", doc_type="note")],
        structured_covariates={
            "skus": [{"sku_id": "s"}],
            "context": {"split_semantic": "train", "horizon_days": 180.0},
        },
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )

    features = _model_context_features(instance)

    assert not [name for name in features if "split_semantic" in name]
    assert features["context.horizon_days"] == 180.0


def test_date_valued_context_keys_do_not_become_one_hot_columns() -> None:
    """A one-hot of a calendar date matches nothing at evaluation time.

    On CyberActWait these produced one dead column per distinct training date.
    Together with `split_semantic` they were 656 of 3,682 fitted columns,
    nonzero on 0% of evaluation rows.
    """

    from textpredopt.prediction.features import _model_context_features

    def build(anchor: str) -> dict:
        return _model_context_features(
            Instance(
                instance_id="i",
                split="train",
                text_docs=[TextDocument(doc_id="d", text="t", doc_type="note")],
                structured_covariates={
                    "skus": [{"sku_id": "s"}],
                    "context": {
                        "anchor_date": anchor,
                        "label_observation_date": "2026-08-31",
                        "horizon_days": 180.0,
                        "task_type": "cyber_threshold_act_wait",
                    },
                },
                semantic_targets_optional=None,
                uncertainty_targets={},
                optimization_metadata={},
            )
        )

    first, second = build("2024-01-01"), build("2025-06-30")

    assert not [name for name in first if "anchor_date" in name]
    assert not [name for name in first if "label_observation_date" in name]
    # Two instances a year apart now produce identical context features, so no
    # column exists that only one of them can ever match.
    assert first == second
    # A genuinely categorical, non-date field is still a feature.
    assert first["context.task_type=cyber_threshold_act_wait"] == 1.0
