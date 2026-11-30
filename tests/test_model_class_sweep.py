"""End-to-end checks for the model-class distribution-shift sweep."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from textpredopt.experiments.run_model_class_sweep import (
    BINARY_TARGET_MODEL_CLASSES,
    DEFAULT_ARMS,
    DEFAULT_MODEL_CLASSES,
    DEFAULT_SPLITS,
    default_model_search_spaces,
    model_classes_for_target_type,
    predictor_config_for_model_class,
    render_summary_table,
    run_sweep,
)


@pytest.fixture(scope="module")
def tiny_sweep() -> dict[str, Any]:
    """Run two seeds with one validation candidate per model class."""

    grids = {
        "linear_raw": {"l2_penalty": [0.0], "log_target": [False]},
        "linear_interact": {"l2_penalty": [0.0], "log_target": [False]},
        "linear_log": {"l2_penalty": [0.0], "log_target": [True]},
        "mlp": {
            "l2_penalty": [0.0],
            "log_target": [True],
            "hidden_dim": [4],
        },
    }
    return run_sweep(
        seeds=2,
        arms=DEFAULT_ARMS,
        model_classes=DEFAULT_MODEL_CLASSES,
        splits=DEFAULT_SPLITS,
        template=Path("configs/experiment/full_llm_json_ollama_phi4.yaml"),
        reference="structured_only",
        search_spaces=grids,
        tfidf_max_features=(20,),
        dataset_overrides={
            "split_sizes": {
                "train": 8,
                "val": 4,
                "test_id": 3,
                "test_ood_style": 3,
                "test_ood_regime": 3,
            },
            "num_skus_per_category": 1,
        },
        predictor_overrides={"epochs": 4},
        optimizer_overrides={"oracle_n_scenarios": 5},
        bootstrap_resamples=200,
    )


def test_model_class_sweep_runs_end_to_end_on_two_seeds(
    tiny_sweep: dict[str, Any],
) -> None:
    assert tiny_sweep["seed_values"] == [7, 8]
    assert tuple(tiny_sweep["model_classes"]) == DEFAULT_MODEL_CLASSES
    for model_result in tiny_sweep["model_classes"].values():
        for arm in DEFAULT_ARMS:
            assert all(
                len(model_result["regret"][arm][split]) == 2
                for split in DEFAULT_SPLITS
            )
        assert len(model_result["diagnostic"]["per_seed"]) == 2


def test_summary_table_has_one_row_per_model_class(
    tiny_sweep: dict[str, Any],
) -> None:
    table = render_summary_table(tiny_sweep)
    data_rows = [line for line in table.splitlines() if line.startswith("| `")]
    assert len(data_rows) == len(DEFAULT_MODEL_CLASSES)
    assert [row["model_class"] for row in tiny_sweep["summary"]] == list(
        DEFAULT_MODEL_CLASSES
    )


def test_binary_target_roster_drops_the_classes_that_duplicate_linear_raw() -> None:
    """On a 0/1 event label both dropped classes reduce exactly to linear_raw."""

    assert model_classes_for_target_type() == DEFAULT_MODEL_CLASSES
    assert model_classes_for_target_type("binary") == BINARY_TARGET_MODEL_CLASSES
    assert set(default_model_search_spaces("binary")) == set(
        BINARY_TARGET_MODEL_CLASSES
    )
    assert default_model_search_spaces("binary")["mlp"]["log_target"] == [False]
    assert default_model_search_spaces()["mlp"]["log_target"] == [True]


def test_binary_target_predictor_config_drops_the_log_target() -> None:
    base = {"quantiles": [0.1, 0.5, 0.9], "epochs": 4, "l2_penalty": 0.0}

    assert predictor_config_for_model_class(base, "mlp", None)["log_target"] is True
    binary = predictor_config_for_model_class(
        base, "mlp", None, target_type="binary"
    )
    assert binary["log_target"] is False

    for model_class in ("linear_interact", "linear_log"):
        with pytest.raises(ValueError, match="not available for binary targets"):
            predictor_config_for_model_class(
                base, model_class, None, target_type="binary"
            )


def test_unknown_target_type_is_rejected() -> None:
    with pytest.raises(ValueError, match="target_type must be one of"):
        model_classes_for_target_type("count")
