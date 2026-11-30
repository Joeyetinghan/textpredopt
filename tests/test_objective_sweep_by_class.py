"""End-to-end check for the objective sweep crossed with model classes."""

from pathlib import Path

from textpredopt.experiments.run_model_class_sweep import (
    DEFAULT_ARMS,
    DEFAULT_MODEL_CLASSES,
)
from textpredopt.experiments.run_objective_sweep_by_class import (
    _flip_statistics,
    render_markdown,
    render_summary_table,
    run_sweep,
)
from textpredopt.experiments.sweep_statistics import paired_bootstrap


def test_shared_helpers_preserve_objective_sweep_statistics() -> None:
    regret = {
        "a": {"c1": [1.0, 2.0, 3.0], "c2": [4.0, 5.0, 6.0]},
        "b": {"c1": [3.0, 3.0, 3.0], "c2": [2.0, 2.0, 2.0]},
        "c": {"c1": [2.0, 2.0, 2.0], "c2": [3.0, 4.0, 5.0]},
    }

    assert paired_bootstrap(
        [1.0, 3.0, 2.0], [2.0, 1.0, 2.0], resamples=100, seed=0
    ) == {
        "mean": 1 / 3,
        "ci_95": [-1.0, 2.0],
        "left_worse_fraction": 1 / 3,
        "significant": False,
    }
    assert _flip_statistics(
        regret,
        arms=("a", "b", "c"),
        cells=["c1", "c2"],
        bootstrap_resamples=100,
    ) == [
        {
            "pair": ["a", "b"],
            "cells": ["c1", "c2"],
            "gap_change": 4.0,
            "ci_95": [4.0, 4.0],
            "significant": True,
        },
        {
            "pair": ["a", "c"],
            "cells": ["c1", "c2"],
            "gap_change": 1.0,
            "ci_95": [0.0, 2.0],
            "significant": False,
        },
        {
            "pair": ["b", "c"],
            "cells": ["c1", "c2"],
            "gap_change": -3.0,
            "ci_95": [-4.0, -2.0],
            "significant": True,
        },
    ]


def test_objective_sweep_by_class_runs_two_seed_tiny_grid() -> None:
    """Tune every class and evaluate two objective cells for two seeds."""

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
    result = run_sweep(
        seeds=2,
        arms=DEFAULT_ARMS,
        model_classes=DEFAULT_MODEL_CLASSES,
        critical_ratios=(0.1,),
        capacities=("binding", "slack"),
        template=Path("configs/experiment/full_llm_json_ollama_phi4.yaml"),
        split="test_id",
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
        oracle_n_scenarios=5,
        bootstrap_resamples=200,
    )

    assert result["seed_values"] == [7, 8]
    assert len(result["reference_cell"]["structured_only_regret"]) == 2
    assert [row["model_class"] for row in result["summary"]] == list(
        DEFAULT_MODEL_CLASSES
    )
    for model_result in result["model_classes"].values():
        assert all(
            len(model_result["regret"][arm][cell]) == 2
            for arm in DEFAULT_ARMS
            for cell in result["cells"]
        )
        assert all(len(model_result["selection"][arm]) == 2 for arm in DEFAULT_ARMS)
    assert render_markdown(result).startswith("# Objective sweep by model class")
    assert render_summary_table(result).count("\n| `") == len(DEFAULT_MODEL_CLASSES)
