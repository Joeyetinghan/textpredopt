"""Test predictor selection and candidate grids."""

from __future__ import annotations

import pytest

from textpredopt.harness.schemas import Instance
from textpredopt.data.base_provider import BaseProvider
from textpredopt.data.synthetic_provider import SyntheticLatentProvider
from textpredopt.prediction.selection import (
    FAIR_GRID_TFIDF_MAX_FEATURES,
    default_search_space,
    enumerate_candidates,
    resolve_search_space,
    select_hyperparameters,
)


def _delegate() -> SyntheticLatentProvider:
    return SyntheticLatentProvider(
        dataset_id="selection",
        split_sizes={
            "train": 5,
            "val": 2,
            "test_id": 2,
            "test_ood_style": 2,
            "test_ood_regime": 2,
        },
        num_skus_per_category=1,
    )


class SentinelProvider(BaseProvider):
    dataset_id = "sentinel"

    def __init__(self) -> None:
        self.delegate = _delegate()
        self.requested: list[str] = []

    def build(self, split: str, seed: int) -> list[Instance]:
        self.requested.append(split)
        if split.startswith("test"):
            raise AssertionError("test split was accessed during selection")
        return self.delegate.build(split, seed)


EXTRACTOR = {
    "extractor": "structured_only",
    "extractor_id": "structured_only",
    "schema_version": "demandshift_inventory_v1",
}
PREDICTOR = {
    "predictor_id": "selection_quantile",
    "backend": "numpy",
    "quantiles": [0.1, 0.5, 0.9],
    "learning_rate": 0.05,
    "epochs": 12,
    "l2_penalty": 0.0005,
}
OPTIMIZER = {
    "optimizer": "newsvendor_saa",
    "optimizer_id": "newsvendor_saa",
    "scenario_probabilities": [0.25, 0.5, 0.25],
    "oracle_n_scenarios": 20,
}
GRID = {
    "criterion": "decision",
    "search_space": {
        "l2_penalty": [0.0, 0.001],
        "log_target": [False, True],
    },
}


def test_selection_never_requests_a_test_split() -> None:
    provider = SentinelProvider()
    result = select_hyperparameters(
        provider,
        extractor_config=EXTRACTOR,
        predictor_config=PREDICTOR,
        optimizer_config=OPTIMIZER,
        seed=4,
        selection_config=GRID,
    )
    assert provider.requested == ["train", "val"]
    assert result.to_dict()["selection_splits"] == ["train", "val"]


def test_selection_is_deterministic_and_reports_both_criteria() -> None:
    first = select_hyperparameters(
        _delegate(),
        extractor_config=EXTRACTOR,
        predictor_config=PREDICTOR,
        optimizer_config=OPTIMIZER,
        seed=8,
        selection_config=GRID,
    )
    second = select_hyperparameters(
        _delegate(),
        extractor_config=EXTRACTOR,
        predictor_config=PREDICTOR,
        optimizer_config=OPTIMIZER,
        seed=8,
        selection_config=GRID,
    )
    assert first.to_dict() == second.to_dict()
    assert set(first.selected_by_criterion) == {"predictive", "decision"}
    assert all(candidate.predictive >= 0.0 for candidate in first.candidates)
    assert first.refit_on_train_val is False


def test_default_grid_adds_arm_specific_dimensions() -> None:
    tfidf = default_search_space(
        {"extractor": "tfidf", "extractor_id": "tfidf"}, PREDICTOR
    )
    assert tfidf["max_features"] == [200, 1000]
    mlp = default_search_space(
        EXTRACTOR, {**PREDICTOR, "model_class": "mlp", "hidden_dim": 16}
    )
    assert mlp["hidden_dim"] == [8, 16]


def test_new_fair_grid_fixes_tfidf_width_without_rewriting_history() -> None:
    fair = {
        "extractor": "tfidf",
        "extractor_id": "tfidf_fair_grid",
        "selection_profile": "fair_grid_v1",
        "max_features": FAIR_GRID_TFIDF_MAX_FEATURES,
    }
    assert resolve_search_space(fair, PREDICTOR)["max_features"] == [1000]
    assert resolve_search_space(
        fair,
        PREDICTOR,
        {"search_space": {"max_features": [1000]}},
    )["max_features"] == [1000]
    with pytest.raises(ValueError, match="fixes TF-IDF max_features"):
        resolve_search_space(
            fair,
            PREDICTOR,
            {"search_space": {"max_features": [200, 1000]}},
        )


def test_stocknet_opt_in_signed_grid_emits_all_six_candidates_per_arm() -> None:
    predictor = {
        **PREDICTOR,
        "signed_target": True,
    }
    selection = {
        "search_space": {
            "l2_penalty": [5e-6, 5e-5, 5e-4, 5e-3, 5e-2, 5e-1],
            "log_target": [False],
            # This is a fixed predictor property, not a seventh fitted axis.
            "signed_target": [True],
        }
    }
    arms = [
        {"extractor": "structured_only", "extractor_id": "structured_only"},
        {"extractor": "tfidf", "extractor_id": "tfidf_group1_stocknet_v1"},
        {
            "extractor": "embeddings",
            "extractor_id": "embeddings_bge_small_local_cpu_group1_stocknet_strict_v1",
        },
    ]
    expected_l2 = [5e-6, 5e-5, 5e-4, 5e-3, 5e-2, 5e-1]
    emitted = []
    for arm in arms:
        space = resolve_search_space(arm, predictor, selection)
        candidates = enumerate_candidates(space)
        assert space == {
            "l2_penalty": expected_l2,
            "log_target": [False],
        }
        assert [candidate["l2_penalty"] for candidate in candidates] == expected_l2
        emitted.extend((arm["extractor_id"], candidate["l2_penalty"]) for candidate in candidates)
    assert len(emitted) == 3 * 6
    assert len(set(emitted)) == 3 * 6
    # The two validation panels each evaluate the same six candidates per arm.
    assert 2 * len(emitted) == 36
