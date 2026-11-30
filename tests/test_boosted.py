"""Hermetic tests for the in-process boosted predictor on small synthetic data."""

from __future__ import annotations

import numpy as np
import pytest

from textpredopt.prediction import boosted

sklearn = pytest.importorskip("sklearn.ensemble")


def _data(n_train: int = 120, n_eval: int = 30, d: int = 4, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_train + n_eval, d))
    return x[:n_train], x[n_train:], rng, x


def test_grid_is_six_candidates_with_stable_ids() -> None:
    ids = [c["candidate_id"] for c in boosted.GRID]
    assert ids == [
        "hgb_leaf7_l2_0", "hgb_leaf7_l2_1", "hgb_leaf15_l2_0",
        "hgb_leaf15_l2_1", "hgb_leaf31_l2_0", "hgb_leaf31_l2_1",
    ]


def test_select_index_takes_lowest_score_and_first_tie() -> None:
    assert boosted.select_index([3.0, 1.0, 2.0]) == 1
    assert boosted.select_index([2.0, 1.0, 1.0, 1.0]) == 1
    # the unique minimum sits at the first index, and a later near-tie does not displace it
    assert boosted.select_index([1.0, 1.1, 2.0, 1.5, 1.2, 2.5]) == 0
    assert boosted.select_index([2.0, 1.0, 1.0, 3.0, 1.0, 2.5]) == 1


def test_binary_candidates_return_probabilities() -> None:
    x_tr, x_ev, rng, _ = _data()
    y = (x_tr[:, 0] + 0.3 * rng.normal(size=len(x_tr)) > 0).astype(int)
    preds = boosted.fit_candidates("binary_probability", x_tr, y, x_ev, seed=3)
    assert len(preds) == 6
    for p in preds.values():
        assert p.shape == (len(x_ev),)
        assert np.all((p >= 0) & (p <= 1))


def test_quantile_candidates_have_three_levels() -> None:
    x_tr, x_ev, rng, _ = _data()
    y = 2.0 * x_tr[:, 0] + rng.normal(size=len(x_tr))
    preds = boosted.fit_candidates("quantile", x_tr, y, x_ev, seed=3)
    assert len(preds) == 6
    for p in preds.values():
        assert p.shape == (len(x_ev), 3)
        assert np.mean(p[:, 0] <= p[:, 2]) > 0.8


def test_fit_is_deterministic_for_a_seed() -> None:
    x_tr, x_ev, rng, _ = _data()
    y = x_tr[:, 1] + rng.normal(size=len(x_tr))
    cand = boosted.GRID[0]
    a = boosted.fit_predict("quantile", cand, x_tr, y, x_ev, seed=7)
    b = boosted.fit_predict("quantile", cand, x_tr, y, x_ev, seed=7)
    np.testing.assert_array_equal(a, b)


def test_binary_requires_both_classes() -> None:
    x_tr, x_ev, _, _ = _data()
    with pytest.raises(boosted.BoostedError):
        boosted.fit_predict("binary_probability", boosted.GRID[0], x_tr, np.zeros(len(x_tr)), x_ev, seed=0)


def test_unknown_kind_is_rejected() -> None:
    x_tr, x_ev, _, _ = _data()
    with pytest.raises(boosted.BoostedError):
        boosted.fit_predict("other", boosted.GRID[0], x_tr, np.zeros(len(x_tr)), x_ev, seed=0)


def test_task_kind_mapping() -> None:
    assert boosted.task_kind("cyberpatch") == "binary_probability"
    assert boosted.task_kind("timemmd_energy") == "binary_probability"
    assert boosted.task_kind("demandshift_inventory") == "quantile"
