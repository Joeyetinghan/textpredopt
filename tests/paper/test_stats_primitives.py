"""Tests for the statistics primitives: Holm, sign-flip, bootstrap determinism."""
from __future__ import annotations

import numpy as np

import paper_stats as ps


def test_holm_known_values() -> None:
    assert ps.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_holm_caps_at_one_and_keeps_order() -> None:
    adj = ps.holm([0.6, 0.9, 0.001])
    assert adj[2] == 0.003 and adj[0] == 1.0 and adj[1] == 1.0


def test_sign_flip_exact_small_n() -> None:
    p, kind = ps.sign_flip_p(np.array([1.0, 1.0, 1.0]), np.random.default_rng(0))
    assert kind == "exact" and p == 0.25  # 2 of 8 sign patterns reach |mean| = 1


def test_sign_flip_exact_zero_effect_is_one() -> None:
    p, _ = ps.sign_flip_p(np.array([1.0, -1.0, 2.0, -2.0]), np.random.default_rng(0))
    assert p == 1.0


def test_sign_flip_random_for_large_n_is_seeded() -> None:
    d = np.linspace(-1, 3, 25)
    a = ps.sign_flip_p(d, np.random.default_rng(ps.SEED))
    b = ps.sign_flip_p(d, np.random.default_rng(ps.SEED))
    assert a == b and a[1] == "random" and a[0] < 0.05


def test_bootstrap_is_deterministic_and_covers_mean() -> None:
    d = np.array([0.5, 0.7, 0.2, 0.9, 0.4, 0.6, 0.8, 0.3, 0.5, 0.6])
    s1 = ps.paired_summary(d, ps.BLOCK_BOOTSTRAP)
    s2 = ps.paired_summary(d, ps.BLOCK_BOOTSTRAP)
    assert s1 == s2
    assert s1["lo"] < s1["mean"] < s1["hi"] and s1["p_kind"] == "exact"


def test_block_and_iid_designs_differ() -> None:
    d = np.sin(np.arange(12.0)) + 0.5
    assert ps.paired_summary(d, ps.BLOCK_BOOTSTRAP)["lo"] != ps.paired_summary(d, ps.SEED_BOOTSTRAP)["lo"]


def test_block_bootstrap_resample_length() -> None:
    means = ps.circular_block_bootstrap_means(np.arange(10.0), np.random.default_rng(1), n_boot=50)
    assert means.shape == (50,)


def test_legacy_seed_summary_uses_python_random_stream() -> None:
    import random
    import statistics

    d = [0.5 + 0.1 * ((i * 7) % 11) - 0.4 * (i % 3) for i in range(32)]
    got = ps.legacy_seed_summary(np.array(d))
    rng = random.Random(ps.SEED)
    boot = sorted(statistics.mean(rng.choices(d, k=32)) for _ in range(ps.N_BOOT))
    assert (got["lo"], got["hi"]) == (boot[249], boot[9749])
    m = statistics.mean(d)
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) / 32 >= abs(m) - 1e-12
               for _ in range(ps.N_FLIP_RANDOM))
    assert got["p"] == (hits + 1) / (ps.N_FLIP_RANDOM + 1)


def test_only_boosted_inventory_tfidf_uses_legacy_stream() -> None:
    import paired_stats as pstat
    import per_unit as pu

    units = pu.UNITS["inventory"]
    data = {("inventory", p, m): {u: {"regret": base + 0.01 * ((u * 5) % 7) + (0.3 + 0.02 * (u % 5) if m == "TF-IDF" else 0.0)}
                                  for u in units}
            for p, base in (("boosted", 1.0), ("linear", 2.0)) for m in ("TF-IDF", "No-text")}
    legacy = pstat.contrast(data, "boosted", "inventory", "TF-IDF", "No-text")
    numpy_row = pstat.contrast(data, "linear", "inventory", "TF-IDF", "No-text")
    diff = {p: np.array([data[("inventory", p, "TF-IDF")][u]["regret"]
                         - data[("inventory", p, "No-text")][u]["regret"] for u in units])
            for p in ("boosted", "linear")}
    assert legacy["lo"] == ps.legacy_seed_summary(diff["boosted"])["lo"]
    assert numpy_row["lo"] == ps.paired_summary(diff["linear"], ps.SEED_BOOTSTRAP)["lo"]
