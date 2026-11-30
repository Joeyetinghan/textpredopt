"""Paired statistics used by every paper table and figure.

Fixed settings of the paper: 10,000 bootstrap resamples with numpy default_rng(20261030), circular
moving blocks of length 3 over time-ordered test periods, independent resampling of seeds on Inventory,
percentile 95% intervals, two-sided sign-flip test (exact for n <= 20, otherwise 100,000 random flips),
and Holm's step-down correction.
"""
from __future__ import annotations

import itertools
import math
import random
import statistics
from typing import Any

import numpy as np

SEED = 20261030
N_BOOT = 10000
N_FLIP_RANDOM = 100000
EXACT_MAX_N = 20
BLOCK = 3
SEED_BOOTSTRAP = "seed_bootstrap"
BLOCK_BOOTSTRAP = "circular_block_bootstrap"


def iid_bootstrap_means(d: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> np.ndarray:
    """Means of n_boot independent resamples of d (used for seeds, which are independent)."""
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    return d[idx].mean(axis=1)


def circular_block_bootstrap_means(d: np.ndarray, rng: np.random.Generator, block: int = BLOCK,
                                   n_boot: int = N_BOOT) -> np.ndarray:
    """Circular moving-block bootstrap: blocks of `block` consecutive units (wrapping), truncated to n."""
    n = len(d)
    k = math.ceil(n / block)
    starts = rng.integers(0, n, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    idx = idx.reshape(n_boot, k * block)[:, :n]
    return d[idx].mean(axis=1)


def percentile_ci(means: np.ndarray, level: float = 0.95) -> list[float]:
    """Percentile interval of the bootstrap means."""
    a = (1 - level) / 2
    lo, hi = np.percentile(means, [100 * a, 100 * (1 - a)])
    return [float(lo), float(hi)]


def sign_flip_p(d: np.ndarray, rng: np.random.Generator, exact_max_n: int = EXACT_MAX_N,
                n_random: int = N_FLIP_RANDOM) -> tuple[float, str]:
    """Two-sided sign-flip permutation p-value for H0: symmetric about 0 (mean difference)."""
    n = len(d)
    obs = abs(float(d.mean()))
    tol = 1e-12 * max(1.0, obs, float(np.abs(d).max()))
    if n <= exact_max_n:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        stats = np.abs((signs * d[None, :]).mean(axis=1))
        return float((stats >= obs - tol).sum() / len(stats)), "exact"
    signs = rng.choice(np.array([1.0, -1.0]), size=(n_random, n))
    stats = np.abs((signs * d[None, :]).mean(axis=1))
    return float(((stats >= obs - tol).sum() + 1) / (n_random + 1)), "random"


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj


def paired_summary(d: np.ndarray, design: str) -> dict[str, Any]:
    """Mean, 95% bootstrap interval and sign-flip p of the paired differences d (time-ordered)."""
    d = np.asarray(d, float)
    if not np.isfinite(d).all():
        raise ValueError(f"Nonfinite paired difference at periods {np.flatnonzero(~np.isfinite(d)).tolist()}")
    rng = np.random.default_rng(SEED)
    means = iid_bootstrap_means(d, rng) if design == SEED_BOOTSTRAP else circular_block_bootstrap_means(d, rng)
    lo, hi = percentile_ci(means)
    p, kind = sign_flip_p(d, np.random.default_rng(SEED))
    return {"n": int(len(d)), "mean": float(d.mean()), "lo": lo, "hi": hi, "p": p, "p_kind": kind}


def legacy_seed_summary(d: np.ndarray) -> dict[str, Any]:
    """Seed-bootstrap summary drawn from one Python ``random.Random`` stream, as in the published Table 4 row.

    The published boosted Inventory TF-IDF minus No-text row was computed with ``random.Random(SEED)``: sorted
    means of 10,000 resamples (interval at sorted indices 249 and 9749), then the same generator continues into
    100,000 random sign flips. It is kept so that this row reproduces exactly; every other row uses numpy.
    """
    d = [float(x) for x in d]
    if not all(math.isfinite(x) for x in d):
        raise ValueError("Nonfinite paired difference")
    n, mean = len(d), statistics.mean(d)
    rng = random.Random(SEED)
    boot = sorted(statistics.mean(rng.choices(d, k=n)) for _ in range(N_BOOT))
    count = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) / n >= abs(mean) - 1e-12
                for _ in range(N_FLIP_RANDOM))
    lo, hi = boot[N_BOOT // 40 - 1], boot[39 * N_BOOT // 40 - 1]
    return {"n": n, "mean": mean, "lo": lo, "hi": hi, "p": (count + 1) / (N_FLIP_RANDOM + 1), "p_kind": "random"}


def kendall_tau_b(x: list[float], y: list[float]) -> float | None:
    """Kendall tau-b of two equally long lists (None when undefined)."""
    n = len(x)
    conc = disc = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif dx == dy:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return None if denom == 0 else (conc - disc) / denom
