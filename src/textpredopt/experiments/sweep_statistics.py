"""Shared paired-bootstrap and ordering-flip statistics for experiment sweeps."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np


def paired_bootstrap(
    left: Sequence[float],
    right: Sequence[float],
    *,
    resamples: int = 20000,
    seed: int = 0,
) -> dict[str, Any]:
    """Return paired ``left - right`` statistics and a bootstrap interval.

    ``left`` and ``right`` are already aggregated to one value per seed, so
    this resamples seeds and nothing below them. On a five-seed sweep that is a
    percentile bootstrap over five numbers: usable for ordering and direction,
    weaker than the two-level seed-and-instance bootstrap the multiseed reports
    use, and not interchangeable with it. Callers that render these as
    "significant" should say which instrument produced them.
    """

    diff = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.array(
        [rng.choice(diff, diff.size, replace=True).mean() for _ in range(resamples)]
    )
    low, high = (float(value) for value in np.percentile(draws, [2.5, 97.5]))
    return {
        "mean": float(diff.mean()),
        "ci_95": [low, high],
        "left_worse_fraction": float((diff > 0).mean()),
        "significant": bool(low > 0.0 or high < 0.0),
    }


def ordering_flip_statistics(
    regret: dict[str, dict[str, list[float]]],
    *,
    arms: Sequence[str],
    cells: Sequence[str],
    bootstrap_resamples: int,
    significance_mode: Literal["gap_change", "both_sides"] = "gap_change",
) -> list[dict[str, Any]]:
    """Find arm-ordering flips across cells using paired seed-level gaps.

    ``gap_change`` preserves the objective sweep's historical test of whether
    the gap changes between cells. ``both_sides`` instead marks a flip
    significant only when each cell's arm gap excludes zero.
    """

    flips: list[dict[str, Any]] = []
    for first_cell, second_cell in itertools.combinations(cells, 2):
        for first_arm, second_arm in itertools.combinations(arms, 2):
            first_gap = np.asarray(regret[first_arm][first_cell]) - np.asarray(
                regret[second_arm][first_cell]
            )
            second_gap = np.asarray(regret[first_arm][second_cell]) - np.asarray(
                regret[second_arm][second_cell]
            )
            if np.sign(first_gap.mean()) == np.sign(second_gap.mean()):
                continue
            gap_change = paired_bootstrap(
                list(second_gap),
                list(first_gap),
                resamples=bootstrap_resamples,
                seed=0,
            )
            flip: dict[str, Any] = {
                "pair": [first_arm, second_arm],
                "cells": [first_cell, second_cell],
                "gap_change": gap_change["mean"],
                "ci_95": gap_change["ci_95"],
                "significant": gap_change["significant"],
            }
            if significance_mode == "both_sides":
                first_stats = paired_bootstrap(
                    list(first_gap),
                    np.zeros(first_gap.size, dtype=float).tolist(),
                    resamples=bootstrap_resamples,
                    seed=0,
                )
                second_stats = paired_bootstrap(
                    list(second_gap),
                    np.zeros(second_gap.size, dtype=float).tolist(),
                    resamples=bootstrap_resamples,
                    seed=0,
                )
                flip.update(
                    {
                        "first_cell_gap": first_stats,
                        "second_cell_gap": second_stats,
                        "gap_change_significant": gap_change["significant"],
                        "significant": bool(
                            first_stats["significant"]
                            and second_stats["significant"]
                        ),
                    }
                )
            flips.append(flip)
    return flips
