"""Small numpy-only statistical helpers used by gate checks."""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from textpredopt.compat import dataclass


@dataclass(frozen=True, slots=True)
class PairedInterval:
    mean: float
    lower: float
    upper: float
    groups: int
    observations: int
    units: int

    @property
    def excludes_zero_above(self) -> bool:
        return self.lower > 0.0

    @property
    def excludes_zero_below(self) -> bool:
        """Return whether the whole interval lies strictly below zero."""

        return self.upper < 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "ci_95": [self.lower, self.upper],
            "groups": self.groups,
            "observations": self.observations,
            "units": self.units,
        }


def _finite_groups(values: Sequence[Sequence[float]]) -> list[np.ndarray]:
    groups = [np.asarray(group, dtype=float) for group in values]
    if not groups or any(group.ndim != 1 or group.size == 0 for group in groups):
        raise ValueError("Paired measurements require non-empty one-dimensional groups")
    if not all(np.all(np.isfinite(group)) for group in groups):
        raise ValueError("Paired measurements must be finite")
    return groups


def paired_differences(
    first: Sequence[Sequence[float]], second: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Subtract aligned, grouped observations while preserving pairing."""

    left = _finite_groups(first)
    right = _finite_groups(second)
    if len(left) != len(right) or any(
        left_group.shape != right_group.shape
        for left_group, right_group in zip(left, right)
    ):
        raise ValueError("Paired measurement groups must have identical shapes")
    return [
        (left_group - right_group).tolist()
        for left_group, right_group in zip(left, right)
    ]


def _resampling_units(
    group: np.ndarray, labels: Sequence[Any] | None
) -> list[np.ndarray]:
    """Return the row indices of each resampling unit inside one group.

    Without labels every row is its own unit, in row order. With labels the
    rows that share a label form one unit, ordered by where each label first
    appears, so a run with singleton labels draws the same indices in the same
    order as a run with no labels at all.
    """

    if labels is None:
        return [np.array([index]) for index in range(group.size)]
    if len(labels) != group.size:
        raise ValueError(
            f"Each group needs one unit label per observation: {len(labels)} "
            f"labels for {group.size} observations"
        )
    members: dict[Any, list[int]] = {}
    for index, label in enumerate(labels):
        members.setdefault(label, []).append(index)
    return [np.asarray(rows, dtype=int) for rows in members.values()]


def paired_bootstrap_interval(
    differences: Sequence[Sequence[float]],
    *,
    unit_labels: Sequence[Sequence[Any]] | None = None,
    n_bootstrap: int = 5000,
    seed: int = 0,
) -> PairedInterval:
    """Return a hierarchical paired percentile interval (groups, then units).

    ``unit_labels`` optionally names the resampling unit of every observation,
    one label per observation in the same shape as ``differences``. Rows that
    share a label are resampled together, which is what an observation whose
    dependence the outer group does not capture requires: on a text cell two
    instances that carry the same document are one draw, not two. Passing no
    labels, or labels that are distinct within every group, resamples rows
    individually and reproduces the ungrouped interval exactly.
    """

    groups = _finite_groups(differences)
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    if unit_labels is not None and len(unit_labels) != len(groups):
        raise ValueError(
            f"Unit labels must cover every group: {len(unit_labels)} label "
            f"groups for {len(groups)} measurement groups"
        )
    units = [
        _resampling_units(group, None if unit_labels is None else unit_labels[index])
        for index, group in enumerate(groups)
    ]
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_bootstrap, dtype=float)
    group_count = len(groups)
    for bootstrap_index in range(n_bootstrap):
        sampled_groups = rng.integers(0, group_count, size=group_count)
        sampled_means = np.empty(group_count, dtype=float)
        for output_index, group_index in enumerate(sampled_groups):
            group = groups[int(group_index)]
            group_units = units[int(group_index)]
            sampled_units = rng.integers(0, len(group_units), size=len(group_units))
            sampled_rows = np.concatenate(
                [group_units[int(unit)] for unit in sampled_units]
            )
            sampled_means[output_index] = float(np.mean(group[sampled_rows]))
        estimates[bootstrap_index] = float(np.mean(sampled_means))
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    # The bootstrap resamples groups and then rows within them, so its estimand
    # is the equal-weight mean over groups. Reporting the observation-weighted
    # mean over pooled rows beside it puts the point estimate off the centre of
    # its own interval whenever groups differ in size, which they do on any
    # cell that samples whole coupling groups rather than instances.
    return PairedInterval(
        mean=float(np.mean([float(np.mean(group)) for group in groups])),
        lower=float(lower),
        upper=float(upper),
        groups=group_count,
        observations=int(sum(group.size for group in groups)),
        units=int(sum(len(group_units) for group_units in units)),
    )


def as_grouped(values: Iterable[float]) -> list[list[float]]:
    """Treat a flat paired sample as one group."""

    return [[float(value) for value in values]]
