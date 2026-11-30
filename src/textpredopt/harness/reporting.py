"""Resolution metadata and cross-configuration ranking diagnostics."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

MIN_RANKING_CI_ITEMS = 8


def kendall_attainable_granularity(item_count: int) -> float | None:
    """Return Kendall tau-a's no-tie step size for ``item_count`` items.

    Tau-b uses tie-adjusted denominators, so tied rankings can have a different
    attainable set. Reports label this value as the no-tie granularity.
    """

    if item_count < 0:
        raise ValueError("item_count must be nonnegative")
    pair_count = math.comb(item_count, 2)
    return None if pair_count == 0 else float(2.0 / pair_count)


def ranking_ci_status(
    item_count: int, *, minimum_items: int = MIN_RANKING_CI_ITEMS
) -> str:
    """Explain whether an arm-resampling ranking CI is resolvable."""

    if item_count < minimum_items:
        return (
            "insufficient arms to resolve "
            f"({item_count} items; minimum {minimum_items})"
        )
    return "computed"


def pairwise_ordering_flips(
    rankings_by_configuration: Mapping[str, Mapping[str, float]],
    *,
    lower_is_better: bool = True,
) -> dict[str, Any]:
    """Name arm pairs whose strict ordering changes across configurations.

    A pair is counted once even if it flips more than once. Ties are recorded
    in the per-configuration orderings but do not themselves constitute a
    strict flip.
    """

    configurations = list(rankings_by_configuration)
    if not configurations:
        return {
            "configuration_count": 0,
            "configurations": [],
            "flip_count": 0,
            "flipped_pairs": [],
            "status": "0 configurations, no flips measurable",
        }
    first_arms = set(rankings_by_configuration[configurations[0]])
    for configuration, ranking in rankings_by_configuration.items():
        if set(ranking) != first_arms:
            raise ValueError(
                "Every objective configuration must rank the same arms; "
                f"mismatch in {configuration}"
            )
        if not all(math.isfinite(float(value)) for value in ranking.values()):
            raise ValueError("Rankings must contain only finite values")
    flipped_pairs: list[dict[str, Any]] = []
    arms = sorted(first_arms)
    for left_index, left in enumerate(arms):
        for right in arms[left_index + 1 :]:
            orderings: list[dict[str, Any]] = []
            strict_directions: set[str] = set()
            for configuration in configurations:
                left_value = float(rankings_by_configuration[configuration][left])
                right_value = float(rankings_by_configuration[configuration][right])
                if left_value == right_value:
                    preferred = None
                elif (left_value < right_value) == lower_is_better:
                    preferred = left
                else:
                    preferred = right
                if preferred is not None:
                    strict_directions.add(preferred)
                orderings.append(
                    {
                        "configuration": configuration,
                        "preferred": preferred,
                        "values": {left: left_value, right: right_value},
                    }
                )
            if len(strict_directions) > 1:
                flipped_pairs.append(
                    {"pair": [left, right], "orderings": orderings}
                )
    configuration_count = len(configurations)
    flip_count = len(flipped_pairs)
    if configuration_count < 2:
        status = f"{configuration_count} configuration, no flips measurable"
    elif flip_count == 0:
        status = f"{configuration_count} configurations, no ordering flips"
    else:
        status = f"{configuration_count} configurations, {flip_count} flipped pairs"
    return {
        "configuration_count": configuration_count,
        "configurations": configurations,
        "flip_count": flip_count,
        "flipped_pairs": flipped_pairs,
        "status": status,
    }
