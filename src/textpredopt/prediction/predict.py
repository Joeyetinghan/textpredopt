"""Prediction record generation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import SupportsFloat

from numpy.typing import NDArray

from textpredopt.benchmark.schemas import PredictionRecord
from textpredopt.prediction.features import FeatureTable
from textpredopt.prediction.output_domains import TargetDomainPolicy


def build_prediction_records(
    *,
    feature_table: FeatureTable,
    predictions: Sequence[Sequence[SupportsFloat]] | NDArray,
    predictor_id: str,
    seed: int,
    raw_predictions: Sequence[Sequence[SupportsFloat]] | NDArray | None = None,
    output_policy: TargetDomainPolicy | None = None,
    projection_counts: tuple[int, ...] | None = None,
) -> list[PredictionRecord]:
    output: list[PredictionRecord] = []
    for row_index, (instance_id, sku_id) in enumerate(feature_table.row_keys):
        values = predictions[row_index]
        raw_values = None if raw_predictions is None else raw_predictions[row_index]
        if output_policy is not None and raw_values is None:
            raise ValueError("Shared target-domain records require raw predictions")
        projection_count = (
            0 if projection_counts is None else int(projection_counts[row_index])
        )
        output.append(
            PredictionRecord(
                instance_id=instance_id,
                sku_id=sku_id,
                predictor_id=predictor_id,
                quantiles={"q10": float(values[0]), "q50": float(values[1]), "q90": float(values[2])},
                split=feature_table.splits[row_index],
                seed=seed,
                raw_quantiles=(
                    None
                    if raw_values is None
                    else {
                        "q10": float(raw_values[0]),
                        "q50": float(raw_values[1]),
                        "q90": float(raw_values[2]),
                    }
                ),
                output_policy_id=(
                    None if output_policy is None else output_policy.policy_id
                ),
                projection_count=projection_count,
            )
        )
    return output


def build_probability_records(
    *,
    feature_table: FeatureTable,
    probabilities: Iterable[SupportsFloat],
    predictor_id: str,
    seed: int,
    raw_probabilities: Sequence[SupportsFloat] | NDArray | None = None,
    output_policy: TargetDomainPolicy | None = None,
    projection_counts: tuple[int, ...] | None = None,
) -> list[PredictionRecord]:
    """Build explicit ``binary_probability`` records.

    Quantile fields are intentionally never populated by this branch.  When a
    shared target policy is present, callers provide both the raw scalar and
    projected scalar along with one changed-value count per row.
    """

    values = list(probabilities)
    if len(values) != len(feature_table.row_keys):
        raise ValueError("probabilities must align with feature-table rows")
    if raw_probabilities is not None and len(raw_probabilities) != len(values):
        raise ValueError("raw_probabilities must align with probabilities")
    if projection_counts is not None and len(projection_counts) != len(values):
        raise ValueError("projection_counts must align with probabilities")
    if output_policy is None:
        raise ValueError("Probability records require a resolved output policy")
    if raw_probabilities is None:
        raise ValueError("Probability policy records require raw probabilities")
    output: list[PredictionRecord] = []
    for row_index, (instance_id, sku_id) in enumerate(feature_table.row_keys):
        output.append(
            PredictionRecord(
                instance_id=instance_id,
                sku_id=sku_id,
                predictor_id=predictor_id,
                quantiles=None,
                split=feature_table.splits[row_index],
                seed=seed,
                prediction_kind="binary_probability",
                probability=float(values[row_index]),
                raw_probability=float(raw_probabilities[row_index]),
                output_policy=output_policy.identity(),
                probability_projection_count=(
                    0
                    if projection_counts is None
                    else int(projection_counts[row_index])
                ),
            )
        )
    return output


__all__ = ["build_prediction_records", "build_probability_records"]
