"""Feature assembly for pooled quantile prediction."""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

import numpy as np

from textpredopt.benchmark.schemas import (
    ExtractionRecord,
    Instance,
    flatten_features,
)
from textpredopt.compat import dataclass

#: Column prefix for the pairwise interaction block. The block is built from the
#: ``group_or_item_effects`` entry of the DemandShift extraction schema crossed
#: with a SKU's ``category`` and ``base_demand``, so it is empty for domains
#: whose extractions do not carry that entry (CyberActWait, TimeMMD) and for
#: DemandShift arms that extract no semantics (``structured_only``, ``tfidf``).
INTERACTION_PREFIX = "interact::"


@dataclass(slots=True)
class FeatureTable:
    """Row keys, splits, feature names and matrix for one feature-building pass."""
    row_keys: list[tuple[str, str]]
    splits: list[str]
    feature_names: list[str]
    feature_dicts: list[dict[str, float]]
    matrix: np.ndarray
    realized: np.ndarray
    oracle_quantiles: np.ndarray


class DictVectorizerLite:
    """Minimal deterministic dict vectorizer."""

    def __init__(self) -> None:
        self.feature_names_: list[str] = []
        self.index_: dict[str, int] = {}

    def fit(self, rows: list[dict[str, float]]) -> "DictVectorizerLite":
        names = sorted({name for row in rows for name in row})
        self.feature_names_ = names
        self.index_ = {name: index for index, name in enumerate(names)}
        return self

    def transform(self, rows: list[dict[str, float]]) -> np.ndarray:
        matrix = np.zeros((len(rows), len(self.feature_names_)), dtype=float)
        for row_index, row in enumerate(rows):
            for name, value in row.items():
                column_index = self.index_.get(name)
                if column_index is not None:
                    matrix[row_index, column_index] = float(value)
        return matrix


def _targets_by_sku(instance: Instance) -> dict[str, dict[str, Any]]:
    return {item["sku_id"]: item for item in instance.uncertainty_targets["sku_targets"]}


#: Context keys that describe the evaluation rather than the world, and must
#: never reach a model. `split_semantic` names the split an instance sits in,
#: which is the answer to a question the benchmark asks; a date-valued key
#: one-hots to a column per instance that no evaluation row can ever match.
EXCLUDED_CONTEXT_KEYS = frozenset({"split_semantic"})

#: Context keys whose string values are dates. One-hot encoding these puts one
#: dead column in the fitted vocabulary per distinct training date and matches
#: nothing at evaluation time.
DATE_VALUED_CONTEXT_SUFFIX = "_date"


def _model_context_features(
    instance: Instance, context_fields: Collection[str] | None = None
) -> dict[str, float]:
    """Return the context features a model may see.

    Two families are withheld. `split_semantic` states which split the instance
    belongs to, so a model that reads it is reading the experiment design; it is
    also constant across training and out of vocabulary at evaluation, so it
    trains an intercept that then vanishes. Date-valued keys one-hot to a column
    per distinct date, none of which an evaluation row can match, and together
    the two families accounted for 656 of 3,682 fitted columns on the
    CyberActWait cell -- 17.8% of the feature space, nonzero on 0% of evaluation
    rows.

    A configured field list further limits which context keys are flattened.
    """

    context = instance.structured_covariates.get("context", {})
    kept = {
        key: value
        for key, value in context.items()
        if (context_fields is None or key in context_fields)
        and key not in EXCLUDED_CONTEXT_KEYS
        and not (isinstance(value, str) and key.endswith(DATE_VALUED_CONTEXT_SUFFIX))
    }
    return flatten_features(kept, prefix="context")


def _rows_from_instance(
    instance: Instance,
    extraction: ExtractionRecord | None,
    *,
    interactions: bool,
    context_fields: Collection[str] | None,
) -> tuple[list[tuple[str, str]], list[dict[str, float]], list[float], list[list[float]], list[str]]:
    extraction_features = flatten_features(extraction.features) if extraction is not None else {}
    # A label-free view (empty uncertainty_targets) yields NaN in the realized and oracle columns. No feature
    # column reads these targets; a view that carries targets takes the unchanged path below.
    has_targets = bool(instance.uncertainty_targets)
    targets = _targets_by_sku(instance) if has_targets else {}
    context_features = _model_context_features(instance, context_fields)
    row_keys: list[tuple[str, str]] = []
    row_features: list[dict[str, float]] = []
    realized: list[float] = []
    oracle_quantiles: list[list[float]] = []
    splits: list[str] = []
    for sku in instance.structured_covariates["skus"]:
        sku_id = str(sku["sku_id"])
        target = targets[sku_id] if has_targets else None
        feature_row = {}
        feature_row.update(context_features)
        feature_row.update(flatten_features(sku, prefix="sku"))
        for name, value in extraction_features.items():
            feature_row[f"extract::{name}"] = value
        if interactions and extraction is not None:
            effects = extraction.features.get("group_or_item_effects")
            if isinstance(effects, dict):
                category = str(sku.get("category", ""))
                base_demand = float(sku.get("base_demand", 0.0))
                for effect_category, effect_value in sorted(effects.items()):
                    if not isinstance(effect_value, (int, float)) or isinstance(effect_value, bool):
                        continue
                    bound_effect = float(effect_value) * float(category == str(effect_category))
                    feature_row[
                        f"{INTERACTION_PREFIX}eff_x_cat.{effect_category}"
                    ] = bound_effect
                    feature_row[
                        f"{INTERACTION_PREFIX}eff_x_cat_x_base.{effect_category}"
                    ] = bound_effect * base_demand
        row_keys.append((instance.instance_id, sku_id))
        row_features.append(feature_row)
        if target is None:
            realized.append(float("nan"))
            oracle_quantiles.append([float("nan")] * 3)
        else:
            realized.append(float(target["realized_demand"]))
            oracle = target["oracle_quantiles"]
            oracle_quantiles.append([float(oracle["q10"]), float(oracle["q50"]), float(oracle["q90"])])
        splits.append(instance.split)
    return row_keys, row_features, realized, oracle_quantiles, splits


def build_feature_table(
    instances: list[Instance],
    extractions: list[ExtractionRecord] | None,
    vectorizer: DictVectorizerLite | None = None,
    *,
    interactions: bool = False,
    context_fields: Collection[str] | None = None,
    feature_policy: Any | None = None,
    feature_state: Any | None = None,
) -> tuple[FeatureTable, DictVectorizerLite]:
    """Build a table, optionally through a fitted train-only feature policy.

    The native table can restrict context to the configured fields.
    An opt-in policy must be supplied with its serialized/fitted state; it is
    responsible for freezing the feature names and train-derived vocabularies
    before this function is called on validation or test instances.
    """

    if (feature_policy is None) != (feature_state is None):
        raise ValueError("feature_policy and feature_state must be supplied together")
    if feature_policy is not None:
        if vectorizer is not None:
            raise ValueError("A policy-owned feature table cannot accept a second vectorizer")
        table = feature_policy.transform(
            instances,
            extractions,
            feature_state,
            interactions=interactions,
        )
        return table, feature_policy.vectorizer(feature_state)
    failed_extractions = [
        record.instance_id
        for record in extractions or []
        if not record.parse_ok
    ]
    if failed_extractions:
        preview = ", ".join(failed_extractions[:3])
        suffix = "" if len(failed_extractions) <= 3 else ", ..."
        raise ValueError(
            "Cannot build a predictor feature table from failed extraction "
            f"records ({preview}{suffix}); neutral failure vectors are not "
            "valid forecasts"
        )
    extraction_map = {record.instance_id: record for record in extractions or []}
    row_keys: list[tuple[str, str]] = []
    feature_rows: list[dict[str, float]] = []
    realized: list[float] = []
    oracle_quantiles: list[list[float]] = []
    splits: list[str] = []
    for instance in instances:
        instance_rows = _rows_from_instance(
            instance,
            extraction_map.get(instance.instance_id),
            interactions=interactions,
            context_fields=context_fields,
        )
        row_keys.extend(instance_rows[0])
        feature_rows.extend(instance_rows[1])
        realized.extend(instance_rows[2])
        oracle_quantiles.extend(instance_rows[3])
        splits.extend(instance_rows[4])
    vectorizer = vectorizer or DictVectorizerLite().fit(feature_rows)
    matrix = vectorizer.transform(feature_rows)
    return (
        FeatureTable(
            row_keys=row_keys,
            splits=splits,
            feature_names=list(vectorizer.feature_names_),
            feature_dicts=feature_rows,
            matrix=matrix,
            realized=np.asarray(realized, dtype=float),
            oracle_quantiles=np.asarray(oracle_quantiles, dtype=float),
        ),
        vectorizer,
    )
