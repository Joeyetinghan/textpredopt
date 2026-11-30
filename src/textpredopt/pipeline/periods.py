"""Resolve input splits for build and evaluate. Run consumes only the built requests.

Inventory Planning uses generated seeds. Fuel Purchase Timing uses embargoed
inputs. Retail Assortment and Stock Portfolio use staged rolling inputs. Patch
Prioritization uses monthly cohorts for its forward validation folds.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

from textpredopt.harness.config import data_root
from textpredopt.harness.schemas import Instance
from textpredopt.prediction.boosted import target_free_instances
from textpredopt.prediction.predictor_check_v1 import scrub_target_text

from ._io import digest, json_rows, json_text
from .fuel import FUEL_INPUTS, EmbargoedFuelPeriod, fuel_origin_id
from .patch_inputs import PatchMonth, patch_periods

INVENTORY_INPUTS = "demandshift_inventory_v2_fresh_generator32_v1/materialized"
InventoryIdConvention = Literal["hashed", "long", "materialized", "registered-no-text"]
_INVENTORY_FEATURE_ID_PREFIX = "demandshift_inventory_v2_public_decision_inputs_v1"
_INVENTORY_NO_TEXT_SEED_7_RUN = "b34864541006281782848c7d"
MONTHLY_PATCH_INPUTS = "cyberpatch_monthly"
ROLLING_INPUTS = {
    "amazon": ("amazon_assortment_rolling", "amazon_reviews"),
    "stocknet": ("stocknet_portfolio_rolling", "stocknet"),
}
ORIGIN_SEED_OFFSET = 12
STOCK_FIT_SEED = 13
_STOCK_CONTEXT_FIELDS = frozenset({
    "task_type", "horizon_days", "label_type", "num_text_docs", "target_weekday", "split_semantic",
})
_STOCK_SKU_FIELDS = frozenset({
    "sku_id", "sector", "return_lag_1", "return_lag_5", "return_lag_20",
    "realized_volatility_20", "volume_zscore_20",
})
STOCK_PROMPT_EXCLUSIONS = frozenset({
    "assets", "group_size", "covariance_assets", "covariance_observations",
    "covariance_start_date", "covariance_end_date", "covariance_row", "covariance",
    "covariance_matrix", "previous_weight", "previous_weights",
})


class Period(Protocol):
    """Labeled fitting splits and a separate entry point for model-facing inputs."""

    task: str
    unit: str
    seed: int

    def labeled(self, split: str) -> Sequence[Instance]:
        """Load outcomes for this split. The evaluator opens test labels after prediction."""

    def features(self, split: str) -> Sequence[Instance]:
        """Return the split with outcome fields removed or replaced by placeholders."""


@dataclass(frozen=True)
class MaterializedPeriod:
    """A test period stored as train, val, and test_id Instance JSONL files."""

    task: str
    unit: str
    seed: int
    directory: Path

    def _path(self, split: str) -> Path:
        if split not in ("train", "val", "test_id"):
            raise ValueError(f"Unknown split: {split}")
        return self.directory / f"{split}.jsonl"

    def labeled(self, split: str) -> list[Instance]:
        """Load the materializer's labeled rows for a split."""
        return [self._project(Instance.from_dict(row)) for row in json_rows(self._path(split))]

    def features(self, split: str) -> list[Instance]:
        """Read covariates and text with inline outcomes scrubbed before parsing."""
        with self._path(split).open(encoding="utf-8") as stream:
            instances = []
            for line in stream:
                if line.strip():
                    row = json.loads(scrub_target_text(line))
                    row.update(semantic_targets_optional=None, uncertainty_targets={})
                    instances.append(self._project(Instance.from_dict(row)))
        return target_free_instances(instances)

    def _project(self, instance: Instance) -> Instance:
        if self.task == "stocknet":
            return replace(instance, structured_covariates=_stock_covariates(instance))
        return instance


def _stock_covariates(instance: Instance) -> dict[str, object]:
    """Project Stock covariates onto the archived context and asset fields."""
    covariates = instance.structured_covariates
    return {
        "context": {key: value for key, value in covariates.get("context", {}).items() if key in _STOCK_CONTEXT_FIELDS},
        "skus": [{key: value for key, value in sku.items() if key in _STOCK_SKU_FIELDS}
                 for sku in covariates["skus"]],
    }


def prompt_view(task: str, instance: Instance) -> Instance:
    """Remove labels from all prompt inputs and hide Stock Portfolio solver internals."""
    metadata = dict(instance.optimization_metadata)
    covariates = instance.structured_covariates
    if task == "stocknet":
        metadata = {key: value for key, value in metadata.items() if key not in STOCK_PROMPT_EXCLUSIONS}
        covariates = _stock_covariates(instance)
    return replace(instance, semantic_targets_optional=None, uncertainty_targets={},
                   optimization_metadata=metadata, structured_covariates=covariates)


def public_decision_inputs(
    rows: Iterable[Instance], family: str, seed: int, *, id_convention: InventoryIdConvention | None = None,
) -> list[Instance]:
    """Add capacity, price, cost, and salvage value to Inventory predictor features.

    Predictor inputs default to hashed identifiers for linear and long identifiers for boosted.
    Evaluation passes the identifier convention of the published run. The registered linear No-text
    evaluation uses its archived run prefix on seed 7 and hashed identifiers on the other seeds.
    Prompts and replies use the unmodified instances.
    """
    if id_convention is None:
        id_convention = "hashed" if family == "linear" else "long"
    result = []
    for item in rows:
        covariates = item.structured_covariates
        metadata = item.optimization_metadata
        params = {p["sku_id"]: p for p in metadata["sku_params"]}
        skus = [{**sku, **{"public_" + k: float(params[sku["sku_id"]][k])
                            for k in ("sell_price", "unit_cost", "salvage_value")}}
                for sku in covariates["skus"]]
        context = {**covariates["context"], "public_decision_capacity": float(metadata["capacity"])}
        identity = item.instance_id
        if id_convention != "materialized":
            identity = f"demandshift_inventory_v2_public_parity_v1_seed_{seed:02d}::seed-{seed}::{item.split}::{identity}"
        if id_convention == "registered-no-text" and seed == 7:
            identity = f"{_INVENTORY_FEATURE_ID_PREFIX}::{_INVENTORY_NO_TEXT_SEED_7_RUN}::{item.split}::{identity}"
        elif id_convention in ("hashed", "registered-no-text"):
            key = json_text({"seed": seed, "split": item.split, "source_id": identity})
            identity = f"{_INVENTORY_FEATURE_ID_PREFIX}::s{seed:02d}::{item.split}::{digest(key.encode())[:16]}"
        result.append(replace(item, instance_id=identity,
                              structured_covariates={**covariates, "context": context, "skus": skus}))
    return result


def open_period(
    task: str, seed: int, *, directory: Path | None = None, label_root: Path | None = None,
) -> MaterializedPeriod | PatchMonth | EmbargoedFuelPeriod:
    """Locate the requested period, or use its explicit directory of split files.

    ``label_root`` resolves the relative label paths of an archived Fuel manifest.
    """
    unit = str(seed - ORIGIN_SEED_OFFSET) if task in ("timemmd", "stocknet") else str(seed)
    fit_seed = STOCK_FIT_SEED if task == "stocknet" else seed
    if directory is not None:
        return MaterializedPeriod(task, unit, fit_seed, directory)
    if task == "timemmd":
        return EmbargoedFuelPeriod(seed, data_root() / FUEL_INPUTS / fuel_origin_id(seed), label_root)
    if task == "cyberpatch":
        return patch_periods(data_root() / MONTHLY_PATCH_INPUTS, [seed])[0]
    if task == "demandshift":
        default = data_root() / INVENTORY_INPUTS / f"seed-{seed:02d}"
    else:
        dataset, source = ROLLING_INPUTS[task]
        relative = Path(dataset) / f"s{seed}" / "instances"
        default = data_root() / relative
        if not default.is_dir():
            default = data_root() / source / relative
    return MaterializedPeriod(task, unit, fit_seed, default)
