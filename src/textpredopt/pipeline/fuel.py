"""Load embargoed Fuel Purchase Timing inputs for build and evaluate.

Feature and label files are separate. Build reads only the feature files, and
evaluate can open each split's labels through the corresponding period.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.prediction.boosted import target_free_instances

from ._io import digest
FUEL_INPUTS = "timemmd_energy_paper"
FUEL_FIRST_SEED = 13
FUEL_LAST_SEED = 22

_SPLITS = {"train": "train", "val": "validation", "test_id": "test_id"}
_CONTEXT_FIELDS = (
    "task_type", "horizon_weeks", "label_type", "holding_cost_rate",
    "month", "is_summer_driving_season", "week_of_year",
)
_SKU_FIELDS = (
    "sku_id", "price", "price_mean", "price_std", "holding_cost", "consumption_units",
    "spread_vs_national", "price_lag_0", "price_lag_1", "price_lag_2", "price_lag_3",
    "return_lag_1", "return_lag_2", "return_lag_3",
)
_DIRECT_CONTEXT_FIELDS = (
    "task_type", "anchor_date", "horizon_weeks", "holding_cost_rate", "month",
    "week_of_year", "is_summer_driving_season",
)
_EMPTY_DOCUMENT = TextDocument("embargo-empty-placeholder", "-", "embargo_empty_placeholder")
_EMBARGO_DAYS = 7


def fuel_origin_id(seed: int) -> str:
    """Return the archived origin ID for a paper Fuel seed."""
    if not FUEL_FIRST_SEED <= seed <= FUEL_LAST_SEED:
        raise ValueError("Paper Fuel seeds must be between 13 and 22")
    return f"timemmd_energy_63w_successor_v5e7_o{seed - FUEL_FIRST_SEED + 1:02d}"


def _pinned_rows(path: Path, expected: str) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"Input differs from its manifest hash: {path.name}")
    return [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]


@dataclass(frozen=True)
class EmbargoedFuelPeriod:
    """A paper Fuel origin built locally or loaded from an archived manifest."""

    seed: int
    directory: Path
    label_root: Path | None = None
    task = "timemmd"

    @property
    def unit(self) -> str:
        """Return the one-based Fuel test period number."""
        return str(self.seed - FUEL_FIRST_SEED + 1)

    def _manifest(self) -> dict[str, Any]:
        manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["embargo_days"] != _EMBARGO_DAYS or manifest["informational_only"]
                or manifest["origin_id"] != fuel_origin_id(self.seed)):
            raise ValueError("Expected the primary seven-day embargo Fuel input for this seed")
        return manifest

    def _instances(self, split: str, manifest: dict[str, Any]) -> list[Instance]:
        file_split = _SPLITS[split]
        rows = _pinned_rows(self.directory / "inputs" / f"{file_split}.jsonl",
                            manifest["input_file_sha256"][file_split])
        return [_project(row, split, file_split, manifest["origin_id"]) for row in rows]

    def direct_features(self) -> list[Instance]:
        """Load the test weeks as Direct prompt inputs.

        These keep the decision date and the document count, and a week without
        documents has an empty document list instead of a placeholder.
        """
        manifest = self._manifest()
        rows = _pinned_rows(self.directory / "inputs" / "test_id.jsonl", manifest["input_file_sha256"]["test_id"])
        return [_project(row, "test_id", "test_id", manifest["origin_id"], direct=True) for row in rows]

    def features(self, split: str) -> list[Instance]:
        """Load the pinned, target-free inputs for one split."""
        return target_free_instances(self._instances(split, self._manifest()))

    def labeled(self, split: str) -> list[Instance]:
        """Join the pinned feature rows to labels by instance ID."""
        manifest = self._manifest()
        instances = self._instances(split, manifest)
        file_split = _SPLITS[split]
        if "label_file_sha256" in manifest:
            label_path = self.directory / "labels" / f"{file_split}.jsonl"
            expected = manifest["label_file_sha256"][file_split]
        else:
            if self.label_root is None:
                raise ValueError("Evaluation of archived Fuel inputs requires a label root")
            source = manifest["label_source"]
            relative = Path(source["v4_label_path_template"].format(split=file_split))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Fuel label paths must be relative to the label root")
            label_path = self.label_root / relative
            expected = source["v4_label_file_sha256"][file_split]
        rows = _pinned_rows(label_path, expected)
        labels = {row["instance_id"]: row["uncertainty_targets"] for row in rows if row["split"] == file_split}
        if set(labels) != {item.instance_id for item in instances} or len(labels) != len(rows):
            raise ValueError("Fuel labels do not match the input identities and split")
        for instance in instances:
            instance.uncertainty_targets = labels[instance.instance_id]
        return instances


def _project(row: dict[str, Any], split: str, file_split: str, origin: str, *, direct: bool = False) -> Instance:
    metadata = row["optimization_metadata"]
    if (row["split"] != file_split or row.get("semantic_targets_optional")
            or row.get("uncertainty_targets") or metadata["successor_origin_id"] != origin
            or row["instance_id"] != f"timemmd_energy::{metadata['anchor_week_start']}"):
        raise ValueError("Fuel input has unexpected labels or provenance")
    context = row["structured_covariates"]["context"]
    skus = row["structured_covariates"]["skus"]
    docs = [TextDocument(doc["doc_id"], doc["text"], doc["doc_type"], {"source": doc["metadata"]["source"]})
            for doc in row["text_docs"]]
    structured = {"context": {key: context[key] for key in _CONTEXT_FIELDS},
                  "skus": [{key: sku[key] for key in sorted(_SKU_FIELDS)} for sku in skus]}
    if direct:
        if context["num_text_docs"] != len(docs):
            raise ValueError("Fuel document count differs from the input rows")
        structured["context"] = {key: context[key] for key in _DIRECT_CONTEXT_FIELDS}
        structured["context"]["num_text_docs"] = len(docs)
    instance = Instance(row["instance_id"], split, docs or [_EMPTY_DOCUMENT], structured, None, {},
                        {"sku_params": metadata["sku_params"]})
    if direct:
        # Instance requires one document. The Direct prompt lists none for an empty week.
        instance.text_docs = docs
    return instance
