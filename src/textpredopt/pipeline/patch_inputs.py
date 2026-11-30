"""Read the paper's Patch Prioritization monthly inputs for build and evaluate."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from textpredopt.harness.schemas import Instance
from textpredopt.prediction.capacity_protocol import origin_schedule, shift_month

from ._io import digest

_FIRST_TEST_MONTH = "2025-06"
_N_PERIODS = 9
_FIRST_SEED = 13


def _pinned_file(path: Path, pin: Mapping[str, Any]) -> bytes:
    raw = path.read_bytes()
    if len(raw) != int(pin["bytes"]) or digest(raw) != pin["sha256"]:
        raise ValueError(f"File differs from its manifest hash: {path.name}")
    return raw


@dataclass(frozen=True)
class PatchMonth:
    """One target-free decision cohort with its cost parameters and outcomes."""

    directory: Path
    unit: str
    include_direct: bool = True
    task = "cyberpatch"
    dataset = "monthly"

    @property
    def seed(self) -> int:
        """Return its selection seed for the registered test months."""
        months = [shift_month(_FIRST_TEST_MONTH, index) for index in range(_N_PERIODS)]
        return _FIRST_SEED + months.index(self.unit)

    @property
    def split(self) -> str:
        """Return the split used in the inference bundle."""
        return "train" if self.unit < _FIRST_TEST_MONTH else "test_id"

    @property
    def request_splits(self) -> dict[str, tuple[str, ...]]:
        """Extract every required cohort. Direct requests target test months."""
        return {"pred": (self.split,), "dec": (self.split,),
                "direct": ("test_id",) if self.include_direct and self.split == "test_id" else ()}

    @cached_property
    def _pins(self) -> dict[str, Any]:
        return json.loads((self.directory / "execution-manifest-v5.json").read_text(encoding="utf-8"))["pins"]

    @cached_property
    def _instances(self) -> tuple[Instance, ...]:
        path = self.directory / "decision-inputs-v1" / f"inputs-{self.unit}.jsonl"
        raw = _pinned_file(path, self._pins["decision_inputs"][self.unit])
        instances = []
        for line in raw.splitlines():
            row = json.loads(line)
            if row.get("uncertainty_targets") or row.get("semantic_targets_optional"):
                raise ValueError("Patch Prioritization feature rows carry outcomes")
            sku = row["structured_covariates"]["skus"][0]["sku_id"]
            row.update(split=self.split, uncertainty_targets={"sku_targets": [{"sku_id": sku, "realized_risk_event": 0.0}]})
            instances.append(Instance.from_dict(row))
        if not instances or len(self.ids_from(instances)) != len(set(self.ids_from(instances))):
            raise ValueError(f"Empty or duplicate decision inputs for {self.unit}")
        return tuple(instances)

    @staticmethod
    def ids_from(instances: Iterable[Instance]) -> list[str]:
        """Read decision item IDs in input order."""
        return [str(item.structured_covariates["skus"][0]["sku_id"]) for item in instances]

    def features(self, split: str) -> tuple[Instance, ...]:
        """Return the target-free rows for this cohort."""
        if split != self.split:
            raise ValueError(f"{self.unit} belongs to {self.split}, got {split}")
        return self._instances

    def labeled(self, split: str) -> list[Instance]:
        """Load this cohort with outcomes joined by item ID."""
        from dataclasses import replace

        instances = self.features(split)
        return [replace(instance, uncertainty_targets={"sku_targets": [
            {"sku_id": item_id, "realized_risk_event": self.events[item_id]}]})
                for instance, item_id in zip(instances, self.ids_from(instances), strict=True)]

    @cached_property
    def events(self) -> dict[str, float]:
        """Read the verified outcomes for this month."""
        path = self.directory / "decision-labels-v1" / f"labels-{self.unit}.json"
        raw = _pinned_file(path, self._pins["labels"][self.unit])
        labels = json.loads(raw)["events"]
        if labels.keys() != set(self.ids_from(self._instances)) or any(value not in (0, 1) for value in labels.values()):
            raise ValueError(f"Invalid labels for {self.unit}")
        return {key: float(value) for key, value in labels.items()}

    @cached_property
    def costs(self) -> dict[str, dict[str, float]]:
        """Return the month-specific solver costs in decision-item order."""
        costs = {}
        for item_id, item in zip(self.ids_from(self._instances), self._instances, strict=True):
            values = item.optimization_metadata["sku_params"][0]
            costs[item_id] = {key: float(values.get(key, 0.0)) for key in
                              ("loss_if_exploited", "residual_loss_if_patched", "patch_cost", "wait_cost")}
        return costs


def patch_periods(directory: Path, seeds: Iterable[int], *, for_build: bool = False) -> list[PatchMonth]:
    """Translate rolling seeds into test months and include fitting months for build."""
    tests = set()
    for seed in seeds:
        if not _FIRST_SEED <= seed < _FIRST_SEED + _N_PERIODS:
            raise ValueError("Monthly Patch Prioritization seeds range from 13 to 21")
        tests.add(shift_month(_FIRST_TEST_MONTH, seed - _FIRST_SEED))
    months = set(tests)
    if for_build:
        for month in tests:
            months.update(origin_schedule(month)["fit_months"])
    return [PatchMonth(directory, month, include_direct=month in tests) for month in sorted(months)]
