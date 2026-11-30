"""Read the paper's Stock Portfolio origin files for build and evaluate.

Build uses the pinned feature rows. Evaluate joins excess-return labels by
row ID and retains the portfolio inputs the solver needs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

from textpredopt.harness.schemas import Instance, TextDocument

from ._io import digest
from .periods import ORIGIN_SEED_OFFSET, STOCK_FIT_SEED

_ORIGIN_COUNT = 48


@dataclass(frozen=True)
class PortfolioPeriod:
    """One origin of the separately staged Stock Portfolio input archive."""

    origin: int
    directory: Path
    task = "stocknet"
    seed = STOCK_FIT_SEED

    @property
    def unit(self) -> str:
        """Return the one-based Stock Portfolio test period number."""
        return str(self.origin)

    @cached_property
    def _payload(self) -> dict[str, Any]:
        filename = f"origin-{self.origin:02d}.json"
        manifest = json.loads((self.directory / "target-free-manifest.json").read_text(encoding="utf-8"))
        pin = next((entry for entry in manifest["target_free_files"] if Path(entry["path"]).name == filename), None)
        raw = (self.directory / "target-free-origins" / filename).read_bytes()
        if pin is None or len(raw) != pin["bytes"] or digest(raw) != pin["sha256"]:
            raise ValueError(f"Stock Portfolio features differ from the manifest: {filename}")
        return json.loads(raw)

    def _instances(self, split: str, labels: dict[str, float] | None = None) -> list[Instance]:
        instances = []
        for row in self._payload["input_rows"][split]:
            row_id, skus = row["row_id"], row["structured_covariates"]["skus"]
            if row["split"] != split or len(skus) != 1 or row.get("uncertainty_targets") or row.get("semantic_targets_optional"):
                raise ValueError(f"Invalid target-free Stock Portfolio row: {row_id}")
            value = labels[row_id] if labels is not None else 0.0
            target = {"sku_id": skus[0]["sku_id"], "realized_return": value, "realized_demand": value,
                      "label_type": "next_day_excess_return",
                      "oracle_quantiles": dict.fromkeys(("q10", "q50", "q90"), value)}
            instances.append(Instance(row_id, split, [TextDocument.from_dict(doc) for doc in row["text_docs"]],
                                      row["structured_covariates"], None, {"sku_targets": [target]}, row["optimization_metadata"]))
        return instances

    def features(self, split: str) -> list[Instance]:
        """Return one split without opening any labels."""
        return self._instances(split)

    def _check_label_pin(self, filename: str, raw: bytes) -> None:
        """Check the label file against the archive manifest's digest, when the manifest records one."""
        manifest = json.loads((self.directory / "target-free-manifest.json").read_text(encoding="utf-8"))
        pin = next((entry for entry in manifest.get("label_files", ()) if Path(entry["path"]).name == filename), None)
        if pin is not None and digest(raw) != pin["sha256"]:
            raise ValueError(f"Stock Portfolio labels differ from the manifest: {filename}")

    def labeled(self, split: str) -> list[Instance]:
        """Join exactly the labels for this origin and split."""
        prefix = self._payload["origin_id"] + ":"
        labels = {}
        path = self.directory / "private-labels" / f"{split}.jsonl"
        raw = path.read_bytes()
        self._check_label_pin(path.name, raw)
        for row in map(json.loads, filter(str.strip, raw.decode("utf-8").splitlines())):
            row_id = row["row_id"]
            if row_id.startswith(prefix):
                value = float(row["label"])
                if row_id in labels or not math.isfinite(value):
                    raise ValueError(f"Invalid Stock Portfolio label: {row_id}")
                labels[row_id] = value
        expected = [row["row_id"] for row in self._payload["input_rows"][split]]
        if labels.keys() != set(expected) or len(expected) != len(labels):
            raise ValueError(f"Stock Portfolio labels do not match origin {self.origin}, {split}")
        return self._instances(split, labels)


def open_portfolio_period(directory: Path, seed: int) -> PortfolioPeriod:
    """Resolve a paper Stock Portfolio origin from its CLI seed."""
    origin = seed - ORIGIN_SEED_OFFSET
    if not 1 <= origin <= _ORIGIN_COUNT:
        raise ValueError("Stock Portfolio seeds for archived origins range from 13 to 60")
    return PortfolioPeriod(origin, directory)
