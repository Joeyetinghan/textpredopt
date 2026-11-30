"""Opt-in, private evidence retention for future replay.

This module deliberately stores evidence produced by a future run.  It does
not attempt to recover records from an existing aggregate report.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Sequence


def _json_bytes(payload: Any) -> bytes:
    """Canonical, strict JSON bytes used for every retained artifact."""

    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _prediction_contract(predictions: Sequence[Any]) -> tuple[str, dict[str, Any]]:
    """Derive the retained loss contract from the records being written.

    Evidence paths and caller supplied provenance are deliberately ignored
    here.  A binary record therefore cannot be mislabeled as pinball evidence
    by a stale filename or config field, and a mixed prediction collection is
    rejected before it is persisted.
    """

    if not predictions:
        raise ValueError("Evidence predictions are required to derive the metric")
    kinds = {
        str(getattr(prediction, "prediction_kind", None) or "quantile")
        for prediction in predictions
    }
    if len(kinds) != 1:
        raise ValueError("Evidence predictions cannot mix prediction kinds")
    kind = next(iter(kinds))
    if kind in {"quantile", "quantile_forecast"}:
        return kind, {
            "metric_name": "mean_pinball_loss",
            "target_field": "uncertainty_targets.sku_targets[].realized_demand",
            "units": "task target units; interpret using dataset configuration",
            "aggregation": (
                "arithmetic mean over all SKU-by-quantile losses within each instance"
            ),
            "quantiles": {"q10": 0.1, "q50": 0.5, "q90": 0.9},
        }
    if kind == "binary_probability":
        return kind, {
            "metric_name": "brier_loss",
            "target_field": "uncertainty_targets.sku_targets[].realized_risk_event",
            "units": "squared probability error",
            "aggregation": "arithmetic mean over all SKU event losses within each instance",
        }
    raise ValueError(f"Evidence predictions have unknown prediction kind: {kind!r}")


class EvaluationEvidenceWriter:
    """Write complete candidate-level records for one future multiseed run."""

    def __init__(
        self, root: str | Path, *, source_paths: Sequence[str | Path], run_binding: dict[str, Any]
    ) -> None:
        self.root = Path(root)
        # Refuse before the caller starts generating instances or fitting.
        self.root.mkdir(parents=True, exist_ok=False)
        self._entries: list[dict[str, Any]] = []
        self._keys: set[tuple[int, str, str, str]] = set()
        self._finalized = False
        self._source_paths = [Path(path) for path in source_paths]
        self._source_hashes = self._hash_sources()
        self._run_binding = run_binding

    def _hash_sources(self) -> dict[str, str]:
        return {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self._source_paths
        }

    def write_candidate(
        self,
        *,
        seed: int,
        extractor_id: str,
        candidate_key: str,
        split: str,
        instances: Sequence[Any],
        predictions: Sequence[Any],
        decisions: Sequence[Any],
        losses: Sequence[float],
        grouping: dict[str, Sequence[Any] | None],
        hyperparameters: dict[str, Any],
        selection: dict[str, Any],
        provenance: dict[str, Any],
    ) -> None:
        if self._finalized:
            raise RuntimeError("Evaluation evidence is already finalized")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", split):
            raise ValueError(f"Unsafe evaluation evidence split: {split!r}")
        key = (int(seed), extractor_id, candidate_key, split)
        if key in self._keys:
            raise FileExistsError(f"Duplicate evaluation evidence output: {key!r}")
        if len(instances) != len(decisions) or len(instances) != len(losses):
            raise ValueError("Evidence instance, decision, and loss lengths must match")
        instance_ids = [str(instance.instance_id) for instance in instances]
        if any(instance.split != split for instance in instances):
            raise ValueError("Evidence instances are not in the requested split")
        if len(set(instance_ids)) != len(instance_ids):
            raise ValueError("Evidence instances contain duplicate instance IDs")
        decision_ids = [str(decision.instance_id) for decision in decisions]
        if decision_ids != instance_ids:
            raise ValueError("Evidence decisions are not aligned with instances")
        expected_prediction_keys = [
            (str(instance.instance_id), str(target["sku_id"]))
            for instance in instances
            for target in instance.uncertainty_targets["sku_targets"]
        ]
        prediction_keys = [
            (str(prediction.instance_id), str(prediction.sku_id))
            for prediction in predictions
        ]
        if any(prediction.split != split for prediction in predictions):
            raise ValueError("Evidence predictions are not in the requested split")
        if len(set(expected_prediction_keys)) != len(expected_prediction_keys):
            raise ValueError("Evidence instance/SKU inventory contains duplicates")
        if len(set(prediction_keys)) != len(prediction_keys):
            raise ValueError("Evidence predictions contain duplicate instance/SKU keys")
        if Counter(prediction_keys) != Counter(expected_prediction_keys):
            raise ValueError("Evidence predictions do not match the instance/SKU inventory")
        prediction_kind, loss_contract = _prediction_contract(predictions)
        for name, values in grouping.items():
            if values is not None and len(values) != len(instances):
                raise ValueError(f"Evidence grouping {name!r} length does not match instances")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in losses
        ):
            raise ValueError("Evidence losses must be finite numeric values")
        safe_extractor = _digest(extractor_id)
        safe_candidate = _digest(candidate_key)
        relative = Path("records") / str(seed) / safe_extractor / safe_candidate / f"{split}.json"
        payload = {
            "schema_version": "textpredopt_evaluation_evidence_v1",
            "seed": int(seed),
            "extractor_id": extractor_id,
            "candidate_key": candidate_key,
            "split": split,
            "prediction_kind": prediction_kind,
            "prediction_metric": loss_contract["metric_name"],
            "hyperparameters": hyperparameters,
            "selection": selection,
            "provenance": provenance,
            "instances": [record.to_dict() for record in instances],
            "predictions": [record.to_dict() for record in predictions],
            "decisions": [record.to_dict() for record in decisions],
            "loss": {
                **loss_contract,
                "values": [float(value) for value in losses],
            },
            "grouping": {
                name: (None if values is None else list(values))
                for name, values in grouping.items()
            },
        }
        data = _json_bytes(payload)
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with target.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError:
            raise FileExistsError(f"Evidence path already exists: {relative}") from None
        self._keys.add(key)
        self._entries.append(
            {
                "path": relative.as_posix(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "seed": int(seed),
                "extractor_id": extractor_id,
                "candidate_key": candidate_key,
                "split": split,
            }
        )

    def finalize(
        self,
        *,
        config: dict[str, Any],
        provenance: dict[str, Any],
        report_paths: Sequence[str | Path],
        selection_index: Sequence[dict[str, Any]],
    ) -> Path:
        if self._finalized:
            raise RuntimeError("Evaluation evidence is already finalized")
        if self._hash_sources() != self._source_hashes:
            raise ValueError("Evidence source code changed during the run")
        for item in self._entries:
            target = self.root / item["path"]
            if not target.is_file():
                raise FileNotFoundError(f"Missing evidence record: {item['path']}")
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual != item["sha256"]:
                raise ValueError(f"Evidence SHA-256 mismatch: {item['path']}")
        manifest = {
            "schema_version": "textpredopt_evaluation_evidence_manifest_v1",
            "purpose": "future_run_replay_only",
            "config": config,
            "provenance": provenance,
            "run_binding": {
                **self._run_binding,
                "report_sha256": {
                    str(Path(path)): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                    for path in report_paths
                },
            },
            "source_sha256": self._source_hashes,
            "selection_index": list(selection_index),
            "records": sorted(self._entries, key=lambda item: item["path"]),
            "sha256": {
                item["path"]: item["sha256"]
                for item in sorted(self._entries, key=lambda item: item["path"])
            },
        }
        data = _json_bytes(manifest)
        target = self.root / "MANIFEST.json"
        try:
            with target.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
        except FileExistsError:
            raise FileExistsError("Evidence manifest already exists") from None
        self._finalized = True
        return target
