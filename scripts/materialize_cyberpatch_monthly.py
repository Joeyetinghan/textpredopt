#!/usr/bin/env python3
"""Build the paper's monthly Patch Prioritization inputs from a staged crawl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT, _ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from textpredopt.harness.config import data_root  # noqa: E402
from textpredopt.pipeline._io import digest  # noqa: E402
from textpredopt.pipeline.periods import MONTHLY_PATCH_INPUTS  # noqa: E402
from textpredopt.prediction import capacity_protocol as capacity  # noqa: E402
from textpredopt.structures.capacity_knapsack import DEFAULT_MAX_DP_CELLS, dp_size  # noqa: E402
from textpredopt.tools import cyberpatch_decision_builder_v2 as replay  # noqa: E402

_FORBIDDEN = ("uncertainty_targets", "realized", "kev_date", "oracle", "sku_targets")


def _write(path: Path, payload: str, root: Path) -> dict[str, Any]:
    data = payload.encode("utf-8")
    path.write_bytes(data)
    return {"path": path.relative_to(root).as_posix(), "bytes": len(data), "sha256": digest(data)}


def _split_row(row: dict[str, Any]) -> tuple[dict[str, Any], str, float]:
    target, = row["uncertainty_targets"]["sku_targets"]
    sku, = row["structured_covariates"]["skus"]
    params, = row["optimization_metadata"]["sku_params"]
    item = str(sku["sku_id"])
    event = target["realized_risk_event"]
    if item != target["sku_id"] or item != params["sku_id"] or event not in (0, 1):
        raise ValueError(f"Invalid Patch joins or event for {item}")
    features = {key: value for key, value in row.items() if key != "uncertainty_targets"}
    if features.get("semantic_targets_optional") or any(
        fragment in path.split(".")[-1].lower()
        for path in replay.iter_field_paths(features) for fragment in _FORBIDDEN
    ):
        raise ValueError(f"Label-like field in Patch input for {item}")
    return features, item, float(event)


def materialize(source: Path, output: Path) -> Path:
    """Replay publication-time fields and publish separate input and label pins."""
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    snapshot = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    window = snapshot["nvd_publication_window"]
    if window["start"] > f"{replay.FIRST_MONTH}-01" or window["end"] < capacity.month_end(
        replay.LAST_COMPLETE_MONTH
    ).isoformat():
        raise ValueError("The NVD crawl does not cover the monthly Patch schedule")
    inputs = replay.load_inputs(source, archived=False)
    if len(inputs.nvd_records) >= int(snapshot["nvd_record_limit"]):
        raise ValueError("The NVD crawl reached its record limit")
    result = replay.build_from_inputs(inputs, budget_fraction=capacity.PRIMARY_FRACTION)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cyberpatch-", dir=output.parent) as temporary:
        root = Path(temporary) / "monthly"
        features = root / "decision-inputs-v1"
        labels = root / "decision-labels-v1"
        features.mkdir(parents=True)
        labels.mkdir()
        pins: dict[str, dict[str, Any]] = {"decision_inputs": {}, "labels": {}}
        for month, pool in result["pools"].items():
            if not pool:
                raise ValueError(f"Missing Patch decision cohort for {month}")
            costs = [row["optimization_metadata"]["sku_params"][0]["patch_cost"] for row in pool]
            if dp_size(costs, capacity.PRIMARY_FRACTION)["dp_cells"] >= DEFAULT_MAX_DP_CELLS:
                raise ValueError(f"Exact capacity solver size limit reached for {month}")
            lines, events = [], {}
            for row in pool:
                feature, item, event = _split_row(row)
                if item in events:
                    raise ValueError(f"Duplicate item in {month}: {item}")
                events[item] = event
                lines.append(json.dumps(feature, sort_keys=True, allow_nan=False))
            pins["decision_inputs"][month] = _write(
                features / f"inputs-{month}.jsonl", "\n".join(lines) + "\n", root
            )
            label_doc = {"schema": "cyberpatch_decision_v3_labels_v1", "month": month,
                         "label_type": replay.LABEL_TYPE, "horizon_days": capacity.HORIZON_DAYS,
                         "events": events}
            pins["labels"][month] = _write(
                labels / f"labels-{month}.json", json.dumps(label_doc, sort_keys=True) + "\n", root
            )
        manifest = {
            "schema": "textpredopt_public_monthly_patch_v1",
            "settings": {"budget_fraction": capacity.PRIMARY_FRACTION, "selection": "validation_loss"},
            "origin_schedules": {month: capacity.origin_schedule(month) for month in replay.REGISTERED_TEST_MONTHS},
            "source_pins": inputs.source_pins,
            "pins": pins,
        }
        filename = "execution-manifest-v5.json"
        _write(root / filename, json.dumps(manifest, indent=2, sort_keys=True) + "\n", root)
        root.rename(output)
    return output / filename


def main(argv: list[str] | None = None) -> int:
    """Build monthly inputs using paths relative to the configured data root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=data_root() / "cyberpatch")
    parser.add_argument("--output", type=Path, default=data_root() / MONTHLY_PATCH_INPUTS)
    args = parser.parse_args(argv)
    print(materialize(args.source, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
