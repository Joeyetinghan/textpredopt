"""Materialize Time-MMD Energy on quarterly rolling origins.

Each origin contains thirteen consecutive anchor weeks. The provider is fit on
the preceding 156 training weeks and 26 validation weeks. The ten most recent
non-overlapping origins are written under seeds 13 through 22, so a multiseed
run evaluates non-overlapping chronological test blocks rather than repeated
samples from one fixed split.

The script performs no network access and no representation extraction. It
only reads staged Time-MMD CSV files and writes materialized instance JSONL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import fields
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPOSITORY_ROOT, _REPOSITORY_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from textpredopt.benchmark.config import (  # noqa: E402
    expand_config_values,
    load_config,
    manifest_safe_path,
)
from textpredopt.benchmark.io import write_json, write_jsonl  # noqa: E402
from textpredopt.benchmark.registry import VALID_SPLITS  # noqa: E402
from textpredopt.adapters.timemmd_energy import TimeMMDEnergyProvider  # noqa: E402


DEFAULT_ORIGINS = 10
DEFAULT_SEED_START = 13
DEFAULT_TRAIN_WEEKS = 156
DEFAULT_VALIDATION_WEEKS = 26
DEFAULT_TEST_WEEKS = 13

ROLLING_SPLIT_SEMANTICS: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "test_id": "test_future",
    "test_ood_style": "test_future",
    "test_ood_regime": "test_future",
}


def _build_provider(dataset_config: dict[str, Any]) -> TimeMMDEnergyProvider:
    """Build the adapter while ignoring materializer-only config fields."""

    names = {
        item.name
        for item in fields(TimeMMDEnergyProvider)
        if item.name != "_metadata"
    }
    kwargs = {name: dataset_config[name] for name in names if name in dataset_config}
    return TimeMMDEnergyProvider(**kwargs)


def _anchor_date(instance: Any) -> str:
    return str(instance.structured_covariates["context"]["anchor_date"])



def _source_week_start(instance: Any) -> date:
    context = instance.structured_covariates["context"]
    value = context.get("anchor_week_start", instance.optimization_metadata.get("anchor_week_start"))
    if value is None:
        raise ValueError(f"Instance {instance.instance_id} has no source-week date")
    return date.fromisoformat(str(value))


def _validate_consecutive_source_weeks(rows: list[Any]) -> None:
    weeks = [_source_week_start(row) for row in rows]
    if any((right - left).days != 7 for left, right in zip(weeks, weeks[1:])):
        raise ValueError("Rolling history and test must contain consecutive source calendar weeks")


def _target_date(instance: Any) -> str:
    targets = instance.uncertainty_targets["sku_targets"]
    if not targets:
        raise ValueError(f"Instance {instance.instance_id} has no targets")
    dates = {str(target["target_end"]) for target in targets}
    if len(dates) != 1:
        raise ValueError(f"Instance {instance.instance_id} has inconsistent target dates")
    return dates.pop()


def _sort_key(instance: Any) -> tuple[str, str]:
    return _anchor_date(instance), str(instance.instance_id)


def _enumerate_eligible(dataset_config: dict[str, Any], seed: int) -> list[Any]:
    """Build every eligible anchor week in chronological order."""

    config = dict(dataset_config)
    config.update(
        {
            "split_sizes": {
                "train": 1_000_000,
                "val": 0,
                "test_id": 0,
                "test_ood_style": 0,
                "test_ood_regime": 0,
            },
            "min_anchor_date": None,
            "max_anchor_date": None,
            "max_instances": None,
        }
    )
    rows = sorted(_build_provider(config).build_all(seed=seed)["train"], key=_sort_key)
    anchors = [_anchor_date(row) for row in rows]
    if not rows:
        raise ValueError("No eligible Time-MMD Energy anchor weeks are available")
    if anchors != sorted(set(anchors)):
        raise ValueError("Eligible Time-MMD Energy anchors are not distinct and ordered")
    return rows


def select_origin_blocks(
    eligible: list[Any], *, origins: int, history_weeks: int, test_weeks: int
) -> list[list[Any]]:
    """Select the most recent non-overlapping test blocks with enough history."""

    origin_count = int(origins)
    history = int(history_weeks)
    test = int(test_weeks)
    if origin_count <= 0 or history <= 0 or test <= 0:
        raise ValueError("origins, history_weeks and test_weeks must be positive")
    test_total = origin_count * test
    first_test = len(eligible) - test_total
    if first_test < history:
        raise RuntimeError(
            f"Need {history + test_total} eligible weeks for {origin_count} origins, "
            f"but only {len(eligible)} are available"
        )
    _validate_consecutive_source_weeks(eligible[first_test - history :])
    return [
        eligible[first_test + index * test : first_test + (index + 1) * test]
        for index in range(origin_count)
    ]


def _split_ranges(instances_by_split: dict[str, list[Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for split in VALID_SPLITS:
        rows = instances_by_split[split]
        anchors = [_anchor_date(row) for row in rows]
        targets = [_target_date(row) for row in rows]
        result[split] = {
            "count": len(rows),
            "min_anchor_date": min(anchors) if anchors else None,
            "max_anchor_date": max(anchors) if anchors else None,
            "min_target_date": min(targets) if targets else None,
            "max_target_date": max(targets) if targets else None,
        }
    return result


def validate_origin(
    instances_by_split: dict[str, list[Any]],
    *,
    train_weeks: int,
    validation_weeks: int,
    test_weeks: int,
    label_observation_date: str,
) -> dict[str, Any]:
    """Check counts, chronology, document timing and target observation bounds."""

    expected = {
        "train": int(train_weeks),
        "val": int(validation_weeks),
        "test_id": int(test_weeks),
        "test_ood_style": 0,
        "test_ood_regime": 0,
    }
    observed = {split: len(instances_by_split[split]) for split in VALID_SPLITS}
    if observed != expected:
        raise ValueError(f"Rolling origin split counts are {observed}, expected {expected}")

    all_ids = [
        str(row.instance_id)
        for split in VALID_SPLITS
        for row in instances_by_split[split]
    ]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("A rolling origin contains duplicate instance IDs")

    _validate_consecutive_source_weeks([
        row for split in ("train", "val", "test_id")
        for row in instances_by_split[split]
    ])
    ranges = _split_ranges(instances_by_split)
    if not (
        ranges["train"]["max_anchor_date"] < ranges["val"]["min_anchor_date"]
        and ranges["val"]["max_anchor_date"] < ranges["test_id"]["min_anchor_date"]
    ):
        raise ValueError("Train, validation and test anchors are not strictly ordered")
    if not (
        ranges["train"]["max_target_date"] <= ranges["val"]["min_anchor_date"]
        and ranges["val"]["max_target_date"] <= ranges["test_id"]["min_anchor_date"]
    ):
        raise ValueError(
            "Training labels are not observed by validation or validation labels "
            "are not observed by test"
        )

    target_violations: list[str] = []
    document_violations: list[str] = []
    semantic_violations: list[str] = []
    for split in ("train", "val", "test_id"):
        for row in instances_by_split[split]:
            anchor = _anchor_date(row)
            if not anchor < _target_date(row) <= label_observation_date:
                target_violations.append(str(row.instance_id))
            expected_semantic = ROLLING_SPLIT_SEMANTICS[split]
            if row.structured_covariates["context"].get("split_semantic") != expected_semantic:
                semantic_violations.append(str(row.instance_id))
            for document in row.text_docs:
                latest = document.metadata.get("latest_mentioned_date")
                if latest is not None and str(latest) > anchor:
                    document_violations.append(str(row.instance_id))
    if target_violations:
        raise ValueError("Targets fall outside their observation bound: " + ", ".join(target_violations[:5]))
    if document_violations:
        raise ValueError("Documents mention dates after their anchor: " + ", ".join(document_violations[:5]))
    if semantic_violations:
        raise ValueError("Split semantics are inconsistent: " + ", ".join(semantic_violations[:5]))

    return {
        "split_counts": observed,
        "split_ranges": ranges,
        "duplicate_instance_ids": 0,
        "consecutive_source_calendar_weeks": True,
        "train_val_before_test": True,
        "labels_observed_before_next_split": True,
        "targets_after_anchor_and_observed": True,
        "mentioned_dates_at_or_before_anchor": True,
    }


def _origin_config(
    base_config: dict[str, Any],
    *,
    first_history_anchor: str,
    last_test_anchor: str,
    label_observation_date: str,
    train_weeks: int,
    validation_weeks: int,
    test_weeks: int,
) -> dict[str, Any]:
    config = dict(base_config)
    config.update(
        {
            "split_sizes": {
                "train": int(train_weeks),
                "val": int(validation_weeks),
                "test_id": int(test_weeks),
                "test_ood_style": 0,
                "test_ood_regime": 0,
            },
            "split_semantics": dict(ROLLING_SPLIT_SEMANTICS),
            "min_anchor_date": first_history_anchor,
            "max_anchor_date": last_test_anchor,
            "label_observation_date": label_observation_date,
            "max_instances": None,
        }
    )
    return config


def _national_positive_count(rows: list[Any]) -> int:
    count = 0
    for row in rows:
        targets = [target for target in row.uncertainty_targets["sku_targets"]
                   if target["sku_id"] == "us_national"]
        if len(targets) != 1:
            raise ValueError(f"Instance {row.instance_id} needs exactly one us_national target")
        count += int(targets[0]["realized_risk_event"])
    return count


def _write_origin(
    dataset_config: dict[str, Any],
    *,
    output_dir: Path,
    seed: int,
    origin_index: int,
    origin_count: int,
    test_block: list[Any],
    eligible: list[Any],
    train_weeks: int,
    validation_weeks: int,
    test_weeks: int,
) -> dict[str, Any]:
    first_test_index = next(
        index
        for index, row in enumerate(eligible)
        if _anchor_date(row) == _anchor_date(test_block[0])
    )
    history_start = first_test_index - int(train_weeks) - int(validation_weeks)
    first_history_anchor = _anchor_date(eligible[history_start])
    last_test_anchor = _anchor_date(test_block[-1])
    label_observation_date = _target_date(test_block[-1])
    config = _origin_config(
        dataset_config,
        first_history_anchor=first_history_anchor,
        last_test_anchor=last_test_anchor,
        label_observation_date=label_observation_date,
        train_weeks=train_weeks,
        validation_weeks=validation_weeks,
        test_weeks=test_weeks,
    )
    provider = _build_provider(config)
    built = provider.build_all(seed=seed)
    instances_by_split = {
        split: sorted(built.get(split, []), key=_sort_key) for split in VALID_SPLITS
    }
    observed_test = [_anchor_date(row) for row in instances_by_split["test_id"]]
    expected_test = [_anchor_date(row) for row in test_block]
    if observed_test != expected_test:
        raise ValueError(
            f"Origin s{seed} produced test anchors {observed_test}, expected {expected_test}"
        )
    integrity = validate_origin(
        instances_by_split,
        train_weeks=train_weeks,
        validation_weeks=validation_weeks,
        test_weeks=test_weeks,
        label_observation_date=label_observation_date,
    )

    for split in ("train", "val", "test_id"):
        for row in instances_by_split[split]:
            # Keep the source-week date for auditing, outside predictor context.
            # The shared feature builder only excludes strings ending in _date.
            context = row.structured_covariates["context"]
            row.optimization_metadata["anchor_week_start"] = context.pop(
                "anchor_week_start"
            )
            row.optimization_metadata.update(
                {
                    "rolling_origin_index": int(origin_index),
                    "rolling_origin_count": int(origin_count),
                    "rolling_origin_first_test_anchor": expected_test[0],
                    "rolling_origin_last_test_anchor": expected_test[-1],
                }
            )

    instances_dir = output_dir / "instances"
    instances_dir.mkdir(parents=True, exist_ok=True)
    for split in VALID_SPLITS:
        write_jsonl(instances_by_split[split], instances_dir / f"{split}.jsonl")
    write_jsonl(
        [row for split in VALID_SPLITS for row in instances_by_split[split]],
        output_dir / "instances_all.jsonl",
    )
    ranges = integrity["split_ranges"]
    manifest = {
        "dataset_id": dataset_config["dataset_id"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "output_dir": manifest_safe_path(output_dir),
        "rolling_origin": {
            "index": int(origin_index),
            "count": int(origin_count),
            "first_test_anchor": expected_test[0],
            "last_test_anchor": expected_test[-1],
            "label_observation_date": label_observation_date,
            "train_weeks": int(train_weeks),
            "validation_weeks": int(validation_weeks),
            "test_weeks": int(test_weeks),
        },
        "total_instances": sum(len(rows) for rows in instances_by_split.values()),
        "split_counts": integrity["split_counts"],
        "split_ranges": ranges,
        "national_series_positives": {
            split: _national_positive_count(instances_by_split[split])
            for split in ("train", "val", "test_id")
        },
        "rolling_integrity": integrity,
        "provider_metadata": dict(provider.build_metadata()),
        "split_semantics": dict(ROLLING_SPLIT_SEMANTICS),
        "offline_materialization": True,
    }
    write_json(manifest, output_dir / "manifest.json")
    return manifest


def materialize(
    dataset_config: dict[str, Any],
    *,
    output_dir: str | Path,
    seed_start: int = DEFAULT_SEED_START,
    origins: int = DEFAULT_ORIGINS,
) -> dict[str, Any]:
    """Write one rolling quarterly origin under each seed directory."""

    train_weeks = int(dataset_config.get("rolling_train_weeks", DEFAULT_TRAIN_WEEKS))
    validation_weeks = int(
        dataset_config.get("rolling_validation_weeks", DEFAULT_VALIDATION_WEEKS)
    )
    test_weeks = int(dataset_config.get("rolling_test_weeks", DEFAULT_TEST_WEEKS))
    origin_count = int(origins)
    eligible = _enumerate_eligible(dataset_config, int(seed_start))
    blocks = select_origin_blocks(
        eligible,
        origins=origin_count,
        history_weeks=train_weeks + validation_weeks,
        test_weeks=test_weeks,
    )
    target = Path(str(expand_config_values(output_dir)))
    target.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict[str, Any]] = []
    test_ids: list[str] = []
    total_instances = 0
    for origin_index, block in enumerate(blocks):
        seed = int(seed_start) + origin_index
        origin_manifest = _write_origin(
            dataset_config,
            output_dir=target / f"s{seed}",
            seed=seed,
            origin_index=origin_index,
            origin_count=origin_count,
            test_block=block,
            eligible=eligible,
            train_weeks=train_weeks,
            validation_weeks=validation_weeks,
            test_weeks=test_weeks,
        )
        total_instances += int(origin_manifest["total_instances"])
        test_ids.extend(str(row.instance_id) for row in block)
        rolling = origin_manifest["rolling_origin"]
        index_rows.append(
            {
                "origin_index": origin_index,
                "seed": seed,
                "path": f"s{seed}",
                "first_test_anchor": rolling["first_test_anchor"],
                "last_test_anchor": rolling["last_test_anchor"],
                "label_observation_date": rolling["label_observation_date"],
                "split_counts": origin_manifest["split_counts"],
                "test_national_positives": origin_manifest[
                    "national_series_positives"
                ]["test_id"],
            }
        )
    if len(test_ids) != len(set(test_ids)):
        raise ValueError("Test instances are shared across rolling origins")

    manifest = {
        "dataset_id": dataset_config["dataset_id"],
        "dataset_config_path": manifest_safe_path(dataset_config.get("_config_path", "")),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed_start": int(seed_start),
        "seed_end": int(seed_start) + origin_count - 1,
        "output_dir": manifest_safe_path(target),
        "total_instances": total_instances,
        "eligible_anchor_weeks": len(eligible),
        "rolling_origins": {
            "count": origin_count,
            "seed_to_origin": index_rows,
            "train_weeks": train_weeks,
            "validation_weeks": validation_weeks,
            "test_weeks": test_weeks,
            "first_test_anchor": index_rows[0]["first_test_anchor"],
            "last_test_anchor": index_rows[-1]["last_test_anchor"],
            "distinct_test_instances": len(set(test_ids)),
            "selection_rule": (
                f"Use the {origin_count} most recent non-overlapping "
                f"{test_weeks}-week blocks after reserving {train_weeks} training "
                f"and {validation_weeks} validation weeks before each origin."
            ),
        },
        "split_semantics": dict(ROLLING_SPLIT_SEMANTICS),
        "offline_materialization": True,
    }
    write_json(manifest, target / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-config",
        default="configs/dataset/timemmd_energy_rolling_build.yaml",
    )
    parser.add_argument(
        "--output-dir",
        default="${TEXTPREDOPT_DATA}/timemmd/timemmd_energy_rolling",
    )
    parser.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    parser.add_argument("--origins", type=int, default=None)
    parser.add_argument("--evidence-json", type=Path, default=None)
    args = parser.parse_args()
    dataset_config = load_config(args.dataset_config)
    dataset_config["_config_path"] = str(Path(args.dataset_config))
    manifest = materialize(
        dataset_config,
        output_dir=args.output_dir,
        seed_start=args.seed_start,
        origins=int(
            args.origins
            if args.origins is not None
            else dataset_config.get("rolling_origins", DEFAULT_ORIGINS)
        ),
    )
    if args.evidence_json is not None:
        target = Path(str(expand_config_values(args.output_dir)))
        evidence = {
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "dataset_config_sha256": hashlib.sha256(Path(args.dataset_config).read_bytes()).hexdigest(),
            "eligible_anchor_weeks": manifest["eligible_anchor_weeks"],
            "total_instances": manifest["total_instances"],
            "rolling_origins": manifest["rolling_origins"],
            "per_origin": [],
        }
        for item in manifest["rolling_origins"]["seed_to_origin"]:
            origin = json.loads((target / item["path"] / "manifest.json").read_text())
            evidence["per_origin"].append({key: origin[key] for key in (
                "seed", "split_counts", "split_ranges", "national_series_positives",
                "rolling_integrity", "provider_metadata", "split_semantics",
            )})
        write_json(evidence, args.evidence_json)
    rolling = manifest["rolling_origins"]
    print(
        f"Wrote {manifest['total_instances']} instances across {rolling['count']} "
        f"origins ({rolling['first_test_anchor']} through "
        f"{rolling['last_test_anchor']}) to {manifest['output_dir']}"
    )


if __name__ == "__main__":
    main()
