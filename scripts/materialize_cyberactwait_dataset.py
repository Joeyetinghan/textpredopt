"""Materialize temporal provider outputs as JSONL split files.

Written for CyberActWait, whose enrichment strategies are still the default. Any
temporal provider that exposes ``anchor_date`` in ``structured_covariates.context``
and a binary ``realized_risk_event`` per SKU can also be materialized with
``--selection-strategy configured``, which writes the provider's own contiguous
chronological blocks unchanged. Time-MMD Energy uses that path.
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Running this file as a script puts scripts/ on sys.path rather than the
# repository root, so the benchmark package and the adapters package have to be
# put back before the imports below.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPOSITORY_ROOT, _REPOSITORY_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from textpredopt.benchmark.config import (  # noqa: E402
    expand_config_values,
    load_config,
    manifest_safe_path as _manifest_safe_path,
)
from textpredopt.benchmark.io import write_json, write_jsonl  # noqa: E402
from textpredopt.benchmark.registry import VALID_SPLITS  # noqa: E402
from textpredopt.experiments.common import build_provider  # noqa: E402


#: Semantics stamped into each instance. On this cell every split is a
#: consecutive time block, so `test_ood_style` holds out no style and is a
#: further future window rather than an in-distribution one. Check `B6` fails a
#: cell whose stamped semantic contradicts this.
TEMPORAL_SPLIT_SEMANTICS: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "test_id": "test_id",
    "test_ood_style": "test_future",
    "test_ood_regime": "test_future",
}


def _anchor_date(instance: Any) -> str:
    """Return an instance's anchor date from wherever its provider records it.

    Most providers put it in ``structured_covariates.context``, where it is also
    a model input. A provider whose splits share calendar dates -- StockNet's
    ticker hold-out overlaps the training period in time -- must keep it out of
    the covariates, because a per-date coefficient fitted on other tickers'
    same-day labels is a look-ahead. Those providers record it in
    ``optimization_metadata`` instead, and this reads either.
    """

    context = instance.structured_covariates.get("context", {})
    if "anchor_date" in context:
        return str(context["anchor_date"])
    return str(instance.optimization_metadata["anchor_date"])


def _date_range(instances: list[Any]) -> dict[str, str | None]:
    dates = [_anchor_date(instance) for instance in instances]
    if not dates:
        return {"min_anchor_date": None, "max_anchor_date": None}
    return {"min_anchor_date": min(dates), "max_anchor_date": max(dates)}


def _label(instance: Any) -> int:
    return int(instance.uncertainty_targets["sku_targets"][0]["realized_risk_event"])


def _instance_sort_key(instance: Any) -> tuple[str, str]:
    sku_id = str(instance.structured_covariates["skus"][0]["sku_id"])
    return _anchor_date(instance), sku_id


def _set_split(instance: Any, split: str) -> Any:
    instance.split = split
    context = instance.structured_covariates.get("context", {})
    context.pop("ood_style_fallback", None)
    context.pop("ood_regime_fallback", None)
    context["split_semantic"] = TEMPORAL_SPLIT_SEMANTICS[split]
    return instance


def _build_all_candidates(dataset_config: dict[str, Any], seed: int) -> list[Any]:
    candidate_config = dict(dataset_config)
    candidate_config["split_sizes"] = {
        "train": 10**9,
        "val": 0,
        "test_id": 0,
        "test_ood_style": 0,
        "test_ood_regime": 0,
    }
    candidate_config["max_records"] = None
    provider = build_provider(candidate_config)
    return provider.build_all(seed=seed)["train"]


def _temporal_candidate_blocks(
    candidates: list[Any], split_sizes: dict[str, int]
) -> dict[str, list[Any]]:
    """Partition candidates into disjoint date blocks sized by positive share.

    Each non-final block ends at the first anchor-date boundary where its
    cumulative proportional positive target is met, unless it needs more
    candidates to reach its requested split size. The final block receives the
    remaining dates. Every block includes all positives from its assigned dates;
    without an additional candidate-floor extension, positive over-consumption
    is bounded by one anchor-date group.
    """

    active_splits = [split for split in VALID_SPLITS if split_sizes[split] > 0]
    if not active_splits:
        raise ValueError("At least one split must have a positive target size")
    ordered = sorted(candidates, key=_instance_sort_key)
    date_groups: list[list[Any]] = []
    for instance in ordered:
        anchor_date = _instance_sort_key(instance)[0]
        if not date_groups or _instance_sort_key(date_groups[-1][0])[0] != anchor_date:
            date_groups.append([])
        date_groups[-1].append(instance)
    if len(date_groups) < len(active_splits):
        raise RuntimeError(
            "Cannot create disjoint temporal split ranges: "
            f"{len(date_groups)} anchor dates for {len(active_splits)} non-empty splits"
        )

    total_target = sum(split_sizes.values())
    total_positives = sum(_label(instance) for instance in ordered)
    blocks = {split: [] for split in VALID_SPLITS}
    group_cursor = 0
    assigned_positives = 0
    assigned_target = 0
    for split_index, split in enumerate(active_splits):
        remaining_splits = len(active_splits) - split_index - 1
        if remaining_splits == 0:
            selected_groups = date_groups[group_cursor:]
        else:
            assigned_target += split_sizes[split]
            target_positives = total_positives * assigned_target / total_target
            group_end = group_cursor
            block_candidates = 0
            while (
                group_end < len(date_groups) - remaining_splits
                and (
                    assigned_positives < target_positives
                    or block_candidates < split_sizes[split]
                )
            ):
                block_candidates += len(date_groups[group_end])
                assigned_positives += sum(_label(instance) for instance in date_groups[group_end])
                group_end += 1
            selected_groups = date_groups[group_cursor:group_end]
            group_cursor = group_end
        blocks[split] = [instance for group in selected_groups for instance in group]
    return blocks


def _temporal_stratified_all_positives(
    dataset_config: dict[str, Any],
    seed: int,
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Enrich disjoint date blocks with all positives and sampled negatives."""

    split_sizes = {
        split: int(dataset_config["split_sizes"].get(split, 0))
        for split in VALID_SPLITS
    }
    total_target = sum(split_sizes.values())
    candidates = _build_all_candidates(dataset_config, seed)
    positives = [instance for instance in candidates if _label(instance) == 1]
    negatives = [instance for instance in candidates if _label(instance) == 0]
    if len(positives) > total_target:
        raise RuntimeError(
            f"Cannot include all {len(positives)} positives in {total_target} target records"
        )
    rng = random.Random(seed)
    instances_by_split = {split: [] for split in VALID_SPLITS}
    positive_counts: dict[str, int] = {}
    negative_counts: dict[str, int] = {}
    temporal_blocks = _temporal_candidate_blocks(candidates, split_sizes)
    for split in VALID_SPLITS:
        block = temporal_blocks[split]
        split_positives = [instance for instance in block if _label(instance) == 1]
        split_negatives = [instance for instance in block if _label(instance) == 0]
        requested_count = split_sizes[split]
        if len(split_positives) > requested_count:
            raise RuntimeError(
                f"Temporal block for {split} has {len(split_positives)} positives, "
                f"which exceeds its target size of {requested_count}"
            )
        negatives_needed = requested_count - len(split_positives)
        if len(split_negatives) < negatives_needed:
            raise RuntimeError(
                f"Temporal block for {split} needs {negatives_needed} negatives, "
                f"but only {len(split_negatives)} are available"
            )
        rng.shuffle(split_negatives)
        split_negatives = split_negatives[:negatives_needed]
        positive_counts[split] = len(split_positives)
        negative_counts[split] = len(split_negatives)
        rows = [_set_split(instance, split) for instance in split_positives + split_negatives]
        rows.sort(key=_instance_sort_key)
        instances_by_split[split] = rows

    metadata = {
        "eligible_candidates": len(candidates),
        "eligible_positives": len(positives),
        "eligible_negatives": len(negatives),
        "selected_positives": sum(positive_counts.values()),
        "selected_negatives": sum(negative_counts.values()),
        "positive_split_counts": positive_counts,
        "negative_split_counts": negative_counts,
        "temporal_block_rule": (
            "Disjoint chronological blocks are sized by proportional positive share, "
            "subject to each non-final block containing at least its requested candidate "
            "count; blocks include all positives within each block."
        ),
        "split_semantics": TEMPORAL_SPLIT_SEMANTICS,
    }
    return instances_by_split, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-config",
        required=True,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help=(
            "Directory for materialized files. ${TEXTPREDOPT_DATA} defaults to "
            "the repository's data/ directory when the environment variable is unset."
        ),
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write available splits even if counts do not match split_sizes.",
    )
    parser.add_argument(
        "--selection-strategy",
        choices=["configured", "all_positives_stratified", "all_positives_temporal_stratified"],
        default=None,
        help="Override the materialization selection strategy.",
    )
    args = parser.parse_args()

    dataset_config = load_config(args.dataset_config)
    selection_strategy = args.selection_strategy or str(
        dataset_config.get("selection_strategy", "configured")
    )
    selection_metadata: dict[str, Any] = {}
    provider_metadata: dict[str, Any] = {}
    if selection_strategy in {
        "all_positives_stratified",
        "all_positives_temporal_stratified",
    }:
        instances_by_split, selection_metadata = _temporal_stratified_all_positives(
            dataset_config, seed=args.seed
        )
    else:
        provider = build_provider(dataset_config)
        instances_by_split = provider.build_all(seed=args.seed)
        # A provider may report construction counts that the split files cannot
        # show, such as source rows its filters discarded. Record them verbatim.
        describe = getattr(provider, "build_metadata", None)
        if callable(describe):
            provider_metadata = dict(describe())
    output_dir = Path(str(expand_config_values(args.output_dir)))
    instances_dir = output_dir / "instances"
    instances_dir.mkdir(parents=True, exist_ok=True)

    expected_counts = {
        split: int(count)
        for split, count in dict(dataset_config.get("split_sizes", {})).items()
    }
    actual_counts = {
        split: len(instances)
        for split, instances in instances_by_split.items()
    }
    if not args.allow_partial:
        mismatches = {
            split: {"expected": expected_counts.get(split, 0), "actual": actual}
            for split, actual in actual_counts.items()
            if actual != expected_counts.get(split, 0)
        }
        if mismatches:
            raise RuntimeError(f"Split counts do not match split_sizes: {mismatches}")

    for split, instances in instances_by_split.items():
        write_jsonl(instances, instances_dir / f"{split}.jsonl")
    write_jsonl(
        [instance for instances in instances_by_split.values() for instance in instances],
        output_dir / "instances_all.jsonl",
    )

    split_ranges = {
        split: {
            "count": len(instances),
            "positives": sum(_label(instance) for instance in instances),
            "negatives": len(instances) - sum(_label(instance) for instance in instances),
            "positive_rate": (
                sum(_label(instance) for instance in instances) / len(instances)
                if instances
                else None
            ),
            **_date_range(instances),
        }
        for split, instances in instances_by_split.items()
    }
    manifest = {
        "dataset_id": dataset_config["dataset_id"],
        "dataset_config_path": _manifest_safe_path(args.dataset_config),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(args.seed),
        "output_dir": _manifest_safe_path(output_dir),
        "total_instances": sum(actual_counts.values()),
        "split_ranges": split_ranges,
        "source_paths": {
            key: _manifest_safe_path(value)
            for key, value in dataset_config.items()
            if key.endswith("_path") and isinstance(value, str)
        },
        "selection_strategy": selection_strategy,
        "selection_metadata": selection_metadata,
        "provider_metadata": provider_metadata,
        "selection": (
            "Provider filters real NVD/KEV/EPSS records, sorts eligible CVEs by "
            "(published_date, cve_id), and takes the configured split_sizes."
            if selection_strategy == "configured"
            else "Partitions eligible candidates into disjoint chronological blocks sized by "
            "proportional positive share (with a requested-candidate floor), includes all positives "
            "within each block, and samples that block's negatives with the configured seed. "
            "Legacy test_ood_style maps to test_id and test_ood_regime maps to test_future."
        ),
    }
    write_json(manifest, output_dir / "manifest.json")
    print(f"Wrote {manifest['total_instances']} instances to {output_dir}")
    for split, payload in split_ranges.items():
        positive_rate = payload["positive_rate"]
        positive_rate_text = (
            "n/a" if positive_rate is None else f"{float(positive_rate):.1%}"
        )
        print(
            f"{split} ({TEMPORAL_SPLIT_SEMANTICS[split]}): {payload['count']} records, "
            f"{payload['positives']} positives ({positive_rate_text}), "
            f"{payload['negatives']} negatives, "
            f"{payload['min_anchor_date']}..{payload['max_anchor_date']}"
        )
    print("IMPORTANT: Verify the positive-label counts above before running evaluation.")


if __name__ == "__main__":
    main()
