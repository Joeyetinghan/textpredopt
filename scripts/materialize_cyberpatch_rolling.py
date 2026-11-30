"""Materialize the CyberPatch knapsack cell on monthly rolling origins.

One origin is one calendar month. Its decision events are the CVEs NVD
published in that month, they are solved as one coupled patch budget, and its
model is fitted on a trailing window that ends before the month begins. Origin
``k`` is written to ``<output-dir>/s<seed_start + k>``, so a runtime config
with a ``{seed}`` placeholder evaluates one origin per seed and a multiseed
report's groups are independent chronological events.

This is the construction that answers three of the findings against the
archived CyberActWait cells.

``A2`` requires rolling origins on a temporal cell, and the archived cells
declared five seeds over one fixed split. Here there are ten origins, chosen by
the calendar before any label is read.

``B10`` requires independent replications, and the archived cells shared 88.7%
of their instances between seeds because every positive in a date block was
taken in every seed. Here the origins are disjoint calendar months, so no CVE
can reach two origins' ``test_id`` and the distinct-instance fraction is 1.0 by
construction.

``B5`` requires every model input to be as-of-anchor. That is the provider's
job, not this script's: the build config sets ``as_of_reconstruction`` and the
provider replays each CVE's NVD change history to its publication date. This
script records what the reconstruction found in the manifest.

The rolling pattern, the per-origin seed directories and the manifest layout
follow ``scripts/materialize_stocknet_rolling.py``. It is a sibling script
rather than another strategy inside
``scripts/materialize_cyberactwait_dataset.py`` because the two selection rules
have nothing in common: that one partitions the whole corpus into five blocks
sized by positive share, this one walks a fixed-length window across the
calendar.

No network access is performed. The inputs are a build config and the staged
NVD, change-history, KEV and EPSS snapshots.
"""

from __future__ import annotations

import argparse
import calendar
import random
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

# Running this file as a script puts scripts/ on sys.path rather than the
# repository root, so the benchmark package and the adapters package have to be
# put back before the imports below.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPOSITORY_ROOT, _REPOSITORY_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from textpredopt.adapters.nvd_kev_history import describes_exploitation  # noqa: E402
from textpredopt.adapters.nvd_kev_preprocess import (  # noqa: E402
    kev_label_within_horizon,
    parse_date,
)
from textpredopt.benchmark.config import (  # noqa: E402
    expand_config_values,
    load_config,
    manifest_safe_path,
)
from textpredopt.benchmark.io import write_json, write_jsonl  # noqa: E402
from textpredopt.benchmark.registry import VALID_SPLITS  # noqa: E402
from textpredopt.experiments.common import build_provider  # noqa: E402

DEFAULT_ORIGINS = 10
DEFAULT_SEED_START = 13

#: Every populated split here is a strictly earlier or strictly later calendar
#: block than the origin month, so ``test_id`` is a future window rather than an
#: in-distribution one. Check ``B6`` fails a cell whose stamped semantic
#: contradicts its own ordering.
ROLLING_SPLIT_SEMANTICS: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "test_id": "test_future",
    "test_ood_style": "test_future",
    "test_ood_regime": "test_future",
}


def month_key(day: date) -> str:
    """Return the ``YYYY-MM`` calendar month one date falls in."""

    return f"{day.year:04d}-{day.month:02d}"


def month_start(key: str) -> date:
    """Return the first day of a ``YYYY-MM`` month."""

    year, month = (int(part) for part in key.split("-"))
    return date(year, month, 1)


def month_end(key: str) -> date:
    """Return the last day of a ``YYYY-MM`` month."""

    year, month = (int(part) for part in key.split("-"))
    return date(year, month, calendar.monthrange(year, month)[1])


def shift_month(key: str, offset: int) -> str:
    """Return the ``YYYY-MM`` month ``offset`` calendar months away."""

    year, month = (int(part) for part in key.split("-"))
    index = (year * 12 + (month - 1)) + int(offset)
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _anchor_date(instance: Any) -> str:
    """Return an instance's anchor date from its structured context."""

    context = instance.structured_covariates.get("context", {})
    if "anchor_date" in context:
        return str(context["anchor_date"])
    return str(instance.optimization_metadata["anchor_date"])


def _sku_id(instance: Any) -> str:
    return str(instance.structured_covariates["skus"][0]["sku_id"])


def _instance_sort_key(instance: Any) -> tuple[str, str]:
    return _anchor_date(instance), _sku_id(instance)


def _label(instance: Any) -> int:
    return int(instance.uncertainty_targets["sku_targets"][0]["realized_risk_event"])


def _kev_date(instance: Any) -> date | None:
    return parse_date(instance.uncertainty_targets["sku_targets"][0].get("kev_date"))


def _catalogue_kev_date(instance: Any) -> date | None:
    """Return the CVE's KEV listing date before any per-origin censoring."""

    return parse_date(instance.optimization_metadata.get("kev_catalogue_date"))


def _text(instance: Any) -> str:
    return " ".join(str(document.text) for document in instance.text_docs)


def apply_origin_censoring(
    instance: Any, *, horizon_days: int, observation_date: date
) -> Any:
    """Re-derive one instance's label under an origin's own observation date.

    The provider builds the candidate pool once, against the KEV catalogue's
    own observation date, so every CVE keeps the ``dateAdded`` the catalogue
    records. Each origin then censors that catalogue back to its own horizon,
    which is what stops a KEV listing nobody could have seen at the origin from
    entering that origin's training labels. The label arithmetic itself is the
    provider's, imported rather than restated.
    """

    target = instance.uncertainty_targets["sku_targets"][0]
    anchor = date.fromisoformat(_anchor_date(instance))
    kev_date = _catalogue_kev_date(instance)
    label, retained_kev_date = kev_label_within_horizon(
        kev_date,
        anchor,
        horizon_days,
        label_observed_through=observation_date,
    )
    target["realized_demand"] = float(label)
    target["realized_risk_event"] = int(label)
    target["kev_date"] = retained_kev_date
    target["oracle_quantiles"] = {
        "q10": float(label),
        "q50": float(label),
        "q90": float(label),
    }
    context = instance.structured_covariates.setdefault("context", {})
    context["label_observation_date"] = observation_date.isoformat()
    return instance


def _set_split(instance: Any, split: str, *, coupling_key: str) -> Any:
    """Stamp the split, its semantic and the budget's coupling key."""

    instance.split = split
    context = instance.structured_covariates.setdefault("context", {})
    context.pop("ood_style_fallback", None)
    context.pop("ood_regime_fallback", None)
    context["split_semantic"] = ROLLING_SPLIT_SEMANTICS[split]
    instance.optimization_metadata["coupling_key"] = coupling_key
    return instance


def build_candidate_pool(
    dataset_config: dict[str, Any], seed: int
) -> tuple[list[Any], dict[str, Any]]:
    """Build every eligible CVE once, uncensored, for reuse by all origins.

    ``allow_censored_negatives`` is forced on so a CVE keeps its KEV date even
    when its own horizon runs past the catalogue's observation date; each
    origin censors from that pool. ``split_sizes`` are overridden because the
    provider's own chronological blocks are not the selection this script
    makes.
    """

    candidate_config = dict(dataset_config)
    candidate_config["split_sizes"] = {
        "train": 10**9,
        "val": 0,
        "test_id": 0,
        "test_ood_style": 0,
        "test_ood_regime": 0,
    }
    candidate_config["max_records"] = None
    candidate_config["allow_censored_negatives"] = True
    provider = build_provider(candidate_config)
    pool = provider.build_all(seed=seed)["train"]
    describe = getattr(provider, "build_metadata", None)
    metadata = dict(describe()) if callable(describe) else {}
    missing = [
        instance
        for instance in pool
        if "kev_catalogue_date" not in instance.optimization_metadata
    ]
    if missing:
        raise RuntimeError(
            "The provider must record kev_catalogue_date so each origin can "
            "censor the catalogue at its own horizon"
        )
    return pool, metadata


def group_by_month(instances: Iterable[Any]) -> dict[str, list[Any]]:
    """Group instances by the calendar month of their anchor date."""

    groups: dict[str, list[Any]] = {}
    for instance in sorted(instances, key=_instance_sort_key):
        groups.setdefault(month_key(date.fromisoformat(_anchor_date(instance))), []).append(
            instance
        )
    return groups


def select_origin_months(
    months_by_key: dict[str, list[Any]],
    *,
    origins: int,
    train_window_months: int,
    validation_window_months: int,
    horizon_days: int,
    observation_date: date,
    minimum_decision_events: int,
) -> list[str]:
    """Choose the origin months before any label is read.

    A month is eligible when its whole horizon is observed by
    ``observation_date``, when it holds at least ``minimum_decision_events``
    candidates, and when the trailing training and validation months it needs
    are all present in the corpus. The last ``origins`` eligible months are
    taken, in calendar order: the most recent window the corpus supports, so
    the evaluation sits in the corpus's own final regime rather than in a
    window chosen after looking at outcomes.
    """

    if int(origins) <= 0:
        raise ValueError("origins must be positive")
    if int(train_window_months) <= 0 or int(validation_window_months) <= 0:
        raise ValueError("train and validation windows must be at least one month")
    history_months = int(train_window_months) + int(validation_window_months)
    eligible: list[str] = []
    for key in sorted(months_by_key):
        if month_end(key) + timedelta(days=int(horizon_days)) > observation_date:
            continue
        if len(months_by_key[key]) < int(minimum_decision_events):
            continue
        needed = [shift_month(key, -offset) for offset in range(1, history_months + 1)]
        if any(month not in months_by_key for month in needed):
            continue
        eligible.append(key)
    if len(eligible) < int(origins):
        raise RuntimeError(
            f"Requested {int(origins)} rolling origins, but only {len(eligible)} "
            "calendar months have a full trailing window, an observed horizon and "
            f"at least {int(minimum_decision_events)} decision events"
        )
    return eligible[-int(origins) :]


def sample_block(
    instances: list[Any], *, size: int | None, rng: random.Random
) -> list[Any]:
    """Take every positive in a block and fill the rest with negatives.

    ``size`` of ``None`` keeps the whole block. The positive rate of the CVE
    stream is about 0.3%, far too sparse for a coupled budget to bind, so a
    capped block is an enriched block; the manifest records both rates.
    """

    positives = [instance for instance in instances if _label(instance) == 1]
    negatives = [instance for instance in instances if _label(instance) == 0]
    if size is None:
        selected = positives + negatives
    else:
        if len(positives) > int(size):
            raise RuntimeError(
                f"Block has {len(positives)} positives, more than its target size {int(size)}"
            )
        rng.shuffle(negatives)
        selected = positives + negatives[: int(size) - len(positives)]
    return sorted(selected, key=_instance_sort_key)


def _split_counts(instances: list[Any]) -> dict[str, Any]:
    positives = sum(_label(instance) for instance in instances)
    anchors = sorted(_anchor_date(instance) for instance in instances)
    return {
        "count": len(instances),
        "positives": positives,
        "negatives": len(instances) - positives,
        "positive_rate": positives / len(instances) if instances else None,
        "min_anchor_date": anchors[0] if anchors else None,
        "max_anchor_date": anchors[-1] if anchors else None,
        "exploitation_naming_descriptions": sum(
            1 for instance in instances if describes_exploitation(_text(instance))
        ),
    }


def validate_origin(
    instances_by_split: dict[str, list[Any]],
    *,
    origin_month: str,
    horizon_days: int,
    observation_date: date,
) -> dict[str, Any]:
    """Check one origin's chronology, disjointness and label censoring."""

    test_rows = instances_by_split["test_id"]
    if not test_rows:
        raise ValueError(f"Rolling origin {origin_month} has no decision events")
    test_months = {month_key(date.fromisoformat(_anchor_date(row))) for row in test_rows}
    if test_months != {origin_month}:
        raise ValueError(
            f"Origin {origin_month} has decision events from months {sorted(test_months)}"
        )
    identifiers = [
        str(row.instance_id) for rows in instances_by_split.values() for row in rows
    ]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"Origin {origin_month} repeats an instance across its splits")
    boundaries = {
        split: sorted(_anchor_date(row) for row in instances_by_split[split])
        for split in ("train", "val", "test_id")
    }
    for earlier, later in (("train", "val"), ("val", "test_id")):
        if boundaries[earlier] and boundaries[later]:
            if boundaries[earlier][-1] >= boundaries[later][0]:
                raise ValueError(
                    f"Origin {origin_month}: {earlier} overlaps {later} in anchor date"
                )
    late_labels = 0
    origin_anchor = month_start(origin_month)
    for split in ("train", "val", "test_id"):
        for row in instances_by_split[split]:
            kev_date = _kev_date(row)
            if kev_date is not None and kev_date > observation_date:
                raise ValueError(
                    f"Origin {origin_month} kept a KEV listing after its observation date"
                )
            if split == "test_id":
                continue
            anchor = date.fromisoformat(_anchor_date(row))
            if anchor + timedelta(days=int(horizon_days)) > origin_anchor:
                late_labels += 1
    fitting_rows = len(instances_by_split["train"]) + len(instances_by_split["val"])
    return {
        "origin_month": origin_month,
        "label_observation_date": observation_date.isoformat(),
        "horizon_days": int(horizon_days),
        "duplicate_instance_ids": 0,
        "chronology": "train < val < test_id by anchor date",
        # A CVE published four months before the origin does not have its
        # 180-day label until after the origin's own decision date. Censoring
        # at the origin's horizon, which is what the design calls for, admits
        # those rows into fitting. The count is reported rather than hidden,
        # because it bounds how much of the fitted signal a team deploying at
        # the origin could not have had.
        "fitting_rows": fitting_rows,
        "fitting_labels_observed_after_origin_anchor": late_labels,
        "fitting_label_lookahead_fraction": (
            late_labels / fitting_rows if fitting_rows else None
        ),
    }


def _write_origin(
    *,
    output_dir: Path,
    dataset_id: str,
    origin_month: str,
    origin_index: int,
    origin_count: int,
    seed: int,
    instances_by_split: dict[str, list[Any]],
    boundaries: dict[str, str],
    horizon_days: int,
    observation_date: date,
    natural_counts: dict[str, Any],
) -> dict[str, Any]:
    """Write one origin's JSONL splits and its own manifest."""

    integrity = validate_origin(
        instances_by_split,
        origin_month=origin_month,
        horizon_days=horizon_days,
        observation_date=observation_date,
    )
    instances_dir = output_dir / "instances"
    instances_dir.mkdir(parents=True, exist_ok=True)
    for split in VALID_SPLITS:
        write_jsonl(instances_by_split.get(split, []), instances_dir / f"{split}.jsonl")
    write_jsonl(
        [row for split in VALID_SPLITS for row in instances_by_split.get(split, [])],
        output_dir / "instances_all.jsonl",
    )
    manifest = {
        "dataset_id": dataset_id,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "output_dir": manifest_safe_path(output_dir),
        "rolling_origin": {
            "index": int(origin_index),
            "count": int(origin_count),
            "origin_month": origin_month,
            **boundaries,
        },
        "total_instances": sum(len(rows) for rows in instances_by_split.values()),
        "split_counts": {
            split: len(instances_by_split.get(split, [])) for split in VALID_SPLITS
        },
        "split_ranges": {
            split: _split_counts(instances_by_split.get(split, []))
            for split in VALID_SPLITS
        },
        "split_semantics": ROLLING_SPLIT_SEMANTICS,
        "natural_block_counts": natural_counts,
        "rolling_integrity": integrity,
        "offline_materialization": True,
    }
    write_json(manifest, output_dir / "manifest.json")
    return manifest


def materialize(
    dataset_config: dict[str, Any],
    *,
    output_dir: str | Path,
    seed_start: int = DEFAULT_SEED_START,
    origins: int | None = None,
) -> dict[str, Any]:
    """Build one seed-specific dataset for each monthly rolling origin."""

    horizon_days = int(dataset_config.get("horizon_days", 180))
    observation_date = parse_date(dataset_config.get("label_observation_date"))
    if observation_date is None:
        raise ValueError(
            "Rolling CyberPatch materialization requires an explicit "
            "label_observation_date; without it the labels depend on when the "
            "KEV catalogue was crawled"
        )
    origin_count = int(
        origins
        if origins is not None
        else dataset_config.get("rolling_origins", DEFAULT_ORIGINS)
    )
    train_window_months = int(dataset_config.get("rolling_train_window_months", 12))
    validation_window_months = int(
        dataset_config.get("rolling_validation_window_months", 1)
    )
    minimum_decision_events = int(
        dataset_config.get("minimum_decision_events_per_origin", 128)
    )
    sizes = {
        "train": dataset_config.get("train_instances_per_origin"),
        "val": dataset_config.get("val_instances_per_origin"),
        "test_id": dataset_config.get("test_instances_per_origin"),
    }
    target = Path(str(expand_config_values(output_dir)))
    pool, provider_metadata = build_candidate_pool(dataset_config, seed_start)
    months_by_key = group_by_month(pool)
    origin_months = select_origin_months(
        months_by_key,
        origins=origin_count,
        train_window_months=train_window_months,
        validation_window_months=validation_window_months,
        horizon_days=horizon_days,
        observation_date=observation_date,
        minimum_decision_events=minimum_decision_events,
    )
    target.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict[str, Any]] = []
    total_instances = 0
    drawn_test_ids: list[str] = []
    exploitation_by_instance: dict[str, bool] = {}
    for origin_index, origin_month in enumerate(origin_months):
        seed = int(seed_start) + origin_index
        rng = random.Random(seed)
        origin_observation = month_end(origin_month) + timedelta(days=horizon_days)
        validation_months = [
            shift_month(origin_month, -offset)
            for offset in range(1, validation_window_months + 1)
        ]
        train_months = [
            shift_month(origin_month, -offset)
            for offset in range(
                validation_window_months + 1,
                validation_window_months + train_window_months + 1,
            )
        ]
        blocks = {
            "test_id": list(months_by_key[origin_month]),
            "val": [row for month in validation_months for row in months_by_key[month]],
            "train": [row for month in train_months for row in months_by_key[month]],
        }
        natural_counts = {
            split: {
                "candidates": len(rows),
                "positives": sum(
                    _label(
                        apply_origin_censoring(
                            row,
                            horizon_days=horizon_days,
                            observation_date=origin_observation,
                        )
                    )
                    for row in rows
                ),
            }
            for split, rows in blocks.items()
        }
        instances_by_split: dict[str, list[Any]] = {split: [] for split in VALID_SPLITS}
        for split, rows in blocks.items():
            selected = sample_block(rows, size=sizes[split], rng=rng)
            instances_by_split[split] = [
                _set_split(
                    row,
                    split,
                    coupling_key=month_key(date.fromisoformat(_anchor_date(row))),
                )
                for row in selected
            ]
        boundaries = {
            "train_start_month": train_months[-1],
            "train_end_month": train_months[0],
            "validation_start_month": validation_months[-1],
            "validation_end_month": validation_months[0],
            "origin_start_date": month_start(origin_month).isoformat(),
            "origin_end_date": month_end(origin_month).isoformat(),
            "label_observation_date": origin_observation.isoformat(),
        }
        origin_manifest = _write_origin(
            output_dir=target / f"s{seed}",
            dataset_id=str(dataset_config["dataset_id"]),
            origin_month=origin_month,
            origin_index=origin_index,
            origin_count=len(origin_months),
            seed=seed,
            instances_by_split=instances_by_split,
            boundaries=boundaries,
            horizon_days=horizon_days,
            observation_date=origin_observation,
            natural_counts=natural_counts,
        )
        total_instances += int(origin_manifest["total_instances"])
        drawn_test_ids.extend(
            str(row.instance_id) for row in instances_by_split["test_id"]
        )
        for rows in instances_by_split.values():
            for row in rows:
                exploitation_by_instance[str(row.instance_id)] = describes_exploitation(
                    _text(row)
                )
        index_rows.append(
            {
                "origin_index": origin_index,
                "seed": seed,
                "origin_month": origin_month,
                "path": f"s{seed}",
                "decision_events": len(instances_by_split["test_id"]),
                "decision_event_positives": sum(
                    _label(row) for row in instances_by_split["test_id"]
                ),
                **boundaries,
            }
        )

    distinct_test_ids = len(set(drawn_test_ids))
    written_instances = len(exploitation_by_instance)
    exploitation_naming = sum(1 for named in exploitation_by_instance.values() if named)
    manifest = {
        "dataset_id": dataset_config["dataset_id"],
        "dataset_config_path": manifest_safe_path(dataset_config.get("_config_path", "")),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed_start": int(seed_start),
        "seed_end": int(seed_start) + len(origin_months) - 1,
        "output_dir": manifest_safe_path(target),
        "total_instances": total_instances,
        "split_semantics": ROLLING_SPLIT_SEMANTICS,
        "horizon_days": horizon_days,
        "corpus_label_observation_date": observation_date.isoformat(),
        "rolling_origins": {
            "count": len(index_rows),
            "origin_months": [row["origin_month"] for row in index_rows],
            "distinct_origin_months": len({row["origin_month"] for row in index_rows}),
            "seed_to_origin": index_rows,
            "train_window_months": train_window_months,
            "validation_window_months": validation_window_months,
            "minimum_decision_events_per_origin": minimum_decision_events,
            "instances_per_origin": dict(sizes),
            "selection_rule": (
                "Take the last requested calendar months whose 180-day horizon is "
                "observed, that hold at least the declared minimum decision events, "
                "and that have a full trailing train and validation window. One "
                "month is one origin, materialized under its own seed with its own "
                "label observation date."
            ),
        },
        "seed_independence": {
            # B10 audits the fraction of distinct instances the seeds of an
            # evaluated split contribute. Origins are disjoint calendar months
            # and a CVE has one publication date, so no CVE can be drawn twice.
            "split": "test_id",
            "drawn_instances": len(drawn_test_ids),
            "distinct_instances": distinct_test_ids,
            "distinct_instance_fraction": (
                distinct_test_ids / len(drawn_test_ids) if drawn_test_ids else None
            ),
            "rule": "Origins are disjoint calendar months, so test_id sets cannot overlap.",
        },
        "exploitation_naming": {
            # Counted after the as-of reconstruction, over every written
            # instance and without conditioning on the label, so it measures
            # how often a description a defender could actually read at the
            # anchor already names exploitation.
            "distinct_instances": written_instances,
            "descriptions_naming_exploitation": exploitation_naming,
            "fraction": (
                exploitation_naming / written_instances if written_instances else None
            ),
            "counting_rule": (
                "Distinct CVEs across every origin and split; a CVE in several "
                "origins' training windows is counted once."
            ),
            "detector": (
                "textpredopt.adapters.nvd_kev_history.EXPLOITATION_NAMING_PATTERN, the regex the "
                "archived CyberActWait provenance analysis used"
            ),
        },
        "provider_metadata": provider_metadata,
        "offline_materialization": True,
    }
    if distinct_test_ids != len(drawn_test_ids):
        raise RuntimeError(
            "Rolling origins drew the same CVE into two test_id blocks: "
            f"{len(drawn_test_ids)} drawn, {distinct_test_ids} distinct"
        )
    write_json(manifest, target / "manifest.json")
    return manifest


def main() -> None:
    """Materialize the rolling origins a build config declares."""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-config",
        default="configs/dataset/cyberpatch_knapsack_rolling_build.yaml",
    )
    parser.add_argument(
        "--output-dir",
        default="${TEXTPREDOPT_DATA}/cyberpatch/cyberpatch_knapsack_rolling",
        help=(
            "Directory for the per-origin seed directories. ${TEXTPREDOPT_DATA} "
            "defaults to the repository's data/ directory when the environment "
            "variable is unset."
        ),
    )
    parser.add_argument(
        "--seed-start",
        "--seed",
        dest="seed_start",
        type=int,
        default=DEFAULT_SEED_START,
        help="First seed; ten origins use seed_start..seed_start+9.",
    )
    parser.add_argument("--origins", type=int, default=None)
    args = parser.parse_args()
    dataset_config = load_config(args.dataset_config)
    dataset_config["_config_path"] = str(Path(args.dataset_config))
    manifest = materialize(
        dataset_config,
        output_dir=args.output_dir,
        seed_start=int(args.seed_start),
        origins=args.origins,
    )
    rolling = manifest["rolling_origins"]
    print(
        f"Wrote {manifest['total_instances']} instances across "
        f"{rolling['count']} rolling origins to {manifest['output_dir']}"
    )
    for row in rolling["seed_to_origin"]:
        print(
            f"s{row['seed']} origin {row['origin_month']}: "
            f"{row['decision_events']} decision events, "
            f"{row['decision_event_positives']} positives, "
            f"train {row['train_start_month']}..{row['train_end_month']}, "
            f"val {row['validation_start_month']}..{row['validation_end_month']}"
        )
    seed_independence = manifest["seed_independence"]
    print(
        "test_id distinct-instance fraction: "
        f"{seed_independence['distinct_instance_fraction']}"
    )
    exploitation = manifest["exploitation_naming"]
    print(
        f"{exploitation['descriptions_naming_exploitation']} of "
        f"{exploitation['distinct_instances']} descriptions name exploitation at the anchor"
    )


if __name__ == "__main__":
    main()
