"""Materialize the Amazon MNL assortment cell on rolling quarterly origins.

The archived Amazon cells sampled one fixed forecast window five times and
called the five draws replications. Five draws from one window answer one
question five times, which is what check A2 rejected. This script replaces that
with rolling origins.
One origin is one target quarter; its decision events are the product families
of that quarter; and each origin gets its own trailing history, so ten origins
are ten chronologically distinct decisions rather than ten views of one.

The origin run is declared in the dataset config as a first quarter and a count,
so the calendar is fixed before anything is evaluated. Each origin ``t`` is
built from:

* ``test_id``  -- the groups of quarter ``t`` and nothing else;
* ``val``      -- the groups of the ``rolling_validation_quarters`` quarters
  ending at ``t - 1``;
* ``train``    -- the groups of the ``rolling_train_quarters`` quarters before
  that.

Both history blocks end before the origin's anchor, which is the first day of
``t``, and the provider's label cutoff is set to the day quarter ``t`` closes,
so no later quarter can enter any split. Origin ``i`` is written to
``s{seed_start + i}``, so a runtime config using ``{seed}`` evaluates one origin
per seed and a multiseed report's groups are independent decisions.

No network access is performed. The inputs are a dataset build config and the
staged review and metadata files. The manifests record the origin calendar, the
window boundaries, the group counts, the dropped groups and the cardinality
rule, and they record no absolute filesystem path.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

# Running this file as a script puts scripts/ on sys.path rather than the
# repository root.  Restore both roots before importing the adapter package.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPOSITORY_ROOT, _REPOSITORY_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from textpredopt.adapters.amazon_reviews import AmazonReviewsProvider  # noqa: E402
from textpredopt.adapters.amazon_reviews_preprocess import (  # noqa: E402
    build_count_panel,
    mnl_cardinality,
    parse_date,
    parse_quarter_label,
    quarter_label,
    quarter_start,
    read_metadata_index,
)
from textpredopt.harness.config import (  # noqa: E402
    DATA_ROOT_ENV_VAR,
    data_root,
    expand_config_values,
    load_config,
)
from textpredopt.harness.dataset_versioning import VALID_SPLITS  # noqa: E402
from textpredopt.harness.io import write_json, write_jsonl  # noqa: E402
from textpredopt.harness.schemas import Instance  # noqa: E402

#: Number of rolling origins the cell declares when a config names none.
DEFAULT_ORIGINS = 10

#: First seed, and therefore the directory of the first origin.
DEFAULT_SEED_START = 13

#: Quarters of history each origin trains and validates on.
DEFAULT_TRAIN_QUARTERS = 8
DEFAULT_VALIDATION_QUARTERS = 1

#: The splits a rolling origin populates. The two out-of-distribution splits
#: exist in the frozen schema and are written empty: a rolling origin is one
#: chronological block, and this cell makes no style or regime claim.
POPULATED_SPLITS = ("train", "val", "test_id")

#: Group-level metadata every instance of one decision event must repeat.
GROUP_INVARIANT_FIELDS = (
    "coupling_key",
    "assortment_group",
    "target_quarter",
    "anchor_date",
    "target_date",
    "assets",
    "group_size",
    "cardinality",
    "cardinality_fraction",
    "cardinality_floor",
    "margin_rate",
    "demand_scale",
)


def _manifest_safe_path(path: str | Path) -> str | dict[str, Any]:
    """Return ``path`` in a form a checked-in manifest can carry.

    A manifest must never record a contributor's absolute filesystem layout.
    A path inside the staged-data root is written as
    ``${TEXTPREDOPT_DATA}/<relative>``; one inside the repository but outside
    the data root (a config file, a test fixture) is written relative to the
    repository root instead. Anything outside both is reduced to its basename
    with a ``path_outside_data_root`` flag rather than leaked verbatim.

    The rolling StockNet materializer applies the same rule to its own
    manifests. The two scripts share no code because they are independent
    entry points with independent lifetimes; they do share this contract, and
    ``tests/test_amazon_assortment_rolling.py`` pins it for this one.
    """

    if not path:
        return str(path)
    resolved = Path(path).resolve()
    for root, prefix in (
        (data_root(), f"${{{DATA_ROOT_ENV_VAR}}}"),
        (_REPOSITORY_ROOT, ""),
    ):
        try:
            relative = resolved.relative_to(Path(root).resolve())
        except ValueError:
            continue
        relative_str = relative.as_posix()
        if relative_str == ".":
            return prefix or "."
        return f"{prefix}/{relative_str}" if prefix else relative_str
    return {"basename": resolved.name, "path_outside_data_root": True}


def _metadata(instance: Instance) -> dict[str, Any]:
    """Return one instance's optimization metadata."""

    return dict(instance.optimization_metadata)


def _instance_sort_key(instance: Instance) -> tuple[str, str]:
    metadata = instance.optimization_metadata
    return str(metadata["target_quarter"]), str(metadata["sku_id"])


def _span(values: Sequence[int]) -> dict[str, int | None]:
    """Return the min, lower median and max of a group-size distribution."""

    ordered = sorted(int(value) for value in values)
    if not ordered:
        return {"min": None, "median": None, "max": None}
    return {
        "min": ordered[0],
        "median": ordered[(len(ordered) - 1) // 2],
        "max": ordered[-1],
    }


def rolling_origin_quarters(first_quarter: str, count: int) -> list[int]:
    """Return ``count`` consecutive quarter indices starting at ``first_quarter``.

    The run is declared, not discovered. Choosing origins from the calendar
    before any build means no origin can be selected because of what happened
    in it, which is the property a rolling-origin evaluation needs and the
    reason the archived five-seed design failed check A2.
    """

    requested = int(count)
    if requested <= 0:
        raise ValueError("rolling_origins must be positive")
    start = parse_quarter_label(str(first_quarter))
    return list(range(start, start + requested))


def origin_windows(
    origin: int, *, train_quarters: int, validation_quarters: int
) -> dict[str, list[str]]:
    """Return one origin's split windows, in quarter labels.

    Validation is the ``validation_quarters`` quarters ending at ``origin - 1``
    and training is the ``train_quarters`` quarters before those, so both close
    on or before the origin's anchor and neither can contain the target
    quarter.
    """

    train_count = int(train_quarters)
    validation_count = int(validation_quarters)
    if train_count < 1 or validation_count < 1:
        raise ValueError("rolling train and validation windows must be positive")
    validation_end = int(origin) - 1
    validation_start = validation_end - validation_count + 1
    train_end = validation_start - 1
    train_start = train_end - train_count + 1
    return {
        "train": [quarter_label(train_start), quarter_label(train_end)],
        "val": [quarter_label(validation_start), quarter_label(validation_end)],
        "test_id": [quarter_label(int(origin)), quarter_label(int(origin))],
    }


def origin_boundaries(
    origin: int, windows: dict[str, list[str]]
) -> dict[str, str]:
    """Return the calendar dates the window labels stand for.

    Each ``*_end_date`` is the first day after its last quarter, which is the
    day that quarter's label is complete. The validation end date is therefore
    the origin's anchor: the history closes exactly when the decision is taken.
    """

    train_first = parse_quarter_label(windows["train"][0])
    train_last = parse_quarter_label(windows["train"][1])
    validation_first = parse_quarter_label(windows["val"][0])
    validation_last = parse_quarter_label(windows["val"][1])
    return {
        "train_start_date": quarter_start(train_first).isoformat(),
        "train_end_date": quarter_start(train_last + 1).isoformat(),
        "validation_start_date": quarter_start(validation_first).isoformat(),
        "validation_end_date": quarter_start(validation_last + 1).isoformat(),
        "anchor_date": quarter_start(int(origin)).isoformat(),
        "target_date": quarter_start(int(origin) + 1).isoformat(),
    }


def _build_provider(dataset_config: dict[str, Any]) -> AmazonReviewsProvider:
    """Build the Amazon adapter from a dataset config, without the harness.

    The harness provider factory (``harness/providers.py::_amazon_reviews``)
    carries the MNL group fields too, but it takes one dataset config and
    builds one provider, while this script builds ten -- one per rolling
    origin, each with its own computed ``split_windows`` and
    ``label_observation_date`` -- from the one checked-in build config. This
    constructs the dataclass directly from every config key that names one of
    its fields for that reason, not because a field is missing from the
    factory. The keys that name no field -- ``provider``, the ``rolling_*``
    calendar, ``selection_strategy`` -- are read by this script instead, and
    are what the manifest records.
    """

    names = {
        item.name
        for item in fields(AmazonReviewsProvider)
        if not item.name.startswith("_")
    }
    kwargs = {name: dataset_config[name] for name in names if name in dataset_config}
    for required in ("dataset_id", "reviews_path", "meta_path"):
        if required not in kwargs:
            raise ValueError(
                f"A rolling Amazon build config must declare {required!r}"
            )
    return AmazonReviewsProvider(**kwargs)


def _origin_provider_config(
    base_config: dict[str, Any],
    *,
    origin: int,
    windows: dict[str, list[str]],
) -> dict[str, Any]:
    """Return one origin's provider config with an as-of label cutoff."""

    config = dict(base_config)
    config.update(
        {
            "split_windows": {
                split: list(window) for split, window in windows.items()
            },
            "split_sizes": {},
            # The cutoff is the day the origin's own target quarter closes, so
            # no quarter after it can enter train, validation or the test block.
            "label_observation_date": quarter_start(int(origin) + 1).isoformat(),
        }
    )
    return config


def _test_instance_ids(origin_dir: Path) -> set[str]:
    """Return the instance ids one origin wrote to its test block."""

    path = origin_dir / "instances" / "test_id.jsonl"
    return {
        str(json.loads(line)["instance_id"])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _group_metadata(instances: Iterable[Instance]) -> dict[str, list[Instance]]:
    """Group instances by the coupling key that names one decision event."""

    groups: dict[str, list[Instance]] = {}
    for instance in instances:
        key = str(instance.optimization_metadata["coupling_key"])
        groups.setdefault(key, []).append(instance)
    return groups


def _audit_groups(instances: list[Instance], *, split: str) -> dict[str, Any]:
    """Check that every instance of one group repeats the group verbatim."""

    sizes: list[int] = []
    cardinalities: list[int] = []
    for key, rows in _group_metadata(instances).items():
        reference = _metadata(rows[0])
        for row in rows[1:]:
            other = _metadata(row)
            for field_name in GROUP_INVARIANT_FIELDS:
                if reference.get(field_name) != other.get(field_name):
                    raise ValueError(
                        f"Group {key!r} in split {split!r} disagrees about "
                        f"{field_name!r}: {reference.get(field_name)!r} against "
                        f"{other.get(field_name)!r}"
                    )
        assets = [str(asset) for asset in reference["assets"]]
        own = sorted(str(_metadata(row)["sku_id"]) for row in rows)
        if assets != sorted(assets) or len(set(assets)) != len(assets):
            raise ValueError(f"Group {key!r} assets are unsorted or repeated")
        if own != assets:
            raise ValueError(
                f"Group {key!r} in split {split!r} carries {len(own)} instances "
                f"for {len(assets)} declared assets"
            )
        size = int(reference["group_size"])
        cardinality = int(reference["cardinality"])
        if size != len(assets):
            raise ValueError(f"Group {key!r} declares a group_size of {size}")
        expected = mnl_cardinality(
            size,
            fraction=float(reference["cardinality_fraction"]),
            floor=int(reference["cardinality_floor"]),
        )
        if cardinality != expected or not 1 <= cardinality <= size:
            raise ValueError(
                f"Group {key!r} declares cardinality {cardinality}, but the "
                f"declared rule gives {expected} for {size} candidates"
            )
        sizes.append(size)
        cardinalities.append(cardinality)
    return {
        "groups": len(sizes),
        "instances": len(instances),
        "group_size": _span(sizes),
        "cardinality": _span(cardinalities),
    }


def validate_rolling_temporal_integrity(
    instances_by_split: dict[str, list[Instance]], origin_quarter: str
) -> dict[str, Any]:
    """Validate one origin: one target quarter, one anchor, history before it.

    The checks are the ones a rolling design can fail silently. The test block
    must be exactly the origin's quarter and share one anchor; every coupled
    group must be internally consistent; both history blocks must close on or
    before that anchor and must not contain the origin's quarter; and no
    instance may appear twice.
    """

    test_rows = instances_by_split.get("test_id", [])
    if not test_rows:
        raise ValueError(f"Rolling origin {origin_quarter} has no test instances")
    observed = sorted({str(_metadata(row)["target_quarter"]) for row in test_rows})
    if observed != [str(origin_quarter)]:
        raise ValueError(
            f"test_id must hold only {origin_quarter}, found {observed}"
        )
    anchors = {str(_metadata(row)["anchor_date"]) for row in test_rows}
    if len(anchors) != 1:
        raise ValueError("One rolling origin must have one shared anchor date")
    anchor = anchors.pop()
    if anchor != quarter_start(parse_quarter_label(origin_quarter)).isoformat():
        raise ValueError(
            f"Anchor {anchor} is not the first day of {origin_quarter}"
        )

    all_ids: list[str] = []
    for rows in instances_by_split.values():
        all_ids.extend(str(row.instance_id) for row in rows)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Materialized rolling origin contains duplicate instance IDs")

    audits = {
        split: _audit_groups(instances_by_split.get(split, []), split=split)
        for split in POPULATED_SPLITS
    }

    history_quarters: dict[str, list[str]] = {}
    for split in ("train", "val"):
        rows = instances_by_split.get(split, [])
        if not rows:
            raise ValueError(f"Rolling origin {origin_quarter} has no {split} history")
        quarters = sorted({str(_metadata(row)["target_quarter"]) for row in rows})
        ends = {str(_metadata(row)["target_date"]) for row in rows}
        if str(origin_quarter) in quarters:
            raise ValueError(f"{split} contains the origin quarter {origin_quarter}")
        if max(ends) > anchor:
            raise ValueError(
                f"{split} carries a label completed at {max(ends)}, after the "
                f"anchor {anchor}"
            )
        history_quarters[split] = quarters
    if max(history_quarters["train"]) >= min(history_quarters["val"]):
        raise ValueError("train quarters must all precede the validation quarters")

    return {
        "origin_quarter": str(origin_quarter),
        "anchor_date": anchor,
        "train_quarters": history_quarters["train"],
        "validation_quarters": history_quarters["val"],
        "history_ends_before_anchor": True,
        "duplicate_instance_ids": len(all_ids) - len(set(all_ids)),
        "group_audit": audits,
    }


def _write_origin_dataset(
    dataset_config: dict[str, Any],
    *,
    provider: AmazonReviewsProvider,
    output_dir: Path,
    seed: int,
    origin: int,
    origin_index: int,
    origin_count: int,
    windows: dict[str, list[str]],
    boundaries: dict[str, str],
) -> dict[str, Any]:
    """Materialize one origin and return its manifest payload."""

    built = provider.build_all(seed=int(seed))
    instances_by_split: dict[str, list[Instance]] = {
        split: sorted(built.get(split, []), key=_instance_sort_key)
        for split in VALID_SPLITS
    }
    for split in ("test_ood_style", "test_ood_regime"):
        if instances_by_split[split]:
            raise ValueError(
                f"A rolling origin writes no {split} instances, got "
                f"{len(instances_by_split[split])}"
            )
    origin_quarter = quarter_label(int(origin))
    for rows in instances_by_split.values():
        for row in rows:
            row.optimization_metadata.update(
                {
                    "rolling_origin_index": int(origin_index),
                    "rolling_origin_count": int(origin_count),
                    "rolling_origin_target_quarter": origin_quarter,
                    "rolling_train_start_date": boundaries["train_start_date"],
                    "rolling_train_end_date": boundaries["train_end_date"],
                    "rolling_validation_start_date": boundaries[
                        "validation_start_date"
                    ],
                    "rolling_validation_end_date": boundaries[
                        "validation_end_date"
                    ],
                }
            )
    integrity = validate_rolling_temporal_integrity(instances_by_split, origin_quarter)
    instances_dir = output_dir / "instances"
    instances_dir.mkdir(parents=True, exist_ok=True)
    for split in VALID_SPLITS:
        write_jsonl(instances_by_split[split], instances_dir / f"{split}.jsonl")
    write_jsonl(
        [row for split in VALID_SPLITS for row in instances_by_split[split]],
        output_dir / "instances_all.jsonl",
    )
    provider_metadata = dict(provider.build_metadata())
    group_rules = dict(provider_metadata.get("assortment_groups") or {})
    manifest = {
        "dataset_id": dataset_config["dataset_id"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "output_dir": _manifest_safe_path(output_dir),
        "assortment_formulation": "mnl",
        "rolling_origin": {
            "index": int(origin_index),
            "count": int(origin_count),
            "target_quarter": origin_quarter,
            "train_window": list(windows["train"]),
            "validation_window": list(windows["val"]),
            **boundaries,
        },
        "total_instances": sum(len(rows) for rows in instances_by_split.values()),
        "split_counts": {
            split: len(instances_by_split[split]) for split in VALID_SPLITS
        },
        "assortment_groups": {
            **group_rules,
            "audited": integrity["group_audit"],
        },
        "rolling_integrity": integrity,
        "provider_metadata": provider_metadata,
        "offline_materialization": True,
    }
    write_json(manifest, output_dir / "manifest.json")
    return manifest


def materialize(
    dataset_config: dict[str, Any],
    *,
    output_dir: str | Path,
    seed: int = DEFAULT_SEED_START,
    origins: int | None = None,
) -> dict[str, Any]:
    """Build one seed-specific dataset for each declared rolling origin.

    ``seed`` is the first seed in the origin sequence: origin ``i`` is written
    to ``output_dir/s{seed + i}``. The review and metadata files are read once
    and shared by every origin, because they do not depend on the window.
    """

    if str(dataset_config.get("assortment_formulation")) != "mnl":
        raise ValueError(
            "Rolling Amazon materialization requires assortment_formulation='mnl'"
        )
    if str(dataset_config.get("held_out_subcategory", "")):
        raise ValueError(
            "A rolling Amazon origin has no style split, so held_out_subcategory "
            "must be empty; a declared family would silently be dropped from "
            "every split instead"
        )
    origin_count = int(
        origins
        if origins is not None
        else dataset_config.get("rolling_origins", DEFAULT_ORIGINS)
    )
    origin_quarters = rolling_origin_quarters(
        str(dataset_config["rolling_first_origin_quarter"]), origin_count
    )
    train_quarters = int(
        dataset_config.get("rolling_train_quarters", DEFAULT_TRAIN_QUARTERS)
    )
    validation_quarters = int(
        dataset_config.get(
            "rolling_validation_quarters", DEFAULT_VALIDATION_QUARTERS
        )
    )
    observed_through = parse_date(dataset_config.get("label_observation_date"))
    if observed_through is not None:
        last_close = quarter_start(origin_quarters[-1] + 1)
        if last_close > observed_through:
            raise ValueError(
                f"Origin {quarter_label(origin_quarters[-1])} closes on "
                f"{last_close.isoformat()}, after the declared "
                f"label_observation_date {observed_through.isoformat()}"
            )
    target = Path(str(expand_config_values(output_dir)))
    target.mkdir(parents=True, exist_ok=True)

    panel = build_count_panel(str(expand_config_values(dataset_config["reviews_path"])))
    metadata_index = read_metadata_index(
        str(expand_config_values(dataset_config["meta_path"]))
    )

    index_rows: list[dict[str, Any]] = []
    total_instances = 0
    test_instance_ids: set[str] = set()
    for origin_index, origin in enumerate(origin_quarters):
        origin_seed = int(seed) + origin_index
        windows = origin_windows(
            origin,
            train_quarters=train_quarters,
            validation_quarters=validation_quarters,
        )
        boundaries = origin_boundaries(origin, windows)
        provider = _build_provider(
            _origin_provider_config(
                dataset_config, origin=origin, windows=windows
            )
        )
        provider.preload_corpus(panel, metadata_index)
        origin_manifest = _write_origin_dataset(
            dataset_config,
            provider=provider,
            output_dir=target / f"s{origin_seed}",
            seed=origin_seed,
            origin=origin,
            origin_index=origin_index,
            origin_count=len(origin_quarters),
            windows=windows,
            boundaries=boundaries,
        )
        total_instances += int(origin_manifest["total_instances"])
        audit = origin_manifest["rolling_integrity"]["group_audit"]["test_id"]
        # Every (item, quarter) may appear in exactly one origin's test block.
        origin_ids = _test_instance_ids(target / f"s{origin_seed}")
        clash = origin_ids & test_instance_ids
        if clash:
            raise ValueError(
                f"{len(clash)} test instances appear in two origins, first "
                f"{sorted(clash)[0]}"
            )
        test_instance_ids |= origin_ids
        index_rows.append(
            {
                "origin_index": origin_index,
                "seed": origin_seed,
                "target_quarter": quarter_label(origin),
                "path": f"s{origin_seed}",
                "train_window": list(windows["train"]),
                "validation_window": list(windows["val"]),
                "test_instances": int(origin_manifest["split_counts"]["test_id"]),
                "groups": int(audit["groups"]),
                "groups_dropped_below_min_size": int(
                    origin_manifest["provider_metadata"]["split_pools"]["test_id"][
                        "groups_dropped_below_min_size"
                    ]
                ),
                "group_size": dict(audit["group_size"]),
                "cardinality": dict(audit["cardinality"]),
                **boundaries,
            }
        )
    rules = dict(index_rows[0]) if index_rows else {}
    manifest = {
        "dataset_id": dataset_config["dataset_id"],
        "dataset_config_path": _manifest_safe_path(
            dataset_config.get("_config_path", "")
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed_start": int(seed),
        "seed_end": int(seed) + len(origin_quarters) - 1,
        "output_dir": _manifest_safe_path(target),
        "assortment_formulation": "mnl",
        "total_instances": total_instances,
        "distinct_test_instances": len(test_instance_ids),
        "rolling_origins": {
            "count": len(index_rows),
            "target_quarters": [row["target_quarter"] for row in index_rows],
            "train_quarters": train_quarters,
            "validation_quarters": validation_quarters,
            "seed_to_origin": index_rows,
            "selection_rule": (
                "The origin run is declared in the dataset config as a first "
                "quarter and a count, so it is fixed before any build. Origin i "
                "is materialized under its own seed directory with a trailing "
                "history that closes at its anchor."
            ),
            "cardinality_rule": (
                "K = min(n, max(cardinality_floor, ceil(cardinality_fraction * "
                "n))) for a group of n candidates."
            ),
            "group_rule": (
                "One decision event is one product family in one target "
                "quarter. A family with fewer than min_group_size eligible "
                "candidates is dropped and counted; one with more than "
                "max_group_size keeps the candidates most reviewed in the "
                "quarter before the anchor."
            ),
        },
        "offline_materialization": True,
    }
    if rules:
        manifest["rolling_origins"]["first_origin_boundaries"] = {
            key: rules[key]
            for key in (
                "train_start_date",
                "train_end_date",
                "validation_start_date",
                "validation_end_date",
                "anchor_date",
                "target_date",
            )
        }
    write_json(manifest, target / "manifest.json")
    return manifest


def main() -> None:
    """Materialize the rolling Amazon assortment cell from the command line."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset-config",
        default="configs/dataset/amazon_assortment_rolling_build.yaml",
    )
    parser.add_argument(
        "--output-dir",
        default="${TEXTPREDOPT_DATA}/amazon_reviews/amazon_assortment_rolling",
    )
    parser.add_argument(
        "--seed-start",
        "--seed",
        dest="seed_start",
        type=int,
        default=DEFAULT_SEED_START,
        help="First seed/origin index; ten origins use seed_start..seed_start+9.",
    )
    parser.add_argument("--origins", type=int, default=None)
    args = parser.parse_args()
    dataset_config = load_config(args.dataset_config)
    dataset_config["_config_path"] = str(Path(args.dataset_config))
    manifest = materialize(
        dataset_config,
        output_dir=args.output_dir,
        seed=int(args.seed_start),
        origins=args.origins,
    )
    origins = manifest["rolling_origins"]
    print(
        f"Wrote {manifest['total_instances']} instances across "
        f"{origins['count']} rolling origins "
        f"({origins['target_quarters'][0]}..{origins['target_quarters'][-1]}) "
        f"to {manifest['output_dir']}"
    )


if __name__ == "__main__":
    main()
