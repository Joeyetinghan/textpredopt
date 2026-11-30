"""Materialize a continuous StockNet portfolio on rolling temporal origins.

The ordinary StockNet materializer is seed-oriented and keeps the historical
sector holdout/regime splits.  A continuous portfolio needs a different unit of
evaluation: one origin is one chronological target trading day, and all names
with usable text at that origin form one coupled portfolio.  This script keeps
the provider's train/validation history, selects a deterministic set of test
origin dates, and writes the usual five JSONL files so the existing
``materialized_instances`` provider can replay the result offline.

No network access is performed.  The only inputs are a StockNet build config
and the already staged ``price/raw`` and ``tweet/raw`` trees.  The manifest
records the selected origin dates and the covariance cutoff audit, making an
accidental change in the temporal construction visible before evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import secrets
import sys
from dataclasses import fields
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

# Running this file as a script puts scripts/ on sys.path rather than the
# repository root.  Restore both roots before importing the adapter package.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPOSITORY_ROOT, _REPOSITORY_ROOT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from textpredopt.adapters.stocknet import MAX_TARGET_GAP_DAYS, StockNetPortfolioProvider  # noqa: E402
from textpredopt.benchmark.config import (  # noqa: E402
    DATA_ROOT_ENV_VAR,
    data_root,
    expand_config_values,
    load_config,
)
from textpredopt.benchmark.io import write_json, write_jsonl  # noqa: E402
from textpredopt.harness.dataset_versioning import VALID_SPLITS  # noqa: E402
from textpredopt.representations.stocknet_paper_view import pseudonymize_origin  # noqa: E402


DEFAULT_ORIGINS = 10


def _manifest_safe_path(path: str | Path) -> str | dict[str, Any]:
    """Return ``path`` in a form a checked-in manifest can carry.

    A manifest must never record a contributor's absolute filesystem layout.
    A path inside the staged-data root is written as
    ``${TEXTPREDOPT_DATA}/<relative>``; one inside the repository but outside
    the data root (a config file, a test fixture) is written relative to the
    repository root instead. Anything outside both -- an unusual out-of-tree
    override -- is reduced to its basename with a ``path_outside_data_root``
    flag rather than leaked verbatim.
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


def _target_date(instance: Any) -> str:
    """Read the target trading day from optimization metadata."""

    return str(instance.optimization_metadata["target_date"])


def _anchor_date(instance: Any) -> str:
    """Read the decision anchor without treating it as a model feature."""

    return str(instance.optimization_metadata["anchor_date"])


def _instance_sort_key(instance: Any) -> tuple[str, str]:
    ticker = str(instance.structured_covariates["skus"][0]["sku_id"])
    return _target_date(instance), ticker


def _group_by_origin(instances: Iterable[Any]) -> dict[str, list[Any]]:
    """Group instances by target date in deterministic ticker order."""

    groups: dict[str, list[Any]] = {}
    for instance in sorted(instances, key=_instance_sort_key):
        groups.setdefault(_target_date(instance), []).append(instance)
    return groups


def select_rolling_origin_dates(
    instances: Iterable[Any], *, count: int = DEFAULT_ORIGINS
) -> list[str]:
    """Choose ``count`` distinct chronological target dates.

    The dates are taken in their original chronological order.  Taking the
    first eligible run (rather than selecting dates after inspecting returns)
    gives a consecutive, ex-ante origin sequence.  The helper preserves every
    date when the available corpus has fewer than the requested origins.
    Callers that require an exact count should use
    ``require_origin_count`` below (the command-line materializer does).
    """

    requested = int(count)
    if requested <= 0:
        raise ValueError("count must be positive")
    dates = sorted(_group_by_origin(instances))
    if not dates:
        raise ValueError("No eligible target dates are available")
    return dates[:requested]


def require_origin_count(
    instances: Iterable[Any], *, count: int = DEFAULT_ORIGINS
) -> list[str]:
    """Select origins and require the requested count to be available."""

    selected = select_rolling_origin_dates(instances, count=count)
    if len(selected) != int(count):
        raise RuntimeError(
            f"Requested {int(count)} rolling origins, but only {len(selected)} "
            "distinct eligible target dates are available"
        )
    return selected


def _annotate_origins(
    instances: Iterable[Any], origin_dates: list[str]
) -> list[Any]:
    """Stamp an origin index in non-feature metadata and return sorted rows."""

    origin_index = {day: index for index, day in enumerate(origin_dates)}
    result: list[Any] = []
    for instance in instances:
        day = _target_date(instance)
        if day not in origin_index:
            continue
        metadata = instance.optimization_metadata
        metadata["rolling_origin_index"] = origin_index[day]
        metadata["rolling_origin_count"] = len(origin_dates)
        metadata["rolling_origin_target_date"] = day
        result.append(instance)
    return sorted(result, key=_instance_sort_key)


def validate_rolling_temporal_integrity(
    instances_by_split: dict[str, list[Any]], origin_dates: list[str]
) -> dict[str, Any]:
    """Validate disjoint chronological origins and pre-anchor covariance data."""

    if not origin_dates or origin_dates != sorted(set(origin_dates)):
        raise ValueError("origin_dates must be non-empty, sorted and distinct")
    test_rows = instances_by_split.get("test_id", [])
    observed_test_dates = sorted({_target_date(row) for row in test_rows})
    if observed_test_dates != origin_dates:
        raise ValueError(
            "test_id must contain exactly the requested rolling-origin dates"
        )
    test_anchors = {_anchor_date(row) for row in test_rows}
    if len(test_anchors) > 1:
        raise ValueError("One rolling origin must have one shared anchor date")
    test_asset_sets = {
        tuple(str(asset) for asset in row.optimization_metadata.get("covariance_assets", []))
        for row in test_rows
    }
    if len(test_asset_sets) > 1:
        raise ValueError("Covariance assets are not aligned across one origin")
    all_ids: list[str] = []
    for rows in instances_by_split.values():
        all_ids.extend(str(row.instance_id) for row in rows)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Materialized rolling origins contain duplicate instance IDs")

    # The historical blocks must end before the first evaluation origin.  Empty
    # validation blocks are allowed for a deliberately tiny fixture, but the
    # test origins themselves may never be mixed with another split.
    first_origin = origin_dates[0]
    for split in ("train", "val"):
        dates = {_target_date(row) for row in instances_by_split.get(split, [])}
        if dates and max(dates) >= first_origin:
            raise ValueError(f"{split} contains a target on/after the first origin")

    covariance_rows = 0
    covariance_cutoff_violations: list[str] = []
    covariance_alignment_violations: list[str] = []
    for row in test_rows:
        metadata = row.optimization_metadata
        anchor = _anchor_date(row)
        cutoff = str(metadata.get("covariance_end_date", ""))
        if not cutoff or cutoff >= anchor:
            covariance_cutoff_violations.append(str(row.instance_id))
        assets = [str(asset) for asset in metadata.get("covariance_assets", [])]
        matrix = metadata.get("covariance_matrix", metadata.get("covariance", []))
        covariance_row = metadata.get("covariance_row", [])
        try:
            dimension = len(assets)
            matrix_shape = (len(matrix), len(matrix[0])) if matrix else (0, 0)
        except (TypeError, IndexError):
            dimension, matrix_shape = 0, (0, 0)
        previous_weights = metadata.get("previous_weights", {})
        if (
            dimension < 1
            or len(covariance_row) != dimension
            or int(metadata.get("covariance_observations", 0)) < 2
            or set(previous_weights) != set(assets)
            or not math.isclose(
                sum(float(value) for value in previous_weights.values()),
                1.0,
                abs_tol=1e-8,
            )
            or (matrix and matrix_shape != (dimension, dimension))
        ):
            covariance_alignment_violations.append(str(row.instance_id))
        else:
            covariance_rows += 1
            values = [float(value) for value in covariance_row]
            if matrix:
                values.extend(
                    float(value) for matrix_row in matrix for value in matrix_row
                )
            if not all(math.isfinite(value) for value in values):
                covariance_alignment_violations.append(str(row.instance_id))
    if covariance_cutoff_violations:
        raise ValueError(
            "Covariance includes data on/after its anchor for instances: "
            + ", ".join(covariance_cutoff_violations[:5])
        )
    if covariance_alignment_violations:
        raise ValueError(
            "Covariance metadata is not aligned for instances: "
            + ", ".join(covariance_alignment_violations[:5])
        )
    return {
        "distinct_origin_dates": len(origin_dates),
        "origin_dates": list(origin_dates),
        "duplicate_instance_ids": len(all_ids) - len(set(all_ids)),
        "covariance_rows_audited": covariance_rows,
        "covariance_cutoff_rule": "covariance_end_date < anchor_date",
        "train_val_before_first_origin": True,
    }


def _build_provider(dataset_config: dict[str, Any]) -> StockNetPortfolioProvider:
    """Build the StockNet adapter without importing the optimization runner."""

    names = {
        item.name
        for item in fields(StockNetPortfolioProvider)
        if item.name != "_metadata" and item.name != "_candidates"
    }
    kwargs = {name: dataset_config[name] for name in names if name in dataset_config}
    try:
        return StockNetPortfolioProvider(**kwargs)
    except TypeError as exc:
        raise ValueError(
            "Rolling StockNet config must provide dataset_id, price_dir and tweet_dir"
        ) from exc


def _market_price_days(provider: StockNetPortfolioProvider) -> list[date]:
    """Return the observed market calendar used for rolling boundaries.

    StockNet contains ticker-specific gaps, so intersecting all 88 histories
    can drop genuine exchange sessions. The union is used only to place the
    ex-ante date boundaries; each asset still has to pass the provider's own
    history and covariance checks.
    """

    tickers = provider._resolved_tickers()
    if not tickers:
        raise ValueError("No tickers available for a rolling calendar")
    histories = provider._price_histories(tickers)
    return sorted(
        {
            day
            for ticker in tickers
            for day in histories[ticker].days
        }
    )


def _rolling_boundaries(
    *,
    origin: Any,
    market_days: list[date],
    train_trading_days: int,
    validation_trading_days: int,
) -> dict[str, str]:
    """Build fixed-length train/validation boundaries before one origin.

    ``origin`` is one already-eligible candidate.  Its anchor is the last
    information timestamp, so validation ends on that anchor date.  The
    boundaries are derived from the observed market calendar rather than from
    realized returns or tweets; this keeps the rolling design ex ante and
    avoids choosing dates around outcomes.
    """

    train_days = int(train_trading_days)
    validation_days = int(validation_trading_days)
    if train_days <= 0 or validation_days <= 0:
        raise ValueError("rolling train/validation windows must be positive")
    anchor = date.fromisoformat(_anchor_date(origin))
    try:
        anchor_index = market_days.index(anchor)
    except ValueError as exc:
        raise ValueError(f"Origin anchor {anchor} is not on the common price calendar") from exc
    train_end_index = anchor_index - validation_days
    train_start_index = train_end_index - train_days + 1
    if train_start_index < 0 or train_end_index < 0:
        raise ValueError(
            f"Not enough pre-anchor history for {train_days} train and "
            f"{validation_days} validation trading days at {anchor}"
        )
    return {
        "train_start_date": market_days[train_start_index].isoformat(),
        "train_end_date": market_days[train_end_index].isoformat(),
        "validation_start_date": market_days[train_end_index + 1].isoformat(),
        "validation_end_date": anchor.isoformat(),
    }


def _paper_dates(
    provider: StockNetPortfolioProvider, groups: dict[str, list[Any]], market_days: list[date], count: int,
) -> list[str]:
    """Select the first and last eligible session of each month in the paper calendar."""
    histories = provider._price_histories(provider._resolved_tickers())
    covered_days = {date.fromisoformat(day) for day in groups}
    monthly: dict[str, list[str]] = {}
    for day in sorted(groups):
        target = date.fromisoformat(day)
        rows = groups[day]
        if target.year not in (2014, 2015) or len(rows) < 10:
            continue
        if min(row.optimization_metadata["covariance_observations"] for row in rows) < 60:
            continue
        # Check the price-bar anchors before excluding tickers without tweets.
        anchors = set()
        for history in histories.values():
            index = history.index_of(target)
            if index and provider._covariates(history, index - 1) is not None:
                anchor = history.bars[index - 1].day
                if anchor.year in (2014, 2015) and (target - anchor).days <= MAX_TARGET_GAP_DAYS:
                    anchors.add(anchor)
        if len(anchors) != 1:
            continue
        end = market_days.index(anchors.pop()) + 1
        if end < 25:
            continue
        if covered_days.isdisjoint(market_days[end - 25:end - 5]):
            continue
        if covered_days.isdisjoint(market_days[end - 5:end]):
            continue
        monthly.setdefault(day[:7], []).append(day)
    if len(monthly) != 24 or any(len(days) < 2 for days in monthly.values()):
        raise ValueError("Paper schedule requires two eligible dates in every month of 2014 and 2015")
    dates = [day for days in monthly.values() for day in (days[0], days[-1])]
    if not 1 <= count <= len(dates):
        raise ValueError("Paper schedule supports 1 to 48 test dates")
    return dates[:count]


def _origin_provider_config(
    base_config: dict[str, Any], *, origin: Any, boundaries: dict[str, str]
) -> dict[str, Any]:
    """Return one origin's provider config with an as-of label cutoff."""

    config = dict(base_config)
    config.update(
        {
            # This is the fixed-length rolling-history construction.  The
            # label cutoff is exactly the selected target, so no later target
            # can enter train, validation, or the one-row test block.
            "min_target_date": boundaries["train_start_date"],
            "train_end_date": boundaries["train_end_date"],
            "val_end_date": boundaries["validation_end_date"],
            "label_observation_date": _target_date(origin),
            "enable_regime_split": False,
            "holdout_sector": "",
            "sampling_blocks": 1,
        }
    )
    return config


def _write_origin_dataset(
    dataset_config: dict[str, Any],
    *,
    output_dir: Path,
    seed: int,
    origin: Any,
    origin_index: int,
    origin_count: int,
    boundaries: dict[str, str],
    secret: bytes,
    salt_id: str,
) -> dict[str, Any]:
    """Materialize one seed/origin pair and return its manifest payload."""

    provider = _build_provider(
        _origin_provider_config(dataset_config, origin=origin, boundaries=boundaries)
    )
    built = provider.build_all(seed=int(seed))
    target_date = _target_date(origin)
    observed = sorted({_target_date(row) for row in built.get("test_id", [])})
    if observed != [target_date]:
        raise ValueError(
            f"Rolling provider for {target_date} produced test targets {observed}"
        )
    instances_by_split: dict[str, list[Any]] = {
        "train": sorted(built.get("train", []), key=_instance_sort_key),
        "val": sorted(built.get("val", []), key=_instance_sort_key),
        "test_id": [],
        "test_ood_style": [],
        "test_ood_regime": [],
    }
    # All rows in this materialization carry the origin's boundary declaration
    # in optimization metadata.  These fields are withheld from covariates by
    # construction and let the manifest audit which history each origin used.
    for split in ("train", "val", "test_id"):
        rows = built.get(split, [])
        for row in rows:
            metadata = row.optimization_metadata
            metadata["rolling_origin_index"] = int(origin_index)
            metadata["rolling_origin_count"] = int(origin_count)
            metadata["rolling_origin_target_date"] = target_date
            metadata.update(
                {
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
        if split == "test_id":
            instances_by_split[split] = sorted(rows, key=_instance_sort_key)
        elif split in instances_by_split:
            instances_by_split[split] = sorted(rows, key=_instance_sort_key)
    if not instances_by_split["test_id"]:
        raise ValueError(f"Rolling origin {target_date} has no eligible test rows")
    integrity = validate_rolling_temporal_integrity(
        instances_by_split, [target_date]
    )
    origin_number = origin_index + 1
    paper_clock = provider.paper_clock
    origin_id = f"stocknet-temporal-v2-origin-{origin_number:03d}" if paper_clock else f"origin-{origin_number:02d}"
    instances_by_split = pseudonymize_origin(
        instances_by_split, origin_id=origin_id, secret=secret, salt_id=salt_id,
        ticker_lexicon=dataset_config.get("ticker_lexicon", {}), paper_clock=paper_clock,
        max_text_characters=int(dataset_config.get("max_text_characters", 3000)),
    )
    instances_dir = output_dir / "instances"
    instances_dir.mkdir(parents=True, exist_ok=True)
    for split in VALID_SPLITS:
        write_jsonl(instances_by_split[split], instances_dir / f"{split}.jsonl")
    write_jsonl(
        [row for split in VALID_SPLITS for row in instances_by_split[split]],
        output_dir / "instances_all.jsonl",
    )
    provider_metadata = dict(provider.build_metadata())
    provider_metadata.pop("holdout_tickers", None)
    manifest = {
        "dataset_id": dataset_config["dataset_id"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "output_dir": _manifest_safe_path(output_dir),
        "portfolio_formulation": "continuous_mean_variance",
        "rolling_origin": {
            "index": int(origin_index),
            "count": int(origin_count),
            "target_date": target_date,
            "anchor_date": _anchor_date(origin),
            **boundaries,
        },
        "total_instances": sum(len(rows) for rows in instances_by_split.values()),
        "split_counts": {
            split: len(instances_by_split[split]) for split in VALID_SPLITS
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
    seed: int = 13,
    origins: int = DEFAULT_ORIGINS,
    schedule: str = "historical",
) -> dict[str, Any]:
    """Build one seed-specific dataset for each of ten rolling origins.

    ``seed`` is the first seed in the origin sequence.  Origin ``i`` is
    materialized at ``output_dir/s{seed + i}``, so a runtime config using
    ``{seed}`` can evaluate each origin once and a multiseed report's groups
    are genuinely independent chronological events rather than repeats.
    """

    if str(dataset_config.get("portfolio_formulation")) != "continuous_mean_variance":
        raise ValueError(
            "Rolling StockNet materialization requires portfolio_formulation="
            "'continuous_mean_variance'"
        )
    target = Path(str(expand_config_values(output_dir)))
    supplied = os.environ.get("TEXTPREDOPT_STOCKNET_PSEUDONYM_KEY")
    secret = supplied.encode("utf-8") if supplied else secrets.token_bytes(32)
    salt_id = hashlib.sha256(secret).hexdigest()[:16]
    if schedule not in ("paper", "historical"):
        raise ValueError(f"Unknown Stock schedule: {schedule}")
    if schedule == "paper":
        dataset_config = {**dataset_config, "paper_clock": True, "min_target_date": "2014-01-01",
                          "label_observation_date": "2015-12-31", "sampling_blocks": 1,
                          "holdout_sector": "", "enable_regime_split": False}
    provider = _build_provider(dataset_config)
    market_days = _market_price_days(provider)
    baseline = provider.build_all(seed=int(seed))
    if schedule == "paper":
        origins_by_date = _group_by_origin(row for rows in baseline.values() for row in rows)
        origin_dates = _paper_dates(provider, origins_by_date, market_days, origins)
        train_window, validation_window = 20, 5
    else:
        origins_by_date = _group_by_origin(baseline["test_id"])
        candidates = [row for rows in origins_by_date.values()
                      if len({_anchor_date(row) for row in rows}) == 1 for row in rows]
        origin_dates = require_origin_count(candidates, count=origins)
        train_window = int(dataset_config.get("rolling_train_trading_days", 40))
        validation_window = int(dataset_config.get("rolling_validation_trading_days", 10))
    root = target
    root.mkdir(parents=True, exist_ok=True)
    index_rows: list[dict[str, Any]] = []
    total_instances = 0
    for origin_index, (origin_seed, origin_date) in enumerate(
        zip(range(int(seed), int(seed) + len(origin_dates)), origin_dates)
    ):
        origin = origins_by_date[origin_date][0]
        boundaries = _rolling_boundaries(
            origin=origin,
            market_days=market_days,
            train_trading_days=train_window,
            validation_trading_days=validation_window,
        )
        origin_manifest = _write_origin_dataset(
            dataset_config,
            output_dir=root / f"s{origin_seed}",
            seed=origin_seed,
            origin=origin,
            origin_index=origin_index,
            origin_count=len(origin_dates),
            boundaries=boundaries,
            secret=secret,
            salt_id=salt_id,
        )
        total_instances += int(origin_manifest["total_instances"])
        index_rows.append(
            {
                "origin_index": origin_index,
                "seed": origin_seed,
                "target_date": origin_date,
                "anchor_date": _anchor_date(origin),
                "path": f"s{origin_seed}",
                **boundaries,
            }
        )
    manifest = {
        "dataset_id": dataset_config["dataset_id"],
        "dataset_config_path": _manifest_safe_path(
            dataset_config.get("_config_path", "")
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed_start": int(seed),
        "seed_end": int(seed) + len(origin_dates) - 1,
        "output_dir": _manifest_safe_path(root),
        "portfolio_formulation": "continuous_mean_variance",
        "total_instances": total_instances,
        "rolling_origins": {
            "count": len(index_rows),
            "distinct_target_dates": len({row["target_date"] for row in index_rows}),
            "target_dates": [row["target_date"] for row in index_rows],
            "seed_to_origin": index_rows,
            "train_trading_days": train_window,
            "validation_trading_days": validation_window,
            "schedule": schedule,
            "selection_rule": ("First and last eligible test dates per month, in chronological order."
                               if schedule == "paper" else "First consecutive eligible test dates."),
        },
        "offline_materialization": True,
    }
    write_json(manifest, target / "manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-config",
        default="configs/dataset/stocknet_portfolio_rolling_build.yaml",
    )
    parser.add_argument(
        "--output-dir",
        default="${TEXTPREDOPT_DATA}/stocknet/stocknet_portfolio_rolling",
    )
    parser.add_argument(
        "--seed-start",
        "--seed",
        dest="seed_start",
        type=int,
        default=13,
        help="First seed/origin index; ten origins use seed_start..seed_start+9.",
    )
    parser.add_argument("--schedule", choices=("paper", "historical"), default="historical")
    parser.add_argument("--origins", type=int, default=None)
    args = parser.parse_args()
    dataset_config = load_config(args.dataset_config)
    dataset_config["_config_path"] = str(Path(args.dataset_config))
    origin_count = int(
        args.origins
        if args.origins is not None
        else dataset_config.get("rolling_origins", DEFAULT_ORIGINS)
    )
    manifest = materialize(
        dataset_config,
        output_dir=args.output_dir,
        seed=int(args.seed_start),
        origins=origin_count,
        schedule=args.schedule,
    )
    print(
        f"Wrote {manifest['total_instances']} instances across "
        f"{manifest['rolling_origins']['distinct_target_dates']} rolling origins "
        f"to {manifest['output_dir']}"
    )


if __name__ == "__main__":
    main()
