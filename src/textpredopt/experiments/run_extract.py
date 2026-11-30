"""Run only the extraction stage, or pre-populate the extraction cache.

Two modes:

``--config <experiment>``
    Run the extraction stage of one experiment config and write the JSONL
    extraction artifacts, as before.  With ``--dry-run`` it prints the exact
    ``cli_json`` prompt for one instance and calls nothing.

``--dataset <config> --extractor <config>``
    Pre-extract every document of every seed's dataset into the persistent
    extraction cache and report hits, misses, and parse successes per split.
    This is the GPU-side half of the benchmark: once the cache is staged, every
    sweep replays from it with no model access.  The command is idempotent, so a
    resumed or re-queued job skips the documents it already cached.

``--extractor <config> --list-cache-entries``
    List the cache entries one extractor id has used.  Entries shard by content
    hash rather than by extractor, so this scans the cache and filters on the
    ``extractor_ids`` each entry records; it calls no model and needs no
    dataset.

Throughout, one *document* is one extractor call over the text of one instance:
that call is the unit the cache stores, whether the instance carries one text
document or several.
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Mapping
from typing import Any, Sequence

from textpredopt.harness.config import load_config
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.harness.runner import (
    build_provider,
    ensure_semantic_provider_requests_allowed,
    generate_instances,
    load_experiment_bundle,
    run_extraction,
)
from textpredopt.representations import build_extractor
from textpredopt.representations.cache import (
    CacheStore,
    add_extraction_cache_arguments,
    extractor_uses_cache,
    open_extraction_cache,
    resolve_cache_mode,
)
from textpredopt.representations.prompt_templates import (
    REGISTERED_PROMPT_SETTING_IDS,
)


_OPTIMIZER_AWARE_PROMPT_MODES = frozenset(
    {"prediction_only", "decision_aware"}
)
_OPTIMIZER_AWARE_EXTRACTORS = frozenset(
    {
        "llm_json",
        "cyber_llm_json",
        "timemmd_llm_json",
        "amazon_llm_json",
        "stocknet_llm_json",
        "cli_json",
    }
)


def extractor_requires_optimizer_context(
    extractor_config: Mapping[str, Any],
) -> bool:
    """Identify new prompt profiles whose cache key needs optimizer inputs.

    Historical v1 extractor configs intentionally remain valid without an
    optimizer mapping.  New paired profiles opt in through a prompt mode,
    registered prompt setting, or the explicit marker below.  Wrappers inherit
    the requirement from their nested prompt extractor.
    """

    extractor_type = str(extractor_config.get("extractor", ""))
    if extractor_type in {"shuffled_text", "entity_date_probe"}:
        wrapped = extractor_config.get("wrapped_extractor")
        return isinstance(wrapped, Mapping) and extractor_requires_optimizer_context(
            wrapped
        )
    if extractor_type not in _OPTIMIZER_AWARE_EXTRACTORS:
        return False
    if bool(extractor_config.get("optimizer_context_required", False)):
        return True
    if str(extractor_config.get("prompt_mode", "")) in _OPTIMIZER_AWARE_PROMPT_MODES:
        return True
    if str(extractor_config.get("prompt_setting_id", "")) in REGISTERED_PROMPT_SETTING_IDS:
        return True
    return str(extractor_config.get("prompt_version", "")) in REGISTERED_PROMPT_SETTING_IDS


def _dataset_for_seed(
    dataset_config: dict[str, Any], seed: int, instances_dir_template: str | None
) -> dict[str, Any]:
    """Return the dataset config for one seed, applying the directory template."""

    config = copy.deepcopy(dataset_config)
    if instances_dir_template is None:
        return config
    if config.get("provider") != "materialized_instances":
        raise ValueError(
            "--instances-dir-template only applies to the "
            "'materialized_instances' provider"
        )
    config["instances_dir"] = instances_dir_template.format(seed=seed)
    return config


def precache_extractions(
    *,
    dataset_config: dict[str, Any],
    extractor_config: dict[str, Any],
    cache_store: CacheStore,
    seeds: int,
    seed_start: int,
    splits: Sequence[str],
    optimizer_config: Mapping[str, Any] | None = None,
    instances_dir_template: str | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    """Fill the extraction cache for every requested seed and split.

    Returns a report with one row per ``(seed, split)`` plus totals.  In
    ``readwrite`` mode misses are computed and written; in ``read`` mode a miss
    raises, which makes this an offline completeness audit of a staged cache.
    """

    if seeds <= 0:
        raise ValueError("seeds must be positive")
    unknown_splits = [split for split in splits if split not in VALID_SPLITS]
    if unknown_splits:
        raise ValueError(f"Unsupported splits: {unknown_splits}")
    extractor_id = str(extractor_config["extractor_id"])
    if not extractor_uses_cache(extractor_config):
        raise ValueError(
            f"Extractor {extractor_id!r} of type "
            f"{extractor_config.get('extractor')!r} is not served by the "
            "extraction cache, so there is nothing to pre-extract."
        )
    if extractor_requires_optimizer_context(extractor_config) and not isinstance(
        optimizer_config, Mapping
    ):
        raise ValueError(
            f"Extractor {extractor_id!r} is an optimizer-aware prompt profile; "
            "pre-cache requires an optimizer config mapping"
        )
    extractor = build_extractor(
        extractor_config,
        cache_store=cache_store,
        optimizer_config=optimizer_config,
    )
    rows: list[dict[str, Any]] = []
    for seed in range(seed_start, seed_start + seeds):
        provider = build_provider(
            _dataset_for_seed(dataset_config, seed, instances_dir_template)
        )
        for split in splits:
            instances = provider.build(split, seed)
            hits_before = cache_store.stats.hits
            misses_before = cache_store.stats.misses
            records = extractor.extract_all(instances)
            parse_ok = sum(1 for record in records if record.parse_ok)
            row = {
                "seed": seed,
                "split": split,
                "documents": len(instances),
                "hits": cache_store.stats.hits - hits_before,
                "misses": cache_store.stats.misses - misses_before,
                "parse_ok": parse_ok,
                "parse_failed": len(records) - parse_ok,
            }
            rows.append(row)
            if progress:
                print(format_row(extractor_id, row), flush=True)
    return {
        "extractor_id": extractor_id,
        "dataset_id": str(dataset_config["dataset_id"]),
        "cache_mode": cache_store.mode,
        "cache_root": str(cache_store.root),
        "seeds": list(range(seed_start, seed_start + seeds)),
        "splits": list(splits),
        "per_split": rows,
        "totals": {
            name: sum(int(row[name]) for row in rows)
            for name in ("documents", "hits", "misses", "parse_ok", "parse_failed")
        },
    }


def list_cached_entries(
    *, extractor_id: str, cache_store: CacheStore
) -> dict[str, Any]:
    """Return the keys of every cache entry recorded against ``extractor_id``.

    Entries are addressed by content, so two configs that differ only in name
    share one entry and both appear in its ``extractor_ids``.  This is the
    operator-facing way to ask what one named arm has cached.
    """

    keys = cache_store.keys_for_extractor(extractor_id)
    return {
        "extractor_id": extractor_id,
        "cache_root": str(cache_store.root),
        "cache_mode": cache_store.mode,
        "entries": keys,
        "count": len(keys),
    }


def format_row(extractor_id: str, row: dict[str, Any]) -> str:
    """Render one ``(seed, split)`` result as a single log line."""

    return (
        f"extractor={extractor_id} seed={row['seed']} split={row['split']} "
        f"documents={row['documents']} hits={row['hits']} misses={row['misses']} "
        f"parse_ok={row['parse_ok']} parse_failed={row['parse_failed']}"
    )


def format_report(report: dict[str, Any]) -> str:
    """Render the totals line printed after a pre-extraction run."""

    totals = report["totals"]
    return (
        f"extractor={report['extractor_id']} dataset={report['dataset_id']} "
        f"mode={report['cache_mode']} cache_root={report['cache_root']} "
        f"documents={totals['documents']} hits={totals['hits']} "
        f"misses={totals['misses']} parse_ok={totals['parse_ok']} "
        f"parse_failed={totals['parse_failed']}"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for both modes."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Experiment config to run the extraction stage for.")
    parser.add_argument("--dataset", help="Dataset config to pre-extract.")
    parser.add_argument("--extractor", help="Extractor config to pre-extract with.")
    parser.add_argument(
        "--optimizer",
        help=(
            "Optimizer config used to render optimizer-aware prompt context and "
            "derive the same extraction-cache identity as downstream fitting."
        ),
    )
    parser.add_argument("--seeds", type=int, default=1, help="Number of seeds to pre-extract.")
    parser.add_argument("--seed-start", type=int, default=7, help="First seed to pre-extract.")
    parser.add_argument(
        "--splits",
        nargs="*",
        default=list(VALID_SPLITS),
        help="Splits to pre-extract. Defaults to every split.",
    )
    parser.add_argument(
        "--instances-dir-template",
        default=None,
        help=(
            "Per-seed instances directory for materialized cells, with a "
            "'{seed}' placeholder. A stopgap: dataset providers that template "
            "their own paths supersede it."
        ),
    )
    parser.add_argument(
        "--list-cache-entries",
        action="store_true",
        help=(
            "List the cache entries recorded against --extractor's id and exit. "
            "Scans the cache; calls no model and needs no dataset."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the exact cli_json prompt for one instance without calling a CLI.",
    )
    parser.add_argument("--split", default="train", help="Split used with --dry-run.")
    parser.add_argument(
        "--instance-index", type=int, default=0, help="Zero-based instance index used with --dry-run."
    )
    add_extraction_cache_arguments(parser, default_when_cached="readwrite")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run one extraction stage, or pre-populate the extraction cache."""

    args = build_parser().parse_args(argv)
    if args.list_cache_entries:
        if not args.extractor or args.dataset or args.config:
            raise ValueError(
                "--list-cache-entries takes --extractor on its own, without "
                "--dataset or --config"
            )
        extractor_config = load_config(args.extractor)
        cache_store = open_extraction_cache(
            resolve_cache_mode(
                args.extraction_cache, [extractor_config], default_when_cached="read"
            ),
            args.extraction_cache_dir,
        )
        if cache_store is None:
            raise ValueError("Listing cache entries needs --extraction-cache read or readwrite")
        listing = list_cached_entries(
            extractor_id=str(extractor_config["extractor_id"]),
            cache_store=cache_store,
        )
        print(
            f"extractor={listing['extractor_id']} "
            f"cache_root={listing['cache_root']} entries={listing['count']}"
        )
        for key in listing["entries"]:
            print(key)
        return
    if args.dataset or args.extractor:
        if args.config:
            raise ValueError("--config cannot be combined with --dataset/--extractor")
        if not (args.dataset and args.extractor):
            raise ValueError("--dataset and --extractor must be given together")
        extractor_config = load_config(args.extractor)
        optimizer_config = load_config(args.optimizer) if args.optimizer else None
        cache_mode = resolve_cache_mode(
            args.extraction_cache,
            [extractor_config],
            default_when_cached="readwrite",
        )
        cache_store = open_extraction_cache(cache_mode, args.extraction_cache_dir)
        if cache_store is None:
            raise ValueError(
                "Pre-extraction needs --extraction-cache read or readwrite"
            )
        report = precache_extractions(
            dataset_config=load_config(args.dataset),
            extractor_config=extractor_config,
            cache_store=cache_store,
            seeds=args.seeds,
            seed_start=args.seed_start,
            splits=tuple(args.splits),
            optimizer_config=optimizer_config,
            instances_dir_template=args.instances_dir_template,
        )
        print(format_report(report))
        return

    if not args.config:
        raise ValueError("Pass either --config or --dataset with --extractor")
    bundle = load_experiment_bundle(args.config)
    if not args.dry_run:
        ensure_semantic_provider_requests_allowed(bundle)
    instances_by_split = generate_instances(bundle)
    if args.dry_run:
        if bundle["extractor"].get("extractor") != "cli_json":
            raise ValueError("--dry-run is available only for cli_json extractors")
        if args.split not in instances_by_split:
            raise ValueError(f"Unknown split for --dry-run: {args.split}")
        instances = instances_by_split[args.split]
        if not 0 <= args.instance_index < len(instances):
            raise ValueError("--instance-index is outside the selected split")
        extractor = build_extractor(
            bundle["extractor"],
            cache_store=CacheStore(mode="off"),
            optimizer_config=bundle.get("optimizer"),
        )
        print(extractor.prompt_for(instances[args.instance_index]))
        return
    cache_mode = resolve_cache_mode(
        args.extraction_cache,
        [bundle["extractor"]],
        default_when_cached="readwrite",
    )
    run_extraction(
        bundle,
        instances_by_split,
        cache_store=open_extraction_cache(cache_mode, args.extraction_cache_dir),
    )


if __name__ == "__main__":
    main()
