"""Run the full benchmark pipeline."""

from __future__ import annotations

import argparse

from textpredopt.experiments.common import (
    generate_instances,
    load_experiment_bundle,
    run_extraction,
    run_optimization,
    run_prediction,
    ensure_direct_runtime_allowed,
    ensure_semantic_provider_requests_allowed,
)
from textpredopt.representations.cache import (
    add_extraction_cache_arguments,
    open_extraction_cache,
    resolve_cache_mode,
)


def main() -> None:
    """Run generation, extraction, prediction, and optimization for one config."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    add_extraction_cache_arguments(parser, default_when_cached="readwrite")
    args = parser.parse_args()
    bundle = load_experiment_bundle(args.config)
    ensure_direct_runtime_allowed(bundle)
    ensure_semantic_provider_requests_allowed(bundle)
    cache_store = open_extraction_cache(
        resolve_cache_mode(
            args.extraction_cache,
            [bundle["extractor"]],
            default_when_cached="readwrite",
        ),
        args.extraction_cache_dir,
    )
    instances_by_split = generate_instances(bundle)
    extractions_by_split = run_extraction(
        bundle, instances_by_split, cache_store=cache_store
    )
    predictions_by_split = run_prediction(
        bundle, instances_by_split, extractions_by_split, cache_store=cache_store
    )
    run_optimization(bundle, instances_by_split, predictions_by_split, extractions_by_split)


if __name__ == "__main__":
    main()
