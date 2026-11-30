"""Command-line entry point for building, running, and evaluating the paper grid."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from textpredopt.harness.config import data_root

from ._io import require_distinct_output
from .batch import OpenAIBatchBackend, split_batch, submit_batch
from .build import build_requests
from .configuration import (
    DEFAULT_SELECTION, FEATURE_METHODS, GEMMA_REVISIONS, METHOD_SPLITS, MODELS, MODEL_CONTEXT_TOKENS, SCHEMAS,
    SELECTION_MODES, method_kind,
)
from .fuel import EmbargoedFuelPeriod, fuel_origin_id
from .patch_inputs import patch_periods
from .periods import MONTHLY_PATCH_INPUTS, Period, open_period
from .portfolio import open_portfolio_period
from .replies import Replies
from .run import VLLMBackend, run_requests


def _period_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", required=True, choices=SCHEMAS)
    parser.add_argument("--seeds", required=True, type=int, nargs="+", metavar="SEED")
    parser.add_argument("--instances", type=Path, help="One period's train, val, and test JSONL directory")
    parser.add_argument("--embargoed-fuel", type=Path, help="Root containing the paper's embargoed Fuel origin directories")
    parser.add_argument("--label-root", type=Path, help="Root for the Fuel manifest's relative label paths")
    parser.add_argument("--monthly-patch", type=Path,
                        help=f"Monthly Patch inputs and manifest (default: TEXTPREDOPT_DATA/{MONTHLY_PATCH_INPUTS})")
    parser.add_argument("--portfolio-origins", type=Path, help="Directory with archived Stock Portfolio origins and manifest")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="make model requests offline")
    _period_arguments(build)
    build.add_argument("--methods", nargs="+", choices=METHOD_SPLITS, default=list(METHOD_SPLITS))
    build.add_argument("--model", choices=MODELS, default="gemma_e2b")
    build.add_argument("--output", type=Path, required=True)
    split = commands.add_parser("split-batch", help="split a request bundle for OpenAI Batch")
    split.add_argument("requests", type=Path)
    split.add_argument("--output-dir", required=True, type=Path)
    run = commands.add_parser("run", help="send local requests or submit/collect an OpenAI batch")
    run.add_argument("requests", type=Path)
    run.add_argument("--backend", choices=("vllm", "openai-batch"), default="vllm")
    run.add_argument("--batch-id", help="Collect this batch. Omit to submit a new batch.")
    run.add_argument("--output", type=Path)
    scores = commands.add_parser("evaluate", help="write test-period prediction loss and regret", allow_abbrev=False)
    _period_arguments(scores)
    scores.add_argument("--methods", nargs="+", choices=(*FEATURE_METHODS, *METHOD_SPLITS), default=["notext", "tfidf"])
    scores.add_argument("--predictors", nargs="+", choices=("linear", "boosted"), default=["linear"])
    scores.add_argument("--selection", choices=SELECTION_MODES, default=DEFAULT_SELECTION,
                        help="choose by validation loss (default) or validation regret (ablation)")
    scores.add_argument("--model", choices=MODELS)
    scores.add_argument("--requests", type=Path)
    scores.add_argument("--replies", type=Path)
    scores.add_argument("--vectors", type=Path,
                        help="Root containing each encoder's index.csv, vectors.npy, and optional manifest.json")
    scores.add_argument("--dataset-revision", help="Shared version label for a separately staged dataset")
    scores.add_argument("--output", type=Path, required=True)
    scores.add_argument("--work", type=Path, help="Prediction commits and traces (default: output path with .work suffix)")
    models = commands.add_parser("models", help="show model names and vLLM settings")
    models.set_defaults(command="models")
    return parser


def _periods(args: argparse.Namespace) -> list[Period]:
    seeds = list(dict.fromkeys(args.seeds))
    explicit = [value for value in (args.instances, args.embargoed_fuel, args.monthly_patch, args.portfolio_origins)
                if value is not None]
    if len(explicit) > 1:
        raise ValueError("Choose a single input directory option")
    if args.instances is not None and len(seeds) != 1:
        raise ValueError("--instances requires exactly one seed")
    if args.embargoed_fuel is not None:
        if args.task != "timemmd":
            raise ValueError("--embargoed-fuel requires --task timemmd")
        return [EmbargoedFuelPeriod(seed, args.embargoed_fuel / fuel_origin_id(seed),
                                   args.label_root) for seed in seeds]
    if args.monthly_patch is not None:
        if args.task != "cyberpatch":
            raise ValueError("--monthly-patch requires --task cyberpatch")
        return patch_periods(args.monthly_patch, seeds, for_build=args.command == "build")
    if args.portfolio_origins is not None:
        if args.task != "stocknet":
            raise ValueError("--portfolio-origins requires --task stocknet")
        return [open_portfolio_period(args.portfolio_origins, seed) for seed in seeds]
    if args.task == "cyberpatch" and args.instances is None:
        return patch_periods(data_root() / MONTHLY_PATCH_INPUTS, seeds, for_build=args.command == "build")
    return [open_period(args.task, seed, directory=args.instances, label_root=args.label_root) for seed in seeds]


def _run(args: argparse.Namespace) -> None:
    if args.backend == "openai-batch" and args.batch_id is None:
        if args.output is not None:
            raise ValueError("Supply --output when collecting a batch with --batch-id")
        print(submit_batch(args.requests))
        return
    if args.output is None:
        raise ValueError("Supply --output for the replies")
    if args.backend == "vllm" and args.batch_id is not None:
        raise ValueError("--batch-id requires --backend openai-batch")
    backend = VLLMBackend() if args.backend == "vllm" else OpenAIBatchBackend(args.batch_id)
    print(f"Wrote {run_requests(args.requests, args.output, backend)} replies to {args.output}")


def _evaluate(args: argparse.Namespace) -> None:
    require_distinct_output(args.output, args.requests, args.replies)
    from .evaluate import evaluate

    methods = list(dict.fromkeys(args.methods))
    for method in methods:
        method_kind(args.task, method)
    model_methods = set(methods).intersection(METHOD_SPLITS)
    if model_methods and not all((args.model, args.requests, args.replies)):
        raise ValueError("Pred, Dec, and Direct require --model, --requests, and --replies")
    replies = Replies(args.requests, args.replies) if model_methods else None
    work = args.work or args.output.with_suffix(".work")
    count = evaluate(_periods(args), methods=methods, families=list(dict.fromkeys(args.predictors)),
                     output=args.output, work=work, model=args.model, replies=replies, vectors=args.vectors,
                     selection_mode=args.selection, dataset_revision=args.dataset_revision)
    print(f"Wrote {count} evaluation rows to {args.output}")


def main(argv: list[str] | None = None) -> int:
    """Parse the subcommand and pass its inputs to the corresponding stage."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            methods = list(dict.fromkeys(args.methods))
            count = build_requests(_periods(args), model=args.model, methods=methods, output=args.output)
            print(f"Wrote {count} model requests to {args.output}")
        elif args.command == "split-batch":
            print(f"Wrote {split_batch(args.requests, args.output_dir)} batch parts to {args.output_dir}")
        elif args.command == "run":
            _run(args)
        elif args.command == "evaluate":
            _evaluate(args)
        else:
            for key, model in MODELS.items():
                options = f"  --revision {GEMMA_REVISIONS[key]} --dtype bfloat16 --max-model-len {MODEL_CONTEXT_TOKENS}" if key in GEMMA_REVISIONS else ""
                print(f"{key}  {model}{options}")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    except KeyError as exc:
        if exc.args == ("OPENAI_API_KEY",) and "OPENAI_API_KEY" not in os.environ:
            parser.error("Set OPENAI_API_KEY to use OpenAI Batch")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
