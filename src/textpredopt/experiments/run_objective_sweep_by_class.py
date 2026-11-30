"""Cross the fixed-prediction objective sweep with numpy predictor classes.

Each predictor is validation-tuned for its ``(seed, arm, model_class)`` tuple and
then evaluated across the same eight objective cells. Predictions are computed
once for each tuple, so only repricing and capacity change within a model class::

    python -m textpredopt.experiments.run_objective_sweep_by_class --seeds 10

The experiment is offline and writes its report to
``artifacts/objective_sweep_by_class/`` by default.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from textpredopt.harness.config import load_config, resolve_relative_path
from textpredopt.harness.runner import build_provider, load_experiment_bundle
from textpredopt.prediction.selection import (
    decision_records,
    fit_arm,
    predict_arm,
    select_from_splits,
)
from textpredopt.experiments.run_model_class_sweep import (
    DEFAULT_ARMS,
    DEFAULT_MODEL_CLASSES,
    DEFAULT_TFIDF_MAX_FEATURES,
    default_model_search_spaces,
    predictor_config_for_model_class,
    selection_config_for_model_class,
)
from textpredopt.experiments.run_objective_sweep import (
    DEFAULT_CAPACITY,
    DEFAULT_CRITICAL_RATIOS,
    objective_regret_for_cell,
)
from textpredopt.experiments.sweep_statistics import (
    ordering_flip_statistics,
    paired_bootstrap,
)
from textpredopt.representations.cache import (
    add_extraction_cache_arguments,
    open_extraction_cache,
    resolve_cache_mode,
)

DEFAULT_CAPACITY_SCALES = {"binding": 1.0, "slack": 4.0}
DEFAULT_NEGATIVE_TRANSFER_ARMS = ("tfidf", "regex_lexicon")


def _cell_name(critical_ratio: float, capacity: str) -> str:
    return f"cr={critical_ratio:g}|cap={capacity}"


def _flip_statistics(
    regret: dict[str, dict[str, list[float]]],
    *,
    arms: tuple[str, ...],
    cells: list[str],
    bootstrap_resamples: int,
) -> list[dict[str, Any]]:
    return ordering_flip_statistics(
        regret,
        arms=arms,
        cells=cells,
        bootstrap_resamples=bootstrap_resamples,
    )


def _headline_statistics(
    regret: dict[str, dict[str, list[float]]],
    *,
    reference: str,
    negative_transfer_arms: tuple[str, ...],
    critical_ratio: float,
    bootstrap_resamples: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    binding_cell = _cell_name(critical_ratio, "binding")
    slack_cell = _cell_name(critical_ratio, "slack")
    binding_gap = np.asarray(regret[reference][binding_cell]) - np.asarray(
        regret["tfidf"][binding_cell]
    )
    slack_gap = np.asarray(regret[reference][slack_cell]) - np.asarray(
        regret["tfidf"][slack_cell]
    )
    gap_change = paired_bootstrap(
        list(slack_gap),
        list(binding_gap),
        resamples=bootstrap_resamples,
        seed=0,
    )
    sign_flip = bool(binding_gap.mean() * slack_gap.mean() < 0.0)
    structured_tfidf = {
        "pair": [reference, "tfidf"],
        "cells": [binding_cell, slack_cell],
        "binding_gap": float(binding_gap.mean()),
        "slack_gap": float(slack_gap.mean()),
        "gap_change": gap_change["mean"],
        "ci_95": gap_change["ci_95"],
        "sign_flip": sign_flip,
        "significant": gap_change["significant"],
        "survives": bool(sign_flip and gap_change["significant"]),
    }

    contrasts: dict[str, dict[str, Any]] = {}
    for arm in negative_transfer_arms:
        stats = paired_bootstrap(
            regret[arm][slack_cell],
            regret[reference][slack_cell],
            resamples=bootstrap_resamples,
            seed=0,
        )
        contrasts[f"{arm}_minus_{reference}"] = stats
    negative_transfer = {
        "cell": slack_cell,
        "contrast_direction": f"text_arm_minus_{reference}",
        "arms": list(negative_transfer_arms),
        "contrasts": contrasts,
        "holds": bool(
            all(
                float(stats["mean"]) > 0.0 and bool(stats["significant"])
                for stats in contrasts.values()
            )
        ),
    }
    return structured_tfidf, negative_transfer


def _summary_rows(
    model_results: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "model_class": model_class,
            "total_flips": len(model_result["flips"]),
            "significant_flips": sum(
                bool(flip["significant"]) for flip in model_result["flips"]
            ),
            "headline_negative_transfer": bool(
                model_result["negative_transfer"]["holds"]
            ),
        }
        for model_class, model_result in model_results.items()
    ]


def run_sweep(
    *,
    seeds: int,
    arms: tuple[str, ...],
    model_classes: tuple[str, ...],
    critical_ratios: tuple[float, ...],
    capacities: tuple[str, ...],
    template: Path,
    split: str,
    reference: str,
    search_spaces: dict[str, dict[str, list[Any]]] | None = None,
    tfidf_max_features: tuple[int, ...] = DEFAULT_TFIDF_MAX_FEATURES,
    dataset_overrides: dict[str, Any] | None = None,
    predictor_overrides: dict[str, Any] | None = None,
    optimizer_overrides: dict[str, Any] | None = None,
    capacity_scales: dict[str, float] | None = None,
    negative_transfer_arms: tuple[str, ...] = DEFAULT_NEGATIVE_TRANSFER_ARMS,
    oracle_n_scenarios: int = 200,
    bootstrap_resamples: int = 20000,
    seed_start: int = 7,
    progress: bool = False,
    extraction_cache_mode: str | None = None,
    extraction_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Tune, fit, and cross every predictor class with the objective grid."""

    if seeds <= 0:
        raise ValueError("seeds must be positive")
    required_arms = {reference, "tfidf", *negative_transfer_arms}
    if not required_arms.issubset(arms):
        raise ValueError(f"arms must include: {sorted(required_arms)}")
    if 0.1 not in critical_ratios:
        raise ValueError("critical_ratios must include the 0.1 headline cell")
    if not {"binding", "slack"}.issubset(capacities):
        raise ValueError("capacities must include binding and slack")
    scales = copy.deepcopy(capacity_scales or DEFAULT_CAPACITY_SCALES)
    missing_scales = set(capacities) - set(scales)
    if missing_scales:
        raise ValueError(f"Missing capacity scales for: {sorted(missing_scales)}")

    grids = copy.deepcopy(search_spaces or default_model_search_spaces())
    missing_grids = set(model_classes) - set(grids)
    if missing_grids:
        raise ValueError(f"Missing search spaces for: {sorted(missing_grids)}")

    bundle = load_experiment_bundle(template)
    dataset_config = copy.deepcopy(bundle["dataset"])
    predictor_base = copy.deepcopy(bundle["predictor"])
    optimizer_config = copy.deepcopy(bundle["optimizer"])
    if dataset_overrides:
        dataset_config.update(copy.deepcopy(dataset_overrides))
    if optimizer_overrides:
        optimizer_config.update(copy.deepcopy(optimizer_overrides))
    provider = build_provider(dataset_config)
    extractor_directory = resolve_relative_path(
        template, bundle["experiment"]["extractor"]
    ).parent
    extractor_configs = {
        arm: load_config(extractor_directory / f"{arm}.yaml") for arm in arms
    }
    cache_mode = resolve_cache_mode(extraction_cache_mode, extractor_configs.values())
    cache_store = open_extraction_cache(cache_mode, extraction_cache_dir)
    reference_selection_config = copy.deepcopy(
        bundle["experiment"].get(
            "selection", predictor_base.get("selection", {})
        )
    )
    reference_selection_config.pop("enabled", None)
    reference_selection_config.setdefault("refit_on_train_val", False)
    reference_cell = {
        "predictor_config": copy.deepcopy(predictor_base),
        "selection": [],
        "structured_only_regret": [],
    }

    cell_specs = [
        (critical_ratio, capacity, _cell_name(critical_ratio, capacity))
        for critical_ratio in critical_ratios
        for capacity in capacities
    ]
    cell_names = [cell_name for _, _, cell_name in cell_specs]
    model_results: dict[str, dict[str, Any]] = {}
    for model_class in model_classes:
        model_results[model_class] = {
            "predictor_config": predictor_config_for_model_class(
                predictor_base, model_class, predictor_overrides
            ),
            "search_space": copy.deepcopy(grids[model_class]),
            "regret": {
                arm: {cell_name: [] for cell_name in cell_names} for arm in arms
            },
            "reference_regret": {arm: [] for arm in arms},
            "selection": {arm: [] for arm in arms},
        }

    seed_values = list(range(seed_start, seed_start + seeds))
    for seed in seed_values:
        instances = provider.build_all(seed=seed)
        seeded_reference_predictor = copy.deepcopy(predictor_base)
        seeded_reference_predictor["seed"] = seed
        reference_selection = select_from_splits(
            train_instances=instances["train"],
            val_instances=instances["val"],
            extractor_config=extractor_configs[reference],
            predictor_config=seeded_reference_predictor,
            optimizer_config=optimizer_config,
            seed=seed,
            selection_config=reference_selection_config,
        )
        reference_fitted = fit_arm(
            instances["train"],
            extractor_configs[reference],
            seeded_reference_predictor,
            reference_selection.selected_hyperparameters,
            seed=seed,
            val_instances=instances["val"],
            refit_on_train_val=reference_selection.refit_on_train_val,
        )
        reference_predictions, _ = predict_arm(
            reference_fitted, instances[split], seed=seed
        )
        reference_decisions = decision_records(
            instances[split], reference_predictions, optimizer_config, seed=seed
        )
        reference_cell["selection"].append(
            {
                "seed": seed,
                "selected_hyperparameters": (
                    reference_selection.selected_hyperparameters
                ),
            }
        )
        reference_cell["structured_only_regret"].append(
            float(np.mean([record.regret for record in reference_decisions]))
        )
        for model_class in model_classes:
            model_result = model_results[model_class]
            predictor_config = copy.deepcopy(model_result["predictor_config"])
            predictor_config["seed"] = seed
            for arm in arms:
                selection = select_from_splits(
                    train_instances=instances["train"],
                    val_instances=instances["val"],
                    extractor_config=extractor_configs[arm],
                    predictor_config=predictor_config,
                    optimizer_config=optimizer_config,
                    seed=seed,
                    selection_config=selection_config_for_model_class(
                        grids[model_class], tfidf_max_features
                    ),
                    cache_store=cache_store,
                )
                fitted = fit_arm(
                    instances["train"],
                    extractor_configs[arm],
                    predictor_config,
                    selection.selected_hyperparameters,
                    seed=seed,
                    val_instances=instances["val"],
                    refit_on_train_val=selection.refit_on_train_val,
                    cache_store=cache_store,
                )
                predictions, _ = predict_arm(fitted, instances[split], seed=seed)
                reference_decisions = decision_records(
                    instances[split], predictions, optimizer_config, seed=seed
                )
                model_result["reference_regret"][arm].append(
                    float(np.mean([record.regret for record in reference_decisions]))
                )
                model_result["selection"][arm].append(
                    {
                        "seed": seed,
                        "selected_hyperparameters": (
                            selection.selected_hyperparameters
                        ),
                        "validation_scores": selection.selected_scores[
                            selection.primary_criterion
                        ],
                    }
                )
                for critical_ratio, capacity, cell_name in cell_specs:
                    model_result["regret"][arm][cell_name].append(
                        objective_regret_for_cell(
                            instances[split],
                            predictions,
                            critical_ratio=critical_ratio,
                            capacity_scale=float(scales[capacity]),
                            seed=seed,
                            oracle_n_scenarios=oracle_n_scenarios,
                        )
                    )
                if progress:
                    print(
                        f"completed seed={seed} model_class={model_class} arm={arm}",
                        flush=True,
                    )

    for model_result in model_results.values():
        regret = model_result["regret"]
        model_result["rankings"] = {
            cell_name: sorted(
                arms,
                key=lambda arm: float(np.mean(regret[arm][cell_name])),
            )
            for cell_name in cell_names
        }
        model_result["flips"] = _flip_statistics(
            regret,
            arms=arms,
            cells=cell_names,
            bootstrap_resamples=bootstrap_resamples,
        )
        structured_tfidf, negative_transfer = _headline_statistics(
            regret,
            reference=reference,
            negative_transfer_arms=negative_transfer_arms,
            critical_ratio=0.1,
            bootstrap_resamples=bootstrap_resamples,
        )
        model_result["structured_only_vs_tfidf"] = structured_tfidf
        model_result["negative_transfer"] = negative_transfer

    return {
        "seeds": seeds,
        "seed_values": seed_values,
        "arms": list(arms),
        "model_class_order": list(model_classes),
        "critical_ratios": list(critical_ratios),
        "capacities": list(capacities),
        "capacity_scales": scales,
        "cells": cell_names,
        "split": split,
        "reference": reference,
        "extraction_cache_mode": cache_mode,
        "reference_cell": reference_cell,
        "prediction_invariant": "fixed_per_seed_arm_model_class",
        "reference_objective": "template_optimizer",
        "model_classes": model_results,
        "summary": _summary_rows(model_results),
    }


def _mean_se(values: list[float]) -> str:
    array = np.asarray(values, dtype=float)
    standard_error = (
        float(array.std(ddof=1) / np.sqrt(array.size)) if array.size > 1 else 0.0
    )
    return f"{array.mean():.1f} ± {standard_error:.1f}"


def _ci(stats: dict[str, Any], *, mean_key: str = "mean") -> str:
    low, high = (float(value) for value in stats["ci_95"])
    return f"{float(stats[mean_key]):.1f} [{low:.1f}, {high:.1f}]"


def render_summary_table(result: dict[str, Any]) -> str:
    """Render the requested one-row-per-model-class summary table."""

    lines = [
        "| model class | total flips | significant flips | "
        "headline negative transfer at cr=0.1 slack |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in result["summary"]:
        lines.append(
            f"| `{row['model_class']}` | {row['total_flips']} | "
            f"{row['significant_flips']} | "
            f"{'yes' if row['headline_negative_transfer'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def render_markdown(result: dict[str, Any]) -> str:
    """Render per-class objective results and the cross-class summary."""

    lines = [
        f"# Objective sweep by model class ({result['seeds']} seeds)",
        "",
        "Mean regret (lower is better), plus or minus the standard error over seeds. "
        "Predictions are fixed per (seed, arm, model class); only the objective changes.",
    ]
    lines += [
        "",
        "## Reference-objective test_id regret",
        "",
        "This cross-check uses the template optimizer before objective repricing.",
        "",
        "| model class | " + " | ".join(f"`{arm}`" for arm in result["arms"]) + " |",
        "| --- | " + " | ".join("---:" for _ in result["arms"]) + " |",
    ]
    reference_values = result["reference_cell"]["structured_only_regret"]
    lines.append(
        f"| `quantile_linear_auto` reference | {_mean_se(reference_values)} | "
        + " | ".join("NA" for _ in result["arms"][1:])
        + " |"
    )
    for model_class, model_result in result["model_classes"].items():
        lines.append(
            f"| `{model_class}` | "
            + " | ".join(
                _mean_se(model_result["reference_regret"][arm])
                for arm in result["arms"]
            )
            + " |"
        )
    for model_class, model_result in result["model_classes"].items():
        lines += [
            "",
            f"## `{model_class}`",
            "",
            "| arm | " + " | ".join(f"`{cell}`" for cell in result["cells"]) + " |",
            "| --- | " + " | ".join("---:" for _ in result["cells"]) + " |",
        ]
        for arm in result["arms"]:
            lines.append(
                f"| `{arm}` | "
                + " | ".join(
                    _mean_se(model_result["regret"][arm][cell])
                    for cell in result["cells"]
                )
                + " |"
            )
        significant = sum(
            bool(flip["significant"]) for flip in model_result["flips"]
        )
        lines += [
            "",
            f"Pairwise ordering flips: {len(model_result['flips'])} observed, "
            f"{significant} significant.",
        ]

    lines += [
        "",
        "## Structured-only versus TF-IDF flip at cr=0.1",
        "",
        "Gaps are `structured_only - tfidf`; the confidence interval is for "
        "`slack gap - binding gap`.",
        "",
        "| model class | binding gap | slack gap | gap change (95% CI) | survives |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for model_class, model_result in result["model_classes"].items():
        stats = model_result["structured_only_vs_tfidf"]
        lines.append(
            f"| `{model_class}` | {stats['binding_gap']:.1f} | "
            f"{stats['slack_gap']:.1f} | {_ci(stats, mean_key='gap_change')} | "
            f"{'yes' if stats['survives'] else 'no'} |"
        )

    lines += [
        "",
        "## Negative transfer at cr=0.1 slack",
        "",
        "Positive contrasts mean the text arm is worse than structured-only. The "
        "headline holds only when both listed contrasts are positive and significant.",
        "",
        "| model class | tfidf - structured_only (95% CI) | "
        "regex_lexicon - structured_only (95% CI) | headline holds |",
        "| --- | ---: | ---: | --- |",
    ]
    for model_class, model_result in result["model_classes"].items():
        contrasts = model_result["negative_transfer"]["contrasts"]
        lines.append(
            f"| `{model_class}` | {_ci(contrasts['tfidf_minus_structured_only'])} | "
            f"{_ci(contrasts['regex_lexicon_minus_structured_only'])} | "
            f"{'yes' if model_result['negative_transfer']['holds'] else 'no'} |"
        )

    lines += ["", "## Cross-class summary", "", render_summary_table(result).rstrip()]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the command-line sweep and write JSON and Markdown artifacts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=7)
    parser.add_argument("--split", default="test_id")
    parser.add_argument("--reference", default="structured_only")
    parser.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS))
    parser.add_argument(
        "--model-classes", nargs="*", default=list(DEFAULT_MODEL_CLASSES)
    )
    parser.add_argument(
        "--template", default="configs/experiment/full_llm_json_ollama_phi4.yaml"
    )
    parser.add_argument(
        "--artifact-dir", default="artifacts/objective_sweep_by_class"
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    parser.add_argument("--oracle-n-scenarios", type=int, default=200)
    add_extraction_cache_arguments(parser)
    args = parser.parse_args()

    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    result = run_sweep(
        seeds=args.seeds,
        arms=tuple(args.arms),
        model_classes=tuple(args.model_classes),
        critical_ratios=DEFAULT_CRITICAL_RATIOS,
        capacities=DEFAULT_CAPACITY,
        template=Path(args.template),
        split=args.split,
        reference=args.reference,
        oracle_n_scenarios=args.oracle_n_scenarios,
        bootstrap_resamples=args.bootstrap_resamples,
        seed_start=args.seed_start,
        progress=True,
        extraction_cache_mode=args.extraction_cache,
        extraction_cache_dir=args.extraction_cache_dir,
    )
    (artifact_dir / "objective_sweep_by_class.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    markdown = render_markdown(result)
    (artifact_dir / "objective_sweep_by_class.md").write_text(
        markdown, encoding="utf-8"
    )
    print(markdown)


if __name__ == "__main__":
    main()
