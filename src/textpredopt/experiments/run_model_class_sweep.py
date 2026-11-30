"""Test distribution-shift contrasts across predictor model classes.

The sweep validation-tunes four text representations for each of four predictor
classes, then evaluates the selected configuration on the benchmark's three test
splits. It also checks whether the oracle arm's extracted demand regime is outside
the marginal or joint training support::

    python -m textpredopt.experiments.run_model_class_sweep --seeds 10

The experiment is offline and uses only the repository's numpy predictors and
synthetic data.

The four classes are defined for the continuous demand target. Sweeps over a
binary event target (CyberActWait, TimeMMD) must pass ``target_type="binary"``
to :func:`model_classes_for_target_type`, :func:`default_model_search_spaces`,
and :func:`predictor_config_for_model_class`, which drop the log target and the
two classes that reduce to ``linear_raw`` there.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import numpy as np

from textpredopt.benchmark.schemas import Instance, PredictionRecord
from textpredopt.harness.config import load_config, resolve_relative_path
from textpredopt.harness.runner import build_provider, load_experiment_bundle
from textpredopt.prediction.selection import (
    decision_records,
    fit_arm,
    predict_arm,
    select_from_splits,
)
from textpredopt.experiments.sweep_statistics import paired_bootstrap
from textpredopt.representations.cache import (
    add_extraction_cache_arguments,
    open_extraction_cache,
    resolve_cache_mode,
)

DEFAULT_ARMS = ("structured_only", "tfidf", "regex_lexicon", "oracle_semantic")
DEFAULT_SPLITS = ("test_id", "test_ood_style", "test_ood_regime")
DEFAULT_MODEL_CLASSES = ("linear_raw", "linear_interact", "linear_log", "mlp")
BINARY_TARGET_MODEL_CLASSES = ("linear_raw", "mlp")
TARGET_TYPES = ("continuous", "binary")
#: Why a class is not offered on binary event targets. Both classes reduce
#: exactly to ``linear_raw`` there, so running them would report a duplicate
#: under a second name.
EXCLUDED_MODEL_CLASSES_BY_TARGET_TYPE: dict[str, dict[str, str]] = {
    "binary": {
        "linear_interact": (
            "the interaction block is built from the DemandShift "
            "group_or_item_effects extraction entry crossed with a SKU category "
            "and base demand, so it adds no column on binary-event domains and "
            "the class reduces to linear_raw"
        ),
        "linear_log": (
            "a log target is undefined for a 0/1 event label, and with the log "
            "target disabled the class reduces to linear_raw"
        ),
    }
}
DEFAULT_LINEAR_L2 = (5e-5, 5e-4, 5e-3)
DEFAULT_MLP_L2 = (5e-4, 5e-3)
DEFAULT_MLP_HIDDEN_DIMS = (8, 16)
DEFAULT_TFIDF_MAX_FEATURES = (200, 1000)

_MODEL_OVERRIDES: dict[str, dict[str, Any]] = {
    "linear_raw": {
        "predictor": "quantile_linear_auto",
        "predictor_id": "quantile_linear_raw",
        "model_class": "linear",
        "log_target": False,
        "interactions": False,
        "learning_rate": 0.05,
    },
    "linear_interact": {
        "predictor": "quantile_linear_auto",
        "predictor_id": "quantile_linear_interact",
        "model_class": "linear",
        "log_target": False,
        "interactions": True,
        "learning_rate": 0.05,
    },
    "linear_log": {
        "predictor": "quantile_linear_auto",
        "predictor_id": "quantile_linear_log",
        "model_class": "linear",
        "log_target": True,
        "interactions": True,
        "learning_rate": 0.05,
    },
    "mlp": {
        "predictor": "quantile_mlp",
        "predictor_id": "quantile_mlp_numpy",
        "model_class": "mlp",
        "log_target": True,
        "interactions": True,
        "learning_rate": 0.01,
        "activation": "tanh",
    },
}


def _validate_target_type(target_type: str) -> str:
    if target_type not in TARGET_TYPES:
        raise ValueError(f"target_type must be one of {TARGET_TYPES}: {target_type!r}")
    return target_type


def model_classes_for_target_type(
    target_type: str = "continuous",
) -> tuple[str, ...]:
    """Return the model classes that are distinct for one target type.

    Binary event targets (``realized_risk_event``) exclude ``linear_interact``
    and ``linear_log``; see ``EXCLUDED_MODEL_CLASSES_BY_TARGET_TYPE`` for why.
    """

    if _validate_target_type(target_type) == "binary":
        return BINARY_TARGET_MODEL_CLASSES
    return DEFAULT_MODEL_CLASSES


def default_model_search_spaces(
    target_type: str = "continuous",
) -> dict[str, dict[str, list[Any]]]:
    """Return validation grids that preserve each model class definition."""

    binary = _validate_target_type(target_type) == "binary"
    linear_raw = {
        "l2_penalty": list(DEFAULT_LINEAR_L2),
        "log_target": [False],
    }
    linear_log = {
        "l2_penalty": list(DEFAULT_LINEAR_L2),
        "log_target": [True],
    }
    grids = {
        "linear_raw": copy.deepcopy(linear_raw),
        "linear_interact": copy.deepcopy(linear_raw),
        "linear_log": linear_log,
        "mlp": {
            "l2_penalty": list(DEFAULT_MLP_L2),
            "log_target": [True] if not binary else [False],
            "hidden_dim": list(DEFAULT_MLP_HIDDEN_DIMS),
        },
    }
    return {
        model_class: grids[model_class]
        for model_class in model_classes_for_target_type(target_type)
    }


def predictor_config_for_model_class(
    base: dict[str, Any],
    model_class: str,
    overrides: dict[str, Any] | None,
    *,
    target_type: str = "continuous",
) -> dict[str, Any]:
    """Apply the established numpy predictor settings for one model class.

    ``target_type="binary"`` rejects the classes that are not distinct on a 0/1
    event label and drops the log target, which is undefined there.
    """

    if model_class not in _MODEL_OVERRIDES:
        raise ValueError(f"Unsupported model class: {model_class}")
    excluded = EXCLUDED_MODEL_CLASSES_BY_TARGET_TYPE.get(
        _validate_target_type(target_type), {}
    )
    if model_class in excluded:
        raise ValueError(
            f"Model class {model_class!r} is not available for "
            f"{target_type} targets: {excluded[model_class]}"
        )
    config = copy.deepcopy(base)
    config.pop("selection", None)
    config.update(copy.deepcopy(_MODEL_OVERRIDES[model_class]))
    config["backend"] = "numpy"
    if target_type == "binary":
        config["log_target"] = False
    if overrides:
        config.update(copy.deepcopy(overrides))
    return config


def selection_config_for_model_class(
    grid: dict[str, list[Any]], tfidf_max_features: tuple[int, ...]
) -> dict[str, Any]:
    """Build the established validation-selection declaration for one class."""

    return {
        "criterion": "decision",
        "refit_on_train_val": False,
        "search_space": {
            "default": copy.deepcopy(grid),
            "tfidf": {"max_features": list(tfidf_max_features)},
        },
    }


def _semantic_key(instance: Instance) -> tuple[int, str]:
    semantics = instance.semantic_targets_optional
    if semantics is None:
        raise ValueError("Model-class diagnostics require synthetic semantic targets")
    state = semantics["global_state"]
    return int(state["demand_regime"]), str(state["event_type"])


def _realized_by_row(instances: list[Instance]) -> dict[tuple[str, str], float]:
    return {
        (instance.instance_id, str(target["sku_id"])): float(
            target["realized_demand"]
        )
        for instance in instances
        for target in instance.uncertainty_targets["sku_targets"]
    }


def _support_split_stats(
    instances: list[Instance],
    predictions: list[PredictionRecord],
    *,
    outside_by_instance: dict[str, bool],
) -> dict[str, Any]:
    realized = _realized_by_row(instances)
    outside_errors: list[float] = []
    in_support_errors: list[float] = []
    for record in predictions:
        error = abs(
            float(record.quantiles["q50"])
            - realized[(record.instance_id, record.sku_id)]
        )
        target = (
            outside_errors
            if outside_by_instance[record.instance_id]
            else in_support_errors
        )
        target.append(error)
    outside_count = sum(outside_by_instance.values())
    return {
        "outside_support_fraction": float(outside_count / len(instances)),
        "outside_support_instances": int(outside_count),
        "in_support_instances": int(len(instances) - outside_count),
        "q50_mae_outside_support": (
            float(np.mean(outside_errors)) if outside_errors else None
        ),
        "q50_mae_in_support": (
            float(np.mean(in_support_errors)) if in_support_errors else None
        ),
    }


def _seed_diagnostic(
    train_instances: list[Instance],
    evaluation_instances: dict[str, list[Instance]],
    predictions: dict[str, list[PredictionRecord]],
    *,
    seed: int,
) -> dict[str, Any]:
    marginal_support = {_semantic_key(instance)[0] for instance in train_instances}
    joint_support = {_semantic_key(instance) for instance in train_instances}
    result: dict[str, Any] = {
        "seed": seed,
        "training_demand_regime_support": sorted(marginal_support),
        "training_regime_event_support": [
            [regime, event] for regime, event in sorted(joint_support)
        ],
    }
    for split in ("test_id", "test_ood_regime"):
        instances = evaluation_instances[split]
        marginal_outside = {
            instance.instance_id: _semantic_key(instance)[0] not in marginal_support
            for instance in instances
        }
        joint_outside = {
            instance.instance_id: _semantic_key(instance) not in joint_support
            for instance in instances
        }
        result[split] = {
            "marginal_demand_regime": _support_split_stats(
                instances,
                predictions[split],
                outside_by_instance=marginal_outside,
            ),
            "joint_regime_event": _support_split_stats(
                instances,
                predictions[split],
                outside_by_instance=joint_outside,
            ),
        }
    return result


def _mean_optional(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return float(np.mean(present)) if present else None


def _aggregate_diagnostics(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    aggregate: dict[str, Any] = {}
    for split in ("test_id", "test_ood_regime"):
        aggregate[split] = {}
        for support_kind in ("marginal_demand_regime", "joint_regime_event"):
            stats = [item[split][support_kind] for item in per_seed]
            aggregate[split][support_kind] = {
                "mean_outside_support_fraction": float(
                    np.mean([item["outside_support_fraction"] for item in stats])
                ),
                "mean_q50_mae_outside_support": _mean_optional(
                    [item["q50_mae_outside_support"] for item in stats]
                ),
                "mean_q50_mae_in_support": _mean_optional(
                    [item["q50_mae_in_support"] for item in stats]
                ),
            }
    return {
        "arm": "oracle_semantic",
        "error_metric": "absolute q50 prediction error against realized demand",
        "per_seed": per_seed,
        "aggregate": aggregate,
    }


def _summary_rows(
    model_results: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for model_class, model_result in model_results.items():
        identity = model_result["contrast"]["test_id"]
        regime = model_result["contrast"]["test_ood_regime"]
        rows.append(
            {
                "model_class": model_class,
                "test_id_mean": float(identity["mean"]),
                "test_id_ci_95": list(identity["ci_95"]),
                "test_id_significant": bool(identity["significant"]),
                "test_ood_regime_mean": float(regime["mean"]),
                "test_ood_regime_ci_95": list(regime["ci_95"]),
                "test_ood_regime_significant": bool(regime["significant"]),
                "sign_flip": bool(float(identity["mean"]) * float(regime["mean"]) < 0.0),
            }
        )
    return rows


def run_sweep(
    *,
    seeds: int,
    arms: tuple[str, ...],
    model_classes: tuple[str, ...],
    splits: tuple[str, ...],
    template: Path,
    reference: str,
    search_spaces: dict[str, dict[str, list[Any]]] | None = None,
    tfidf_max_features: tuple[int, ...] = DEFAULT_TFIDF_MAX_FEATURES,
    dataset_overrides: dict[str, Any] | None = None,
    predictor_overrides: dict[str, Any] | None = None,
    optimizer_overrides: dict[str, Any] | None = None,
    bootstrap_resamples: int = 20000,
    seed_start: int = 7,
    progress: bool = False,
    extraction_cache_mode: str | None = None,
    extraction_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run validation selection and test evaluation for the full crossing."""

    if seeds <= 0:
        raise ValueError("seeds must be positive")
    if reference not in arms or "oracle_semantic" not in arms:
        raise ValueError("arms must include the reference and oracle_semantic")
    required_splits = {"test_id", "test_ood_regime"}
    if not required_splits.issubset(splits):
        raise ValueError("splits must include test_id and test_ood_regime")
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

    model_results: dict[str, dict[str, Any]] = {}
    for model_class in model_classes:
        model_results[model_class] = {
            "predictor_config": predictor_config_for_model_class(
                predictor_base, model_class, predictor_overrides
            ),
            "search_space": copy.deepcopy(grids[model_class]),
            "regret": {arm: {split: [] for split in splits} for arm in arms},
            "selection": {arm: [] for arm in arms},
            "diagnostic_per_seed": [],
        }

    seed_values = list(range(seed_start, seed_start + seeds))
    for seed in seed_values:
        instances = provider.build_all(seed=seed)
        for model_class in model_classes:
            model_result = model_results[model_class]
            predictor_config = copy.deepcopy(model_result["predictor_config"])
            predictor_config["seed"] = seed
            oracle_predictions: dict[str, list[PredictionRecord]] | None = None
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
                split_predictions: dict[str, list[PredictionRecord]] = {}
                for split in splits:
                    predictions, _ = predict_arm(
                        fitted, instances[split], seed=seed
                    )
                    split_predictions[split] = predictions
                    decisions = decision_records(
                        instances[split], predictions, optimizer_config, seed=seed
                    )
                    model_result["regret"][arm][split].append(
                        float(np.mean([record.regret for record in decisions]))
                    )
                model_result["selection"][arm].append(
                    {
                        "seed": seed,
                        "selected_hyperparameters": selection.selected_hyperparameters,
                        "validation_scores": selection.selected_scores[
                            selection.primary_criterion
                        ],
                    }
                )
                if arm == "oracle_semantic":
                    oracle_predictions = split_predictions
                if progress:
                    print(
                        f"completed seed={seed} model_class={model_class} arm={arm}",
                        flush=True,
                    )
            if oracle_predictions is None:
                raise RuntimeError("oracle_semantic predictions were not produced")
            model_result["diagnostic_per_seed"].append(
                _seed_diagnostic(
                    instances["train"],
                    instances,
                    oracle_predictions,
                    seed=seed,
                )
            )

    for model_class in model_classes:
        model_result = model_results[model_class]
        model_result["contrast"] = {
            split: paired_bootstrap(
                model_result["regret"]["oracle_semantic"][split],
                model_result["regret"][reference][split],
                resamples=bootstrap_resamples,
                seed=0,
            )
            for split in splits
        }
        model_result["diagnostic"] = _aggregate_diagnostics(
            model_result.pop("diagnostic_per_seed")
        )

    return {
        "seeds": seeds,
        "seed_values": seed_values,
        "arms": list(arms),
        "splits": list(splits),
        "reference": reference,
        "extraction_cache_mode": cache_mode,
        "contrast": f"oracle_semantic_minus_{reference}",
        "mlp_grid_note": (
            "The MLP grid is intentionally coarser than the linear grid: two L2 "
            "penalties by two hidden dimensions, with log target and tanh activation fixed."
        ),
        "diagnostic_note": (
            "The requested marginal demand-regime support is reported separately from "
            "the joint (demand_regime, event_type) support that defines test_ood_regime."
        ),
        "model_classes": model_results,
        "summary": _summary_rows(model_results),
    }


def _mean_se(values: list[float]) -> str:
    array = np.asarray(values, dtype=float)
    standard_error = (
        float(array.std(ddof=1) / np.sqrt(array.size)) if array.size > 1 else 0.0
    )
    return f"{array.mean():.1f} ± {standard_error:.1f}"


def _contrast_cell(row: dict[str, Any], split: str) -> str:
    mean = float(row[f"{split}_mean"])
    low, high = (float(value) for value in row[f"{split}_ci_95"])
    return f"{mean:.1f} [{low:.1f}, {high:.1f}]"


def render_summary_table(result: dict[str, Any]) -> str:
    """Render the one-row-per-model sign-flip summary table."""

    lines = [
        "| model class | test_id contrast (95% CI) | ID significant | "
        "test_ood_regime contrast (95% CI) | regime significant | sign flip |",
        "| --- | ---: | --- | ---: | --- | --- |",
    ]
    for row in result["summary"]:
        lines.append(
            f"| `{row['model_class']}` | {_contrast_cell(row, 'test_id')} | "
            f"{'yes' if row['test_id_significant'] else 'no'} | "
            f"{_contrast_cell(row, 'test_ood_regime')} | "
            f"{'yes' if row['test_ood_regime_significant'] else 'no'} | "
            f"{'yes' if row['sign_flip'] else 'no'} |"
        )
    return "\n".join(lines) + "\n"


def _format_optional(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def render_markdown(result: dict[str, Any]) -> str:
    """Render per-class regret tables, contrasts, diagnostics, and summary."""

    splits = result["splits"]
    lines = [
        f"# Model-class distribution-shift sweep ({result['seeds']} seeds)",
        "",
        "Mean regret (lower is better), plus or minus the standard error over seeds.",
    ]
    for model_class, model_result in result["model_classes"].items():
        lines += [
            "",
            f"## `{model_class}`",
            "",
            "| arm | " + " | ".join(split.replace("test_", "") for split in splits) + " |",
            "| --- | " + " | ".join("---:" for _ in splits) + " |",
        ]
        for arm, by_split in model_result["regret"].items():
            lines.append(
                f"| `{arm}` | "
                + " | ".join(_mean_se(by_split[split]) for split in splits)
                + " |"
            )
        lines += [
            "",
            f"Paired contrast: `oracle_semantic - {result['reference']}`. "
            "Positive means oracle semantic is WORSE.",
            "",
            "| split | difference | 95% CI | significant |",
            "| --- | ---: | --- | --- |",
        ]
        for split, stats in model_result["contrast"].items():
            low, high = stats["ci_95"]
            lines.append(
                f"| `{split}` | {stats['mean']:.1f} | [{low:.1f}, {high:.1f}] | "
                f"{'yes' if stats['significant'] else 'no'} |"
            )

    lines += [
        "",
        "## Direct support diagnostic (`oracle_semantic` arm)",
        "",
        (
            "MAE is absolute q50 error against realized demand. Marginal columns classify "
            "the demand-regime value exactly as requested. The joint column checks the "
            "regime-event support that actually defines the split."
        ),
        "",
        "| model class | OOD marginal outside fraction | OOD marginal outside MAE | "
        "OOD marginal in-support MAE | OOD joint outside fraction | OOD joint outside MAE | "
        "ID joint in-support MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_class, model_result in result["model_classes"].items():
        aggregate = model_result["diagnostic"]["aggregate"]
        ood_marginal = aggregate["test_ood_regime"]["marginal_demand_regime"]
        ood_joint = aggregate["test_ood_regime"]["joint_regime_event"]
        id_joint = aggregate["test_id"]["joint_regime_event"]
        lines.append(
            f"| `{model_class}` | {ood_marginal['mean_outside_support_fraction']:.3f} | "
            f"{_format_optional(ood_marginal['mean_q50_mae_outside_support'])} | "
            f"{_format_optional(ood_marginal['mean_q50_mae_in_support'])} | "
            f"{ood_joint['mean_outside_support_fraction']:.3f} | "
            f"{_format_optional(ood_joint['mean_q50_mae_outside_support'])} | "
            f"{_format_optional(id_joint['mean_q50_mae_in_support'])} |"
        )

    lines += ["", "## Sign-flip summary", "", render_summary_table(result).rstrip()]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the command-line sweep and write JSON and Markdown artifacts."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=7)
    parser.add_argument("--reference", default="structured_only")
    parser.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS))
    parser.add_argument("--model-classes", nargs="*", default=list(DEFAULT_MODEL_CLASSES))
    parser.add_argument(
        "--template", default="configs/experiment/full_llm_json_ollama_phi4.yaml"
    )
    parser.add_argument("--artifact-dir", default="artifacts/model_class_sweep")
    parser.add_argument("--bootstrap-resamples", type=int, default=20000)
    add_extraction_cache_arguments(parser)
    args = parser.parse_args()

    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    result = run_sweep(
        seeds=args.seeds,
        arms=tuple(args.arms),
        model_classes=tuple(args.model_classes),
        splits=DEFAULT_SPLITS,
        template=Path(args.template),
        reference=args.reference,
        bootstrap_resamples=args.bootstrap_resamples,
        seed_start=args.seed_start,
        progress=True,
        extraction_cache_mode=args.extraction_cache,
        extraction_cache_dir=args.extraction_cache_dir,
    )
    (artifact_dir / "model_class_sweep.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    markdown = render_markdown(result)
    (artifact_dir / "model_class_sweep.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
