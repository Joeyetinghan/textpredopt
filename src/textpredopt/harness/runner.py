"""Shared experiment orchestration helpers.

Providers are not constructed here. ``build_provider`` is re-exported from
:mod:`textpredopt.harness.providers`, which holds the one mapping from a
dataset config's ``provider`` name to the adapter that implements it.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from textpredopt.harness.config import load_config, resolve_relative_path
from textpredopt.harness.dataset_versioning import VALID_SPLITS, make_run_id
from textpredopt.harness.io import write_json, write_jsonl
from textpredopt.harness.providers import build_provider
from textpredopt.harness.schemas import DecisionRecord, Instance
from textpredopt.eval.aggregate import aggregate_run
from textpredopt.eval.plots import write_summary_svg
from textpredopt.representations import build_extractor
from textpredopt.representations.cache import CacheStore
from textpredopt.structures.threshold_act_wait import (
    expected_cost_for_action,
    predicted_probability_from_record,
    realized_cost_for_action,
    solve_threshold_act_wait,
)
from textpredopt.structures.newsvendor_capacitated import (
    realized_profit,
    solve_capacitated_newsvendor,
)
from textpredopt.structures.newsvendor_oracle import saa_oracle_solution
from textpredopt.structures.scenarios import (
    prediction_records_by_instance,
    realized_demand_by_instance,
    scenarios_from_predictions,
    sku_params,
)
from textpredopt.prediction.selection import (
    apply_hyperparameters,
    coupled_knapsack_decisions,
    coupled_mean_variance_decisions,
    coupled_mnl_assortment_decisions,
    decision_event_keys,
    fit_arm,
    is_binary_probability_config,
    predict_arm,
    select_from_splits,
)
from textpredopt.prediction.direct import (
    DirectRuntimeBlocked,
    build_direct_predictor,
    is_direct_predictor_config,
    validate_direct_evaluation_splits,
)


def load_experiment_bundle(config_path: str | Path) -> dict[str, Any]:
    """Load the component configs for a standalone experiment."""
    experiment_path = Path(config_path)
    experiment = load_config(experiment_path)
    if experiment.get("status") == "historical_candidate_metadata":
        raise ValueError(f"{experiment_path.name}: {experiment['note']}")
    return {
        "experiment": experiment,
        "dataset": load_config(resolve_relative_path(experiment_path, experiment["dataset"])),
        "extractor": load_config(resolve_relative_path(experiment_path, experiment["extractor"])),
        "predictor": load_config(resolve_relative_path(experiment_path, experiment["predictor"])),
        "optimizer": load_config(resolve_relative_path(experiment_path, experiment["optimizer"])),
        "config_path": experiment_path,
    }


def ensure_direct_runtime_allowed(bundle: dict[str, Any]) -> None:
    """Fail closed before a staged direct run can touch its runtime.

    A blocked direct experiment must be rejected at the harness boundary.  In
    particular, callers must not construct a dataset provider, generate
    instances, open a cache, or construct a model/client before observing the
    ``requests_allowed`` gate.  The check is intentionally limited to direct
    predictor configs so ordinary offline pipelines retain their historical
    behavior when they carry unrelated runtime metadata.
    """

    if not is_direct_predictor_config(bundle.get("predictor")):
        return
    runtime_protocol = bundle.get("experiment", {}).get("runtime_protocol")
    if isinstance(runtime_protocol, dict) and runtime_protocol.get(
        "requests_allowed"
    ) is False:
        raise DirectRuntimeBlocked(
            "Direct experiment runtime_protocol.requests_allowed=false; "
            "staged direct requests remain blocked"
        )


_PROVIDER_BACKED_SEMANTIC_EXTRACTORS = frozenset(
    {
        "llm_json",
        "cyber_llm_json",
        "timemmd_llm_json",
        "amazon_llm_json",
        "stocknet_llm_json",
        "cli_json",
    }
)


class SemanticProviderRequestsBlocked(RuntimeError):
    """Raised before a blocked semantic provider extractor is constructed."""


def _is_provider_backed_semantic_extractor(config: Any) -> bool:
    if not isinstance(config, dict):
        return False
    extractor_type = str(config.get("extractor", ""))
    if extractor_type in _PROVIDER_BACKED_SEMANTIC_EXTRACTORS:
        return True
    if extractor_type in {"shuffled_text", "entity_date_probe"}:
        return _is_provider_backed_semantic_extractor(config.get("wrapped_extractor"))
    return False


def ensure_semantic_provider_requests_allowed(
    bundle: dict[str, Any],
    *,
    extractor_configs: Sequence[dict[str, Any]] | None = None,
) -> None:
    """Reject provider-backed semantic extraction when either request flag is false.

    An explicit false takes precedence if both flags are present; missing flags
    preserve legacy behavior. This guard runs before extraction caches,
    extractor constructors, or dataset providers are touched by
    experiment-configured execution entrypoints. Local semantic baselines and
    ordinary offline extractors are unaffected.
    """

    experiment = bundle.get("experiment", {})
    runtime_protocol = experiment.get("runtime_protocol") if isinstance(experiment, dict) else None
    if not isinstance(runtime_protocol, dict) or not any(
        runtime_protocol.get(flag) is False
        for flag in ("requests_allowed", "provider_requests_allowed")
    ):
        return
    configs: Sequence[Any]
    if extractor_configs is not None:
        configs = extractor_configs
    else:
        candidates: list[Any] = [bundle.get("extractor")]
        configured = bundle.get("extractors")
        if isinstance(configured, list):
            candidates.extend(configured)
        configs = candidates
    if any(_is_provider_backed_semantic_extractor(config) for config in configs):
        raise SemanticProviderRequestsBlocked(
            "Experiment runtime_protocol explicitly disables requests; "
            "staged semantic provider requests remain blocked"
        )


def run_pipeline(
    config_path: str | Path,
    *,
    task_identity: dict[str, str] | None = None,
    cache_store: CacheStore | None = None,
) -> dict[str, list[DecisionRecord]]:
    """Run extraction, prediction, and optimization for one experiment config."""

    bundle = load_experiment_bundle(config_path)
    ensure_direct_runtime_allowed(bundle)
    ensure_semantic_provider_requests_allowed(bundle)
    if task_identity is not None:
        bundle["_task_identity"] = dict(task_identity)
    instances_by_split = generate_instances(bundle)
    extractions_by_split = run_extraction(
        bundle, instances_by_split, cache_store=cache_store
    )
    predictions_by_split = run_prediction(
        bundle, instances_by_split, extractions_by_split, cache_store=cache_store
    )
    return run_optimization(
        bundle,
        instances_by_split,
        predictions_by_split,
        extractions_by_split,
    )


def artifact_file(root: str | Path, kind: str, filename: str) -> Path:
    target = Path(root) / kind / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _prediction_contract(config: dict[str, Any]) -> tuple[str, str]:
    """Resolve the explicit prediction branch and its primary Q2 metric."""

    kind = config.get("prediction_kind", "quantile")
    if kind in (None, "quantile", "quantiles"):
        return "quantile", "mean_pinball_loss"
    if kind == "binary_probability":
        return "binary_probability", "brier_loss"
    raise ValueError(f"Unknown predictor prediction_kind: {kind!r}")


def _decorate_selection_payload(
    payload: dict[str, Any], predictor_config: dict[str, Any]
) -> dict[str, Any]:
    """Persist the prediction branch beside validation candidate scores."""

    kind, metric = _prediction_contract(predictor_config)
    for name, value in (("prediction_kind", kind), ("prediction_metric", metric)):
        existing = payload.get(name)
        if existing is not None and existing != value:
            raise ValueError(f"Selection {name} disagrees with predictor configuration")
        payload[name] = value
    return payload


def _run_extractor_id(bundle: dict[str, Any]) -> str:
    """Return the run-id arm name for ordinary and direct predictors."""

    if is_direct_predictor_config(bundle.get("predictor")):
        return "direct_llm"
    return str(bundle["extractor"]["extractor_id"])


def generate_instances(
    bundle: dict[str, Any], *, splits: Sequence[str] | None = None
) -> dict[str, list[Instance]]:
    """Build all historical splits, or only an explicit opt-in subset.

    The default preserves the original pipeline behavior.  Validation-only
    pilots pass their train/val/evaluation split set explicitly so a provider
    is never asked to read held-out test files merely because its legacy
    ``build_all`` implementation enumerates every registered split.
    """

    ensure_direct_runtime_allowed(bundle)
    direct_mode = is_direct_predictor_config(bundle.get("predictor"))
    if splits is None and direct_mode:
        # Direct selection is validation-only and evaluation is explicitly
        # declared by the experiment.  Do not materialize unlisted OOD/test
        # aliases merely because a legacy provider exposes them from
        # ``build_all``; this keeps direct split provenance closed at the
        # runner boundary as well as at the prompt boundary.
        declared = bundle.get("experiment", {}).get("evaluation_splits")
        if not isinstance(declared, Sequence) or isinstance(
            declared, (str, bytes, bytearray)
        ):
            raise ValueError(
                "Direct experiments must declare evaluation_splits as a sequence"
            )
        declared_splits = validate_direct_evaluation_splits(declared)
        splits = ["train", "val", *declared_splits]
    elif splits is not None and direct_mode:
        if isinstance(splits, (str, bytes, bytearray)):
            raise ValueError(
                "Direct instance generation requires splits as a sequence of "
                "registered split names"
            )
        requested_values = list(splits)
        invalid = [
            split
            for split in requested_values
            if not isinstance(split, str) or split not in VALID_SPLITS
        ]
        if invalid:
            allowed = ", ".join(VALID_SPLITS)
            raise ValueError(
                "Direct instance generation requires registered splits "
                f"({allowed}); invalid={invalid!r}"
            )
        splits = requested_values
    provider = build_provider(bundle["dataset"])
    seed = int(bundle["experiment"]["seed"])
    if splits is None:
        return provider.build_all(seed=seed)
    requested = list(dict.fromkeys(str(split) for split in splits))
    if not requested:
        raise ValueError("At least one instance split is required")
    return {split: provider.build(split, seed=seed) for split in requested}


def run_extraction(
    bundle: dict[str, Any],
    instances_by_split: dict[str, list[Instance]],
    *,
    cache_store: CacheStore | None = None,
) -> dict[str, list[Any]]:
    """Extract every split and persist the records as JSONL artifacts.

    ``cache_store`` is the persistent extraction cache when one is configured;
    ``None`` falls back to the legacy flat raw-response store.
    """

    # Direct LLM arms consume the eligible anchor input themselves.  Returning
    # empty extraction lists keeps the artifact/optimizer interfaces intact
    # while making it impossible for this path to fit or call a semantic
    # extractor as an accidental prerequisite.
    if is_direct_predictor_config(bundle.get("predictor")):
        return {split: [] for split in instances_by_split}

    ensure_semantic_provider_requests_allowed(bundle)

    extractor_config = bundle["extractor"]
    extractor = build_extractor(
        extractor_config,
        cache_store=cache_store if cache_store is not None else CacheStore(),
        optimizer_config=bundle.get("optimizer"),
    )
    extractor.fit(instances_by_split["train"])
    output = {split: extractor.extract_all(instances) for split, instances in instances_by_split.items()}
    artifact_root = bundle["experiment"]["artifact_dir"]
    dataset_id = bundle["dataset"]["dataset_id"]
    extractor_id = extractor_config["extractor_id"]
    seed = int(bundle["experiment"]["seed"])
    for split, records in output.items():
        write_jsonl(
            records,
            artifact_file(
                artifact_root,
                "extractions",
                f"{dataset_id}.{extractor_id}.{split}.{seed}.jsonl",
            ),
        )
    return output


def run_prediction(
    bundle: dict[str, Any],
    instances_by_split: dict[str, list[Instance]],
    extractions_by_split: dict[str, list[Any]],
    *,
    cache_store: CacheStore | None = None,
) -> dict[str, list[Any]]:
    """Select, fit, and predict every evaluation split for one experiment."""

    predictor_config = bundle["predictor"]
    experiment = bundle["experiment"]
    seed = int(experiment["seed"])
    ensure_direct_runtime_allowed(bundle)
    if is_direct_predictor_config(predictor_config):
        return _run_direct_prediction(
            bundle,
            instances_by_split,
            extractions_by_split,
            cache_store=cache_store,
        )
    extractor_config = bundle["extractor"]
    selection_declared = "selection" in experiment or "selection" in predictor_config
    selection_config = dict(
        experiment.get("selection", predictor_config.get("selection", {}))
    )
    if "refit_on_train_val" in experiment:
        selection_config["refit_on_train_val"] = bool(
            experiment["refit_on_train_val"]
        )
    else:
        selection_config.setdefault("refit_on_train_val", False)
    selection_enabled = bool(selection_config.pop("enabled", selection_declared))
    if selection_enabled:
        selection = select_from_splits(
            train_instances=instances_by_split["train"],
            val_instances=instances_by_split["val"],
            extractor_config=extractor_config,
            predictor_config=predictor_config,
            optimizer_config=bundle["optimizer"],
            seed=seed,
            selection_config=selection_config,
            cache_store=cache_store,
        )
        hyperparameters = selection.selected_hyperparameters
        refit_on_train_val = selection.refit_on_train_val
        bundle["_selection_result"] = _decorate_selection_payload(
            selection.to_dict(), predictor_config
        )
        write_json(
            selection.to_dict(),
            artifact_file(
                experiment["artifact_dir"],
                "runs",
                (
                    f"{bundle['dataset']['dataset_id']}.{extractor_config['extractor_id']}."
                    f"{predictor_config['predictor_id']}.{seed}.selection.json"
                ),
            ),
        )
    else:
        hyperparameters = {
            "l2_penalty": predictor_config["l2_penalty"],
        }
        if not is_binary_probability_config(predictor_config):
            hyperparameters["log_target"] = bool(
                predictor_config.get("log_target", False)
            )
        if extractor_config.get("extractor") == "tfidf":
            hyperparameters["max_features"] = extractor_config.get("max_features", 5000)
        if predictor_config.get("model_class") == "mlp" or predictor_config.get(
            "predictor"
        ) in {"mlp", "quantile_mlp"}:
            hyperparameters["hidden_dim"] = predictor_config.get("hidden_dim", 16)
        refit_on_train_val = bool(selection_config.get("refit_on_train_val", False))
    fitted = fit_arm(
        instances_by_split["train"],
        extractor_config,
        predictor_config,
        hyperparameters,
        seed=seed,
        val_instances=instances_by_split.get("val"),
        refit_on_train_val=refit_on_train_val,
        cache_store=cache_store,
        optimizer_config=bundle["optimizer"],
    )
    artifact = fitted.artifact
    prediction_kind, prediction_metric = _prediction_contract(predictor_config)
    selected_extractor, selected_predictor = apply_hyperparameters(
        extractor_config, predictor_config, hyperparameters
    )
    bundle["_selected_extractor"] = selected_extractor
    bundle["_selected_predictor"] = selected_predictor
    artifact_root = bundle["experiment"]["artifact_dir"]
    write_json(
        asdict(artifact),
        artifact_file(
            artifact_root,
            "runs",
            (
                f"{bundle['dataset']['dataset_id']}.{bundle['extractor']['extractor_id']}."
                f"{predictor_config['predictor_id']}.{bundle['experiment']['seed']}.model.json"
            ),
        ),
    )
    bundle["_predictor_metadata"] = {
        "prediction_kind": prediction_kind,
        "metric": prediction_metric,
        "backend": artifact.parameters.get("backend", predictor_config.get("backend")),
        "log_target": artifact.parameters.get("log_target", False),
        "signed_target": bool(artifact.parameters.get("signed_target", False)),
        "model_class": artifact.parameters.get("model_class", "linear"),
        "output_policy": copy.deepcopy(artifact.parameters.get("output_policy")),
        "target_contract": (
            artifact.parameters.get("output_policy", {}).get("target_contract")
            if isinstance(artifact.parameters.get("output_policy"), dict)
            else predictor_config.get("output_policy", {}).get("target_contract")
            if isinstance(predictor_config.get("output_policy"), dict)
            else None
        ),
        "selected_hyperparameters": hyperparameters,
        "selection_criterion": (
            bundle["_selection_result"]["primary_criterion"]
            if selection_enabled
            else None
        ),
    }
    predictions_by_split = {}
    for split in bundle["experiment"]["evaluation_splits"]:
        records, selected_extractions = predict_arm(
            fitted, instances_by_split[split], seed=seed
        )
        extractions_by_split[split] = selected_extractions
        write_jsonl(
            selected_extractions,
            artifact_file(
                artifact_root,
                "extractions",
                (
                    f"{bundle['dataset']['dataset_id']}."
                    f"{extractor_config['extractor_id']}.{split}.{seed}.jsonl"
                ),
            ),
        )
        predictions_by_split[split] = records
        run_id = make_run_id(
            bundle["dataset"]["dataset_id"],
            _run_extractor_id(bundle),
            predictor_config["predictor_id"],
            bundle["optimizer"]["optimizer_id"],
            split,
            int(bundle["experiment"]["seed"]),
        )
        write_jsonl(records, artifact_file(artifact_root, "predictions", f"{run_id}.jsonl"))
    return predictions_by_split


def _run_direct_prediction(
    bundle: dict[str, Any],
    instances_by_split: dict[str, list[Instance]],
    extractions_by_split: dict[str, list[Any]],
    *,
    cache_store: CacheStore | None = None,
) -> dict[str, list[Any]]:
    """Select and run a direct arm through the shared optimizer boundary."""

    predictor_config = bundle["predictor"]
    experiment = bundle["experiment"]
    ensure_direct_runtime_allowed(bundle)
    seed = int(experiment["seed"])
    artifact_root = experiment["artifact_dir"]
    predictor_id = str(predictor_config["predictor_id"])
    prediction_kind, prediction_metric = _prediction_contract(predictor_config)
    direct_cache_store = (
        cache_store if cache_store is not None else CacheStore(mode="off")
    )
    arm = build_direct_predictor(
        predictor_config,
        cache_store=direct_cache_store,
        trace_dir=Path(artifact_root) / "direct_traces",
        run_context={
            "task_id": str(predictor_config.get("task", "")),
            "registry_task": str(predictor_config.get("task", "")),
            "dataset_id": str(bundle["dataset"].get("dataset_id", "")),
            "config_path": str(bundle.get("config_path", "")),
            "origin_or_seed": seed,
        },
    )
    selection_declared = (
        "selection" in experiment
        or "selection" in predictor_config
        or bool(predictor_config.get("candidates"))
        or bool(predictor_config.get("require_selection", False))
    )
    selection_config = dict(
        experiment.get("selection", predictor_config.get("selection", {}))
    )
    if "refit_on_train_val" in experiment:
        selection_config["refit_on_train_val"] = bool(
            experiment["refit_on_train_val"]
        )
    else:
        selection_config.setdefault("refit_on_train_val", False)
    selection_enabled = bool(selection_config.pop("enabled", selection_declared))
    if selection_enabled:
        selection = arm.select(
            instances_by_split["train"],
            instances_by_split["val"],
            candidates=predictor_config.get(
                "candidates", predictor_config.get("settings_candidates")
            ),
            seed=seed,
            optimizer_config=bundle["optimizer"],
            selection_config=selection_config,
        )
        selected_settings = selection.selected_candidate
        selection_payload = _decorate_selection_payload(
            selection.to_dict(), predictor_config
        )
        bundle["_selection_result"] = selection_payload
        write_json(
            selection_payload,
            artifact_file(
                artifact_root,
                "runs",
                (
                    f"{bundle['dataset']['dataset_id']}.direct_llm."
                    f"{predictor_id}.{seed}.selection.json"
                ),
            ),
        )
    else:
        arm.fit(instances_by_split["train"])
        selected_settings = None
    bundle["_selected_predictor"] = dict(predictor_config)
    bundle["_selected_extractor"] = None
    bundle["_predictor_metadata"] = {
        "prediction_kind": prediction_kind,
        "metric": prediction_metric,
        "backend": "direct_llm",
        "model_class": "direct_llm",
        "log_target": False,
        "signed_target": str(predictor_config.get("task", "")).lower()
        in {"stocknet", "stocknet_portfolio"},
        "selected_settings": selected_settings,
        "output_policy": (
            None
            if arm.output_policy is None
            else arm.output_policy.identity()
        ),
        "selection_criterion": (
            bundle["_selection_result"].get("primary_criterion")
            if selection_enabled
            else None
        ),
    }
    write_json(
        {
            "predictor_id": predictor_id,
            "predictor": "direct_llm",
            "task": arm.task,
            "provider": arm.provider,
            "model": arm.model,
            "schema_version": arm.schema_version,
            "output_policy": (
                None
                if arm.output_policy is None
                else arm.output_policy.identity()
            ),
            "prompt_version": arm.prompt_version,
            "candidate_budget": arm.candidate_budget,
            "selected_settings": selected_settings,
            "selection": bundle.get("_selection_result"),
        },
        artifact_file(
            artifact_root,
            "runs",
            f"{bundle['dataset']['dataset_id']}.direct_llm.{predictor_id}.{seed}.model.json",
        ),
    )
    predictions_by_split: dict[str, list[Any]] = {}
    for split in experiment["evaluation_splits"]:
        records = arm.predict_split(
            instances_by_split[split],
            phase="test",
            candidate=selected_settings,
        )
        extractions_by_split[split] = []
        predictions_by_split[split] = records
        run_id = make_run_id(
            bundle["dataset"]["dataset_id"],
            "direct_llm",
            predictor_id,
            bundle["optimizer"]["optimizer_id"],
            split,
            seed,
        )
        write_jsonl(records, artifact_file(artifact_root, "predictions", f"{run_id}.jsonl"))
    return predictions_by_split


def run_optimization(
    bundle: dict[str, Any],
    instances_by_split: dict[str, list[Instance]],
    predictions_by_split: dict[str, list[Any]],
    extractions_by_split: dict[str, list[Any]],
) -> dict[str, list[DecisionRecord]]:
    optimizer_type = bundle["optimizer"].get(
        "optimizer", bundle["optimizer"].get("optimizer_id", "newsvendor_saa")
    )
    if optimizer_type == "budget_knapsack":
        return run_budget_knapsack_optimization(
            bundle, instances_by_split, predictions_by_split, extractions_by_split
        )
    if optimizer_type == "threshold_act_wait":
        return run_act_wait_optimization(
            bundle, instances_by_split, predictions_by_split, extractions_by_split
        )
    if optimizer_type == "mnl_assortment":
        return run_mnl_assortment_optimization(
            bundle, instances_by_split, predictions_by_split, extractions_by_split
        )
    if optimizer_type in {
        "mean_variance_portfolio",
        "continuous_mean_variance",
        "mean_variance",
    }:
        return run_mean_variance_optimization(
            bundle, instances_by_split, predictions_by_split, extractions_by_split
        )
    probabilities = tuple(float(item) for item in bundle["optimizer"]["scenario_probabilities"])
    artifact_root = bundle["experiment"]["artifact_dir"]
    output = {}
    for split in bundle["experiment"]["evaluation_splits"]:
        prediction_map = prediction_records_by_instance(predictions_by_split[split])
        decisions: list[DecisionRecord] = []
        for instance in instances_by_split[split]:
            params = sku_params(instance)
            scenarios = scenarios_from_predictions(prediction_map[instance.instance_id], probabilities)
            solution = solve_capacitated_newsvendor(
                sku_params=params,
                scenarios_by_sku=scenarios,
                capacity=float(instance.optimization_metadata["capacity"]),
            )
            oracle = saa_oracle_solution(
                instance,
                n_scenarios=int(bundle["optimizer"].get("oracle_n_scenarios", 200)),
                seed=int(bundle["experiment"]["seed"]),
            )
            realized = realized_demand_by_instance(instance)
            realized_total = 0.0
            oracle_total = 0.0
            for sku_id, quantity in solution.orders.items():
                realized_total += realized_profit(
                    quantity,
                    realized_demand=realized[sku_id],
                    sell_price=float(params[sku_id]["sell_price"]),
                    unit_cost=float(params[sku_id]["unit_cost"]),
                    salvage_value=float(params[sku_id]["salvage_value"]),
                )
                oracle_total += realized_profit(
                    oracle.orders[sku_id],
                    realized_demand=realized[sku_id],
                    sell_price=float(params[sku_id]["sell_price"]),
                    unit_cost=float(params[sku_id]["unit_cost"]),
                    salvage_value=float(params[sku_id]["salvage_value"]),
                )
            decisions.append(
                DecisionRecord(
                    instance_id=instance.instance_id,
                    optimizer_id=bundle["optimizer"]["optimizer_id"],
                    orders_by_sku={sku_id: float(value) for sku_id, value in solution.orders.items()},
                    objective_value=float(solution.objective_value),
                    realized_profit=float(realized_total),
                    regret=float(oracle_total - realized_total),
                )
            )
        output[split] = decisions
        run_id = make_run_id(
            bundle["dataset"]["dataset_id"],
            _run_extractor_id(bundle),
            bundle["predictor"]["predictor_id"],
            bundle["optimizer"]["optimizer_id"],
            split,
            int(bundle["experiment"]["seed"]),
        )
        write_jsonl(decisions, artifact_file(artifact_root, "decisions", f"{run_id}.jsonl"))
        summary = aggregate_run(
            run_id=run_id,
            instances=instances_by_split[split],
            extractions=extractions_by_split[split],
            predictions=predictions_by_split[split],
            decisions=decisions,
            predictor_metadata=bundle.get("_predictor_metadata"),
        )
        if "_task_identity" in bundle:
            summary["task_set"] = dict(bundle["_task_identity"])
        write_json(summary, artifact_file(artifact_root, "summaries", f"{run_id}.json"))
        write_summary_svg(summary, artifact_file(artifact_root, "summaries", f"{run_id}.svg"))
    return output


def run_mean_variance_optimization(
    bundle: dict[str, Any],
    instances_by_split: dict[str, list[Instance]],
    predictions_by_split: dict[str, list[Any]],
    extractions_by_split: dict[str, list[Any]],
) -> dict[str, list[DecisionRecord]]:
    """Run one continuous portfolio solve per declared coupling group.

    StockNet's capital budget resets each trading day.  The optimizer may
    override ``coupling_key`` explicitly; otherwise the provider's standard
    ``optimization_metadata['coupling_key']`` is used.  The decision helper
    emits one full-group record per input asset so all report arrays stay
    aligned with their corresponding instances.
    """

    artifact_root = bundle["experiment"]["artifact_dir"]
    optimizer_config = bundle["optimizer"]
    coupling_key = optimizer_config.get("coupling_key", "coupling_key")
    output: dict[str, list[DecisionRecord]] = {}
    optimizer_id = str(
        optimizer_config.get("optimizer_id", "mean_variance_portfolio")
    )
    for split in bundle["experiment"]["evaluation_splits"]:
        decisions = coupled_mean_variance_decisions(
            instances_by_split[split],
            prediction_records_by_instance(predictions_by_split[split]),
            optimizer_config,
            coupling_key=None if coupling_key is None else str(coupling_key),
        )
        output[split] = decisions
        run_id = make_run_id(
            bundle["dataset"]["dataset_id"],
            _run_extractor_id(bundle),
            bundle["predictor"]["predictor_id"],
            optimizer_id,
            split,
            int(bundle["experiment"]["seed"]),
        )
        write_jsonl(
            decisions,
            artifact_file(artifact_root, "decisions", f"{run_id}.jsonl"),
        )
        summary = aggregate_run(
            run_id=run_id,
            instances=instances_by_split[split],
            extractions=extractions_by_split[split],
            predictions=predictions_by_split[split],
            decisions=decisions,
            predictor_metadata=bundle.get("_predictor_metadata"),
            decision_event_keys=decision_event_keys(
                instances_by_split[split], optimizer_config
            ),
        )
        if "_task_identity" in bundle:
            summary["task_set"] = dict(bundle["_task_identity"])
        write_json(summary, artifact_file(artifact_root, "summaries", f"{run_id}.json"))
        write_summary_svg(summary, artifact_file(artifact_root, "summaries", f"{run_id}.svg"))
    return output


def run_mnl_assortment_optimization(
    bundle: dict[str, Any],
    instances_by_split: dict[str, list[Instance]],
    predictions_by_split: dict[str, list[Any]],
    extractions_by_split: dict[str, list[Any]],
) -> dict[str, list[DecisionRecord]]:
    """Run one exact assortment solve per declared coupling group.

    An assortment resets with the shelf: one category in one period is one
    decision event, and the instances sharing that event's ``coupling_key`` are
    its candidate products. The optimizer config may override the key name;
    otherwise the provider's standard ``optimization_metadata['coupling_key']``
    is used. The decision helper emits one group record per candidate product,
    and the summary is weighted by decision event so a category offering many
    candidates does not outvote one offering few.
    """

    artifact_root = bundle["experiment"]["artifact_dir"]
    optimizer_config = bundle["optimizer"]
    coupling_key = optimizer_config.get("coupling_key", "coupling_key")
    optimizer_id = str(optimizer_config.get("optimizer_id", "mnl_assortment"))
    output: dict[str, list[DecisionRecord]] = {}
    for split in bundle["experiment"]["evaluation_splits"]:
        decisions = coupled_mnl_assortment_decisions(
            instances_by_split[split],
            prediction_records_by_instance(predictions_by_split[split]),
            optimizer_config,
            coupling_key=None if coupling_key is None else str(coupling_key),
        )
        output[split] = decisions
        run_id = make_run_id(
            bundle["dataset"]["dataset_id"],
            _run_extractor_id(bundle),
            bundle["predictor"]["predictor_id"],
            optimizer_id,
            split,
            int(bundle["experiment"]["seed"]),
        )
        write_jsonl(
            decisions,
            artifact_file(artifact_root, "decisions", f"{run_id}.jsonl"),
        )
        summary = aggregate_run(
            run_id=run_id,
            instances=instances_by_split[split],
            extractions=extractions_by_split[split],
            predictions=predictions_by_split[split],
            decisions=decisions,
            predictor_metadata=bundle.get("_predictor_metadata"),
            decision_event_keys=decision_event_keys(
                instances_by_split[split], optimizer_config
            ),
        )
        if "_task_identity" in bundle:
            summary["task_set"] = dict(bundle["_task_identity"])
        write_json(summary, artifact_file(artifact_root, "summaries", f"{run_id}.json"))
        write_summary_svg(summary, artifact_file(artifact_root, "summaries", f"{run_id}.svg"))
    return output


def run_budget_knapsack_optimization(
    bundle: dict[str, Any],
    instances_by_split: dict[str, list[Instance]],
    predictions_by_split: dict[str, Any],
    extractions_by_split: dict[str, Any],
) -> dict[str, list[DecisionRecord]]:
    """Optimize every evaluation split as coupled knapsacks.

    ``optimizer.coupling_key`` names the ``optimization_metadata`` key whose
    value delimits one budget. Without it the whole split shares one budget,
    which is what the CyberActWait cells declare.
    """

    artifact_root = bundle["experiment"]["artifact_dir"]
    coupling_key = bundle["optimizer"].get("coupling_key")
    output: dict[str, list[DecisionRecord]] = {}
    for split in bundle["experiment"]["evaluation_splits"]:
        decisions = coupled_knapsack_decisions(
            instances_by_split[split],
            prediction_records_by_instance(predictions_by_split[split]),
            bundle["optimizer"],
            coupling_key=None if coupling_key is None else str(coupling_key),
        )
        output[split] = decisions
        run_id = make_run_id(
            bundle["dataset"]["dataset_id"],
            _run_extractor_id(bundle),
            bundle["predictor"]["predictor_id"],
            bundle["optimizer"]["optimizer_id"],
            split,
            int(bundle["experiment"]["seed"]),
        )
        write_jsonl(
            decisions,
            artifact_file(artifact_root, "decisions", f"{run_id}.jsonl"),
        )
        summary = aggregate_run(
            run_id=run_id,
            instances=instances_by_split[split],
            extractions=extractions_by_split[split],
            predictions=predictions_by_split[split],
            decisions=decisions,
            predictor_metadata=bundle.get("_predictor_metadata"),
        )
        if "_task_identity" in bundle:
            summary["task_set"] = dict(bundle["_task_identity"])
        write_json(
            summary,
            artifact_file(artifact_root, "summaries", f"{run_id}.json"),
        )
        write_summary_svg(
            summary,
            artifact_file(artifact_root, "summaries", f"{run_id}.svg"),
        )
    return output


def run_act_wait_optimization(
    bundle: dict[str, Any],
    instances_by_split: dict[str, list[Instance]],
    predictions_by_split: dict[str, list[Any]],
    extractions_by_split: dict[str, list[Any]],
) -> dict[str, list[DecisionRecord]]:
    artifact_root = bundle["experiment"]["artifact_dir"]
    threshold_raw = bundle["optimizer"].get("threshold_override")
    threshold_override = None if threshold_raw is None else float(threshold_raw)
    output = {}
    for split in bundle["experiment"]["evaluation_splits"]:
        prediction_map = prediction_records_by_instance(predictions_by_split[split])
        decisions: list[DecisionRecord] = []
        for instance in instances_by_split[split]:
            params = sku_params(instance)
            records = prediction_map[instance.instance_id]
            predicted = {
                record.sku_id: predicted_probability_from_record(record)
                for record in records
            }
            actions = solve_threshold_act_wait(
                sku_params=params,
                predicted_probabilities=predicted,
                threshold_override=threshold_override,
            )
            realized_targets = {
                item["sku_id"]: float(item["realized_risk_event"])
                for item in instance.uncertainty_targets["sku_targets"]
            }
            expected_total = 0.0
            realized_total = 0.0
            oracle_total = 0.0
            for sku_id, action in actions.items():
                item_params = params[sku_id]
                expected_total += expected_cost_for_action(
                    action=action,
                    probability=predicted[sku_id],
                    patch_cost=float(item_params["patch_cost"]),
                    wait_cost=float(item_params.get("wait_cost", 0.0)),
                    loss_if_exploited=float(item_params["loss_if_exploited"]),
                    residual_loss_if_patched=float(item_params["residual_loss_if_patched"]),
                )
                realized_total += realized_cost_for_action(
                    action=action,
                    realized_event=realized_targets[sku_id],
                    patch_cost=float(item_params["patch_cost"]),
                    wait_cost=float(item_params.get("wait_cost", 0.0)),
                    loss_if_exploited=float(item_params["loss_if_exploited"]),
                    residual_loss_if_patched=float(item_params["residual_loss_if_patched"]),
                )
                act_cost = realized_cost_for_action(
                    action=1.0,
                    realized_event=realized_targets[sku_id],
                    patch_cost=float(item_params["patch_cost"]),
                    wait_cost=float(item_params.get("wait_cost", 0.0)),
                    loss_if_exploited=float(item_params["loss_if_exploited"]),
                    residual_loss_if_patched=float(item_params["residual_loss_if_patched"]),
                )
                wait_cost = realized_cost_for_action(
                    action=0.0,
                    realized_event=realized_targets[sku_id],
                    patch_cost=float(item_params["patch_cost"]),
                    wait_cost=float(item_params.get("wait_cost", 0.0)),
                    loss_if_exploited=float(item_params["loss_if_exploited"]),
                    residual_loss_if_patched=float(item_params["residual_loss_if_patched"]),
                )
                oracle_total += min(act_cost, wait_cost)
            decisions.append(
                DecisionRecord(
                    instance_id=instance.instance_id,
                    optimizer_id=bundle["optimizer"]["optimizer_id"],
                    orders_by_sku={sku_id: float(value) for sku_id, value in actions.items()},
                    objective_value=float(-expected_total),
                    realized_profit=float(-realized_total),
                    regret=float(realized_total - oracle_total),
                )
            )
        output[split] = decisions
        run_id = make_run_id(
            bundle["dataset"]["dataset_id"],
            _run_extractor_id(bundle),
            bundle["predictor"]["predictor_id"],
            bundle["optimizer"]["optimizer_id"],
            split,
            int(bundle["experiment"]["seed"]),
        )
        write_jsonl(decisions, artifact_file(artifact_root, "decisions", f"{run_id}.jsonl"))
        summary = aggregate_run(
            run_id=run_id,
            instances=instances_by_split[split],
            extractions=extractions_by_split[split],
            predictions=predictions_by_split[split],
            decisions=decisions,
            predictor_metadata=bundle.get("_predictor_metadata"),
        )
        if "_task_identity" in bundle:
            summary["task_set"] = dict(bundle["_task_identity"])
        write_json(summary, artifact_file(artifact_root, "summaries", f"{run_id}.json"))
        write_summary_svg(summary, artifact_file(artifact_root, "summaries", f"{run_id}.svg"))
    return output
