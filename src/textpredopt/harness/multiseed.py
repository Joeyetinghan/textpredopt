"""Multi-seed benchmark runner and paired uncertainty report."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from textpredopt.harness.config import load_config, resolve_relative_path
from textpredopt.harness.io import write_json
from textpredopt.harness.multiseed_schema import build_multiseed_report
from textpredopt.harness.schemas import Instance, PredictionRecord
from textpredopt.eval.decision_metrics import (
    decision_skill_score,
    event_weighted_mean,
)
from textpredopt.harness.runner import (
    artifact_file,
    ensure_semantic_provider_requests_allowed,
    generate_instances,
)
from textpredopt.harness.subgroups import (
    SubgroupSpec,
    counts,
    masked_by_seed,
    membership,
    parse_subgroups,
    train_threshold,
)
from textpredopt.harness.reporting import (
    MIN_RANKING_CI_ITEMS,
    kendall_attainable_granularity,
    pairwise_ordering_flips,
    ranking_ci_status,
)
from textpredopt.structures.newsvendor_oracle import negative_regret_fraction
from textpredopt.prediction.selection import (
    decision_event_keys,
    decision_records,
    fit_arm,
    predict_arm,
    select_from_splits,
)
from textpredopt.prediction.direct import (
    DirectRuntimeBlocked,
    build_direct_predictor,
    is_direct_predictor_config,
    validate_direct_evaluation_splits,
)
from textpredopt.representations.prompt_pairing import (
    candidate_manifest_digest,
    load_prompt_pairing_manifest,
    manifest_candidates,
    manifest_task_config_path,
)
from textpredopt.representations.cache import (
    CacheStore,
    add_extraction_cache_arguments,
    open_extraction_cache,
    resolve_cache_mode,
)
from textpredopt.representations.shuffled_text import split_permutation_seed
from textpredopt.conformance.text_units import document_group_labels
from textpredopt.harness.evaluation_evidence import EvaluationEvidenceWriter


SHUFFLED_EXTRACTOR_TYPE = "shuffled_text"
"""Extractor type whose arms are negative controls over permuted text."""



def _mean_of_seed_means(
    per_seed_values: Sequence[Sequence[float]],
    per_seed_event_keys: Sequence[Sequence[Any]] | None = None,
) -> float:
    """Return the mean over seeds of each seed's mean.

    ``per_seed_values`` holds one array of per-instance values per seed. Seeds
    need not be the same length: a cell that samples whole temporal blocks, as
    the StockNet cells do, yields a different instance count per seed, and
    ``numpy.mean`` rejects the resulting ragged array outright.

    Weighting each seed equally rather than each instance equally matches the
    rest of this report, whose intervals come from a paired bootstrap over
    seeds. When every seed has the same length the two agree exactly, so this
    changes no previously recorded number.
    """

    seed_means = [
        event_weighted_mean(
            values, None if per_seed_event_keys is None else per_seed_event_keys[index]
        )
        for index, values in enumerate(per_seed_values)
        if len(values)
    ]
    if not seed_means:
        return float("nan")
    return float(np.mean(seed_means))

def kendall_tau(first: list[float], second: list[float]) -> float | None:
    """Compute Kendall's tau-b without scipy."""

    if len(first) != len(second):
        raise ValueError("Kendall inputs must have equal length")
    concordant = 0
    discordant = 0
    ties_first = 0
    ties_second = 0
    for left in range(len(first)):
        for right in range(left + 1, len(first)):
            delta_first = first[left] - first[right]
            delta_second = second[left] - second[right]
            if delta_first == 0.0 and delta_second == 0.0:
                continue
            if delta_first == 0.0:
                ties_first += 1
            elif delta_second == 0.0:
                ties_second += 1
            elif delta_first * delta_second > 0.0:
                concordant += 1
            else:
                discordant += 1
    denominator = math.sqrt(
        (concordant + discordant + ties_first)
        * (concordant + discordant + ties_second)
    )
    if denominator == 0.0:
        return None
    return float((concordant - discordant) / denominator)


def _unit_members(size: int, labels: Sequence[Any] | None) -> list[np.ndarray]:
    """Return the instance indices of each resampling unit inside one seed."""

    if labels is None:
        return [np.array([index]) for index in range(size)]
    if len(labels) != size:
        raise ValueError(
            f"Each seed needs one unit label per instance: {len(labels)} labels "
            f"for {size} instances"
        )
    members: dict[Any, list[int]] = {}
    for index, label in enumerate(labels):
        members.setdefault(label, []).append(index)
    return [np.asarray(rows, dtype=int) for rows in members.values()]


def two_level_bootstrap_ci(
    method_regrets: list[list[float]],
    reference_regrets: list[list[float]],
    *,
    unit_labels: Sequence[Sequence[Any]] | None = None,
    event_keys: Sequence[Sequence[Any] | None] | None = None,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> tuple[float, float] | None:
    """Bootstrap a paired mean difference with seeds outer and units inner.

    ``unit_labels`` optionally names the resampling unit of every instance, one
    label per instance in the same shape as the regret arrays. Instances that
    share a label are resampled together, so two instances built from the same
    documents count as one draw rather than two. Labels that are distinct
    within every seed reproduce the instance-level interval exactly.

    ``event_keys`` optionally names one decision event per instance. When an
    event key is available for a seed, events are the inner resampling units and
    each sampled event contributes its within-event mean. This keeps the
    interval's estimand aligned with ``event_weighted_mean`` for coupled
    optimizers, whose per-instance records repeat one decision result.
    """

    if len(method_regrets) != len(reference_regrets):
        raise ValueError("Method and reference must contain the same seeds")
    if not method_regrets:
        return None
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    if unit_labels is not None and len(unit_labels) != len(method_regrets):
        raise ValueError("Unit labels must cover the same seeds as the regrets")
    if event_keys is not None and len(event_keys) != len(method_regrets):
        raise ValueError("Event keys must cover the same seeds as the regrets")
    for method_values, reference_values in zip(method_regrets, reference_regrets):
        if len(method_values) != len(reference_values):
            raise ValueError("Paired seeds must contain the same instances")
        if not method_values:
            return None
    event_weighted = [
        event_keys is not None and event_keys[index] is not None
        for index in range(len(method_regrets))
    ]
    members = []
    for index, values in enumerate(method_regrets):
        labels = None
        if event_weighted[index]:
            labels = event_keys[index]
        elif unit_labels is not None:
            labels = unit_labels[index]
        members.append(_unit_members(len(values), labels))
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_bootstrap, dtype=float)
    seed_count = len(method_regrets)
    for bootstrap_index in range(n_bootstrap):
        sampled_seeds = rng.integers(0, seed_count, size=seed_count)
        seed_differences = []
        for seed_index in sampled_seeds:
            method_values = np.asarray(method_regrets[int(seed_index)], dtype=float)
            reference_values = np.asarray(reference_regrets[int(seed_index)], dtype=float)
            seed_units = members[int(seed_index)]
            sampled_units = rng.integers(0, len(seed_units), size=len(seed_units))
            if event_weighted[int(seed_index)]:
                unit_means = [
                    float(
                        np.mean(
                            method_values[seed_units[int(unit)]]
                            - reference_values[seed_units[int(unit)]]
                        )
                    )
                    for unit in sampled_units
                ]
                seed_differences.append(float(np.mean(unit_means)))
            else:
                instance_indices = np.concatenate(
                    [seed_units[int(unit)] for unit in sampled_units]
                )
                seed_differences.append(
                    float(
                        np.mean(
                            method_values[instance_indices]
                            - reference_values[instance_indices]
                        )
                    )
                )
        estimates[bootstrap_index] = float(np.mean(seed_differences))
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(lower), float(upper)


def _pinball(prediction: float, target: float, quantile: float) -> float:
    error = target - prediction
    return max(quantile * error, (quantile - 1.0) * error)


def _record_prediction_kind(record: PredictionRecord) -> str:
    """Resolve an explicit record kind while retaining historical records."""

    kind = getattr(record, "prediction_kind", None)
    if kind is None or kind in {"quantile", "quantiles"}:
        return "quantile"
    if kind == "binary_probability":
        return kind
    raise ValueError(f"Unknown prediction_kind: {kind!r}")


def _configured_prediction_kind(predictor_config: Mapping[str, Any]) -> str:
    kind = predictor_config.get("prediction_kind", "quantile")
    if kind in {None, "quantile", "quantiles"}:
        return "quantile"
    if kind == "binary_probability":
        return kind
    raise ValueError(f"Unknown predictor prediction_kind: {kind!r}")


def _prediction_metric(kind: str) -> str:
    if kind == "binary_probability":
        return "brier_loss"
    if kind == "quantile":
        return "mean_pinball_loss"
    raise ValueError(f"Unknown prediction kind: {kind!r}")


def _instance_prediction_losses(
    instances: list[Instance],
    records: list[PredictionRecord],
    *,
    expected_kind: str | None = None,
) -> list[float]:
    kinds = {_record_prediction_kind(record) for record in records}
    if len(kinds) > 1:
        raise ValueError("One prediction group cannot mix Brier and pinball records")
    observed_kind = next(iter(kinds), expected_kind or "quantile")
    if expected_kind is not None and observed_kind != expected_kind:
        raise ValueError(
            "Prediction record kind disagrees with predictor configuration: "
            f"expected {expected_kind!r}, found {observed_kind!r}"
        )
    if observed_kind == "binary_probability":
        targets = {
            (instance.instance_id, str(target["sku_id"])): float(
                target["realized_risk_event"]
            )
            for instance in instances
            for target in instance.uncertainty_targets["sku_targets"]
        }
        losses: dict[str, list[float]] = {instance.instance_id: [] for instance in instances}
        seen_targets: set[tuple[str, str]] = set()
        for record in records:
            if not hasattr(record, "probability"):
                raise ValueError(
                    "binary_probability prediction record requires probability"
                )
            probability = getattr(record, "probability")
            if isinstance(probability, bool):
                raise ValueError("binary probability must be numeric")
            probability = float(probability)
            if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                raise ValueError("binary probability must be finite and in [0, 1]")
            key = (record.instance_id, str(record.sku_id))
            if key not in targets:
                raise ValueError(f"Prediction has no matching binary target: {key!r}")
            if key in seen_targets:
                raise ValueError(f"Duplicate binary prediction for {key!r}")
            seen_targets.add(key)
            realized = targets[key]
            if not math.isfinite(realized) or realized not in (0.0, 1.0):
                raise ValueError("realized_risk_event targets must be finite binary values")
            losses[record.instance_id].append((probability - realized) ** 2)
        if seen_targets != set(targets):
            raise ValueError(
                "binary_probability predictions must cover every binary target exactly once"
            )
        output: list[float] = []
        for instance in instances:
            values = losses[instance.instance_id]
            if not values or not all(math.isfinite(value) for value in values):
                raise ValueError(
                    "Held-out Brier loss requires finite predictions for every "
                    f"instance; {instance.instance_id!r} has no complete loss vector"
                )
            output.append(float(np.mean(values)))
        return output

    def target_value(target: Mapping[str, Any]) -> float:
        """Read the task's realized scalar without exposing it to prediction."""

        for name in (
            "realized_demand",
            "realized_return",
            "realized_verified_reviews",
            "realized_risk_event",
        ):
            if name in target:
                return float(target[name])
        raise KeyError(
            "Direct/ordinary prediction loss requires one of realized_demand, "
            "realized_return, realized_verified_reviews, or realized_risk_event"
        )

    targets = {
        (instance.instance_id, str(target["sku_id"])): target_value(target)
        for instance in instances
        for target in instance.uncertainty_targets["sku_targets"]
    }
    losses: dict[str, list[float]] = {instance.instance_id: [] for instance in instances}
    for record in records:
        target = targets[(record.instance_id, record.sku_id)]
        losses[record.instance_id].extend(
            _pinball(float(record.quantiles[name]), target, quantile)
            for name, quantile in (("q10", 0.10), ("q50", 0.50), ("q90", 0.90))
        )
    output: list[float] = []
    for instance in instances:
        values = losses[instance.instance_id]
        if not values or not all(math.isfinite(value) for value in values):
            raise ValueError(
                "Held-out prediction loss requires finite predictions for every "
                f"instance; {instance.instance_id!r} has no complete loss vector"
            )
        output.append(float(np.mean(values)))
    return output


def _summary(values: list[float]) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    sd = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    return mean, sd, float(sd / math.sqrt(len(array)))


def _ranking_bootstrap_ci(
    prediction_losses: dict[str, list[list[float]]],
    regrets: dict[str, list[list[float]]],
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float] | None:
    methods = sorted(prediction_losses)
    if len(methods) < MIN_RANKING_CI_ITEMS or not prediction_losses[methods[0]]:
        return None
    rng = np.random.default_rng(seed)
    seed_count = len(prediction_losses[methods[0]])
    estimates: list[float] = []
    for _ in range(n_bootstrap):
        sampled_seeds = rng.integers(0, seed_count, size=seed_count)
        inner_samples = [
            rng.integers(
                0,
                len(prediction_losses[methods[0]][int(seed_index)]),
                size=len(prediction_losses[methods[0]][int(seed_index)]),
            )
            for seed_index in sampled_seeds
        ]
        prediction_means: list[float] = []
        regret_means: list[float] = []
        for method in methods:
            sampled_prediction: list[float] = []
            sampled_regret: list[float] = []
            for seed_index, instance_indices in zip(sampled_seeds, inner_samples):
                prediction_values = np.asarray(prediction_losses[method][int(seed_index)])
                regret_values = np.asarray(regrets[method][int(seed_index)])
                sampled_prediction.extend(prediction_values[instance_indices].tolist())
                sampled_regret.extend(regret_values[instance_indices].tolist())
            prediction_means.append(float(np.mean(sampled_prediction)))
            regret_means.append(float(np.mean(sampled_regret)))
        tau = kendall_tau(prediction_means, regret_means)
        if tau is not None:
            estimates.append(tau)
    if not estimates:
        return None
    lower, upper = np.quantile(np.asarray(estimates), [0.025, 0.975])
    return float(lower), float(upper)


def _load_extractor_config(
    experiment_path: Path, entry: str | dict[str, Any]
) -> dict[str, Any]:
    if isinstance(entry, dict):
        return copy.deepcopy(entry)
    return load_config(resolve_relative_path(experiment_path, entry))


def _extractor_configs(
    experiment_path: Path,
    experiment: dict[str, Any],
    reference_extractor: str,
) -> tuple[list[dict[str, Any]], str]:
    pairing_manifest_entry = experiment.get("prompt_pairing_manifest")
    if pairing_manifest_entry is not None:
        manifest_path = resolve_relative_path(experiment_path, pairing_manifest_entry)
        manifest = load_prompt_pairing_manifest(manifest_path)
        task = experiment.get("prompt_pairing_task")
        if not isinstance(task, str) or not task.strip():
            raise ValueError(
                "prompt_pairing_task is required when prompt_pairing_manifest is set"
            )
        candidates = manifest_candidates(manifest)

        # A pairing manifest describes the six semantic treatment rows.  It
        # does not replace the structured reference (or a registered
        # conventional arm) that the report uses for paired deltas.  New
        # pairing experiments list those arms in ``extractors``; the legacy
        # ``extractor`` field remains a compact way to name the structured
        # reference.  De-duplicate by extractor id so a config carrying both
        # fields cannot silently score the reference twice.
        raw_reference_entries: list[str | dict[str, Any]] = []
        if experiment.get("extractor") is not None:
            raw_reference_entries.append(experiment["extractor"])
        raw_extra_entries = experiment.get("extractors", [])
        if raw_extra_entries is None:
            raw_extra_entries = []
        if not isinstance(raw_extra_entries, list):
            raise ValueError("experiment.extractors must be a list when present")
        raw_reference_entries.extend(raw_extra_entries)
        reference_configs: list[dict[str, Any]] = []
        seen_reference_ids: set[str] = set()
        for entry in raw_reference_entries:
            config = _load_extractor_config(experiment_path, entry)
            extractor_id = str(config["extractor_id"])
            if extractor_id in seen_reference_ids:
                continue
            seen_reference_ids.add(extractor_id)
            reference_configs.append(config)
        reference_id = str(reference_extractor)
        if reference_id not in seen_reference_ids:
            reference_path = Path(reference_extractor)
            if reference_path.suffix:
                config = _load_extractor_config(experiment_path, reference_extractor)
                reference_id = str(config["extractor_id"])
                if reference_id not in seen_reference_ids:
                    reference_configs.insert(0, config)
                    seen_reference_ids.add(reference_id)
            elif reference_id == "structured_only" and not reference_configs:
                reference_configs.append(
                    {
                        "extractor": "structured_only",
                        "extractor_id": "structured_only",
                        "schema_version": "demandshift_inventory_v1",
                    }
                )
                seen_reference_ids.add(reference_id)
            else:
                raise ValueError(
                    f"Prompt pairing experiment does not include reference extractor "
                    f"{reference_id!r}; list it in extractor(s)"
                )
        configs_by_mode: dict[str, dict[str, Any]] = {}
        for mode in ("prediction_only", "decision_aware"):
            config_path = manifest_task_config_path(
                manifest_path, manifest, task, mode
            )
            configs_by_mode[mode] = load_config(config_path)
        expanded: list[dict[str, Any]] = []
        for candidate in candidates:
            mode = str(candidate["prompt_mode"])
            config = copy.deepcopy(configs_by_mode[mode])
            base_id = str(config["extractor_id"])
            candidate_index = int(candidate["candidate_index"])
            config["extractor_id"] = (
                f"{base_id}__pair_{candidate_index + 1}_{mode}"
            )
            config["prompt_version"] = str(candidate["prompt_version"])
            config["prompt_mode"] = mode
            config["pairing_manifest_version"] = str(
                manifest["manifest_version"]
            )
            config["pairing_candidate_index"] = candidate_index
            config["pairing_candidate_budget"] = len(candidates)
            config["pairing_prompt_mode"] = mode
            config["prompt_pairing_task"] = task
            config["pairing_manifest_path"] = str(manifest_path)
            config["pairing_manifest_digest"] = candidate_manifest_digest(manifest)
            expanded.append(config)
        return reference_configs + expanded, reference_id
    entries = experiment.get("extractors")
    if entries is None:
        entries = [experiment["extractor"]]
    configs = [_load_extractor_config(experiment_path, entry) for entry in entries]
    by_id = {str(config["extractor_id"]): config for config in configs}
    reference_id = reference_extractor
    if reference_extractor not in by_id:
        candidate = Path(reference_extractor)
        if candidate.suffix:
            reference_config = _load_extractor_config(experiment_path, reference_extractor)
        else:
            first_entry = entries[0]
            if not isinstance(first_entry, str):
                if reference_extractor != "structured_only":
                    raise ValueError(
                        "A reference extractor path is required when extractors are embedded configs"
                    )
                reference_config = {
                    "extractor": "structured_only",
                    "extractor_id": "structured_only",
                    "schema_version": "demandshift_inventory_v1",
                }
            else:
                extractor_dir = resolve_relative_path(experiment_path, first_entry).parent
                reference_config = load_config(extractor_dir / f"{reference_extractor}.yaml")
        configs.append(reference_config)
        reference_id = str(reference_config["extractor_id"])
        by_id[reference_id] = reference_config
    return configs, reference_id


def _config_key(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


_BINARY_SELECTION_METADATA = {
    "candidate_id",
    "candidate_signature",
    "prediction_kind",
    "prediction_metric",
    "model_family",
}


def _fitting_candidate_parameters(
    value: Any, *, prediction_kind: str
) -> dict[str, Any]:
    """Return only parameters that are sent to the fitting API.

    ``SelectionResult`` retains binary candidate identity and contract fields
    beside the effective tuning dimensions.  Candidate inventories retain the
    latter under ``hyperparameters``.  Canonicalization removes only the
    registered binary metadata fields after validating their values; arbitrary
    keys remain part of the fitting key and therefore cannot silently become a
    second tuning axis.
    """

    raw = _candidate_hyperparameters(value)
    if prediction_kind != "binary_probability":
        return raw
    expected = {
        "prediction_kind": "binary_probability",
        "prediction_metric": "brier_loss",
        "model_family": "numpy_binary_probability_v1",
    }
    sources: list[Mapping[str, Any]] = []
    if isinstance(value, Mapping):
        sources.append(value)
        nested = value.get("hyperparameters")
        if isinstance(nested, Mapping):
            sources.append(nested)
    for source in sources:
        for name, expected_value in expected.items():
            if name in source and source[name] != expected_value:
                raise ValueError(
                    f"Binary candidate metadata {name!r} disagrees with the "
                    f"configured prediction contract"
                )
    return {
        key: item
        for key, item in raw.items()
        if key not in _BINARY_SELECTION_METADATA
    }


def _fitting_candidate_key(value: Any, *, prediction_kind: str) -> str:
    return _config_key(
        _fitting_candidate_parameters(value, prediction_kind=prediction_kind)
    )


def _extractor_identity(config: dict[str, Any]) -> dict[str, Any]:
    """Return the configuration identity of one extractor arm.

    The identity is every configured option except the arm's own
    ``extractor_id`` and, for a ``shuffled_text`` wrapper, the nested wrapped
    configuration recorded separately. Two arms share an identity when they run
    the same extractor type with the same model, prompt version, schema
    version, and decoding options, whatever they are named.
    """

    identity = {
        key: value
        for key, value in config.items()
        if key not in ("extractor_id", "wrapped_extractor")
    }
    return json.loads(json.dumps(identity, sort_keys=True))


def _ordered_instance_digest(ids_by_seed: list[list[str]]) -> str:
    """Hash the ordered instance ids an arm scored, seed by seed.

    Two arms whose per-instance arrays are index-aligned to the same instances
    in the same order produce the same digest, so the gate can reject a paired
    contrast between arrays that were never aligned.
    """

    payload = json.dumps(ids_by_seed, sort_keys=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _arm_provenance(
    extractor_configs: list[dict[str, Any]],
    *,
    seeds: list[int],
    splits: list[str],
    scored_instance_ids: dict[str, dict[str, list[list[str]]]],
) -> dict[str, Any]:
    """Record which extractor configuration produced each reported arm.

    Without this the report names arms but proves nothing about them: a
    shuffled-text control could be any array stored under a shuffled name, and
    a leakage probe could be any array stored under a name that looks like
    one. Each entry states the arm's extractor type and configuration
    identity, the wrapped extractor of any arm whose config names one (a
    ``shuffled_text`` control or an ``entity_date_probe`` leakage probe
    alike), the shuffle seed of a ``shuffled_text`` control specifically, and
    the seeds, per-seed instance counts, and ordered-instance digest actually
    scored on every split.
    """

    provenance: dict[str, Any] = {}
    for config in extractor_configs:
        extractor_id = str(config["extractor_id"])
        extractor_type = str(config["extractor"])
        wrapped = config.get("wrapped_extractor")
        shuffled = extractor_type == SHUFFLED_EXTRACTOR_TYPE
        shuffle_seed = int(config.get("seed", 0)) if shuffled else None
        split_records: dict[str, Any] = {}
        for split in splits:
            ids_by_seed = scored_instance_ids[extractor_id][split]
            split_records[split] = {
                "instance_counts": [len(ids) for ids in ids_by_seed],
                "instance_id_digest": _ordered_instance_digest(ids_by_seed),
                "shuffled_within_split": split if shuffled else None,
                "split_permutation_seed": (
                    split_permutation_seed(shuffle_seed, split)
                    if shuffle_seed is not None
                    else None
                ),
            }
        provenance[extractor_id] = {
            "extractor": extractor_type,
            "extractor_id": extractor_id,
            "identity": _extractor_identity(config),
            "wrapped_extractor": (
                {
                    "extractor": str(wrapped["extractor"]),
                    "extractor_id": str(wrapped["extractor_id"]),
                    "identity": _extractor_identity(wrapped),
                }
                if isinstance(wrapped, dict)
                else None
            ),
            "shuffle_seed": shuffle_seed,
            "seeds": list(seeds),
            "splits": split_records,
        }
    return provenance


def _mode_config(
    configs: list[dict[str, Any]], *, prediction_kind: str = "quantile"
) -> dict[str, Any]:
    counts = Counter(
        _fitting_candidate_key(config, prediction_kind=prediction_kind)
        for config in configs
    )
    key, count = min(counts.items(), key=lambda item: (-item[1], item[0]))
    return {
        "hyperparameters": json.loads(key),
        "count": int(count),
        "total": len(configs),
    }


def _selection_config(
    experiment: dict[str, Any], predictor: dict[str, Any]
) -> dict[str, Any]:
    config = copy.deepcopy(experiment.get("selection", predictor.get("selection", {})))
    config.pop("enabled", None)
    if "refit_on_train_val" in experiment:
        config["refit_on_train_val"] = bool(experiment["refit_on_train_val"])
    else:
        config.setdefault("refit_on_train_val", False)
    return config


def _prompt_pairing_groups(
    extractor_configs: Sequence[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Group manifest-expanded arms by prompt mode in candidate order."""

    grouped: dict[str, list[tuple[int, str]]] = {
        "prediction_only": [],
        "decision_aware": [],
    }
    for config in extractor_configs:
        mode = config.get("pairing_prompt_mode")
        if mode not in grouped:
            continue
        grouped[mode].append(
            (
                int(config.get("pairing_candidate_index", 10**9)),
                str(config["extractor_id"]),
            )
        )
    return {
        mode: [arm_id for _, arm_id in sorted(rows)]
        for mode, rows in grouped.items()
        if rows
    }


def _prompt_pairing_panels(
    *,
    groups: Mapping[str, Sequence[str]],
    extractor_configs: Sequence[Mapping[str, Any]],
    experiment: Mapping[str, Any] | None = None,
    selections: Mapping[str, Sequence[Mapping[str, Any]]],
    criterion_regrets: Mapping[str, Mapping[str, Mapping[str, Sequence[Sequence[float]]]]],
    criterion_prediction_losses: Mapping[
        str, Mapping[str, Mapping[str, Sequence[Sequence[float]]]]
    ],
    scored_event_keys: Mapping[str, Mapping[str, Sequence[Sequence[str] | None]]],
    scored_document_groups: Mapping[str, Mapping[str, Sequence[Sequence[str]]]],
    scored_instance_ids: Mapping[str, Mapping[str, Sequence[Sequence[str]]]] | None = None,
    splits: Sequence[str],
    seeds: Sequence[int],
    bootstrap_samples: int,
    prediction_kind: str = "quantile",
    prediction_metric: str = "mean_pinball_loss",
) -> dict[str, Any]:
    """Summarize separate P/D selections for each three-setting mode panel.

    The validation score chooses among the three settings in one mode. Test
    arrays are read only for those selected settings, so held-out values cannot
    change selection. The pooled panel is retained as an explicit diagnostic,
    while the per-mode panels are a separate prompt-budget analysis.  When an
    experiment mapping is supplied, ``primary_fixed_prompt`` is also emitted:
    it compares the preregistered ``evidence_neutral_v1`` arm in each mode and
    never selects among the three prompt settings.
    """

    config_by_id = {str(config["extractor_id"]): config for config in extractor_configs}
    semantic_arm_ids = {
        arm_id
        for arm_ids in groups.values()
        for arm_id in arm_ids
    }
    output: dict[str, Any] = {
        "prediction_kind": prediction_kind,
        "prediction_metric": prediction_metric,
        "panel_role": "prompt_budget_analysis",
        "selection_scope": "three_setting_per_mode",
        "candidate_budget": 6,
        "settings_per_mode": 3,
        "prompt_candidate_budget": 6,
        "prompt_settings_per_mode": 3,
        "prompt_settings_evaluated_per_seed": 6,
        "semantic_prompt_arm_ids": sorted(semantic_arm_ids),
        "reference_or_conventional_arm_ids": sorted(
            set(config_by_id) - semantic_arm_ids
        ),
        "modes": {},
    }
    selected_by_mode: dict[str, dict[str, list[dict[str, Any]]]] = {}

    def selected_raw_arrays(
        mode: str, criterion: str, split: str
    ) -> tuple[
        list[list[float]],
        list[list[float]],
        list[Sequence[str] | None],
        list[Sequence[str]],
    ]:
        """Return raw selected test arrays and their matched resampling labels.

        Selection is performed independently for every seed.  Reconstructing
        the selected arm's raw arrays here keeps the bootstrap at the same
        document/event unit as the reported Q2/Q3 means; it also avoids
        bootstrapping already aggregated, and potentially differently weighted,
        seed summaries.
        """

        choices = selected_by_mode[mode][criterion]
        regrets: list[list[float]] = []
        prediction_losses: list[list[float]] = []
        event_labels: list[Sequence[str] | None] = []
        document_labels: list[Sequence[str]] = []
        for seed_index, choice in enumerate(choices):
            arm_id = str(choice["arm_id"])
            regrets.append(
                list(criterion_regrets[arm_id][criterion][split][seed_index])
            )
            prediction_losses.append(
                list(criterion_prediction_losses[arm_id][criterion][split][seed_index])
            )
            event_labels.append(scored_event_keys[arm_id][split][seed_index])
            document_labels.append(scored_document_groups[arm_id][split][seed_index])
        return regrets, prediction_losses, event_labels, document_labels

    for mode, arm_ids in groups.items():
        if len(arm_ids) != 3:
            raise ValueError(
                f"Prompt pairing mode {mode!r} must contain exactly three settings; "
                f"found {len(arm_ids)}"
            )
        mode_payload: dict[str, Any] = {
            "candidate_arm_ids": list(arm_ids),
            "candidate_settings": [
                {
                    "arm_id": arm_id,
                    "prompt_mode": mode,
                    "prompt_version": config_by_id[arm_id].get("prompt_version"),
                    "pairing_candidate_index": config_by_id[arm_id].get(
                        "pairing_candidate_index"
                    ),
                }
                for arm_id in arm_ids
            ],
            "selection": {},
            "results": {},
        }
        selected_by_seed: dict[str, list[dict[str, Any]]] = {
            criterion: [] for criterion in ("predictive", "decision")
        }
        for criterion in ("predictive", "decision"):
            for seed_index, _seed in enumerate(seeds):
                choices = [
                    (
                        float(
                            selections[arm_id][seed_index]["selected_scores"][criterion][
                                criterion
                            ]
                        ),
                        position,
                        arm_id,
                    )
                    for position, arm_id in enumerate(arm_ids)
                ]
                validation_score, _, selected_arm = min(choices)
                selection = selections[selected_arm][seed_index]
                selected_by_seed[criterion].append(
                    {
                        "seed": int(_seed),
                        "arm_id": selected_arm,
                        "prompt_mode": mode,
                        "prompt_version": config_by_id[selected_arm].get(
                            "prompt_version"
                        ),
                        "validation_score": validation_score,
                        "predictor_settings": copy.deepcopy(
                            selection["selected_by_criterion"][criterion]
                        ),
                    }
                )
            mode_payload["selection"][criterion] = {
                "selected_per_seed": selected_by_seed[criterion],
                "selection_splits": ["train", "val"],
                "test_called_during_selection": False,
            }
        selected_by_mode[mode] = selected_by_seed
        for split in splits:
            criterion_metrics: dict[str, Any] = {}
            for criterion in ("predictive", "decision"):
                test_regret: list[float] = []
                test_prediction: list[float] = []
                for seed_index, choice in enumerate(selected_by_seed[criterion]):
                    arm_id = choice["arm_id"]
                    regret_values = criterion_regrets[arm_id][criterion][split][
                        seed_index
                    ]
                    prediction_values = criterion_prediction_losses[arm_id][criterion][
                        split
                    ][seed_index]
                    keys = scored_event_keys[arm_id][split][seed_index]
                    test_regret.append(float(event_weighted_mean(regret_values, keys)))
                    test_prediction.append(float(np.mean(prediction_values)))
                criterion_metrics[criterion] = {
                    "q2_prediction_loss": {
                        "metric": prediction_metric,
                        "per_seed": test_prediction,
                        "mean": float(np.mean(test_prediction)),
                    },
                    "q3_decision_regret": {
                        "per_seed": test_regret,
                        "mean": float(np.mean(test_regret)),
                    },
                }
            prediction_regret = criterion_metrics["predictive"]["q3_decision_regret"][
                "per_seed"
            ]
            decision_regret = criterion_metrics["decision"]["q3_decision_regret"][
                "per_seed"
            ]
            prediction_loss = criterion_metrics["predictive"]["q2_prediction_loss"][
                "per_seed"
            ]
            decision_loss = criterion_metrics["decision"]["q2_prediction_loss"][
                "per_seed"
            ]
            _, predictive_losses, predictive_events, predictive_documents = selected_raw_arrays(
                mode, "predictive", split
            )
            _, decision_losses, decision_events, decision_documents = selected_raw_arrays(
                mode, "decision", split
            )
            if predictive_documents != decision_documents:
                raise ValueError(
                    f"Prompt selection panels are not document-aligned for {mode}/{split}"
                )
            criterion_q2_ci = two_level_bootstrap_ci(
                decision_losses,
                predictive_losses,
                unit_labels=decision_documents,
                n_bootstrap=bootstrap_samples,
                seed=6001 + len(output["modes"]) * 100 + splits.index(split),
            )
            predictive_regrets, _, predictive_events, _ = selected_raw_arrays(
                mode, "predictive", split
            )
            decision_regrets, _, decision_events, _ = selected_raw_arrays(
                mode, "decision", split
            )
            if predictive_events != decision_events:
                raise ValueError(
                    f"Prompt selection panels are not event-aligned for {mode}/{split}"
                )
            criterion_q3_ci = two_level_bootstrap_ci(
                decision_regrets,
                predictive_regrets,
                unit_labels=decision_documents,
                event_keys=decision_events,
                n_bootstrap=bootstrap_samples,
                seed=6101 + len(output["modes"]) * 100 + splits.index(split),
            )
            criterion_metrics["paired_contrast"] = {
                "decision_minus_prediction_selected_q2_prediction_loss": {
                    "per_seed": [
                        float(left - right)
                        for left, right in zip(decision_loss, prediction_loss)
                    ],
                    "mean": float(np.mean(np.asarray(decision_loss) - prediction_loss)),
                    "paired_bootstrap_95_ci": (
                        list(criterion_q2_ci) if criterion_q2_ci is not None else None
                    ),
                },
                "decision_minus_prediction_selected_q3_decision_regret": {
                    "per_seed": [
                        float(left - right)
                        for left, right in zip(decision_regret, prediction_regret)
                    ],
                    "mean": float(np.mean(np.asarray(decision_regret) - prediction_regret)),
                    "paired_bootstrap_95_ci": (
                        list(criterion_q3_ci) if criterion_q3_ci is not None else None
                    ),
                },
            }
            mode_payload["results"][split] = criterion_metrics
        output["modes"][mode] = mode_payload

    # The primary semantic treatment contrast is matched by selection
    # criterion: predictive-selected Q2 and decision-selected Q3 are compared
    # across the two prompt modes.  Keep this separate from the within-mode
    # predictive-versus-decision selection diagnostic above.
    for split_index, split in enumerate(splits):
        _, prediction_only_q2, _, prediction_only_documents = selected_raw_arrays(
            "prediction_only", "predictive", split
        )
        _, decision_aware_q2, _, decision_aware_documents = selected_raw_arrays(
            "decision_aware", "predictive", split
        )
        if prediction_only_documents != decision_aware_documents:
            raise ValueError(
                f"Prompt-mode Q2 panels are not document-aligned for {split}"
            )
        q2_ci = two_level_bootstrap_ci(
            decision_aware_q2,
            prediction_only_q2,
            unit_labels=decision_aware_documents,
            n_bootstrap=bootstrap_samples,
            seed=7201 + split_index,
        )
        prediction_only_q3, _, prediction_only_events, prediction_only_documents = (
            selected_raw_arrays("prediction_only", "decision", split)
        )
        decision_aware_q3, _, decision_aware_events, decision_aware_documents = (
            selected_raw_arrays("decision_aware", "decision", split)
        )
        if prediction_only_documents != decision_aware_documents:
            raise ValueError(
                f"Prompt-mode Q3 panels are not document-aligned for {split}"
            )
        if prediction_only_events != decision_aware_events:
            raise ValueError(f"Prompt-mode Q3 panels are not event-aligned for {split}")
        q3_ci = two_level_bootstrap_ci(
            decision_aware_q3,
            prediction_only_q3,
            unit_labels=decision_aware_documents,
            event_keys=decision_aware_events,
            n_bootstrap=bootstrap_samples,
            seed=7301 + split_index,
        )
        prediction_only_q2_means = output["modes"]["prediction_only"]["results"][split][
            "predictive"
        ]["q2_prediction_loss"]["per_seed"]
        decision_aware_q2_means = output["modes"]["decision_aware"]["results"][split][
            "predictive"
        ]["q2_prediction_loss"]["per_seed"]
        prediction_only_q3_means = output["modes"]["prediction_only"]["results"][split][
            "decision"
        ]["q3_decision_regret"]["per_seed"]
        decision_aware_q3_means = output["modes"]["decision_aware"]["results"][split][
            "decision"
        ]["q3_decision_regret"]["per_seed"]
        mode_contrast = {
            "decision_aware_minus_prediction_only_q2_prediction_loss": {
                "per_seed": [
                    float(left - right)
                    for left, right in zip(decision_aware_q2_means, prediction_only_q2_means)
                ],
                "mean": float(
                    np.mean(np.asarray(decision_aware_q2_means) - prediction_only_q2_means)
                ),
                "paired_bootstrap_95_ci": (
                    list(q2_ci) if q2_ci is not None else None
                ),
            },
            "decision_aware_minus_prediction_only_q3_decision_regret": {
                "per_seed": [
                    float(left - right)
                    for left, right in zip(decision_aware_q3_means, prediction_only_q3_means)
                ],
                "mean": float(
                    np.mean(np.asarray(decision_aware_q3_means) - prediction_only_q3_means)
                ),
                "paired_bootstrap_95_ci": (
                    list(q3_ci) if q3_ci is not None else None
                ),
            },
        }
        output.setdefault("paired_mode_contrast", {})[split] = mode_contrast
        for mode in ("prediction_only", "decision_aware"):
            output["modes"][mode]["results"][split]["paired_mode_contrast"] = (
                copy.deepcopy(mode_contrast)
            )
    pooled = [arm_id for ids in groups.values() for arm_id in ids]
    if pooled:
        validated_by_arm = {
            arm_id: len(selections[arm_id][0].get("candidates", []))
            for arm_id in pooled
        }
        pooled_payload: dict[str, Any] = {
            "candidate_arm_ids": pooled,
            "candidate_budget": len(pooled),
            "prompt_candidate_budget": len(pooled),
            "prompt_settings_evaluated_per_seed": len(pooled),
            "selection_splits": ["train", "val"],
            "test_called_during_selection": False,
            "note": "Pooled diagnostics are prompt-budget diagnostics; the fixed evidence_neutral_v1 panel is the primary mode comparison.",
            "predictor_candidate_count_by_arm": validated_by_arm,
            "predictor_validation_configurations_per_seed": int(
                sum(validated_by_arm.values())
            ),
            "validated_configurations_per_seed": int(sum(validated_by_arm.values())),
        }
        for criterion in ("predictive", "decision"):
            pooled_rows = []
            for seed_index, seed in enumerate(seeds):
                choices = [
                    (
                        float(
                            selections[arm_id][seed_index]["selected_scores"][criterion][
                                criterion
                            ]
                        ),
                        position,
                        arm_id,
                    )
                    for position, arm_id in enumerate(pooled)
                ]
                validation_score, _, selected_arm = min(choices)
                pooled_rows.append(
                    {
                        "seed": int(seed),
                        "arm_id": selected_arm,
                        "validation_score": validation_score,
                        "prompt_mode": config_by_id[selected_arm].get(
                            "prompt_mode"
                        ),
                        "prompt_version": config_by_id[selected_arm].get(
                            "prompt_version"
                        ),
                        "predictor_settings": copy.deepcopy(
                            selections[selected_arm][seed_index][
                                "selected_by_criterion"
                            ][criterion]
                        ),
                    }
                )
            pooled_payload[criterion] = {"selected_per_seed": pooled_rows}
        output["pooled_selection"] = pooled_payload
    predictor_counts = {
        arm_id: len(selections[arm_id][0].get("candidates", []))
        for arm_ids in groups.values()
        for arm_id in arm_ids
    }
    output["predictor_candidate_count_by_arm"] = predictor_counts
    output["predictor_validation_configurations_per_seed"] = int(
        sum(predictor_counts.values())
    )
    # This count is deliberately separate from the six prompt settings: an
    # ordinary six-candidate predictor grid is run for each of the six prompt
    # rows, yielding 36 validated predictor configurations per seed.
    output["validated_configurations_per_seed"] = int(sum(predictor_counts.values()))
    if experiment is not None:
        output["primary_fixed_prompt"] = _primary_fixed_prompt_panel(
            groups=groups,
            extractor_configs=extractor_configs,
            experiment=experiment,
            selections=selections,
            criterion_regrets=criterion_regrets,
            criterion_prediction_losses=criterion_prediction_losses,
            scored_event_keys=scored_event_keys,
            scored_document_groups=scored_document_groups,
            scored_instance_ids=scored_instance_ids,
            splits=splits,
            seeds=seeds,
            bootstrap_samples=bootstrap_samples,
            prediction_kind=prediction_kind,
            prediction_metric=prediction_metric,
        )
    return output


def _primary_fixed_prompt_panel(
    *,
    groups: Mapping[str, Sequence[str]],
    extractor_configs: Sequence[Mapping[str, Any]],
    experiment: Mapping[str, Any],
    selections: Mapping[str, Sequence[Mapping[str, Any]]],
    criterion_regrets: Mapping[str, Mapping[str, Mapping[str, Sequence[Sequence[float]]]]],
    criterion_prediction_losses: Mapping[
        str, Mapping[str, Mapping[str, Sequence[Sequence[float]]]]
    ],
    scored_event_keys: Mapping[str, Mapping[str, Sequence[Sequence[str] | None]]],
    scored_document_groups: Mapping[str, Mapping[str, Sequence[Sequence[str]]]],
    scored_instance_ids: Mapping[str, Mapping[str, Sequence[Sequence[str]]]] | None,
    splits: Sequence[str],
    seeds: Sequence[int],
    bootstrap_samples: int,
    prediction_kind: str = "quantile",
    prediction_metric: str = "mean_pinball_loss",
) -> dict[str, Any]:
    """Build the preregistered fixed-prompt semantic comparison.

    The six semantic rows are a prompt-setting search budget.  The primary
    mode contrast fixes the ``evidence_neutral_v1`` row independently in each
    mode and only reuses the predictor candidates already evaluated for that
    arm.  This function deliberately has no path that can select a prompt row
    from test data or substitute another mode when an expected arm is absent.
    """

    required_modes = ("prediction_only", "decision_aware")
    config_by_id = {
        str(config["extractor_id"]): config for config in extractor_configs
    }
    if set(groups) != set(required_modes):
        raise ValueError(
            "Primary fixed-prompt panel requires both prediction_only and "
            f"decision_aware groups; found {sorted(groups)}"
        )
    for mode in required_modes:
        if len(groups[mode]) != 3:
            raise ValueError(
                f"Primary fixed-prompt panel requires three settings for {mode}; "
                f"found {len(groups[mode])}"
            )

    neutral_arm_by_mode: dict[str, str] = {}
    for mode in required_modes:
        neutral_arms = [
            str(arm_id)
            for arm_id in groups[mode]
            if config_by_id.get(str(arm_id), {}).get("prompt_version")
            == "evidence_neutral_v1"
        ]
        if len(neutral_arms) != 1:
            raise ValueError(
                "Primary fixed-prompt panel requires exactly one "
                f"evidence_neutral_v1 arm for {mode}; found {neutral_arms}"
            )
        neutral_arm_by_mode[mode] = neutral_arms[0]
        neutral_config = config_by_id.get(neutral_arm_by_mode[mode])
        if not isinstance(neutral_config, Mapping):
            raise ValueError(
                f"Primary fixed-prompt panel has no extractor config for {mode}"
            )
        configured_mode = neutral_config.get(
            "pairing_prompt_mode", neutral_config.get("prompt_mode")
        )
        if configured_mode != mode:
            raise ValueError(
                f"Primary panel arm {neutral_arm_by_mode[mode]!r} has prompt mode "
                f"{configured_mode!r}, expected {mode!r}"
            )
        if neutral_config.get("prompt_version") != "evidence_neutral_v1":
            raise ValueError(
                f"Primary panel arm {neutral_arm_by_mode[mode]!r} is not the "
                "registered evidence_neutral_v1 setting"
            )

    # A new fair-grid profile declares all conventional arms.  Historical
    # eight-arm semantic configurations have no contract and remain readable;
    # their report explicitly records partial legacy coverage instead of
    # inventing a BGE row.
    arm_contract = experiment.get("arm_contract")
    declared_reference_ids: list[str] = []
    if arm_contract is not None:
        if not isinstance(arm_contract, Mapping):
            raise ValueError("experiment.arm_contract must be an object")
        raw_declared = arm_contract.get("conventional_reference_arms")
        if not isinstance(raw_declared, list) or len(raw_declared) != 3:
            raise ValueError(
                "A full fair-grid arm_contract must declare exactly three "
                "conventional_reference_arms"
            )
        declared_reference_ids = [str(arm_id) for arm_id in raw_declared]
        if len(set(declared_reference_ids)) != 3:
            raise ValueError("arm_contract conventional reference arm ids must be unique")
    semantic_arm_ids = {
        str(arm_id) for mode in required_modes for arm_id in groups[mode]
    }
    if len(semantic_arm_ids) != 6:
        raise ValueError(
            "Primary panel semantic mode groups must contain six distinct arm ids"
        )
    present_reference_ids = sorted(set(config_by_id) - semantic_arm_ids)
    missing_reference_ids = [
        arm_id for arm_id in declared_reference_ids if arm_id not in config_by_id
    ]
    if missing_reference_ids:
        raise ValueError(
            "Full fair-grid primary panel is missing declared reference arms: "
            f"{missing_reference_ids}"
        )
    if any(arm_id in semantic_arm_ids for arm_id in declared_reference_ids):
        raise ValueError(
            "A declared conventional reference arm cannot be a semantic prompt arm"
        )
    full_grid_claim = bool(arm_contract is not None and not missing_reference_ids)
    reference_coverage = {
        "declared_reference_arm_ids": declared_reference_ids,
        "present_reference_arm_ids": present_reference_ids,
        "missing_reference_arm_ids": missing_reference_ids,
        "status": "complete" if full_grid_claim else "partial_legacy_profile",
        "full_grid_claim": full_grid_claim,
    }

    task_name = str(
        experiment.get("prompt_pairing_task", experiment.get("task", ""))
    ).lower()
    # A declared grid contract is authoritative for new opt-in profiles.  The
    # task-name fallback retains the historical three-candidate StockNet
    # interpretation for old reports that have no contract.
    grid_contract = experiment.get("grid_contract")
    declared_candidate_budget: int | None = None
    if isinstance(grid_contract, Mapping) and (
        "candidate_budget_per_fitted_arm" in grid_contract
    ):
        raw_budget = grid_contract["candidate_budget_per_fitted_arm"]
        if isinstance(raw_budget, bool) or not isinstance(raw_budget, int):
            raise ValueError(
                "grid_contract.candidate_budget_per_fitted_arm must be a positive integer"
            )
        if raw_budget <= 0:
            raise ValueError(
                "grid_contract.candidate_budget_per_fitted_arm must be positive"
            )
        declared_candidate_budget = int(raw_budget)
        declared_l2 = grid_contract.get("l2_penalties")
        if declared_l2 is not None:
            if not isinstance(declared_l2, list) or len(declared_l2) != declared_candidate_budget:
                raise ValueError(
                    "grid_contract.l2_penalties must match the declared candidate budget"
                )
    expected_candidate_budget = (
        declared_candidate_budget
        if declared_candidate_budget is not None
        else (3 if "stocknet" in task_name else 6)
    )

    if scored_instance_ids is None:
        raise ValueError(
            "Primary fixed-prompt panel requires scored instance identities for "
            "every evaluated arm"
        )

    evaluated_arm_ids = sorted(semantic_arm_ids | set(present_reference_ids))
    instance_identity: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arm_id in evaluated_arm_ids:
        arm_identity = scored_instance_ids.get(arm_id)
        if not isinstance(arm_identity, Mapping):
            raise ValueError(
                f"Primary panel is missing scored instance identities for {arm_id}"
            )
        instance_identity[arm_id] = {}
        for split in splits:
            ids_by_seed = arm_identity.get(split)
            if not isinstance(ids_by_seed, Sequence) or len(ids_by_seed) != len(seeds):
                raise ValueError(
                    f"Primary panel is missing instance identities for {arm_id}/{split}"
                )
            records: list[dict[str, Any]] = []
            for seed_index, raw_ids in enumerate(ids_by_seed):
                if (
                    not isinstance(raw_ids, Sequence)
                    or isinstance(raw_ids, (str, bytes))
                    or not raw_ids
                    or any(not isinstance(item, str) or not item for item in raw_ids)
                ):
                    raise ValueError(
                        f"Primary panel has invalid ordered instance identities for "
                        f"{arm_id}/{split}/{seed_index}"
                    )
                ordered_ids = list(raw_ids)
                if len(ordered_ids) != len(set(ordered_ids)):
                    raise ValueError(
                        f"Primary panel has duplicate instance identities for "
                        f"{arm_id}/{split}/{seed_index}"
                    )
                digest = "sha256:" + hashlib.sha256(
                    json.dumps(ordered_ids, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                records.append(
                    {
                        "seed": int(seeds[seed_index]),
                        "instance_count": len(ordered_ids),
                        "instance_ids": ordered_ids,
                        "instance_id_digest": digest,
                    }
                )
            instance_identity[arm_id][split] = records

    def _require_identity_match(left_arm: str, right_arm: str, split: str) -> None:
        left = instance_identity[left_arm][split]
        right = instance_identity[right_arm][split]
        for seed_index, (left_record, right_record) in enumerate(zip(left, right)):
            if left_record["instance_ids"] != right_record["instance_ids"]:
                raise ValueError(
                    "Primary panel paired contrast has mismatched ordered instance "
                    f"identities for {left_arm}/{right_arm}/{split}/seed-{seeds[seed_index]}"
                )

    def _candidate_signature(candidate: Any) -> str:
        if not isinstance(candidate, Mapping):
            raise ValueError("Predictor candidate inventory contains a non-object")
        return _fitting_candidate_key(candidate, prediction_kind=prediction_kind)

    def _finite_vector(value: Any, field: str) -> list[float]:
        if not isinstance(value, (list, tuple, np.ndarray)) or len(value) == 0:
            raise ValueError(f"Primary fixed-prompt panel requires non-empty {field}")
        values = [float(item) for item in value]
        if any(not math.isfinite(item) for item in values):
            raise ValueError(f"Primary fixed-prompt panel found non-finite {field}")
        return values

    candidate_grids_by_arm: dict[str, list[list[dict[str, Any]]]] = {}

    def _require_arm_evidence(arm_id: str, *, expected_budget: int | None) -> list[str]:
        rows = selections.get(arm_id)
        if not isinstance(rows, Sequence) or len(rows) != len(seeds):
            raise ValueError(
                f"Primary fixed-prompt panel is missing selection rows for {arm_id}"
            )
        signatures_by_seed: list[list[str]] = []
        for seed_index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"Selection row {arm_id}/{seed_index} is not an object")
            if str(row.get("arm_id", "")) != arm_id:
                raise ValueError(
                    f"Primary panel selection provenance names {row.get('arm_id')!r}, "
                    f"expected {arm_id!r}"
                )
            try:
                row_seed = int(row["seed"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Primary panel selection provenance omits a valid seed for {arm_id}"
                ) from exc
            if row_seed != int(seeds[seed_index]):
                raise ValueError(
                    f"Primary panel selection seed mismatch for {arm_id}: "
                    f"expected {seeds[seed_index]}, found {row_seed}"
                )
            if row.get("selection_splits") != ["train", "val"]:
                raise ValueError(
                    f"Primary panel selection provenance has unexpected splits for {arm_id}"
                )
            candidates = row.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(f"Primary panel has no valid candidates for {arm_id}")
            if expected_budget is not None and len(candidates) != expected_budget:
                raise ValueError(
                    f"Primary panel predictor budget mismatch for {arm_id}: "
                    f"expected {expected_budget}, found {len(candidates)}"
                )
            signatures = [_candidate_signature(candidate) for candidate in candidates]
            if len(signatures) != len(set(signatures)):
                raise ValueError(
                    f"Primary panel has duplicate predictor candidate ids for {arm_id}"
                )
            signatures_by_seed.append(signatures)

            candidate_scores: dict[str, dict[str, float]] = {}
            for candidate, signature in zip(candidates, signatures):
                validation_scores = candidate.get("validation_scores")
                if not isinstance(validation_scores, Mapping):
                    raise ValueError(
                        f"Primary panel candidate {arm_id}/{seed_index}/{signature} "
                        "omits validation scores"
                    )
                checked_scores: dict[str, float] = {}
                for score_criterion in ("predictive", "decision"):
                    raw_score = validation_scores.get(score_criterion)
                    if isinstance(raw_score, bool) or not isinstance(
                        raw_score, (int, float)
                    ):
                        raise ValueError(
                            f"Primary panel candidate {arm_id}/{seed_index}/{signature} "
                            f"has an invalid {score_criterion} validation score"
                        )
                    score = float(raw_score)
                    if not math.isfinite(score):
                        raise ValueError(
                            f"Primary panel candidate {arm_id}/{seed_index}/{signature} "
                            f"has a non-finite {score_criterion} validation score"
                        )
                    checked_scores[score_criterion] = score
                candidate_scores[signature] = checked_scores

            selected_by_criterion = row.get("selected_by_criterion")
            selected_scores = row.get("selected_scores")
            if not isinstance(selected_by_criterion, Mapping) or not isinstance(
                selected_scores, Mapping
            ):
                raise ValueError(
                    f"Primary panel selection row {arm_id}/{seed_index} omits criterion data"
                )
            for criterion in ("predictive", "decision"):
                if not isinstance(selected_by_criterion.get(criterion), Mapping):
                    raise ValueError(
                        f"Primary panel selection row {arm_id}/{seed_index} omits "
                        f"{criterion} predictor settings"
                    )
                score_payload = selected_scores.get(criterion)
                if not isinstance(score_payload, Mapping):
                    raise ValueError(
                        f"Primary panel selection row {arm_id}/{seed_index} omits "
                        f"{criterion} validation scores"
                    )
                selected_score_values: dict[str, float] = {}
                for score_criterion in ("predictive", "decision"):
                    raw_score = score_payload.get(score_criterion)
                    if isinstance(raw_score, bool) or not isinstance(
                        raw_score, (int, float)
                    ):
                        raise ValueError(
                            f"Primary panel selection row {arm_id}/{seed_index} has "
                            f"an invalid {score_criterion} validation score"
                        )
                    score = float(raw_score)
                    if not math.isfinite(score):
                        raise ValueError(
                            f"Primary panel selection row {arm_id}/{seed_index} has "
                            f"a non-finite {score_criterion} validation score"
                        )
                    selected_score_values[score_criterion] = score
                selected_signature = _candidate_signature(
                    {"hyperparameters": selected_by_criterion[criterion]}
                )
                if selected_signature not in signatures:
                    raise ValueError(
                        f"Primary panel selected {criterion} candidate outside the "
                        f"actual grid for {arm_id}/{seed_index}"
                    )
                selected_candidate_scores = candidate_scores[selected_signature]
                for score_criterion in ("predictive", "decision"):
                    if selected_score_values[score_criterion] != selected_candidate_scores[
                        score_criterion
                    ]:
                        raise ValueError(
                            f"Primary panel {criterion} validation scores disagree "
                            f"with candidate inventory for {arm_id}/{seed_index}"
                        )
                criterion_values = [
                    candidate_scores[signature][criterion] for signature in signatures
                ]
                best_index = min(
                    range(len(criterion_values)), key=lambda index: criterion_values[index]
                )
                if selected_signature != signatures[best_index]:
                    raise ValueError(
                        f"Primary panel selected {criterion} candidate is not the "
                        "minimum validation score (first candidate wins ties) for "
                        f"{arm_id}/{seed_index}"
                    )
            candidate_grids_by_arm.setdefault(arm_id, []).append(
                [
                    {
                        "candidate_id": signature,
                        "hyperparameters": copy.deepcopy(
                            candidate.get("hyperparameters", candidate)
                        ),
                        "validation_scores": copy.deepcopy(
                            candidate.get("validation_scores", {})
                        ),
                    }
                    for candidate, signature in zip(candidates, signatures)
                ]
            )
            for split in splits:
                docs_by_seed = scored_document_groups.get(arm_id, {}).get(split)
                events_by_seed = scored_event_keys.get(arm_id, {}).get(split)
                if (
                    not isinstance(docs_by_seed, Sequence)
                    or len(docs_by_seed) != len(seeds)
                    or not isinstance(events_by_seed, Sequence)
                    or len(events_by_seed) != len(seeds)
                ):
                    raise ValueError(
                        f"Primary panel is missing matched units for {arm_id}/{split}"
                    )
                docs = docs_by_seed[seed_index]
                events = events_by_seed[seed_index]
                if not isinstance(docs, Sequence) or isinstance(docs, (str, bytes)) or not docs:
                    raise ValueError(
                        f"Primary panel has no document units for {arm_id}/{split}/{seed_index}"
                    )
                ordered_ids = instance_identity[arm_id][split][seed_index]["instance_ids"]
                if len(ordered_ids) != len(docs):
                    raise ValueError(
                        f"Primary panel ordered instance identities do not align with "
                        f"document groups for {arm_id}/{split}/{seed_index}"
                    )
                if events is not None and (
                    not isinstance(events, Sequence)
                    or isinstance(events, (str, bytes))
                    or len(events) != len(docs)
                ):
                    raise ValueError(
                        f"Primary panel has invalid event units for {arm_id}/{split}/{seed_index}"
                    )
                for criterion in ("predictive", "decision"):
                    regret_rows = criterion_regrets.get(arm_id, {}).get(criterion, {}).get(split)
                    prediction_rows = criterion_prediction_losses.get(arm_id, {}).get(
                        criterion, {}
                    ).get(split)
                    if (
                        not isinstance(regret_rows, Sequence)
                        or len(regret_rows) != len(seeds)
                        or not isinstance(prediction_rows, Sequence)
                        or len(prediction_rows) != len(seeds)
                    ):
                        raise ValueError(
                            f"Primary panel is missing {criterion} metrics for {arm_id}/{split}"
                        )
                    regret_values = _finite_vector(
                        regret_rows[seed_index],
                        f"{arm_id}/{criterion}/{split}/regret/{seed_index}",
                    )
                    prediction_values = _finite_vector(
                        prediction_rows[seed_index],
                        f"{arm_id}/{criterion}/{split}/prediction/{seed_index}",
                    )
                    if len(regret_values) != len(prediction_values) or len(regret_values) != len(docs):
                        raise ValueError(
                            f"Primary panel metric units do not align for "
                            f"{arm_id}/{criterion}/{split}/{seed_index}"
                        )
        first_signatures = signatures_by_seed[0]
        if any(signatures != first_signatures for signatures in signatures_by_seed[1:]):
            raise ValueError(f"Primary panel predictor grid changes across seeds for {arm_id}")
        return first_signatures

    semantic_signatures: list[str] | None = None
    predictor_counts: dict[str, int] = {}
    for mode in required_modes:
        for arm_id in groups[mode]:
            arm_id = str(arm_id)
            signatures = _require_arm_evidence(
                arm_id, expected_budget=expected_candidate_budget
            )
            predictor_counts[arm_id] = len(signatures)
            if semantic_signatures is None:
                semantic_signatures = signatures
            elif signatures != semantic_signatures:
                raise ValueError(
                    "Primary panel semantic arms do not share the same predictor "
                    "candidate family/grid"
                )
    if semantic_signatures is None or len(semantic_signatures) != expected_candidate_budget:
        raise ValueError("Primary panel has no valid semantic predictor grid")

    # Every reference row included in the primary report must have a real
    # selection receipt and the same predictor family/grid.  In a new fair
    # grid this also proves each declared reference (including BGE) is present;
    # a legacy eight-arm profile simply has two rows and remains partial.
    for arm_id in present_reference_ids:
        reference_signatures = _require_arm_evidence(
            arm_id, expected_budget=expected_candidate_budget
        )
        if reference_signatures != semantic_signatures:
            raise ValueError(
                "Primary panel reference arms do not share the semantic "
                "predictor candidate family/grid"
            )

    identity_anchor = neutral_arm_by_mode["prediction_only"]
    for split in splits:
        for arm_id in evaluated_arm_ids:
            if arm_id == identity_anchor:
                continue
            _require_identity_match(identity_anchor, arm_id, split)

    def _selection_rows_for_arm(
        arm_id: str, *, fixed_mode: str | None = None
    ) -> dict[str, Any]:
        config = config_by_id[arm_id]
        configured_mode = config.get(
            "pairing_prompt_mode", config.get("prompt_mode")
        )
        prompt_version = config.get("prompt_version")
        mode_selection: dict[str, Any] = {
            "arm_id": arm_id,
            "prompt_mode": configured_mode,
            "prompt_version": prompt_version,
            "selection_among_prompt_settings": False,
        }
        if fixed_mode is not None and configured_mode != fixed_mode:
            raise ValueError(
                f"Selection receipt for {arm_id} has mode {configured_mode!r}, "
                f"expected {fixed_mode!r}"
            )
        for criterion in ("predictive", "decision"):
            selected_rows: list[dict[str, Any]] = []
            for seed_index, seed in enumerate(seeds):
                row = selections[arm_id][seed_index]
                selected_settings = row["selected_by_criterion"][criterion]
                selected_id = _candidate_signature(
                    {"hyperparameters": selected_settings}
                )
                selection_splits = list(row["selection_splits"])
                selected_rows.append(
                    {
                        "seed": int(row["seed"]),
                        "arm_id": str(row["arm_id"]),
                        "prompt_mode": configured_mode,
                        "prompt_version": prompt_version,
                        "validation_score": float(
                            row["selected_scores"][criterion][criterion]
                        ),
                        "predictor_settings": copy.deepcopy(selected_settings),
                        "predictor_candidate_id": selected_id,
                        "candidate_grid": copy.deepcopy(
                            candidate_grids_by_arm[arm_id][seed_index]
                        ),
                        "selection_receipt": {
                            "arm_id": str(row["arm_id"]),
                            "seed": int(row["seed"]),
                            "primary_criterion": row.get("primary_criterion"),
                            "selected_by_criterion": copy.deepcopy(
                                row["selected_by_criterion"]
                            ),
                            "selected_scores": copy.deepcopy(row["selected_scores"]),
                            "selection_splits": selection_splits,
                            "refit_on_train_val": bool(
                                row.get("refit_on_train_val", False)
                            ),
                        },
                    }
                )
            mode_selection[criterion] = {
                "selected_per_seed": selected_rows,
                "selection_splits": sorted(
                    {
                        split
                        for row in selected_rows
                        for split in row["selection_receipt"]["selection_splits"]
                    }
                ),
                "test_called_during_selection": any(
                    split.startswith("test")
                    for row in selected_rows
                    for split in row["selection_receipt"]["selection_splits"]
                ),
            }
        return mode_selection

    primary_selection: dict[str, Any] = {}
    for mode in required_modes:
        primary_selection[mode] = _selection_rows_for_arm(
            neutral_arm_by_mode[mode], fixed_mode=mode
        )

    def _metric_payload(arm_id: str, criterion: str, split: str) -> dict[str, Any]:
        q2_values: list[float] = []
        q3_values: list[float] = []
        for seed_index in range(len(seeds)):
            regret_values = criterion_regrets[arm_id][criterion][split][seed_index]
            prediction_values = criterion_prediction_losses[arm_id][criterion][split][seed_index]
            events = scored_event_keys[arm_id][split][seed_index]
            q2 = float(np.mean(np.asarray(prediction_values, dtype=float)))
            q3 = float(event_weighted_mean(regret_values, events))
            if not math.isfinite(q2) or not math.isfinite(q3):
                raise ValueError(
                    f"Primary panel produced a non-finite metric for {arm_id}/"
                    f"{criterion}/{split}/{seed_index}"
                )
            q2_values.append(q2)
            q3_values.append(q3)
        return {
            "selected_predictor_settings_per_seed": [
                copy.deepcopy(selections[arm_id][seed_index]["selected_by_criterion"][criterion])
                for seed_index in range(len(seeds))
            ],
            "selected_predictor_candidate_id_per_seed": [
                _candidate_signature(
                    {
                        "hyperparameters": selections[arm_id][seed_index][
                            "selected_by_criterion"
                        ][criterion]
                    }
                )
                for seed_index in range(len(seeds))
            ],
            "q2_prediction_loss": {
                "metric": prediction_metric,
                "per_seed": q2_values,
                "mean": float(np.mean(q2_values)),
            },
            "q3_decision_regret": {
                "per_seed": q3_values,
                "mean": float(np.mean(q3_values)),
            },
        }

    def _reference_contrast(
        semantic_arm_id: str,
        reference_arm_id: str,
        criterion: str,
        split: str,
        seed_offset: int,
    ) -> dict[str, Any]:
        _require_identity_match(semantic_arm_id, reference_arm_id, split)
        semantic_prediction = criterion_prediction_losses[semantic_arm_id][criterion][split]
        reference_prediction = criterion_prediction_losses[reference_arm_id][criterion][split]
        semantic_regret = criterion_regrets[semantic_arm_id][criterion][split]
        reference_regret = criterion_regrets[reference_arm_id][criterion][split]
        semantic_docs = scored_document_groups[semantic_arm_id][split]
        reference_docs = scored_document_groups[reference_arm_id][split]
        if semantic_docs != reference_docs:
            raise ValueError(
                f"Primary panel document groups are not aligned for "
                f"{semantic_arm_id}/{reference_arm_id}/{split}"
            )
        semantic_events = scored_event_keys[semantic_arm_id][split]
        reference_events = scored_event_keys[reference_arm_id][split]
        if semantic_events != reference_events:
            raise ValueError(
                f"Primary panel event keys are not aligned for "
                f"{semantic_arm_id}/{reference_arm_id}/{split}"
            )
        q2_semantic = [float(np.mean(np.asarray(values, dtype=float))) for values in semantic_prediction]
        q2_reference = [float(np.mean(np.asarray(values, dtype=float))) for values in reference_prediction]
        q3_semantic = [
            float(event_weighted_mean(values, semantic_events[index]))
            for index, values in enumerate(semantic_regret)
        ]
        q3_reference = [
            float(event_weighted_mean(values, reference_events[index]))
            for index, values in enumerate(reference_regret)
        ]
        if any(
            not math.isfinite(value)
            for value in q2_semantic + q2_reference + q3_semantic + q3_reference
        ):
            raise ValueError(
                f"Primary panel reference contrast has non-finite metrics for "
                f"{semantic_arm_id}/{reference_arm_id}/{split}/{criterion}"
            )
        q2_ci = two_level_bootstrap_ci(
            semantic_prediction,
            reference_prediction,
            unit_labels=semantic_docs,
            n_bootstrap=bootstrap_samples,
            seed=seed_offset,
        )
        q3_ci = two_level_bootstrap_ci(
            semantic_regret,
            reference_regret,
            unit_labels=semantic_docs,
            event_keys=semantic_events,
            n_bootstrap=bootstrap_samples,
            seed=seed_offset + 1,
        )
        semantic_ids = [
            _candidate_signature(
                {"hyperparameters": selections[semantic_arm_id][index]["selected_by_criterion"][criterion]}
            )
            for index in range(len(seeds))
        ]
        reference_ids = [
            _candidate_signature(
                {"hyperparameters": selections[reference_arm_id][index]["selected_by_criterion"][criterion]}
            )
            for index in range(len(seeds))
        ]
        return {
            "semantic_arm_id": semantic_arm_id,
            "reference_arm_id": reference_arm_id,
            "criterion": criterion,
            "semantic_selected_predictor_candidate_id_per_seed": semantic_ids,
            "reference_selected_predictor_candidate_id_per_seed": reference_ids,
            "semantic_minus_reference_q2_prediction_loss": {
                "per_seed": [
                    float(left - right)
                    for left, right in zip(q2_semantic, q2_reference)
                ],
                "mean": float(np.mean(np.asarray(q2_semantic) - q2_reference)),
                "paired_bootstrap_95_ci": list(q2_ci) if q2_ci is not None else None,
            },
            "semantic_minus_reference_q3_decision_regret": {
                "per_seed": [
                    float(left - right)
                    for left, right in zip(q3_semantic, q3_reference)
                ],
                "mean": float(np.mean(np.asarray(q3_semantic) - q3_reference)),
                "paired_bootstrap_95_ci": list(q3_ci) if q3_ci is not None else None,
            },
        }

    results: dict[str, Any] = {}
    for split_index, split in enumerate(splits):
        split_results: dict[str, Any] = {}
        for mode in required_modes:
            arm_id = neutral_arm_by_mode[mode]
            split_results[mode] = {
                criterion: _metric_payload(arm_id, criterion, split)
                for criterion in ("predictive", "decision")
            }
        prediction_arm = neutral_arm_by_mode["prediction_only"]
        decision_arm = neutral_arm_by_mode["decision_aware"]
        prediction_q2 = criterion_prediction_losses[prediction_arm]["predictive"][split]
        decision_q2 = criterion_prediction_losses[decision_arm]["predictive"][split]
        prediction_q3 = criterion_regrets[prediction_arm]["decision"][split]
        decision_q3 = criterion_regrets[decision_arm]["decision"][split]
        prediction_docs = scored_document_groups[prediction_arm][split]
        decision_docs = scored_document_groups[decision_arm][split]
        if prediction_docs != decision_docs:
            raise ValueError(f"Primary panel Q2 units are not aligned for {split}")
        prediction_events = scored_event_keys[prediction_arm][split]
        decision_events = scored_event_keys[decision_arm][split]
        if prediction_events != decision_events:
            raise ValueError(f"Primary panel Q3 events are not aligned for {split}")
        q2_ci = two_level_bootstrap_ci(
            decision_q2,
            prediction_q2,
            unit_labels=decision_docs,
            n_bootstrap=bootstrap_samples,
            seed=8201 + split_index,
        )
        q3_ci = two_level_bootstrap_ci(
            decision_q3,
            prediction_q3,
            unit_labels=decision_docs,
            event_keys=decision_events,
            n_bootstrap=bootstrap_samples,
            seed=8301 + split_index,
        )
        prediction_q2_means = split_results["prediction_only"]["predictive"][
            "q2_prediction_loss"
        ]["per_seed"]
        decision_q2_means = split_results["decision_aware"]["predictive"][
            "q2_prediction_loss"
        ]["per_seed"]
        prediction_q3_means = split_results["prediction_only"]["decision"][
            "q3_decision_regret"
        ]["per_seed"]
        decision_q3_means = split_results["decision_aware"]["decision"][
            "q3_decision_regret"
        ]["per_seed"]
        split_results["paired_mode_contrast"] = {
            "decision_aware_minus_prediction_only_q2_prediction_loss": {
                "per_seed": [
                    float(left - right)
                    for left, right in zip(decision_q2_means, prediction_q2_means)
                ],
                "mean": float(np.mean(np.asarray(decision_q2_means) - prediction_q2_means)),
                "paired_bootstrap_95_ci": list(q2_ci) if q2_ci is not None else None,
            },
            "decision_aware_minus_prediction_only_q3_decision_regret": {
                "per_seed": [
                    float(left - right)
                    for left, right in zip(decision_q3_means, prediction_q3_means)
                ],
                "mean": float(np.mean(np.asarray(decision_q3_means) - prediction_q3_means)),
                "paired_bootstrap_95_ci": list(q3_ci) if q3_ci is not None else None,
            },
        }
        results[split] = split_results

    reference_rows: dict[str, Any] = {}
    reference_contrasts: dict[str, Any] = {}
    for reference_index, reference_arm_id in enumerate(present_reference_ids):
        reference_config = config_by_id[reference_arm_id]
        reference_rows[reference_arm_id] = {
            "arm_id": reference_arm_id,
            "extractor_id": str(reference_config["extractor_id"]),
            "extractor": reference_config.get("extractor"),
            "selection": _selection_rows_for_arm(reference_arm_id),
            "results": {
                split: {
                    criterion: _metric_payload(reference_arm_id, criterion, split)
                    for criterion in ("predictive", "decision")
                }
                for split in splits
            },
        }
        reference_contrasts[reference_arm_id] = {}
        for split_index, split in enumerate(splits):
            reference_contrasts[reference_arm_id][split] = {}
            for mode_index, mode in enumerate(required_modes):
                semantic_arm_id = neutral_arm_by_mode[mode]
                reference_contrasts[reference_arm_id][split][mode] = {
                    criterion: _reference_contrast(
                        semantic_arm_id,
                        reference_arm_id,
                        criterion,
                        split,
                        seed_offset=9001
                        + reference_index * 1000
                        + split_index * 100
                        + mode_index * 10
                        + (1 if criterion == "decision" else 0),
                    )
                    for criterion in ("predictive", "decision")
                }

    return {
        "prediction_kind": prediction_kind,
        "prediction_metric": prediction_metric,
        "panel_version": "evidence_neutral_v1",
        "panel_role": "primary_fixed_prompt_mode_comparison",
        "selection_scope": "fixed_prompt_setting_per_mode",
        "selection_among_prompt_settings": False,
        "prompt_version": "evidence_neutral_v1",
        "candidate_arm_ids": sorted(semantic_arm_ids),
        "mode_arm_ids": dict(neutral_arm_by_mode),
        "mode_settings": {
            mode: {
                "arm_id": neutral_arm_by_mode[mode],
                "prompt_mode": config_by_id[neutral_arm_by_mode[mode]].get(
                    "pairing_prompt_mode",
                    config_by_id[neutral_arm_by_mode[mode]].get("prompt_mode"),
                ),
                "prompt_version": config_by_id[neutral_arm_by_mode[mode]].get(
                    "prompt_version"
                ),
                "pairing_candidate_index": config_by_id[neutral_arm_by_mode[mode]].get(
                    "pairing_candidate_index"
                ),
            }
            for mode in required_modes
        },
        "predictor_candidate_budget": expected_candidate_budget,
        "predictor_candidate_budget_by_arm": predictor_counts,
        "predictor_validation_configurations_per_seed": 2 * expected_candidate_budget,
        "validated_configurations_per_seed": 2 * expected_candidate_budget,
        "reference_coverage": reference_coverage,
        "instance_identity": instance_identity,
        "input_protocol_parity": {
            "status": "unverified",
            "instance_identity_checked": True,
            "text_history_demonstration_parity": "unverified",
            "note": "Matching ordered instance identities do not establish equal text, history, or demonstration exposure.",
        },
        "selection": primary_selection,
        "results": results,
        "reference_rows": reference_rows,
        "reference_contrasts": reference_contrasts,
    }


def _candidate_hyperparameters(value: Any) -> dict[str, Any]:
    """Extract a candidate mapping from a selection API payload."""

    if not isinstance(value, Mapping):
        raise ValueError("Selected direct candidate must be an object")
    for key in ("hyperparameters", "candidate", "selected_candidate"):
        nested = value.get(key)
        if isinstance(nested, Mapping):
            return copy.deepcopy(dict(nested))
    return copy.deepcopy(dict(value))


def _direct_mode_selections(selection_payload: Mapping[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Normalize the direct selector's separate P/D selections by prompt mode.

    The direct predictor owns validation scoring and exposes ``selected_by_mode``.
    The candidate-score fallback is retained for old local receipts while the
    new API is being adopted; it still selects independently within exactly
    three candidates per mode and never substitutes a pooled candidate.
    """

    candidates_raw = selection_payload.get("candidates")
    if not isinstance(candidates_raw, list):
        raise ValueError("Direct selection must retain its candidate validation inventory")
    candidate_rows: dict[str, list[tuple[int, dict[str, Any], Mapping[str, Any]]]] = {
        "prediction_only": [],
        "decision_aware": [],
    }
    for index, raw in enumerate(candidates_raw):
        if not isinstance(raw, Mapping):
            raise ValueError("Direct selection candidate must be an object")
        hyperparameters = _candidate_hyperparameters(raw)
        mode = str(hyperparameters.get("prompt_mode", "")).strip()
        if mode not in candidate_rows:
            raise ValueError(f"Direct candidate has unsupported prompt_mode {mode!r}")
        candidate_rows[mode].append((index, hyperparameters, raw))
    if any(len(rows) != 3 for rows in candidate_rows.values()):
        counts = {mode: len(rows) for mode, rows in candidate_rows.items()}
        raise ValueError(
            "Direct prompt selection requires exactly three settings per mode; "
            f"found {counts}"
        )

    def find_row(mode: str, candidate: Any) -> tuple[int, dict[str, Any], Mapping[str, Any]]:
        hyperparameters = _candidate_hyperparameters(candidate)
        key = _config_key(hyperparameters)
        for row in candidate_rows[mode]:
            if _config_key(row[1]) == key:
                return row
        raise ValueError(
            f"Direct selected_by_mode candidate {key} is not in the {mode} validation inventory"
        )

    selected_by_mode = selection_payload.get("selected_by_mode")
    output: dict[str, dict[str, dict[str, Any]]] = {}
    for mode, rows in candidate_rows.items():
        output[mode] = {}
        for criterion in ("predictive", "decision"):
            selected_value: Any = None
            selected_score: Any = None
            if isinstance(selected_by_mode, Mapping):
                mode_entry = selected_by_mode.get(mode)
                if isinstance(mode_entry, Mapping):
                    by_criterion = mode_entry.get("selected_by_criterion")
                    if isinstance(by_criterion, Mapping):
                        selected_value = by_criterion.get(criterion)
                    if selected_value is None:
                        selected_value = mode_entry.get(criterion)
                    scores = mode_entry.get("selected_scores")
                    if isinstance(scores, Mapping):
                        selected_score = scores.get(criterion)
                # Also accept the criterion-first spelling while preserving
                # the same strict within-mode membership check.
                criterion_entry = selected_by_mode.get(criterion)
                if selected_value is None and isinstance(criterion_entry, Mapping):
                    selected_value = criterion_entry.get(mode)
            if selected_value is not None:
                row = find_row(mode, selected_value)
            else:
                finite: list[tuple[float, int, dict[str, Any], Mapping[str, Any]]] = []
                for index, hyperparameters, raw in rows:
                    scores = raw.get("validation_scores")
                    if not isinstance(scores, Mapping):
                        continue
                    value = scores.get(criterion)
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        continue
                    if math.isfinite(float(value)):
                        finite.append((float(value), index, hyperparameters, raw))
                if not finite:
                    raise ValueError(
                        f"Direct {mode} panel has no finite {criterion} validation candidate"
                    )
                _, _, hyperparameters, raw = min(finite, key=lambda item: (item[0], item[1]))
                row = (next(index for index, candidate, _ in rows if candidate == hyperparameters), hyperparameters, raw)
            if selected_score is None:
                scores = row[2].get("validation_scores")
                selected_score = scores.get(criterion) if isinstance(scores, Mapping) else None
            if isinstance(selected_score, bool) or not isinstance(selected_score, (int, float)):
                raise ValueError(
                    f"Direct {mode} panel has no finite selected {criterion} validation score"
                )
            if not math.isfinite(float(selected_score)):
                raise ValueError(
                    f"Direct {mode} panel has non-finite selected {criterion} validation score"
                )
            output[mode][criterion] = {
                "candidate": copy.deepcopy(row[1]),
                "candidate_key": _config_key(row[1]),
                "candidate_index": int(row[0]),
                "validation_score": float(selected_score),
            }
    return output


def _direct_selected_candidate_keys(
    mode_selections: Mapping[str, Mapping[str, Mapping[str, Any]]]
) -> set[str]:
    """Return the deduplicated union of direct mode/P/D test candidates."""

    keys: set[str] = set()
    for mode in ("prediction_only", "decision_aware"):
        for criterion in ("predictive", "decision"):
            row = mode_selections.get(mode, {}).get(criterion)
            if not isinstance(row, Mapping) or not isinstance(row.get("candidate_key"), str):
                raise ValueError(f"Missing direct selected candidate for {mode}/{criterion}")
            keys.add(str(row["candidate_key"]))
    return keys


def _direct_prompt_panels(
    *,
    mode_selections: Sequence[Mapping[str, Mapping[str, Mapping[str, Any]]]],
    mode_regrets: Mapping[str, Mapping[str, Mapping[str, Sequence[Sequence[float]]]]],
    mode_prediction_losses: Mapping[
        str, Mapping[str, Mapping[str, Sequence[Sequence[float]]]]
    ],
    scored_event_keys: Mapping[str, Sequence[Sequence[str] | None]],
    scored_document_groups: Mapping[str, Sequence[Sequence[str]]],
    splits: Sequence[str],
    seeds: Sequence[int],
    bootstrap_samples: int,
    prediction_kind: str = "quantile",
    prediction_metric: str = "mean_pinball_loss",
) -> dict[str, Any]:
    """Report direct P/D panels and paired mode contrasts without imputation."""

    output: dict[str, Any] = {
        "prediction_kind": prediction_kind,
        "prediction_metric": prediction_metric,
        "candidate_budget": 6,
        "settings_per_mode": 3,
        "prompt_candidate_budget": 6,
        "prompt_settings_per_mode": 3,
        "prompt_settings_evaluated_per_seed": 6,
        "predictor_candidate_budget": None,
        "predictor_validation_configurations_per_seed": 0,
        "modes": {},
    }
    for mode in ("prediction_only", "decision_aware"):
        payload: dict[str, Any] = {
            "selection": {criterion: [] for criterion in ("predictive", "decision")},
            "results": {},
        }
        for criterion in ("predictive", "decision"):
            payload["selection"][criterion] = [
                {
                    "seed": int(seed),
                    **copy.deepcopy(dict(mode_selection[mode][criterion])),
                }
                for seed, mode_selection in zip(seeds, mode_selections)
            ]
        output["modes"][mode] = payload
    for split_index, split in enumerate(splits):
        results_by_mode: dict[str, dict[str, Any]] = {}
        for mode in ("prediction_only", "decision_aware"):
            mode_results: dict[str, Any] = {}
            for criterion in ("predictive", "decision"):
                losses = mode_prediction_losses[mode][criterion][split]
                regrets = mode_regrets[mode][criterion][split]
                if len(losses) != len(seeds) or len(regrets) != len(seeds):
                    raise ValueError(f"Incomplete direct {mode}/{criterion}/{split} panel")
                q2_per_seed: list[float] = []
                q3_per_seed: list[float] = []
                for index, (loss_values, regret_values) in enumerate(zip(losses, regrets)):
                    if not loss_values or not regret_values:
                        raise ValueError(
                            f"Missing direct {mode}/{criterion}/{split} evidence for seed index {index}"
                        )
                    q2 = float(np.mean(loss_values))
                    q3 = float(
                        event_weighted_mean(
                            regret_values, scored_event_keys[split][index]
                        )
                    )
                    if not math.isfinite(q2) or not math.isfinite(q3):
                        raise ValueError(
                            f"Non-finite direct {mode}/{criterion}/{split} panel"
                        )
                    q2_per_seed.append(q2)
                    q3_per_seed.append(q3)
                mode_results[criterion] = {
                    "q2_prediction_loss": {
                        "metric": prediction_metric,
                        "per_seed": q2_per_seed,
                        "mean": float(np.mean(q2_per_seed)),
                    },
                    "q3_decision_regret": {
                        "per_seed": q3_per_seed,
                        "mean": float(np.mean(q3_per_seed)),
                    },
                }
            results_by_mode[mode] = mode_results

        left_loss = results_by_mode["decision_aware"]["predictive"][
            "q2_prediction_loss"
        ]["per_seed"]
        right_loss = results_by_mode["prediction_only"]["predictive"][
            "q2_prediction_loss"
        ]["per_seed"]
        left_regret = results_by_mode["decision_aware"]["decision"][
            "q3_decision_regret"
        ]["per_seed"]
        right_regret = results_by_mode["prediction_only"]["decision"][
            "q3_decision_regret"
        ]["per_seed"]
        loss_diff = [float(left - right) for left, right in zip(left_loss, right_loss)]
        regret_diff = [float(left - right) for left, right in zip(left_regret, right_regret)]
        prediction_ci = two_level_bootstrap_ci(
            mode_prediction_losses["decision_aware"]["predictive"][split],
            mode_prediction_losses["prediction_only"]["predictive"][split],
            unit_labels=scored_document_groups[split],
            n_bootstrap=bootstrap_samples,
            seed=7001 + split_index,
        )
        regret_ci = two_level_bootstrap_ci(
            mode_regrets["decision_aware"]["decision"][split],
            mode_regrets["prediction_only"]["decision"][split],
            unit_labels=scored_document_groups[split],
            event_keys=scored_event_keys[split],
            n_bootstrap=bootstrap_samples,
            seed=7101 + split_index,
        )
        contrast = {
            "decision_aware_minus_prediction_only_q2_prediction_loss": {
                "per_seed": loss_diff,
                "mean": float(np.mean(loss_diff)),
                "paired_bootstrap_95_ci": list(prediction_ci)
                if prediction_ci is not None
                else None,
            },
            "decision_aware_minus_prediction_only_q3_decision_regret": {
                "per_seed": regret_diff,
                "mean": float(np.mean(regret_diff)),
                "paired_bootstrap_95_ci": list(regret_ci)
                if regret_ci is not None
                else None,
            },
        }
        output.setdefault("paired_mode_contrast", {})[split] = contrast
        for mode in ("prediction_only", "decision_aware"):
            output["modes"][mode]["results"][split] = {
                **results_by_mode[mode],
                # Keep the paired contrast next to each per-mode panel so a
                # mode-specific table can be rendered without reaching into
                # a second top-level object.
                "paired_mode_contrast": copy.deepcopy(contrast),
            }
    # Direct arms validate six prompt/settings candidates.  They do not fit a
    # semantic predictor, so this count must not be presented as a predictor
    # grid budget.
    output["validated_configurations_per_seed"] = 6
    return output


def _masked_event_keys(
    per_seed_keys: Sequence[Sequence[str] | None],
    per_seed_masks: Sequence[Sequence[bool]],
) -> list[list[str] | None]:
    """Apply subgroup masks while preserving ``None`` for uncoupled cells."""

    if len(per_seed_keys) != len(per_seed_masks):
        raise ValueError("Subgroup masks and event keys must cover the same seeds")
    selected: list[list[str] | None] = []
    for keys, mask in zip(per_seed_keys, per_seed_masks):
        if keys is None:
            selected.append(None)
            continue
        if len(keys) != len(mask):
            raise ValueError("A subgroup mask must align with decision event keys")
        selected.append([key for key, keep in zip(keys, mask) if keep])
    return selected


def _subgroup_results(
    *,
    specs: Sequence[SubgroupSpec],
    masks: Mapping[str, Mapping[str, Sequence[Sequence[bool]]]],
    thresholds: Mapping[str, Sequence[float]],
    regrets: Mapping[str, Mapping[str, Sequence[Sequence[float]]]],
    document_groups: Mapping[str, Mapping[str, Sequence[Sequence[str]]]],
    event_keys: Mapping[
        str, Mapping[str, Sequence[Sequence[str] | None]]
    ],
    splits: Sequence[str],
    reference_id: str,
    bootstrap_samples: int,
) -> dict[str, Any]:
    """Return each arm's regret restricted to every declared subgroup.

    The mask is the same instances for every arm, so a contrast inside a
    subgroup compares arms on shared ground.  Membership is recorded alongside
    the numbers because a subgroup that holds a handful of instances explains a
    wide interval better than the interval does.
    """

    results: dict[str, Any] = {}
    for spec in specs:
        per_split: dict[str, Any] = {}
        for split_index, split in enumerate(splits):
            split_masks = masks[spec.name][split]
            reference_selected = masked_by_seed(regrets[reference_id][split], split_masks)
            reference_events = _masked_event_keys(
                event_keys[reference_id][split], split_masks
            )
            arms: dict[str, Any] = {}
            for arm_id in sorted(regrets):
                selected = masked_by_seed(regrets[arm_id][split], split_masks)
                if not any(selected):
                    continue
                selected_events = _masked_event_keys(
                    event_keys[arm_id][split], split_masks
                )
                arm_per_seed = [
                    event_weighted_mean(v, keys)
                    for v, keys in zip(selected, selected_events)
                    if v
                ]
                ref_per_seed = [
                    event_weighted_mean(v, keys)
                    for v, keys, keep in zip(
                        reference_selected, reference_events, selected
                    )
                    if keep
                ]
                paired = [a - r for a, r in zip(arm_per_seed, ref_per_seed)]
                ci = two_level_bootstrap_ci(
                    selected,
                    reference_selected,
                    unit_labels=masked_by_seed(
                        document_groups[arm_id][split], split_masks
                    ),
                    event_keys=selected_events,
                    n_bootstrap=bootstrap_samples,
                    seed=6067 + split_index,
                )
                arms[arm_id] = {
                    "mean_regret": _mean_of_seed_means(selected, selected_events),
                    "paired_mean_difference": float(np.mean(paired)) if paired else float("nan"),
                    "paired_per_seed_differences": paired,
                    "paired_bootstrap_95_ci": list(ci) if ci is not None else None,
                }
            per_split[split] = {**counts(split_masks), "arms": arms}
        results[spec.name] = {
            "covariate": spec.covariate,
            "aggregate": spec.aggregate,
            "rule": spec.rule,
            "quantile": spec.quantile,
            "description": spec.describe(),
            "train_thresholds_by_seed": [float(value) for value in thresholds[spec.name]],
            "splits": per_split,
        }
    return results


def run_multiseed(
    config_path: str | Path,
    *,
    seeds: int = 10,
    reference_extractor: str = "structured_only",
    bootstrap_samples: int = 1000,
    output_dir: str | Path | None = None,
    extraction_cache_mode: str | None = None,
    extraction_cache_dir: str | Path | None = None,
    seed_start: int | None = None,
    evaluation_evidence_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Run all configured extractors and write JSON plus Markdown reports."""

    if seeds <= 0:
        raise ValueError("seeds must be positive")
    experiment_path = Path(config_path)
    experiment = load_config(experiment_path)
    predictor_config = load_config(
        resolve_relative_path(experiment_path, experiment["predictor"])
    )
    target_dir = (
        Path(output_dir) if output_dir is not None else Path(experiment["artifact_dir"])
    )
    direct_mode = is_direct_predictor_config(predictor_config)
    if direct_mode:
        runtime_protocol = experiment.get("runtime_protocol")
        if isinstance(runtime_protocol, dict) and runtime_protocol.get(
            "requests_allowed"
        ) is False:
            raise DirectRuntimeBlocked(
                "Direct experiment runtime_protocol.requests_allowed=false; "
                "staged direct requests remain blocked"
            )
    if direct_mode:
        # Keep the report's arm/provenance topology while making the direct
        # predictor the sole arm.  No extractor config is loaded or built.
        direct_arm_id = str(predictor_config["predictor_id"])
        direct_arm_config = copy.deepcopy(predictor_config)
        direct_arm_config.update(
            {"extractor": "direct_llm", "extractor_id": direct_arm_id}
        )
        extractor_configs = [direct_arm_config]
        reference_id = direct_arm_id
    else:
        extractor_configs, reference_id = _extractor_configs(
            experiment_path, experiment, reference_extractor
        )
    ensure_semantic_provider_requests_allowed(
        {"experiment": experiment}, extractor_configs=extractor_configs
    )
    prompt_pairing_groups = _prompt_pairing_groups(extractor_configs)
    prompt_pairing_mode = bool(prompt_pairing_groups)
    cache_mode = resolve_cache_mode(extraction_cache_mode, extractor_configs)
    evidence_writer = (
        EvaluationEvidenceWriter(
            evaluation_evidence_dir,
            source_paths=(Path(__file__), Path(__file__).with_name("evaluation_evidence.py")),
            run_binding={
                "extraction_cache_mode": cache_mode,
                "extraction_cache_dir": str(extraction_cache_dir) if extraction_cache_dir is not None else None,
                "bootstrap_samples": int(bootstrap_samples),
                "seed_start": int(experiment.get("seed", 0) if seed_start is None else seed_start),
                "output_dir": str(target_dir),
                "report_paths": [
                    str(target_dir / "multiseed_report.json"),
                    str(target_dir / "multiseed_report.md"),
                ],
            },
        )
        if evaluation_evidence_dir is not None
        else None
    )
    cache_store = open_extraction_cache(cache_mode, extraction_cache_dir)
    base_bundle = {
        "experiment": experiment,
        "dataset": load_config(resolve_relative_path(experiment_path, experiment["dataset"])),
        "predictor": predictor_config,
        "optimizer": load_config(resolve_relative_path(experiment_path, experiment["optimizer"])),
        "config_path": experiment_path,
    }
    configured_prediction_kind = _configured_prediction_kind(predictor_config)
    configured_prediction_metric = _prediction_metric(configured_prediction_kind)
    splits = list(experiment["evaluation_splits"])
    if direct_mode:
        splits = validate_direct_evaluation_splits(splits)
    arm_ids = [str(config["extractor_id"]) for config in extractor_configs]
    regrets: dict[str, dict[str, list[list[float]]]] = {
        str(config["extractor_id"]): {split: [] for split in splits}
        for config in extractor_configs
    }
    prediction_losses: dict[str, dict[str, list[list[float]]]] = copy.deepcopy(regrets)
    criterion_regrets = {
        arm_id: {
            criterion: {split: [] for split in splits}
            for criterion in ("predictive", "decision")
        }
        for arm_id in arm_ids
    }
    criterion_prediction_losses = copy.deepcopy(criterion_regrets)
    selections: dict[str, list[dict[str, Any]]] = {arm_id: [] for arm_id in arm_ids}
    direct_mode_selections: dict[str, list[dict[str, dict[str, dict[str, Any]]]]] = {
        arm_id: [] for arm_id in arm_ids
    }
    direct_mode_regrets: dict[
        str, dict[str, dict[str, dict[str, list[list[float]]]]]
    ] = {
        arm_id: {
            mode: {
                criterion: {split: [] for split in splits}
                for criterion in ("predictive", "decision")
            }
            for mode in ("prediction_only", "decision_aware")
        }
        for arm_id in arm_ids
    }
    direct_mode_prediction_losses = copy.deepcopy(direct_mode_regrets)
    grid_evaluations: dict[str, list[dict[str, Any]]] = {
        arm_id: [] for arm_id in arm_ids
    }
    scored_instance_ids: dict[str, dict[str, list[list[str]]]] = {
        arm_id: {split: [] for split in splits} for arm_id in arm_ids
    }
    scored_document_groups: dict[str, dict[str, list[list[str]]]] = {
        arm_id: {split: [] for split in splits} for arm_id in arm_ids
    }
    scored_event_keys: dict[str, dict[str, list[list[str] | None]]] = {
        arm_id: {split: [] for split in splits} for arm_id in arm_ids
    }
    subgroup_specs: list[SubgroupSpec] = parse_subgroups(experiment)
    subgroup_masks: dict[str, dict[str, list[list[bool]]]] = {
        spec.name: {split: [] for split in splits} for spec in subgroup_specs
    }
    subgroup_thresholds: dict[str, list[float]] = {spec.name: [] for spec in subgroup_specs}
    first_seed = int(experiment.get("seed", 0) if seed_start is None else seed_start)
    seed_values = list(range(first_seed, first_seed + seeds))
    for seed in seed_values:
        generation_bundle = copy.deepcopy(base_bundle)
        generation_bundle["experiment"]["seed"] = seed
        instances_by_split = generate_instances(
            generation_bundle,
            splits=["train", "val", *splits],
        )
        for spec in subgroup_specs:
            threshold = train_threshold(instances_by_split["train"], spec)
            subgroup_thresholds[spec.name].append(threshold)
            for split in splits:
                subgroup_masks[spec.name][split].append(
                    membership(instances_by_split[split], spec, threshold)
                )
        for extractor_config in extractor_configs:
            extractor_id = str(extractor_config["extractor_id"])
            direct_arm = None
            selection_config = _selection_config(experiment, base_bundle["predictor"])
            if direct_mode:
                direct_cache_store = (
                    cache_store if cache_store is not None else CacheStore(mode="off")
                )
                direct_arm = build_direct_predictor(
                    base_bundle["predictor"],
                    cache_store=direct_cache_store,
                    trace_dir=target_dir / "direct_traces",
                    run_context={
                        "task_id": str(base_bundle["predictor"].get("task", "")),
                        "registry_task": str(
                            base_bundle["predictor"].get("task", "")
                        ),
                        "dataset_id": str(base_bundle["dataset"].get("dataset_id", "")),
                        "origin_or_seed": seed,
                    },
                )
                selection = direct_arm.select(
                    instances_by_split["train"],
                    instances_by_split["val"],
                    candidates=base_bundle["predictor"].get(
                        "candidates",
                        base_bundle["predictor"].get("settings_candidates"),
                    ),
                    seed=seed,
                    optimizer_config=base_bundle["optimizer"],
                    selection_config=selection_config,
                )
            else:
                selection = select_from_splits(
                    train_instances=instances_by_split["train"],
                    val_instances=instances_by_split["val"],
                    extractor_config=extractor_config,
                    predictor_config=base_bundle["predictor"],
                    optimizer_config=base_bundle["optimizer"],
                    seed=seed,
                    selection_config=selection_config,
                    cache_store=cache_store,
                )
            selection_payload = selection.to_dict()
            selections[extractor_id].append(selection_payload)
            mode_selection = None
            if direct_mode:
                mode_selection = _direct_mode_selections(selection_payload)
                direct_mode_selections[extractor_id].append(mode_selection)
            write_json(
                selection_payload,
                artifact_file(
                    target_dir,
                    "runs",
                    (
                        f"{base_bundle['dataset']['dataset_id']}.{extractor_id}."
                        f"{base_bundle['predictor']['predictor_id']}.{seed}.selection.json"
                    ),
                ),
            )
            seed_grid: dict[str, Any] = {}
            pairing_arm = str(extractor_config.get("pairing_prompt_mode", "")) in {
                "prediction_only",
                "decision_aware",
            }
            selected_candidate_keys: set[str]
            if direct_mode:
                assert mode_selection is not None
                selected_candidate_keys = _direct_selected_candidate_keys(mode_selection)
            else:
                selected_candidate_keys = {
                    _fitting_candidate_key(
                        selection.selected_by_criterion[criterion],
                        prediction_kind=configured_prediction_kind,
                    )
                    for criterion in ("predictive", "decision")
                }
            for candidate in selection.candidates:
                hyperparameters = candidate.hyperparameters
                candidate_key = _fitting_candidate_key(
                    hyperparameters, prediction_kind=configured_prediction_kind
                )
                fitted = None
                if not direct_mode:
                    fitted = fit_arm(
                        instances_by_split["train"],
                        extractor_config,
                        base_bundle["predictor"],
                        hyperparameters,
                        seed=seed,
                        val_instances=instances_by_split["val"],
                        refit_on_train_val=selection.refit_on_train_val,
                        cache_store=cache_store,
                        optimizer_config=base_bundle["optimizer"],
                    )
                candidate_splits: dict[str, Any] = {}
                for split in splits:
                    # New manifest-driven grids test only the two candidates
                    # selected on validation (one per panel). Historical arms
                    # retain their existing all-candidate diagnostics.
                    if (
                        (pairing_arm or direct_mode)
                        and split.startswith("test")
                        and candidate_key not in selected_candidate_keys
                    ):
                        continue
                    if direct_mode:
                        assert direct_arm is not None
                        predictions = direct_arm.predict_split(
                            instances_by_split[split],
                            phase="test",
                            candidate=hyperparameters,
                            allow_unselected_test=True,
                        )
                    else:
                        assert fitted is not None
                        predictions, _ = predict_arm(
                            fitted, instances_by_split[split], seed=seed
                        )
                    decisions = decision_records(
                        instances_by_split[split],
                        predictions,
                        base_bundle["optimizer"],
                        seed=seed,
                    )
                    candidate_splits[split] = {
                        "regret": [float(record.regret) for record in decisions],
                        "prediction_loss": _instance_prediction_losses(
                            instances_by_split[split],
                            predictions,
                            expected_kind=configured_prediction_kind,
                        ),
                    }
                    if evidence_writer is not None:
                        evidence_writer.write_candidate(
                            seed=seed,
                            extractor_id=extractor_id,
                            candidate_key=candidate_key,
                            split=split,
                            instances=instances_by_split[split],
                            predictions=predictions,
                            decisions=decisions,
                            losses=candidate_splits[split]["prediction_loss"],
                            grouping={
                                "document_group": document_group_labels(
                                    instances_by_split[split]
                                ),
                                "decision_event": decision_event_keys(
                                    instances_by_split[split], base_bundle["optimizer"]
                                ),
                            },
                            hyperparameters=copy.deepcopy(hyperparameters),
                            selection=copy.deepcopy(selection_payload),
                            provenance={
                                "experiment": copy.deepcopy(experiment),
                                "dataset": copy.deepcopy(base_bundle["dataset"]),
                                "predictor": copy.deepcopy(base_bundle["predictor"]),
                                "optimizer": copy.deepcopy(base_bundle["optimizer"]),
                                "extractor": copy.deepcopy(extractor_config),
                            },
                        )
                seed_grid[candidate_key] = {
                    "hyperparameters": copy.deepcopy(hyperparameters),
                    "splits": candidate_splits,
                }
            grid_evaluations[extractor_id].append(seed_grid)
            for criterion in ("predictive", "decision"):
                selected_key = _fitting_candidate_key(
                    selection.selected_by_criterion[criterion],
                    prediction_kind=configured_prediction_kind,
                )
                for split in splits:
                    values = seed_grid[selected_key]["splits"][split]
                    criterion_regrets[extractor_id][criterion][split].append(
                        values["regret"]
                    )
                    criterion_prediction_losses[extractor_id][criterion][split].append(
                        values["prediction_loss"]
                    )
            if direct_mode:
                assert mode_selection is not None
                for mode in ("prediction_only", "decision_aware"):
                    for criterion in ("predictive", "decision"):
                        selected_key = str(mode_selection[mode][criterion]["candidate_key"])
                        selected_grid = seed_grid.get(selected_key)
                        if not isinstance(selected_grid, Mapping):
                            raise ValueError(
                                f"Direct selected {mode}/{criterion} candidate was not evaluated"
                            )
                        for split in splits:
                            values = selected_grid["splits"].get(split)
                            if not isinstance(values, Mapping):
                                raise ValueError(
                                    f"Direct selected {mode}/{criterion} candidate lacks {split} test evidence"
                                )
                            direct_mode_regrets[extractor_id][mode][criterion][split].append(
                                values["regret"]
                            )
                            direct_mode_prediction_losses[extractor_id][mode][criterion][split].append(
                                values["prediction_loss"]
                            )
            primary = selection.primary_criterion
            for split in splits:
                regrets[extractor_id][split].append(
                    criterion_regrets[extractor_id][primary][split][-1]
                )
                prediction_losses[extractor_id][split].append(
                    criterion_prediction_losses[extractor_id][primary][split][-1]
                )
                scored_instance_ids[extractor_id][split].append(
                    [instance.instance_id for instance in instances_by_split[split]]
                )
                scored_document_groups[extractor_id][split].append(
                    document_group_labels(instances_by_split[split])
                )
                scored_event_keys[extractor_id][split].append(
                    decision_event_keys(
                        instances_by_split[split], base_bundle["optimizer"]
                    )
                )

    report: dict[str, Any] = {
        "config": str(experiment_path),
        "seeds": seed_values,
        "reference_extractor": reference_id,
        "bootstrap_samples": bootstrap_samples,
        "prediction_kind": configured_prediction_kind,
        "prediction_metric": configured_prediction_metric,
        "extraction_cache_mode": cache_mode,
        "arm_provenance": _arm_provenance(
            extractor_configs,
            seeds=seed_values,
            splits=splits,
            scored_instance_ids=scored_instance_ids,
        ),
        "results": {},
        "ranking_agreement": {},
        "pairwise_ordering_flips": {},
        "selection": {},
        "hyperparameter_sensitivity": {},
    }
    for extractor_id in sorted(regrets):
        different_configuration_count = sum(
            item["selected_by_criterion"]["predictive"]
            != item["selected_by_criterion"]["decision"]
            for item in selections[extractor_id]
        )
        report["selection"][extractor_id] = {
            "prediction_kind": configured_prediction_kind,
            "prediction_metric": configured_prediction_metric,
            "primary_criterion": selections[extractor_id][0]["primary_criterion"],
            "refit_on_train_val": selections[extractor_id][0]["refit_on_train_val"],
            "mode_by_criterion": {
                criterion: _mode_config(
                    [
                        item["selected_by_criterion"][criterion]
                        for item in selections[extractor_id]
                    ]
                )
                for criterion in ("predictive", "decision")
            },
            "validation_metric_by_criterion": {
                "predictive": {
                    "metric": (
                        "validation_brier_loss"
                        if configured_prediction_kind == "binary_probability"
                        else "validation_pinball_loss_demand_units"
                    ),
                    "mean": float(
                        np.mean(
                            [
                                item["selected_scores"]["predictive"]["predictive"]
                                for item in selections[extractor_id]
                            ]
                        )
                    ),
                    "per_seed": [
                        item["selected_scores"]["predictive"]["predictive"]
                        for item in selections[extractor_id]
                    ],
                },
                "decision": {
                    "metric": "validation_decision_regret",
                    "mean": float(
                        np.mean(
                            [
                                item["selected_scores"]["decision"]["decision"]
                                for item in selections[extractor_id]
                            ]
                        )
                    ),
                    "per_seed": [
                        item["selected_scores"]["decision"]["decision"]
                        for item in selections[extractor_id]
                    ],
                },
            },
            "criteria_different_configuration_count": int(
                different_configuration_count
            ),
            "criteria_different_configuration_fraction": float(
                different_configuration_count / seeds
            ),
            "per_seed": selections[extractor_id],
        }
    for extractor_id in sorted(regrets):
        report["results"][extractor_id] = {}
        for split_index, split in enumerate(splits):
            event_keys = scored_event_keys[extractor_id][split]
            reference_event_keys = scored_event_keys[reference_id][split]
            per_seed = [
                event_weighted_mean(values, event_keys[index])
                for index, values in enumerate(regrets[extractor_id][split])
            ]
            reference_per_seed = [
                event_weighted_mean(values, reference_event_keys[index])
                for index, values in enumerate(regrets[reference_id][split])
            ]
            mean, sd, sem = _summary(per_seed)
            paired = [value - reference for value, reference in zip(per_seed, reference_per_seed)]
            document_groups = scored_document_groups[extractor_id][split]
            ci = two_level_bootstrap_ci(
                regrets[extractor_id][split],
                regrets[reference_id][split],
                unit_labels=document_groups,
                event_keys=event_keys,
                n_bootstrap=bootstrap_samples,
                seed=1009 + split_index,
            )
            prediction_per_seed = [
                float(np.mean(values))
                for values in prediction_losses[extractor_id][split]
            ]
            reference_prediction_per_seed = [
                float(np.mean(values))
                for values in prediction_losses[reference_id][split]
            ]
            prediction_mean, prediction_sd, prediction_sem = _summary(
                prediction_per_seed
            )
            prediction_paired = [
                value - reference
                for value, reference in zip(
                    prediction_per_seed, reference_prediction_per_seed
                )
            ]
            prediction_ci = two_level_bootstrap_ci(
                prediction_losses[extractor_id][split],
                prediction_losses[reference_id][split],
                unit_labels=document_groups,
                n_bootstrap=bootstrap_samples,
                seed=2009 + split_index,
            )
            criterion_metrics: dict[str, Any] = {}
            for criterion in ("predictive", "decision"):
                criterion_values = criterion_regrets[extractor_id][criterion][split]
                criterion_per_seed = [
                    event_weighted_mean(values, event_keys[index])
                    for index, values in enumerate(criterion_values)
                ]
                criterion_prediction_values = criterion_prediction_losses[
                    extractor_id
                ][criterion][split]
                criterion_prediction_per_seed = [
                    float(np.mean(values)) for values in criterion_prediction_values
                ]
                criterion_metrics[criterion] = {
                    "mean_test_regret": float(np.mean(criterion_per_seed)),
                    "per_seed_mean_test_regret": criterion_per_seed,
                    "per_instance_test_regret": criterion_values,
                    "mean_test_prediction_loss": float(
                        np.mean(criterion_prediction_per_seed)
                    ),
                    "per_seed_mean_test_prediction_loss": (
                        criterion_prediction_per_seed
                    ),
                    "per_instance_test_prediction_loss": (
                        criterion_prediction_values
                    ),
                }
            criterion_paired = [
                event_weighted_mean(decision_values, event_keys[index])
                - event_weighted_mean(predictive_values, event_keys[index])
                for index, (decision_values, predictive_values) in enumerate(
                    zip(
                        criterion_regrets[extractor_id]["decision"][split],
                        criterion_regrets[extractor_id]["predictive"][split],
                    )
                )
            ]
            criterion_ci = two_level_bootstrap_ci(
                criterion_regrets[extractor_id]["decision"][split],
                criterion_regrets[extractor_id]["predictive"][split],
                unit_labels=document_groups,
                event_keys=event_keys,
                n_bootstrap=bootstrap_samples,
                seed=3011 + split_index,
            )
            candidate_keys = sorted(
                key
                for key, candidate in grid_evaluations[extractor_id][0].items()
                if all(split in candidate["splits"] for split in splits)
            )
            candidate_test_means = {
                key: float(
                    np.mean(
                        [
                            event_weighted_mean(
                                seed_grid[key]["splits"][split]["regret"],
                                event_keys[index],
                            )
                            for index, seed_grid in enumerate(
                                grid_evaluations[extractor_id]
                            )
                        ]
                    )
                )
                for key in candidate_keys
            }
            spread = max(candidate_test_means.values()) - min(candidate_test_means.values())
            report["results"][extractor_id][split] = {
                "prediction": {
                    "prediction_kind": configured_prediction_kind,
                    "metric": configured_prediction_metric,
                    "selection_criterion": selections[extractor_id][0][
                        "primary_criterion"
                    ],
                    "mean": prediction_mean,
                    "sd_across_seeds": prediction_sd,
                    "sem_across_seeds": prediction_sem,
                    "paired_mean_difference": float(np.mean(prediction_paired)),
                    "paired_per_seed_differences": prediction_paired,
                    "paired_bootstrap_95_ci": (
                        list(prediction_ci) if prediction_ci is not None else None
                    ),
                    "win_rate_over_seeds": float(
                        np.mean(np.asarray(prediction_paired) < 0.0)
                    ),
                    "per_seed_mean": prediction_per_seed,
                    "per_instance_loss": prediction_losses[extractor_id][split],
                    "bootstrap_unit": "document_group",
                },
                "mean_regret": mean,
                "sd_across_seeds": sd,
                "sem_across_seeds": sem,
                "decision_skill_score": decision_skill_score(
                    mean, float(np.mean(reference_per_seed))
                ),
                "negative_regret_fraction": negative_regret_fraction(
                    value for seed_regrets in regrets[extractor_id][split] for value in seed_regrets
                ),
                "paired_mean_difference": float(np.mean(paired)),
                "paired_per_seed_differences": paired,
                "paired_bootstrap_95_ci": list(ci) if ci is not None else None,
                "win_rate_over_seeds": float(np.mean(np.asarray(paired) < 0.0)),
                "per_seed_mean_regret": per_seed,
                "per_instance_regret": regrets[extractor_id][split],
                "per_instance_document_group": document_groups,
                "bootstrap_unit": "document_group",
                "criterion_comparison": {
                    "decision_minus_predictive": {
                        "paired_mean_difference": float(np.mean(criterion_paired)),
                        "paired_per_seed_differences": criterion_paired,
                        "paired_bootstrap_95_ci": (
                            list(criterion_ci) if criterion_ci is not None else None
                        ),
                    },
                },
                "selection_criteria": {
                    **criterion_metrics,
                },
                "grid_sensitivity": {
                    "test_regret_spread": float(spread),
                    "mean_test_regret_by_configuration": {
                        key: candidate_test_means[key] for key in candidate_keys
                    },
                },
            }
        if prompt_pairing_mode or direct_mode:
            # The manifest grid compares prompt settings at the arm level;
            # unselected inner predictor candidates were intentionally not run
            # on test. Direct arms have no fitted predictor hyperparameters and
            # use the same validation-only prompt panel, so the historical
            # hyperparameter-sensitivity table does not apply to either panel.
            report["hyperparameter_sensitivity"][extractor_id] = {}
            continue
        arm_sensitivity: dict[str, Any] = {}
        parameter_names = list(
            selections[extractor_id][0]["candidates"][0]["hyperparameters"]
        )
        for criterion in ("predictive", "decision"):
            arm_sensitivity[criterion] = {}
            for parameter in parameter_names:
                values = sorted(
                    {
                        candidate["hyperparameters"][parameter]
                        for candidate in selections[extractor_id][0]["candidates"]
                    },
                    key=lambda value: (str(type(value)), value),
                )
                by_split: dict[str, Any] = {}
                for split in splits:
                    by_value: dict[str, Any] = {}
                    for value in values:
                        per_seed_values: list[float] = []
                        for seed_index, seed_grid in enumerate(grid_evaluations[extractor_id]):
                            varied = copy.deepcopy(
                                selections[extractor_id][seed_index][
                                    "selected_by_criterion"
                                ][criterion]
                            )
                            varied[parameter] = value
                            candidate = seed_grid[
                                _fitting_candidate_key(
                                    varied, prediction_kind=configured_prediction_kind
                                )
                            ]
                            per_seed_values.append(
                                float(np.mean(candidate["splits"][split]["regret"]))
                            )
                        by_value[json.dumps(value)] = {
                            "value": value,
                            "mean_test_regret": float(np.mean(per_seed_values)),
                            "per_seed_mean_test_regret": per_seed_values,
                        }
                    by_split[split] = by_value
                arm_sensitivity[criterion][parameter] = by_split
        report["hyperparameter_sensitivity"][extractor_id] = arm_sensitivity
    for split_index, split in enumerate(splits):
        prediction_for_split = {
            method: prediction_losses[method][split] for method in prediction_losses
        }
        regrets_for_split = {method: regrets[method][split] for method in regrets}
        methods = sorted(regrets_for_split)
        prediction_means = [
            _mean_of_seed_means(prediction_for_split[method]) for method in methods
        ]
        regret_means = [_mean_of_seed_means(regrets_for_split[method]) for method in methods]
        tau = kendall_tau(prediction_means, regret_means)
        item_count = len(methods)
        ci_status = ranking_ci_status(item_count)
        ci = None
        if item_count >= MIN_RANKING_CI_ITEMS:
            ci = _ranking_bootstrap_ci(
                prediction_for_split,
                regrets_for_split,
                n_bootstrap=bootstrap_samples,
                seed=2017 + split_index,
            )
            if ci is None:
                ci_status = "unresolved because bootstrap rankings were undefined"
        report["ranking_agreement"][split] = {
            "kendall_tau": tau,
            "item_count": item_count,
            "attainable_granularity_no_ties": kendall_attainable_granularity(
                item_count
            ),
            "bootstrap_95_ci": list(ci) if ci is not None else None,
            "bootstrap_status": ci_status,
        }

    objective_configuration = str(
        base_bundle["optimizer"].get(
            "optimizer_id", base_bundle["optimizer"].get("optimizer", "objective")
        )
    )
    objective_ranking = {
        method: float(
            np.mean(
                [
                    value
                    for split in splits
                    for seed_values in regrets[method][split]
                    for value in seed_values
                ]
            )
        )
        for method in sorted(regrets)
    }
    report["pairwise_ordering_flips"] = pairwise_ordering_flips(
        {objective_configuration: objective_ranking}
    )
    if subgroup_specs:
        report["subgroups"] = _subgroup_results(
            specs=subgroup_specs,
            masks=subgroup_masks,
            thresholds=subgroup_thresholds,
            regrets=regrets,
            document_groups=scored_document_groups,
            event_keys=scored_event_keys,
            splits=splits,
            reference_id=reference_id,
            bootstrap_samples=bootstrap_samples,
        )
    if prompt_pairing_mode:
        report["prompt_pairing"] = _prompt_pairing_panels(
            groups=prompt_pairing_groups,
            extractor_configs=extractor_configs,
            experiment=experiment,
            selections=selections,
            criterion_regrets=criterion_regrets,
            criterion_prediction_losses=criterion_prediction_losses,
            scored_event_keys=scored_event_keys,
            scored_document_groups=scored_document_groups,
            scored_instance_ids=scored_instance_ids,
            splits=splits,
            seeds=seed_values,
            bootstrap_samples=bootstrap_samples,
            prediction_kind=configured_prediction_kind,
            prediction_metric=configured_prediction_metric,
        )
    if direct_mode:
        direct_arm_id = str(extractor_configs[0]["extractor_id"])
        report["direct_prompt_panels"] = _direct_prompt_panels(
            mode_selections=direct_mode_selections[direct_arm_id],
            mode_regrets=direct_mode_regrets[direct_arm_id],
            mode_prediction_losses=direct_mode_prediction_losses[direct_arm_id],
            scored_event_keys=scored_event_keys[direct_arm_id],
            scored_document_groups=scored_document_groups[direct_arm_id],
            splits=splits,
            seeds=seed_values,
            bootstrap_samples=bootstrap_samples,
            prediction_kind=configured_prediction_kind,
            prediction_metric=configured_prediction_metric,
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "multiseed_report.json"
    markdown_path = target_dir / "multiseed_report.md"
    versioned_report = build_multiseed_report(report)
    report = versioned_report.to_dict()
    write_json(report, json_path)
    prediction_label = (
        "Brier loss" if report.get("prediction_metric") == "brier_loss" else "pinball"
    )
    lines = [
        "# Multi-seed benchmark report",
        "",
        f"Seeds: {seeds}; reference: `{reference_id}`; bootstrap samples: {bootstrap_samples}.",
        "",
        f"| extractor | split | mean {prediction_label} | paired {prediction_label} difference | {prediction_label} 95% CI | mean regret | paired regret difference | regret 95% CI |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for extractor_id, split_results in report["results"].items():
        for split, result in split_results.items():
            ci = result["paired_bootstrap_95_ci"]
            ci_text = "NA" if ci is None else f"[{ci[0]:.3f}, {ci[1]:.3f}]"
            prediction = result["prediction"]
            prediction_ci = prediction["paired_bootstrap_95_ci"]
            prediction_ci_text = (
                "NA"
                if prediction_ci is None
                else f"[{prediction_ci[0]:.6g}, {prediction_ci[1]:.6g}]"
            )
            lines.append(
                f"| `{extractor_id}` | `{split}` | {prediction['mean']:.6g} | "
                f"{prediction['paired_mean_difference']:.6g} | "
                f"{prediction_ci_text} | {result['mean_regret']:.3f} | "
                f"{result['paired_mean_difference']:.3f} | {ci_text} |"
            )
    prompt_pairing_report = report.get("prompt_pairing")
    if isinstance(prompt_pairing_report, Mapping):
        lines.extend(
            [
                "",
                "## Semantic prompt panels",
                "",
                "The three-setting-per-mode panel is a prompt-budget analysis. "
                "The primary mode contrast fixes `evidence_neutral_v1` in both modes "
                "and uses validation-selected predictor candidates within those fixed arms.",
                "",
                f"Prompt-budget validation configurations per seed: "
                f"{prompt_pairing_report.get('validated_configurations_per_seed', 'n/a')}; "
                f"primary fixed-prompt configurations per seed: "
                f"{prompt_pairing_report.get('primary_fixed_prompt', {}).get('validated_configurations_per_seed', 'n/a') if isinstance(prompt_pairing_report.get('primary_fixed_prompt'), Mapping) else 'n/a'}.",
            ]
        )
        primary_report = prompt_pairing_report.get("primary_fixed_prompt")
        if isinstance(primary_report, Mapping):
            coverage = primary_report.get("reference_coverage", {})
            lines.extend(
                [
                    f"Reference coverage: `{coverage.get('status', 'unknown')}`; "
                    f"full-grid claim: `{bool(coverage.get('full_grid_claim', False))}`.",
                    "",
                    "| split | fixed-arm Q2 contrast (95% CI) | fixed-arm Q3 contrast (95% CI) |",
                    "| --- | ---: | ---: |",
                ]
            )
            for split, split_payload in primary_report.get("results", {}).items():
                contrast = split_payload.get("paired_mode_contrast", {})
                q2 = contrast.get("decision_aware_minus_prediction_only_q2_prediction_loss", {})
                q3 = contrast.get("decision_aware_minus_prediction_only_q3_decision_regret", {})
                q2_ci = q2.get("paired_bootstrap_95_ci")
                q3_ci = q3.get("paired_bootstrap_95_ci")
                q2_text = "n/a" if q2_ci is None else f"[{q2_ci[0]:.6g}, {q2_ci[1]:.6g}]"
                q3_text = "n/a" if q3_ci is None else f"[{q3_ci[0]:.6g}, {q3_ci[1]:.6g}]"
                lines.append(
                    f"| `{split}` | {q2.get('mean', float('nan')):.6g} ({q2_text}) | "
                    f"{q3.get('mean', float('nan')):.6g} ({q3_text}) |"
                )
    lines.extend(
        [
            "",
            "## Validation selection",
            "",
            "Test-regret difference is decision-selected minus predictive-selected; negative favors decision selection.",
            "",
            "| arm | split | predictive mode (count) | decision mode (count) | configs differ | val pinball | val decision regret | predictive-selected test regret | decision-selected test regret | paired difference (95% CI) | grid spread |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for extractor_id, split_results in report["results"].items():
        modes = report["selection"][extractor_id]["mode_by_criterion"]
        predictive_mode = modes["predictive"]
        decision_mode = modes["decision"]
        different_count = report["selection"][extractor_id][
            "criteria_different_configuration_count"
        ]
        validation_metrics = report["selection"][extractor_id][
            "validation_metric_by_criterion"
        ]
        for split, result in split_results.items():
            criteria = result["selection_criteria"]
            difference = result["criterion_comparison"]["decision_minus_predictive"]
            criterion_ci = difference["paired_bootstrap_95_ci"]
            criterion_ci_text = (
                "NA"
                if criterion_ci is None
                else f"[{criterion_ci[0]:.3f}, {criterion_ci[1]:.3f}]"
            )
            lines.append(
                f"| `{extractor_id}` | `{split}` | "
                f"`{_config_key(predictive_mode['hyperparameters'])}` ({predictive_mode['count']}/{predictive_mode['total']}) | "
                f"`{_config_key(decision_mode['hyperparameters'])}` ({decision_mode['count']}/{decision_mode['total']}) | "
                f"{different_count}/{seeds} | "
                f"{validation_metrics['predictive']['mean']:.3f} | "
                f"{validation_metrics['decision']['mean']:.3f} | "
                f"{criteria['predictive']['mean_test_regret']:.3f} | "
                f"{criteria['decision']['mean_test_regret']:.3f} | "
                f"{difference['paired_mean_difference']:.3f} {criterion_ci_text} | "
                f"{result['grid_sensitivity']['test_regret_spread']:.3f} |"
            )
    for name, subgroup in report.get("subgroups", {}).items():
        lines.extend(
            [
                "",
                f"## Subgroup `{name}`",
                "",
                f"Membership: {subgroup['description']}. The threshold comes from "
                "training instances only and the same instances are kept for every "
                "arm, so a contrast here compares arms rather than each arm to a "
                "subset it chose for itself.",
                "",
                "| split | instances | of | arm | mean regret | paired difference | 95% CI |",
                "| --- | ---: | ---: | --- | ---: | ---: | --- |",
            ]
        )
        for split, payload in subgroup["splits"].items():
            for arm_id, stats in payload["arms"].items():
                interval = stats["paired_bootstrap_95_ci"]
                rendered = (
                    f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "n/a"
                )
                lines.append(
                    f"| `{split}` | {payload['instances']} | "
                    f"{payload['instances_available']} | `{arm_id}` | "
                    f"{stats['mean_regret']:.3f} | "
                    f"{stats['paired_mean_difference']:.3f} | {rendered} |"
                )
    lines.extend(["", "## Predictive-loss versus regret ranking", ""])
    for split, agreement in report["ranking_agreement"].items():
        tau = (
            "NA" if agreement["kendall_tau"] is None else f"{agreement['kendall_tau']:.4f}"
        )
        granularity = agreement["attainable_granularity_no_ties"]
        granularity_text = (
            "NA" if granularity is None else f"{granularity:.4f}"
        )
        ci = agreement["bootstrap_95_ci"]
        ci_text = (
            f"[{ci[0]:.4f}, {ci[1]:.4f}]"
            if ci is not None
            else agreement["bootstrap_status"]
        )
        lines.append(
            f"- `{split}`: Kendall tau {tau} over {agreement['item_count']} items "
            f"(attainable granularity without ties {granularity_text}); "
            f"bootstrap 95% CI: {ci_text}"
        )
    flips = report["pairwise_ordering_flips"]
    lines.extend(["", "## Pairwise ordering flips across objective configurations", ""])
    if flips["configuration_count"] < 2:
        configuration = (
            f" (`{flips['configurations'][0]}`)" if flips["configurations"] else ""
        )
        lines.append(f"- {flips['status']}{configuration}.")
    elif not flips["flipped_pairs"]:
        lines.append(f"- {flips['status']}.")
    else:
        lines.append(f"- {flips['status']}:")
        for flip in flips["flipped_pairs"]:
            left, right = flip["pair"]
            lines.append(f"  - `{left}` vs `{right}`")
    markdown_path.write_text("\n".join(lines) + "\n")
    if evidence_writer is not None:
        selection_index = []
        for arm_id, arm_selections in selections.items():
            for selection in arm_selections:
                candidates = selection["candidates"]
                for criterion, selected in selection["selected_by_criterion"].items():
                    candidate_index = next(
                        index
                        for index, candidate in enumerate(candidates)
                        if _fitting_candidate_key(
                            candidate["hyperparameters"],
                            prediction_kind=configured_prediction_kind,
                        )
                        == _fitting_candidate_key(
                            selected, prediction_kind=configured_prediction_kind
                        )
                    )
                    selection_index.append(
                        {
                            "arm_id": arm_id,
                            "seed": selection["seed"],
                            "criterion": criterion,
                            "candidate_index": candidate_index,
                            "hyperparameters": copy.deepcopy(selected),
                        }
                    )
        evidence_writer.finalize(
            config={
                "experiment": copy.deepcopy(experiment),
                "dataset": copy.deepcopy(base_bundle["dataset"]),
                "predictor": copy.deepcopy(base_bundle["predictor"]),
                "optimizer": copy.deepcopy(base_bundle["optimizer"]),
            },
            provenance={
                "seeds": seed_values,
                "extractors": [copy.deepcopy(config) for config in extractor_configs],
                "reference_extractor": reference_id,
                "code_sha256": {
                    "harness_multiseed.py": hashlib.sha256(
                        Path(__file__).read_bytes()
                    ).hexdigest(),
                    "evaluation_evidence.py": hashlib.sha256(
                        Path(__file__).with_name("evaluation_evidence.py").read_bytes()
                    ).hexdigest(),
                },
            },
            report_paths=(json_path, markdown_path),
            selection_index=selection_index,
        )
    return json_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--reference-extractor", default="structured_only")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed-start", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--evaluation-evidence-dir")
    add_extraction_cache_arguments(parser)
    args = parser.parse_args()
    json_path, markdown_path = run_multiseed(
        args.config,
        seeds=args.seeds,
        reference_extractor=args.reference_extractor,
        bootstrap_samples=args.bootstrap_samples,
        output_dir=args.output_dir,
        extraction_cache_mode=args.extraction_cache,
        extraction_cache_dir=args.extraction_cache_dir,
        seed_start=args.seed_start,
        evaluation_evidence_dir=args.evaluation_evidence_dir,
    )
    print(json_path)
    print(markdown_path)


if __name__ == "__main__":
    main()
