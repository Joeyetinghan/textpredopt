"""Prediction training helpers."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from typing import Any

import numpy as np

from textpredopt.prediction.features import (
    INTERACTION_PREFIX,
    FeatureTable,
)
from textpredopt.prediction.binary_probability_models import (
    BinaryProbabilityModelArtifact,
    NumpyBinaryProbabilityModel,
)
from textpredopt.prediction.output_domains import resolve_target_domain_policy
from textpredopt.prediction.quantile_models import (
    AutoQuantileRegressor,
    MLPQuantileRegressor,
    QuantileModelArtifact,
    resolve_log_target,
    validate_output_cap,
)


def model_fit_provenance(
    feature_table: FeatureTable,
    *,
    extractions: list[Any] | None = None,
) -> dict[str, str]:
    """Hash the actual model-fit coordinates without reading target fields.

    ``TaskFeatureState.train_row_hash`` intentionally identifies the rows used
    to fit the train-only policy vocabulary.  A refit may fit the numerical
    predictor on train+validation rows while reusing that frozen policy.  This
    separate artifact-level hash records the rows and transformed coordinates
    the model actually consumed and keeps the two scopes unambiguous.
    """

    row_keys = [[str(instance_id), str(sku_id)] for instance_id, sku_id in feature_table.row_keys]
    fit_payload: dict[str, Any] = {
        "row_keys": row_keys,
        "splits": [str(split) for split in feature_table.splits],
        "feature_names": [str(name) for name in feature_table.feature_names],
        "feature_dicts": [
            {str(name): float(value) for name, value in sorted(row.items())}
            for row in feature_table.feature_dicts
        ],
        "extractions": [
            {
                "instance_id": str(getattr(record, "instance_id", "")),
                "extractor_id": str(getattr(record, "extractor_id", "")),
                "schema_version": str(getattr(record, "schema_version", "")),
                "cache_key": str(getattr(record, "cache_key", "")),
                "features": copy.deepcopy(getattr(record, "features", {})),
            }
            for record in (extractions or [])
        ],
    }
    encoded = json.dumps(
        fit_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")
    return {
        "model_fit_row_id_hash": hashlib.sha256(
            json.dumps(row_keys, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ).hexdigest(),
        "model_fit_input_hash": hashlib.sha256(encoded).hexdigest(),
    }


def attach_feature_policy_artifact(
    artifact: QuantileModelArtifact | BinaryProbabilityModelArtifact,
    *,
    state_payload: Mapping[str, Any],
    identity: Mapping[str, Any],
    config_identity: Mapping[str, Any],
    model_fit_split: str = "train",
    refit_on_train_val: bool = False,
    model_fit_row_id_hash: str | None = None,
    model_fit_input_hash: str | None = None,
) -> QuantileModelArtifact | BinaryProbabilityModelArtifact:
    """Persist fitted policy state and provenance on either model family.

    The model classes remain responsible for their numeric parameters.  This
    helper gives the shared runner one durable location for the train-only
    policy state used to reconstruct validation/test columns.
    """

    if not isinstance(state_payload, Mapping) or not isinstance(identity, Mapping):
        raise ValueError("Feature-policy artifact metadata must be mappings")
    if not isinstance(config_identity, Mapping):
        raise ValueError("Feature-policy config identity must be a mapping")
    if model_fit_split not in {"train", "train_val"}:
        raise ValueError("model_fit_split must be 'train' or 'train_val'")
    if bool(refit_on_train_val) != (model_fit_split == "train_val"):
        raise ValueError("model_fit_split and refit_on_train_val disagree")
    for name, value in (
        ("model_fit_row_id_hash", model_fit_row_id_hash),
        ("model_fit_input_hash", model_fit_input_hash),
    ):
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise ValueError(f"{name} must be a lowercase SHA-256 value")
    artifact.parameters.update(
        {
            "feature_policy_state": copy.deepcopy(dict(state_payload)),
            "feature_policy_identity": copy.deepcopy(dict(identity)),
            "feature_policy_config_identity": copy.deepcopy(dict(config_identity)),
            "feature_policy_fit_split": "train",
            "feature_policy_model_fit_split": str(model_fit_split),
            "feature_policy_refit_on_train_val": bool(refit_on_train_val),
        }
    )
    artifact.parameters["feature_policy_model_fit_row_id_hash"] = model_fit_row_id_hash
    artifact.parameters["feature_policy_model_fit_input_hash"] = model_fit_input_hash
    return artifact


def train_quantile_model(
    feature_table: FeatureTable,
    config: dict[str, Any],
) -> tuple[AutoQuantileRegressor | MLPQuantileRegressor, QuantileModelArtifact]:
    """Fit the configured quantile model and return it with its artifact."""
    if "backend" not in config:
        raise ValueError("Predictor config must explicitly set backend to 'numpy' or 'torch'")
    backend = str(config["backend"])
    log_target_requested = bool(config.get("log_target", False))
    signed_target = bool(config.get("signed_target", False))
    log_target, log_target_override_reason = resolve_log_target(
        feature_table.realized, log_target_requested
    )
    if signed_target and log_target:
        raise ValueError("signed_target cannot be combined with log_target")
    common = {
        "quantiles": list(config["quantiles"]),
        "learning_rate": float(config["learning_rate"]),
        "epochs": int(config["epochs"]),
        "l2_penalty": float(config["l2_penalty"]),
        "log_target": log_target,
        "signed_target": signed_target,
    }
    configured_model = config.get("model_class")
    if configured_model is None:
        configured_model = (
            "mlp" if config.get("predictor") in {"mlp", "quantile_mlp"} else "linear"
        )
    model_class = str(configured_model)
    output_cap = config.get("output_cap")
    validate_output_cap(output_cap)
    if output_cap is not None:
        if model_class != "linear":
            raise NotImplementedError("output_cap is implemented for the linear numpy model only")
        common["output_cap"] = output_cap
    if model_class == "mlp":
        if backend != "numpy":
            raise ValueError("MLPQuantileRegressor supports only the numpy backend")
        model = MLPQuantileRegressor(
            **common,
            hidden_dim=int(config.get("hidden_dim", 16)),
            activation=str(config.get("activation", "tanh")),
            seed=int(config.get("seed", 0)),
        )
    elif model_class == "linear":
        model = AutoQuantileRegressor(
            **common,
            backend=backend,
            seed=int(config.get("seed", 0)),
        )
    else:
        raise ValueError("model_class must be 'linear' or 'mlp'")
    model.fit(feature_table.matrix, feature_table.realized)
    artifact = model.to_artifact(config["predictor_id"], feature_table.feature_names)
    artifact.parameters["log_target_requested"] = log_target_requested
    artifact.parameters["log_target_override_reason"] = log_target_override_reason
    artifact.parameters["signed_target"] = signed_target
    artifact.parameters["interaction_feature_count"] = sum(
        name.startswith(INTERACTION_PREFIX) for name in feature_table.feature_names
    )
    return model, artifact


def train_binary_probability_model(
    feature_table: FeatureTable,
    config: dict[str, Any],
) -> tuple[NumpyBinaryProbabilityModel, BinaryProbabilityModelArtifact]:
    """Fit the opt-in deterministic linear probability family.

    The helper deliberately accepts no backend or architecture switch.  A
    binary profile either names ``prediction_kind='binary_probability'`` (or
    the registered family) and uses the fixed NumPy logistic model, or fails
    closed.  The target validation happens before any fitting so a continuous
    demand or signed-return profile cannot silently enter the Bernoulli path.
    """

    prediction_kind = str(config.get("prediction_kind", ""))
    model_family = str(config.get("model_family", "numpy_binary_probability_v1"))
    if prediction_kind != "binary_probability":
        raise ValueError(
            "train_binary_probability_model requires prediction_kind='binary_probability'"
        )
    if model_family != "numpy_binary_probability_v1":
        raise ValueError(
            "train_binary_probability_model supports only "
            "numpy_binary_probability_v1"
        )
    targets = feature_table.realized
    max_iter = int(config.get("max_iter", config.get("epochs", 1000)))
    model = NumpyBinaryProbabilityModel(
        learning_rate=float(config.get("learning_rate", 1.0)),
        max_iter=max_iter,
        l2_penalty=float(config.get("l2_penalty", 5e-4)),
        epsilon=float(config.get("epsilon", 1e-12)),
        gradient_tolerance=float(config.get("gradient_tolerance", 1e-6)),
        objective_tolerance=float(config.get("objective_tolerance", 1e-12)),
        max_line_search=int(config.get("max_line_search", 50)),
        max_memory=int(config.get("max_memory", 10)),
        max_function_evaluations=int(config.get("max_function_evaluations", 20000)),
    )
    # ``fit`` performs the finite and exact {0,1} checks before allocating
    # parameters; keep this check explicit in the training API as well so
    # callers get a clear failure even with a custom FeatureTable-like object.
    values = np.asarray(targets, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(
        np.isfinite(values)
    ) or not np.all((values == 0.0) | (values == 1.0)):
        raise ValueError("binary probability training requires finite targets in {0, 1}")
    model.fit(feature_table.matrix, values)
    predictor_id = config.get("predictor_id")
    if not isinstance(predictor_id, str) or not predictor_id.strip():
        raise ValueError("binary probability config requires predictor_id")
    artifact = model.to_artifact(predictor_id, feature_table.feature_names)
    artifact.parameters.update(
        {
            "prediction_kind": "binary_probability",
            "model_family": "numpy_binary_probability_v1",
            "interaction_feature_count": sum(
                name.startswith(INTERACTION_PREFIX) for name in feature_table.feature_names
            ),
        }
    )
    if config.get("output_policy") is not None or config.get("output_policy_id") is not None:
        if config.get("output_task") is not None:
            policy = resolve_target_domain_policy(
                config,
                task=config.get("output_task"),
            )
            if policy is not None:
                artifact.parameters["output_policy"] = policy.identity()
        elif isinstance(config.get("output_policy"), dict):
            artifact.parameters["output_policy"] = dict(config["output_policy"])
    return model, artifact
