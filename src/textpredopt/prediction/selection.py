"""Leakage-safe validation selection for prediction/optimization arms."""

from __future__ import annotations

import copy
import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np

from textpredopt.benchmark.schemas import (
    DecisionRecord,
    ExtractionRecord,
    Instance,
    PredictionRecord,
)
from textpredopt.compat import dataclass
from textpredopt.data.base_provider import BaseProvider
from textpredopt.eval.decision_metrics import event_weighted_mean
from textpredopt.extraction import build_extractor
from textpredopt.extraction.cache import CacheStore
from textpredopt.extraction.interface import BaseExtractor
from textpredopt.optimization.act_wait import (
    expected_cost_for_action,
    predicted_probability_from_record,
    realized_cost_for_action,
    solve_threshold_act_wait,
)
from textpredopt.structures.budget_knapsack import (
    BudgetKnapsackSolution,
    BudgetKnapsackStructure,
    net_value_if_patched,
)
from textpredopt.structures.portfolio_inputs import (
    portfolio_asset,
    portfolio_group_parameters,
)
from textpredopt.structures.mean_variance_portfolio import (
    MeanVariancePortfolioStructure,
)
from textpredopt.structures.assortment_inputs import (
    assortment_group_parameters,
    assortment_product,
    assortment_realized_attractions,
)
from textpredopt.structures.mnl_assortment import MnlAssortmentStructure
from textpredopt.optimization.newsvendor_lp import (
    realized_profit,
    solve_capacitated_newsvendor,
)
from textpredopt.optimization.oracle import saa_oracle_solution
from textpredopt.optimization.scenario import (
    coupled_instance_groups,
    prediction_records_by_instance,
    realized_demand_by_instance,
    scenarios_from_predictions,
    sku_params,
)
from textpredopt.prediction.features import DictVectorizerLite, build_feature_table
from textpredopt.prediction.output_domains import (
    project_prediction_matrix,
    project_probability_vector,
    resolve_target_domain_policy,
)
from textpredopt.prediction.predict import (
    build_prediction_records,
    build_probability_records,
)
from textpredopt.prediction.binary_probability_models import (
    BinaryProbabilityModelArtifact,
    NumpyBinaryProbabilityModel,
    SCIPY_VERSION as BINARY_PROBABILITY_SCIPY_VERSION,
    SOLVER as BINARY_PROBABILITY_SOLVER,
    SOLVER_VERSION as BINARY_PROBABILITY_SOLVER_VERSION,
)
from textpredopt.prediction.quantile_models import (
    AutoQuantileRegressor,
    MLPQuantileRegressor,
    QuantileModelArtifact,
)
from textpredopt.prediction.train import (
    attach_feature_policy_artifact,
    model_fit_provenance,
    train_binary_probability_model,
    train_quantile_model,
)
from textpredopt.prediction.task_eligible_feature_policy import (
    FEATURE_POLICY_ID,
    TaskEligibleFeaturePolicy,
    TaskFeatureState,
    policy_config_identity,
)

SelectionCriterion = Literal["predictive", "decision"]
_CRITERIA: tuple[SelectionCriterion, ...] = ("predictive", "decision")
_PARAMETER_ORDER = ("l2_penalty", "log_target", "max_features", "hidden_dim")
_FIXED_SELECTION_FIELDS = frozenset({"signed_target"})
FAIR_GRID_TFIDF_MAX_FEATURES = 1000
FAIR_GRID_PROFILE = "fair_grid_v1"
BINARY_PROBABILITY_MODEL_FAMILY = "numpy_binary_probability_v1"
BINARY_PROBABILITY_L2_PENALTIES: tuple[float, ...] = (
    5e-6,
    5e-5,
    5e-4,
    5e-3,
    5e-2,
    5e-1,
)
BINARY_PROBABILITY_MAX_ITER = 1000
BINARY_PROBABILITY_MAX_FUNCTION_EVALUATIONS = 20000
BINARY_PROBABILITY_CANDIDATE_IDS: tuple[str, ...] = tuple(
    f"binary_probability_l2_{value:.0e}".replace("e-0", "e-")
    for value in BINARY_PROBABILITY_L2_PENALTIES
)


@dataclass(slots=True)
class CandidateScore:
    """Validation scores for one fully specified candidate."""

    hyperparameters: dict[str, Any]
    predictive: float
    decision: float
    candidate_id: str | None = None
    candidate_signature: str | None = None
    prediction_metric: str | None = None
    feature_policy_identity: dict[str, Any] | None = None
    feature_policy_config_identity: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the candidate's settings, scores, and optional provenance."""
        payload = {
            "hyperparameters": copy.deepcopy(self.hyperparameters),
            "validation_scores": {
                "predictive": float(self.predictive),
                "decision": float(self.decision),
            },
        }
        if self.candidate_id is not None:
            payload["candidate_id"] = self.candidate_id
        if self.candidate_signature is not None:
            payload["candidate_signature"] = self.candidate_signature
        if self.prediction_metric is not None:
            payload["prediction_metric"] = self.prediction_metric
        if self.feature_policy_identity is not None:
            payload["feature_policy_identity"] = copy.deepcopy(self.feature_policy_identity)
        if self.feature_policy_config_identity is not None:
            payload["feature_policy_config_identity"] = copy.deepcopy(
                self.feature_policy_config_identity
            )
        return payload


@dataclass(slots=True)
class SelectionResult:
    """Serializable result of an arm's train/validation search."""

    arm_id: str
    seed: int
    primary_criterion: SelectionCriterion
    selected_by_criterion: dict[str, dict[str, Any]]
    selected_scores: dict[str, dict[str, float]]
    candidates: list[CandidateScore]
    refit_on_train_val: bool
    prediction_kind: str = "quantile"
    prediction_metric: str = "mean_pinball_loss"
    candidate_ids: list[str] | None = None
    candidate_signatures: list[str] | None = None
    feature_policy_identity: dict[str, Any] | None = None
    feature_policy_config_identity: dict[str, Any] | None = None

    @property
    def selected_hyperparameters(self) -> dict[str, Any]:
        """Return a copy of the settings selected by the primary criterion."""
        return copy.deepcopy(self.selected_by_criterion[self.primary_criterion])

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full candidate comparison and its selected settings."""
        payload = {
            "arm_id": self.arm_id,
            "seed": self.seed,
            "primary_criterion": self.primary_criterion,
            "selected_hyperparameters": self.selected_hyperparameters,
            "selected_by_criterion": copy.deepcopy(self.selected_by_criterion),
            "selected_scores": copy.deepcopy(self.selected_scores),
            "refit_on_train_val": self.refit_on_train_val,
            "selection_splits": ["train", "val"],
            "candidates": [candidate.to_dict() for candidate in self.candidates],
        }
        if self.prediction_kind != "quantile" or self.prediction_metric != "mean_pinball_loss":
            payload.update(
                {
                    "prediction_kind": self.prediction_kind,
                    "prediction_metric": self.prediction_metric,
                }
            )
        if self.candidate_ids is not None:
            payload["candidate_ids"] = list(self.candidate_ids)
        if self.candidate_signatures is not None:
            payload["candidate_signatures"] = list(self.candidate_signatures)
        if self.feature_policy_identity is not None:
            payload["feature_policy_identity"] = copy.deepcopy(self.feature_policy_identity)
        if self.feature_policy_config_identity is not None:
            payload["feature_policy_config_identity"] = copy.deepcopy(
                self.feature_policy_config_identity
            )
        return payload


@dataclass(slots=True)
class FittedArm:
    """Runtime-only fitted predictor and the extractor-derived feature state."""

    model: AutoQuantileRegressor | MLPQuantileRegressor | NumpyBinaryProbabilityModel
    vectorizer: DictVectorizerLite
    artifact: QuantileModelArtifact | BinaryProbabilityModelArtifact
    extractor: BaseExtractor
    extractor_config: dict[str, Any]
    predictor_config: dict[str, Any]
    feature_policy: TaskEligibleFeaturePolicy | None = None
    feature_policy_state: TaskFeatureState | None = None
    feature_policy_identity: dict[str, Any] | None = None
    feature_policy_config_identity: dict[str, Any] | None = None


def is_binary_probability_config(predictor_config: Mapping[str, Any]) -> bool:
    """Return whether a predictor opts into the explicit probability family."""

    return str(predictor_config.get("prediction_kind", "")) == "binary_probability" or str(
        predictor_config.get("model_family", "")
    ) == BINARY_PROBABILITY_MODEL_FAMILY or str(
        predictor_config.get("predictor", "")
    ) in {
        "numpy_binary_probability",
        BINARY_PROBABILITY_MODEL_FAMILY,
    }


def _resolve_feature_policy(
    predictor_config: Mapping[str, Any],
) -> TaskEligibleFeaturePolicy | None:
    """Resolve the explicit fitted-side policy opt-in.

    No policy key preserves the historical feature builder byte-for-byte.  A
    policy ID that is present but unknown fails closed so a typo cannot make a
    supposedly filtered arm silently use the legacy identifier-rich table.
    """

    raw_policy_id = predictor_config.get("feature_policy_id")
    if raw_policy_id is None:
        return None
    if str(raw_policy_id) != FEATURE_POLICY_ID:
        raise ValueError(f"Unsupported feature_policy_id: {raw_policy_id!r}")
    task = predictor_config.get("feature_policy_task", predictor_config.get("output_task"))
    if not isinstance(task, str) or not task.strip():
        raise ValueError(
            "feature_policy_task (or output_task) is required for the v2 feature policy"
        )
    return TaskEligibleFeaturePolicy(task, target_field=predictor_config.get("feature_policy_target_field"))


def _validate_extraction_alignment(
    instances: list[Instance],
    extractions: list[ExtractionRecord],
    extractor: BaseExtractor,
) -> None:
    """Require one ordered extraction per model-visible input instance.

    Structured-only arms are allowed to have no semantic records because their
    documented representation is empty.  Every arm carrying text, semantic,
    TF-IDF, or embedding features must provide an exact ordered record set;
    silently mapping by instance ID would otherwise drop or duplicate a row.
    """

    expected = [str(instance.instance_id) for instance in instances]
    actual = [str(record.instance_id) for record in extractions]
    if len(actual) != len(set(actual)):
        raise ValueError("Extraction records contain duplicate instance ids")
    if not actual:
        if str(getattr(extractor, "representation_kind", "")) == "structured_only":
            return
        raise ValueError(
            f"{getattr(extractor, 'representation_kind', 'extractor')!r} "
            "must return one extraction record per input instance"
        )
    if actual != expected:
        raise ValueError(
            "Extraction records must contain exactly the input instance ids in input order"
        )


def binary_probability_candidates() -> list[dict[str, Any]]:
    """Return the registered six candidates in canonical order."""

    return [
        {
            "candidate_id": candidate_id,
            "l2_penalty": float(penalty),
            "prediction_kind": "binary_probability",
            "model_family": BINARY_PROBABILITY_MODEL_FAMILY,
        }
        for candidate_id, penalty in zip(
            BINARY_PROBABILITY_CANDIDATE_IDS,
            BINARY_PROBABILITY_L2_PENALTIES,
        )
    ]


def canonical_binary_probability_signature(
    candidate: Mapping[str, Any],
    predictor_config: Mapping[str, Any] | None = None,
) -> str:
    """Canonicalize effective probability parameters for duplicate checks.

    Candidate labels are intentionally excluded: two differently named rows
    with the same effective L2/model/training values are duplicate fits and
    must be rejected rather than treated as six independent candidates.
    """

    config = dict(predictor_config or {})
    effective = {
        "prediction_kind": "binary_probability",
        "model_family": BINARY_PROBABILITY_MODEL_FAMILY,
        "solver": BINARY_PROBABILITY_SOLVER,
        "solver_version": BINARY_PROBABILITY_SOLVER_VERSION,
        "scipy_version": BINARY_PROBABILITY_SCIPY_VERSION,
        "l2_penalty": float(candidate.get("l2_penalty")),
        "learning_rate": float(candidate.get("learning_rate", config.get("learning_rate", 1.0))),
        "max_iter": int(
            candidate.get(
                "max_iter",
                candidate.get(
                    "epochs",
                    config.get("max_iter", config.get("epochs", BINARY_PROBABILITY_MAX_ITER)),
                ),
            )
        ),
        "epsilon": float(candidate.get("epsilon", config.get("epsilon", 1e-12))),
        "gradient_tolerance": float(
            candidate.get("gradient_tolerance", config.get("gradient_tolerance", 1e-6))
        ),
        "objective_tolerance": float(
            candidate.get("objective_tolerance", config.get("objective_tolerance", 1e-12))
        ),
        "max_line_search": int(
            candidate.get("max_line_search", config.get("max_line_search", 50))
        ),
        "max_memory": int(candidate.get("max_memory", config.get("max_memory", 10))),
        "max_function_evaluations": int(
            candidate.get(
                "max_function_evaluations",
                config.get(
                    "max_function_evaluations",
                    BINARY_PROBABILITY_MAX_FUNCTION_EVALUATIONS,
                ),
            )
        ),
    }
    if not math.isfinite(effective["l2_penalty"]) or effective["l2_penalty"] < 0.0:
        raise ValueError("Binary probability l2_penalty must be finite and non-negative")
    if not math.isfinite(effective["learning_rate"]) or effective["learning_rate"] <= 0.0:
        raise ValueError("Binary probability learning_rate must be finite and positive")
    if (
        effective["max_iter"] <= 0
        or not math.isfinite(effective["epsilon"])
        or effective["epsilon"] <= 0.0
        or effective["epsilon"] >= 0.5
    ):
        raise ValueError("Binary probability candidate training parameters are invalid")
    if (
        not math.isfinite(effective["gradient_tolerance"])
        or effective["gradient_tolerance"] <= 0.0
        or not math.isfinite(effective["objective_tolerance"])
        or effective["objective_tolerance"] <= 0.0
        or effective["max_line_search"] <= 0
        or effective["max_memory"] <= 0
        or effective["max_function_evaluations"] < 0
    ):
        raise ValueError("Binary probability solver settings are invalid")
    return json.dumps(effective, sort_keys=True, separators=(",", ":"))


def binary_probability_candidate_signatures() -> list[str]:
    """Return deterministic signatures for the effective six candidates."""

    return [canonical_binary_probability_signature(candidate) for candidate in binary_probability_candidates()]


def resolve_binary_probability_candidates(
    predictor_config: Mapping[str, Any] | None = None,
    selection_config: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Resolve and validate the fixed probability inventory.

    A config may repeat the registered penalties for auditability, but no
    second effective axis is accepted.  In particular ``log_target`` and MLP
    settings are rejected rather than silently producing duplicate binary
    fits.
    """

    config = dict(predictor_config or {})
    if config and not is_binary_probability_config(config):
        raise ValueError("Probability candidates require a binary probability predictor")
    forbidden = {
        name for name in ("log_target", "signed_target", "hidden_dim", "activation") if name in config
    }
    if forbidden:
        raise ValueError(
            "Binary probability candidates have no architecture/log-target axis: "
            f"{sorted(forbidden)}"
        )
    configured = config.get("candidate_grid", config.get("search_space"))
    if configured is None and isinstance(selection_config, Mapping):
        configured = selection_config.get("candidate_grid", selection_config.get("search_space"))
    if configured is not None:
        if isinstance(configured, list):
            if len(configured) != len(BINARY_PROBABILITY_L2_PENALTIES) or not all(
                isinstance(row, Mapping) for row in configured
            ):
                raise ValueError("Binary probability candidate_grid must contain six mappings")
            supplied = [
                {
                    "candidate_id": row.get("candidate_id", row.get("id")),
                    "l2_penalty": row.get("l2_penalty"),
                }
                for row in configured
            ]
            if [row["candidate_id"] for row in supplied] != list(
                BINARY_PROBABILITY_CANDIDATE_IDS
            ) or [float(row["l2_penalty"]) for row in supplied] != list(
                BINARY_PROBABILITY_L2_PENALTIES
            ):
                raise ValueError("Binary probability candidate_grid must use the registered six candidates")
            signatures = [
                canonical_binary_probability_signature(row, config) for row in supplied
            ]
            if len(signatures) != len(set(signatures)):
                raise ValueError("Binary probability candidate signatures must be unique")
            return binary_probability_candidates()
        if not isinstance(configured, Mapping):
            raise ValueError("Binary probability candidate_grid must be a mapping")
        unknown = set(configured) - {"l2_penalty", "candidate_ids"}
        if unknown:
            raise ValueError(
                "Binary probability candidate_grid has unsupported fields: "
                f"{sorted(unknown)}"
            )
        if "l2_penalty" in configured:
            values = [float(value) for value in configured["l2_penalty"]]
            if values != list(BINARY_PROBABILITY_L2_PENALTIES):
                raise ValueError("Binary probability l2_penalty grid must use the six registered values")
        if "candidate_ids" in configured and list(configured["candidate_ids"]) != list(
            BINARY_PROBABILITY_CANDIDATE_IDS
        ):
            raise ValueError("Binary probability candidate IDs must use the registered order")
    candidates = binary_probability_candidates()
    signatures = [
        canonical_binary_probability_signature(candidate, config)
        for candidate in candidates
    ]
    if len(signatures) != len(set(signatures)):
        raise ValueError("Binary probability candidate signatures must be unique")
    return candidates


# Short aliases make the fixed inventory easy to discover from focused tests
# and downstream profile builders without changing the canonical API above.
fixed_binary_probability_candidates = binary_probability_candidates
resolve_binary_probability_candidate_grid = resolve_binary_probability_candidates
BINARY_PROBABILITY_CANDIDATES = tuple(binary_probability_candidates())


def default_search_space(
    extractor_config: dict[str, Any],
    predictor_config: dict[str, Any],
    *,
    fixed_tfidf_width: bool = False,
) -> dict[str, list[Any]]:
    """Return the small coarse grid used when an arm does not declare one."""

    if is_binary_probability_config(predictor_config):
        # Candidate IDs are attached by ``select_from_splits``; the generic
        # grid API exposes only the one varying effective parameter.
        return {"l2_penalty": list(BINARY_PROBABILITY_L2_PENALTIES)}

    space: dict[str, list[Any]] = {
        "l2_penalty": [5e-5, 5e-4, 5e-3],
        "log_target": [False, True],
    }
    if bool(predictor_config.get("signed_target", False)):
        # Exponentiation is not meaningful for signed excess returns.  Keep
        # the default grid useful when a signed arm enables validation
        # selection, rather than generating candidates that training must
        # reject.
        space["log_target"] = [False]
    extractor_type = str(extractor_config.get("extractor", ""))
    wrapped_type = str(extractor_config.get("wrapped_extractor", {}).get("extractor", ""))
    if extractor_type == "tfidf" or wrapped_type == "tfidf":
        space["max_features"] = (
            [FAIR_GRID_TFIDF_MAX_FEATURES]
            if fixed_tfidf_width
            else [200, 1000]
        )
    model_class = str(predictor_config.get("model_class", ""))
    if model_class == "mlp" or predictor_config.get("predictor") in {"mlp", "quantile_mlp"}:
        space["hidden_dim"] = [8, 16]
    return space


def _selection_config_for_arm(
    selection_config: dict[str, Any] | None,
    arm_id: str,
) -> dict[str, Any]:
    config = copy.deepcopy(selection_config or {})
    per_arm = config.pop("per_arm", {})
    if per_arm and not isinstance(per_arm, dict):
        raise ValueError("selection.per_arm must be a mapping")
    arm_override = per_arm.get(arm_id, {}) if isinstance(per_arm, dict) else {}
    if arm_override and not isinstance(arm_override, dict):
        raise ValueError(f"selection.per_arm.{arm_id} must be a mapping")
    merged = config
    merged.update(copy.deepcopy(arm_override))
    return merged


def resolve_search_space(
    extractor_config: dict[str, Any],
    predictor_config: dict[str, Any],
    selection_config: dict[str, Any] | None = None,
) -> dict[str, list[Any]]:
    """Resolve a default or per-arm declarative search space."""

    if is_binary_probability_config(predictor_config):
        config = selection_config or {}
        explicit = config.get("search_space")
        if explicit is not None:
            if not isinstance(explicit, Mapping):
                raise ValueError("selection.search_space must be a mapping")
            # Per-arm wrappers are allowed only when they resolve to the same
            # registered L2 inventory.  This avoids a hidden duplicate axis.
            candidate_space: Any = explicit
            if "default" in explicit:
                candidate_space = explicit["default"]
            arm_id = str(extractor_config["extractor_id"])
            if arm_id in explicit:
                candidate_space = explicit[arm_id]
            if not isinstance(candidate_space, Mapping):
                raise ValueError("Binary probability search_space must be a mapping")
            unknown = set(candidate_space) - {"l2_penalty"}
            if unknown:
                raise ValueError(
                    "Binary probability search_space has unsupported fields: "
                    f"{sorted(unknown)}"
                )
            values = candidate_space.get("l2_penalty", BINARY_PROBABILITY_L2_PENALTIES)
            if [float(value) for value in values] != list(BINARY_PROBABILITY_L2_PENALTIES):
                raise ValueError(
                    "Binary probability search_space must use the six registered l2_penalty values"
                )
        return {"l2_penalty": list(BINARY_PROBABILITY_L2_PENALTIES)}

    arm_id = str(extractor_config["extractor_id"])
    config = selection_config or {}
    per_arm = config.get("per_arm", {})
    arm_override = per_arm.get(arm_id, {}) if isinstance(per_arm, dict) else {}
    fixed_tfidf_width = _fixed_tfidf_width(
        extractor_config,
        config,
        arm_override if isinstance(arm_override, dict) else {},
    )
    space = default_search_space(
        extractor_config,
        predictor_config,
        fixed_tfidf_width=fixed_tfidf_width,
    )
    explicit = config.get("search_space")
    if explicit is not None:
        if not isinstance(explicit, dict) or not explicit:
            raise ValueError("selection.search_space must be a non-empty mapping")
        if set(explicit).issubset(set(_PARAMETER_ORDER) | _FIXED_SELECTION_FIELDS):
            # ``signed_target`` is a fixed predictor contract for signed
            # returns, not a fitted candidate axis.  Keep accepting it in an
            # explicit opt-in grid, but validate it against the predictor and
            # remove it before candidate enumeration.  This lets a declared
            # six-value L2 grid reach the selector while preserving the
            # historical three-value default when no grid is declared.
            if "signed_target" in explicit:
                values = explicit["signed_target"]
                expected = bool(predictor_config.get("signed_target", False))
                if (
                    not isinstance(values, list)
                    or len(values) != 1
                    or not isinstance(values[0], bool)
                    or values[0] is not expected
                ):
                    raise ValueError(
                        "selection.search_space.signed_target must contain the "
                        "predictor's fixed boolean value"
                    )
            space = {
                name: copy.deepcopy(values)
                for name, values in explicit.items()
                if name in _PARAMETER_ORDER
            }
        else:
            if "default" in explicit:
                default_values = explicit["default"]
                if not isinstance(default_values, dict):
                    raise ValueError("selection.search_space.default must be a mapping")
                space = copy.deepcopy(default_values)
            if arm_id in explicit:
                arm_values = explicit[arm_id]
                if not isinstance(arm_values, dict):
                    raise ValueError(f"selection.search_space.{arm_id} must be a mapping")
                space.update(copy.deepcopy(arm_values))
    if per_arm:
        if not isinstance(per_arm, dict):
            raise ValueError("selection.per_arm must be a mapping")
        override = per_arm.get(arm_id, {})
        if not isinstance(override, dict):
            raise ValueError(f"selection.per_arm.{arm_id} must be a mapping")
        override_space = override.get("search_space", override)
        if not isinstance(override_space, dict):
            raise ValueError(f"selection.per_arm.{arm_id}.search_space must be a mapping")
        space.update(
            {
                name: copy.deepcopy(values)
                for name, values in override_space.items()
                if name in _PARAMETER_ORDER
            }
        )
    if fixed_tfidf_width and _is_tfidf_config(extractor_config):
        values = space.get("max_features")
        if values is not None and any(
            int(value) != FAIR_GRID_TFIDF_MAX_FEATURES for value in values
        ):
            raise ValueError(
                "The fair grid fixes TF-IDF max_features at "
                f"{FAIR_GRID_TFIDF_MAX_FEATURES}; explicit width candidates "
                "are not permitted"
            )
        space["max_features"] = [FAIR_GRID_TFIDF_MAX_FEATURES]
    unknown = set(space) - set(_PARAMETER_ORDER)
    if unknown:
        raise ValueError(f"Unsupported selection hyperparameters: {sorted(unknown)}")
    resolved: dict[str, list[Any]] = {}
    for name in _PARAMETER_ORDER:
        if name not in space:
            continue
        values = space[name]
        if not isinstance(values, list) or not values:
            raise ValueError(f"Search values for {name} must be a non-empty list")
        resolved[name] = list(values)
    return resolved


def _is_tfidf_config(extractor_config: Mapping[str, Any]) -> bool:
    """Return whether an extractor or its shuffled wrapper is TF-IDF."""

    return str(extractor_config.get("extractor", "")) == "tfidf" or str(
        extractor_config.get("wrapped_extractor", {}).get("extractor", "")
    ) == "tfidf"


def _fixed_tfidf_width(
    extractor_config: Mapping[str, Any],
    selection_config: Mapping[str, Any],
    arm_override: Mapping[str, Any],
) -> bool:
    """Detect only the new explicitly marked fair-grid profile.

    Historical configs retain their two-width search and their recorded
    reports.  A new config opts into the fixed-width contract by naming the
    profile or setting ``tfidf_max_features`` to the registered width.
    """

    if not _is_tfidf_config(extractor_config):
        return False
    sources = (extractor_config, selection_config, arm_override)
    for source in sources:
        if source.get("fair_grid") is True:
            return True
        if source.get("selection_profile") == FAIR_GRID_PROFILE:
            return True
        if source.get("tfidf_max_features") == FAIR_GRID_TFIDF_MAX_FEATURES:
            return True
    return False


def enumerate_candidates(search_space: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Expand a grid in a stable order and reject duplicate candidates."""

    names = [name for name in _PARAMETER_ORDER if name in search_space]
    candidates = [
        dict(zip(names, values))
        for values in itertools.product(*(search_space[name] for name in names))
    ]
    canonical = [json.dumps(candidate, sort_keys=True, separators=(",", ":")) for candidate in candidates]
    if len(canonical) != len(set(canonical)):
        raise ValueError("Search space contains duplicate candidates")
    return candidates


def apply_hyperparameters(
    extractor_config: dict[str, Any],
    predictor_config: dict[str, Any],
    hyperparameters: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply a candidate to copies of the arm's extractor and predictor configs."""

    extractor = copy.deepcopy(extractor_config)
    predictor = copy.deepcopy(predictor_config)
    probability_config = is_binary_probability_config(predictor)
    if probability_config:
        unsupported = set(hyperparameters) - {
            "l2_penalty",
            "candidate_id",
            "prediction_kind",
            "model_family",
        }
        if unsupported:
            raise ValueError(
                "Binary probability candidates vary only l2_penalty; "
                f"unsupported fields: {sorted(unsupported)}"
            )
    for name, value in hyperparameters.items():
        if probability_config and name in {
            "candidate_id",
            "prediction_kind",
            "model_family",
        }:
            continue
        if name == "l2_penalty":
            value = float(value)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("l2_penalty candidates must be finite and nonnegative")
            predictor[name] = value
        elif name == "log_target":
            if probability_config:
                raise ValueError("log_target is not a binary probability candidate axis")
            if not isinstance(value, bool):
                raise ValueError("log_target candidates must be booleans")
            if value and bool(predictor.get("signed_target", False)):
                raise ValueError("log_target is incompatible with signed_target")
            predictor[name] = value
        elif name == "hidden_dim":
            if probability_config:
                raise ValueError("hidden_dim is not a binary probability candidate axis")
            model_class = predictor.get("model_class")
            if model_class != "mlp" and predictor.get("predictor") not in {
                "mlp",
                "quantile_mlp",
            }:
                raise ValueError("hidden_dim is only valid for MLP predictors")
            value = int(value)
            if value <= 0:
                raise ValueError("hidden_dim candidates must be positive")
            predictor[name] = value
        elif name == "max_features":
            value = int(value)
            if value <= 0:
                raise ValueError("max_features candidates must be positive")
            if (
                value != FAIR_GRID_TFIDF_MAX_FEATURES
                and (
                    extractor.get("fair_grid") is True
                    or extractor.get("selection_profile") == FAIR_GRID_PROFILE
                )
            ):
                raise ValueError(
                    "The fair grid fixes TF-IDF max_features at "
                    f"{FAIR_GRID_TFIDF_MAX_FEATURES}"
                )
            if extractor.get("extractor") == "tfidf":
                extractor[name] = value
            elif extractor.get("extractor") == "shuffled_text" and isinstance(
                extractor.get("wrapped_extractor"), dict
            ) and extractor["wrapped_extractor"].get("extractor") == "tfidf":
                extractor["wrapped_extractor"][name] = value
            else:
                raise ValueError("max_features is only valid for TF-IDF arms")
        else:
            raise ValueError(f"Unsupported hyperparameter: {name}")
    return extractor, predictor


def fit_arm(
    train_instances: list[Instance],
    extractor_config: dict[str, Any],
    predictor_config: dict[str, Any],
    hyperparameters: dict[str, Any],
    *,
    seed: int,
    val_instances: list[Instance] | None = None,
    refit_on_train_val: bool = False,
    cache_store: CacheStore | None = None,
    optimizer_config: dict[str, Any] | None = None,
    extractor_override: BaseExtractor | None = None,
) -> FittedArm:
    """Fit one candidate, optionally using validation only after selection."""

    if refit_on_train_val and val_instances is None:
        raise ValueError("val_instances are required when refit_on_train_val is true")
    fit_instances = list(train_instances)
    if refit_on_train_val:
        fit_instances.extend(val_instances or [])
    extractor_cfg, predictor_cfg = apply_hyperparameters(
        extractor_config, predictor_config, hyperparameters
    )
    predictor_cfg.setdefault("seed", seed)
    # Reject an unknown opt-in before constructing or running an extractor.
    feature_policy = _resolve_feature_policy(predictor_cfg)
    extractor = extractor_override if extractor_override is not None else build_extractor(
        extractor_cfg,
        cache_store=cache_store,
        optimizer_config=optimizer_config,
    )
    extractor.fit(fit_instances)
    fit_extractions = extractor.extract_all(fit_instances)
    _validate_extraction_alignment(fit_instances, fit_extractions, extractor)
    interactions = bool(predictor_cfg.get("interactions", False))
    feature_state: TaskFeatureState | None = None
    if feature_policy is None:
        table, vectorizer = build_feature_table(
            fit_instances,
            fit_extractions,
            interactions=interactions,
            context_fields=predictor_cfg.get("context_fields"),
        )
    else:
        # The vocabulary/state is fitted on the original train split only.
        # When refit_on_train_val is requested, the already-frozen state is
        # reused to transform the additional model-fitting rows.
        # A structured-only extractor normally emits one empty record per
        # instance, but the public alignment contract also permits it to
        # represent the empty extraction set.  Preserve that valid case
        # instead of indexing an empty map by every train instance.
        if fit_extractions:
            fit_extraction_map = {record.instance_id: record for record in fit_extractions}
            train_extractions = [
                fit_extraction_map[instance.instance_id] for instance in train_instances
            ]
        else:
            train_extractions = []
        feature_state = feature_policy.fit(
            train_instances,
            train_extractions,
            interactions=interactions,
        )
        table, vectorizer = build_feature_table(
            fit_instances,
            fit_extractions,
            interactions=interactions,
            feature_policy=feature_policy,
            feature_state=feature_state,
        )
    output_policy = resolve_target_domain_policy(
        predictor_cfg,
        task=predictor_cfg.get("output_task"),
        instances=fit_instances,
    )
    # Resolve and validate the opt-in domain before fitting, so an unknown
    # StockNet historical contract cannot produce an apparently usable
    # checkpoint that only fails once validation scoring begins.
    if is_binary_probability_config(predictor_cfg):
        predictor_cfg.setdefault("prediction_kind", "binary_probability")
        predictor_cfg.setdefault("model_family", BINARY_PROBABILITY_MODEL_FAMILY)
        model, artifact = train_binary_probability_model(table, predictor_cfg)
    else:
        model, artifact = train_quantile_model(table, predictor_cfg)
    if output_policy is not None:
        artifact.parameters["output_policy"] = output_policy.identity()
    feature_policy_identity: dict[str, Any] | None = None
    feature_policy_config_identity: dict[str, Any] | None = None
    if feature_policy is not None and feature_state is not None:
        source_config_identity = {
            "extractor_config": copy.deepcopy(extractor_cfg),
            "predictor_config": copy.deepcopy(predictor_cfg),
        }
        feature_policy_identity = policy_config_identity(
            {"predictor_id": predictor_cfg.get("predictor_id")},
            task=feature_policy.task_id,
            state=feature_state,
            source_config_identity=source_config_identity,
        )
        feature_policy_config_identity = policy_config_identity(
            predictor_cfg,
            task=feature_policy.task_id,
            state=feature_state,
            source_config_identity=source_config_identity,
        )
        model_fit_scope = "train_val" if refit_on_train_val else "train"
        model_fit_hashes = model_fit_provenance(
            table,
            extractions=fit_extractions,
        )
        attach_feature_policy_artifact(
            artifact,
            state_payload=feature_state.to_dict(),
            identity=feature_policy_identity,
            config_identity=feature_policy_config_identity,
            model_fit_split=model_fit_scope,
            refit_on_train_val=refit_on_train_val,
            model_fit_row_id_hash=model_fit_hashes["model_fit_row_id_hash"],
            model_fit_input_hash=model_fit_hashes["model_fit_input_hash"],
        )
    return FittedArm(
        model=model,
        vectorizer=vectorizer,
        artifact=artifact,
        extractor=extractor,
        extractor_config=extractor_cfg,
        predictor_config=predictor_cfg,
        feature_policy=feature_policy,
        feature_policy_state=feature_state,
        feature_policy_identity=feature_policy_identity,
        feature_policy_config_identity=feature_policy_config_identity,
    )


def predict_arm(
    fitted: FittedArm,
    instances: list[Instance],
    *,
    seed: int,
) -> tuple[list[PredictionRecord], list[ExtractionRecord]]:
    """Extract and predict a split with a fitted arm."""

    extractions = fitted.extractor.extract_all(instances)
    _validate_extraction_alignment(instances, extractions, fitted.extractor)
    interactions = bool(fitted.predictor_config.get("interactions", False))
    if fitted.feature_policy is None and fitted.feature_policy_state is not None:
        raise ValueError("Fitted arm has feature-policy state without its policy")
    if fitted.feature_policy is None:
        table, _ = build_feature_table(
            instances,
            extractions,
            vectorizer=fitted.vectorizer,
            interactions=interactions,
            context_fields=fitted.predictor_config.get("context_fields"),
        )
    else:
        if fitted.feature_policy_state is None:
            raise ValueError("Fitted arm is missing feature-policy state")
        table, _ = build_feature_table(
            instances,
            extractions,
            interactions=interactions,
            feature_policy=fitted.feature_policy,
            feature_state=fitted.feature_policy_state,
        )
    prediction_kind = str(fitted.predictor_config.get("prediction_kind", "quantile"))
    if prediction_kind == "binary_probability":
        if not hasattr(fitted.model, "predict_probability"):
            raise ValueError("Binary probability arm requires predict_probability model API")
        raw_predictions = fitted.model.predict_probability(table.matrix)
    else:
        raw_predictions = fitted.model.predict(table.matrix)
    output_policy = resolve_target_domain_policy(
        fitted.predictor_config,
        task=fitted.predictor_config.get("output_task"),
        instances=instances,
    )
    if prediction_kind == "binary_probability":
        if output_policy is None:
            predictions = raw_predictions
            projection_counts = None
        else:
            predictions, projection_counts, _ = project_probability_vector(
                raw_predictions, output_policy
            )
        records = build_probability_records(
            feature_table=table,
            probabilities=predictions,
            predictor_id=str(fitted.predictor_config["predictor_id"]),
            seed=seed,
            raw_probabilities=(raw_predictions if output_policy is not None else None),
            output_policy=output_policy,
            projection_counts=projection_counts,
        )
        return records, extractions
    if output_policy is None:
        predictions = raw_predictions
        projection_counts = None
    else:
        predictions, projection_counts, _ = project_prediction_matrix(
            raw_predictions, output_policy
        )
    records = build_prediction_records(
        feature_table=table,
        predictions=predictions,
        predictor_id=str(fitted.predictor_config["predictor_id"]),
        seed=seed,
        raw_predictions=(raw_predictions if output_policy is not None else None),
        output_policy=output_policy,
        projection_counts=projection_counts,
    )
    return records, extractions


def predictive_pinball_loss(
    instances: list[Instance], records: list[PredictionRecord]
) -> float:
    """Mean pinball loss in demand units, regardless of the model target scale."""

    targets = {
        (instance.instance_id, str(target["sku_id"])): float(target["realized_demand"])
        for instance in instances
        for target in instance.uncertainty_targets["sku_targets"]
    }
    losses: list[float] = []
    for record in records:
        target = targets[(record.instance_id, record.sku_id)]
        for name, quantile in (("q10", 0.10), ("q50", 0.50), ("q90", 0.90)):
            error = target - float(record.quantiles[name])
            losses.append(max(quantile * error, (quantile - 1.0) * error))
    if not losses:
        raise ValueError("Cannot score an empty validation split")
    return float(np.mean(losses))


def predictive_brier_loss(
    instances: Sequence[Instance], records: Sequence[PredictionRecord]
) -> float:
    """Return mean squared error for explicit binary event probabilities."""

    targets = {
        (instance.instance_id, str(target["sku_id"])): target.get(
            "realized_risk_event", target.get("realized_demand")
        )
        for instance in instances
        for target in instance.uncertainty_targets["sku_targets"]
    }
    losses: list[float] = []
    for record in records:
        if getattr(record, "prediction_kind", None) != "binary_probability":
            raise ValueError("Brier loss requires binary probability records")
        target_raw = targets.get((record.instance_id, record.sku_id))
        if target_raw is None:
            raise ValueError(
                f"Missing binary target for ({record.instance_id!r}, {record.sku_id!r})"
            )
        target = float(target_raw)
        if not math.isfinite(target) or target not in {0.0, 1.0}:
            raise ValueError("Brier targets must be finite binary event labels")
        probability = float(record.probability)
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("Brier probabilities must lie in [0, 1]")
        losses.append((probability - target) ** 2)
    if not losses:
        raise ValueError("Cannot score an empty validation split")
    result = float(np.mean(losses))
    if not math.isfinite(result):
        raise ValueError("Brier loss is non-finite")
    return result


# The short metric alias is useful to report builders while keeping the
# descriptive function name used by the protocol.
brier_loss = predictive_brier_loss


COUPLED_MEAN_VARIANCE_OPTIMIZERS = frozenset(
    {"mean_variance_portfolio", "continuous_mean_variance", "mean_variance"}
)
"""Optimizer ids whose records repeat one decision event's result per asset."""

COUPLED_MNL_ASSORTMENT_OPTIMIZERS = frozenset({"mnl_assortment"})
"""Optimizer ids whose records repeat one assortment's result per product."""

COUPLED_EVENT_OPTIMIZERS = (
    COUPLED_MEAN_VARIANCE_OPTIMIZERS | COUPLED_MNL_ASSORTMENT_OPTIMIZERS
)
"""Every optimizer whose record is a copy of a group result, not its own event."""


def decision_event_keys(
    instances: Sequence[Instance], optimizer_config: Mapping[str, Any]
) -> list[str] | None:
    """Return one decision-event key per instance, or ``None`` when unneeded.

    A mean-variance portfolio solves one decision per trading day and writes
    that day's result onto every asset row, and an MNL assortment solves one
    shelf per category-period and writes it onto every candidate product's row.
    A mean over rows would then weight an event by how many rows it held.
    Every other configured optimizer scores each instance on its own items,
    where the record already is the event, and this returns ``None`` so callers
    take the plain mean.
    """

    optimizer_type = optimizer_config.get(
        "optimizer", optimizer_config.get("optimizer_id", "newsvendor_saa")
    )
    if optimizer_type not in COUPLED_EVENT_OPTIMIZERS:
        return None
    coupling_key = optimizer_config.get("coupling_key", "coupling_key")
    if coupling_key is None:
        return ["all-instances"] * len(instances)
    key = str(coupling_key)
    return [str(instance.optimization_metadata[key]) for instance in instances]


def decision_records(
    instances: list[Instance],
    predictions: list[PredictionRecord],
    optimizer_config: dict[str, Any],
    *,
    seed: int,
) -> list[DecisionRecord]:
    """Run the full configured optimizer and return instance-level regret."""

    prediction_map = prediction_records_by_instance(predictions)
    optimizer_type = optimizer_config.get(
        "optimizer", optimizer_config.get("optimizer_id", "newsvendor_saa")
    )
    if optimizer_type in {
        "mean_variance_portfolio",
        "continuous_mean_variance",
        "mean_variance",
    }:
        coupling_key = optimizer_config.get("coupling_key", "coupling_key")
        return coupled_mean_variance_decisions(
            instances,
            prediction_map,
            optimizer_config,
            coupling_key=None if coupling_key is None else str(coupling_key),
        )
    if optimizer_type in COUPLED_MNL_ASSORTMENT_OPTIMIZERS:
        coupling_key = optimizer_config.get("coupling_key", "coupling_key")
        return coupled_mnl_assortment_decisions(
            instances,
            prediction_map,
            optimizer_config,
            coupling_key=None if coupling_key is None else str(coupling_key),
        )
    if optimizer_type == "threshold_act_wait":
        return _act_wait_decisions(instances, prediction_map, optimizer_config)
    if optimizer_type == "budget_knapsack":
        coupling_key = optimizer_config.get("coupling_key")
        return coupled_knapsack_decisions(
            instances,
            prediction_map,
            optimizer_config,
            coupling_key=None if coupling_key is None else str(coupling_key),
        )
    probabilities = tuple(float(item) for item in optimizer_config["scenario_probabilities"])
    decisions: list[DecisionRecord] = []
    for instance in instances:
        params = sku_params(instance)
        scenarios = scenarios_from_predictions(prediction_map[instance.instance_id], probabilities)
        solution = solve_capacitated_newsvendor(
            sku_params=params,
            scenarios_by_sku=scenarios,
            capacity=float(instance.optimization_metadata["capacity"]),
        )
        oracle = saa_oracle_solution(
            instance,
            n_scenarios=int(optimizer_config.get("oracle_n_scenarios", 200)),
            seed=seed,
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
                optimizer_id=str(optimizer_config["optimizer_id"]),
                orders_by_sku={sku_id: float(value) for sku_id, value in solution.orders.items()},
                objective_value=float(solution.objective_value),
                realized_profit=float(realized_total),
                regret=float(oracle_total - realized_total),
            )
        )
    return decisions


def _portfolio_instance_asset(instance: Instance) -> str:
    """Return the single asset represented by a StockNet portfolio row."""

    return portfolio_asset(instance)


def _portfolio_group_parameters(
    group: list[Instance], optimizer_config: Mapping[str, Any]
) -> dict[str, Any]:
    """Assemble one full portfolio's parameters from its per-asset instances.

    The assembly itself lives in
    :mod:`textpredopt.structures.portfolio_inputs`, which the conformance
    evaluator also calls, so the decision the runner takes and the decision the
    gate audits are built from the same numbers.
    """

    return portfolio_group_parameters(group, optimizer_config)


def _portfolio_group_summaries(
    group: list[Instance], prediction_map: Mapping[str, list[PredictionRecord]]
) -> tuple[dict[str, float], dict[str, float]]:
    """Return predicted q50 returns and realized returns for one group."""

    predicted: dict[str, float] = {}
    realized: dict[str, float] = {}
    for instance in group:
        item_ids = {_portfolio_instance_asset(instance)}
        records = prediction_map.get(instance.instance_id, [])
        for asset in item_ids:
            matches = [record for record in records if str(record.sku_id) == str(asset)]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected exactly one prediction for portfolio asset {asset!r}"
                )
            value = float(matches[0].quantiles["q50"])
            if not math.isfinite(value):
                raise ValueError(f"Predicted return for {asset!r} must be finite")
            if asset in predicted:
                raise ValueError(f"Duplicate predicted return for portfolio asset: {asset}")
            predicted[str(asset)] = value
        for target in instance.uncertainty_targets.get("sku_targets", []):
            asset = str(target["sku_id"])
            if asset in realized:
                raise ValueError(f"Duplicate realized return for portfolio asset: {asset}")
            outcome = target.get("realized_demand", target.get("realized_return"))
            if outcome is None:
                raise ValueError(f"Realized return for {asset!r} is missing")
            value = float(outcome)
            if not math.isfinite(value):
                raise ValueError(f"Realized return for {asset!r} must be finite")
            realized[asset] = value
    if set(predicted) != set(realized):
        raise ValueError("Predicted and realized portfolio assets do not match")
    return predicted, realized


def coupled_mean_variance_decisions(
    instances: list[Instance],
    prediction_map: Mapping[str, list[PredictionRecord]],
    optimizer_config: Mapping[str, Any],
    *,
    coupling_key: str | None,
) -> list[DecisionRecord]:
    """Solve one continuous portfolio per group and emit aligned records.

    There is one record for every input instance (asset), in the original
    order.  Every record carries the full portfolio weight vector and the same
    full portfolio objective, realized objective, and hindsight regret.  This
    lets report aggregation collapse records by coupling key without
    accidentally decomposing covariance cross-terms or turnover penalties.
    """

    structure = MeanVariancePortfolioStructure()
    records: dict[str, DecisionRecord] = {}
    for group in coupled_instance_groups(instances, coupling_key):
        parameters = _portfolio_group_parameters(group, optimizer_config)
        predicted, realized = _portfolio_group_summaries(group, prediction_map)
        solution = structure.solve(predicted, parameters)
        oracle = structure.oracle(realized, parameters)
        realized_value = structure.realized_objective(solution, realized, parameters)
        oracle_value = structure.realized_objective(oracle, realized, parameters)
        regret = float(oracle_value - realized_value)
        for instance in group:
            if instance.instance_id in records:
                raise ValueError(f"Duplicate portfolio instance: {instance.instance_id}")
            records[instance.instance_id] = DecisionRecord(
                instance_id=instance.instance_id,
                optimizer_id=str(
                    optimizer_config.get("optimizer_id", "mean_variance_portfolio")
                ),
                orders_by_sku={
                    asset: float(value) for asset, value in solution.weights.items()
                },
                objective_value=float(solution.objective_value),
                realized_profit=float(realized_value),
                regret=regret,
            )
    return [records[instance.instance_id] for instance in instances]


def _assortment_group_summaries(
    group: list[Instance], prediction_map: Mapping[str, list[PredictionRecord]]
) -> tuple[dict[str, float], dict[str, float]]:
    """Return predicted and realized attraction weights for one assortment.

    The predicted weight is the ``q50`` point forecast. An attraction weight
    enters the objective through a shared denominator, so no quantile of the
    weight is the correct plug-in for the expected revenue of an assortment,
    and there is no critical fractile to prefer another one: the structure has
    no overage or underage cost. ``q50`` is the median forecast, it is the
    quantile the pinball loss centres on, and it is what the portfolio path
    already substitutes, so the two coupled structures read the predictor the
    same way. The structure clips the value to a positive floor.
    """

    predicted: dict[str, float] = {}
    for instance in group:
        product = assortment_product(instance)
        records = prediction_map.get(instance.instance_id, [])
        matches = [
            record for record in records if str(record.sku_id) == str(product)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one prediction for assortment product {product!r}"
            )
        value = float(matches[0].quantiles["q50"])
        if not math.isfinite(value):
            raise ValueError(f"Predicted attraction for {product!r} must be finite")
        if product in predicted:
            raise ValueError(f"Duplicate predicted attraction for product: {product}")
        predicted[product] = value
    realized = assortment_realized_attractions(group)
    if set(predicted) != set(realized):
        raise ValueError("Predicted and realized assortment products do not match")
    return predicted, realized


def coupled_mnl_assortment_decisions(
    instances: list[Instance],
    prediction_map: Mapping[str, list[PredictionRecord]],
    optimizer_config: Mapping[str, Any],
    *,
    coupling_key: str | None,
) -> list[DecisionRecord]:
    """Solve one assortment per coupled group and emit aligned records.

    There is one record per input instance (candidate product), in the original
    order. Every record carries the whole shelf as its ``orders_by_sku``
    indicator and the same group objective, realized objective and hindsight
    regret, because expected revenue is not separable across products: one
    product's contribution depends on which others are offered beside it.
    Report aggregation collapses these by decision event rather than averaging
    the rows.
    """

    structure = MnlAssortmentStructure()
    records: dict[str, DecisionRecord] = {}
    for group in coupled_instance_groups(instances, coupling_key):
        parameters = assortment_group_parameters(group, optimizer_config)
        predicted, realized = _assortment_group_summaries(group, prediction_map)
        solution = structure.solve(predicted, parameters)
        oracle = structure.oracle(realized, parameters)
        realized_value = structure.realized_objective(solution, realized, parameters)
        oracle_value = structure.realized_objective(oracle, realized, parameters)
        regret = float(oracle_value - realized_value)
        for instance in group:
            if instance.instance_id in records:
                raise ValueError(
                    f"Duplicate assortment instance: {instance.instance_id}"
                )
            records[instance.instance_id] = DecisionRecord(
                instance_id=instance.instance_id,
                optimizer_id=str(
                    optimizer_config.get("optimizer_id", "mnl_assortment")
                ),
                orders_by_sku={
                    product: float(value)
                    for product, value in solution.actions.items()
                },
                objective_value=float(solution.objective_value),
                realized_profit=float(realized_value),
                regret=regret,
            )
    return [records[instance.instance_id] for instance in instances]


def coupled_knapsack_decisions(
    instances: list[Instance],
    prediction_map: dict[str, list[PredictionRecord]],
    optimizer_config: dict[str, Any],
    *,
    coupling_key: str | None,
) -> list[DecisionRecord]:
    """Solve one knapsack per coupled group and attribute regret per instance.

    Each group is solved twice, once on the predicted summaries and once on the
    realized ones, and every instance is then scored on the items it owns. The
    returned records follow the order of ``instances``, not of the groups, so
    the per-instance arrays a report pairs stay aligned with the split.
    """

    structure = BudgetKnapsackStructure()
    records: dict[str, DecisionRecord] = {}
    for group in coupled_instance_groups(instances, coupling_key):
        parameters: dict[str, dict[str, Any]] = {}
        predicted: dict[str, float] = {}
        realized: dict[str, float] = {}
        for instance in group:
            for item_id, item_parameters in sku_params(instance).items():
                if item_id in parameters:
                    raise ValueError(f"Duplicate item in coupled group: {item_id}")
                parameters[item_id] = item_parameters
            for record in prediction_map[instance.instance_id]:
                predicted[record.sku_id] = predicted_probability_from_record(record)
            for target in instance.uncertainty_targets["sku_targets"]:
                realized[str(target["sku_id"])] = float(target["realized_risk_event"])
        optimization_parameters = {
            "sku_params": parameters,
            "budget_fraction": float(optimizer_config["budget_fraction"]),
            "cost_precision": int(optimizer_config.get("cost_precision", 1000)),
        }
        solution = structure.solve(predicted, optimization_parameters)
        oracle = structure.oracle(realized, optimization_parameters)
        for instance in group:
            item_parameters = sku_params(instance)
            item_ids = sorted(item_parameters)
            achieved_actions = {
                item_id: solution.actions[item_id] for item_id in item_ids
            }
            oracle_actions = {item_id: oracle.actions[item_id] for item_id in item_ids}
            achieved_solution = BudgetKnapsackSolution(
                actions=achieved_actions,
                objective_value=sum(
                    achieved_actions[item_id]
                    * net_value_if_patched(predicted[item_id], item_parameters[item_id])
                    for item_id in item_ids
                ),
                budget=solution.budget,
                patch_cost=sum(
                    achieved_actions[item_id]
                    * float(item_parameters[item_id]["patch_cost"])
                    for item_id in item_ids
                ),
            )
            oracle_solution = BudgetKnapsackSolution(
                actions=oracle_actions,
                objective_value=0.0,
                budget=oracle.budget,
                patch_cost=sum(
                    oracle_actions[item_id]
                    * float(item_parameters[item_id]["patch_cost"])
                    for item_id in item_ids
                ),
            )
            item_outcomes = {item_id: realized[item_id] for item_id in item_ids}
            achieved_value = structure.realized_objective(
                achieved_solution, item_outcomes, {"sku_params": item_parameters}
            )
            oracle_value = structure.realized_objective(
                oracle_solution, item_outcomes, {"sku_params": item_parameters}
            )
            records[instance.instance_id] = DecisionRecord(
                instance_id=instance.instance_id,
                optimizer_id=optimizer_config["optimizer_id"],
                orders_by_sku=achieved_actions,
                objective_value=float(achieved_solution.objective_value),
                realized_profit=float(achieved_value),
                regret=float(oracle_value - achieved_value),
            )
    return [records[instance.instance_id] for instance in instances]


def _act_wait_decisions(
    instances: list[Instance],
    prediction_map: dict[str, list[PredictionRecord]],
    optimizer_config: dict[str, Any],
) -> list[DecisionRecord]:
    threshold_raw = optimizer_config.get("threshold_override")
    threshold = None if threshold_raw is None else float(threshold_raw)
    decisions: list[DecisionRecord] = []
    for instance in instances:
        params = sku_params(instance)
        predicted = {
            record.sku_id: predicted_probability_from_record(record)
            for record in prediction_map[instance.instance_id]
        }
        actions = solve_threshold_act_wait(
            sku_params=params,
            predicted_probabilities=predicted,
            threshold_override=threshold,
        )
        targets = {
            str(item["sku_id"]): float(item["realized_risk_event"])
            for item in instance.uncertainty_targets["sku_targets"]
        }
        expected_total = 0.0
        realized_total = 0.0
        oracle_total = 0.0
        for sku_id, action in actions.items():
            item = params[sku_id]
            kwargs = {
                "patch_cost": float(item["patch_cost"]),
                "wait_cost": float(item.get("wait_cost", 0.0)),
                "loss_if_exploited": float(item["loss_if_exploited"]),
                "residual_loss_if_patched": float(item["residual_loss_if_patched"]),
            }
            expected_total += expected_cost_for_action(
                action=action, probability=predicted[sku_id], **kwargs
            )
            realized_total += realized_cost_for_action(
                action=action, realized_event=targets[sku_id], **kwargs
            )
            oracle_total += min(
                realized_cost_for_action(action=1.0, realized_event=targets[sku_id], **kwargs),
                realized_cost_for_action(action=0.0, realized_event=targets[sku_id], **kwargs),
            )
        decisions.append(
            DecisionRecord(
                instance_id=instance.instance_id,
                optimizer_id=str(optimizer_config["optimizer_id"]),
                orders_by_sku={sku_id: float(value) for sku_id, value in actions.items()},
                objective_value=float(-expected_total),
                realized_profit=float(-realized_total),
                regret=float(realized_total - oracle_total),
            )
        )
    return decisions


def _validate_criterion(value: Any) -> SelectionCriterion:
    if value not in _CRITERIA:
        raise ValueError("selection criterion must be 'predictive' or 'decision'")
    return value


def select_from_splits(
    *,
    train_instances: list[Instance],
    val_instances: list[Instance],
    extractor_config: dict[str, Any],
    predictor_config: dict[str, Any],
    optimizer_config: dict[str, Any],
    seed: int,
    selection_config: dict[str, Any] | None = None,
    cache_store: CacheStore | None = None,
    fit_observer: Callable[[str, int, dict[str, Any], Exception | None], None] | None = None,
    extractor_override: BaseExtractor | None = None,
) -> SelectionResult:
    """Select independently for one seed/arm using only train and validation.

    ``fit_observer`` is an optional runtime hook for durable candidate ledgers;
    it receives ``attempted`` immediately before each fit, ``failed`` when a
    fit raises, and ``converged`` after the fit returns.  The default remains
    unchanged for callers that do not need fit lifecycle accounting.
    """

    if not train_instances or not val_instances:
        raise ValueError("Selection requires non-empty train and val splits")
    arm_id = str(extractor_config["extractor_id"])
    arm_config = _selection_config_for_arm(selection_config, arm_id)
    criterion = _validate_criterion(arm_config.get("criterion", "decision"))
    refit_on_train_val = bool(arm_config.get("refit_on_train_val", False))
    probability_config = is_binary_probability_config(predictor_config)
    search_space = resolve_search_space(extractor_config, predictor_config, selection_config)
    probability_inventory = (
        resolve_binary_probability_candidates(predictor_config, selection_config)
        if probability_config
        else None
    )
    scores: list[CandidateScore] = []
    fit_options = {"extractor_override": extractor_override} if extractor_override is not None else {}
    candidates = enumerate_candidates(search_space)
    if probability_config and len(candidates) != len(BINARY_PROBABILITY_L2_PENALTIES):
        raise ValueError("Binary probability selection must evaluate exactly six candidates")
    for index, hyperparameters in enumerate(candidates):
        if fit_observer is not None:
            fit_observer("attempted", index, copy.deepcopy(hyperparameters), None)
        try:
            fitted = fit_arm(
                train_instances,
                extractor_config,
                predictor_config,
                hyperparameters,
                seed=seed,
                cache_store=cache_store,
                optimizer_config=optimizer_config,
                **fit_options,
            )
        except Exception as exc:
            if fit_observer is not None:
                fit_observer("failed", index, copy.deepcopy(hyperparameters), exc)
            raise
        if fit_observer is not None:
            fit_observer("converged", index, copy.deepcopy(hyperparameters), None)
        predictions, _ = predict_arm(fitted, val_instances, seed=seed)
        if probability_config:
            predictive = predictive_brier_loss(val_instances, predictions)
            candidate_id = probability_inventory[index]["candidate_id"]
            candidate_signature = canonical_binary_probability_signature(
                probability_inventory[index], predictor_config
            )
            prediction_metric = "brier_loss"
        else:
            predictive = predictive_pinball_loss(val_instances, predictions)
            candidate_id = None
            candidate_signature = None
            prediction_metric = None
        decisions = decision_records(val_instances, predictions, optimizer_config, seed=seed)
        decision = event_weighted_mean(
            [record.regret for record in decisions],
            decision_event_keys(val_instances, optimizer_config),
        )
        scores.append(
            CandidateScore(
                hyperparameters=copy.deepcopy(hyperparameters),
                predictive=predictive,
                decision=decision,
                candidate_id=candidate_id,
                candidate_signature=candidate_signature,
                prediction_metric=prediction_metric,
                feature_policy_identity=(
                    copy.deepcopy(fitted.feature_policy_identity)
                    if fitted.feature_policy_identity is not None
                    else None
                ),
                feature_policy_config_identity=copy.deepcopy(
                    fitted.feature_policy_config_identity
                )
                if fitted.feature_policy_config_identity
                is not None
                else None,
            )
        )
    selected_by: dict[str, dict[str, Any]] = {}
    selected_scores: dict[str, dict[str, float]] = {}
    for selection_criterion in _CRITERIA:
        selected = min(scores, key=lambda item: getattr(item, selection_criterion))
        selected_hyperparameters = copy.deepcopy(selected.hyperparameters)
        if probability_config:
            selected_hyperparameters.update(
                {
                    "candidate_id": selected.candidate_id,
                    "prediction_kind": "binary_probability",
                    "model_family": BINARY_PROBABILITY_MODEL_FAMILY,
                }
            )
        selected_by[selection_criterion] = selected_hyperparameters
        selected_scores[selection_criterion] = {
            "predictive": float(selected.predictive),
            "decision": float(selected.decision),
        }
    policy_identities = [
        candidate.feature_policy_identity
        for candidate in scores
        if candidate.feature_policy_identity is not None
    ]
    policy_config_identities = [
        candidate.feature_policy_config_identity
        for candidate in scores
        if candidate.feature_policy_config_identity is not None
    ]
    result_policy_identity: dict[str, Any] | None = None
    result_policy_config_identity: dict[str, Any] | None = None
    if policy_identities:
        # Each candidate carries the source extractor/predictor identity and
        # the exact frozen state digest.  Keep every identity because an
        # extractor candidate can legitimately alter semantic coordinates.
        result_policy_identity = {
            "per_candidate": {
                str(candidate.candidate_id or index): copy.deepcopy(identity)
                for index, (candidate, identity) in enumerate(
                    (candidate, candidate.feature_policy_identity)
                    for candidate in scores
                    if candidate.feature_policy_identity is not None
                )
            }
        }
        if policy_config_identities:
            result_policy_config_identity = {
                "per_candidate": {
                    str(candidate.candidate_id or index): copy.deepcopy(identity)
                    for index, (candidate, identity) in enumerate(
                        (candidate, candidate.feature_policy_config_identity)
                        for candidate in scores
                        if candidate.feature_policy_config_identity is not None
                    )
                }
            }
    return SelectionResult(
        arm_id=arm_id,
        seed=seed,
        primary_criterion=criterion,
        selected_by_criterion=selected_by,
        selected_scores=selected_scores,
        candidates=scores,
        refit_on_train_val=refit_on_train_val,
        prediction_kind=("binary_probability" if probability_config else "quantile"),
        prediction_metric=("brier_loss" if probability_config else "mean_pinball_loss"),
        candidate_ids=(
            [str(candidate.candidate_id) for candidate in scores]
            if probability_config
            else None
        ),
        candidate_signatures=(
            [str(candidate.candidate_signature) for candidate in scores]
            if probability_config
            else None
        ),
        feature_policy_identity=result_policy_identity,
        feature_policy_config_identity=result_policy_config_identity,
    )


def select_hyperparameters(
    provider: BaseProvider,
    *,
    extractor_config: dict[str, Any],
    predictor_config: dict[str, Any],
    optimizer_config: dict[str, Any],
    seed: int,
    selection_config: dict[str, Any] | None = None,
    cache_store: CacheStore | None = None,
) -> SelectionResult:
    """Provider entry point that deliberately requests only train and val."""

    train_instances = provider.build("train", seed)
    val_instances = provider.build("val", seed)
    return select_from_splits(
        train_instances=train_instances,
        val_instances=val_instances,
        extractor_config=extractor_config,
        predictor_config=predictor_config,
        optimizer_config=optimizer_config,
        seed=seed,
        selection_config=selection_config,
        cache_store=cache_store,
    )


def test_regret_for_configuration(
    *,
    train_instances: list[Instance],
    test_instances: list[Instance],
    extractor_config: dict[str, Any],
    predictor_config: dict[str, Any],
    optimizer_config: dict[str, Any],
    hyperparameters: dict[str, Any],
    seed: int,
    val_instances: list[Instance] | None = None,
    refit_on_train_val: bool = False,
    cache_store: CacheStore | None = None,
) -> tuple[
    list[float],
    FittedArm,
    list[PredictionRecord],
    list[ExtractionRecord],
]:
    """Refit a fixed post-selection configuration and evaluate one test split."""

    fitted = fit_arm(
        train_instances,
        extractor_config,
        predictor_config,
        hyperparameters,
        seed=seed,
        val_instances=val_instances,
        refit_on_train_val=refit_on_train_val,
        cache_store=cache_store,
        optimizer_config=optimizer_config,
    )
    predictions, extractions = predict_arm(fitted, test_instances, seed=seed)
    decisions = decision_records(test_instances, predictions, optimizer_config, seed=seed)
    return [float(record.regret) for record in decisions], fitted, predictions, extractions
