"""Deterministic NumPy probability models for Bernoulli targets.

The probability path is deliberately separate from the historical quantile
regressors.  A binary target is fit with Bernoulli log loss and the fitted
head emits a conditional event probability directly.  Feature moments are
estimated in :meth:`NumpyBinaryProbabilityModel.fit` only, so a model never
uses validation or test rows to standardize its inputs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import scipy
from scipy.optimize import minimize

from textpredopt.compat import dataclass


MODEL_FAMILY = "numpy_binary_probability_v1"
PREDICTION_KIND = "binary_probability"
SOLVER = "scipy_lbfgsb_v1"
SOLVER_VERSION = "1"
SCIPY_VERSION = str(scipy.__version__)
GRADIENT_NORM_TYPE = "infinity"


def _as_feature_matrix(value: Any, *, name: str = "X") -> np.ndarray:
    """Convert and validate one finite two-dimensional feature matrix."""

    matrix = np.asarray(value, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix")
    if matrix.shape[0] <= 0:
        raise ValueError(f"{name} must contain at least one row")
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must contain only finite values")
    return matrix


def _as_binary_targets(value: Any, *, expected_rows: int | None = None) -> np.ndarray:
    """Convert and validate finite Bernoulli labels."""

    targets = np.asarray(value, dtype=float)
    if targets.ndim != 1:
        raise ValueError("binary targets must be a one-dimensional vector")
    if expected_rows is not None and len(targets) != expected_rows:
        raise ValueError(
            f"binary targets must contain one value per row ({expected_rows})"
        )
    if len(targets) == 0:
        raise ValueError("binary targets must contain at least one value")
    if not np.all(np.isfinite(targets)):
        raise ValueError("binary targets must be finite")
    if not np.all((targets == 0.0) | (targets == 1.0)):
        raise ValueError("binary targets must contain only 0 or 1")
    return targets


def sigmoid(logits: np.ndarray | Sequence[float]) -> np.ndarray:
    """Evaluate a numerically stable logistic sigmoid."""

    values = np.asarray(logits, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("logits must be finite")
    # Splitting by sign avoids overflow in exp(-logit) for large negative
    # values while retaining a deterministic NumPy implementation.
    positive = values >= 0.0
    output = np.empty_like(values, dtype=float)
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    if not np.all(np.isfinite(output)):
        raise ValueError("sigmoid produced non-finite probabilities")
    return output


def bernoulli_log_loss(
    probabilities: np.ndarray | Sequence[float],
    targets: np.ndarray | Sequence[float],
    *,
    epsilon: float = 1e-12,
) -> float:
    """Return mean Bernoulli log loss with finite support checks.

    The model itself evaluates the equivalent stable logit expression
    ``logaddexp(0, logit) - y * logit``.  This public helper is useful for
    focused diagnostics and accepts probabilities, clipping only the endpoint
    representation needed by ``log``.
    """

    eps = float(epsilon)
    if not math.isfinite(eps) or eps <= 0.0 or eps >= 0.5:
        raise ValueError("epsilon must be finite and lie in (0, 0.5)")
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1:
        raise ValueError("probabilities must be a one-dimensional vector")
    labels = _as_binary_targets(targets, expected_rows=values.size)
    if not np.all(np.isfinite(values)):
        raise ValueError("probabilities must be finite")
    if np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("probabilities must lie in [0, 1]")
    clipped = np.clip(values, eps, 1.0 - eps)
    loss = -(labels * np.log(clipped) + (1.0 - labels) * np.log1p(-clipped))
    result = float(np.mean(loss))
    if not math.isfinite(result):
        raise ValueError("Bernoulli log loss is non-finite")
    return result


@dataclass(slots=True)
class BinaryProbabilityModelArtifact:
    """JSON-serializable fitted probability-model metadata."""

    predictor_id: str
    backend: str
    feature_names: list[str]
    parameters: dict[str, Any]
    prediction_kind: str = PREDICTION_KIND
    model_family: str = MODEL_FAMILY

    def to_dict(self) -> dict[str, Any]:
        return {
            "predictor_id": self.predictor_id,
            "backend": self.backend,
            "feature_names": list(self.feature_names),
            "parameters": dict(self.parameters),
            "prediction_kind": self.prediction_kind,
            "model_family": self.model_family,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BinaryProbabilityModelArtifact":
        """Restore artifact metadata without reconstructing the runtime model."""

        if not isinstance(payload, Mapping):
            raise ValueError("Binary probability artifact must be a mapping")
        kind = str(payload.get("prediction_kind", PREDICTION_KIND))
        family = str(payload.get("model_family", MODEL_FAMILY))
        if kind != PREDICTION_KIND or family != MODEL_FAMILY:
            raise ValueError("Unsupported binary probability artifact identity")
        parameters = payload.get("parameters", {})
        if not isinstance(parameters, Mapping):
            raise ValueError("Binary probability artifact parameters must be a mapping")
        return cls(
            predictor_id=str(payload["predictor_id"]),
            backend=str(payload.get("backend", "numpy")),
            feature_names=[str(name) for name in payload.get("feature_names", [])],
            parameters=dict(parameters),
            prediction_kind=kind,
            model_family=family,
        )


class NumpyBinaryProbabilityModel:
    """A fixed linear logistic model trained by SciPy L-BFGS-B.

    The intercept is deliberately excluded from the L2 term.  Standardized
    feature means/scales and all fitted parameters are retained so a model can
    be restored without recomputing moments from a held-out split.  The solver
    uses the analytic Bernoulli objective and gradient with fixed L-BFGS-B
    settings.  It has one fixed convergence contract for every candidate; a
    model that does not satisfy that contract fails rather than emitting a
    scientific forecast.
    """

    model_family = MODEL_FAMILY
    prediction_kind = PREDICTION_KIND

    def __init__(
        self,
        *,
        learning_rate: float = 1.0,
        epochs: int | None = None,
        max_iter: int | None = None,
        l2_penalty: float = 5e-4,
        epsilon: float = 1e-12,
        gradient_tolerance: float = 1e-6,
        objective_tolerance: float = 1e-12,
        max_line_search: int = 50,
        max_memory: int = 10,
        max_function_evaluations: int | None = 20000,
    ) -> None:
        # Retain the historical profile field for config/API compatibility;
        # L-BFGS-B chooses its own safeguarded steps and does not use it as a
        # gradient-descent learning rate.
        self.learning_rate = float(learning_rate)
        if epochs is not None and max_iter is not None and int(epochs) != int(max_iter):
            raise ValueError("epochs and max_iter must agree when both are provided")
        resolved_max_iter = max_iter if max_iter is not None else epochs
        self.max_iter = int(1000 if resolved_max_iter is None else resolved_max_iter)
        # ``epochs`` remains a serialized/API alias for callers of the first
        # binary implementation.  It is a maximum-iteration budget here, not
        # a fixed number of unchecked updates.
        self.epochs = self.max_iter
        self.l2_penalty = float(l2_penalty)
        self.epsilon = float(epsilon)
        self.gradient_tolerance = float(gradient_tolerance)
        self.objective_tolerance = float(objective_tolerance)
        self.max_line_search = int(max_line_search)
        self.max_memory = int(max_memory)
        self.max_function_evaluations = int(
            0 if max_function_evaluations is None else max_function_evaluations
        )
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be a positive integer")
        if not math.isfinite(self.l2_penalty) or self.l2_penalty < 0.0:
            raise ValueError("l2_penalty must be finite and non-negative")
        if not math.isfinite(self.epsilon) or self.epsilon <= 0.0 or self.epsilon >= 0.5:
            raise ValueError("epsilon must be finite and lie in (0, 0.5)")
        if (
            not math.isfinite(self.gradient_tolerance)
            or self.gradient_tolerance <= 0.0
        ):
            raise ValueError("gradient_tolerance must be finite and positive")
        if (
            not math.isfinite(self.objective_tolerance)
            or self.objective_tolerance <= 0.0
        ):
            raise ValueError("objective_tolerance must be finite and positive")
        if self.max_line_search <= 0:
            raise ValueError("max_line_search must be a positive integer")
        if self.max_memory <= 0:
            raise ValueError("max_memory must be a positive integer")
        if self.max_function_evaluations < 0:
            raise ValueError("max_function_evaluations must be non-negative")
        self.feature_mean_: np.ndarray | None = None
        self.feature_scale_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.n_features_: int | None = None
        self.n_iter_: int | None = None
        self.final_objective_: float | None = None
        self.final_gradient_norm_: float | None = None
        self.converged_: bool = False
        self.convergence_reason_: str | None = None
        self.solver_success_: bool = False
        self.solver_status_: int | None = None
        self.solver_message_: str | None = None
        self.function_evaluations_: int | None = None
        self.gradient_evaluations_: int | None = None
        self.scipy_version_: str = SCIPY_VERSION

    @property
    def mean_(self) -> np.ndarray | None:
        """Compatibility alias for the retained train-only feature means."""

        return self.feature_mean_

    @property
    def scale_(self) -> np.ndarray | None:
        """Compatibility alias for the retained train-only feature scales."""

        return self.feature_scale_

    @property
    def bias_(self) -> float | None:
        """Compatibility alias for the unpenalized scalar intercept."""

        return self.intercept_

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyBinaryProbabilityModel":
        """Fit on one training matrix and return ``self``."""

        matrix = _as_feature_matrix(X)
        targets = _as_binary_targets(y, expected_rows=matrix.shape[0])
        self.n_features_ = int(matrix.shape[1])
        self.feature_mean_ = np.mean(matrix, axis=0)
        standard_deviation = np.std(matrix, axis=0)
        self.feature_scale_ = np.where(
            standard_deviation > self.epsilon, standard_deviation, 1.0
        )
        normalized = (matrix - self.feature_mean_) / self.feature_scale_
        if not np.all(np.isfinite(normalized)):
            raise ValueError("standardized features must be finite")

        self.weights_ = np.zeros(self.n_features_, dtype=float)
        # Starting at the empirical event rate gives constant-feature and
        # class-degenerate samples a useful, deterministic Bernoulli estimate
        # while still allowing full-batch gradients to learn feature effects.
        mean_target = float(np.mean(targets))
        clipped_mean = float(np.clip(mean_target, self.epsilon, 1.0 - self.epsilon))
        self.intercept_ = math.log(clipped_mean / (1.0 - clipped_mean))
        if mean_target in (0.0, 1.0):
            # An unpenalized intercept has no finite unconstrained optimum for
            # a one-class sample.  The clipped empirical rate is the explicit,
            # finite Bernoulli estimate used by this profile; its residual is
            # below the default gradient tolerance.
            self.n_iter_ = 0
            self.final_objective_, gradient = self._objective_gradient(normalized, targets)
            self.final_gradient_norm_ = float(np.linalg.norm(gradient, ord=np.inf))
            self.converged_ = bool(
                self.final_gradient_norm_ <= self.gradient_tolerance
            )
            self.convergence_reason_ = "degenerate_class_clipped_prevalence"
            self.solver_success_ = self.converged_
            self.solver_status_ = 0 if self.converged_ else 1
            self.solver_message_ = (
                "degenerate class uses clipped prevalence"
                if self.converged_
                else "degenerate class clipped prevalence exceeds gradient tolerance"
            )
            self.function_evaluations_ = 0
            self.gradient_evaluations_ = 0
            if not self.converged_:
                raise ValueError(
                    "binary probability fitting failed on the degenerate class path: "
                    f"gradient={self.final_gradient_norm_:.6g}"
                )
            return self

        initial_parameters = np.concatenate(
            (
                np.zeros(self.n_features_, dtype=float),
                np.asarray([float(self.intercept_)], dtype=float),
            )
        )
        max_function_evaluations = (
            self.max_function_evaluations
            if self.max_function_evaluations > 0
            else self.max_iter * 20
        )

        def objective_and_gradient(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            return self._objective_gradient_for_parameters(parameters, normalized, targets)

        result = minimize(
            objective_and_gradient,
            initial_parameters,
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": self.max_iter,
                "maxfun": max_function_evaluations,
                "ftol": self.objective_tolerance,
                "gtol": self.gradient_tolerance,
                "maxls": self.max_line_search,
                "maxcor": self.max_memory,
            },
        )
        parameters = np.asarray(result.x, dtype=float)
        if parameters.ndim != 1 or parameters.size != self.n_features_ + 1:
            raise ValueError("binary probability solver returned invalid parameters")
        self.weights_ = parameters[:-1].copy()
        self.intercept_ = float(parameters[-1])
        objective, gradient = self._objective_gradient_for_parameters(
            parameters, normalized, targets
        )
        # L-BFGS-B's unconstrained ``gtol`` is the infinity norm of the
        # projected gradient.  Recompute that same norm after optimization;
        # this avoids a dimension-dependent L2 reinterpretation of gtol.
        gradient_norm = float(np.linalg.norm(gradient, ord=np.inf))
        self.n_iter_ = int(getattr(result, "nit", 0))
        self.final_objective_ = float(objective)
        self.final_gradient_norm_ = gradient_norm
        self.solver_success_ = bool(result.success)
        self.solver_status_ = int(result.status)
        self.solver_message_ = str(result.message)
        self.function_evaluations_ = int(getattr(result, "nfev", 0))
        self.gradient_evaluations_ = int(getattr(result, "njev", 0))
        self.converged_ = bool(
            result.success
            and math.isfinite(gradient_norm)
            and gradient_norm <= self.gradient_tolerance
            and math.isfinite(objective)
        )
        self.convergence_reason_ = (
            "scipy_success_gradient_tolerance"
            if self.converged_
            else "scipy_status_or_gradient_tolerance_failure"
        )
        if not self.converged_:
            raise ValueError(
                "binary probability fitting did not converge with scipy L-BFGS-B: "
                f"success={result.success}, status={result.status}, "
                f"iterations={self.n_iter_}, objective={objective:.12g}, "
                f"gradient={gradient_norm:.6g}, message={result.message}"
            )
        return self

    def _objective(
        self,
        normalized: np.ndarray,
        targets: np.ndarray,
        weights: np.ndarray,
        intercept: float,
    ) -> float:
        logits = normalized @ weights + intercept
        value = float(
            np.mean(np.logaddexp(0.0, logits) - targets * logits)
            + 0.5 * self.l2_penalty * np.dot(weights, weights)
        )
        if not math.isfinite(value):
            raise ValueError("binary probability objective is non-finite")
        return value

    def _objective_gradient_for_parameters(
        self,
        parameters: np.ndarray,
        normalized: np.ndarray,
        targets: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        values = np.asarray(parameters, dtype=float)
        if values.ndim != 1 or values.size != normalized.shape[1] + 1:
            raise ValueError("binary probability solver parameter shape is invalid")
        weights = values[:-1]
        intercept = float(values[-1])
        logits = normalized @ weights + intercept
        probabilities = sigmoid(logits)
        residual = probabilities - targets
        gradient_weights = (normalized.T @ residual) / float(len(targets))
        gradient_weights += self.l2_penalty * weights
        gradient_intercept = float(np.mean(residual))
        gradient = np.concatenate((gradient_weights, np.asarray([gradient_intercept])))
        objective = float(
            np.mean(np.logaddexp(0.0, logits) - targets * logits)
            + 0.5 * self.l2_penalty * np.dot(weights, weights)
        )
        if not math.isfinite(objective):
            raise ValueError("binary probability objective is non-finite")
        if not np.all(np.isfinite(gradient)):
            raise ValueError("binary probability gradient is non-finite")
        return objective, gradient

    def _objective_gradient(
        self, normalized: np.ndarray, targets: np.ndarray
    ) -> tuple[float, np.ndarray]:
        weights = self.weights_
        intercept = self.intercept_
        if weights is None or intercept is None:
            raise RuntimeError("binary probability parameters are not initialized")
        parameters = np.concatenate((weights, np.asarray([float(intercept)])))
        return self._objective_gradient_for_parameters(parameters, normalized, targets)

    def _require_fitted(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        if (
            self.feature_mean_ is None
            or self.feature_scale_ is None
            or self.weights_ is None
            or self.intercept_ is None
            or self.n_features_ is None
        ):
            raise RuntimeError("Model must be fit before prediction or serialization")
        return (
            self.feature_mean_,
            self.feature_scale_,
            self.weights_,
            float(self.intercept_),
        )

    def predict_probability(self, X: np.ndarray) -> np.ndarray:
        """Return finite probabilities in the closed unit interval."""

        means, scales, weights, intercept = self._require_fitted()
        matrix = _as_feature_matrix(X)
        if matrix.shape[1] != len(weights):
            raise ValueError(
                "X has a different feature count from the fitted probability model"
            )
        normalized = (matrix - means) / scales
        probabilities = sigmoid(normalized @ weights + intercept)
        probabilities = np.clip(probabilities, 0.0, 1.0)
        if not np.all(np.isfinite(probabilities)):
            raise ValueError("predicted probabilities must be finite")
        return probabilities

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Alias retained for predictor dispatch code shared with quantiles."""

        return self.predict_probability(X)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted model parameters without NumPy scalar objects."""

        means, scales, weights, intercept = self._require_fitted()
        return {
            "model_family": self.model_family,
            "prediction_kind": self.prediction_kind,
            "solver": SOLVER,
            "solver_version": SOLVER_VERSION,
            "scipy_version": self.scipy_version_,
            "gradient_norm_type": GRADIENT_NORM_TYPE,
            "learning_rate": float(self.learning_rate),
            "epochs": int(self.max_iter),
            "max_iter": int(self.max_iter),
            "l2_penalty": float(self.l2_penalty),
            "epsilon": float(self.epsilon),
            "gradient_tolerance": float(self.gradient_tolerance),
            "objective_tolerance": float(self.objective_tolerance),
            "max_line_search": int(self.max_line_search),
            "max_memory": int(self.max_memory),
            "max_function_evaluations": int(self.max_function_evaluations),
            "iterations": None if self.n_iter_ is None else int(self.n_iter_),
            "final_objective": self.final_objective_,
            "final_gradient_norm": self.final_gradient_norm_,
            "converged": bool(self.converged_),
            "convergence_reason": self.convergence_reason_,
            "solver_success": bool(self.solver_success_),
            "solver_status": self.solver_status_,
            "solver_message": self.solver_message_,
            "function_evaluations": self.function_evaluations_,
            "gradient_evaluations": self.gradient_evaluations_,
            "feature_mean": means.tolist(),
            "feature_scale": scales.tolist(),
            "weights": weights.tolist(),
            "intercept": float(intercept),
            # Short aliases mirror the historical quantile artifact naming;
            # the explicit feature_mean/feature_scale/intercept keys remain
            # canonical for this family.
            "mean": means.tolist(),
            "scale": scales.tolist(),
            "bias": float(intercept),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "NumpyBinaryProbabilityModel":
        """Restore a model from :meth:`to_dict` or artifact parameters."""

        values = dict(payload)
        if isinstance(values.get("parameters"), Mapping):
            nested = dict(values["parameters"])
            nested.update({key: value for key, value in values.items() if key != "parameters"})
            values = nested
        if values.get("model_family", MODEL_FAMILY) != MODEL_FAMILY:
            raise ValueError("Unsupported binary probability model family")
        if values.get("prediction_kind", PREDICTION_KIND) != PREDICTION_KIND:
            raise ValueError("Unsupported binary probability prediction kind")
        if values.get("solver", SOLVER) != SOLVER or str(
            values.get("solver_version", SOLVER_VERSION)
        ) != SOLVER_VERSION:
            raise ValueError("Unsupported binary probability solver")
        scipy_version = str(values.get("scipy_version", SCIPY_VERSION))
        if not scipy_version or scipy_version == "None":
            raise ValueError("Serialized SciPy version is invalid")
        if values.get("gradient_norm_type", GRADIENT_NORM_TYPE) != GRADIENT_NORM_TYPE:
            raise ValueError("Unsupported binary probability gradient norm type")
        try:
            model = cls(
                learning_rate=float(values["learning_rate"]),
                max_iter=int(values.get("max_iter", values.get("epochs"))),
                l2_penalty=float(values["l2_penalty"]),
                epsilon=float(values.get("epsilon", 1e-12)),
                gradient_tolerance=float(values.get("gradient_tolerance", 1e-6)),
                objective_tolerance=float(values.get("objective_tolerance", 1e-12)),
                max_line_search=int(values.get("max_line_search", 50)),
                max_memory=int(values.get("max_memory", 10)),
                max_function_evaluations=int(
                    values.get("max_function_evaluations", 0)
                ),
            )
            means = np.asarray(
                values.get("feature_mean", values.get("mean")), dtype=float
            )
            scales = np.asarray(
                values.get("feature_scale", values.get("scale")), dtype=float
            )
            weights = np.asarray(values["weights"], dtype=float)
            intercept = float(values.get("intercept", values.get("bias")))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid binary probability model parameters") from exc
        if means.ndim != 1 or scales.ndim != 1 or weights.ndim != 1:
            raise ValueError("Serialized binary probability parameters must be vectors")
        if not (len(means) == len(scales) == len(weights)):
            raise ValueError("Serialized feature moments and weights must align")
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(scales)):
            raise ValueError("Serialized feature moments must be finite")
        if np.any(scales <= 0.0) or not np.all(np.isfinite(weights)) or not math.isfinite(intercept):
            raise ValueError("Serialized binary probability parameters are invalid")
        model.feature_mean_ = means
        model.feature_scale_ = scales
        model.weights_ = weights
        model.intercept_ = intercept
        model.n_features_ = len(weights)
        model.scipy_version_ = scipy_version
        raw_iterations = values.get("iterations")
        model.n_iter_ = None if raw_iterations is None else int(raw_iterations)
        model.final_objective_ = (
            None
            if values.get("final_objective") is None
            else float(values["final_objective"])
        )
        model.final_gradient_norm_ = (
            None
            if values.get("final_gradient_norm") is None
            else float(values["final_gradient_norm"])
        )
        raw_converged = values.get("converged", False)
        if not isinstance(raw_converged, bool):
            raise ValueError("Serialized binary probability convergence flag is invalid")
        model.converged_ = raw_converged
        model.convergence_reason_ = values.get("convergence_reason")
        if model.converged_ is not True:
            raise ValueError("Serialized binary probability model is not converged")
        if model.n_iter_ is None or model.n_iter_ < 0 or model.n_iter_ > model.max_iter:
            raise ValueError("Serialized binary probability iteration count is invalid")
        if model.final_objective_ is None or not math.isfinite(model.final_objective_):
            raise ValueError("Serialized binary probability objective is invalid")
        if model.final_gradient_norm_ is None or not math.isfinite(model.final_gradient_norm_):
            raise ValueError("Serialized binary probability gradient is invalid")
        if model.final_gradient_norm_ > model.gradient_tolerance:
            raise ValueError("Serialized binary probability model fails gradient tolerance")
        if not isinstance(model.convergence_reason_, str) or not model.convergence_reason_.strip():
            raise ValueError("Serialized binary probability convergence reason is invalid")
        raw_solver_success = values.get("solver_success", True)
        if not isinstance(raw_solver_success, bool) or not raw_solver_success:
            raise ValueError("Serialized binary probability solver status is invalid")
        model.solver_success_ = raw_solver_success
        raw_status = values.get("solver_status", 0)
        if isinstance(raw_status, bool) or not isinstance(raw_status, (int, float)):
            raise ValueError("Serialized binary probability solver status is invalid")
        model.solver_status_ = int(raw_status)
        model.solver_message_ = str(values.get("solver_message", ""))
        model.function_evaluations_ = int(values.get("function_evaluations", 0))
        model.gradient_evaluations_ = int(values.get("gradient_evaluations", 0))
        if model.function_evaluations_ < 0 or model.gradient_evaluations_ < 0:
            raise ValueError("Serialized binary probability evaluation counts are invalid")
        return model

    def to_artifact(
        self, predictor_id: str, feature_names: Sequence[str]
    ) -> BinaryProbabilityModelArtifact:
        """Serialize this model with stable predictor and feature identity."""

        if not isinstance(predictor_id, str) or not predictor_id.strip():
            raise ValueError("predictor_id must be a non-empty string")
        names = [str(name) for name in feature_names]
        if self.n_features_ is None or len(names) != self.n_features_:
            raise ValueError("feature_names must match the fitted feature count")
        return BinaryProbabilityModelArtifact(
            predictor_id=predictor_id,
            backend="numpy",
            feature_names=names,
            parameters={
                **self.to_dict(),
                "backend": "numpy",
                "predictor_id": predictor_id,
            },
        )


__all__ = [
    "MODEL_FAMILY",
    "PREDICTION_KIND",
    "GRADIENT_NORM_TYPE",
    "SCIPY_VERSION",
    "SOLVER",
    "SOLVER_VERSION",
    "BinaryProbabilityModelArtifact",
    "NumpyBinaryProbabilityModel",
    "bernoulli_log_loss",
    "sigmoid",
]
