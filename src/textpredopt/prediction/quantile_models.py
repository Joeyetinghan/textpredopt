"""Quantile regression models."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from textpredopt.compat import dataclass

try:
    import torch
except ImportError:  # pragma: no cover - exercised when torch is absent
    torch = None


def _pinball_grad(predictions: np.ndarray, targets: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    errors = targets[:, None] - predictions
    return np.where(
        errors > 0.0,
        -quantiles[None, :],
        np.where(errors < 0.0, 1.0 - quantiles[None, :], 0.0),
    )


def _fit_targets(targets: np.ndarray, log_target: bool) -> np.ndarray:
    """Map targets to the fitting scale.

    The log branch is defined for strictly positive continuous targets such as
    demand. Callers must resolve ``log_target`` with :func:`resolve_log_target`
    first, because the transform degenerates on binary event labels.
    """

    values = np.asarray(targets, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("targets must be finite")
    return np.log(np.maximum(values, 1e-3)) if log_target else values


def is_binary_target(targets: np.ndarray) -> bool:
    """Return whether every target is exactly 0 or 1, i.e. a Bernoulli label."""

    values = np.asarray(targets, dtype=float)
    if values.size == 0:
        return False
    if not np.all(np.isfinite(values)):
        return False
    return bool(np.all((values == 0.0) | (values == 1.0)))


def resolve_log_target(
    targets: np.ndarray, log_target: bool
) -> tuple[bool, str | None]:
    """Resolve the effective log target and the reason it was overridden.

    A log target is meaningful only for strictly positive continuous targets.
    On a binary event label ``_fit_targets`` collapses to the two-point encoding
    ``{log(1e-3), 0} = {-6.908, 0}``. Every quantile head is then anchored on
    the median of that encoding, which is ``-6.908`` for any base rate below
    50%, so the inverse transform pins every prediction near
    ``exp(-6.908) = 0.001`` however informative the covariates are. That is
    orders of magnitude below the cost ratios that ``threshold_act_wait``
    compares against, so the resulting policy can never act. Binary targets are
    therefore always fit on the raw 0/1 scale, and the override is recorded in
    the model artifact.
    """

    if not log_target:
        return False, None
    if is_binary_target(targets):
        return False, "binary_target"
    return True, None


OUTPUT_CAP_MODES = (None, "train_max")


def validate_output_cap(output_cap: str | None) -> str | None:
    """Validate the optional rule for capping predicted quantiles."""
    if output_cap not in OUTPUT_CAP_MODES:
        raise ValueError("output_cap must be None or 'train_max'")
    return output_cap


def _prediction_scale(
    predictions: np.ndarray,
    log_target: bool,
    signed_target: bool = False,
    output_cap: float | None = None,
) -> np.ndarray:
    if log_target:
        predictions = np.exp(np.clip(predictions, -50.0, 50.0))
    elif not signed_target:
        predictions = np.maximum(predictions, 0.0)
    if output_cap is not None:
        predictions = np.minimum(predictions, output_cap)
    return np.sort(predictions, axis=1)


@dataclass(slots=True)
class QuantileModelArtifact:
    predictor_id: str
    backend: str
    quantiles: list[float]
    feature_names: list[str]
    parameters: dict[str, Any]


class NumpyQuantileRegressor:
    def __init__(
        self,
        *,
        quantiles: list[float],
        learning_rate: float,
        epochs: int,
        l2_penalty: float,
        log_target: bool = False,
        signed_target: bool = False,
        output_cap: str | None = None,
    ) -> None:
        """Configure the linear model, target scale, and cap."""
        if signed_target and log_target:
            raise ValueError("signed_target cannot be combined with log_target")
        self.quantiles = np.asarray(quantiles, dtype=float)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2_penalty = l2_penalty
        self.log_target = log_target
        self.signed_target = signed_target
        self.output_cap = validate_output_cap(output_cap)
        self.output_cap_value_: float | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyQuantileRegressor":
        """Fit one linear head per quantile by minimizing pinball loss."""
        self.mean_ = X.mean(axis=0)
        self.scale_ = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
        Xn = (X - self.mean_) / self.scale_
        self.weights_ = np.zeros((Xn.shape[1], len(self.quantiles)), dtype=float)
        fit_y = _fit_targets(y, self.log_target)
        if self.output_cap == "train_max":
            self.output_cap_value_ = float(np.max(np.asarray(y, dtype=float)))
        self.bias_ = np.full(len(self.quantiles), np.median(fit_y), dtype=float)
        for _ in range(self.epochs):
            predictions = Xn @ self.weights_ + self.bias_
            grad = _pinball_grad(predictions, fit_y, self.quantiles)
            grad_w = (Xn.T @ grad) / len(Xn) + self.l2_penalty * self.weights_
            grad_b = grad.mean(axis=0)
            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return ordered predictions in the original target units."""
        if self.mean_ is None or self.scale_ is None or self.weights_ is None or self.bias_ is None:
            raise RuntimeError("Model must be fit before predict")
        Xn = (X - self.mean_) / self.scale_
        predictions = Xn @ self.weights_ + self.bias_
        return _prediction_scale(
            predictions, self.log_target, self.signed_target, self.output_cap_value_
        )

    def to_artifact(self, predictor_id: str, feature_names: list[str]) -> QuantileModelArtifact:
        """Export the fitted linear coefficients and normalization parameters."""
        parameters = {
            "backend": "numpy",
            "log_target": self.log_target,
            "signed_target": self.signed_target,
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "weights": self.weights_.tolist(),
            "bias": self.bias_.tolist(),
        }
        if self.output_cap is not None:
            parameters["output_cap"] = self.output_cap
            parameters["output_cap_value"] = self.output_cap_value_
        return QuantileModelArtifact(
            predictor_id=predictor_id,
            backend="numpy",
            quantiles=self.quantiles.tolist(),
            feature_names=feature_names,
            parameters=parameters,
        )


class TorchQuantileRegressor:
    def __init__(
        self,
        *,
        quantiles: list[float],
        learning_rate: float,
        epochs: int,
        l2_penalty: float,
        log_target: bool = False,
        signed_target: bool = False,
        seed: int = 0,
    ) -> None:
        """Configure the PyTorch linear quantile regression backend."""
        if torch is None:  # pragma: no cover - guarded by AutoQuantileRegressor
            raise RuntimeError("torch is not installed")
        if signed_target and log_target:
            raise ValueError("signed_target cannot be combined with log_target")
        self.quantiles = np.asarray(quantiles, dtype=float)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2_penalty = l2_penalty
        self.log_target = log_target
        self.signed_target = signed_target
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.linear = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchQuantileRegressor":
        """Optimize the linear heads using PyTorch."""
        self.mean_ = X.mean(axis=0)
        self.scale_ = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
        Xn = (X - self.mean_) / self.scale_
        X_tensor = torch.tensor(Xn, dtype=torch.float32)
        fit_y = _fit_targets(y, self.log_target)
        y_tensor = torch.tensor(fit_y, dtype=torch.float32).view(-1, 1)
        torch.manual_seed(self.seed)
        self.linear = torch.nn.Linear(X.shape[1], len(self.quantiles))
        optimizer = torch.optim.Adam(self.linear.parameters(), lr=self.learning_rate)
        quantiles = torch.tensor(self.quantiles, dtype=torch.float32).view(1, -1)
        for _ in range(self.epochs):
            optimizer.zero_grad()
            predictions = self.linear(X_tensor)
            errors = y_tensor - predictions
            pinball = torch.maximum(quantiles * errors, (quantiles - 1.0) * errors).mean()
            l2_term = self.l2_penalty * sum((parameter**2).sum() for parameter in self.linear.parameters())
            loss = pinball + l2_term
            loss.backward()
            optimizer.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Convert the PyTorch forecasts to ordered NumPy quantiles."""
        if self.linear is None or self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Model must be fit before predict")
        Xn = (X - self.mean_) / self.scale_
        with torch.no_grad():
            predictions = self.linear(torch.tensor(Xn, dtype=torch.float32)).cpu().numpy()
        return _prediction_scale(predictions, self.log_target, self.signed_target)

    def to_artifact(self, predictor_id: str, feature_names: list[str]) -> QuantileModelArtifact:
        """Export the fitted PyTorch model and normalization parameters."""
        if self.linear is None:
            raise RuntimeError("Model must be fit before serialization")
        return QuantileModelArtifact(
            predictor_id=predictor_id,
            backend="torch",
            quantiles=self.quantiles.tolist(),
            feature_names=feature_names,
            parameters={
                "backend": "torch",
                "log_target": self.log_target,
                "signed_target": self.signed_target,
                "seed": self.seed,
                "mean": self.mean_.tolist(),
                "scale": self.scale_.tolist(),
                "weight": self.linear.weight.detach().cpu().numpy().tolist(),
                "bias": self.linear.bias.detach().cpu().numpy().tolist(),
            },
        )


class MLPQuantileRegressor:
    """Small deterministic numpy MLP trained with full-batch gradient descent."""

    def __init__(
        self,
        *,
        quantiles: list[float],
        learning_rate: float,
        epochs: int,
        l2_penalty: float,
        hidden_dim: int = 16,
        activation: Literal["tanh", "relu"] = "tanh",
        log_target: bool = False,
        signed_target: bool = False,
        seed: int = 0,
    ) -> None:
        """Configure the NumPy model’s hidden layer and training settings."""
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if activation not in {"tanh", "relu"}:
            raise ValueError("activation must be 'tanh' or 'relu'")
        if signed_target and log_target:
            raise ValueError("signed_target cannot be combined with log_target")
        self.quantiles = np.asarray(quantiles, dtype=float)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2_penalty = l2_penalty
        self.hidden_dim = hidden_dim
        self.activation = activation
        self.log_target = log_target
        self.signed_target = signed_target
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.input_weights_: np.ndarray | None = None
        self.hidden_bias_: np.ndarray | None = None
        self.output_weights_: np.ndarray | None = None
        self.output_bias_: np.ndarray | None = None

    def _activate(self, values: np.ndarray) -> np.ndarray:
        return np.tanh(values) if self.activation == "tanh" else np.maximum(values, 0.0)

    def _activation_grad(self, values: np.ndarray, activated: np.ndarray) -> np.ndarray:
        return 1.0 - activated**2 if self.activation == "tanh" else (values > 0.0).astype(float)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPQuantileRegressor":
        """Train the hidden layer and the quantile heads on shared features."""
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must be a non-empty two-dimensional array")
        self.mean_ = X.mean(axis=0)
        self.scale_ = np.where(X.std(axis=0) > 1e-6, X.std(axis=0), 1.0)
        Xn = (X - self.mean_) / self.scale_
        fit_y = _fit_targets(y, self.log_target)
        rng = np.random.default_rng(self.seed)
        input_scale = np.sqrt(2.0 / max(1, Xn.shape[1] + self.hidden_dim))
        output_scale = np.sqrt(2.0 / max(1, self.hidden_dim + len(self.quantiles)))
        self.input_weights_ = rng.normal(0.0, input_scale, (Xn.shape[1], self.hidden_dim))
        self.hidden_bias_ = np.zeros(self.hidden_dim, dtype=float)
        self.output_weights_ = rng.normal(
            0.0, output_scale, (self.hidden_dim, len(self.quantiles))
        )
        self.output_bias_ = np.full(len(self.quantiles), np.median(fit_y), dtype=float)
        for _ in range(self.epochs):
            hidden_linear = Xn @ self.input_weights_ + self.hidden_bias_
            hidden = self._activate(hidden_linear)
            predictions = hidden @ self.output_weights_ + self.output_bias_
            grad_output = _pinball_grad(predictions, fit_y, self.quantiles) / len(Xn)
            grad_output_weights = hidden.T @ grad_output + self.l2_penalty * self.output_weights_
            grad_output_bias = grad_output.sum(axis=0)
            grad_hidden = (grad_output @ self.output_weights_.T) * self._activation_grad(
                hidden_linear, hidden
            )
            grad_input_weights = Xn.T @ grad_hidden + self.l2_penalty * self.input_weights_
            grad_hidden_bias = grad_hidden.sum(axis=0)
            self.output_weights_ -= self.learning_rate * grad_output_weights
            self.output_bias_ -= self.learning_rate * grad_output_bias
            self.input_weights_ -= self.learning_rate * grad_input_weights
            self.hidden_bias_ -= self.learning_rate * grad_hidden_bias
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Apply the fitted network and return ordered quantiles."""
        if any(
            value is None
            for value in (
                self.mean_,
                self.scale_,
                self.input_weights_,
                self.hidden_bias_,
                self.output_weights_,
                self.output_bias_,
            )
        ):
            raise RuntimeError("Model must be fit before predict")
        Xn = (X - self.mean_) / self.scale_
        hidden = self._activate(Xn @ self.input_weights_ + self.hidden_bias_)
        predictions = hidden @ self.output_weights_ + self.output_bias_
        return _prediction_scale(predictions, self.log_target, self.signed_target)

    def to_artifact(self, predictor_id: str, feature_names: list[str]) -> QuantileModelArtifact:
        """Export the network weights and normalization parameters."""
        if self.input_weights_ is None or self.output_weights_ is None:
            raise RuntimeError("Model must be fit before serialization")
        return QuantileModelArtifact(
            predictor_id=predictor_id,
            backend="numpy",
            quantiles=self.quantiles.tolist(),
            feature_names=feature_names,
            parameters={
                "backend": "numpy",
                "log_target": self.log_target,
                "signed_target": self.signed_target,
                "model_class": "mlp",
                "hidden_dim": self.hidden_dim,
                "activation": self.activation,
                "seed": self.seed,
                "mean": self.mean_.tolist(),
                "scale": self.scale_.tolist(),
                "input_weights": self.input_weights_.tolist(),
                "hidden_bias": self.hidden_bias_.tolist(),
                "output_weights": self.output_weights_.tolist(),
                "output_bias": self.output_bias_.tolist(),
            },
        )


class AutoQuantileRegressor:
    def __init__(
        self,
        *,
        quantiles: list[float],
        learning_rate: float,
        epochs: int,
        l2_penalty: float,
        backend: Literal["numpy", "torch"],
        log_target: bool = False,
        signed_target: bool = False,
        seed: int = 0,
        output_cap: str | None = None,
    ) -> None:
        """Construct the requested linear quantile regression backend."""
        if signed_target and log_target:
            raise ValueError("signed_target cannot be combined with log_target")
        validate_output_cap(output_cap)
        if output_cap is not None and backend != "numpy":
            raise NotImplementedError("output_cap is implemented for the numpy backend only")
        self.quantiles = quantiles
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2_penalty = l2_penalty
        self.backend = backend
        self.signed_target = signed_target
        if backend not in {"numpy", "torch"}:
            raise ValueError("backend must be explicitly set to 'numpy' or 'torch'")
        if backend == "torch" and torch is None:
            raise RuntimeError("Torch backend requested, but torch is not installed")
        self.regressor = (
            TorchQuantileRegressor(
                quantiles=quantiles,
                learning_rate=learning_rate,
                epochs=epochs,
                l2_penalty=l2_penalty,
                log_target=log_target,
                signed_target=signed_target,
                seed=seed,
            )
            if backend == "torch"
            else NumpyQuantileRegressor(
                quantiles=quantiles,
                learning_rate=learning_rate,
                epochs=epochs,
                l2_penalty=l2_penalty,
                log_target=log_target,
                signed_target=signed_target,
                **({"output_cap": output_cap} if output_cap is not None else {}),
            )
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AutoQuantileRegressor":
        """Fit the configured backend and record which implementation ran."""
        self.regressor.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return quantile forecasts from the configured backend."""
        return self.regressor.predict(X)

    def to_artifact(self, predictor_id: str, feature_names: list[str]) -> QuantileModelArtifact:
        """Export the configured backend’s fitted model."""
        return self.regressor.to_artifact(predictor_id, feature_names)
