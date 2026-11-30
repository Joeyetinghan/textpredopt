"""Continuous long-only mean-variance portfolio optimization.

The structure solves, for one coupled portfolio group,

.. math::

   \\max_w \\; \\mu^T w - \\lambda w^T\\Sigma w
       - \\kappa\\lVert w-w_{prev}\\rVert_1

subject to ``sum(w) == 1`` and ``0 <= w <= u``.  The expected-return vector
and covariance matrix are supplied by the caller; this module deliberately
does not know how a prediction or a data provider constructs either one.

**What the B8 oracle-ceiling certificate establishes.** The feasible region is
a simplex intersected with box bounds, the objective is concave (a quadratic
form with ``lambda >= 0`` and a convex ``kappa`` penalty subtracted from a
linear term), so this is a convex program and any feasible point attaining the
same objective as an independent re-solve of the identical program is globally
optimal -- no local optimum other than the global one exists. Conformance
check B8
(:func:`textpredopt.conformance.checks._oracle_ceiling_evidence`) audits
the declared oracle by calling :func:`solve_mean_variance_portfolio` a second
time on the same realized returns and parameters, independently of whatever
code path produced the declared oracle, and comparing the two realized
objective values. It reports the gap as
``maximum_attainable_realized_shortfall`` and fails the check when it exceeds
the cell's declared ``oracle_ceiling.objective_tolerance`` (the same tolerance
that already gates the objective-recomputation check, typically ``1e-6``).
This certificate establishes that the declared oracle is not dominated by
what CVXPY/CLARABEL can find when solving the same convex program directly; it
does not, by itself, establish that CLARABEL's own solve is globally optimal
independently of CLARABEL -- that trust is inherited from the solver, the same
way the feasibility and objective-recomputation checks already do. What it
does catch is any divergence between :meth:`MeanVariancePortfolioStructure.oracle`
and actually solving the convex program on the realized inputs, which is
exactly the class of defect (a corrupted or short-circuited oracle path) that
the other B8 terms alone cannot see, because a feasible, floor-dominating,
objective-consistent but suboptimal weight vector passes all three of them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import cvxpy as cp
import numpy as np

from textpredopt.compat import dataclass
from textpredopt.structures.base import DecisionStructure


@dataclass(slots=True)
class MeanVariancePortfolioSolution:
    """A feasible vector of continuous portfolio weights."""

    weights: dict[str, float]
    objective_value: float
    solver: str | None = None


def _parameter(parameters: Mapping[str, Any], name: str, *aliases: str) -> Any:
    """Read a parameter while accepting formula-oriented aliases."""

    if name in parameters:
        return parameters[name]
    for alias in aliases:
        if alias in parameters:
            return parameters[alias]
    raise ValueError(f"Missing portfolio parameter {name!r}")


def _as_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be a finite number")
    return converted


def _weight_vector(value: Any, assets: list[str], name: str) -> np.ndarray:
    """Convert an aligned mapping or sequence to a finite vector."""

    if isinstance(value, Mapping):
        if set(value) != set(assets):
            raise ValueError(f"{name} must cover exactly every portfolio asset")
        raw = [value[asset] for asset in assets]
    elif isinstance(value, np.ndarray):
        if value.ndim != 1 or len(value) != len(assets):
            raise ValueError(f"{name} must have one value per portfolio asset")
        raw = value.tolist()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) != len(assets):
            raise ValueError(f"{name} must have one value per portfolio asset")
        raw = list(value)
    else:
        raise ValueError(f"{name} must be a mapping or aligned sequence")
    vector = np.asarray([_as_finite_float(item, name) for item in raw], dtype=float)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be finite")
    return vector


def _validated_inputs(
    expected_returns: Mapping[str, float],
    parameters: Mapping[str, Any],
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Validate and align all inputs shared by solving and scoring."""

    if not isinstance(parameters, Mapping):
        raise ValueError("Portfolio parameters must be a mapping")
    raw_assets = _parameter(parameters, "assets")
    if isinstance(raw_assets, np.ndarray):
        raw_assets = raw_assets.tolist()
    if isinstance(raw_assets, (str, bytes, bytearray)) or not isinstance(
        raw_assets, Sequence
    ):
        raise ValueError("assets must be a non-empty sequence of identifiers")
    assets = [str(asset) for asset in raw_assets]
    if not assets or len(set(assets)) != len(assets):
        raise ValueError("assets must be a non-empty list of unique identifiers")
    if not isinstance(expected_returns, Mapping) or set(expected_returns) != set(assets):
        raise ValueError("Expected returns must cover every portfolio asset exactly")
    mu = np.asarray(
        [_as_finite_float(expected_returns[asset], "expected_returns") for asset in assets],
        dtype=float,
    )

    covariance = np.asarray(_parameter(parameters, "covariance", "Sigma"), dtype=float)
    if covariance.shape != (len(assets), len(assets)):
        raise ValueError("covariance must be square and aligned with assets")
    if not np.all(np.isfinite(covariance)):
        raise ValueError("covariance must be finite")
    if not np.allclose(covariance, covariance.T, atol=1e-10, rtol=0.0):
        raise ValueError("covariance must be symmetric")
    try:
        minimum_eigenvalue = float(np.min(np.linalg.eigvalsh(covariance)))
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance must be a valid square matrix") from exc
    if minimum_eigenvalue < -1e-9:
        raise ValueError("covariance must be positive semidefinite")

    previous = _weight_vector(
        _parameter(parameters, "previous_weights", "w_prev"),
        assets,
        "previous_weights",
    )
    if np.any(previous < -1e-10) or not math.isclose(
        float(previous.sum()), 1.0, abs_tol=1e-8
    ):
        raise ValueError("previous_weights must be long-only and sum to one")

    position_limit = _as_finite_float(
        _parameter(parameters, "position_limit", "u"), "position_limit"
    )
    risk_aversion = _as_finite_float(
        _parameter(parameters, "risk_aversion", "lambda"), "risk_aversion"
    )
    turnover_cost = _as_finite_float(
        _parameter(parameters, "turnover_cost", "kappa"), "turnover_cost"
    )
    if not 0.0 < position_limit <= 1.0:
        raise ValueError("position_limit must be in (0, 1]")
    if position_limit * len(assets) < 1.0 - 1e-10:
        raise ValueError("position_limit makes the fully invested problem infeasible")
    if risk_aversion < 0.0:
        raise ValueError("risk_aversion must be nonnegative")
    if turnover_cost < 0.0:
        raise ValueError("turnover_cost must be nonnegative")
    return assets, mu, covariance, previous, position_limit, risk_aversion, turnover_cost


def _validated_weight_mapping(
    weights: Mapping[str, float], assets: list[str], position_limit: float
) -> np.ndarray:
    if not isinstance(weights, Mapping) or set(weights) != set(assets):
        raise ValueError("Portfolio weights must cover exactly every portfolio asset")
    vector = np.asarray(
        [_as_finite_float(weights[asset], "weights") for asset in assets], dtype=float
    )
    if np.any(vector < -1e-8) or np.any(vector > position_limit + 1e-8):
        raise ValueError("Portfolio weights must satisfy 0 <= w <= position_limit")
    if not math.isclose(float(vector.sum()), 1.0, abs_tol=1e-7):
        raise ValueError("Portfolio weights must sum to one")
    return vector


def portfolio_objective(
    weights: Mapping[str, float],
    returns: Mapping[str, float],
    parameters: Mapping[str, Any],
) -> float:
    """Evaluate the declared return-risk-turnover objective."""

    assets, realized, covariance, previous, limit, risk_aversion, turnover_cost = (
        _validated_inputs(returns, parameters)
    )
    vector = _validated_weight_mapping(weights, assets, limit)
    return float(
        realized @ vector
        - risk_aversion * (vector @ covariance @ vector)
        - turnover_cost * np.abs(vector - previous).sum()
    )


def _repair_solver_weights(values: np.ndarray, limit: float) -> np.ndarray:
    """Repair only solver-tolerance noise while preserving feasibility."""

    repaired = np.asarray(values, dtype=float).reshape(-1)
    if not np.all(np.isfinite(repaired)):
        raise RuntimeError("CVXPY returned non-finite portfolio weights")
    if np.any(repaired < -1e-5) or np.any(repaired > limit + 1e-5):
        raise RuntimeError("CVXPY returned materially infeasible portfolio weights")
    repaired = np.clip(repaired, 0.0, limit)
    difference = 1.0 - float(repaired.sum())
    for _ in range(3):
        if abs(difference) <= 1e-10:
            break
        if difference > 0.0:
            slack = limit - repaired
            total_slack = float(slack.sum())
            if total_slack <= 1e-12:
                break
            repaired += slack * min(1.0, difference / total_slack)
        else:
            available = repaired
            total_available = float(available.sum())
            if total_available <= 1e-12:
                break
            repaired -= available * min(1.0, -difference / total_available)
        difference = 1.0 - float(repaired.sum())
    if abs(float(repaired.sum()) - 1.0) > 1e-8:
        raise RuntimeError("CVXPY returned weights that cannot be repaired to full investment")
    return repaired


def solve_mean_variance_portfolio(
    expected_returns: Mapping[str, float], parameters: Mapping[str, Any]
) -> MeanVariancePortfolioSolution:
    """Solve the continuous convex portfolio problem with CVXPY."""

    assets, mu, covariance, previous, limit, risk_aversion, turnover_cost = (
        _validated_inputs(expected_returns, parameters)
    )
    weights = cp.Variable(len(assets))
    objective = cp.Maximize(
        mu @ weights
        - risk_aversion * cp.quad_form(weights, cp.psd_wrap(covariance))
        - turnover_cost * cp.norm1(weights - previous)
    )
    problem = cp.Problem(
        objective,
        [cp.sum(weights) == 1.0, weights >= 0.0, weights <= limit],
    )
    configured_solver = parameters.get("solver")
    if configured_solver:
        solver_names = [str(configured_solver).upper()]
    else:
        # Keep results independent of whether a machine happens to expose a
        # commercial solver (for example, GUROBI).  CLARABEL handles the
        # conic quadratic/L1 formulation directly; the remaining choices are
        # deterministic open-source fallbacks for minimal installations.
        installed = set(cp.installed_solvers())
        solver_names = [
            name for name in ("CLARABEL", "OSQP", "SCS") if name in installed
        ]
        if not solver_names:
            solver_names = [""]
    last_error: Exception | None = None
    for solver_name in solver_names:
        solve_kwargs: dict[str, Any] = {"verbose": False}
        if solver_name:
            solve_kwargs["solver"] = solver_name
        try:
            problem.solve(**solve_kwargs)
        except cp.error.SolverError as exc:
            last_error = exc
            continue
        if problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} and weights.value is not None:
            break
    else:
        if last_error is not None:
            raise RuntimeError(f"CVXPY failed to solve portfolio: {last_error}") from last_error
    if problem.status not in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE} or weights.value is None:
        raise RuntimeError(f"CVXPY failed to solve portfolio: {problem.status}")
    values = _repair_solver_weights(np.asarray(weights.value, dtype=float), limit)
    result = {asset: float(value) for asset, value in zip(assets, values)}
    return MeanVariancePortfolioSolution(
        weights=result,
        objective_value=portfolio_objective(result, expected_returns, parameters),
        solver=(problem.solver_stats.solver_name if problem.solver_stats else None),
    )


class MeanVariancePortfolioStructure(
    DecisionStructure[float, MeanVariancePortfolioSolution, float]
):
    """Long-only, fully invested mean-variance portfolio with turnover costs."""

    structure_id = "mean_variance_portfolio"

    def solve(
        self,
        predicted_summaries: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> MeanVariancePortfolioSolution:
        return solve_mean_variance_portfolio(predicted_summaries, instance_parameters)

    def oracle(
        self,
        oracle_summaries: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> MeanVariancePortfolioSolution:
        """Solve the identical problem with realized next-period returns."""

        return solve_mean_variance_portfolio(oracle_summaries, instance_parameters)

    def trivial_policy(
        self, instance_parameters: Mapping[str, Any]
    ) -> MeanVariancePortfolioSolution:
        """Return a finite, feasible no-information portfolio policy."""

        raw_assets = _parameter(instance_parameters, "assets")
        if isinstance(raw_assets, np.ndarray):
            raw_assets = raw_assets.tolist()
        if isinstance(raw_assets, (str, bytes, bytearray)) or not isinstance(
            raw_assets, Sequence
        ):
            raise ValueError("assets must be a non-empty sequence of identifiers")
        assets = [str(asset) for asset in raw_assets]
        if not assets or len(assets) != len(set(assets)):
            raise ValueError("assets must be a non-empty list of unique identifiers")
        # Validate bounds, covariance, and the previous portfolio before
        # constructing any floor.  Expected returns are irrelevant here.
        _validated_inputs({asset: 0.0 for asset in assets}, instance_parameters)
        policy = str(instance_parameters.get("trivial_policy", "equal_weight"))
        if policy == "equal_weight":
            weights = {asset: 1.0 / len(assets) for asset in assets}
            return MeanVariancePortfolioSolution(weights=weights, objective_value=0.0)
        if policy == "previous_portfolio":
            previous = _weight_vector(
                _parameter(instance_parameters, "previous_weights", "w_prev"),
                assets,
                "previous_weights",
            )
            weights = {asset: float(value) for asset, value in zip(assets, previous)}
            return MeanVariancePortfolioSolution(weights=weights, objective_value=0.0)
        if policy == "minimum_variance":
            minimum_variance_parameters = {
                **dict(instance_parameters),
                "risk_aversion": 1.0,
                "turnover_cost": 0.0,
            }
            return solve_mean_variance_portfolio(
                {asset: 0.0 for asset in assets}, minimum_variance_parameters
            )
        raise ValueError(f"Unknown portfolio trivial policy: {policy}")

    def trivial_policies(
        self, instance_parameters: Mapping[str, Any]
    ) -> Mapping[str, MeanVariancePortfolioSolution]:
        return {
            policy: self.trivial_policy(
                {**dict(instance_parameters), "trivial_policy": policy}
            )
            for policy in ("equal_weight", "previous_portfolio", "minimum_variance")
        }

    def realized_objective(
        self,
        decision: MeanVariancePortfolioSolution,
        realized_outcomes: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> float:
        return portfolio_objective(decision.weights, realized_outcomes, instance_parameters)

    def normalize_metric(
        self,
        *,
        achieved_value: float,
        oracle_value: float,
        trivial_value: float,
    ) -> float | None:
        values = (float(achieved_value), float(oracle_value), float(trivial_value))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Metric anchors and achieved value must be finite")
        span = values[1] - values[2]
        if abs(span) <= 1e-12:
            return None
        return (values[0] - values[2]) / span


def covariance_from_rows(rows: Sequence[Sequence[float]], ridge: float) -> np.ndarray:
    """Return a finite PSD sample covariance with a declared diagonal ridge."""

    matrix = np.asarray(rows, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 1:
        raise ValueError("At least two aligned return rows are required")
    ridge_value = _as_finite_float(ridge, "ridge")
    if ridge_value < 0.0:
        raise ValueError("ridge must be nonnegative")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("return rows must be finite")
    covariance = np.atleast_2d(np.cov(matrix, rowvar=False, ddof=1))
    covariance = (covariance + covariance.T) / 2.0
    covariance += ridge_value * np.eye(covariance.shape[0])
    if not np.all(np.isfinite(covariance)):
        raise ValueError("covariance must be finite")
    return covariance


STRUCTURE = MeanVariancePortfolioStructure()
