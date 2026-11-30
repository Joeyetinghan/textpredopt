"""Frozen fitting, selection and calibration policy for CyberPatch decision v3.

Library only. It reads no file, calls no model and opens no label. The arm
runner supplies predictions and labels; this module fixes how they are used.

Origin schedule
    For test month T the fit window is the 13 months T-18 .. T-6. The first 12
    (m0 .. m11, T-18 .. T-7) are the training months and m12 (T-6) is the
    validation month, as in the v2 builder. The final model of an arm is trained
    on m0 .. m11 only and predicts month T (``refit_on_train_val`` is false).

Forward out-of-fold months
    The five months m8 .. m12 are scored out of fold. For month j a model is
    trained on the fit months with index at most ``idx(j) - 6`` (at least 3
    months) and predicts month j. Every training label endpoint
    ``month_end(i) + 180 days`` is on or before ``month_end(j)``. The same rule
    gives the test origin: training months end at T-7, so their endpoints are on
    or before ``month_end(T)``.

Selection
    Each predictor candidate (the l2 grid) is scored on the five forward folds
    with the same monthly knapsack at the primary 1 percent budget. The winner
    has the lowest mean monthly regret, then the lowest pooled out-of-fold log
    loss, then the smallest l2 penalty. Candidates whose mean regret differs by
    at most ``SELECTION_REGRET_TIE`` are tied on regret (selection only; scoring
    never uses a tolerance).

Calibration
    One regularized sigmoid (Platt) map ``p = sigmoid(a * logit(raw) + b)`` is
    fitted to the winner's pooled forward out-of-fold predictions, at natural
    prevalence (no reweighting or resampling), with an L2 pull of the slope
    toward 1. It is identical for every arm. If the window has fewer than
    ``MIN_CALIBRATION_POSITIVES`` positives, or fewer negatives, or the fit does
    not converge to a slope in ``(0, MAX_SLOPE]``, the arm uses its uncalibrated
    probabilities and the reason is recorded. Raw versus calibrated is never
    chosen from test regret.

Label access
    ``label_access_months`` states which months' labels a stage may open.
"""

from __future__ import annotations

import calendar
import math
from collections.abc import Mapping, Sequence
from datetime import date, timedelta
from typing import Any

import numpy as np

from textpredopt.structures import capacity_knapsack as ck

HORIZON_DAYS = 180
TRAIN_MONTHS = 12
VALIDATION_LAG_MONTHS = 6
FOLD_LAG_MONTHS = 6
FORWARD_FOLD_INDICES = (8, 9, 10, 11, 12)
MIN_FOLD_TRAIN_MONTHS = 3

PRIMARY_FRACTION = 0.01
SELECTION_REGRET_TIE = 1e-9
SELECTION_LOGLOSS_TIE = 1e-12

MIN_CALIBRATION_POSITIVES = 5
MIN_CALIBRATION_NEGATIVES = 5
PLATT_SLOPE_L2 = 10.0
PLATT_MAX_SLOPE = 10.0
PLATT_LOGIT_CLIP = 1e-6
PLATT_MAX_ITERATIONS = 100
PLATT_GRADIENT_TOLERANCE = 1e-9
LOG_LOSS_EPSILON = 1e-12
RELIABILITY_EDGES = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0)

CALIBRATION_POLICY_ID = "platt_forward_oof_v1"


# ---------------------------------------------------------------------------
# Calendar and schedule
# ---------------------------------------------------------------------------


def month_end(key: str) -> date:
    year, month = (int(part) for part in key.split("-"))
    return date(year, month, calendar.monthrange(year, month)[1])


def shift_month(key: str, k: int) -> str:
    year, month = (int(part) for part in key.split("-"))
    index = year * 12 + (month - 1) + k
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def label_endpoint(month: str, horizon_days: int = HORIZON_DAYS) -> date:
    return month_end(month) + timedelta(days=horizon_days)


def check_label_maturity(
    fit_months: Sequence[str], predicted_month: str, horizon_days: int = HORIZON_DAYS
) -> str:
    """Every fit label endpoint must be on or before the predicted month's decision date."""

    latest = max(label_endpoint(m, horizon_days) for m in fit_months)
    if latest > month_end(predicted_month):
        raise ValueError(
            f"fit label endpoint {latest.isoformat()} is after the decision date "
            f"{month_end(predicted_month).isoformat()} of {predicted_month}"
        )
    return latest.isoformat()


def origin_schedule(test_month: str) -> dict[str, Any]:
    """Fit window, forward folds and final-model months for one origin."""

    fit_months = [shift_month(test_month, k) for k in range(-18, -5)]
    if len(fit_months) != TRAIN_MONTHS + 1:
        raise AssertionError("fit window must hold 13 months")
    train_months = fit_months[:TRAIN_MONTHS]
    validation_month = fit_months[TRAIN_MONTHS]
    if validation_month != shift_month(test_month, -VALIDATION_LAG_MONTHS):
        raise AssertionError("validation month must be T-6")
    final_endpoint = check_label_maturity(train_months, test_month)
    folds = []
    for index in FORWARD_FOLD_INDICES:
        fold_month = fit_months[index]
        fold_train = [fit_months[i] for i in range(0, index - FOLD_LAG_MONTHS + 1)]
        if len(fold_train) < MIN_FOLD_TRAIN_MONTHS:
            raise AssertionError("forward fold needs at least 3 training months")
        endpoint = check_label_maturity(fold_train, fold_month)
        folds.append(
            {
                "fold_month": fold_month,
                "fold_index": index,
                "train_months": fold_train,
                "latest_label_endpoint": endpoint,
            }
        )
    return {
        "test_month": test_month,
        "fit_months": fit_months,
        "final_train_months": train_months,
        "validation_month": validation_month,
        "final_latest_label_endpoint": final_endpoint,
        "forward_folds": folds,
        "calibration_window_months": [f["fold_month"] for f in folds],
    }


def label_access_months(test_month: str, stage: str) -> tuple[str, ...]:
    """Months whose labels a stage may open for one origin.

    ``fit``: the 13 fit months only. ``scoring``: the test month only, and only
    after the prediction freeze has been verified (enforced by the caller).
    Any other stage is refused.
    """

    schedule = origin_schedule(test_month)
    if stage == "fit":
        return tuple(schedule["fit_months"])
    if stage == "scoring":
        return (test_month,)
    raise ValueError(f"unknown label stage {stage!r}")


# ---------------------------------------------------------------------------
# Probability scores and calibration
# ---------------------------------------------------------------------------


def _as_arrays(probabilities: Sequence[float], outcomes: Sequence[float]):
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if p.shape != y.shape or p.ndim != 1 or p.size == 0:
        raise ValueError("probabilities and outcomes must be non-empty vectors of equal length")
    if not np.all(np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("probabilities must be finite and in [0, 1]")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("outcomes must be exactly 0 or 1")
    return p, y


def log_loss(probabilities: Sequence[float], outcomes: Sequence[float]) -> float:
    p, y = _as_arrays(probabilities, outcomes)
    clipped = np.clip(p, LOG_LOSS_EPSILON, 1.0 - LOG_LOSS_EPSILON)
    return float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log1p(-clipped)))


def brier_score(probabilities: Sequence[float], outcomes: Sequence[float]) -> float:
    p, y = _as_arrays(probabilities, outcomes)
    return float(np.mean((p - y) ** 2))


def probability_diagnostics(
    probabilities: Sequence[float], outcomes: Sequence[float]
) -> dict[str, Any]:
    """Proper scores and calibration diagnostics (descriptive, never used to choose)."""

    p, y = _as_arrays(probabilities, outcomes)
    prevalence = float(y.mean())
    reference_brier = float(np.mean((prevalence - y) ** 2))
    brier = brier_score(p, y)
    bins = []
    edges = RELIABILITY_EDGES
    for lo, hi in zip(edges[:-1], edges[1:]):
        upper = (p <= hi) if hi == edges[-1] else (p < hi)
        mask = (p >= lo) & upper
        count = int(mask.sum())
        bins.append(
            {
                "low": lo,
                "high": hi,
                "rows": count,
                "positives": int(y[mask].sum()) if count else 0,
                "mean_predicted": float(p[mask].mean()) if count else None,
                "observed_rate": float(y[mask].mean()) if count else None,
            }
        )
    return {
        "rows": int(p.size),
        "positives": int(y.sum()),
        "prevalence": prevalence,
        "mean_predicted": float(p.mean()),
        "calibration_in_the_large_ratio": (float(p.mean()) / prevalence) if prevalence > 0 else None,
        "brier": brier,
        "brier_constant_prevalence_reference": reference_brier,
        "brier_skill_vs_constant_prevalence": (
            1.0 - brier / reference_brier if reference_brier > 0 else None
        ),
        "log_loss": log_loss(p, y),
        "reliability_bins": bins,
    }


def _logit(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, PLATT_LOGIT_CLIP, 1.0 - PLATT_LOGIT_CLIP)
    return np.log(clipped) - np.log1p(-clipped)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def _objective(a: float, b: float, s: np.ndarray, y: np.ndarray, l2: float) -> float:
    z = a * s + b
    nll = np.sum(np.logaddexp(0.0, z) - y * z)
    return float(nll + 0.5 * l2 * (a - 1.0) ** 2)


def fit_platt(
    raw_probabilities: Sequence[float],
    outcomes: Sequence[float],
    *,
    slope_l2: float = PLATT_SLOPE_L2,
    min_positives: int = MIN_CALIBRATION_POSITIVES,
    min_negatives: int = MIN_CALIBRATION_NEGATIVES,
) -> dict[str, Any]:
    """Fit ``sigmoid(a * logit(p) + b)`` by Newton's method with backtracking.

    Natural prevalence, penalty ``0.5 * slope_l2 * (a - 1)^2``, intercept free.
    Returns a record with ``status`` of ``calibrated`` or ``fallback_uncalibrated``.
    """

    p, y = _as_arrays(raw_probabilities, outcomes)
    positives = int(y.sum())
    negatives = int(y.size - positives)
    record: dict[str, Any] = {
        "policy_id": CALIBRATION_POLICY_ID,
        "method": "platt_sigmoid_slope_l2",
        "slope_l2": float(slope_l2),
        "rows": int(y.size),
        "positives": positives,
        "negatives": negatives,
        "min_positives": int(min_positives),
        "slope": None,
        "intercept": None,
        "iterations": 0,
        "status": "fallback_uncalibrated",
        "fallback_reason": None,
    }
    if positives < min_positives:
        record["fallback_reason"] = "fewer_than_min_positives"
        return record
    if negatives < min_negatives:
        record["fallback_reason"] = "fewer_than_min_negatives"
        return record
    s = _logit(p)
    a, b = 1.0, 0.0
    current = _objective(a, b, s, y, slope_l2)
    converged = False
    for iteration in range(1, PLATT_MAX_ITERATIONS + 1):
        q = _sigmoid(a * s + b)
        residual = q - y
        gradient = np.array(
            [float(np.sum(residual * s) + slope_l2 * (a - 1.0)), float(np.sum(residual))]
        )
        if float(np.max(np.abs(gradient))) < PLATT_GRADIENT_TOLERANCE * max(1.0, float(y.size)):
            converged = True
            record["iterations"] = iteration - 1
            break
        w = q * (1.0 - q)
        hessian = np.array(
            [
                [float(np.sum(w * s * s)) + slope_l2, float(np.sum(w * s))],
                [float(np.sum(w * s)), float(np.sum(w))],
            ]
        )
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            record["fallback_reason"] = "singular_hessian"
            return record
        scale = 1.0
        while scale > 1e-12:
            trial = _objective(a - scale * step[0], b - scale * step[1], s, y, slope_l2)
            if trial <= current:
                break
            scale *= 0.5
        else:
            record["fallback_reason"] = "line_search_failed"
            return record
        a, b = a - scale * float(step[0]), b - scale * float(step[1])
        current = _objective(a, b, s, y, slope_l2)
        record["iterations"] = iteration
    if not converged:
        record["fallback_reason"] = "did_not_converge"
        return record
    if not (math.isfinite(a) and math.isfinite(b)) or not 0.0 < a <= PLATT_MAX_SLOPE:
        record["fallback_reason"] = "slope_outside_allowed_range"
        record["slope"], record["intercept"] = float(a), float(b)
        return record
    record["status"] = "calibrated"
    record["slope"], record["intercept"] = float(a), float(b)
    return record


def apply_calibration(
    calibration: Mapping[str, Any], raw_probabilities: Sequence[float]
) -> np.ndarray:
    """Apply a fitted record. A fallback record returns the raw probabilities."""

    p = np.asarray(raw_probabilities, dtype=float)
    if not np.all(np.isfinite(p)):
        raise ValueError("probabilities must be finite")
    p = np.clip(p, 0.0, 1.0)
    if calibration["status"] != "calibrated":
        return p
    return _sigmoid(float(calibration["slope"]) * _logit(p) + float(calibration["intercept"]))


# ---------------------------------------------------------------------------
# Decision-based selection on the forward folds
# ---------------------------------------------------------------------------


def fold_regret(
    *,
    sku_params: Mapping[str, Mapping[str, Any]],
    probabilities: Mapping[str, float],
    labels: Mapping[str, float],
    fraction: float = PRIMARY_FRACTION,
    cost_precision: int = ck.DEFAULT_COST_PRECISION,
    max_dp_cells: int = ck.DEFAULT_MAX_DP_CELLS,
) -> float:
    """Regret of one fold month under the monthly capacity knapsack."""

    plan = ck.solve_capacity_knapsack(
        sku_params=sku_params,
        predicted_probabilities=probabilities,
        budget_fraction=fraction,
        cost_precision=cost_precision,
        max_dp_cells=max_dp_cells,
    )
    oracle = ck.solve_capacity_knapsack(
        sku_params=sku_params,
        predicted_probabilities=labels,
        budget_fraction=fraction,
        cost_precision=cost_precision,
        max_dp_cells=max_dp_cells,
    )
    return float(
        ck.cohort_diagnostics(
            plan=plan,
            realized_events=labels,
            sku_params=sku_params,
            oracle_plan=oracle,
            budget_fraction=fraction,
            cost_precision=cost_precision,
        )["regret"]
    )


def select_candidate(
    *,
    folds: Mapping[str, Mapping[str, Any]],
    candidate_predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
    candidate_l2: Mapping[str, float],
    fraction: float = PRIMARY_FRACTION,
) -> dict[str, Any]:
    """Choose a predictor candidate from forward out-of-fold predictions.

    ``folds`` maps each fold month to ``{"sku_params": ..., "labels": ...}``.
    ``candidate_predictions`` maps candidate id to fold month to item
    probabilities. Every candidate must cover every fold month.
    """

    fold_months = sorted(folds)
    if not fold_months:
        raise ValueError("selection needs at least one fold")
    if set(candidate_predictions) != set(candidate_l2) or not candidate_predictions:
        raise ValueError("every candidate needs predictions and an l2 value")
    scored: dict[str, dict[str, Any]] = {}
    for candidate_id, by_month in candidate_predictions.items():
        if set(by_month) != set(fold_months):
            raise ValueError(f"candidate {candidate_id} does not cover every fold month")
        regrets = {}
        pooled_p: list[float] = []
        pooled_y: list[float] = []
        for month in fold_months:
            fold = folds[month]
            ids = sorted(fold["sku_params"])
            regrets[month] = fold_regret(
                sku_params=fold["sku_params"],
                probabilities=by_month[month],
                labels=fold["labels"],
                fraction=fraction,
            )
            clipped, _, _ = ck.clip_probabilities(ids, by_month[month])
            pooled_p.extend(clipped[i] for i in ids)
            pooled_y.extend(float(fold["labels"][i]) for i in ids)
        scored[candidate_id] = {
            "l2_penalty": float(candidate_l2[candidate_id]),
            "monthly_regret": regrets,
            "mean_monthly_regret": float(sum(regrets.values()) / len(regrets)),
            "pooled_log_loss": log_loss(pooled_p, pooled_y),
        }
    ids_sorted = sorted(scored, key=lambda c: (scored[c]["l2_penalty"], c))
    best_regret = min(scored[c]["mean_monthly_regret"] for c in ids_sorted)
    tier1 = [
        c for c in ids_sorted
        if scored[c]["mean_monthly_regret"] <= best_regret + SELECTION_REGRET_TIE
    ]
    best_loss = min(scored[c]["pooled_log_loss"] for c in tier1)
    tier2 = [
        c for c in tier1 if scored[c]["pooled_log_loss"] <= best_loss + SELECTION_LOGLOSS_TIE
    ]
    winner = tier2[0]  # ids_sorted order: smallest l2, then id
    return {
        "criterion": "mean_monthly_regret_at_primary_fraction_then_pooled_log_loss_then_smallest_l2",
        "fraction": float(fraction),
        "fold_months": fold_months,
        "winner": winner,
        "tied_on_regret": tier1,
        "tied_on_log_loss": tier2,
        "candidates": scored,
    }


def calibrate_winner(
    *,
    winner: str,
    folds: Mapping[str, Mapping[str, Any]],
    candidate_predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, Any]:
    """Fit the frozen calibration on the winner's pooled forward out-of-fold predictions."""

    pooled_p: list[float] = []
    pooled_y: list[float] = []
    for month in sorted(folds):
        ids = sorted(folds[month]["sku_params"])
        clipped, _, _ = ck.clip_probabilities(ids, candidate_predictions[winner][month])
        pooled_p.extend(clipped[i] for i in ids)
        pooled_y.extend(float(folds[month]["labels"][i]) for i in ids)
    record = fit_platt(pooled_p, pooled_y)
    record["window_months"] = sorted(folds)
    record["raw_window_diagnostics"] = probability_diagnostics(pooled_p, pooled_y)
    calibrated = apply_calibration(record, pooled_p)
    record["calibrated_window_diagnostics"] = probability_diagnostics(calibrated, pooled_y)
    return record
