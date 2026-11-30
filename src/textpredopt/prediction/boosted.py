"""Boosted-tree predictor: histogram gradient boosting fitted in process.

Binary tasks (CyberPatch, TimeMMD) fit ``HistGradientBoostingClassifier`` and
return the probability of the positive class. Quantile tasks fit one
``HistGradientBoostingRegressor(loss="quantile")`` per level (0.1, 0.5, 0.9) on
the fitting scale chosen by the caller (log target for demand tasks, identity
for signed returns). Six candidates cover ``max_leaf_nodes`` in (7, 15, 31) and
``l2_regularization`` in (0.0, 1.0); every other setting is fixed in
``BASE_PARAMS``. The candidate with the lowest validation predictive loss wins,
ties going to the lower candidate index (:func:`select_index`).

The module also holds the task-level helpers the boosted path needs: training
targets, target-free instance copies, and conversion of raw model output into
prediction records. Requires the ``boosted`` extra (scikit-learn).
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import numpy as np

QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
BINARY_TASKS = frozenset({"cyberpatch", "timemmd_energy"})
TARGET_FIELDS: dict[str, str] = {
    "demandshift_inventory": "realized_demand",
    "timemmd_energy": "realized_risk_event",
    "amazon_assortment": "realized_demand",
    "cyberpatch": "realized_risk_event",
    "stocknet_portfolio": "realized_return",
}
GRID: tuple[dict[str, Any], ...] = tuple(
    {"candidate_id": f"hgb_leaf{leaf}_l2_{l2:g}", "max_leaf_nodes": leaf, "l2_regularization": l2}
    for leaf in (7, 15, 31)
    for l2 in (0.0, 1.0)
)
BASE_PARAMS: dict[str, Any] = {
    "max_iter": 100,
    "learning_rate": 0.1,
    "min_samples_leaf": 20,
    "max_bins": 255,
    "early_stopping": False,
}


class BoostedError(RuntimeError):
    """Invalid inputs or a failed boosted-tree fit."""


def task_kind(task: str) -> str:
    """Return ``"binary_probability"`` or ``"quantile"`` for a task name."""
    return "binary_probability" if task in BINARY_TASKS else "quantile"


def _estimators() -> tuple[Any, Any]:
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise BoostedError("the boosted predictor needs scikit-learn: pip install 'textpredopt[boosted]'") from exc
    return HistGradientBoostingClassifier, HistGradientBoostingRegressor


def _estimator_params(params: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "max_leaf_nodes": int(params["max_leaf_nodes"]),
        "l2_regularization": float(params["l2_regularization"]),
    }


def _check_arrays(x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_tr = np.asarray(x_train)
    y_tr = np.asarray(y_train).reshape(-1)
    x_ev = np.asarray(x_eval)
    for name, array in (("x_train", x_tr), ("y_train", y_tr), ("x_eval", x_ev)):
        if array.dtype.kind not in "biuf" or not np.isfinite(array).all():
            raise BoostedError(f"{name} must be finite numeric")
    if x_tr.ndim != 2 or x_ev.ndim != 2 or x_tr.shape[1] != x_ev.shape[1]:
        raise BoostedError("feature matrix shape mismatch")
    if x_tr.shape[0] != y_tr.shape[0] or not len(y_tr) or not len(x_ev):
        raise BoostedError("empty or inconsistent training/evaluation shapes")
    return x_tr.astype(np.float32, copy=False), y_tr, x_ev.astype(np.float32, copy=False)


def fit_predict(
    kind: str,
    params: Mapping[str, Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Fit one candidate and return raw predictions on ``x_eval``.

    Binary kind returns positive-class probabilities with shape ``(n,)``. Quantile
    kind returns shape ``(n, 3)`` for the levels in :data:`QUANTILES`, on the
    fitting scale of ``y_train``.
    """
    x_tr, y_tr, x_ev = _check_arrays(x_train, y_train, x_eval)
    classifier, regressor = _estimators()
    est = _estimator_params(params)
    if kind == "binary_probability":
        model = classifier(**BASE_PARAMS, **est, random_state=int(seed)).fit(x_tr, y_tr.astype(np.int64))
        if model.classes_.tolist() != [0, 1]:
            raise BoostedError("binary training target must contain both classes 0 and 1")
        return np.asarray(model.predict_proba(x_ev)[:, 1], dtype=np.float64)
    if kind != "quantile":
        raise BoostedError(f"unknown model kind: {kind}")
    y64 = y_tr.astype(np.float64)
    columns = [
        regressor(**BASE_PARAMS, **est, loss="quantile", quantile=q, random_state=int(seed)).fit(x_tr, y64).predict(x_ev)
        for q in QUANTILES
    ]
    return np.asarray(np.column_stack(columns), dtype=np.float64)


def fit_candidates(
    kind: str, x_train: np.ndarray, y_train: np.ndarray, x_eval: np.ndarray, seed: int
) -> dict[str, np.ndarray]:
    """Fit all six grid candidates and return predictions keyed by candidate id."""
    return {c["candidate_id"]: fit_predict(kind, c, x_train, y_train, x_eval, seed) for c in GRID}


def select_index(scores: Sequence[float]) -> int:
    """Index of the lowest score, the first candidate winning exact ties."""
    return min(range(len(scores)), key=lambda i: (scores[i], i))


def training_targets(instances: Sequence[Any], task: str) -> np.ndarray:
    """Realized target per SKU or asset row of the instances, in feature-row order."""
    field = TARGET_FIELDS[task]
    values = []
    for instance in instances:
        by_id = {str(row["sku_id"]): row for row in instance.uncertainty_targets.get("sku_targets", [])}
        for sku in instance.structured_covariates["skus"]:
            sku_id = str(sku["sku_id"])
            if sku_id not in by_id or field not in by_id[sku_id]:
                raise BoostedError(f"missing registered {field} target for {instance.instance_id}/{sku_id}")
            values.append(float(by_id[sku_id][field]))
    array = np.asarray(values, dtype=np.float64)
    if not array.size or not np.isfinite(array).all():
        raise BoostedError("training target is empty or nonfinite")
    return array


def target_free_instances(instances: Sequence[Any]) -> list[Any]:
    """Copies of test instances with every realized target set to zero."""
    from textpredopt.harness.schemas import Instance

    result = []
    for instance in instances:
        skus = instance.structured_covariates.get("skus")
        if not isinstance(skus, list) or not skus:
            raise BoostedError("test instance has no registered SKU/asset routing list")
        targets = []
        for sku in skus:
            sku_id = str(sku.get("sku_id", "")).strip()
            if not sku_id:
                raise BoostedError("test structured row has no sku_id")
            targets.append({
                "sku_id": sku_id, "realized_demand": 0.0, "realized_risk_event": 0.0,
                "realized_return": 0.0, "realized_verified_reviews": 0.0,
                "oracle_quantiles": {"q10": 0.0, "q50": 0.0, "q90": 0.0},
            })
        result.append(Instance(
            instance_id=instance.instance_id, split=instance.split,
            text_docs=copy.deepcopy(instance.text_docs),
            structured_covariates=copy.deepcopy(instance.structured_covariates),
            semantic_targets_optional=None,
            uncertainty_targets={"sku_targets": targets},
            optimization_metadata=copy.deepcopy(instance.optimization_metadata),
        ))
    return result


def prediction_records(
    *,
    task: str,
    arm_id: str,
    seed: int,
    predictor_cfg: Mapping[str, Any],
    train_instances: Sequence[Any],
    policy_instances: Sequence[Any],
    table: Any,
    raw: np.ndarray,
) -> list[Any]:
    """Convert raw model output into prediction records.

    ``policy_instances`` are the instances the output-domain policy is resolved
    from (validation instances, or target-free test instances). Quantile output
    is mapped back from the fitting scale, then projected to the task's output
    domain when a policy is registered.
    """
    from textpredopt.prediction.output_domains import (
        project_prediction_matrix,
        project_probability_vector,
        resolve_target_domain_policy,
    )
    from textpredopt.prediction.predict import build_prediction_records, build_probability_records

    cfg = dict(predictor_cfg)
    policy = resolve_target_domain_policy(cfg, task=cfg.get("output_task", task), instances=list(policy_instances))
    predictor_id = f"hgb_robustness_{arm_id}_{task}"
    if task_kind(task) == "binary_probability":
        if policy is None:
            raise BoostedError("registered binary output policy is required for boosted predictions")
        values, counts, _ = project_probability_vector(raw, policy)
        return build_probability_records(
            feature_table=table, probabilities=values, raw_probabilities=raw, predictor_id=predictor_id,
            seed=seed, output_policy=policy, projection_counts=counts)
    from textpredopt.prediction.quantile_models import _prediction_scale, resolve_log_target

    fitted_log, _ = resolve_log_target(training_targets(train_instances, task), bool(cfg.get("log_target", False)))
    raw_scale = _prediction_scale(np.asarray(raw, dtype=np.float64), fitted_log, bool(cfg.get("signed_target", False)))
    if policy is None:
        return build_prediction_records(
            feature_table=table, predictions=raw_scale, predictor_id=predictor_id, seed=seed)
    projected, counts, _ = project_prediction_matrix(raw_scale, policy)
    return build_prediction_records(
        feature_table=table, predictions=projected, raw_predictions=raw_scale, predictor_id=predictor_id,
        seed=seed, output_policy=policy, projection_counts=counts)


def validation_scores(
    *,
    task: str,
    seed: int,
    val_instances: Sequence[Any],
    optimizer_cfg: Mapping[str, Any],
    records: Sequence[Any],
) -> dict[str, float]:
    """Validation predictive loss (Brier or pinball) and event-weighted regret."""
    from textpredopt.eval.decision_metrics import event_weighted_mean
    from textpredopt.prediction.direct import DirectLLMPredictor
    from textpredopt.prediction.selection import decision_event_keys, decision_records

    predictive = (
        DirectLLMPredictor.brier_loss(list(val_instances), list(records))
        if task_kind(task) == "binary_probability"
        else DirectLLMPredictor.pinball_loss(list(val_instances), list(records))
    )
    decisions = decision_records(list(val_instances), list(records), dict(optimizer_cfg), seed=seed)
    decision = event_weighted_mean(
        [x.regret for x in decisions], decision_event_keys(list(val_instances), dict(optimizer_cfg)))
    if not np.isfinite(predictive) or not np.isfinite(decision):
        raise BoostedError("registered validation scorer returned a nonfinite value")
    return {"predictive": float(predictive), "decision": float(decision)}
