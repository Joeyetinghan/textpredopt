"""Evaluate Patch Prioritization using forward validation and monthly capacity.

The fitting months precede the test month by the outcome horizon. This module
selects and calibrates forecasts on forward folds, then scores the test month
only after its predictions are committed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from textpredopt.harness.schemas import Instance
from textpredopt.prediction import boosted, capacity_protocol as capacity
from textpredopt.prediction import predictor_check_v1 as registered
from textpredopt.prediction.cyberpatch_feature_policy_v3 import CyberPatchFeaturePolicyV3
from textpredopt.prediction.features import FeatureTable
from textpredopt.prediction.train import train_binary_probability_model
from textpredopt.representations.base import build_extractor
from textpredopt.structures.capacity_knapsack import clip_probabilities

from textpredopt.structures.threshold_act_wait import predicted_probability_from_record

from ._io import digest, json_text
from .build import RequestBuilder
from .configuration import (
    COUNT_FIELDS, DEFAULT_SELECTION, FEATURE_METHODS, MODEL_LABELS, SelectionMode, config, method_kind, selection_criterion,
)
from .evaluate import DIRECT_FALLBACK, direct_counts
from .embeddings import EmbeddingFeatures
from .patch_inputs import PatchMonth
from .replies import Replies, ReplyFeatures, direct_records


@dataclass(frozen=True)
class _Features:
    training: FeatureTable
    forecast: np.ndarray
    outcomes: np.ndarray


class _MonthlyFeatures:
    def __init__(self, origin: PatchMonth, plan: dict[str, Any], method: str,
                 model: str | None, replies: Replies | None, vectors: Path | None) -> None:
        """Prepare the historical cohorts and decode model replies once."""
        self.origin_unit = origin.unit
        self.months = {month: PatchMonth(origin.directory, month) for month in plan["fit_months"]}
        self.months[origin.unit] = origin
        self.method = method
        self.kind = method_kind(origin.task, method)
        if self.kind == "direct":
            raise ValueError("Direct forecasts do not fit monthly features")
        self.settings = config(origin.task)
        self.embedding = EmbeddingFeatures(method, vectors) if self.kind == "embedding" else None
        self.replies: dict[str, ReplyFeatures] = {}
        if self.kind == "extraction":
            if model is None or replies is None:
                raise ValueError(f"{method} requires a model, request bundle, and reply file")
            builder = RequestBuilder(model, method, origin.task, self.settings["monthly_optimizer"])
            for month, period in self.months.items():
                self.replies[month] = ReplyFeatures(builder, period, replies, {period.split: period.features(period.split)})

    def _training_month(self, month: str) -> list[Instance]:
        period = self.months[month]
        stored = self.replies.get(month)
        invalid = stored.invalid[period.split] if stored else set()
        return [item for item in period.features(period.split) if item.instance_id not in invalid]

    def fold(self, train_months: Sequence[str], predict_month: str) -> _Features:
        """Fit features on historical months and transform the forecast month."""
        training = {month: self._training_month(month) for month in train_months}
        train = [item for items in training.values() for item in items]
        test_period = self.months[predict_month]
        test = list(test_period.features(test_period.split))
        outcomes = np.asarray([self.months[month].events[item_id] for month, items in training.items()
                               for item_id in PatchMonth.ids_from(items)], dtype=float)
        if self.replies:
            train_records = [record for month, items in training.items()
                             for record in self.replies[month].extract_all(items)]
            test_records = self.replies[predict_month].extract_all(test)
        else:
            train_records = test_records = None
        # Replay uses the cohort's request split above. The feature policy sees
        # the role of each cohort in this fit, after the maturity schedule.
        train = [replace(item, split="train") for item in train]
        predict_split = "test_id" if predict_month == self.origin_unit else "val"
        test = [replace(item, split=predict_split) for item in test]
        if self.kind == "tfidf":
            extractor = build_extractor(self.settings[self.method])
            extractor.fit(train)
            train_records, test_records = extractor.extract_all(train), extractor.extract_all(test)
        policy = CyberPatchFeaturePolicyV3()
        state = policy.fit(train, train_records)
        training_table = policy.transform(train, train_records, state)
        test_matrix = policy.transform(test, test_records, state).matrix
        if self.embedding is not None:
            train_vectors = self.embedding.extract_all(train)
            test_vectors = self.embedding.extract_all(test)
            train_matrix = np.asarray([list(record.features.values()) for record in train_vectors])
            test_vectors_matrix = np.asarray([list(record.features.values()) for record in test_vectors])
            training_table.matrix = np.hstack([train_matrix, training_table.matrix])
            training_table.feature_names = [*train_vectors[0].features, *training_table.feature_names]
            test_matrix = np.hstack([test_vectors_matrix, test_matrix])
        training_table.realized = outcomes
        return _Features(training_table, test_matrix, outcomes)


def _candidate_grid(family: str, settings: dict[str, Any]) -> dict[str, float]:
    if family == "boosted":
        # The published tie break uses the order of the registered tree grid.
        return {entry["candidate_id"]: float(index) for index, entry in enumerate(boosted.GRID, start=1)}
    grid = settings["candidate_grid"]
    return dict(zip(grid["candidate_ids"], grid["l2_penalty"], strict=True))


def _fit(features: _Features, family: str, candidate: str, penalty: float,
         settings: dict[str, Any], seed: int) -> np.ndarray:
    if family == "boosted":
        params = next(entry for entry in boosted.GRID if entry["candidate_id"] == candidate)
        return boosted.fit_predict("binary_probability", params, features.training.matrix,
                                   features.outcomes, features.forecast, seed)
    model, _ = train_binary_probability_model(features.training, {**settings, "l2_penalty": penalty})
    return model.predict_probability(features.forecast)


def _monthly_forecasts(
    origin: PatchMonth, source: _MonthlyFeatures, plan: dict[str, Any], families: Sequence[str], *,
    selection_mode: SelectionMode,
) -> dict[str, tuple[dict[str, float], dict[str, Any]]]:
    settings = source.settings["monthly_predictor"]
    seed = source.settings["monthly_fit_seed"]
    criterion = selection_criterion(selection_mode)
    grids = {family: _candidate_grid(family, settings) for family in families}
    forecasts: dict[str, Any] = {family: {key: {} for key in grid} for family, grid in grids.items()}
    folds = {}
    for fold in plan["forward_folds"]:
        month = fold["fold_month"]
        period = source.months[month]
        features = source.fold(fold["train_months"], month)
        ids = PatchMonth.ids_from(period.features(period.split))
        folds[month] = {"sku_params": period.costs, "labels": period.events}
        for family, grid in grids.items():
            for key, penalty in grid.items():
                values = _fit(features, family, key, penalty, settings, seed)
                forecasts[family][key][month] = dict(zip(ids, values.tolist(), strict=True))
    final = source.fold(plan["final_train_months"], origin.unit)
    output = {}
    for family, grid in grids.items():
        predictions = forecasts[family]
        if criterion == "predictive":
            winner = min(grid, key=lambda key: _pooled_brier(folds, predictions[key]))
        else:
            winner = capacity.select_candidate(folds=folds, candidate_predictions=predictions, candidate_l2=grid)["winner"]
        calibration = capacity.calibrate_winner(winner=winner, folds=folds, candidate_predictions=predictions)
        raw = _fit(final, family, winner, grid[winner], settings, seed)
        calibrated = capacity.apply_calibration(calibration, raw)
        ids = PatchMonth.ids_from(origin.features(origin.split))
        output[family] = dict(zip(ids, calibrated.tolist(), strict=True)), {"winner": winner}
    return output


def _pooled_brier(folds: dict[str, Any], predictions: dict[str, dict[str, float]]) -> float:
    squared_error = 0.0
    count = 0
    for month in sorted(folds):
        labels = folds[month]["labels"]
        items = sorted(labels)
        # Use the same probability bounds as the paper's capacity validation.
        clipped, _, _ = clip_probabilities(items, predictions[month])
        for item in items:
            squared_error += (clipped[item] - labels[item]) ** 2
        count += len(items)
    return squared_error / count


def _direct(origin: PatchMonth, plan: dict[str, Any], builder: RequestBuilder,
            replies: Replies, work: Path) -> tuple[dict[str, float], dict[str, int]]:
    instances = origin.features("test_id")
    records, failed = direct_records(builder, origin, instances, replies, work / "direct")
    probabilities = {item.sku_id: predicted_probability_from_record(item) for item in records}
    missing = set(origin.costs) - probabilities.keys()
    counts = direct_counts(len(instances), len(missing))
    counts["invalid_reply_count"] = len(failed)
    if missing:
        source = _MonthlyFeatures(origin, plan, "notext", None, None, None)
        family = DIRECT_FALLBACK[origin.task]
        fallback, _ = _monthly_forecasts(origin, source, plan, (family,), selection_mode=DEFAULT_SELECTION)[family]
        probabilities.update((key, fallback[key]) for key in missing)
    return probabilities, counts


def evaluate_month(
    origin: PatchMonth, *, methods: Sequence[str], families: Sequence[str], work: Path,
    model: str | None, replies: Replies | None, vectors: Path | None,
    selection_mode: SelectionMode = DEFAULT_SELECTION,
) -> list[dict[str, Any]]:
    """Commit calibrated or direct probabilities and score the month's decisions."""
    plan = capacity.origin_schedule(origin.unit)
    committed = []
    for method in methods:
        kind = method_kind(origin.task, method)
        label = FEATURE_METHODS.get(method)
        if label is None:
            if model is None or replies is None:
                raise ValueError(f"{method} requires a model, request bundle, and reply file")
            label = f"{MODEL_LABELS[model]}-{method.title()}"
        if kind == "direct":
            assert model is not None and replies is not None
            builder = RequestBuilder(model, method, origin.task, config(origin.task)["monthly_optimizer"])
            results = {"direct": _direct(origin, plan, builder, replies, work)}
        else:
            source = _MonthlyFeatures(origin, plan, method, model, replies, vectors)
            results = _monthly_forecasts(origin, source, plan, families, selection_mode=selection_mode)
        for family, (predictions, selected) in results.items():
            if kind == "extraction":
                invalid = len(source.replies[origin.unit].invalid[origin.split])
                validation_invalid = sum(len(source.replies[month].invalid[source.months[month].split])
                                         for month in (fold["fold_month"] for fold in plan["forward_folds"]))
                selected.update(usable_count=len(predictions) - invalid, fallback_count=0, invalid_reply_count=invalid,
                                validation_invalid_reply_count=validation_invalid, neutral_feature_count=invalid)
            elif kind == "embedding":
                selected.update(model_revision=source.embedding.model_revision,
                                vector_revision=source.embedding.vector_revision)
            rows = [{"item_id": key, "probability": value} for key, value in predictions.items()]
            signature = digest(json_text([selected, rows]).encode("utf-8"))
            committed.append(registered.commit_predictions(
                work / "predictions", task=origin.task, unit=origin.unit, family=family, arm=label,
                records=rows, selection=selected, inputs={}, pins={"forecast_sha256": signature},
            ))
    return [_score(origin, token) for token in committed]


def _score(origin: PatchMonth, token: registered.CommitToken) -> dict[str, Any]:
    body = registered.verify_commit(token)
    events = registered.open_test_labels(token, lambda: origin.events)
    probabilities = {row["item_id"]: row["probability"] for row in body["predictions"]}
    regret = capacity.fold_regret(sku_params=origin.costs, probabilities=probabilities, labels=events)
    loss = float(np.mean([(probabilities[key] - events[key]) ** 2 for key in origin.costs]))
    fields = {key: body["selection"][key] for key in (*COUNT_FIELDS, "model_revision", "vector_revision")
              if key in body["selection"]}
    return {"task": origin.task, "unit": origin.unit, "predictor": token.family,
            "method": token.arm, "loss": loss, "regret": regret, **fields}
