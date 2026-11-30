"""Extraction metrics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from textpredopt.benchmark.schemas import ExtractionRecord, Instance, flatten_features


def evaluate_extractions(
    instances: list[Instance],
    records: list[ExtractionRecord],
) -> dict[str, Any]:
    record_map = {record.instance_id: record for record in records}
    parse_ok = []
    numeric_errors: list[float] = []
    categorical_matches: list[float] = []
    numeric_pairs: list[tuple[float, float]] = []
    for instance in instances:
        record = record_map.get(instance.instance_id)
        if record is None:
            continue
        parse_ok.append(float(record.parse_ok))
        if instance.semantic_targets_optional is None:
            continue
        required = {"global_state", "group_or_item_effects", "risk_signals"}
        if not required.issubset(record.features):
            continue
        global_state = record.features["global_state"]
        if not isinstance(global_state, Mapping):
            continue
        gold_payload = instance.semantic_targets_optional
        gold = flatten_features(gold_payload)
        pred = flatten_features(record.features)
        categorical_matches.extend(
            [
                float(
                    global_state.get(field) == gold_payload["global_state"].get(field)
                )
                for field in ("volatility_regime", "event_type")
            ]
        )
        categorical_prefixes = (
            "global_state.volatility_regime=",
            "global_state.event_type=",
        )
        for key, gold_value in gold.items():
            if key.startswith(categorical_prefixes) or key not in pred:
                continue
            pred_value = pred[key]
            numeric_errors.append(abs(gold_value - pred_value))
            numeric_pairs.append((gold_value, pred_value))
    correlation: float | None = None
    if len(numeric_pairs) >= 2:
        gold_values = np.asarray([pair[0] for pair in numeric_pairs], dtype=float)
        pred_values = np.asarray([pair[1] for pair in numeric_pairs], dtype=float)
        if gold_values.std() > 0 and pred_values.std() > 0:
            correlation = float(np.corrcoef(gold_values, pred_values)[0, 1])
    return {
        "parse_success_rate": float(np.mean(parse_ok)) if parse_ok else 0.0,
        "field_mae": float(np.mean(numeric_errors)) if numeric_errors else None,
        "field_accuracy": float(np.mean(categorical_matches)) if categorical_matches else None,
        "numeric_correlation": correlation,
    }
