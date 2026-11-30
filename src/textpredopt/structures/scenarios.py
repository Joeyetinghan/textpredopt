"""Scenario assembly from prediction records and oracle targets."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from textpredopt.harness.schemas import Instance, PredictionRecord


def scenarios_from_predictions(
    predictions: list[PredictionRecord], probabilities: tuple[float, float, float]
) -> dict[str, list[tuple[float, float]]]:
    grouped: dict[str, list[tuple[float, float]]] = {}
    for record in predictions:
        grouped[record.sku_id] = [
            (float(record.quantiles["q10"]), probabilities[0]),
            (float(record.quantiles["q50"]), probabilities[1]),
            (float(record.quantiles["q90"]), probabilities[2]),
        ]
    return grouped


def oracle_scenarios_from_instance(
    instance: Instance, probabilities: tuple[float, float, float]
) -> dict[str, list[tuple[float, float]]]:
    output: dict[str, list[tuple[float, float]]] = {}
    for target in instance.uncertainty_targets["sku_targets"]:
        oracle = target["oracle_quantiles"]
        output[target["sku_id"]] = [
            (float(oracle["q10"]), probabilities[0]),
            (float(oracle["q50"]), probabilities[1]),
            (float(oracle["q90"]), probabilities[2]),
        ]
    return output


def prediction_records_by_instance(
    records: list[PredictionRecord],
) -> dict[str, list[PredictionRecord]]:
    grouped: dict[str, list[PredictionRecord]] = defaultdict(list)
    for record in records:
        grouped[record.instance_id].append(record)
    return grouped


def realized_demand_by_instance(instance: Instance) -> dict[str, float]:
    return {
        item["sku_id"]: float(item["realized_demand"]) for item in instance.uncertainty_targets["sku_targets"]
    }


def sku_params(instance: Instance) -> dict[str, dict[str, Any]]:
    return {item["sku_id"]: dict(item) for item in instance.optimization_metadata["sku_params"]}


def coupled_instance_groups(
    instances: list[Instance], coupling_key: str | None
) -> list[list[Instance]]:
    """Group instances into the sets that share one budget-knapsack solve.

    ``coupling_key`` names a key in ``optimization_metadata``. When it is
    ``None`` every instance in the split shares one budget, which is what the
    CyberActWait cells declare: the remediation budget is a property of the
    evaluation window, not of any one day. A cell whose budget is periodic --
    a portfolio's capital budget resets each trading day -- names the key
    carrying that period, and each group is then solved on its own.

    Groups are returned in first-appearance order and preserve the order of the
    instances inside them, so a caller can rebuild the split's original
    ordering from the groups.
    """

    if coupling_key is None:
        return [list(instances)]
    groups: dict[str, list[Instance]] = {}
    for instance in instances:
        if coupling_key not in instance.optimization_metadata:
            raise ValueError(
                f"Instance {instance.instance_id} carries no optimization_metadata"
                f" key {coupling_key!r} to couple on"
            )
        groups.setdefault(
            str(instance.optimization_metadata[coupling_key]), []
        ).append(instance)
    return list(groups.values())
