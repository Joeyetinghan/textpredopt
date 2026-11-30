"""Tests for prediction output domains and projection."""

from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np
import pytest

from textpredopt.harness.schemas import (
    ExtractionRecord,
    Instance,
    PredictionRecord,
    SchemaValidationError,
    TextDocument,
)
from textpredopt.eval.aggregate import aggregate_run
from textpredopt.prediction.features import DictVectorizerLite
from textpredopt.prediction.output_domains import (
    SHARED_TARGET_DOMAIN_POLICY_ID,
    project_prediction_matrix,
    project_quantiles,
    resolve_target_domain_policy,
)
from textpredopt.prediction.quantile_models import QuantileModelArtifact
from textpredopt.prediction.selection import (
    FittedArm,
    decision_records,
    fit_arm,
    predict_arm,
    predictive_pinball_loss,
)


def _instance(
    task: str = "demandshift_inventory",
    *,
    value: float = 4.0,
    split: str = "test_id",
    stocknet_contract: str | None = None,
    cash_rate_daily: float | None = None,
) -> Instance:
    context = {
        "task_type": task,
        "anchor_date": "2025-01-01",
        "sku": "s",
    }
    target = {
        "sku_id": "s",
        "realized_demand": value,
        "oracle_quantiles": {"q10": value, "q50": value, "q90": value},
    }
    metadata: dict[str, object] = {
        "sku_params": [
            {
                "sku_id": "s",
                "sell_price": 10.0,
                "unit_cost": 4.0,
                "salvage_value": 0.0,
            }
        ],
        "capacity": 20.0,
    }
    if stocknet_contract is not None:
        context["label_type"] = stocknet_contract
        target["label_type"] = stocknet_contract
        target["realized_return"] = value
        metadata["optimizer_type"] = "mean_variance_portfolio"
        metadata["cash_rate_daily"] = cash_rate_daily
    return Instance(
        instance_id=f"{task}-{split}",
        split=split,
        text_docs=[TextDocument(doc_id="d", text="anchor", doc_type="note")],
        structured_covariates={
            "context": context,
            "skus": [{"sku_id": "s", "base_demand": 8.0}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={"sku_targets": [target]},
        optimization_metadata=metadata,
    )


def _policy(task: str, contract: str, **extra: object):
    spec = {
        "output_policy": {
            "policy_id": SHARED_TARGET_DOMAIN_POLICY_ID,
            "target_contract": contract,
            **extra,
        },
        "output_task": task,
    }
    return resolve_target_domain_policy(spec)


def test_shared_policy_projects_each_domain_without_rescuing_invalid_quantiles() -> None:
    binary = _policy("cyberpatch", "binary_event")
    demand = _policy("amazon_assortment", "nonnegative_demand")
    stocknet = _policy(
        "stocknet_portfolio",
        "next_day_excess_return",
        cash_rate_daily=0.0001,
    )

    projected, count = project_quantiles(np.asarray([-0.2, 0.5, 1.2]), binary)
    assert projected.tolist() == [0.0, 0.5, 1.0]
    assert count == 2

    projected, count = project_quantiles(np.asarray([-5.0, 2_000_000.0, 3_000_000.0]), demand)
    assert projected.tolist() == [0.0, 2_000_000.0, 3_000_000.0]
    assert count == 1

    projected, count = project_quantiles(np.asarray([-2.0, -0.5, 0.5]), stocknet)
    assert projected.tolist() == [-1.0001, -0.5, 0.5]
    assert count == 1

    with pytest.raises(ValueError, match="finite"):
        project_quantiles(np.asarray([0.0, np.inf, 1.0]), binary)
    with pytest.raises(ValueError, match="ordered"):
        project_quantiles(np.asarray([0.5, 0.1, 0.9]), binary)


def test_stocknet_policy_requires_explicit_contract_and_matching_cash_rate() -> None:
    spec = {
        "output_policy": {
            "policy_id": SHARED_TARGET_DOMAIN_POLICY_ID,
            "target_contract": "next_day_excess_return",
            "cash_rate_daily": 0.0001,
        },
        "output_task": "stocknet_portfolio",
    }
    with pytest.raises(ValueError, match="unknown StockNet target contract"):
        resolve_target_domain_policy(spec, instances=[_instance("stocknet_portfolio")])

    with pytest.raises(ValueError, match="cash-rate mismatch"):
        resolve_target_domain_policy(
            spec,
            instances=[
                _instance(
                    "stocknet_portfolio",
                    stocknet_contract="next_day_excess_return",
                    cash_rate_daily=0.0002,
                )
            ],
        )

    policy = resolve_target_domain_policy(
        spec,
        instances=[
            _instance(
                "stocknet_portfolio",
                stocknet_contract="next_day_excess_return",
                cash_rate_daily=0.0001,
            )
        ],
    )
    assert policy.identity()["cash_rate_daily"] == 0.0001


def test_policy_prediction_record_roundtrip_requires_raw_values() -> None:
    record = PredictionRecord(
        instance_id="i",
        sku_id="s",
        predictor_id="p",
        quantiles={"q10": 0.0, "q50": 2_000_000.0, "q90": 3_000_000.0},
        split="test_id",
        seed=3,
        raw_quantiles={"q10": -5.0, "q50": 2_000_000.0, "q90": 3_000_000.0},
        output_policy_id=SHARED_TARGET_DOMAIN_POLICY_ID,
        projection_count=1,
    )
    assert PredictionRecord.from_dict(record.to_dict()).to_dict() == record.to_dict()
    with pytest.raises(SchemaValidationError, match="lossless raw_quantiles"):
        PredictionRecord(
            instance_id="i",
            sku_id="s",
            predictor_id="p",
            quantiles={"q10": 0.0, "q50": 1.0, "q90": 1.0},
            split="test_id",
            seed=3,
            output_policy_id=SHARED_TARGET_DOMAIN_POLICY_ID,
        )


def test_fitted_policy_projects_records_used_by_prediction_and_decision_metrics() -> None:
    instance = _instance(value=4.0)

    class EmptyExtractor:
        # The fitted alignment guard permits an empty extraction set only for
        # an explicitly structured-only arm.  Keep this lightweight fixture's
        # contract explicit instead of relying on the pre-guard permissive
        # behavior.
        representation_kind = "structured_only"

        def extract_all(self, instances: list[Instance]) -> list[ExtractionRecord]:
            return []

    class FixedModel:
        def predict(self, matrix: np.ndarray) -> np.ndarray:
            assert matrix.shape == (1, 0)
            return np.asarray([[-5.0, 2_000_000.0, 3_000_000.0]])

    policy_config = {
        "predictor_id": "quantile_linear_demandshift_shared_target_domain_v1",
        "output_task": "demandshift_inventory",
        "output_policy": {
            "policy_id": SHARED_TARGET_DOMAIN_POLICY_ID,
            "target_contract": "nonnegative_demand",
        },
        "interactions": False,
    }
    fitted = FittedArm(
        model=FixedModel(),
        vectorizer=DictVectorizerLite(),
        artifact=QuantileModelArtifact(
            predictor_id=policy_config["predictor_id"],
            backend="numpy",
            quantiles=[0.1, 0.5, 0.9],
            feature_names=[],
            parameters={"output_policy": _policy("demandshift_inventory", "nonnegative_demand").identity()},
        ),
        extractor=EmptyExtractor(),
        extractor_config={},
        predictor_config=policy_config,
    )
    records, _ = predict_arm(fitted, [instance], seed=5)
    assert records[0].quantiles == {"q10": 0.0, "q50": 2_000_000.0, "q90": 3_000_000.0}
    assert records[0].raw_quantiles == {"q10": -5.0, "q50": 2_000_000.0, "q90": 3_000_000.0}
    assert records[0].projection_count == 1
    # Both validation criteria consume this same projected record list.
    assert predictive_pinball_loss([instance], records) >= 0.0
    decisions = decision_records(
        [instance], records, {"optimizer": "newsvendor_saa", "optimizer_id": "newsvendor_saa", "scenario_probabilities": [0.25, 0.5, 0.25]}, seed=5
    )
    assert len(decisions) == 1


def test_fitted_artifact_policy_identity_survives_json_checkpoint() -> None:
    instance = _instance(value=4.0)
    fitted = fit_arm(
        [instance],
        {
            "extractor": "structured_only",
            "extractor_id": "structured_only",
            "schema_version": "demandshift_inventory_v1",
        },
        {
            "predictor": "quantile_linear_auto",
            "predictor_id": "quantile_linear_demandshift_shared_target_domain_v1",
            "output_task": "demandshift_inventory",
            "output_policy": {
                "policy_id": SHARED_TARGET_DOMAIN_POLICY_ID,
                "target_contract": "nonnegative_demand",
            },
            "backend": "numpy",
            "log_target": False,
            "signed_target": False,
            "quantiles": [0.1, 0.5, 0.9],
            "learning_rate": 0.01,
            "epochs": 2,
            "l2_penalty": 0.001,
        },
        {},
        seed=0,
    )
    artifact = fitted.artifact
    policy = _policy("demandshift_inventory", "nonnegative_demand")
    assert artifact.parameters["output_policy"] == policy.identity()
    restored = json.loads(json.dumps(asdict(artifact)))
    assert restored["parameters"]["output_policy"] == policy.identity()
    assert restored["parameters"]["output_policy"]["upper"] is None


def test_aggregate_report_requires_and_records_full_policy_identity() -> None:
    policy = _policy("demandshift_inventory", "nonnegative_demand")
    instance = _instance(value=4.0)
    record = PredictionRecord(
        instance_id=instance.instance_id,
        sku_id="s",
        predictor_id="p",
        quantiles={"q10": 0.0, "q50": 4.0, "q90": 4.0},
        split=instance.split,
        seed=0,
        raw_quantiles={"q10": -2.0, "q50": 4.0, "q90": 4.0},
        output_policy_id=policy.policy_id,
        projection_count=1,
    )
    report = aggregate_run(
        run_id="r",
        instances=[instance],
        extractions=[],
        predictions=[record],
        decisions=[],
        predictor_metadata={"output_policy": policy.identity()},
    )
    assert report["prediction"]["output_domain_projection"]["policy"] == policy.identity()
    with pytest.raises(ValueError, match="matching policy metadata"):
        aggregate_run(
            run_id="r",
            instances=[instance],
            extractions=[],
            predictions=[record],
            decisions=[],
            predictor_metadata={},
        )
