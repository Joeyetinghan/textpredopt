"""Tests for benchmark record schemas."""

from __future__ import annotations

import pytest

from textpredopt.benchmark.schemas import (
    DecisionRecord,
    ExtractionRecord,
    Instance,
    PredictionRecord,
    SchemaValidationError,
    TextDocument,
    inventory_semantic_template,
    validate_inventory_semantic_payload,
)


def test_round_trip_records() -> None:
    doc = TextDocument(doc_id="doc-1", text="market note", doc_type="brief", metadata={"a": 1})
    instance = Instance(
        instance_id="inst-1",
        split="train",
        text_docs=[doc],
        structured_covariates={"context": {}, "skus": []},
        semantic_targets_optional=inventory_semantic_template(),
        uncertainty_targets={"sku_targets": []},
        optimization_metadata={"capacity": 0.0, "sku_params": []},
    )
    extraction = ExtractionRecord(
        instance_id="inst-1",
        extractor_id="oracle_semantic",
        representation_kind="semantic_oracle",
        schema_version="demandshift_inventory_v1",
        features=inventory_semantic_template(),
        raw_output_optional=None,
        parse_ok=True,
        cache_key="k1",
    )
    prediction = PredictionRecord(
        instance_id="inst-1",
        sku_id="sku-1",
        predictor_id="p1",
        quantiles={"q10": 1.0, "q50": 2.0, "q90": 3.0},
        split="train",
        seed=7,
    )
    decision = DecisionRecord(
        instance_id="inst-1",
        optimizer_id="o1",
        orders_by_sku={"sku-1": 1.5},
        objective_value=1.0,
        realized_profit=0.8,
        regret=0.1,
    )
    assert Instance.from_dict(instance.to_dict()).to_dict() == instance.to_dict()
    assert ExtractionRecord.from_dict(extraction.to_dict()).to_dict() == extraction.to_dict()
    assert PredictionRecord.from_dict(prediction.to_dict()).to_dict() == prediction.to_dict()
    assert DecisionRecord.from_dict(decision.to_dict()).to_dict() == decision.to_dict()


def test_invalid_split_rejected() -> None:
    with pytest.raises(SchemaValidationError):
        Instance(
            instance_id="bad",
            split="oops",
            text_docs=[TextDocument(doc_id="doc", text="x", doc_type="brief", metadata={})],
            structured_covariates={"context": {}, "skus": []},
            semantic_targets_optional=None,
            uncertainty_targets={"sku_targets": []},
            optimization_metadata={"capacity": 0.0, "sku_params": []},
        )


def test_semantic_payload_validation() -> None:
    payload = validate_inventory_semantic_payload(inventory_semantic_template())
    assert payload["global_state"]["volatility_regime"] == "medium"
    assert payload["risk_signals"]["supply_risk"] == 0.0
