"""Tests for binary probability predictor selection."""

from __future__ import annotations

import numpy as np
import pytest

from textpredopt.benchmark.schemas import Instance, PredictionRecord, TextDocument
from textpredopt.prediction.selection import (
    BINARY_PROBABILITY_CANDIDATE_IDS,
    BINARY_PROBABILITY_L2_PENALTIES,
    binary_probability_candidate_signatures,
    binary_probability_candidates,
    predictive_brier_loss,
    resolve_binary_probability_candidates,
)


def _instance() -> Instance:
    return Instance(
        instance_id="i",
        split="val",
        text_docs=[TextDocument(doc_id="d", text="x", doc_type="note")],
        structured_covariates={"context": {}, "skus": [{"sku_id": "s"}]},
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [{"sku_id": "s", "realized_demand": 1.0, "realized_risk_event": 1}]
        },
        optimization_metadata={},
    )


def test_fixed_six_probability_candidates_have_unique_effective_signatures() -> None:
    candidates = binary_probability_candidates()
    assert [candidate["candidate_id"] for candidate in candidates] == list(
        BINARY_PROBABILITY_CANDIDATE_IDS
    )
    assert [candidate["l2_penalty"] for candidate in candidates] == list(
        BINARY_PROBABILITY_L2_PENALTIES
    )
    signatures = binary_probability_candidate_signatures()
    assert len(signatures) == len(set(signatures)) == 6
    assert resolve_binary_probability_candidates(
        {"prediction_kind": "binary_probability"}
    ) == candidates
    with pytest.raises(ValueError, match="six registered"):
        resolve_binary_probability_candidates(
            {
                "prediction_kind": "binary_probability",
                "candidate_grid": {"l2_penalty": [5e-4, 5e-4]},
            }
        )


def test_brier_loss_reads_realized_risk_event() -> None:
    record = PredictionRecord(
        instance_id="i",
        sku_id="s",
        predictor_id="p",
        split="val",
        seed=0,
        prediction_kind="binary_probability",
        probability=0.75,
        raw_probability=0.75,
        output_policy={
            "policy_id": "shared_target_domain_v1",
            "target_contract": "binary_event",
            "lower": 0.0,
            "upper": 1.0,
        },
    )
    assert predictive_brier_loss([_instance()], [record]) == 0.0625
