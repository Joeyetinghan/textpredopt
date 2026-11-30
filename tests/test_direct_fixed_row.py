"""Test fixed Direct forecast settings."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.prediction.direct import DirectLLMPredictor
from textpredopt.prediction import (
    bind_direct_fixed_row,
    predict_direct_fixed_row_test,
    validate_direct_fixed_row,
)
from textpredopt.representations.cache import CacheStore
from textpredopt.representations.prompt_templates import (
    FAIR_GRID_PROFILE,
    REGISTERED_PROMPT_SETTING_IDS,
)


class RecordingDirectClient:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    def extract_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
    ) -> dict[str, Any]:
        del schema, model, temperature
        self.prompts.append(prompt)
        marker = "Input JSON:\n"
        start = prompt.index(marker) + len(marker)
        end = prompt.index("\nTraining demonstrations JSON:", start)
        payload = json.loads(prompt[start:end])
        return {
            "predictions": [
                {
                    "sku_id": target["sku_id"],
                    "q10": 0.0,
                    "q50": 1.0,
                    "q90": 1.0,
                }
                for target in payload["targets"]
            ]
        }


def _instance(split: str, value: float, instance_id: str) -> Instance:
    return Instance(
        instance_id=instance_id,
        split=split,
        text_docs=[TextDocument(doc_id="note-1", doc_type="note", text="ordinary note")],
        structured_covariates={
            "context": {
                "task_type": "demandshift",
                "anchor_date": "2025-01-01",
                "region": "NE",
                "season_week": 2,
            },
            "skus": [{"sku_id": "sku-a", "base_demand": 10.0}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": "sku-a",
                    "realized_demand": value,
                    "oracle_quantiles": {"q10": value, "q50": value, "q90": value},
                }
            ]
        },
        optimization_metadata={
            "sku_params": [
                {
                    "sku_id": "sku-a",
                    "sell_price": 10.0,
                    "unit_cost": 4.0,
                    "salvage_value": 0.0,
                }
            ],
            "capacity": 4.0,
        },
    )


def _profile() -> list[dict[str, Any]]:
    return [
        {
            "prompt_version": setting_id,
            "prompt_setting_id": setting_id,
            "prompt_mode": mode,
            "temperature": 0.0,
            "demonstrations": False,
            "max_examples": 0,
        }
        for setting_id in REGISTERED_PROMPT_SETTING_IDS
        for mode in ("prediction_only", "decision_aware")
    ]


def _arm(tmp_path: Path, client: RecordingDirectClient) -> DirectLLMPredictor:
    return DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "predictor_id": "fixed-row-test-arm",
            "provider": "fake",
            "selection_profile": FAIR_GRID_PROFILE,
            "candidate_budget": 6,
            "require_selection": True,
            "candidates": _profile(),
            "demonstrations": {"enabled": False, "max_examples": 0},
        },
        cache_store=CacheStore(tmp_path / "cache", mode="off"),
        trace_dir=tmp_path / "traces",
        client=client,
    )


def _row_id(setting_id: str, mode: str) -> str:
    return f"demandshift_inventory::direct::{setting_id}::{mode}"


def test_fixed_row_validates_complete_profile_then_routes_one_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = RecordingDirectClient()
    arm = _arm(tmp_path, client)
    train = [_instance("train", 1.0, "train-1")]
    val = [_instance("val", 1.0, "val-1")]
    test = [_instance("test_id", 987654321.0, "test-1")]
    fit_splits: list[list[str]] = []
    prediction_splits: list[tuple[str, str]] = []
    original_fit = arm.fit
    original_predict_results = arm.predict_split_results
    original_predict_split = arm.predict_split

    def record_fit(instances: list[Instance]) -> None:
        fit_splits.append([instance.split for instance in instances])
        original_fit(instances)

    def record_prediction(instances: list[Instance], **kwargs: Any):
        prediction_splits.append((instances[0].split, str(kwargs.get("phase"))))
        return original_predict_results(instances, **kwargs)

    def record_test_prediction(instances: list[Instance], **kwargs: Any):
        assert "allow_unselected_test" not in kwargs
        return original_predict_split(instances, **kwargs)

    monkeypatch.setattr(arm, "fit", record_fit)
    monkeypatch.setattr(arm, "predict_split_results", record_prediction)
    monkeypatch.setattr(arm, "predict_split", record_test_prediction)

    setting_id = REGISTERED_PROMPT_SETTING_IDS[1]
    mode = "decision_aware"
    validated = validate_direct_fixed_row(
        arm,
        train,
        val,
        row_id=_row_id(setting_id, mode),
        prompt_version=setting_id,
        prompt_mode=mode,
        optimizer_config={
            "optimizer": "newsvendor_saa",
            "optimizer_id": "newsvendor_saa",
            "scenario_probabilities": [0.25, 0.5, 0.25],
        },
        candidate_profile=_profile(),
    )

    assert fit_splits == [["train"]]
    assert prediction_splits == [("val", "validation")]
    assert len(validated.selection.candidates) == 1
    assert validated.selection.selected_candidate["prompt_version"] == setting_id
    assert validated.selection.selected_candidate["prompt_mode"] == mode
    assert validated.selection.selection_split == "val"
    assert not validated.selection.test_called_during_selection
    assert validated.binding.selection_profile == FAIR_GRID_PROFILE
    assert arm.selection_profile == FAIR_GRID_PROFILE
    assert len(client.prompts) == 1
    assert "987654321" not in client.prompts[0]

    records = predict_direct_fixed_row_test(arm, test, validated)
    assert prediction_splits == [("val", "validation"), ("test_id", "test")]
    assert len(records) == 1
    assert records[0].instance_id == "test-1"
    assert "987654321" not in client.prompts[1]
    receipt = validated.to_dict()
    assert receipt["row_id"] == _row_id(setting_id, mode)
    assert receipt["selection_profile"] == FAIR_GRID_PROFILE
    assert receipt["validation_selection_scope"] == "single_ex_ante_bound_candidate"
    assert receipt["validation_selection"]["selection_splits"] == ["train", "val"]
    # The nested low-level selector accurately reports that it scored a
    # singleton without performing a six-way fair-profile search.
    assert receipt["validation_selection"]["selection_profile"] is None


@pytest.mark.parametrize("profile_kind", ["missing", "duplicate", "wrong_version"])
def test_invalid_full_profile_fails_before_fit_or_provider_call(
    tmp_path: Path,
    profile_kind: str,
) -> None:
    client = RecordingDirectClient()
    arm = _arm(tmp_path, client)
    profile = _profile()
    if profile_kind == "missing":
        profile.pop()
    elif profile_kind == "duplicate":
        profile[-1] = copy.deepcopy(profile[0])
    else:
        profile[0]["prompt_version"] = "unregistered-version"

    with pytest.raises(ValueError):
        bind_direct_fixed_row(
            arm,
            row_id=_row_id(REGISTERED_PROMPT_SETTING_IDS[0], "prediction_only"),
            prompt_version=REGISTERED_PROMPT_SETTING_IDS[0],
            prompt_mode="prediction_only",
            candidate_profile=profile,
        )
    assert not arm._fitted
    assert client.prompts == []


def test_wrong_fixed_row_identity_fails_before_fit_or_provider_call(
    tmp_path: Path,
) -> None:
    client = RecordingDirectClient()
    arm = _arm(tmp_path, client)
    setting_id = REGISTERED_PROMPT_SETTING_IDS[0]
    with pytest.raises(ValueError, match="row id does not match"):
        bind_direct_fixed_row(
            arm,
            row_id="demandshift_inventory::direct::evidence_neutral_v1::decision_aware",
            prompt_version=setting_id,
            prompt_mode="prediction_only",
            candidate_profile=_profile(),
        )
    assert not arm._fitted
    assert client.prompts == []


def test_explicit_profile_must_match_predictor_configuration_before_fit_or_request(
    tmp_path: Path,
) -> None:
    client = RecordingDirectClient()
    arm = _arm(tmp_path, client)
    alternate_profile = _profile()
    for candidate in alternate_profile:
        candidate["temperature"] = 0.5
    setting_id = REGISTERED_PROMPT_SETTING_IDS[0]
    with pytest.raises(ValueError, match="match the predictor's configured profile"):
        bind_direct_fixed_row(
            arm,
            row_id=_row_id(setting_id, "prediction_only"),
            prompt_version=setting_id,
            prompt_mode="prediction_only",
            candidate_profile=alternate_profile,
        )
    assert not arm._fitted
    assert client.prompts == []


def test_registered_prompt_rows_have_distinct_direct_cache_identities(
    tmp_path: Path,
) -> None:
    arm = _arm(tmp_path, RecordingDirectClient())
    instance = _instance("val", 1.0, "val-cache-identity")
    keys: set[str] = set()
    for setting_id in REGISTERED_PROMPT_SETTING_IDS[:2]:
        candidate = {
            **_profile()[0],
            "prompt_version": setting_id,
            "prompt_setting_id": setting_id,
        }
        prompt = arm.prompt_for(
            instance,
            prompt_version=setting_id,
            prompt_setting_id=setting_id,
            prompt_mode="prediction_only",
        )
        identity = arm._request_identity(
            instance,
            prompt,
            phase="validation",
            candidate=candidate,
        )
        keys.add(arm._cache_key(identity))
    assert len(keys) == 2
