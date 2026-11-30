"""Focused privacy and routing checks for pseudonymized StockNet direct v2."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.prediction.direct import (
    DIRECT_INFORMATION_CONTRACT,
    DirectCacheMiss,
    DirectLeakageError,
    DirectLLMPredictor,
    DirectPredictionFailure,
    DirectPredictionResult,
    eligible_optimization_input,
    direct_json_schema,
    validate_direct_output,
)
from textpredopt.prediction.direct_feature_policy_v2 import (
    DirectFeaturePolicyError,
    direct_anchor_input_v2,
    fit_direct_feature_policy_state,
)
from textpredopt.prediction.direct_feature_policy_v2 import (
    restore_routing_ids,
)


PROFILE = {
    "contract": "stocknet_origin_pseudonymization_v1",
    "version": "v1",
    "origin_id": "stocknet-fixture-origin",
    "salt_id": "stocknet-fixture-salt",
    "mapping_digest": "a" * 64,
    "train_fit_digest": "b" * 64,
}


def _token(ticker: str) -> str:
    return "<TICKER:" + hashlib.sha256(ticker.encode()).hexdigest()[:24] + ">"


def _instance(
    split: str,
    *,
    ticker: str = "AAPL",
    date: str = "2020-01-02",
    profile: dict[str, str] | None = None,
    text: str | None = None,
    realized: float = 0.012,
) -> Instance:
    profile_value = dict(PROFILE if profile is None else profile)
    public_ticker = _token(ticker)
    document_text = text or (
        f"{public_ticker} reported growth; <USERNAME:0123456789abcdef01234567> "
        "<URL:0123456789abcdef01234567> <DATE:0123456789abcdef01234567>"
    )
    return Instance(
        # This private join deliberately contains both the ticker and date.
        instance_id=f"stocknet-{ticker}-{date}-{split}",
        split=split,
        text_docs=[
            TextDocument(
                doc_id="document-0000",
                doc_type="tweet",
                text=document_text,
                metadata={
                    "stocknet_pseudonymization_profile": profile_value,
                    "stocknet_public_asset_id": public_ticker,
                },
            )
        ],
        structured_covariates={
            "context": {
                "task_type": "stocknet_portfolio",
                "anchor_date": date,
                "calendar_date": date,
                "horizon_days": 1,
                "market_session": "regular",
            },
            "skus": [
                {
                    "sku_id": ticker,
                    "sector": "technology",
                    "return_lag_1": 0.01,
                    "realized_volatility_20": 0.15,
                }
            ],
        },
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [{"sku_id": ticker, "realized_return": realized}]
        },
        optimization_metadata={
            "risk_aversion": 1.0,
            "position_limit": 0.5,
            "turnover_cost": 0.01,
            "assets": [ticker],
            "covariance_assets": [ticker],
            "covariance_row": [0.04],
            "previous_weight": 1.0,
            "previous_weights": {ticker: 1.0},
            "covariance": [[0.04]],
            "covariance_matrix": [[0.04]],
            "target_date": "2099-12-31",
            "realized_return": 998877.0,
            "oracle_weights": {ticker: 1.0},
        },
    )


def _predictor(
    tmp_path: Path,
    *,
    demonstrations: bool = False,
    cache_mode: str = "readwrite",
) -> DirectLLMPredictor:
    return DirectLLMPredictor(
        {
            "predictor": "direct_llm",
            "predictor_id": "stocknet_pseudonymized_direct_v2_test",
            "task": "stocknet_portfolio",
            "provider": "fake",
            "information_contract": DIRECT_INFORMATION_CONTRACT,
            "cache_dir": str(tmp_path / "cache"),
            "cache_mode": cache_mode,
            "trace_dir": str(tmp_path / "traces"),
            "demonstrations": {"enabled": demonstrations, "max_examples": 1},
        }
    )


def _public_prompt(predictor: DirectLLMPredictor, val: Instance, mode: str) -> str:
    return predictor.prompt_for(val, prompt_mode=mode)


def _digest(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _with_nonuniform_portfolio(
    instance: Instance,
) -> tuple[Instance, list[str], list[list[float]], list[float]]:
    """Attach a private 14-asset SPD covariance panel for context checks."""

    assets = [f"PRIVATE_ASSET_{index:02d}" for index in range(14)]
    ticker = str(instance.structured_covariates["skus"][0]["sku_id"])
    target_index = assets.index(ticker)
    lower = [
        [
            0.0
            if column > row
            else 0.002 * (1 + ((row * 3 + column * 5) % 7))
            for column in range(len(assets))
        ]
        for row in range(len(assets))
    ]
    matrix = [
        [
            sum(lower[row][k] * lower[column][k] for k in range(len(assets)))
            + (0.02 if row == column else 0.0)
            for column in range(len(assets))
        ]
        for row in range(len(assets))
    ]
    raw_weights = [float(index + 1) for index in range(len(assets))]
    total = sum(raw_weights)
    weights = [value / total for value in raw_weights]
    instance.optimization_metadata.update(
        {
            "assets": list(assets),
            "covariance_assets": list(assets),
            "covariance": copy.deepcopy(matrix),
            "covariance_matrix": copy.deepcopy(matrix),
            "covariance_row": list(matrix[target_index]),
            "previous_weights": dict(zip(assets, weights, strict=True)),
            "previous_weight": weights[target_index],
            "covariance_observations": 32,
            "covariance_lookback_days": 32,
            "covariance_ridge": 0.02,
            "covariance_start_date": "2019-11-01",
            "covariance_end_date": "2019-12-31",
        }
    )
    return instance, assets, matrix, weights


def test_stocknet_direct_v2_prompt_modes_use_same_pseudonymized_inputs_and_no_raw_ids(
    tmp_path: Path,
) -> None:
    train = _instance("train", date="2020-01-01")
    val = _instance("val", date="2020-01-02", realized=998877.0)
    predictor = _predictor(tmp_path)
    predictor.fit([train])

    prediction = _public_prompt(predictor, val, "prediction_only")
    decision = _public_prompt(predictor, val, "decision_aware")
    for raw in ("AAPL", "Apple", "@alice", "https://example.test", "2020-01-02", "2099-12-31", "998877"):
        assert raw not in prediction
        assert raw not in decision
    assert '"target_ordinal":"t0"' in prediction
    assert '"target_ordinal":"t0"' in decision
    assert "Downstream optimization context" not in prediction
    assert "Decision context JSON" in decision
    assert "previous_weights" in decision
    assert "target_date" not in decision
    assert "oracle_weights" not in decision
    payload_text = prediction.split("Input JSON:\n", 1)[1].split(
        "\nTraining demonstrations JSON:", 1
    )[0]
    feature_identity = json.loads(payload_text)["feature_policy"]
    public_asset_id = _token("AAPL")
    expected_safe_train_rows = [{
        "train_row_ordinal": 0,
        "target_ordinal": "t0",
    }]
    expected_safe_anchor_rows = [{
        "train_row_ordinal": 0,
        "context": {"context.horizon_days": 1.0},
        "skus": [{
            "target_ordinal": "t0",
            "public_entity_id": public_asset_id,
            "features": {
                "context.horizon_days": 1.0,
                "sku.return_lag_1": 0.01,
                "sku.sector=technology": 1.0,
                f"sku.sku_id={public_asset_id}": 1.0,
            },
        }],
    }]
    assert feature_identity["feature_train_row_hash"] == _digest(
        expected_safe_train_rows
    )
    assert feature_identity["feature_train_anchor_input_hash"] == _digest(
        expected_safe_anchor_rows
    )
    # The safe entity coordinate and transformed document body are identical
    # across the paired prompt modes.
    assert prediction.split("Input JSON:\n", 1)[1].split("\nTraining demonstrations JSON:", 1)[0] == decision.split(
        "Input JSON:\n", 1
    )[1].split("\nTraining demonstrations JSON:", 1)[0]


def test_stocknet_direct_context_preserves_anonymously_aligned_nonuniform_covariance(
    tmp_path: Path,
) -> None:
    train, assets, matrix, weights = _with_nonuniform_portfolio(
        _instance("train", ticker="PRIVATE_ASSET_07", date="2020-01-01")
    )
    val, _, _, _ = _with_nonuniform_portfolio(
        _instance("val", ticker="PRIVATE_ASSET_07", date="2020-01-02")
    )
    target_index = assets.index("PRIVATE_ASSET_07")
    permutation = [target_index, *(i for i in range(len(assets)) if i != target_index)]

    context = eligible_optimization_input(
        val,
        "stocknet_portfolio",
        information_contract=DIRECT_INFORMATION_CONTRACT,
    )
    inputs = context["anchor_inputs"]
    expected_matrix = [
        [matrix[row][column] for column in permutation] for row in permutation
    ]
    expected_weights = [weights[index] for index in permutation]
    assert context["context_version"] == "decision_context_v2"
    assert inputs["asset_count"] == 14
    assert inputs["asset_ordinals"] == [f"a{index}" for index in range(14)]
    assert inputs["target_asset_alignment"] == [
        {"target_ordinal": "t0", "asset_ordinal": "a0"}
    ]
    assert inputs["covariance_matrix"] == expected_matrix
    assert inputs["covariance_row"] == expected_matrix[0]
    assert inputs["previous_weights"] == expected_weights
    serialized_context = json.dumps(context, sort_keys=True)
    for private_asset in assets:
        assert private_asset not in serialized_context
    assert "2020-01-02" not in serialized_context

    predictor = _predictor(tmp_path)
    predictor.fit([train])
    prompt = predictor.prompt_for(val, prompt_mode="decision_aware")
    for private_asset in assets:
        assert private_asset not in prompt
    for date in ("2020-01-01", "2020-01-02", "2019-11-01", "2019-12-31"):
        assert date not in prompt
    assert '"target_asset_alignment":[{"asset_ordinal":"a0","target_ordinal":"t0"}]' in prompt


@pytest.mark.parametrize(
    ("malformation", "error_pattern"),
    [
        ("short_row", "covariance row"),
        ("asymmetric", "symmetric"),
        ("non_psd", "positive semidefinite"),
        ("row_mismatch", "private target row"),
        ("duplicate_asset", "non-empty and unique"),
        ("missing_weight", "previous weights must match"),
        ("negative_weight", "finite and non-negative"),
        ("weight_sum", "sum to one"),
        ("scalar_weight", "scalar previous weight"),
    ],
)
def test_stocknet_direct_context_fails_closed_on_malformed_portfolio_covariance(
    malformation: str,
    error_pattern: str,
) -> None:
    instance, assets, matrix, _weights = _with_nonuniform_portfolio(
        _instance("val", ticker="PRIVATE_ASSET_07")
    )
    metadata = instance.optimization_metadata
    if malformation == "short_row":
        metadata["covariance_row"] = metadata["covariance_row"][:-1]
    elif malformation == "asymmetric":
        metadata["covariance_matrix"][0][1] += 1.0
        metadata["covariance"][0][1] += 1.0
    elif malformation == "non_psd":
        matrix[0][0] = -1.0
        metadata["covariance_matrix"] = copy.deepcopy(matrix)
        metadata["covariance"] = copy.deepcopy(matrix)
    elif malformation == "row_mismatch":
        metadata["covariance_row"][0] += 1.0
    elif malformation == "duplicate_asset":
        duplicate_assets = list(metadata["covariance_assets"])
        duplicate_assets[0] = duplicate_assets[1]
        metadata["assets"] = list(duplicate_assets)
        metadata["covariance_assets"] = duplicate_assets
    elif malformation == "missing_weight":
        metadata["previous_weights"].pop(assets[0])
    elif malformation == "negative_weight":
        metadata["previous_weights"][assets[0]] = -0.1
    elif malformation == "weight_sum":
        metadata["previous_weights"][assets[0]] += 0.1
    elif malformation == "scalar_weight":
        metadata["previous_weight"] += 0.1
    else:  # pragma: no cover - the parametrization is exhaustive
        raise AssertionError(malformation)

    with pytest.raises(ValueError, match=error_pattern) as error:
        eligible_optimization_input(
            instance,
            "stocknet_portfolio",
            information_contract=DIRECT_INFORMATION_CONTRACT,
        )
    assert "PRIVATE_ASSET_" not in str(error.value)


def test_stocknet_direct_v2_requires_one_train_fitted_origin_profile() -> None:
    train = _instance("train")
    other_origin = copy.deepcopy(train)
    other_origin.instance_id = "other-origin-train"
    other_profile = dict(PROFILE)
    other_profile["origin_id"] = "different-origin"
    other_profile["mapping_digest"] = "c" * 64
    other_origin.text_docs[0].metadata["stocknet_pseudonymization_profile"] = other_profile

    with pytest.raises(DirectFeaturePolicyError, match="share one origin-specific"):
        fit_direct_feature_policy_state([train, other_origin], "stocknet_portfolio")

    state = fit_direct_feature_policy_state([train], "stocknet_portfolio")
    wrong_profile = _instance("val", profile=other_profile)
    with pytest.raises(DirectFeaturePolicyError, match="does not match the train-fitted"):
        direct_anchor_input_v2(wrong_profile, "stocknet_portfolio", state)

    raw = _instance("val")
    raw.text_docs[0].metadata.clear()
    with pytest.raises(
        DirectFeaturePolicyError, match="requires the origin-specific pseudonymized panel"
    ):
        direct_anchor_input_v2(raw, "stocknet_portfolio", state)


def test_direct_predictor_state_is_fresh_and_origin_scoped(tmp_path: Path) -> None:
    first_train = _instance("train", ticker="AAPL", date="2020-01-01")
    second_profile = dict(PROFILE)
    second_profile.update(
        {
            "origin_id": "stocknet-fixture-origin-2",
            "salt_id": "stocknet-fixture-salt-2",
            "mapping_digest": "c" * 64,
            "train_fit_digest": "d" * 64,
        }
    )
    second_train = _instance(
        "train",
        ticker="MSFT",
        date="2021-01-01",
        profile=second_profile,
    )

    shared_predictor = _predictor(tmp_path / "shared")
    shared_predictor.fit([first_train])
    with pytest.raises(
        ValueError,
        match="does not match the supplied training structured inputs",
    ):
        shared_predictor.fit([second_train])

    first_predictor = _predictor(tmp_path / "origin-1")
    second_predictor = _predictor(tmp_path / "origin-2")
    first_predictor.fit([first_train])
    second_predictor.fit([second_train])
    assert first_predictor._feature_policy_state is not None
    assert second_predictor._feature_policy_state is not None
    assert (
        first_predictor._feature_policy_state.state_digest
        != second_predictor._feature_policy_state.state_digest
    )
    assert (
        first_predictor._feature_policy_state.stocknet_pseudonymization_profile["origin_id"]
        == "stocknet-fixture-origin"
    )
    assert (
        second_predictor._feature_policy_state.stocknet_pseudonymization_profile["origin_id"]
        == "stocknet-fixture-origin-2"
    )


@pytest.mark.parametrize(
    ("leaked_ticker", "error_detail"),
    [("AAPL", "private routing identifier"), ("$AAPL", "raw identifier leakage detected")],
)
def test_stocknet_direct_v2_rejects_mutated_bare_or_cashtag_routing_ticker(
    tmp_path: Path, leaked_ticker: str, error_detail: str
) -> None:
    train = _instance("train", date="2020-01-01")
    val = _instance("val", date="2020-01-02")
    val.text_docs[0].text += f" Market note: {leaked_ticker} moved today."
    predictor = _predictor(tmp_path)
    predictor.fit([train])

    with pytest.raises(
        DirectFeaturePolicyError,
        match=f"documents are not pseudonymized safely.*{error_detail}",
    ):
        predictor.prompt_for(val, prompt_mode="prediction_only")


def test_stocknet_direct_v2_rejects_mutated_calendar_date_in_document(
    tmp_path: Path,
) -> None:
    train = _instance("train", date="2020-01-01")
    val = _instance("val", date="2020-01-02")
    val.text_docs[0].text += " Correction posted on March 3, 2020."
    predictor = _predictor(tmp_path)
    predictor.fit([train])

    with pytest.raises(
        DirectFeaturePolicyError,
        match="documents are not pseudonymized safely",
    ):
        predictor.prompt_for(val, prompt_mode="prediction_only")


def test_stocknet_direct_v2_output_ordinals_restore_only_after_validation(
    tmp_path: Path,
) -> None:
    train = _instance("train", date="2020-01-01")
    val = _instance("test_id", date="2020-01-02")

    class Client:
        def extract_json(self, **_: Any) -> dict[str, Any]:
            return {
                "predictions": [
                    {"target_ordinal": "t0", "q10": -0.02, "q50": 0.01, "q90": 0.03}
                ]
            }

    predictor = _predictor(tmp_path)
    predictor.client = Client()
    predictor.fit([train])
    result = predictor.predict_instance(val, phase="test")
    assert result.parse_ok
    assert result.raw_output == {
        "predictions": [{"target_ordinal": "t0", "q10": -0.02, "q50": 0.01, "q90": 0.03}]
    }
    assert [record.sku_id for record in result.prediction_records] == ["AAPL"]
    assert "AAPL" not in json.dumps(result.trace["raw_output"], sort_keys=True)
    assert result.trace["request_identity"]["stocknet_public_view_profile"] == PROFILE
    assert result.trace["request_identity"]["input_sha256"]

    schema = direct_json_schema(
        "stocknet_portfolio", information_contract=DIRECT_INFORMATION_CONTRACT
    )
    assert schema["properties"]["predictions"]["items"]["required"] == [
        "target_ordinal",
        "q10",
        "q50",
        "q90",
    ]
    with pytest.raises(ValueError, match=r"must match \^t\[0-9\]\+\$"):
        validate_direct_output(
            "stocknet_portfolio",
            {"predictions": [{"target_ordinal": "AAPL", "q10": 0.0, "q50": 0.1, "q90": 0.2}]},
            expected_ids=["t0"],
            information_contract=DIRECT_INFORMATION_CONTRACT,
        )
    restored = restore_routing_ids(
        {"predictions": [{"target_ordinal": "t0", "q10": 0.0, "q50": 0.1, "q90": 0.2}]},
        val,
    )
    assert restored["predictions"][0]["sku_id"] == "AAPL"


def test_stocknet_direct_pseudo_cache_identity_is_separate_from_raw_sensitivity(
    tmp_path: Path,
) -> None:
    raw = _instance("val")
    raw.text_docs[0].text = "$AAPL Apple Inc. @alice https://example.test/story 2020-01-02"
    raw.text_docs[0].metadata.clear()
    legacy = DirectLLMPredictor(
        {
            "predictor": "direct_llm",
            "task": "stocknet_portfolio",
            "provider": "fake",
            "cache_dir": str(tmp_path / "legacy-cache"),
        }
    )
    raw_prompt = legacy.prompt_for(raw, prompt_mode="prediction_only")
    raw_identity = legacy._request_identity(raw, raw_prompt, phase="validation")

    train = _instance("train", date="2020-01-01")
    val = _instance("val")
    primary = _predictor(tmp_path)
    primary.fit([train])
    pseudo_prompt = primary.prompt_for(val, prompt_mode="prediction_only")
    pseudo_identity = primary._request_identity(val, pseudo_prompt, phase="validation")

    assert raw_identity.get("information_contract") is None
    assert pseudo_identity["information_contract"] == DIRECT_INFORMATION_CONTRACT
    assert "stocknet_public_view_profile" not in raw_identity
    assert pseudo_identity["stocknet_public_view_profile"] == PROFILE
    assert raw_identity["schema_sha256"] != pseudo_identity["schema_sha256"]
    assert raw_identity["input_sha256"] != pseudo_identity["input_sha256"]
    assert legacy._cache_key(raw_identity) != primary._cache_key(pseudo_identity)


def test_stocknet_direct_training_demonstrations_use_train_ordinals_without_private_instance_id(
    tmp_path: Path,
) -> None:
    train = _instance("train", date="2020-01-01", realized=0.017)
    val = _instance("val", date="2020-01-02", realized=777777777.1234567)
    predictor = _predictor(tmp_path, demonstrations=True)
    predictor.fit([train])
    prompt = predictor.prompt_for(val, prompt_mode="prediction_only")
    assert '"source_split":"train"' in prompt
    assert '"target_ordinal":"t0"' in prompt
    assert '"observed_value":0.017' in prompt
    assert "stocknet-AAPL-2020-01-01-train" not in prompt
    assert "2020-01-01" not in prompt
    assert "777777777.1234567" not in prompt


def test_stocknet_direct_private_ids_are_redacted_from_errors_and_traces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train = _instance("train", ticker="AAPL", date="2020-01-01")
    duplicate = copy.deepcopy(train)
    duplicate.structured_covariates["skus"].append(
        copy.deepcopy(duplicate.structured_covariates["skus"][0])
    )
    with pytest.raises(DirectFeaturePolicyError) as duplicate_error:
        fit_direct_feature_policy_state([duplicate], "stocknet_portfolio")
    assert "AAPL" not in str(duplicate_error.value)
    assert "2020-01-01" not in str(duplicate_error.value)

    missing_target = copy.deepcopy(train)
    missing_target.uncertainty_targets["sku_targets"] = [
        {"sku_id": "OTHER", "realized_return": 0.01}
    ]
    demonstrations = _predictor(tmp_path / "demonstrations", demonstrations=True)
    with pytest.raises(ValueError) as missing_error:
        demonstrations.fit([missing_target])
    assert "AAPL" not in str(missing_error.value)
    assert "2020-01-01" not in str(missing_error.value)

    malformed_target = copy.deepcopy(train)
    malformed_target.uncertainty_targets["sku_targets"][0]["realized_return"] = "bad"
    with pytest.raises(ValueError) as malformed_error:
        demonstrations.fit([malformed_target])
    assert "AAPL" not in str(malformed_error.value)
    assert "2020-01-01" not in str(malformed_error.value)

    with pytest.raises(DirectFeaturePolicyError) as ordinal_error:
        restore_routing_ids(
            {"predictions": [{"target_ordinal": "AAPL"}]}, train
        )
    assert "AAPL" not in str(ordinal_error.value)
    assert "2020-01-01" not in str(ordinal_error.value)

    read_only = _predictor(tmp_path / "cache-miss", cache_mode="read")
    read_only.fit([train])
    with pytest.raises(DirectCacheMiss) as cache_error:
        read_only.predict_instance(
            _instance("val", ticker="AAPL", date="2020-01-02"),
            phase="validation",
        )
    assert "AAPL" not in str(cache_error.value)
    assert "2020-01-02" not in str(cache_error.value)

    failed = DirectPredictionResult(
        instance_id=train.instance_id,
        task="stocknet_portfolio",
        split="test_id",
        predictor_id="stocknet-direct-test",
        cache_key="cache-key",
        request_identity_sha256="0" * 64,
        parse_ok=False,
        failure_class="ValueError",
        raw_output={"echo": "AAPL 2020-01-01"},
        trace={"private": "AAPL 2020-01-01"},
        error="AAPL 2020-01-01",  # type: ignore[arg-type]
        response_evidence={"raw_response": "AAPL 2020-01-01"},
        projected_output={"predictions": [{"sku_id": "AAPL"}]},
    )
    successful = DirectPredictionResult(
        instance_id=train.instance_id,
        task="stocknet_portfolio",
        split="test_id",
        predictor_id="stocknet-direct-test",
        cache_key="success-cache-key",
        request_identity_sha256="1" * 64,
        parse_ok=True,
        output={"predictions": [{"sku_id": "AAPL", "q50": 0.1}]},
        raw_output={"sku_id": "AAPL"},
        trace={"instance_id": train.instance_id},
        response_evidence={"raw_response": "AAPL 2020-01-01"},
        projected_output={"predictions": [{"sku_id": "AAPL", "q50": 0.1}]},
    )
    predictor = _predictor(tmp_path / "aggregate")
    monkeypatch.setattr(
        predictor,
        "predict_split_results",
        lambda *args, **kwargs: [successful, failed],
    )
    with pytest.raises(DirectPredictionFailure) as aggregate_error:
        predictor.predict_split([train])
    assert "AAPL" not in str(aggregate_error.value)
    assert "2020-01-01" not in str(aggregate_error.value)
    failure_results_text = json.dumps(
        [
            {
                "instance_id": result.instance_id,
                "cache_key": result.cache_key,
                "request_identity_sha256": result.request_identity_sha256,
                "output": result.output,
                "raw_output": result.raw_output,
                "trace": result.trace,
                "error": result.error,
                "response_evidence": result.response_evidence,
                "projected_output": result.projected_output,
            }
            for result in aggregate_error.value.results
        ],
        sort_keys=True,
    )
    assert "AAPL" not in failure_results_text
    assert "2020-01-01" not in failure_results_text
    assert aggregate_error.value.results[0].instance_id != train.instance_id
    assert aggregate_error.value.results[0].output is None
    assert aggregate_error.value.results[0].response_evidence is None
    assert failed.instance_id == train.instance_id

    trace_predictor = _predictor(tmp_path / "trace")
    val = _instance("val", ticker="AAPL", date="2020-01-02")
    trace_predictor.fit([train])
    prompt = trace_predictor.prompt_for(val, prompt_mode="prediction_only")
    identity = trace_predictor._request_identity(
        val, prompt, phase="validation"
    )
    trace = trace_predictor._trace_record(
        val,
        identity=identity,
        phase="validation",
        started_at="2026-09-23T12:00:00+00:00",
        elapsed=0.0,
        raw_output="AAPL 2020-01-02",
        parse_ok=False,
        cache_key="cache-key",
        cached=False,
        usage={"private_echo": "AAPL 2020-01-02"},
        error="AAPL 2020-01-02",
        response_evidence={"raw_response": "AAPL 2020-01-02"},
    )
    trace["prompt"] = prompt
    trace_text = json.dumps(trace, sort_keys=True)
    assert "AAPL" not in trace_text
    assert "2020-01-02" not in trace_text
    assert trace["instance_id"] != val.instance_id
    assert trace["raw_output"] is None
    assert trace["raw_output_redacted"] is True

    trace_predictor.output_policy = SimpleNamespace(
        identity=lambda: {"policy_id": "fixture-policy"},
        policy_id="fixture-policy",
    )
    trace_predictor._annotate_projection_trace(
        trace,
        instance=val,
        raw_output={
            "predictions": [
                {"sku_id": "AAPL", "q10": -0.1, "q50": 0.0, "q90": 0.1}
            ]
        },
        projected_output={
            "predictions": [
                {"sku_id": "AAPL", "q10": -0.05, "q50": 0.0, "q90": 0.05}
            ]
        },
        projection_counts=(1,),
        projection_value_count=1,
    )
    projection_trace_text = json.dumps(trace, sort_keys=True)
    assert "AAPL" not in projection_trace_text
    assert "2020-01-02" not in projection_trace_text
    assert trace["raw_prediction_payload"]["predictions"][0]["target_ordinal"] == "t0"
