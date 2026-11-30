"""Test Direct forecast prompts, validation, and prediction records."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.prediction.direct import (
    DEMANDSHIFT_DIRECT_PROMPT_V2,
    DIRECT_INFORMATION_CONTRACT,
    DirectLeakageError,
    DirectLLMPredictor,
    DirectPredictionFailure,
    FITTED_INFORMATION_CONTRACT,
    LEGACY_INFORMATION_CONTRACT,
    assert_direct_prompt_input,
    direct_json_schema,
    eligible_anchor_input,
    eligible_optimization_input,
    render_direct_prompt,
    validate_direct_output,
)
from textpredopt.representations.cache import CacheStore
from textpredopt.representations.hosted import OllamaHostedClient
from textpredopt.representations.prompt_templates import (
    FAIR_GRID_PROFILE,
    REGISTERED_PROMPT_SETTINGS,
    REGISTERED_PROMPT_SETTING_IDS,
    render_registered_prompt_setting,
)


TASK_FIELDS = {
    "demandshift_inventory": ({"task_type": "demandshift", "anchor_date": "2025-01-01", "region": "NE", "season_week": 2}, {"sku_id": "s", "base_demand": 10.0}),
    "timemmd_energy": ({"task_type": "energy", "anchor_date": "2025-01-01", "horizon_weeks": 4}, {"sku_id": "s", "price": 2.0}),
    "amazon_assortment": ({"task_type": "amazon", "anchor_date": "2025-01-01", "target_quarter": "2025Q2", "demand_scale": 1.0}, {"sku_id": "s", "history_reviews_to_anchor": 4.0}),
    "cyberpatch": ({"task_type": "cyber", "anchor_date": "2025-01-01", "horizon_days": 30}, {"sku_id": "s", "cvss_base_score": 7.5}),
    "stocknet_portfolio": ({"task_type": "stocknet", "horizon_days": 5, "target_weekday": 2}, {"sku_id": "s", "return_lag_1": 0.01}),
}


def _instance(task: str, split: str = "test_id", value: float = 1.0) -> Instance:
    context, sku = TASK_FIELDS[task]
    return Instance(
        instance_id=f"{task}-{split}",
        split=split,
        text_docs=[TextDocument(doc_id="d", doc_type="note", text="anchor-valid note")],
        structured_covariates={"context": dict(context), "skus": [dict(sku)]},
        semantic_targets_optional=None,
        uncertainty_targets={"sku_targets": [{"sku_id": "s", "realized_demand": value}]},
        optimization_metadata={"oracle_quantiles": {"q50": value}, "capacity": 4.0},
    )


@pytest.mark.parametrize("task", sorted(TASK_FIELDS))
def test_fake_direct_arm_covers_all_task_contracts(task: str, tmp_path: Path) -> None:
    arm = DirectLLMPredictor(
        {"task": task, "provider": "fake", "cache_dir": str(tmp_path / task)},
        trace_dir=tmp_path / "traces",
    )
    result = arm.predict_instance(_instance(task))
    assert result.parse_ok
    assert result.prediction_records[0].sku_id == "s"
    assert set(result.trace) >= {
        "request_identity",
        "raw_output",
        "usage",
        "elapsed_wall_seconds",
        "retry_count",
    }
    assert result.trace["retry_count"] == 0


def test_direct_requests_reject_training_and_unregistered_splits() -> None:
    arm = DirectLLMPredictor({"task": "demandshift_inventory", "provider": "fake"})

    with pytest.raises(ValueError, match="not made for the training split"):
        arm.predict_instance(_instance("demandshift_inventory", "train"))

    instance = _instance("demandshift_inventory", "val")
    # ``Instance`` validates split names at construction, but callers can still
    # mutate the dataclass before handing it to an arm.  Keep that boundary
    # fail-closed rather than deriving a test phase for an ad-hoc split.
    instance.split = "validation"
    with pytest.raises(ValueError, match="registered evaluation split"):
        arm.predict_instance(instance)


@pytest.mark.parametrize(
    ("split", "phase"),
    [("val", "test"), ("test_id", "validation"), ("test_id", "inference")],
)
def test_direct_phase_must_match_registered_split(
    split: str, phase: str,
) -> None:
    arm = DirectLLMPredictor({"task": "demandshift_inventory", "provider": "fake"})
    with pytest.raises(ValueError, match="phase"):
        arm.predict_instance(
            _instance("demandshift_inventory", split),
            phase=phase,
        )


def test_direct_input_rejects_labels_and_omits_optimizer_metadata() -> None:
    instance = _instance("demandshift_inventory")
    safe = eligible_anchor_input(instance, "demandshift_inventory")
    assert "capacity" not in json.dumps(safe)
    instance.structured_covariates["context"]["realized_demand"] = 99.0
    with pytest.raises(DirectLeakageError):
        eligible_anchor_input(instance, "demandshift_inventory")


def test_fitted_information_contract_omits_anchor_date_and_binds_cache_identity(
    tmp_path: Path,
) -> None:
    instance = _instance("demandshift_inventory")
    legacy_input = eligible_anchor_input(instance, "demandshift_inventory")
    fitted_input = eligible_anchor_input(
        instance,
        "demandshift_inventory",
        information_contract=FITTED_INFORMATION_CONTRACT,
    )
    assert LEGACY_INFORMATION_CONTRACT == "direct_anchor_v1"
    assert "anchor_date" in legacy_input["anchor_context"]
    assert "anchor_date" not in fitted_input["anchor_context"]

    legacy = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "cache_dir": str(tmp_path / "legacy"),
        }
    )
    fitted = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "information_contract": FITTED_INFORMATION_CONTRACT,
            "cache_dir": str(tmp_path / "fitted"),
        }
    )
    legacy_identity = legacy._request_identity(
        instance, legacy.prompt_for(instance), phase="validation"
    )
    fitted_identity = fitted._request_identity(
        instance, fitted.prompt_for(instance), phase="validation"
    )
    assert "information_contract" not in legacy_identity
    assert fitted_identity["information_contract"] == FITTED_INFORMATION_CONTRACT
    assert legacy_identity["input_sha256"] != fitted_identity["input_sha256"]


def _stocknet_anchor_instance() -> Instance:
    instance = _instance("stocknet_portfolio")
    instance.structured_covariates["skus"][0].update(
        {
            "sector": "technology",
            "realized_volatility_20": 0.12,
            "volume_zscore_20": 0.4,
            "return_lag_5": -0.01,
            "return_lag_20": 0.03,
        }
    )
    return instance


def test_stocknet_anchor_volatility_is_allowed_only_in_the_registered_sku_slot() -> None:
    safe = eligible_anchor_input(_stocknet_anchor_instance(), "stocknet_portfolio")
    assert safe["targets"][0]["realized_volatility_20"] == pytest.approx(0.12)
    assert_direct_prompt_input(safe, "stocknet_portfolio")


@pytest.mark.parametrize("field", ["realized_volatility_21", "realized_return"])
def test_stocknet_direct_input_rejects_extra_or_future_realized_fields(field: str) -> None:
    instance = _stocknet_anchor_instance()
    instance.structured_covariates["skus"][0][field] = 0.2
    with pytest.raises(DirectLeakageError):
        eligible_anchor_input(instance, "stocknet_portfolio")


def test_stocknet_direct_input_rejects_nested_volatility_placement() -> None:
    instance = _stocknet_anchor_instance()
    instance.structured_covariates["skus"][0]["metadata"] = {
        "realized_volatility_20": 0.2
    }
    with pytest.raises(DirectLeakageError, match="Unregistered StockNet volatility"):
        eligible_anchor_input(instance, "stocknet_portfolio")


def test_stocknet_direct_guard_rejects_nested_and_unrecognized_context_volatility() -> None:
    nested = eligible_anchor_input(_stocknet_anchor_instance(), "stocknet_portfolio")
    nested["targets"][0]["metadata"] = [{"realized_volatility_20": 0.2}]
    with pytest.raises(DirectLeakageError, match="Unregistered StockNet volatility"):
        assert_direct_prompt_input(nested, "stocknet_portfolio")

    context = eligible_anchor_input(_stocknet_anchor_instance(), "stocknet_portfolio")
    context["anchor_context"]["realized_volatility_20"] = 0.2
    with pytest.raises(DirectLeakageError, match="Unregistered StockNet volatility"):
        assert_direct_prompt_input(context, "stocknet_portfolio")


def test_registered_direct_settings_are_distinct_and_information_paired() -> None:
    instance = _instance("demandshift_inventory")
    context = eligible_optimization_input(instance, "demandshift_inventory")
    anchor_json = json.dumps(
        context["anchor_inputs"], sort_keys=True, separators=(",", ":")
    )
    prediction_prompts: list[str] = []
    decision_prompts: list[str] = []
    for setting in REGISTERED_PROMPT_SETTINGS:
        prediction = render_direct_prompt(
            task="demandshift_inventory",
            instance=instance,
            prompt_version=setting.setting_id,
            prompt_mode="prediction_only",
        )
        decision = render_direct_prompt(
            task="demandshift_inventory",
            instance=instance,
            prompt_version=setting.setting_id,
            prompt_mode="decision_aware",
        )
        prediction_prompts.append(prediction)
        decision_prompts.append(decision)
        setting_block = render_registered_prompt_setting(setting.setting_id)
        assert setting_block in prediction
        assert setting_block in decision
        assert anchor_json in prediction
        assert anchor_json in decision
        assert "optimization_form" not in prediction
        assert '"optimization_form"' in decision

    assert len(set(prediction_prompts)) == len(REGISTERED_PROMPT_SETTINGS)
    assert len(set(decision_prompts)) == len(REGISTERED_PROMPT_SETTINGS)
    assert set(REGISTERED_PROMPT_SETTING_IDS) == {
        setting.setting_id for setting in REGISTERED_PROMPT_SETTINGS
    }


def test_versioned_direct_prompt_states_quantile_order_contract(tmp_path: Path) -> None:
    instance = _instance("demandshift_inventory")
    legacy = DirectLLMPredictor(
        {"task": "demandshift_inventory", "provider": "fake", "cache_dir": str(tmp_path / "legacy")}
    )
    versioned = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "cache_dir": str(tmp_path / "versioned"),
            "schema_version": "demandshift_inventory_direct_domain_v1",
            "output_policy": {
                "policy_id": "shared_target_domain_v1",
                "target_contract": "nonnegative_demand",
            },
        }
    )

    legacy_prompt = legacy.prompt_for(instance)
    versioned_prompt = versioned.prompt_for(instance)
    assert "q10 <= q50 <= q90" not in legacy_prompt
    assert "q10 <= q50 <= q90" in versioned_prompt


def test_historical_demandshift_v1_prompt_and_cache_identity_are_frozen(tmp_path: Path) -> None:
    """Preserve v1 prompt/cache bytes and pin the v2 context-version cache key."""

    fixture = json.loads(
        (Path(__file__).parent / "fixtures/direct_demandshift_v1_golden.json").read_text(
            encoding="utf-8"
        )
    )
    raw = fixture["instance"]
    instance = Instance(
        instance_id=raw["instance_id"],
        split=raw["split"],
        text_docs=[TextDocument(**doc) for doc in raw["text_docs"]],
        structured_covariates=raw["structured_covariates"],
        semantic_targets_optional=raw["semantic_targets_optional"],
        uncertainty_targets=raw["uncertainty_targets"],
        optimization_metadata=raw["optimization_metadata"],
    )
    arm = DirectLLMPredictor(fixture["predictor"], trace_dir=tmp_path / "direct-v1-golden")
    candidate = dict(fixture["candidate"])
    prompt = arm.prompt_for(
        instance,
        prompt_version=candidate["prompt_version"],
        prompt_setting_id=candidate["prompt_setting_id"],
        prompt_mode=candidate["prompt_mode"],
    )
    identity = arm._request_identity(
        instance, prompt, phase="validation", candidate=candidate
    )
    identity["demonstrations_sha256"] = hashlib.sha256(b"[]").hexdigest()
    identity["demonstrations_enabled"] = False
    identity["demonstrations_count"] = 0
    identity["decision_context_sha256"] = hashlib.sha256(
        json.dumps(
            eligible_optimization_input(
                instance,
                arm.task,
                arm._optimizer_config,
                information_contract=arm._effective_information_contract,
            ),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()

    expected = fixture["expected"]
    assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == expected["prompt_sha256"]
    assert "Predict target quantiles." not in prompt
    assert identity["prompt_sha256"] == expected["prompt_sha256"]
    assert identity["prompt_template_sha256"] == expected["prompt_template_sha256"]
    assert identity["schema_sha256"] == expected["schema_sha256"]
    assert identity["input_sha256"] == expected["input_sha256"]
    assert identity["optimization_context_hash"] == identity["decision_context_sha256"]
    assert arm._cache_key(identity) == expected["cache_key_decision_context_v2"]

    legacy_context = eligible_optimization_input(
        instance,
        arm.task,
        arm._optimizer_config,
        information_contract=arm._effective_information_contract,
    )
    legacy_context["context_version"] = "decision_context_v1"
    legacy_context_hash = hashlib.sha256(
        json.dumps(
            legacy_context,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    legacy_identity = dict(identity)
    legacy_identity["optimization_context_hash"] = legacy_context_hash
    legacy_identity["decision_context_sha256"] = legacy_context_hash
    assert arm._cache_key(legacy_identity) == expected["cache_key_decision_context_v1"]
    assert expected["cache_key_decision_context_v1"] == expected["cache_key"]
    assert arm._cache_key(identity) != arm._cache_key(legacy_identity)
    assert "information_contract" not in identity
    assert "prediction_kind" not in identity
    assert "forecast_statistic" not in identity
    assert "schema" not in identity
    assert "output_policy" not in identity
    assert "output_policy_id" not in identity
    assert "target_contract" not in identity


def test_demandshift_prompt_v2_binds_compact_ordered_contract_without_changing_input(
    tmp_path: Path,
) -> None:
    """The pilot revision changes only the prompt contract and its identity."""

    instance = _instance("demandshift_inventory", "val")
    legacy = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "cache_dir": str(tmp_path / "legacy"),
        }
    )
    revised = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "prompt_version": DEMANDSHIFT_DIRECT_PROMPT_V2,
            "cache_dir": str(tmp_path / "revised"),
        }
    )
    legacy_prompt = legacy.prompt_for(instance)
    revised_prompt = revised.prompt_for(instance)

    assert "DemandShift direct quantile output contract v2" in revised_prompt
    assert "exactly sku_id, q10, q50, and q90" in revised_prompt
    assert "exact order of Input JSON targets" in revised_prompt
    assert "q10 <= q50 <= q90" in revised_prompt
    assert "compact/minified JSON" in revised_prompt
    assert "Do not sort, clip, repair" in revised_prompt
    assert "DemandShift direct quantile output contract v2" not in legacy_prompt

    def input_json(prompt: str) -> dict[str, object]:
        marker = "Input JSON:\n"
        start = prompt.index(marker) + len(marker)
        end = prompt.index("\nTraining demonstrations JSON:", start)
        return json.loads(prompt[start:end])

    # The revision is prompt-only: information, documents, and target rows are
    # byte-equivalent to the legacy request.
    assert input_json(revised_prompt) == input_json(legacy_prompt)
    legacy_identity = legacy._request_identity(instance, legacy_prompt, phase="validation")
    revised_identity = revised._request_identity(instance, revised_prompt, phase="validation")
    assert legacy_identity["input_sha256"] == revised_identity["input_sha256"]
    assert legacy_identity["schema_sha256"] == revised_identity["schema_sha256"]
    assert legacy_identity["prompt_sha256"] != revised_identity["prompt_sha256"]
    assert revised_identity["prompt_version"] == DEMANDSHIFT_DIRECT_PROMPT_V2


def test_demandshift_prompt_v2_fitted_anchor_uses_target_ordinals() -> None:
    train = _instance("demandshift_inventory", "train")
    validation = _instance("demandshift_inventory", "val")
    arm = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "information_contract": DIRECT_INFORMATION_CONTRACT,
            "prompt_version": DEMANDSHIFT_DIRECT_PROMPT_V2,
        }
    )
    arm.fit([train])
    prompt = arm.prompt_for(
        validation,
        prompt_version=DEMANDSHIFT_DIRECT_PROMPT_V2,
        prompt_setting_id="evidence_neutral_v1",
        prompt_mode="prediction_only",
    )
    properties = arm.schema["properties"]["predictions"]["items"]["properties"]
    assert "target_ordinal" in properties
    assert "sku_id" not in properties
    assert "exactly target_ordinal, q10, q50, and q90" in prompt
    assert '"target_ordinal":"t0"' in prompt
    assert '"sku_id"' not in prompt


def test_demandshift_prompt_v2_keeps_crossed_quantiles_fail_closed(tmp_path: Path) -> None:
    """The new instruction cannot turn an invalid response into a forecast."""

    class CrossedClient:
        def extract_json(self, **_: object) -> dict[str, object]:
            return {
                "predictions": [
                    {"sku_id": "s", "q10": 2.0, "q50": 1.0, "q90": 3.0}
                ]
            }

    arm = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "prompt_version": DEMANDSHIFT_DIRECT_PROMPT_V2,
            "cache_dir": str(tmp_path / "cache"),
        },
        client=CrossedClient(),
    )
    result = arm.predict_instance(_instance("demandshift_inventory", "val"))
    assert result.parse_ok is False
    assert result.prediction_records == []
    assert result.error is not None and "quantiles are not ordered" in result.error
    assert result.trace["request_identity"]["prompt_version"] == DEMANDSHIFT_DIRECT_PROMPT_V2


def test_demandshift_prompt_v2_rejects_out_of_order_rows_without_repair() -> None:
    payload = {
        "predictions": [
            {"sku_id": "b", "q10": 1.0, "q50": 2.0, "q90": 3.0},
            {"sku_id": "a", "q10": 1.0, "q50": 2.0, "q90": 3.0},
        ]
    }
    legacy = validate_direct_output(
        "demandshift_inventory", payload, expected_ids=["a", "b"]
    )
    assert [row["sku_id"] for row in legacy["predictions"]] == ["a", "b"]
    with pytest.raises(ValueError, match="appear in expected order"):
        validate_direct_output(
            "demandshift_inventory",
            payload,
            expected_ids=["a", "b"],
            strict_target_order=True,
        )


def test_demandshift_fitted_v2_rejects_ordinal_rows_without_repair() -> None:
    train = _instance("demandshift_inventory", "train")
    validation = _instance("demandshift_inventory", "val")
    validation.structured_covariates["skus"].append(
        {"sku_id": "s2", "base_demand": 11.0}
    )

    class OutOfOrderClient:
        def extract_json(self, **_: object) -> dict[str, object]:
            return {
                "predictions": [
                    {"target_ordinal": "t1", "q10": 1.0, "q50": 2.0, "q90": 3.0},
                    {"target_ordinal": "t0", "q10": 1.0, "q50": 2.0, "q90": 3.0},
                ]
            }

    arm = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "information_contract": DIRECT_INFORMATION_CONTRACT,
            "prompt_version": DEMANDSHIFT_DIRECT_PROMPT_V2,
        },
        client=OutOfOrderClient(),
    )
    arm.fit([train])
    result = arm.predict_instance(
        validation,
        phase="validation",
        candidate={
            "prompt_version": DEMANDSHIFT_DIRECT_PROMPT_V2,
            "prompt_setting_id": "evidence_neutral_v1",
            "prompt_mode": "prediction_only",
        },
    )
    assert result.parse_ok is False
    assert result.prediction_records == []
    assert result.error is not None and "expected order" in result.error


def test_fair_direct_selection_returns_paired_mode_panels(tmp_path: Path) -> None:
    class RecordingClient:
        def extract_json(self, *, prompt: str, **_: object) -> dict[str, object]:
            marker = "Input JSON:\n"
            start = prompt.index(marker) + len(marker)
            end = prompt.index("\nTraining demonstrations JSON:", start)
            payload = json.loads(prompt[start:end])
            return {
                "predictions": [
                    {"sku_id": row["sku_id"], "q10": 0.0, "q50": 1.0, "q90": 1.0}
                    for row in payload["targets"]
                ]
            }

    candidates = [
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
    arm = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "cache_dir": str(tmp_path / "cache"),
            "candidate_budget": 6,
            "require_selection": True,
        },
        client=RecordingClient(),
    )
    selection = arm.select(
        [_instance("demandshift_inventory", "train", value=1.0)],
        [_instance("demandshift_inventory", "val", value=1.0)],
        candidates=candidates,
        selection_config={"selection_profile": FAIR_GRID_PROFILE},
    )
    assert set(selection.candidate_settings_by_mode) == {
        "prediction_only",
        "decision_aware",
    }
    assert all(
        len(selection.candidate_settings_by_mode[mode]) == 3
        for mode in ("prediction_only", "decision_aware")
    )
    assert set(selection.selected_by_mode) == {
        "prediction_only",
        "decision_aware",
    }
    assert set(selection.selected_by_mode["prediction_only"]) == {
        "predictive",
        "decision",
    }
    assert set(selection.selected_by_mode["decision_aware"]) == {
        "predictive",
        "decision",
    }
    assert selection.selected_scores_by_mode["prediction_only"]["predictive"].keys() == {
        "predictive",
        "decision",
    }
    receipt = selection.to_dict()
    assert receipt["pooled_selection"]["analysis_role"] == "legacy_diagnostic_only"


def test_malformed_direct_output_stays_a_failure(tmp_path: Path) -> None:
    class BadClient:
        def extract_json(self, **_: object) -> dict[str, object]:
            return {"predictions": [{"sku_id": "s", "q10": 2.0, "q50": 1.0, "q90": 3.0}]}

    arm = DirectLLMPredictor(
        {"task": "cyberpatch", "provider": "fake", "cache_dir": str(tmp_path / "cache")},
        client=BadClient(),
    )
    result = arm.predict_instance(_instance("cyberpatch"))
    assert not result.parse_ok
    assert result.prediction_records == []
    with pytest.raises(DirectPredictionFailure):
        arm.predict_split([_instance("cyberpatch", value=0.0)])


def test_shared_domain_direct_projection_keeps_raw_values_and_cache_identity(
    tmp_path: Path,
) -> None:
    class LargeDemandClient:
        def extract_json(self, **_: object) -> dict[str, object]:
            return {
                "predictions": [
                    {"sku_id": "s", "q10": -5.0, "q50": 2_000_000.0, "q90": 3_000_000.0}
                ]
            }

    config = {
        "task": "demandshift_inventory",
        "provider": "fake",
        "schema_version": "demandshift_inventory_direct_domain_v1",
        "output_policy": {
            "policy_id": "shared_target_domain_v1",
            "target_contract": "nonnegative_demand",
        },
        "cache_dir": str(tmp_path / "policy-cache"),
    }
    policy_arm = DirectLLMPredictor(config, client=LargeDemandClient())
    result = policy_arm.predict_instance(_instance("demandshift_inventory"))
    assert result.parse_ok
    assert result.output["predictions"][0]["q10"] == -5.0
    assert result.projected_output["predictions"][0]["q10"] == 0.0
    assert result.prediction_records[0].raw_quantiles["q10"] == -5.0
    assert result.prediction_records[0].quantiles["q50"] == 2_000_000.0
    assert result.prediction_records[0].projection_count == 1
    assert result.trace["output_policy"]["policy_id"] == "shared_target_domain_v1"
    assert result.trace["projection_value_count"] == 1
    assert result.trace["raw_prediction_payload"]["predictions"][0]["q90"] == 3_000_000.0

    legacy = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "cache_dir": str(tmp_path / "legacy-cache"),
        },
        client=LargeDemandClient(),
    )
    legacy_result = legacy.predict_instance(_instance("demandshift_inventory"))
    assert legacy_result.parse_ok is False
    assert legacy_result.prediction_records == []
    assert result.cache_key != legacy_result.cache_key


def test_shared_domain_direct_crossed_quantiles_remain_a_failure(tmp_path: Path) -> None:
    class CrossedClient:
        def extract_json(self, **_: object) -> dict[str, object]:
            return {
                "predictions": [
                    {"sku_id": "s", "q10": -5.0, "q50": -8.0, "q90": 3_000_000.0}
                ]
            }

    arm = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "schema_version": "demandshift_inventory_direct_domain_v1",
            "output_policy": {
                "policy_id": "shared_target_domain_v1",
                "target_contract": "nonnegative_demand",
            },
            "cache_dir": str(tmp_path / "cache"),
        },
        client=CrossedClient(),
    )
    result = arm.predict_instance(_instance("demandshift_inventory"))
    assert result.parse_ok is False
    assert result.prediction_records == []
    assert result.projected_output is None


def test_legacy_domain_still_rejects_demand_above_one_million() -> None:
    with pytest.raises(ValueError, match="outside"):
        validate_direct_output(
            "demandshift_inventory",
            {
                "predictions": [
                    {"sku_id": "s", "q10": 0.0, "q50": 2_000_000.0, "q90": 3_000_000.0}
                ]
            },
            expected_ids=["s"],
        )


def test_stocknet_shared_domain_requires_contract_and_projects_lower_bound(
    tmp_path: Path,
) -> None:
    class ReturnClient:
        def extract_json(self, **_: object) -> dict[str, object]:
            return {
                "predictions": [
                    {"sku_id": "s", "q10": -2.0, "q50": -0.5, "q90": 0.5}
                ]
            }

    config = {
        "task": "stocknet_portfolio",
        "provider": "fake",
        "schema_version": "stocknet_portfolio_direct_domain_v1",
        "output_policy": {
            "policy_id": "shared_target_domain_v1",
            "target_contract": "next_day_excess_return",
            "cash_rate_daily": 0.0001,
        },
        "cache_dir": str(tmp_path / "cache"),
    }
    arm = DirectLLMPredictor(config, client=ReturnClient())
    unknown = _instance("stocknet_portfolio")
    with pytest.raises(ValueError, match="unknown StockNet target contract"):
        arm.predict_instance(unknown)

    instance = _stocknet_anchor_instance()
    instance.structured_covariates["context"]["label_type"] = "next_day_excess_return"
    instance.uncertainty_targets["sku_targets"][0]["label_type"] = (
        "next_day_excess_return"
    )
    instance.optimization_metadata["cash_rate_daily"] = 0.0001
    result = arm.predict_instance(instance)
    assert result.parse_ok
    assert result.prediction_records[0].quantiles["q10"] == pytest.approx(-1.0001)
    assert result.prediction_records[0].raw_quantiles["q10"] == -2.0
    assert result.prediction_records[0].projection_count == 1


def test_ollama_truncated_direct_response_is_a_failed_audited_record(tmp_path: Path) -> None:
    partial = '{"predictions":[{"sku_id":"s","q10":0.0'

    class TruncatedSDK:
        def chat(self, **_: object) -> dict[str, object]:
            return {
                "message": {"content": partial},
                "done_reason": "length",
                "prompt_eval_count": 2610,
                "eval_count": 512,
                "load_duration": 1_000,
                "total_duration": 12_000,
            }

    cache_root = tmp_path / "cache"
    arm = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "ollama",
            "model": "qwen2.5:3b",
            "cache_dir": str(cache_root),
            "timeout_seconds": 30,
        },
        client=OllamaHostedClient(sdk_client=TruncatedSDK(), max_retries=0),
        trace_dir=tmp_path / "traces",
    )
    result = arm.predict_instance(_instance("demandshift_inventory"))
    assert result.parse_ok is False
    assert result.prediction_records == []
    assert result.raw_output["message"]["content"] == partial
    assert result.response_evidence["usage"]["eval_count"] == 512
    assert result.trace["status"] == "failed"
    assert result.trace["usage"]["prompt_eval_count"] == 2610
    assert result.trace["input_tokens"] == 2610
    assert result.trace["output_tokens"] == 512
    assert result.trace["provider_timing"]["total_duration"] == 12_000
    assert result.trace["response_evidence"]["finish_reason"] == "length"

    entry = CacheStore(cache_root, mode="read").load_entry(result.cache_key)
    assert entry is not None
    assert entry.parse_ok is False
    assert entry.payload == {}
    assert entry.raw_output["message"]["content"] == partial
    assert entry.metadata["response_evidence"]["durations"]["total_duration"] == 12_000


def test_validation_selection_uses_train_demos_and_never_test(tmp_path: Path) -> None:
    class RecordingClient:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def extract_json(self, *, prompt: str, **_: object) -> dict[str, object]:
            self.prompts.append(prompt)
            marker = "Input JSON:\n"
            start = prompt.index(marker) + len(marker)
            end = prompt.index("\nTraining demonstrations JSON:", start)
            payload = json.loads(prompt[start:end])
            return {"predictions": [{"sku_id": row["sku_id"], "q10": 0.0, "q50": 1.0, "q90": 1.0} for row in payload["targets"]]}

    client = RecordingClient()
    arm = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "fake",
            "cache_dir": str(tmp_path / "cache"),
            "demonstrations": {"enabled": True, "max_examples": 1},
            "candidates": [{"prompt_version": "candidate-a", "temperature": 0.0}],
        },
        client=client,
    )
    train = _instance("demandshift_inventory", "train", value=7.0)
    val = _instance("demandshift_inventory", "val", value=1.0)
    selection = arm.select([train], [val])
    assert selection.selection_split == "val"
    assert all("7.0" in prompt for prompt in client.prompts)
    assert not any("oracle_quantiles" in prompt for prompt in client.prompts)
    test = _instance("demandshift_inventory", "test_id", value=9.0)
    arm.predict_instance(test)
    assert len(client.prompts) == 2


def test_cache_identity_reuses_response_and_keeps_prompt_in_trace(tmp_path: Path) -> None:
    class CountingClient:
        def __init__(self) -> None:
            self.calls = 0

        def extract_json(self, **_: object) -> dict[str, object]:
            self.calls += 1
            return {"predictions": [{"sku_id": "s", "q10": 0.0, "q50": 1.0, "q90": 1.0}]}

    client = CountingClient()
    cache = CacheStore(tmp_path / "cache")
    arm = DirectLLMPredictor({"task": "cyberpatch", "provider": "fake"}, cache_store=cache, client=client)
    first = arm.predict_instance(_instance("cyberpatch"))
    second = arm.predict_instance(_instance("cyberpatch"))
    assert client.calls == 1
    assert second.trace["cached"] is True
    assert second.trace["prompt"] == first.trace["prompt"]
    assert first.cache_key == second.cache_key


@pytest.mark.parametrize("task", sorted(TASK_FIELDS))
def test_task_schemas_are_strict(task: str) -> None:
    schema = direct_json_schema(task)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["predictions"]["items"]["additionalProperties"] is False
