"""Offline checks for the Time-MMD Energy LLM semantic-extraction arm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import textpredopt.representations.timemmd_llm_json as timemmd_llm_json_module
from textpredopt.harness.config import load_config
from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.representations.base import build_extractor
from textpredopt.representations.cache import (
    CACHED_EXTRACTOR_TYPES,
    CacheStore,
    extractor_uses_cache,
)
from textpredopt.representations.prompt_core import DOCUMENT_PLACEHOLDERS
from textpredopt.representations.timemmd_llm_json import (
    BOOL_FIELDS,
    SIGNED_FIELDS,
    timemmd_energy_json_schema,
    timemmd_energy_template,
    validate_timemmd_energy_payload,
)

REAL_CONFIG = Path("configs/extractor/timemmd_llm_json_ollama_qwen25_3b.yaml")
SHUFFLED_CONFIG = Path(
    "configs/extractor/shuffled_timemmd_llm_json_ollama_qwen25_3b.yaml"
)
WINDOW_START = "2011-12-19"
WINDOW_END = "2011-12-23"
FACT_TEXT = (
    "The depot raised its quote to $4.89 per gallon on December 26, 2011."
)


def _payload(**overrides: Any) -> dict[str, Any]:
    """Return a well-formed model reply, with any field overridden."""

    payload: dict[str, Any] = {name: False for name in BOOL_FIELDS}
    payload.update({name: 0 for name in SIGNED_FIELDS})
    payload["confidence"] = 0.5
    payload.update(overrides)
    return payload


class FakeTimeMMDHostedClient:
    """Hosted client stand-in that counts calls and never touches a network."""

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.extract_calls = 0
        self.prompts: list[str] = []
        self.payload = payload if payload is not None else _payload(
            reported_price_direction=2,
            wholesale_or_crude_direction=1,
            multi_week_trend=True,
            reports_realized_change=True,
            confidence=0.8,
        )

    def extract_json(
        self, *, prompt: str, schema: dict, model: str, temperature: float
    ) -> dict[str, Any]:
        assert "fuel-price signals" in prompt
        assert schema["properties"]["supply_pressure"]["minimum"] == -2
        assert schema["properties"]["background_only"]["type"] == "boolean"
        assert model == "qwen2.5:3b"
        assert temperature == 0.0
        self.extract_calls += 1
        self.prompts.append(prompt)
        return dict(self.payload)


def _instance() -> Instance:
    """Return one anchor week shaped as the Time-MMD Energy adapter emits it."""

    return Instance(
        instance_id="timemmd_energy::2011-12-26",
        split="test_id",
        text_docs=[
            TextDocument(
                doc_id="timemmd_energy_report-2011-12-19-0",
                doc_type="market_fact",
                text=FACT_TEXT,
                metadata={
                    "source": "timemmd_energy_report",
                    "source_file": "textual/Energy/Energy_report.csv",
                    "window_start_date": WINDOW_START,
                    "window_end_date": WINDOW_END,
                    "latest_mentioned_date": "2011-12-26",
                    "anchor_date": "2011-12-26",
                    "text_provenance": "as_of_declared_window",
                },
            )
        ],
        structured_covariates={
            "context": {"task_type": "timemmd_energy_act_wait", "num_text_docs": 1},
            "skus": [{"sku_id": "us_national", "price": 4.74}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": "us_national",
                    "realized_demand": 1.0,
                    "realized_risk_event": 1,
                    "oracle_quantiles": {"q10": 1.0, "q50": 1.0, "q90": 1.0},
                }
            ]
        },
        optimization_metadata={
            "optimizer_type": "threshold_act_wait",
            "text_provenance": "as_of_declared_window",
            "sku_params": [],
        },
    )


def _extractor(cache_store: CacheStore, client: Any) -> Any:
    """Build the real arm from its tracked config with a stub client."""

    return build_extractor(
        load_config(REAL_CONFIG), cache_store=cache_store, client=client
    )


# --------------------------------------------------------------- the schema


def test_the_arm_is_registered_and_cache_served(tmp_path: Path) -> None:
    """The type builds from the factory and the cache knows to serve it."""

    assert "timemmd_llm_json" in CACHED_EXTRACTOR_TYPES
    assert extractor_uses_cache(load_config(REAL_CONFIG))
    assert extractor_uses_cache(load_config(SHUFFLED_CONFIG))
    extractor = _extractor(CacheStore(tmp_path, mode="read"), FakeTimeMMDHostedClient())
    assert extractor.representation_kind == "timemmd_semantic_json"
    assert extractor.schema_version == "timemmd_energy_v1"


def test_every_schema_field_is_bounded_and_required() -> None:
    """No field asks the model for a free number it cannot read off a fact."""

    schema = timemmd_energy_json_schema()
    assert schema["additionalProperties"] is False
    properties = schema["properties"]
    assert set(schema["required"]) == set(properties)
    assert set(properties) == {*BOOL_FIELDS, *SIGNED_FIELDS, "confidence"}
    for name in BOOL_FIELDS:
        assert properties[name]["type"] == "boolean"
    for name in SIGNED_FIELDS:
        assert properties[name] == {
            "type": "integer",
            "minimum": -2,
            "maximum": 2,
            "description": properties[name]["description"],
        }
    assert properties["confidence"]["minimum"] == 0.0
    assert properties["confidence"]["maximum"] == 1.0
    assert all(properties[name].get("description") for name in properties)


def test_the_neutral_template_is_all_zeros() -> None:
    """A failed parse must not smuggle a direction into the feature vector."""

    assert set(timemmd_energy_template()) == set(timemmd_energy_json_schema()["properties"])
    assert set(timemmd_energy_template().values()) == {0.0}


# ----------------------------------------------------------- validate/clamp


def test_validation_accepts_a_well_formed_payload() -> None:
    """Booleans become 0/1 and in-range ordinals survive untouched."""

    payload = _payload(
        reported_price_direction=2,
        wholesale_or_crude_direction=-1,
        expected_price_direction=1,
        supply_pressure=-2,
        demand_pressure=0,
        reports_realized_change=True,
        multi_week_trend=True,
        policy_or_geopolitical_event=False,
        background_only=False,
        confidence=0.75,
    )
    features = validate_timemmd_energy_payload(payload)
    assert features["reported_price_direction"] == 2.0
    assert features["wholesale_or_crude_direction"] == -1.0
    assert features["supply_pressure"] == -2.0
    assert features["reports_realized_change"] == 1.0
    assert features["policy_or_geopolitical_event"] == 0.0
    assert features["confidence"] == 0.75


@pytest.mark.parametrize(
    ("field", "sent", "expected"),
    [
        ("reported_price_direction", 7, 2.0),
        ("reported_price_direction", -9, -2.0),
        ("supply_pressure", 2.6, 2.0),
        ("demand_pressure", -1000, -2.0),
        ("confidence", 3.5, 1.0),
        ("confidence", -0.5, 0.0),
    ],
)
def test_validation_clamps_out_of_range_values(
    field: str, sent: Any, expected: float
) -> None:
    """An out-of-range reply is clamped rather than rejected."""

    features = validate_timemmd_energy_payload(_payload(**{field: sent}))
    assert features[field] == expected


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("not a mapping", id="not_a_mapping"),
        pytest.param(
            {name: value for name, value in _payload().items() if name != "background_only"},
            id="missing_boolean",
        ),
        pytest.param(_payload(background_only=1), id="boolean_sent_as_integer"),
        pytest.param(_payload(background_only="true"), id="boolean_sent_as_string"),
        pytest.param(_payload(supply_pressure="up"), id="ordinal_sent_as_string"),
        pytest.param(_payload(supply_pressure=True), id="ordinal_sent_as_boolean"),
        pytest.param(_payload(supply_pressure=None), id="ordinal_missing"),
        pytest.param(_payload(confidence="high"), id="confidence_sent_as_string"),
    ],
)
def test_validation_rejects_malformed_payloads(payload: Any) -> None:
    """Anything the schema did not promise raises rather than being coerced."""

    with pytest.raises(ValueError):
        validate_timemmd_energy_payload(payload)


def test_a_malformed_reply_takes_the_neutral_fallback(tmp_path: Path) -> None:
    """`parse_output` records the failure instead of raising through the run."""

    extractor = _extractor(CacheStore(tmp_path, mode="read"), FakeTimeMMDHostedClient())
    features, parse_ok = extractor.parse_output("the model wrote prose")
    assert parse_ok is False
    assert features == timemmd_energy_template()


# ------------------------------------------------------- extraction and cache


def test_extraction_through_the_pipeline_hits_the_cache(tmp_path: Path) -> None:
    """A second extraction of the same fact is served without a model call."""

    client = FakeTimeMMDHostedClient()
    extractor = _extractor(CacheStore(tmp_path), client)
    first = extractor.extract(_instance())
    second = extractor.extract(_instance())
    assert first.parse_ok
    assert first.extractor_id == "timemmd_llm_json_ollama_qwen25_3b"
    assert first.representation_kind == "timemmd_semantic_json"
    assert first.features["reported_price_direction"] == 2.0
    assert first.features["multi_week_trend"] == 1.0
    assert first.features["confidence"] == 0.8
    assert second.features == first.features
    assert second.cache_key == first.cache_key
    assert client.extract_calls == 1


def test_the_prompt_carries_the_fact_but_no_declared_window_date(
    tmp_path: Path,
) -> None:
    """Only the fact and its corpus label reach the model; metadata dates do not."""

    client = FakeTimeMMDHostedClient()
    extractor = _extractor(CacheStore(tmp_path), client)
    extractor.extract(_instance())
    prompt = client.prompts[0]
    assert FACT_TEXT in prompt
    assert "timemmd_energy_report" in prompt
    assert WINDOW_START not in prompt
    assert WINDOW_END not in prompt


def test_the_prompt_template_carries_placeholders_not_documents(
    tmp_path: Path,
) -> None:
    """The hashed template depends on the framing, not on any one fact."""

    extractor = _extractor(CacheStore(tmp_path), FakeTimeMMDHostedClient())
    template = extractor.prompt_template()
    assert all(slot in template for slot in DOCUMENT_PLACEHOLDERS)
    assert FACT_TEXT not in template
    identity = extractor.cache_identity(_instance())
    assert "extractor_id" not in identity
    assert identity["schema_sha256"] is not None


def test_a_prompt_edit_without_a_version_bump_moves_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rewording the prompt must not serve entries the new prompt never made."""

    instance = _instance()
    extractor = _extractor(CacheStore(tmp_path), FakeTimeMMDHostedClient())
    before = extractor.cache_key(instance)
    unedited = timemmd_llm_json_module.render_timemmd_energy_prompt

    def _edited(**kwargs: Any) -> str:
        return "Answer in French. " + unedited(**kwargs)

    monkeypatch.setattr(
        timemmd_llm_json_module, "render_timemmd_energy_prompt", _edited
    )
    assert extractor.prompt_version == "v1"
    assert extractor.schema_version == "timemmd_energy_v1"
    assert extractor.cache_key(instance) != before


def test_a_schema_edit_without_a_version_bump_moves_the_key(tmp_path: Path) -> None:
    """Editing the schema object must not serve entries built from the old one."""

    instance = _instance()
    extractor = _extractor(CacheStore(tmp_path), FakeTimeMMDHostedClient())
    before = extractor.cache_key(instance)
    extractor.json_schema = {
        **extractor.json_schema,
        "properties": {
            **extractor.json_schema["properties"],
            "supply_pressure": {"type": "integer", "minimum": -3, "maximum": 3},
        },
    }
    assert extractor.schema_version == "timemmd_energy_v1"
    assert extractor.cache_key(instance) != before


# ------------------------------------------------------- the shuffled control


def test_the_shuffled_config_wraps_the_real_extractor(tmp_path: Path) -> None:
    """The control permutes documents around the same extraction identity."""

    real_config = load_config(REAL_CONFIG)
    shuffled_config = load_config(SHUFFLED_CONFIG)
    wrapped = shuffled_config["wrapped_extractor"]

    assert shuffled_config["extractor"] == "shuffled_text"
    assert shuffled_config["seed"] == 0
    assert shuffled_config["extractor_id"] != real_config["extractor_id"]
    assert wrapped["extractor_id"] != real_config["extractor_id"]
    assert wrapped["extractor_id"] != shuffled_config["extractor_id"]
    for key in (
        "extractor",
        "schema_version",
        "provider",
        "model",
        "temperature",
        "prompt_version",
        "timeout_seconds",
    ):
        assert wrapped[key] == real_config[key], key

    instance = _instance()
    real = _extractor(CacheStore(tmp_path), FakeTimeMMDHostedClient())
    control = build_extractor(
        shuffled_config,
        cache_store=CacheStore(tmp_path),
        client=FakeTimeMMDHostedClient(),
    )
    assert control.wrapped_extractor.cache_identity(instance) == real.cache_identity(
        instance
    )
    assert control.wrapped_extractor.cache_key(instance) == real.cache_key(instance)
