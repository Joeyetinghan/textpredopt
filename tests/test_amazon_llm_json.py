"""Offline checks for the Amazon review LLM semantic-extraction arm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import textpredopt.representations.amazon_llm_json as amazon_llm_json_module
from textpredopt.harness.config import load_config
from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.representations.amazon_llm_json import (
    BOOL_FIELDS,
    SIGNED_FIELDS,
    amazon_reviews_json_schema,
    amazon_reviews_template,
    validate_amazon_reviews_payload,
)
from textpredopt.representations.base import build_extractor
from textpredopt.representations.cache import (
    CACHED_EXTRACTOR_TYPES,
    CacheStore,
    extractor_uses_cache,
)
from textpredopt.representations.prompt_core import DOCUMENT_PLACEHOLDERS

REAL_CONFIG = Path("configs/extractor/amazon_llm_json_ollama_qwen25_3b.yaml")
SHUFFLED_CONFIG = Path(
    "configs/extractor/shuffled_amazon_llm_json_ollama_qwen25_3b.yaml"
)
FIRST_REVIEW = (
    "Fits perfectly\nDropped straight into my dryer and it has run quietly for "
    "a month."
)
SECOND_REVIEW = (
    "Stopped working\nArrived cracked and stopped working after three weeks, so "
    "I asked for a refund."
)


def _payload(**overrides: Any) -> dict[str, Any]:
    """Return a well-formed model reply, with any field overridden."""

    payload: dict[str, Any] = {name: False for name in BOOL_FIELDS}
    payload.update({name: 0 for name in SIGNED_FIELDS})
    payload["confidence"] = 0.5
    payload.update(overrides)
    return payload


class FakeAmazonHostedClient:
    """Hosted client stand-in that counts calls and never touches a network."""

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.extract_calls = 0
        self.prompts: list[str] = []
        self.payload = (
            payload
            if payload is not None
            else _payload(
                reliability_signal=-2,
                fit_or_compatibility_signal=1,
                mentions_return_or_refund=True,
                confidence=0.8,
            )
        )

    def extract_json(
        self, *, prompt: str, schema: dict, model: str, temperature: float
    ) -> dict[str, Any]:
        assert "customer reviews" in prompt
        assert schema["properties"]["reliability_signal"]["minimum"] == -2
        assert schema["properties"]["mentions_return_or_refund"]["type"] == "boolean"
        assert model == "qwen2.5:3b"
        assert temperature == 0.0
        self.extract_calls += 1
        self.prompts.append(prompt)
        return dict(self.payload)


def _instance() -> Instance:
    """Return one item-quarter shaped as the Amazon Reviews adapter emits it."""

    return Instance(
        instance_id="amazon_reviews::B0FAKE0001::2019Q4",
        split="test_id",
        text_docs=[
            TextDocument(
                doc_id="B0FAKE0001-2019Q3-0",
                doc_type="customer_review",
                text=FIRST_REVIEW,
                metadata={
                    "source": "amazon_reviews_2023",
                    "review_quarter": "2019Q3",
                    "rating": 5.0,
                    "helpful_vote": 3,
                    "anchor_date": "2019-10-01",
                    "text_provenance": "as_of_declared_window",
                },
            ),
            TextDocument(
                doc_id="B0FAKE0001-2019Q3-1",
                doc_type="customer_review",
                text=SECOND_REVIEW,
                metadata={
                    "source": "amazon_reviews_2023",
                    "review_quarter": "2019Q3",
                    "rating": 1.0,
                    "helpful_vote": 0,
                    "anchor_date": "2019-10-01",
                    "text_provenance": "as_of_declared_window",
                },
            ),
        ],
        structured_covariates={
            "context": {
                "task_type": "amazon_reviews_quarterly_demand",
                "num_text_docs": 2,
            },
            "skus": [{"sku_id": "B0FAKE0001@2019Q4", "history_demand_lag_1": 0.03}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": "B0FAKE0001@2019Q4",
                    "realized_demand": 0.04,
                    "realized_risk_event": 0.04,
                    "oracle_quantiles": {"q10": 0.04, "q50": 0.04, "q90": 0.04},
                }
            ]
        },
        optimization_metadata={
            "optimizer_type": "newsvendor_capacitated",
            "text_provenance": "as_of_declared_window",
            "capacity": 0.06,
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

    assert "amazon_llm_json" in CACHED_EXTRACTOR_TYPES
    assert extractor_uses_cache(load_config(REAL_CONFIG))
    assert extractor_uses_cache(load_config(SHUFFLED_CONFIG))
    extractor = _extractor(CacheStore(tmp_path, mode="read"), FakeAmazonHostedClient())
    assert extractor.representation_kind == "amazon_reviews_semantic_json"
    assert extractor.schema_version == "amazon_reviews_v1"


def test_every_schema_field_is_bounded_and_required() -> None:
    """No field asks the model for a free number a review cannot supply."""

    schema = amazon_reviews_json_schema()
    assert schema["additionalProperties"] is False
    properties = schema["properties"]
    assert set(schema["required"]) == set(properties)
    assert set(properties) == {*BOOL_FIELDS, *SIGNED_FIELDS, "confidence"}
    for name in BOOL_FIELDS:
        assert properties[name]["type"] == "boolean"
    for name in SIGNED_FIELDS:
        assert properties[name]["type"] == "integer"
        assert properties[name]["minimum"] == -2
        assert properties[name]["maximum"] == 2
    assert properties["confidence"]["minimum"] == 0.0
    assert properties["confidence"]["maximum"] == 1.0
    assert all(properties[name].get("description") for name in properties)


def test_the_schema_asks_for_no_covariate_the_structured_arm_already_has() -> None:
    """Ratings, counts and the label itself stay out of the schema."""

    names = set(amazon_reviews_json_schema()["properties"])
    for forbidden in ("rating", "star", "review_count", "demand", "sales", "price"):
        assert not any(forbidden in name for name in names), forbidden


def test_the_neutral_template_is_all_zeros() -> None:
    """A failed parse must not smuggle a direction into the feature vector."""

    assert set(amazon_reviews_template()) == set(
        amazon_reviews_json_schema()["properties"]
    )
    assert set(amazon_reviews_template().values()) == {0.0}


# ----------------------------------------------------------- validate/clamp


def test_validation_accepts_a_well_formed_payload() -> None:
    """Booleans become 0/1 and in-range ordinals survive untouched."""

    features = validate_amazon_reviews_payload(
        _payload(
            reliability_signal=-2,
            fit_or_compatibility_signal=2,
            value_signal=-1,
            repeat_purchase_signal=1,
            satisfaction_trend=0,
            mentions_return_or_refund=True,
            mentions_alternative_product=False,
            confidence=0.75,
        )
    )
    assert features["reliability_signal"] == -2.0
    assert features["fit_or_compatibility_signal"] == 2.0
    assert features["value_signal"] == -1.0
    assert features["mentions_return_or_refund"] == 1.0
    assert features["mentions_alternative_product"] == 0.0
    assert features["confidence"] == 0.75


@pytest.mark.parametrize(
    ("field", "sent", "expected"),
    [
        ("reliability_signal", 7, 2.0),
        ("reliability_signal", -9, -2.0),
        ("satisfaction_trend", 2.6, 2.0),
        ("repeat_purchase_signal", -1000, -2.0),
        ("confidence", 3.5, 1.0),
        ("confidence", -0.5, 0.0),
    ],
)
def test_validation_clamps_out_of_range_values(
    field: str, sent: Any, expected: float
) -> None:
    """An out-of-range reply is clamped rather than rejected."""

    features = validate_amazon_reviews_payload(_payload(**{field: sent}))
    assert features[field] == expected


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("not a mapping", id="not_a_mapping"),
        pytest.param(
            {
                name: value
                for name, value in _payload().items()
                if name != "mentions_return_or_refund"
            },
            id="missing_boolean",
        ),
        pytest.param(_payload(mentions_return_or_refund=1), id="boolean_as_integer"),
        pytest.param(
            _payload(mentions_return_or_refund="true"), id="boolean_as_string"
        ),
        pytest.param(_payload(reliability_signal="bad"), id="ordinal_as_string"),
        pytest.param(_payload(reliability_signal=True), id="ordinal_as_boolean"),
        pytest.param(_payload(reliability_signal=None), id="ordinal_missing"),
        pytest.param(_payload(confidence="high"), id="confidence_as_string"),
    ],
)
def test_validation_rejects_malformed_payloads(payload: Any) -> None:
    """Anything the schema did not promise raises rather than being coerced."""

    with pytest.raises(ValueError):
        validate_amazon_reviews_payload(payload)


def test_a_malformed_reply_takes_the_neutral_fallback(tmp_path: Path) -> None:
    """`parse_output` records the failure instead of raising through the run."""

    extractor = _extractor(CacheStore(tmp_path, mode="read"), FakeAmazonHostedClient())
    features, parse_ok = extractor.parse_output("the model wrote prose")
    assert parse_ok is False
    assert features == amazon_reviews_template()


# ------------------------------------------------------- extraction and cache


def test_extraction_through_the_pipeline_hits_the_cache(tmp_path: Path) -> None:
    """A second extraction of the same reviews is served without a model call."""

    client = FakeAmazonHostedClient()
    extractor = _extractor(CacheStore(tmp_path), client)
    first = extractor.extract(_instance())
    second = extractor.extract(_instance())
    assert first.parse_ok
    assert first.extractor_id == "amazon_llm_json_ollama_qwen25_3b"
    assert first.representation_kind == "amazon_reviews_semantic_json"
    assert first.features["reliability_signal"] == -2.0
    assert first.features["mentions_return_or_refund"] == 1.0
    assert first.features["confidence"] == 0.8
    assert second.features == first.features
    assert second.cache_key == first.cache_key
    assert client.extract_calls == 1


def test_the_prompt_carries_review_text_and_nothing_else(tmp_path: Path) -> None:
    """No rating, helpful-vote count, quarter label or anchor date is rendered."""

    client = FakeAmazonHostedClient()
    extractor = _extractor(CacheStore(tmp_path), client)
    extractor.extract(_instance())
    prompt = client.prompts[0]
    assert FIRST_REVIEW in prompt
    assert SECOND_REVIEW in prompt
    assert prompt.index(FIRST_REVIEW) < prompt.index(SECOND_REVIEW)
    assert "2019Q3" not in prompt
    assert "2019-10-01" not in prompt
    assert "helpful" not in prompt.lower()


def test_the_prompt_template_carries_placeholders_not_documents(
    tmp_path: Path,
) -> None:
    """The hashed template depends on the framing, not on any one review."""

    extractor = _extractor(CacheStore(tmp_path), FakeAmazonHostedClient())
    template = extractor.prompt_template()
    assert all(slot in template for slot in DOCUMENT_PLACEHOLDERS)
    assert FIRST_REVIEW not in template
    identity = extractor.cache_identity(_instance())
    assert "extractor_id" not in identity
    assert identity["schema_sha256"] is not None


def test_a_prompt_edit_without_a_version_bump_moves_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rewording the prompt must not serve entries the new prompt never made."""

    instance = _instance()
    extractor = _extractor(CacheStore(tmp_path), FakeAmazonHostedClient())
    before = extractor.cache_key(instance)
    unedited = amazon_llm_json_module.render_amazon_reviews_prompt

    def _edited(**kwargs: Any) -> str:
        return "Answer in French. " + unedited(**kwargs)

    monkeypatch.setattr(
        amazon_llm_json_module, "render_amazon_reviews_prompt", _edited
    )
    assert extractor.prompt_version == "v1"
    assert extractor.schema_version == "amazon_reviews_v1"
    assert extractor.cache_key(instance) != before


def test_a_schema_edit_without_a_version_bump_moves_the_key(tmp_path: Path) -> None:
    """Editing the schema object must not serve entries built from the old one."""

    instance = _instance()
    extractor = _extractor(CacheStore(tmp_path), FakeAmazonHostedClient())
    before = extractor.cache_key(instance)
    extractor.json_schema = {
        **extractor.json_schema,
        "properties": {
            **extractor.json_schema["properties"],
            "reliability_signal": {"type": "integer", "minimum": -3, "maximum": 3},
        },
    }
    assert extractor.schema_version == "amazon_reviews_v1"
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
    real = _extractor(CacheStore(tmp_path), FakeAmazonHostedClient())
    control = build_extractor(
        shuffled_config,
        cache_store=CacheStore(tmp_path),
        client=FakeAmazonHostedClient(),
    )
    assert control.wrapped_extractor.cache_identity(instance) == real.cache_identity(
        instance
    )
    assert control.wrapped_extractor.cache_key(instance) == real.cache_key(instance)
