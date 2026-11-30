"""Offline checks for the StockNet LLM semantic-extraction arm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import textpredopt.representations.stocknet_llm_json as stocknet_llm_json_module
from textpredopt.harness.config import load_config
from textpredopt.harness.schemas import Instance, TextDocument, flatten_features
from textpredopt.representations.base import build_extractor
from textpredopt.representations.cache import (
    CACHED_EXTRACTOR_TYPES,
    CacheStore,
    extractor_uses_cache,
)
from textpredopt.representations.prompt_core import DOCUMENT_PLACEHOLDERS
from textpredopt.representations.stocknet_llm_json import (
    BOOL_FIELDS,
    EVENT_TYPES,
    SIGNED_FIELDS,
    stocknet_json_schema,
    stocknet_template,
    validate_stocknet_payload,
)

REAL_CONFIG = Path("configs/extractor/stocknet_llm_json_ollama_qwen25_3b.yaml")
SHUFFLED_CONFIG = Path(
    "configs/extractor/shuffled_stocknet_llm_json_ollama_qwen25_3b.yaml"
)
TWEET_TEXT = "$AAPL beats on earnings, guidance raised. Buying more here."


def _payload(**overrides: Any) -> dict[str, Any]:
    """Return a well-formed model reply, with any field overridden."""

    payload: dict[str, Any] = {name: False for name in BOOL_FIELDS}
    payload.update({name: 0 for name in SIGNED_FIELDS})
    payload["event_type"] = "none"
    payload["confidence"] = 0.5
    payload.update(overrides)
    return payload


class FakeStockNetHostedClient:
    """Hosted client stand-in that counts calls and never touches a network."""

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.extract_calls = 0
        self.prompts: list[str] = []
        self.payload = payload if payload is not None else _payload(
            expected_price_direction=2,
            news_sentiment=1,
            reports_realized_move=True,
            event_type="earnings",
            confidence=0.8,
        )

    def extract_json(
        self, *, prompt: str, schema: dict, model: str, temperature: float
    ) -> dict[str, Any]:
        assert "social-media posts" in prompt
        assert "next-day excess return" in prompt
        assert "budget" not in prompt.lower()
        assert "hold decision" not in prompt.lower()
        assert schema["properties"]["news_sentiment"]["minimum"] == -2
        assert schema["properties"]["retail_promotion"]["type"] == "boolean"
        assert schema["properties"]["event_type"]["enum"] == list(EVENT_TYPES)
        assert model == "qwen2.5:3b"
        assert temperature == 0.0
        self.extract_calls += 1
        self.prompts.append(prompt)
        return dict(self.payload)


def _instance(
    *, instance_id: str = "stocknet::AAPL::2015-10-02", texts: list[str] | None = None
) -> Instance:
    """Return one instance shaped as the StockNet adapter emits it."""

    bodies = texts if texts is not None else [TWEET_TEXT]
    return Instance(
        instance_id=instance_id,
        split="test_id",
        text_docs=[
            TextDocument(
                doc_id=f"tweet-{index}",
                doc_type="tweet",
                text=text,
                metadata={
                    "source": "stocknet_tweet",
                    "ticker": "AAPL",
                    "created_at_utc": "2015-10-01T18:22:00+00:00",
                    "anchor_utc": "2015-10-01T20:00:00+00:00",
                    "text_provenance": "as_of_anchor",
                },
            )
            for index, text in enumerate(bodies)
        ],
        structured_covariates={
            "context": {"task_type": "stocknet_portfolio", "num_text_docs": len(bodies)},
            "skus": [{"sku_id": "AAPL", "sector": "consumer_goods"}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": "AAPL",
                    "realized_demand": 0.51,
                    "realized_risk_event": 0.51,
                    "oracle_quantiles": {"q10": 0.51, "q50": 0.51, "q90": 0.51},
                }
            ]
        },
        optimization_metadata={
            "optimizer_type": "mean_variance_portfolio",
            "portfolio_formulation": "continuous_mean_variance",
            "label_type": "next_day_excess_return",
            "text_provenance": "as_of_anchor",
            "coupling_key": "2015-10-02",
            "sku_params": [],
        },
    )


def _extractor(cache_store: CacheStore, client: Any) -> Any:
    """Build the real arm from its tracked config with a stub client."""

    return build_extractor(
        load_config(REAL_CONFIG), cache_store=cache_store, client=client
    )


# ------------------------------------------------------------ registration


def test_the_arm_is_registered_and_cache_served(tmp_path: Path) -> None:
    """The type builds from the factory and the cache knows to serve it."""

    assert "stocknet_llm_json" in CACHED_EXTRACTOR_TYPES
    assert extractor_uses_cache(load_config(REAL_CONFIG))
    assert extractor_uses_cache(load_config(SHUFFLED_CONFIG))
    extractor = _extractor(CacheStore(tmp_path, mode="readwrite"), FakeStockNetHostedClient())
    assert extractor.representation_kind == "stocknet_semantic_json"


def test_the_shuffled_control_wraps_the_same_configuration() -> None:
    """The shuffled arm must wrap the real arm's own extractor configuration."""

    real = load_config(REAL_CONFIG)
    wrapped = load_config(SHUFFLED_CONFIG)["wrapped_extractor"]
    assert real["schema_version"] == "stocknet_portfolio_continuous_v1"
    assert real["prompt_version"] == "continuous_v1"
    for key in ("extractor", "schema_version", "provider", "model", "temperature", "prompt_version"):
        assert wrapped[key] == real[key]


# ----------------------------------------------------------------- the schema


def test_the_schema_bounds_every_field_it_asks_for() -> None:
    """Nothing in the schema is a free number, a date or an identifier."""

    schema = stocknet_json_schema()
    assert set(schema["required"]) == set(schema["properties"])
    for name in SIGNED_FIELDS:
        assert schema["properties"][name] == {
            "type": "integer",
            "minimum": -2,
            "maximum": 2,
            "description": stocknet_llm_json_module.FIELD_DESCRIPTIONS[name],
        }
    for name in BOOL_FIELDS:
        assert schema["properties"][name]["type"] == "boolean"
    assert schema["properties"]["confidence"]["maximum"] == 1.0
    assert schema["additionalProperties"] is False
    for rejected in ("price_target", "ticker", "company", "date", "expected_return"):
        assert rejected not in schema["properties"]


def test_out_of_range_ordinals_are_clamped_rather_than_rejected() -> None:
    """A 3B model answering 3 on a -2..2 scale still expressed a direction."""

    validated = validate_stocknet_payload(
        _payload(expected_price_direction=7, news_sentiment=-9, confidence=4.0)
    )
    assert validated["expected_price_direction"] == 2.0
    assert validated["news_sentiment"] == -2.0
    assert validated["confidence"] == 1.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"expected_price_direction": "up"},
        {"reports_realized_move": 1},
        {"event_type": "merger"},
        {"confidence": None},
    ],
)
def test_a_malformed_field_is_refused(overrides: dict[str, Any]) -> None:
    """Type errors and unlisted enum values fail rather than being coerced."""

    with pytest.raises(ValueError):
        validate_stocknet_payload(_payload(**overrides))


def test_a_malformed_reply_falls_back_to_the_neutral_vector(tmp_path: Path) -> None:
    """An unparseable reply records parse_ok=False and adds no signal."""

    client = FakeStockNetHostedClient(payload={"nonsense": True})
    record = _extractor(CacheStore(tmp_path, mode="readwrite"), client).extract(
        _instance()
    )
    assert record.parse_ok is False
    assert record.features == stocknet_template()


def test_the_enum_reaches_the_predictor_as_a_one_hot(tmp_path: Path) -> None:
    """event_type is categorical, so the feature table must not average it."""

    client = FakeStockNetHostedClient()
    record = _extractor(CacheStore(tmp_path, mode="readwrite"), client).extract(
        _instance()
    )
    features = flatten_features(record.features)
    assert features["event_type=earnings"] == 1.0
    assert "event_type" not in features


# ------------------------------------------------------------- the prompt


def test_the_prompt_carries_no_ticker_date_or_price_from_the_metadata() -> None:
    """The corpus period is inside every served model's pretraining window."""

    extractor = build_extractor(
        load_config(REAL_CONFIG), cache_store=CacheStore(mode="read")
    )
    prompt = extractor._prompt(_instance(texts=["a post with no cashtag"]))
    for leaked in ("AAPL", "2015", "10-02", "20:00", "consumer_goods", "tweet-0"):
        assert leaked not in prompt
    template = extractor.prompt_template()
    assert all(placeholder in template for placeholder in DOCUMENT_PLACEHOLDERS)


def test_the_prompt_hands_over_the_post_bodies_unaltered() -> None:
    """Redacting the text would change the representation under test."""

    extractor = build_extractor(
        load_config(REAL_CONFIG), cache_store=CacheStore(mode="read")
    )
    prompt = extractor._prompt(_instance())
    assert TWEET_TEXT in prompt


# --------------------------------------------------------- cache identity


def test_the_identity_moves_with_the_text_the_prompt_and_the_schema(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An unversioned edit to the prompt or schema must invalidate a cached reply."""

    extractor = _extractor(CacheStore(tmp_path, mode="readwrite"), FakeStockNetHostedClient())
    baseline = extractor.cache_key(_instance())
    assert extractor.cache_key(_instance(instance_id="stocknet::AAPL::2015-10-05")) == baseline
    assert extractor.cache_key(_instance(texts=["a different post"])) != baseline

    original_prompt = stocknet_llm_json_module.render_stocknet_prompt

    def edited_prompt(**kwargs: Any) -> str:
        return original_prompt(**kwargs) + " Answer carefully."

    monkeypatch.setattr(
        stocknet_llm_json_module, "render_stocknet_prompt", edited_prompt
    )
    assert extractor.cache_key(_instance()) != baseline
    monkeypatch.undo()

    original_schema = stocknet_llm_json_module.stocknet_json_schema
    edited = original_schema()
    edited["properties"]["confidence"]["description"] = "changed"
    monkeypatch.setattr(extractor, "json_schema", edited)
    assert extractor.cache_key(_instance()) != baseline


def test_the_shuffled_control_reads_the_entries_the_real_arm_wrote(
    tmp_path: Path,
) -> None:
    """The identity is the document, so the control needs no second model pass."""

    store = CacheStore(tmp_path, mode="readwrite")
    client = FakeStockNetHostedClient()
    instances = [
        _instance(instance_id="stocknet::AAPL::2015-10-02", texts=["first post"]),
        _instance(instance_id="stocknet::MSFT::2015-10-02", texts=["second post"]),
    ]
    real = _extractor(store, client)
    real.extract_all(instances)
    assert client.extract_calls == 2

    control = build_extractor(
        load_config(SHUFFLED_CONFIG),
        cache_store=CacheStore(tmp_path, mode="read"),
        client=FakeStockNetHostedClient(),
    )
    control.fit(instances)
    records = control.extract_all(instances)
    assert [record.parse_ok for record in records] == [True, True]
