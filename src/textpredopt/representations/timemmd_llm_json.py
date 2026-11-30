"""Hosted JSON extractor for Time-MMD Energy market facts.

The cell this serves asks, for one anchor week and each of nine U.S. retail
gasoline series, whether next week's price rises by more than a week of carry
cost (``1[p_{t+1} - p_t > h]``, with ``h`` proportional to the anchor price).
ACT pre-buys next week's consumption now and pays the carry; WAIT accepts next
week's unknown price. The text visible at the anchor is one or more short facts
from Time-MMD's Energy corpora: an EIA weekly-status sentence quoting the
just-posted national average, or a one-sentence web-search summary of very
uneven relevance. Only the ``fact`` column reaches an instance; ``preds`` is
model-generated forecast text and is excluded upstream.

The schema below is written for that decision and for that text, not carried
over from another cell. Two design rules keep it fillable by a 3B model from a
single sentence. Every signed field runs ``-2..2`` under **one** orientation --
positive is upward pressure on next week's pump price, negative is downward,
zero is "the fact says nothing about it" -- so the model holds one sign
convention rather than five. Everything else is a boolean. No field asks for a
free number, a date, or a quantity the fact would have to supply from outside
knowledge.

Why each field could move the ACT/WAIT decision
-----------------------------------------------

``reported_price_direction`` (-2..2)
    The realized retail fuel-price move the fact reports. Weekly EIA retail
    prices are strongly positively autocorrelated, so a reported move into the
    anchor week is the momentum term most likely to carry across the one-week
    horizon the ACT bet is priced on.
``wholesale_or_crude_direction`` (-2..2)
    The realized crude, wholesale or spot move the fact reports. Spot and crude
    prices pass through to posted pump prices with a lag, so a reported spot
    move leads the target week in a way the retail move itself does not; the
    report corpus quotes the New York Harbor conventional spot price outright.
``expected_price_direction`` (-2..2)
    The direction of any forward-looking expectation the fact states -- an
    outlook, an analyst expectation, "prices are expected to climb". A stated
    expectation about the coming weeks is a direct statement about the quantity
    ACT is betting on.
``supply_pressure`` (-2..2)
    Net supply tightness the fact describes: positive for a disruption
    (refinery outage, hurricane, embargo, production cut, inventory draw),
    negative for ampleness (inventory build, output surge, capacity returning).
    Supply shocks reach posted retail prices inside the one-week horizon, and
    the signed form lets a build push the decision toward WAIT instead of being
    read as "no signal".
``demand_pressure`` (-2..2)
    Net demand pressure: positive for strengthening consumption, negative for
    weakening. Demand moves the pump price in the same direction as supply
    tightness, and this corpus states it in those words ("demand was steady",
    "the average price fell ... due to lockdowns").
``reports_realized_change`` (bool)
    Whether the fact states an observed change rather than only an expectation
    or background. Momentum and forecast should not be weighted alike and the
    two direction fields cannot be told apart on their own; the flag also
    separates the dense weekly report stream from the search stream.
``multi_week_trend`` (bool)
    Whether the fact describes a run or a sustained multi-week movement. A run
    is likelier to persist through the target week than a one-week blip, so it
    says how much weight the direction fields deserve; "for the fourth week in
    a row" is literal report-corpus phrasing.
``policy_or_geopolitical_event`` (bool)
    Whether the fact reports a policy or geopolitical action bearing on fuel
    supply or price -- sanctions, an OPEC decision, a reserve release, a tax or
    standard change, war, an embargo. These are the shocks that break the
    autocorrelation the structured arm already exploits, which is where text
    has anything left to add.
``background_only`` (bool)
    Whether the fact is generic or historical background with no bearing on the
    week at hand. Roughly 94% of the search facts name no date and many
    describe events decades old, so a flag saying so lets the predictor
    discount the whole vector rather than fit it -- which is the failure mode
    the TF-IDF arm already shows on this corpus.
``confidence`` (0..1)
    How well the fields reflect the text. It scales the whole vector down when
    the fact is thin, which most of this corpus is.

Fields considered and rejected
------------------------------

* A transcribed price level or cents-per-gallon change. Report facts name both,
  but the anchor price and its lagged returns are already exact structured
  covariates, so an LLM transcription can only add noise to a number every arm
  already has -- and free floats parse worst of all at 3B.
* A per-series or per-PADD field. One extraction record is broadcast to all
  nine SKU rows of its instance, so a region-specific field cannot be routed to
  the series it describes; nearly every report fact is national and the search
  facts name no region.
* A direct "next week's price rises above carry" field. That asks the extractor
  for the label instead of for text content, collapsing the split the benchmark
  keeps between an untuned extraction prompt and a learned predictor, and a 3B
  model would answer it by copying ``reported_price_direction``.
* A seasonality or driving-season flag. The anchor's calendar features already
  carry month, week of year and a summer-driving-season indicator, so this
  duplicates a covariate the structured arm has for free.
* A sentiment or tone score. Nothing links the tone of a market summary to next
  week's posted price; it would add a fitted dimension with no mechanism.
* A volatility field. The lookback ``price_std`` measures it directly and a
  one-sentence fact almost never states it.

What the prompt does not carry
------------------------------

Document metadata dates stay out of the prompt. A fact's own text may name a
date, and that is the fact's content, but handing the model the declared window
would give a date to the ~94% of search facts that name none, inviting a model
trained past the corpus to answer from a memorized price rather than from the
text. The corpus label (report versus search) is carried, because it is a
provenance fact with no timing content.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from textpredopt.harness.schemas import Instance
from textpredopt.representations.cache import CacheStore, extraction_identity
from textpredopt.representations.hosted import (
    create_hosted_client,
    hosted_request_identity,
)
from textpredopt.representations.interface import CachedHostedExtractor
from textpredopt.representations.decision_context import (
    normalize_prompt_mode,
    optimization_context,
    optimization_context_hash,
)
from textpredopt.representations.prompt_core import (
    task_json_prompt,
    task_json_prompt_template,
)

#: Booleans the model fills. Flags parse far more reliably at 3B than numbers.
BOOL_FIELDS: tuple[str, ...] = (
    "reports_realized_change",
    "multi_week_trend",
    "policy_or_geopolitical_event",
    "background_only",
)

#: Signed ordinals, all oriented so that positive means upward price pressure.
SIGNED_FIELDS: tuple[str, ...] = (
    "reported_price_direction",
    "wholesale_or_crude_direction",
    "expected_price_direction",
    "supply_pressure",
    "demand_pressure",
)

#: Inclusive bounds of every signed ordinal field.
SIGNED_MINIMUM = -2.0
SIGNED_MAXIMUM = 2.0

#: One-line glosses that travel to the model inside the schema text, so an edit
#: to a field's meaning moves the extraction cache key with it.
FIELD_DESCRIPTIONS: dict[str, str] = {
    "reported_price_direction": (
        "Direction and size of the realized retail fuel price move this fact "
        "reports: -2 large fall, -1 fall, 0 none stated, 1 rise, 2 large rise."
    ),
    "wholesale_or_crude_direction": (
        "Same scale for a realized crude, wholesale or spot price move."
    ),
    "expected_price_direction": (
        "Same scale for a forward-looking expectation or forecast the fact "
        "states about prices ahead."
    ),
    "supply_pressure": (
        "Net supply tightness: 2 severe disruption, 1 tightening, 0 not "
        "mentioned, -1 ample, -2 large build or output surge."
    ),
    "demand_pressure": (
        "Net demand pressure: 2 strongly rising demand, 0 not mentioned, "
        "-2 sharply falling demand."
    ),
    "reports_realized_change": (
        "True when the fact states something that already happened, rather "
        "than only an expectation or general background."
    ),
    "multi_week_trend": (
        "True when the fact describes a run or a sustained multi-week move, "
        "such as a price falling for several weeks in a row."
    ),
    "policy_or_geopolitical_event": (
        "True when the fact reports a policy or geopolitical action affecting "
        "fuel supply or price, such as sanctions, an OPEC decision, a reserve "
        "release, a tax change, war or an embargo."
    ),
    "background_only": (
        "True when the fact is generic or historical background with no "
        "bearing on current fuel prices."
    ),
    "confidence": "How well these fields reflect the fact, from 0.0 to 1.0.",
}


def timemmd_energy_json_schema() -> dict[str, Any]:
    """Return the JSON schema this extractor sends and hashes."""

    properties: dict[str, Any] = {
        name: {"type": "boolean", "description": FIELD_DESCRIPTIONS[name]}
        for name in BOOL_FIELDS
    }
    properties.update(
        {
            name: {
                "type": "integer",
                "minimum": int(SIGNED_MINIMUM),
                "maximum": int(SIGNED_MAXIMUM),
                "description": FIELD_DESCRIPTIONS[name],
            }
            for name in SIGNED_FIELDS
        }
    )
    properties["confidence"] = {
        "type": "number",
        "minimum": 0.0,
        "maximum": 1.0,
        "description": FIELD_DESCRIPTIONS["confidence"],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": [*BOOL_FIELDS, *SIGNED_FIELDS, "confidence"],
    }


def timemmd_energy_template() -> dict[str, float]:
    """Return the neutral feature vector used when a reply cannot be parsed."""

    payload: dict[str, float] = {name: 0.0 for name in BOOL_FIELDS}
    payload.update({name: 0.0 for name in SIGNED_FIELDS})
    payload["confidence"] = 0.0
    return payload


def _number(value: Any, *, minimum: float, maximum: float) -> float:
    """Return ``value`` as a float clamped to ``[minimum, maximum]``."""

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Expected numeric value, got {type(value)!r}")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError("Expected finite numeric value")
    return max(minimum, min(maximum, converted))


def validate_timemmd_energy_payload(payload: Mapping[str, Any]) -> dict[str, float]:
    """Validate one model reply and clamp every field into its declared range."""

    if not isinstance(payload, Mapping):
        raise ValueError("Time-MMD Energy payload must be a mapping")
    output = timemmd_energy_template()
    for name in BOOL_FIELDS:
        value = payload.get(name)
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be boolean")
        output[name] = float(value)
    for name in SIGNED_FIELDS:
        output[name] = _number(
            payload.get(name), minimum=SIGNED_MINIMUM, maximum=SIGNED_MAXIMUM
        )
    output["confidence"] = _number(payload.get("confidence"), minimum=0.0, maximum=1.0)
    return output


def render_timemmd_energy_prompt(
    *, document_blocks: Sequence[str], json_schema: dict[str, Any], prompt_version: str
) -> str:
    """Return the extraction prompt wrapped around formatted document blocks.

    Kept at module level so the cache-identity test can edit the wording without
    touching the extractor, exactly as the inventory prompt allows.
    """

    schema_text = json.dumps(json_schema, sort_keys=True)
    documents = "\n\n".join(document_blocks)
    return (
        "You extract decision-useful fuel-price signals from short market facts. "
        "Use only the provided text, not outside knowledge, and never supply a "
        "price, a date or an event the text does not state. "
        "Return exactly one JSON object and do not include prose. "
        "Signed scores run -2 to 2 under one orientation: a positive value is "
        "upward pressure on the retail pump price, a negative value is downward "
        "pressure, and 0 means the fact says nothing about it. "
        f"Prompt version: {prompt_version}. "
        f"Schema: {schema_text}\n\n"
        f"Market facts:\n{documents}"
    )


class TimeMMDLLMJsonExtractor(CachedHostedExtractor):
    """Hosted JSON baseline that extracts fuel-price signals from market facts."""

    representation_kind = "timemmd_semantic_json"

    def __init__(
        self,
        *,
        extractor_id: str,
        schema_version: str,
        provider: str,
        model: str,
        prompt_version: str,
        temperature: float,
        max_retries: int,
        timeout_seconds: int | None,
        request_interval_seconds: float | None,
        retry_base_seconds: float | None,
        retry_max_seconds: float | None,
        cache_store: CacheStore,
        num_predict: int | None = None,
        client: Any | None = None,
        supports_json_schema: bool | None = None,
        response_format: str | None = None,
        allow_schema_fallback: bool = False,
        schema_fallback_max_retries: int = 0,
        api_profile: str | None = None,
        api_settings: Mapping[str, Any] | None = None,
        prompt_mode: str = "prediction_only",
        optimizer_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.extractor_id = extractor_id
        self.schema_version = schema_version
        self.provider = provider
        self.model = model
        self.prompt_version = prompt_version
        self.temperature = temperature
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.request_interval_seconds = request_interval_seconds
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds
        self.num_predict = num_predict
        self.cache_store = cache_store
        self.client = client
        self.supports_json_schema = supports_json_schema
        self.response_format = response_format
        self.api_profile = api_profile
        self.api_settings = None if api_settings is None else dict(api_settings)
        self.allow_schema_fallback = allow_schema_fallback
        self.schema_fallback_max_retries = schema_fallback_max_retries
        self.prompt_mode = normalize_prompt_mode(prompt_mode)
        self._optimizer_config = (
            None if optimizer_config is None else dict(optimizer_config)
        )
        self.json_schema = timemmd_energy_json_schema()

    def _client(self) -> Any:
        if self.client is None:
            self.client = create_hosted_client(
                self.provider,
                max_retries=self.max_retries,
                timeout_seconds=self.timeout_seconds,
                request_interval_seconds=self.request_interval_seconds,
                retry_base_seconds=self.retry_base_seconds,
                retry_max_seconds=self.retry_max_seconds,
                num_predict=self.num_predict,
                supports_json_schema=self.supports_json_schema,
                response_format=self.response_format,
                allow_schema_fallback=self.allow_schema_fallback,
                schema_fallback_max_retries=self.schema_fallback_max_retries,
                api_profile=self.api_profile,
                api_settings=self.api_settings,
            )
        return self.client

    @staticmethod
    def _document_block(source: Any, text: Any) -> str:
        """Return the block one fact occupies inside the prompt.

        The corpus label is carried and the declared window is not: see the
        module docstring on why no date from the metadata reaches the model.
        """

        return f"{source}:\n{text}"

    def _render_prompt(self, document_blocks: Sequence[str]) -> str:
        """Return the prompt wrapped around already-formatted document blocks."""

        return render_timemmd_energy_prompt(
            document_blocks=document_blocks,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
        )

    def _prompt(self, instance: Instance) -> str:
        context = optimization_context(
            "timemmd_energy", instance, self._optimizer_config
        )
        return task_json_prompt(
            task="timemmd_energy",
            instance=instance,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
        )

    def prompt_template(self) -> str:
        """Return the rendered prompt with placeholders in every document slot."""

        context = optimization_context("timemmd_energy", None, self._optimizer_config)
        return task_json_prompt_template(
            task="timemmd_energy",
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
        )

    def cache_identity(self, instance: Instance) -> dict[str, Any]:
        context = optimization_context(
            "timemmd_energy", instance, self._optimizer_config
        )
        return extraction_identity(
            extractor="timemmd_llm_json",
            provider=self.provider,
            model=self.model,
            prompt_version=self.prompt_version,
            prompt_template=self.prompt_template(),
            schema=self.json_schema,
            schema_version=self.schema_version,
            temperature=self.temperature,
            num_predict=self.num_predict,
            documents=[
                {
                    "source": doc.metadata.get("source"),
                    "text": doc.text,
                }
                for doc in instance.text_docs
            ],
            prompt_mode=self.prompt_mode,
            # Both modes carry the same allowlisted anchor inputs.
            optimization_context_hash=optimization_context_hash(context),
            options=hosted_request_identity(
                self.provider,
                api_profile=self.api_profile,
                api_settings=self.api_settings,
                response_format=self.response_format,
            ),
        )

    def call_model(self, instance: Instance) -> Any:
        return self._client().extract_json(
            prompt=self._prompt(instance),
            schema=self.json_schema,
            model=self.model,
            temperature=self.temperature,
        )

    def parse_output(self, raw_output: Any) -> tuple[dict[str, Any], bool]:
        try:
            return validate_timemmd_energy_payload(raw_output), True
        except Exception:  # noqa: BLE001 - any malformed reply takes the neutral fallback.
            return timemmd_energy_template(), False
