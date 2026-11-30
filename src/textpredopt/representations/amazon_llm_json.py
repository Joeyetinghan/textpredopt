"""Hosted JSON extractor for Amazon customer reviews.

The cell this serves asks, for one item and one quarter, how many units of that
item will sell in the coming quarter -- measured by the declared
verified-purchase-review proxy -- so that a category manager can set an order
quantity under a capacity cap and decide whether to keep carrying the item under
a shelf budget. The text visible at the anchor is the item's own customer
reviews from the quarter that just closed, in the order they were posted: short,
concrete, first-person prose about whether the thing worked, whether it fitted,
whether it was worth the money, and whether the buyer will buy it again.

The schema below is written for that decision and that text, and it is written
against a strong structured baseline. The lagged demand counts, the listing age
and the prior-quarter rating aggregates are already exact covariates, so a field
earns its place only if it names something the counts and the star average
cannot: a *reason* the coming quarter will differ from the last one. Every
signed field runs ``-2..2`` under one orientation -- positive is upward pressure
on next quarter's sales, negative is downward, zero is "the reviews say nothing
about it" -- so a small model holds one sign convention rather than five.
Everything else is a boolean. No field asks for a free number, a date, a price
or a quantity the reviews would have to supply from outside knowledge.

Why each field could move the order quantity
--------------------------------------------

``reliability_signal`` (-2..2)
    Whether the reviews report the item working and lasting (positive) or
    failing: defects, breakage, leaks, arriving damaged, dying within weeks
    (negative). This is the ordinal quality-complaint severity the cell needs,
    written under the shared orientation. A run of defect reports precedes
    returns, rating decay and, for a marketplace listing, suppression -- all of
    which cut next quarter's sales, and none of which the lagged counts show
    yet because they describe the quarter that already happened.
``fit_or_compatibility_signal`` (-2..2)
    Whether buyers report the part fitting their appliance (positive) or not
    fitting, being the wrong size, or not being compatible with the model they
    own (negative). This category is dominated by replacement parts and
    accessories, where the single largest cause of a return is a
    compatibility mismatch; the phrase "did not fit my model" is literal
    corpus wording. Kept separate from ``reliability_signal`` because a part
    that works perfectly for the buyers it fits has a different demand
    trajectory from one that breaks.
``value_signal`` (-2..2)
    Whether buyers call the item good value, cheap for what it is, or cheaper
    than the manufacturer's own part (positive), versus overpriced or not worth
    it (negative). Price-per-value language is what moves a shopper between two
    interchangeable parts, and the listed price enters this cell's objective
    rather than its features, so no arm has price information without it.
``repeat_purchase_signal`` (-2..2)
    Whether buyers describe reordering, replacing on a schedule, or buying
    another one (positive), or say they will not buy it again (negative).
    Filters, belts and cartridges are consumables whose demand is a
    reorder process, so stated reorder intent is close to a direct statement
    about the quantity being predicted -- and it is the one thing a review can
    say about the *future* that is not the reviewer speculating about the
    market.
``satisfaction_trend`` (-2..2)
    Whether the reviews later in the quarter are more positive than the earlier
    ones (positive) or less (negative). The documents are rendered oldest
    first, so this is answerable from their order alone. The prior-quarter mean
    rating is already a covariate; its *direction inside the quarter* is not,
    and a listing whose last month went bad is a different bet from one whose
    average merely fell.

``mentions_return_or_refund`` (bool)
    A return, refund, replacement or warranty claim is described. Returns are a
    demand sink that the review count -- which counts the purchase, not its
    reversal -- cannot see at all.
``mentions_alternative_product`` (bool)
    A competing item, another brand, or the manufacturer's original part is
    named as a comparison. A listing buyers are cross-shopping is a listing
    losing or winning share, which is exactly the movement the lagged counts
    miss.
``mentions_gift_or_seasonal_use`` (bool)
    A gift, a holiday, or a season-specific use is described. Quarterly demand
    in this category has a Q4 component, and the anchor's ``quarter_of_year``
    covariate says which quarter it is but not whether *this item* is one
    people buy for that reason.
``mentions_seller_or_delivery_problem`` (bool)
    Shipping damage, the wrong item shipped, late delivery or bad packaging.
    This is fulfilment, not product quality, and it moves sales through a
    different mechanism, so it is not folded into ``reliability_signal``.
``confidence`` (0..1)
    How well the fields reflect the reviews. Many instances carry a single
    two-line review; this scales the whole vector down when the evidence is
    that thin.

Fields considered and rejected
------------------------------

* A transcribed star rating, review count, or average rating. The
  prior-quarter mean rating, the five-star share, the low-star share and four
  quarters of lagged demand counts are already exact structured covariates. An
  LLM transcription of a number every arm already holds can only add noise, and
  it would let the extractor answer from the number instead of from the prose.
  For the same reason the per-review rating is kept out of the rendered
  prompt: it lives in document metadata, which the prompt does not carry.
* A generic sentiment or polarity score. It is a near-duplicate of the mean
  star rating, which the structured arm has for free, so it would mostly
  measure how well a 3B model reproduces a covariate.
* A direct "will sales rise next quarter" field. That asks the extractor for
  the label rather than for text content, and collapses the split this
  benchmark keeps between an untuned extraction prompt and a learned predictor.
* A product-identity, brand or category field. The same item appears at several
  anchors, so an identity field would let the predictor memorise items instead
  of reading text, and the item's category is a metadata attribute from the
  2023 crawl that this cell deliberately keeps out of every model input.
* A price or discount field. Reviews rarely state a price, the listed price is
  an objective parameter here rather than a feature, and a free float is the
  worst-parsing field type at this model size.
* A review-count or text-volume field. The number of prior-quarter reviews is
  the previous quarter's label and is already a covariate under two names.

What the prompt does not carry
------------------------------

No date, no rating, no item title, no price and no category reach the model:
only the review text, oldest first. Dates are withheld for the reason the
Time-MMD cell withholds them -- a dated prompt invites a model trained past the
corpus to answer from recall rather than from the text -- and the rest are
withheld because they are either exact covariates the structured arm already
has or snapshot-dated metadata this cell keeps out of every model input.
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
    "mentions_return_or_refund",
    "mentions_alternative_product",
    "mentions_gift_or_seasonal_use",
    "mentions_seller_or_delivery_problem",
)

#: Signed ordinals, all oriented so that positive means upward demand pressure.
SIGNED_FIELDS: tuple[str, ...] = (
    "reliability_signal",
    "fit_or_compatibility_signal",
    "value_signal",
    "repeat_purchase_signal",
    "satisfaction_trend",
)

#: Inclusive bounds of every signed ordinal field.
SIGNED_MINIMUM = -2.0
SIGNED_MAXIMUM = 2.0

#: One-line glosses that travel to the model inside the schema text, so an edit
#: to a field's meaning moves the extraction cache key with it.
FIELD_DESCRIPTIONS: dict[str, str] = {
    "reliability_signal": (
        "How well the item is reported to work and last: -2 widespread defects "
        "or early failure, -1 some quality problems, 0 not mentioned, 1 works "
        "well, 2 works well and is reported durable."
    ),
    "fit_or_compatibility_signal": (
        "Whether the item is reported to fit or suit what the buyer owns: "
        "-2 repeatedly wrong or incompatible, 0 not mentioned, 2 an exact fit."
    ),
    "value_signal": (
        "Whether the item is called worth its price: -2 overpriced, 0 not "
        "mentioned, 2 clearly good value or cheaper than the original part."
    ),
    "repeat_purchase_signal": (
        "Whether buyers describe buying it again or replacing it on a "
        "schedule: -2 will not buy again, 0 not mentioned, 2 routinely "
        "reorders or bought more than one."
    ),
    "satisfaction_trend": (
        "Whether the later reviews are more positive than the earlier ones, "
        "reading them in the order given: -2 clearly worsening, 0 no trend or "
        "too few reviews, 2 clearly improving."
    ),
    "mentions_return_or_refund": (
        "True when a return, refund, replacement or warranty claim is "
        "described."
    ),
    "mentions_alternative_product": (
        "True when a competing item, another brand, or the manufacturer's own "
        "original part is named as a comparison."
    ),
    "mentions_gift_or_seasonal_use": (
        "True when the item is described as a gift or as being for a holiday "
        "or a specific season."
    ),
    "mentions_seller_or_delivery_problem": (
        "True when shipping damage, a wrong or missing item, late delivery or "
        "bad packaging is described."
    ),
    "confidence": "How well these fields reflect the reviews, from 0.0 to 1.0.",
}


def amazon_reviews_json_schema() -> dict[str, Any]:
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


def amazon_reviews_template() -> dict[str, float]:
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


def validate_amazon_reviews_payload(payload: Mapping[str, Any]) -> dict[str, float]:
    """Validate one model reply and clamp every field into its declared range."""

    if not isinstance(payload, Mapping):
        raise ValueError("Amazon review payload must be a mapping")
    output = amazon_reviews_template()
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


def render_amazon_reviews_prompt(
    *, document_blocks: Sequence[str], json_schema: dict[str, Any], prompt_version: str
) -> str:
    """Return the extraction prompt wrapped around formatted review blocks.

    Kept at module level so the cache-identity test can edit the wording without
    touching the extractor, exactly as the other JSON prompts allow.
    """

    schema_text = json.dumps(json_schema, sort_keys=True)
    documents = "\n\n".join(document_blocks)
    return (
        "You extract decision-useful demand signals from the customer reviews a "
        "retailer sees for one product at the end of a quarter. "
        "Use only the provided reviews, not outside knowledge, and never supply "
        "a fact, a rating or a date the reviews do not state. "
        "Return exactly one JSON object and do not include prose. "
        "Signed scores run -2 to 2 under one orientation: a positive value is "
        "upward pressure on the product's sales next quarter, a negative value "
        "is downward pressure, and 0 means the reviews say nothing about it. "
        "The reviews are given oldest first. "
        f"Prompt version: {prompt_version}. "
        f"Schema: {schema_text}\n\n"
        f"Customer reviews:\n{documents}"
    )


class AmazonLLMJsonExtractor(CachedHostedExtractor):
    """Hosted JSON baseline that extracts demand signals from review text."""

    representation_kind = "amazon_reviews_semantic_json"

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
        self.json_schema = amazon_reviews_json_schema()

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
    def _document_block(position: int, text: Any) -> str:
        """Return the block one review occupies inside the prompt.

        Only the review text is carried, under an ordinal label that makes the
        oldest-first ordering explicit for ``satisfaction_trend``. The rating,
        the helpful-vote count and the review quarter stay in the document
        metadata: see the module docstring on why none of them reaches the
        model.
        """

        return f"Review {position}:\n{text}"

    def _render_prompt(self, document_blocks: Sequence[str]) -> str:
        """Return the prompt wrapped around already-formatted review blocks."""

        return render_amazon_reviews_prompt(
            document_blocks=document_blocks,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
        )

    def _prompt(self, instance: Instance) -> str:
        context = optimization_context(
            "amazon_assortment", instance, self._optimizer_config
        )
        return task_json_prompt(
            task="amazon_assortment",
            instance=instance,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
        )

    def prompt_template(self) -> str:
        """Return the rendered prompt with placeholders in every review slot."""

        context = optimization_context(
            "amazon_assortment", None, self._optimizer_config
        )
        return task_json_prompt_template(
            task="amazon_assortment",
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
        )

    def cache_identity(self, instance: Instance) -> dict[str, Any]:
        context = optimization_context(
            "amazon_assortment", instance, self._optimizer_config
        )
        return extraction_identity(
            extractor="amazon_llm_json",
            provider=self.provider,
            model=self.model,
            prompt_version=self.prompt_version,
            prompt_template=self.prompt_template(),
            schema=self.json_schema,
            schema_version=self.schema_version,
            temperature=self.temperature,
            num_predict=self.num_predict,
            documents=[{"text": doc.text} for doc in instance.text_docs],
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
            return validate_amazon_reviews_payload(raw_output), True
        except Exception:  # noqa: BLE001 - any malformed reply takes the fallback.
            return amazon_reviews_template(), False
