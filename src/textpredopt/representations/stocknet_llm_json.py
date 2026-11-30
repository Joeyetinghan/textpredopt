"""Hosted JSON extractor for the tweets used by the StockNet portfolio cell.

The rebuilt cell asks, for one ticker and one trading day, for text-derived
signals that a pooled predictor uses to estimate the stock's next-day excess
return. Those estimates become the return vector in a continuous, long-only
mean-variance allocation with explicit position limits, risk aversion and
turnover costs. The extractor does not choose a position, emit a weight, or
predict a numeric return itself: those are learned or solved downstream from
the extracted features and the strictly time-ordered training data. The text
visible at that anchor is the tweets that named the ticker's cashtag in the
preceding 24 hours -- at most twenty of them, a median of two, and none longer
than 173 characters. That stream is thin and heavily automated. Across the
corpus's 119,844 tweets, 76.5% carry a link, 49.6% name three or more
different cashtags, 27.7% are retweets and 14.6% pile up three or more
hashtags -- the signature of newsletter bots and cashtag-list spam rather
than of analysis.

The schema below is written for that feature-extraction role and that text. It follows the
two rules the Time-MMD schema established, because they are what makes a
bounded schema fillable by a 3B model. Every signed field runs ``-2..2`` under
**one** orientation -- positive is upward pressure on the next close, negative
is downward, zero is "the tweets say nothing about it" -- so the model holds
one sign convention rather than several. Everything else is a boolean, one
small enum, or a confidence. No field asks for a price, a percentage, a date or
a quantity the tweets would have to supply from outside knowledge.

Why each field could inform the return predictor
-------------------------------------------

``expected_price_direction`` (-2..2)
    The directional pressure the tweets state or imply for the share price.
    It is the field most directly related to the next-day excess-return target,
    but it remains a bounded text feature rather than a numeric return
    forecast.
``news_sentiment`` (-2..2)
    The valence of the company-specific facts the tweets report, as distinct
    from any forecast they attach. The line of work that starts with Tetlock,
    *Giving Content to Investor Sentiment* (Journal of Finance, 2007) and
    continues into firm-level news links the tone of what is written about a
    company to its next-session return. A fact can be bad news while the
    tweet's forecast is bullish, so the two signed fields are not the same
    quantity.
``event_type`` (enum)
    Which of six kinds of news the tweets are about. The categories are the
    ones whose next-day return signature differs most: an earnings release
    moves a stock several percent, an analyst revision produces a smaller
    documented drift, product and legal news are firm-specific and one-sided,
    macro news moves the whole day's cross-section together and so may have
    little effect on a *cross-sectional excess return*, and ``none`` says the
    window carries no news at all, which a two-post window of bot chatter
    often does.
``reports_realized_move`` (bool)
    Whether the tweets describe a price move that already happened rather than
    an expectation. The anchor's own one-, five- and twenty-day returns are
    already exact structured covariates, so text that only restates them adds
    nothing; this flag is what lets the predictor tell restatement from news.
``tweets_disagree`` (bool)
    Whether at least two of the tweets take opposite views. Antweiler and
    Frank, *Is All That Talk Just Noise?* (Journal of Finance, 2004), measured
    disagreement on stock message boards and found it predicts higher
    volatility, so a mean direction carrying disagreement deserves less weight
    than the same mean without it.
``retail_promotion`` (bool)
    Whether the tweets read as promotion, spam or newsletter bait -- cashtag
    lists, "to the moon", a link and a hashtag pile. Much of this corpus is
    exactly that, and a flag saying so lets the predictor discount the vector
    rather than fit it, which is the failure mode a bag of words cannot avoid.
``analyst_action`` (bool)
    Whether the tweets report a broker rating change, initiation or price
    target. These are dated, verifiable events with a documented short-horizon
    drift, and they are frequent in this stream.
``confidence`` (0..1)
    How well the fields reflect the text. It lets the downstream predictor
    discount a vector based on an ambiguous or purely promotional window.

Fields considered and rejected
------------------------------

* A transcribed price, price target or percentage move. The anchor close, the
  1-, 5- and 20-day returns, the 20-day realized volatility and the volume
  z-score are already exact covariates every arm gets for free, so an LLM
  transcription can only add noise -- and free floats parse worst at 3B.
* A "will this stock rise tomorrow" or numeric excess-return field. That asks
  the extractor for the label instead of for text content, collapsing the split
  this benchmark keeps between an untuned extraction prompt and a learned
  predictor. It is a worse idea here than anywhere else in this repository,
  because the corpus period falls inside the pretraining window of every model
  the benchmark serves: a model asked for the answer could recall it.
* A ticker, company or sector field. The ticker and its sector are structured
  covariates taken from the source's own table, and asking the model to name
  the company would invite it to answer about the company from memory rather
  than about the text.
* A date or time-of-day field. Nothing in the prompt carries a date, for the
  reason in the next section, and a field asking for one would undo that.
* An author-influence or follower-count field. The instance carries no author
  metadata at all -- the adapter keeps only the tweet id, timestamp and body --
  so the model would have to invent it.
* A volatility or volume field. Both are exact structured covariates.
* A tweet-count or intensity field. ``context.num_text_docs`` already carries
  it exactly.

What the prompt does not carry, and what it cannot avoid carrying
-----------------------------------------------------------------

The prompt scaffolding names no ticker, no company, no date, no anchor and no
price. Every instance is presented as an unlabelled block of posts. This
matters more here than in any other cell in this repository: the corpus runs
from 2014 to 2016 and every extractor the benchmark serves was pretrained well
past it, so a prompt that said "Apple, 24 August 2015" would invite an answer
from a memorized price rather than from the text.

What the prompt cannot avoid is the text itself. Tweets in this corpus name
their cashtag by construction -- that is how the corpus was collected, and
99.8% of its bodies contain their own ticker's cashtag -- and some also quote a
price or a date. Redacting them would not be a neutral
cleanup: it would change the representation under test, and the surface arms
this one is compared against read the same unredacted text. So the exposure is
bounded to what the tweet bodies themselves say, and it is declared rather than
removed. The cell's datasheet states it under "Pretraining exposure" and
``conformance.json`` records it under ``pretraining_leakage``.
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
from textpredopt.representations.stocknet_public_view import (
    assert_stocknet_public_text_safe,
    stocknet_profile_cache_options,
    stocknet_public_view_profile,
)

#: Booleans the model fills. Flags parse far more reliably at 3B than numbers.
BOOL_FIELDS: tuple[str, ...] = (
    "reports_realized_move",
    "tweets_disagree",
    "retail_promotion",
    "analyst_action",
)

#: Signed ordinals, both oriented so that positive means upward price pressure.
SIGNED_FIELDS: tuple[str, ...] = (
    "expected_price_direction",
    "news_sentiment",
)

#: Inclusive bounds of every signed ordinal field.
SIGNED_MINIMUM = -2.0
SIGNED_MAXIMUM = 2.0

#: The one categorical field, and the value an unparseable reply falls back to.
EVENT_TYPES: tuple[str, ...] = (
    "none",
    "earnings",
    "analyst",
    "product",
    "legal_regulatory",
    "macro",
)
DEFAULT_EVENT_TYPE = "none"

#: One-line glosses that travel to the model inside the schema text, so an edit
#: to a field's meaning moves the extraction cache key with it.
FIELD_DESCRIPTIONS: dict[str, str] = {
    "expected_price_direction": (
        "Where these posts say or imply the share price goes next: -2 sharply "
        "lower, -1 lower, 0 nothing stated, 1 higher, 2 sharply higher."
    ),
    "news_sentiment": (
        "Valence of the company facts the posts report, on the same scale, "
        "ignoring any forecast attached to them."
    ),
    "event_type": (
        "The kind of news these posts are about: none, earnings, analyst "
        "(rating change, initiation or price target), product, "
        "legal_regulatory, or macro (news about markets or the economy rather "
        "than this company)."
    ),
    "reports_realized_move": (
        "True when the posts describe a share price move that already "
        "happened, rather than only an expectation or general commentary."
    ),
    "tweets_disagree": (
        "True when at least two posts take opposite views of the company or "
        "its price."
    ),
    "retail_promotion": (
        "True when the posts read as promotion, spam or newsletter bait: lists "
        "of unrelated tickers, hype phrasing, or a link and a pile of hashtags."
    ),
    "analyst_action": (
        "True when the posts report a broker rating change, an initiation of "
        "coverage or a price target."
    ),
    "confidence": "How well these fields reflect the posts, from 0.0 to 1.0.",
}


def stocknet_json_schema() -> dict[str, Any]:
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
    properties["event_type"] = {
        "type": "string",
        "enum": list(EVENT_TYPES),
        "description": FIELD_DESCRIPTIONS["event_type"],
    }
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
        "required": [*BOOL_FIELDS, *SIGNED_FIELDS, "event_type", "confidence"],
    }


def stocknet_template() -> dict[str, Any]:
    """Return the neutral feature vector used when a reply cannot be parsed."""

    payload: dict[str, Any] = {name: 0.0 for name in BOOL_FIELDS}
    payload.update({name: 0.0 for name in SIGNED_FIELDS})
    payload["event_type"] = DEFAULT_EVENT_TYPE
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


def validate_stocknet_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one model reply and clamp every field into its declared range.

    Out-of-range ordinals are clamped rather than rejected, because a 3B model
    that answers ``3`` on a ``-2..2`` scale has still expressed a direction.
    A non-boolean flag, a non-numeric ordinal or an unlisted ``event_type`` is
    rejected, and the caller falls back to the neutral template.
    """

    if not isinstance(payload, Mapping):
        raise ValueError("StockNet payload must be a mapping")
    output = stocknet_template()
    for name in BOOL_FIELDS:
        value = payload.get(name)
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be boolean")
        output[name] = float(value)
    for name in SIGNED_FIELDS:
        output[name] = _number(
            payload.get(name), minimum=SIGNED_MINIMUM, maximum=SIGNED_MAXIMUM
        )
    event_type = payload.get("event_type")
    if not isinstance(event_type, str) or event_type not in EVENT_TYPES:
        raise ValueError(f"event_type must be one of {EVENT_TYPES}")
    output["event_type"] = event_type
    output["confidence"] = _number(payload.get("confidence"), minimum=0.0, maximum=1.0)
    return output


def render_stocknet_prompt(
    *, document_blocks: Sequence[str], json_schema: dict[str, Any], prompt_version: str
) -> str:
    """Return the extraction prompt wrapped around formatted post blocks.

    Kept at module level so the cache-identity test can edit the wording
    without touching the extractor, exactly as the other JSON prompts allow.
    """

    schema_text = json.dumps(json_schema, sort_keys=True)
    documents = "\n\n".join(document_blocks)
    return (
        "You read short social-media posts about one publicly traded company "
        "and summarize directional pressure and company facts that may inform "
        "a predictor of the stock's next-day excess return. "
        "Use only the provided posts, not outside knowledge, and never supply "
        "a price, a date, a company or an event the posts do not state. "
        "Return exactly one JSON object and do not include prose. "
        "Signed scores run -2 to 2 under one orientation: a positive value is "
        "upward pressure on the share price, a negative value is downward "
        "pressure, and 0 means the posts say nothing about it. "
        f"Prompt version: {prompt_version}. "
        f"Schema: {schema_text}\n\n"
        f"Posts:\n{documents}"
    )


class StockNetLLMJsonExtractor(CachedHostedExtractor):
    """Hosted JSON baseline that extracts return-prediction features from tweets."""

    representation_kind = "stocknet_semantic_json"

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
        self.json_schema = stocknet_json_schema()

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
    def _document_block(text: Any) -> str:
        """Return the block one post occupies inside the prompt.

        Only the body travels. The tweet id, its timestamp, the ticker and the
        anchor all stay in the instance metadata: see the module docstring on
        why no identifier and no date reaches the model.
        """

        return f"- {text}"

    def _render_prompt(self, document_blocks: Sequence[str]) -> str:
        """Return the prompt wrapped around already-formatted post blocks."""

        return render_stocknet_prompt(
            document_blocks=document_blocks,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
        )

    def _prompt(self, instance: Instance) -> str:
        profile = stocknet_public_view_profile(instance)
        assert_stocknet_public_text_safe(instance.text_docs, profile=profile)
        context = optimization_context(
            "stocknet_portfolio", instance, self._optimizer_config
        )
        prompt = task_json_prompt(
            task="stocknet_portfolio",
            instance=instance,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
        )
        # Recheck the actual request after adding decision context so a future
        # renderer or context edit cannot reintroduce an absolute date or raw
        # identifier into this opt-in public-text panel.
        assert_stocknet_public_text_safe(prompt, profile=profile)
        return prompt

    def prompt_template(self) -> str:
        """Return the rendered prompt with placeholders in every post slot."""

        context = optimization_context(
            "stocknet_portfolio", None, self._optimizer_config
        )
        return task_json_prompt_template(
            task="stocknet_portfolio",
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
        )

    def cache_identity(self, instance: Instance) -> dict[str, Any]:
        context = optimization_context(
            "stocknet_portfolio", instance, self._optimizer_config
        )
        return extraction_identity(
            extractor="stocknet_llm_json",
            provider=self.provider,
            model=self.model,
            prompt_version=self.prompt_version,
            prompt_template=self.prompt_template(),
            schema=self.json_schema,
            schema_version=self.schema_version,
            temperature=self.temperature,
            num_predict=self.num_predict,
            documents=[doc.text for doc in instance.text_docs],
            prompt_mode=self.prompt_mode,
            # Both modes carry the same allowlisted anchor inputs.
            optimization_context_hash=optimization_context_hash(context),
            options={
                **hosted_request_identity(
                    self.provider,
                    api_profile=self.api_profile,
                    api_settings=self.api_settings,
                    response_format=self.response_format,
                ),
                **stocknet_profile_cache_options(instance),
            },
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
            return validate_stocknet_payload(raw_output), True
        except Exception:  # noqa: BLE001 - any malformed reply takes the neutral fallback.
            return stocknet_template(), False
