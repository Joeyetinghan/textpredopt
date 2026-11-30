"""Extractors that send a frozen schema (version 1) instead of the task default.

Each class subclasses the task's existing hosted extractor and changes three
things only: the JSON schema it sends and hashes, the parser, and the one
prompt sentence that states the score scale (see ``apply_frozen_scale``).  The
rest of the prompt wording, document framing, decision context, anchor inputs,
cache identity recipe and request path are the existing ones, because the
existing classes read ``self.json_schema`` everywhere.  Their schema version (and so their cache
identity) differs from the unfrozen arms, so cached responses never collide.

Built by ``build_extractor`` when a config's ``schema_version`` is one of
``frozen_schemas_v1.FROZEN_SCHEMA_VERSIONS`` (for example
``inventory_planning_frozen_v1``).
"""

from __future__ import annotations

import re
from typing import Any

from textpredopt.representations.amazon_llm_json import AmazonLLMJsonExtractor
from textpredopt.representations.cyber_llm_json import CyberLLMJsonExtractor
from textpredopt.representations.frozen_schemas_v1 import (
    FrozenSchema,
    load_frozen_schema_for_version,
)
from textpredopt.representations.llm_json import LLMJsonExtractor
from textpredopt.representations.stocknet_llm_json import StockNetLLMJsonExtractor
from textpredopt.representations.timemmd_llm_json import TimeMMDLLMJsonExtractor


#: Legacy scale sentences.  Each frozen prompt must contain exactly one of
#: these (or, for Inventory, the insertion anchor) or rendering fails.
_LEGACY_SIGNED = re.compile(r"Signed scores run -2 to 2 under one orientation: [^.]*\.")
_LEGACY_ORDINAL = "Scores are ordinal: 0 means absent/low, 4 means very strong."
_INVENTORY_ANCHOR = "Return exactly one JSON object and do not include prose."


def frozen_scale_sentence(frozen: FrozenSchema) -> str:
    """Return the scale sentence for one frozen schema, naming only its field types."""

    kinds = {field["type"] for field in frozen.fields}
    parts: list[str] = []
    if "signed_score" in kinds:
        parts.append("signed scores lie between -1 and 1")
    if "bounded_score" in kinds:
        parts.append("bounded scores and confidence lie between 0 and 1")
    else:
        parts.append("confidence lies between 0 and 1")
    if "boolean" in kinds:
        parts.append("yes/no fields are true or false")
    if "categorical" in kinds:
        parts.append("categorical fields take one of their listed levels")
    listed = ", ".join(parts[:-1]) + ", and " + parts[-1]
    return f"Follow each field's description in the schema: {listed}."


#: The instruction portion of every legacy prompt ends where this label starts;
#: the schema text, documents and decision context come after it.
_INSTRUCTION_END = "Prompt version: "


def _swap_in_instructions(instructions: str, frozen: FrozenSchema, sentence: str) -> str:
    signed = len(_LEGACY_SIGNED.findall(instructions))
    ordinal = instructions.count(_LEGACY_ORDINAL)
    kind = frozen.extractor_type
    if kind == "llm_json":
        if signed or ordinal or instructions.count(_INVENTORY_ANCHOR) != 1:
            raise ValueError("Inventory instructions must hold no scale sentence and one anchor")
        return instructions.replace(_INVENTORY_ANCHOR, f"{_INVENTORY_ANCHOR} {sentence}", 1)
    if kind == "cyber_llm_json":
        if ordinal != 1 or signed:
            raise ValueError("CyberPatch instructions must hold exactly one ordinal sentence")
        return instructions.replace(_LEGACY_ORDINAL, sentence, 1)
    if signed != 1 or ordinal:
        raise ValueError(f"{kind} instructions must hold exactly one signed-score sentence")
    return _LEGACY_SIGNED.sub(lambda _m: sentence, instructions, count=1)


def apply_frozen_scale(prompt: str, frozen: FrozenSchema) -> str:
    """Swap the task's legacy scale sentence for the frozen one, in the instructions only.

    Only the text before the first ``"Prompt version: "`` is searched, so the
    schema text and source documents are never read or changed.  Decision
    context is prepended in decision_aware mode, so it is inside the searched
    part; it holds no scale wording, and a stray match there fails closed.  Inventory gets
    the sentence inserted after its one anchor; the other tasks must hold
    exactly one legacy sentence of their own kind.  Anything else raises.
    """

    instructions, label, rest = prompt.partition(_INSTRUCTION_END)
    if not label:
        raise ValueError("prompt has no 'Prompt version:' label")
    sentence = frozen_scale_sentence(frozen)
    return _swap_in_instructions(instructions, frozen, sentence) + label + rest


class _FrozenSchemaParser:
    """Parser and prompt scale shared by the five classes.

    ``frozen_schema`` is set on the instance.  The prompt is the parent's prompt
    with its legacy scale sentence ("-2 to 2" or "0 to 4") replaced by one that
    matches the frozen schema; Inventory had no scale sentence, so one is added.
    ``prompt_template`` gets the same change, so the cache identity moves with it.
    """

    frozen_schema: FrozenSchema

    def parse_output(self, raw_output: Any) -> tuple[dict[str, Any], bool]:
        try:
            return self.frozen_schema.validate(raw_output), True
        except Exception:  # noqa: BLE001 - any malformed reply takes the neutral fallback.
            return self.frozen_schema.template(), False

    def _prompt(self, instance: Any) -> str:
        return apply_frozen_scale(super()._prompt(instance), self.frozen_schema)  # type: ignore[misc]

    def prompt_template(self, *args: Any, **kwargs: Any) -> str:
        return apply_frozen_scale(
            super().prompt_template(*args, **kwargs),  # type: ignore[misc]
            self.frozen_schema,
        )


def _check_version(schema_version: str, expected_type: str) -> FrozenSchema:
    frozen = load_frozen_schema_for_version(schema_version)
    if frozen.extractor_type != expected_type:
        raise ValueError(
            f"schema_version {schema_version!r} belongs to extractor "
            f"{frozen.extractor_type!r}, not {expected_type!r}"
        )
    return frozen


class FrozenInventoryLLMJsonExtractor(_FrozenSchemaParser, LLMJsonExtractor):
    """Inventory Planning (DemandShift) with the frozen inventory_planning schema."""

    def __init__(self, **kwargs: Any) -> None:
        self.frozen_schema = _check_version(kwargs["schema_version"], "llm_json")
        kwargs["json_schema"] = self.frozen_schema.json_schema()
        super().__init__(**kwargs)


class _FrozenFixedSchemaMixin(_FrozenSchemaParser):
    expected_type: str

    def __init__(self, **kwargs: Any) -> None:
        frozen = _check_version(kwargs["schema_version"], self.expected_type)
        super().__init__(**kwargs)  # type: ignore[call-arg]
        self.frozen_schema = frozen
        self.json_schema = frozen.json_schema()


class FrozenTimeMMDLLMJsonExtractor(_FrozenFixedSchemaMixin, TimeMMDLLMJsonExtractor):
    """Fuel Purchase Timing (TimeMMD Energy) with the frozen fuel_purchase_timing schema."""

    expected_type = "timemmd_llm_json"


class FrozenStockNetLLMJsonExtractor(_FrozenFixedSchemaMixin, StockNetLLMJsonExtractor):
    """Stock Portfolio (StockNet) with the frozen stock_portfolio schema."""

    expected_type = "stocknet_llm_json"


class FrozenCyberLLMJsonExtractor(_FrozenFixedSchemaMixin, CyberLLMJsonExtractor):
    """Patch Prioritization (CyberPatch) with the frozen patch_prioritization schema."""

    expected_type = "cyber_llm_json"


class FrozenAmazonLLMJsonExtractor(_FrozenFixedSchemaMixin, AmazonLLMJsonExtractor):
    """Product Assortment (Amazon) with the frozen product_assortment schema."""

    expected_type = "amazon_llm_json"


FROZEN_EXTRACTOR_CLASSES: dict[str, type] = {
    "llm_json": FrozenInventoryLLMJsonExtractor,
    "timemmd_llm_json": FrozenTimeMMDLLMJsonExtractor,
    "stocknet_llm_json": FrozenStockNetLLMJsonExtractor,
    "cyber_llm_json": FrozenCyberLLMJsonExtractor,
    "amazon_llm_json": FrozenAmazonLLMJsonExtractor,
}

__all__ = [
    "FROZEN_EXTRACTOR_CLASSES",
    "FrozenAmazonLLMJsonExtractor",
    "FrozenCyberLLMJsonExtractor",
    "FrozenInventoryLLMJsonExtractor",
    "FrozenStockNetLLMJsonExtractor",
    "FrozenTimeMMDLLMJsonExtractor",
]
