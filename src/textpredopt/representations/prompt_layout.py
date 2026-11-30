"""Sectioned prompt layout (``prompt_layout_v1``).

An opt-in revision of the extraction and direct prompts.  A prompt version that
carries the ``+prompt_layout_v1`` suffix renders as titled sections that a
person or an agent can read: task, rules, decision context, cost parameters,
output fields and tagged documents.  The information content is the same as the
default prompt: the same instruction sentences, the same registered setting
text, the same anchor-visible numbers (printed with ``repr``, so nothing is
rounded), the same documents in the same order, and the same output schema.

Two points differ from the default prompt on purpose:

* The raw JSON schema is not printed.  The field list is derived from the exact
  schema object the decoder receives, and the decoder enforces that schema
  (Ollama ``format``, OpenAI ``text.format``).  Transports that do not carry the
  schema outside the prompt (the local CLIs) pass ``decoder_schema=False`` and
  receive the raw schema in an ``## Output schema`` section instead.
* Documents are wrapped in ``<document>`` tags.  Inside a document, ``<`` is
  written ``&lt;`` only where it would start a ``document`` or ``documents``
  tag (opening or closing, any case; the ``<<document-1>>`` placeholders of the
  cache-identity template are not tags), so a document cannot close its own tag.
  Other text, including ``<TICKER:...>`` placeholders, is kept verbatim.

Nothing here changes a prompt that lacks the suffix.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from textpredopt.representations.decision_context import (
    canonical_constraints,
    canonical_objective,
    canonical_optimization_form,
    display_anchor_inputs,
)
from textpredopt.representations.prompt_templates import (
    get_registered_prompt_setting,
)

#: Placeholders used by the template renderings that feed cache identities.
DIRECT_INPUT_PLACEHOLDERS: dict[str, str] = {
    "context": "<<DIRECT_ANCHOR_CONTEXT>>",
    "items": "<<DIRECT_ITEMS>>",
    "documents": "<<DIRECT_DOCUMENTS>>",
    "demonstrations": "<<TRAINING_DEMONSTRATIONS>>",
    "anchor_inputs": "<<ANCHOR_INPUTS>>",
}

DECODER_LINE = "(The decoder also enforces the JSON schema for these fields.)"
INPUT_ONLY_SENTENCE = "Use these inputs only as numeric/context covariates."
CONTEXT_SENTENCE = (
    "The features you return feed a forecaster whose output goes into this "
    "decision. Use the context only to judge which signals matter."
)

_SIGNED_SCORES = (
    "Signed scores run -2 to 2 under one orientation: a positive value is "
    "upward pressure on {what}, a negative value is downward pressure, and 0 "
    "means {source} nothing about it."
)


@dataclass(frozen=True)
class ExtractionText:
    """Per-task wording, copied from the task's own legacy renderer."""

    instruction: str
    orientation: str | None
    document_type: str
    documents_note: str | None
    items_noun: str
    parameters_title: str


# The Task and orientation sentences below are the legacy sentences with only
# the parts the Rules section now states removed ("use only the provided text,
# not outside knowledge", "return exactly one JSON object and do not include
# prose").  tests/test_prompt_layout_v1.py checks that each sentence still
# occurs verbatim in the legacy prompt.
EXTRACTION_TEXT: dict[str, ExtractionText] = {
    "demandshift_inventory": ExtractionText(
        instruction="You extract decision-useful demand signals from a market brief.",
        orientation=None,
        document_type="market_brief",
        documents_note=None,
        items_noun="product",
        parameters_title="Cost parameters",
    ),
    "timemmd_energy": ExtractionText(
        instruction=(
            "You extract decision-useful fuel-price signals from short market "
            "facts. Never supply a price, a date or an event the text does not "
            "state."
        ),
        orientation=_SIGNED_SCORES.format(
            what="the retail pump price", source="the fact says"
        ),
        document_type="market_fact",
        documents_note=None,
        items_noun="price series",
        parameters_title="Cost parameters",
    ),
    "amazon_assortment": ExtractionText(
        instruction=(
            "You extract decision-useful demand signals from the customer "
            "reviews a retailer sees for one product at the end of a quarter. "
            "Never supply a fact, a rating or a date the reviews do not state."
        ),
        orientation=_SIGNED_SCORES.format(
            what="the product's sales next quarter", source="the reviews say"
        ),
        document_type="review",
        documents_note="The reviews are given oldest first.",
        items_noun="product",
        parameters_title="Decision parameters",
    ),
    "cyberpatch": ExtractionText(
        instruction=(
            "You extract decision-useful vulnerability prioritization signals "
            "from CVE text."
        ),
        orientation="Scores are ordinal: 0 means absent/low, 4 means very strong.",
        document_type="",  # taken from each document
        documents_note=None,
        items_noun="vulnerability",
        parameters_title="Cost parameters",
    ),
    "stocknet_portfolio": ExtractionText(
        instruction=(
            "You read short social-media posts about one publicly traded "
            "company and summarize directional pressure and company facts that "
            "may inform a predictor of the stock's next-day excess return. "
            "Never supply a price, a date, a company or an event the posts do "
            "not state."
        ),
        orientation=_SIGNED_SCORES.format(
            what="the share price", source="the posts say"
        ),
        document_type="post",
        documents_note=None,
        items_noun="asset",
        parameters_title="Decision parameters",
    ),
}

# One plain sentence for each registered optimization form.
FORM_GLOSS: dict[str, str] = {
    "newsvendor_capacitated": "choose an order quantity for each item under a shared capacity",
    "threshold_act_wait": "pre-buy fuel now or wait, for each item",
    "mnl_assortment": "choose which products to offer, up to a size limit",
    "budget_knapsack": "choose which vulnerabilities to patch within a shared budget",
    "mean_variance_portfolio": "choose portfolio weights that trade expected return against risk and turnover",
}


@dataclass(frozen=True)
class LayoutDocument:
    """One document as shown to the model.  ``source`` is omitted when ``None``."""

    doc_type: str
    text: str
    source: str | None = None


# --------------------------------------------------------------------------
# value formatting

_DOC_TAG = re.compile(r"<(?=/?documents?(?:[\s>/]|$))", re.IGNORECASE)


def escape_document_text(text: str) -> str:
    """Prevent a document from opening or closing a ``<document>`` tag."""

    return _DOC_TAG.sub("&lt;", text)


def _escape_attribute(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _compact_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _cell(value: Any) -> str:
    """One scalar for a table cell or bullet; numbers use ``repr``."""

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if value is None:
        return "null"
    if isinstance(value, str):
        return value
    return _compact_json(value)


def _table_cell(value: Any) -> str:
    return _cell(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def _is_flat_record_list(value: Any) -> bool:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) > 0
        and all(
            isinstance(row, Mapping) and all(_is_scalar(cell) for cell in row.values())
            for row in value
        )
    )


def markdown_table(
    rows: Sequence[Mapping[str, Any]],
    *,
    first_columns: Sequence[str] = (),
    index_column: str | None = "item",
) -> str:
    """Render flat records as a markdown table, one row per record, in order."""

    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(str(key))
    head = [key for key in first_columns if key in keys]
    tail = sorted(key for key in keys if key not in head)
    columns = head + tail
    header = ([index_column] if index_column else []) + columns
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for position, row in enumerate(rows, 1):
        cells = ([str(position)] if index_column else []) + [
            _table_cell(row[column]) if column in row else "" for column in columns
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _indented_json(value: Any, indent: str = "  ") -> str:
    """Indented JSON; flat lists of numbers and matrix rows stay on one line."""

    def render(node: Any, level: int) -> str:
        pad = indent * level
        inner = indent * (level + 1)
        if isinstance(node, Mapping):
            if not node:
                return "{}"
            parts = [
                f"{inner}{json.dumps(str(key), ensure_ascii=False)}: {render(item, level + 1)}"
                for key, item in sorted(node.items(), key=lambda pair: str(pair[0]))
            ]
            return "{\n" + ",\n".join(parts) + f"\n{pad}}}"
        if isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
            if all(_is_scalar(item) for item in node):
                return _compact_json(list(node))
            parts = [f"{inner}{render(item, level + 1)}" for item in node]
            return "[\n" + ",\n".join(parts) + f"\n{pad}]"
        return _compact_json(node)

    return render(value, 0)


def _anchor_input_blocks(inputs: Any, *, label_tables: bool = True) -> list[str]:
    """Render anchor-visible inputs; the numbers keep their exact ``repr``."""

    if not isinstance(inputs, Mapping):
        return [_indented_json(inputs)] if inputs not in (None, {}, []) else []
    scalars = [
        f"- {key}: {_cell(value)}"
        for key, value in sorted(inputs.items())
        if _is_scalar(value)
    ]
    blocks: list[str] = ["\n".join(scalars)] if scalars else []
    for key, value in sorted(inputs.items()):
        if _is_scalar(value):
            continue
        if _is_flat_record_list(value):
            table = markdown_table(value)
            blocks.append(table if key == "sku_params" or not label_tables else f"{key}:\n{table}")
        else:
            blocks.append(f"{key}:\n{_indented_json(value)}")
    return blocks


# --------------------------------------------------------------------------
# schema to field list

_RENDERED_KEYS = frozenset(
    {
        "$schema", "title", "type", "description", "properties", "required",
        "items", "enum", "minimum", "maximum", "minLength", "maxLength",
        "minItems", "maxItems", "additionalProperties",
    }
)


def _number_text(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return repr(value)


def _range_text(node: Mapping[str, Any]) -> str | None:
    low, high = node.get("minimum"), node.get("maximum")
    if low is not None and high is not None:
        return f"{_number_text(low)} to {_number_text(high)}"
    if low is not None:
        return f">= {_number_text(low)}"
    if high is not None:
        return f"<= {_number_text(high)}"
    return None


def _plural(count: Any, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _type_text(node: Mapping[str, Any]) -> str:
    kind = node.get("type", "value")
    if isinstance(kind, list):
        kind = " or ".join(str(item) for item in kind)
    if kind == "array":
        items = node.get("items")
        inner = items.get("type") if isinstance(items, Mapping) else None
        kind = "array of objects" if inner == "object" else (
            f"array of {inner}" if inner else "array"
        )
    parts = [str(kind)]
    rng = _range_text(node)
    if rng:
        parts.append(rng)
    if "enum" in node:
        parts.append("one of: " + ", ".join(_cell(item) for item in node["enum"]))
    if "minLength" in node:
        parts.append(f"min length {node['minLength']}")
    if "maxLength" in node:
        parts.append(f"max length {node['maxLength']}")
    if "minItems" in node:
        parts.append(f"at least {_plural(node['minItems'], 'item')}")
    if "maxItems" in node:
        parts.append(f"at most {_plural(node['maxItems'], 'item')}")
    for key in sorted(node):
        if key not in _RENDERED_KEYS and not key.startswith("x-"):
            parts.append(f"{key}: {_compact_json(node[key])}")
    return ", ".join(parts)


def _child_order(node: Mapping[str, Any]) -> list[str]:
    properties = node.get("properties", {})
    required = [name for name in node.get("required", []) if name in properties]
    return required + [name for name in properties if name not in required]


def _field_lines(node: Mapping[str, Any], depth: int = 0) -> list[str]:
    """Bullets for the properties of ``node`` in ``required`` order."""

    lines: list[str] = []
    pad = "  " * depth
    properties = node.get("properties", {})
    for name in _child_order(node):
        spec = properties[name]
        description = spec.get("description")
        head = f"{pad}- {name} ({_type_text(spec)})"
        lines.append(f"{head}: {description}" if description else head)
        nested = spec
        if spec.get("type") == "array" and isinstance(spec.get("items"), Mapping):
            nested = spec["items"]
        if nested.get("properties"):
            lines.extend(_field_lines(nested, depth + 1))
    return lines


def output_field_lines(schema: Mapping[str, Any]) -> list[str]:
    """One bullet per schema field (nested fields indented), then annotations."""

    lines = _field_lines(schema)
    notes = [f"{key}={_cell(schema[key])}" for key in sorted(schema) if key.startswith("x-")]
    if notes:
        lines.append("")
        lines.append("Schema annotations: " + ", ".join(notes) + ".")
    return lines


def _output_fields_section(
    schema: Mapping[str, Any],
    *,
    lead: Sequence[str] = (),
    trail: Sequence[str] = (),
    decoder_schema: bool,
) -> str:
    body = [*lead, *output_field_lines(schema), *trail]
    if decoder_schema:
        body.extend(["", DECODER_LINE])
        return "## Output fields\n" + "\n".join(body)
    raw = json.dumps(schema, sort_keys=True)
    section = "## Output fields\n" + "\n".join(body)
    return section + f"\n\n## Output schema\nReturn one JSON object that matches this JSON schema.\n{raw}"


# --------------------------------------------------------------------------
# shared pieces

def _setting_bullet(prompt_version: str | None, setting_id: str | None = None) -> str | None:
    setting = get_registered_prompt_setting(setting_id or prompt_version)
    return None if setting is None else f"- {setting.instruction}"


def _mode_name(mode: str) -> str:
    return "decision-aware" if mode == "decision_aware" else "prediction-only"


def _version_line(prompt_version: str, mode: str) -> str:
    return f"Prompt version: {prompt_version}. Mode: {_mode_name(mode)}."


def _decision_context_lines(
    task: str, context: Mapping[str, Any] | None = None
) -> list[str]:
    context = context or {}
    form = str(context.get("optimization_form") or canonical_optimization_form(task))
    objective = str(context.get("objective") or canonical_objective(task))
    constraints = [str(c) for c in (context.get("constraints") or canonical_constraints(task))]
    gloss = FORM_GLOSS.get(form)
    problem = f"{form} ({gloss})" if gloss else form
    return [
        f"- Problem: {problem}",
        f"- Objective: {objective}",
        "- Constraints: " + "; ".join(constraints),
    ]


def _parameters_section(
    title: str,
    noun: str,
    context: Mapping[str, Any],
    *,
    prompt_version: str,
    sentence: str = INPUT_ONLY_SENTENCE,
) -> str:
    inputs = display_anchor_inputs(context, prompt_version=prompt_version)
    blocks = _anchor_input_blocks(inputs)
    has_table = isinstance(inputs, Mapping) and any(
        _is_flat_record_list(value) for value in inputs.values()
    )
    suffix = f", one row per {noun}" if has_table else ""
    body = "\n\n".join(blocks) if blocks else "(none provided)"
    return f"## {title} (known at decision time{suffix})\n{sentence}\n{body}"


def _documents_block(documents: Sequence[LayoutDocument]) -> str:
    lines = ["<documents>"]
    for position, document in enumerate(documents, 1):
        attributes = f' index="{position}"'
        if document.source is not None:
            attributes += f' source="{_escape_attribute(str(document.source))}"'
        attributes += f' type="{_escape_attribute(str(document.doc_type))}"'
        lines.append(f"<document{attributes}>")
        lines.append(escape_document_text(document.text))
        lines.append("</document>")
    lines.append("</documents>")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# extraction

def render_extraction_layout(
    *,
    task: str,
    documents: Sequence[LayoutDocument],
    json_schema: Mapping[str, Any],
    prompt_version: str,
    mode: str,
    context: Mapping[str, Any],
    decoder_schema: bool = True,
) -> str:
    """Render the ``prompt_layout_v1`` extraction prompt for one task."""

    text = EXTRACTION_TEXT[task]
    rules = ["- Use only the documents and numbers in this prompt."]
    setting = _setting_bullet(prompt_version)
    if setting:
        rules.append(setting)
    rules.append(
        "- Return exactly one JSON object that matches the output schema, with no other text."
    )
    rules.append(
        "- Do not return a decision, an action, a probability or a numeric forecast."
    )
    sections = [f"# Task\n{text.instruction}", "## Rules\n" + "\n".join(rules)]
    if mode == "decision_aware":
        sections.append(
            "## Decision context\n"
            + CONTEXT_SENTENCE
            + "\n"
            + "\n".join(_decision_context_lines(task, context))
        )
    sections.append(
        _parameters_section(
            text.parameters_title,
            text.items_noun,
            context,
            prompt_version=prompt_version,
        )
    )
    sections.append(
        _output_fields_section(
            json_schema,
            lead=[text.orientation] if text.orientation else [],
            decoder_schema=decoder_schema,
        )
    )
    documents_head = "## Documents"
    if text.documents_note:
        documents_head += "\n" + text.documents_note
    sections.append(documents_head + "\n" + _documents_block(documents))
    sections.append(_version_line(prompt_version, mode))
    return "\n\n".join(sections)


# --------------------------------------------------------------------------
# direct

def _context_bullets(context: Any) -> str:
    if isinstance(context, Mapping):
        return "\n".join(
            f"- {key}: {_table_cell(value) if not _is_scalar(value) else _cell(value)}"
            for key, value in sorted(context.items())
        )
    return _indented_json(context)


def _direct_documents(documents: Any) -> str:
    rows: list[LayoutDocument] = []
    extra: list[str] = []
    for document in documents:
        if not isinstance(document, Mapping):
            raise ValueError("direct documents must be mappings")
        unknown = sorted(set(document) - {"doc_type", "text"})
        if unknown:
            extra.extend(unknown)
        rows.append(LayoutDocument(doc_type=str(document.get("doc_type", "")), text=str(document.get("text", ""))))
    if extra:
        raise ValueError(f"direct document fields not covered by the layout: {sorted(set(extra))}")
    return _documents_block(rows)


def render_direct_layout(
    *,
    task: str,
    schema: Mapping[str, Any],
    prompt_version: str,
    prompt_mode: str,
    prompt_setting_id: str | None,
    input_payload: Mapping[str, Any] | None,
    anchor_context: Mapping[str, Any],
    demonstrations: Sequence[Mapping[str, Any]] | None,
    output_contract: str,
    probability_event: str | None,
    target_noun: str,
    decoder_schema: bool = True,
) -> str:
    """Render the ``prompt_layout_v1`` direct prompt.

    ``input_payload`` and ``demonstrations`` are ``None`` when rendering the
    placeholder template used for cache identities.  ``anchor_context`` is the
    (display-renamed) decision payload of the decision-aware mode, or the
    anchor-input holder of the prediction-only mode; both carry
    ``anchor_inputs``.
    """

    template = input_payload is None
    placeholders = DIRECT_INPUT_PLACEHOLDERS
    target = (
        f"Predict the conditional probability that {probability_event} (P(Y=1))."
        if probability_event
        else "Predict target quantiles (q10, q50, q90) for each target."
    )
    sections = [
        "# Task\n"
        f"You are the direct target forecaster for task {task}. Predict every "
        "eligible target directly from the anchor-valid documents and "
        f"structured context. {target}"
    ]
    rules: list[str] = []
    setting = _setting_bullet(prompt_version, prompt_setting_id)
    if setting:
        rules.append(setting)
    rules.extend(
        [
            "- Do not use outside knowledge.",
            "- Do not extract semantic labels and do not explain your reasoning.",
            "- Return exactly one JSON object that matches the output schema, with no other text.",
            "- The input contains no target outcomes. Training demonstrations, when "
            "present, are the only permitted labelled history and come from the "
            "training split.",
        ]
    )
    sections.append("## Rules\n" + "\n".join(rules))
    sections.append(
        _output_fields_section(
            schema,
            trail=[output_contract.strip()] if output_contract.strip() else [],
            decoder_schema=decoder_schema,
        )
    )
    if template:
        sections.append(f"## Decision-time context\n{placeholders['context']}")
        sections.append(f"## Items\n{placeholders['items']}")
    else:
        payload = dict(input_payload or {})
        context_key = next(
            (key for key in ("anchor_context", "anchor_context_features") if key in payload),
            None,
        )
        if context_key is not None:
            sections.append(
                "## Decision-time context\n" + _context_bullets(payload[context_key])
            )
        targets = payload.get("targets")
        if targets is not None:
            if not _is_flat_record_list(targets):
                raise ValueError("direct targets must be a non-empty list of flat records")
            id_columns = [c for c in ("sku_id", "target_ordinal") if c in targets[0]]
            sections.append(
                "## Items\n"
                + markdown_table(targets, first_columns=id_columns, index_column=None)
            )
        known = {context_key, "targets", "documents"}
        for key in sorted(set(payload) - known):
            sections.append(f"## {key}\n{_indented_json(payload[key])}")
    if prompt_mode == "decision_aware":
        sections.append(
            "## Decision context\n"
            "The decision-aware mode supplies the static downstream objective and "
            f"anchor-time constraints. Use them only to calibrate the {target_noun}. "
            "Never output objective values or decisions.\n"
            + "\n".join(_decision_context_lines(task, anchor_context))
        )
    if template:
        sections.append(
            "## Cost parameters (known at decision time)\n"
            f"{INPUT_ONLY_SENTENCE}\n{placeholders['anchor_inputs']}"
        )
        sections.append(f"## Documents\n{placeholders['documents']}")
        sections.append(f"## Training demonstrations\n{placeholders['demonstrations']}")
    else:
        inputs = anchor_context.get("anchor_inputs", {})
        blocks = _anchor_input_blocks(inputs)
        sections.append(
            "## Cost parameters (known at decision time)\n"
            f"{INPUT_ONLY_SENTENCE}\n"
            + ("\n\n".join(blocks) if blocks else "(none provided)")
        )
        documents = (input_payload or {}).get("documents")
        if documents is not None:
            sections.append("## Documents\n" + _direct_documents(documents))
        if demonstrations:
            sections.append(
                "## Training demonstrations\n"
                + "\n".join(
                    f"{position}. {_compact_json(demo)}"
                    for position, demo in enumerate(demonstrations, 1)
                )
            )
    sections.append(_version_line(prompt_version, prompt_mode))
    return "\n\n".join(sections)


__all__ = [
    "DECODER_LINE",
    "EXTRACTION_TEXT",
    "ExtractionText",
    "FORM_GLOSS",
    "LayoutDocument",
    "escape_document_text",
    "markdown_table",
    "output_field_lines",
    "render_direct_layout",
    "render_extraction_layout",
]
