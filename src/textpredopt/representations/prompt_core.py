"""Shared, intentionally untuned prompt construction for JSON extractors.

Both the hosted and command-line extractors call :func:`inventory_json_prompt`,
which preserves the benchmark's single extraction prompt verbatim.  Predictor
selection may tune predictor settings on validation data; extraction prompts
remain fixed.

:func:`inventory_json_prompt_template` renders that same prompt with fixed
stand-ins in place of the documents.  The extraction cache hashes the rendering,
so an edit to the wording or to the schema text moves every cache key even when
``prompt_version`` stays where it is.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from textpredopt.harness.schemas import Instance
from textpredopt.representations.decision_context import (
    PROMPT_MODES,
    normalize_prompt_mode,
    optimization_context,
    render_anchor_inputs,
    render_optimization_context,
)
from textpredopt.representations.prompt_templates import (
    prompt_fix_v2_enabled,
    prompt_layout_v1_enabled,
    render_registered_prompt_setting,
)

#: Fixed stand-ins for the document slots when a prompt is rendered for the
#: cache identity.  Two of them are rendered rather than one so that whatever an
#: extractor puts *between* documents is inside the hash as well.
DOCUMENT_PLACEHOLDERS: tuple[str, ...] = ("<<document-1>>", "<<document-2>>")

# The historical semantic prompt contract is intentionally implicit.  The
# opt-in policy contract changes only registered metadata framing (currently
# Cyber's CVE header); document text remains byte-for-byte unchanged.  Keeping
# this separate from the direct ``fitted_anchor_v2`` contract prevents a
# semantic cache entry from being reused when its renderer changes.
TASK_ELIGIBLE_INFORMATION_CONTRACT = "task_eligible_feature_policy_v2"
_INFORMATION_CONTRACTS = frozenset({TASK_ELIGIBLE_INFORMATION_CONTRACT})


def normalize_information_contract(value: str | None) -> str | None:
    """Validate an optional semantic information-boundary contract."""

    if value is None or str(value).strip() == "":
        return None
    normalized = str(value).strip().lower().replace("-", "_")
    if normalized not in _INFORMATION_CONTRACTS:
        raise ValueError(
            "Unsupported semantic information_contract; choose "
            f"{TASK_ELIGIBLE_INFORMATION_CONTRACT!r}"
        )
    return normalized


# The CLI extractor deliberately shares the prompt contracts of the hosted
# task arms.  Keeping the dispatch here avoids duplicating prompt wording in a
# second transport implementation.  Imports inside the helpers are lazy so
# the task modules can continue importing ``DOCUMENT_PLACEHOLDERS`` without a
# module-import cycle.
_TASK_ALIASES: dict[str, str] = {
    "demandshift": "demandshift_inventory",
    "demandshift_inventory": "demandshift_inventory",
    "demandshift_inventory_v1": "demandshift_inventory",
    "demandshift_inventory_v2": "demandshift_inventory",
    "timemmd": "timemmd_energy",
    "timemmd_energy": "timemmd_energy",
    "timemmd_v1": "timemmd_energy",
    "timemmd_energy_v1": "timemmd_energy",
    "amazon": "amazon_assortment",
    "amazon_assortment": "amazon_assortment",
    "amazon_assortment_v1": "amazon_assortment",
    "amazon_reviews": "amazon_assortment",
    "amazon_reviews_v1": "amazon_assortment",
    "cyber": "cyberpatch",
    "cyberpatch": "cyberpatch",
    "cyberpatch_v1": "cyberpatch",
    "cyberactwait": "cyberpatch",
    "cyberactwait_v1": "cyberpatch",
    "stocknet": "stocknet_portfolio",
    "stocknet_portfolio": "stocknet_portfolio",
    "stocknet_portfolio_v1": "stocknet_portfolio",
    "stocknet_portfolio_continuous_v1": "stocknet_portfolio",
}


def normalize_task(task: str | None) -> str:
    """Return the canonical task id used by the CLI prompt registry.

    ``None`` is intentionally the historical DemandShift default.  Existing
    ``cli_json`` configurations therefore keep their old prompt and schema
    unless they opt into one of the real-data task contracts.
    """

    if task is None:
        return "demandshift_inventory"
    key = str(task).strip().lower().replace("-", "_")
    try:
        return _TASK_ALIASES[key]
    except KeyError as exc:
        supported = ", ".join(sorted(set(_TASK_ALIASES.values())))
        raise ValueError(
            f"Unsupported CLI extraction task {task!r}; choose one of {supported}"
        ) from exc


def task_from_schema_version(schema_version: str | None) -> str:
    """Infer a task contract from a registered schema version."""

    if schema_version is None:
        return "demandshift_inventory"
    from textpredopt.representations.frozen_schemas_v1 import frozen_schema_name

    if frozen_schema_name(schema_version) is not None:
        # Fail closed: the generic fallback below would silently pick the
        # unfrozen DemandShift contract for a frozen-schema version.
        raise ValueError(
            f"{schema_version!r} is a frozen-schema version; the CLI task "
            "contracts do not support it yet"
        )
    try:
        return normalize_task(schema_version)
    except ValueError:
        # ``cli_json`` historically accepted an arbitrary schema label while
        # always using the DemandShift inventory payload.  Preserve that
        # behavior unless the caller explicitly supplies ``task=...``.
        return "demandshift_inventory"


def _task_parts(task: str) -> tuple[
    Callable[[], dict[str, Any]],
    Callable[[], dict[str, Any]],
    Callable[[Mapping[str, Any]], dict[str, Any]],
]:
    """Return schema, neutral-template and validator functions for ``task``."""

    canonical = normalize_task(task)
    if canonical == "demandshift_inventory":
        from textpredopt.harness.schemas import (
            inventory_json_schema,
            inventory_semantic_template,
            validate_inventory_semantic_payload,
        )

        return (
            inventory_json_schema,
            inventory_semantic_template,
            validate_inventory_semantic_payload,
        )
    if canonical == "timemmd_energy":
        from textpredopt.representations.timemmd_llm_json import (
            timemmd_energy_json_schema,
            timemmd_energy_template,
            validate_timemmd_energy_payload,
        )

        return timemmd_energy_json_schema, timemmd_energy_template, validate_timemmd_energy_payload
    if canonical == "amazon_assortment":
        from textpredopt.representations.amazon_llm_json import (
            amazon_reviews_json_schema,
            amazon_reviews_template,
            validate_amazon_reviews_payload,
        )

        return amazon_reviews_json_schema, amazon_reviews_template, validate_amazon_reviews_payload
    if canonical == "cyberpatch":
        from textpredopt.representations.cyber_llm_json import (
            cyber_risk_json_schema,
            cyber_risk_template,
            validate_cyber_risk_payload,
        )

        return cyber_risk_json_schema, cyber_risk_template, validate_cyber_risk_payload
    if canonical == "stocknet_portfolio":
        from textpredopt.representations.stocknet_llm_json import (
            stocknet_json_schema,
            stocknet_template,
            validate_stocknet_payload,
        )

        return stocknet_json_schema, stocknet_template, validate_stocknet_payload
    # ``normalize_task`` makes this unreachable, but keeping a defensive error
    # here makes failures clearer if a new alias is added without a contract.
    raise ValueError(f"No JSON contract registered for task {canonical!r}")


def task_json_schema(task: str | None = None) -> dict[str, Any]:
    """Return the exact JSON schema used by a task's hosted/CLI arm."""

    return _task_parts(normalize_task(task))[0]()


def task_json_template(task: str | None = None) -> dict[str, Any]:
    """Return the neutral fallback payload for one task contract."""

    return _task_parts(normalize_task(task))[1]()


def validate_task_json_payload(task: str | None, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate one CLI response using the task's existing hosted validator."""

    return _task_parts(normalize_task(task))[2](payload)


def render_inventory_json_prompt(
    *, document_texts: Sequence[str], json_schema: dict, prompt_version: str
) -> str:
    """Return the frozen inventory prompt wrapped around ``document_texts``."""

    schema_text = json.dumps(json_schema, sort_keys=True)
    document_text = "\n\n".join(document_texts)
    only_text = (
        "Use only the provided text, not outside knowledge. "
        if prompt_fix_v2_enabled(prompt_version)
        else ""
    )
    return (
        "You extract decision-useful demand signals from a market brief. "
        f"{only_text}"
        "Return exactly one JSON object and do not include prose. "
        f"Prompt version: {prompt_version}. "
        f"Schema: {schema_text}\n\n"
        f"Market brief:\n{document_text}"
    )


def inventory_json_prompt(
    *, instance: Instance, json_schema: dict, prompt_version: str
) -> str:
    """Return the frozen inventory semantic-extraction prompt for an instance."""

    return render_inventory_json_prompt(
        document_texts=[doc.text for doc in instance.text_docs],
        json_schema=json_schema,
        prompt_version=prompt_version,
    )


def inventory_json_prompt_template(*, json_schema: dict, prompt_version: str) -> str:
    """Return the same prompt with :data:`DOCUMENT_PLACEHOLDERS` for documents.

    This is what the extraction cache hashes, so the identity moves whenever the
    instructions, the schema text, or the document framing change.
    """

    return render_inventory_json_prompt(
        document_texts=DOCUMENT_PLACEHOLDERS,
        json_schema=json_schema,
        prompt_version=prompt_version,
    )


def task_json_prompt(
    *,
    task: str | None,
    instance: Instance,
    json_schema: dict,
    prompt_version: str,
    prompt_mode: str = "prediction_only",
    context: Mapping[str, Any] | None = None,
    optimizer_config: Mapping[str, Any] | None = None,
    information_contract: str | None = None,
    decoder_schema: bool = True,
) -> str:
    """Render a task-aware JSON prompt from an existing task contract.

    The task-specific hosted extractors remain the source of truth for their
    framing and document metadata rules.  This function only routes to those
    renderers; it never reads labels, structured covariates, or optimization
    metadata from ``instance``.
    """

    canonical = normalize_task(task)
    mode = normalize_prompt_mode(prompt_mode)
    normalized_information_contract = normalize_information_contract(information_contract)
    if prompt_layout_v1_enabled(prompt_version):
        return _layout_prompt(
            canonical,
            mode=mode,
            instance=instance,
            json_schema=json_schema,
            prompt_version=prompt_version,
            context=context,
            optimizer_config=optimizer_config,
            information_contract=normalized_information_contract,
            decoder_schema=decoder_schema,
        )
    if canonical == "demandshift_inventory":
        prompt = inventory_json_prompt(
            instance=instance, json_schema=json_schema, prompt_version=prompt_version
        )
        return _append_decision_context(
            prompt,
            mode=mode,
            task=canonical,
            context=context,
            instance=instance,
            prompt_version=prompt_version,
            optimizer_config=optimizer_config,
        )
    if canonical == "timemmd_energy":
        from textpredopt.representations.timemmd_llm_json import (
            render_timemmd_energy_prompt,
        )

        blocks = [
            f"{doc.metadata.get('source', 'market fact')}:\n{doc.text}"
            for doc in instance.text_docs
        ]
        prompt = render_timemmd_energy_prompt(
            document_blocks=blocks,
            json_schema=json_schema,
            prompt_version=prompt_version,
        )
        return _append_decision_context(
            prompt,
            mode=mode,
            task=canonical,
            context=context,
            instance=instance,
            prompt_version=prompt_version,
            optimizer_config=optimizer_config,
        )
    if canonical == "amazon_assortment":
        from textpredopt.representations.amazon_llm_json import (
            render_amazon_reviews_prompt,
        )

        blocks = [
            f"Review {position}:\n{doc.text}"
            for position, doc in enumerate(instance.text_docs, 1)
        ]
        prompt = render_amazon_reviews_prompt(
            document_blocks=blocks,
            json_schema=json_schema,
            prompt_version=prompt_version,
        )
        return _append_decision_context(
            prompt,
            mode=mode,
            task=canonical,
            context=context,
            instance=instance,
            prompt_version=prompt_version,
            optimizer_config=optimizer_config,
        )
    if canonical == "cyberpatch":
        from textpredopt.representations.cyber_llm_json import (
            render_cyber_risk_prompt,
        )

        if normalized_information_contract == TASK_ELIGIBLE_INFORMATION_CONTRACT:
            # The registered v2 fitted policy excludes raw CVE routing IDs.
            # Preserve the source narrative exactly while removing only the
            # metadata header that would otherwise reintroduce that ID.
            blocks = [f"{doc.doc_type}:\n{doc.text}" for doc in instance.text_docs]
        else:
            blocks = [
                f"{doc.doc_type} ({doc.metadata.get('cve_id', 'unknown CVE')}):\n{doc.text}"
                for doc in instance.text_docs
            ]
        prompt = render_cyber_risk_prompt(
            document_blocks=blocks,
            json_schema=json_schema,
            prompt_version=prompt_version,
        )
        return _append_decision_context(
            prompt,
            mode=mode,
            task=canonical,
            context=context,
            instance=instance,
            prompt_version=prompt_version,
            optimizer_config=optimizer_config,
        )
    if canonical == "stocknet_portfolio":
        from textpredopt.representations.stocknet_llm_json import (
            render_stocknet_prompt,
        )

        prompt = render_stocknet_prompt(
            document_blocks=[f"- {doc.text}" for doc in instance.text_docs],
            json_schema=json_schema,
            prompt_version=prompt_version,
        )
        return _append_decision_context(
            prompt,
            mode=mode,
            task=canonical,
            context=context,
            instance=instance,
            prompt_version=prompt_version,
            optimizer_config=optimizer_config,
        )
    raise ValueError(f"No prompt renderer registered for task {canonical!r}")


def task_json_prompt_template(
    *,
    task: str | None,
    json_schema: dict,
    prompt_version: str,
    prompt_mode: str = "prediction_only",
    context: Mapping[str, Any] | None = None,
    optimizer_config: Mapping[str, Any] | None = None,
    information_contract: str | None = None,
    decoder_schema: bool = True,
) -> str:
    """Render the task prompt with the same placeholders as its hosted arm."""

    canonical = normalize_task(task)
    mode = normalize_prompt_mode(prompt_mode)
    normalized_information_contract = normalize_information_contract(information_contract)
    if prompt_layout_v1_enabled(prompt_version):
        return _layout_prompt(
            canonical,
            mode=mode,
            instance=None,
            json_schema=json_schema,
            prompt_version=prompt_version,
            context=context,
            optimizer_config=optimizer_config,
            information_contract=normalized_information_contract,
            decoder_schema=decoder_schema,
        )
    if canonical == "demandshift_inventory":
        prompt = inventory_json_prompt_template(
            json_schema=json_schema, prompt_version=prompt_version
        )
        return _append_decision_context(
            prompt,
            mode=mode,
            task=canonical,
            context=context,
            prompt_version=prompt_version,
            optimizer_config=optimizer_config,
        )
    if canonical == "timemmd_energy":
        from textpredopt.representations.timemmd_llm_json import (
            render_timemmd_energy_prompt,
        )

        prompt = render_timemmd_energy_prompt(
            document_blocks=[
                f"{placeholder}:\n{placeholder}"
                for placeholder in DOCUMENT_PLACEHOLDERS
            ],
            json_schema=json_schema,
            prompt_version=prompt_version,
        )
        return _append_decision_context(
            prompt,
            mode=mode,
            task=canonical,
            context=context,
            prompt_version=prompt_version,
            optimizer_config=optimizer_config,
        )
    if canonical == "amazon_assortment":
        from textpredopt.representations.amazon_llm_json import (
            render_amazon_reviews_prompt,
        )

        prompt = render_amazon_reviews_prompt(
            document_blocks=[
                f"Review {position}:\n{placeholder}"
                for position, placeholder in enumerate(DOCUMENT_PLACEHOLDERS, 1)
            ],
            json_schema=json_schema,
            prompt_version=prompt_version,
        )
        return _append_decision_context(
            prompt,
            mode=mode,
            task=canonical,
            context=context,
            prompt_version=prompt_version,
            optimizer_config=optimizer_config,
        )
    if canonical == "cyberpatch":
        from textpredopt.representations.cyber_llm_json import (
            render_cyber_risk_prompt,
        )

        if normalized_information_contract == TASK_ELIGIBLE_INFORMATION_CONTRACT:
            document_blocks = [
                f"{placeholder}:\n{placeholder}"
                for placeholder in DOCUMENT_PLACEHOLDERS
            ]
        else:
            document_blocks = [
                f"{placeholder} ({placeholder}):\n{placeholder}"
                for placeholder in DOCUMENT_PLACEHOLDERS
            ]
        prompt = render_cyber_risk_prompt(
            document_blocks=document_blocks,
            json_schema=json_schema,
            prompt_version=prompt_version,
        )
        return _append_decision_context(
            prompt,
            mode=mode,
            task=canonical,
            context=context,
            prompt_version=prompt_version,
            optimizer_config=optimizer_config,
        )
    if canonical == "stocknet_portfolio":
        from textpredopt.representations.stocknet_llm_json import (
            render_stocknet_prompt,
        )

        prompt = render_stocknet_prompt(
            document_blocks=[f"- {placeholder}" for placeholder in DOCUMENT_PLACEHOLDERS],
            json_schema=json_schema,
            prompt_version=prompt_version,
        )
        return _append_decision_context(
            prompt,
            mode=mode,
            task=canonical,
            context=context,
            prompt_version=prompt_version,
            optimizer_config=optimizer_config,
        )
    raise ValueError(f"No prompt renderer registered for task {canonical!r}")


def _resolved_context(
    task: str,
    context: Mapping[str, Any] | None,
    instance: Instance | None,
    optimizer_config: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Return the controlled context, checking it against the optimizer config."""

    configured = optimization_context(task, instance, optimizer_config)
    if context is not None:
        resolved = dict(context)
        if optimizer_config is not None and resolved != configured:
            raise ValueError(
                "Explicit semantic prompt context does not match the loaded "
                "optimizer configuration"
            )
        return resolved
    return configured


def _layout_documents(
    task: str,
    instance: Instance | None,
    information_contract: str | None,
) -> list[Any]:
    """Documents for ``prompt_layout_v1``, with only the metadata the legacy
    prompt showed.  ``instance=None`` renders the cache-identity placeholders."""

    from textpredopt.representations.prompt_layout import LayoutDocument

    if instance is None:
        slots = DOCUMENT_PLACEHOLDERS
        kinds = {
            "demandshift_inventory": ("market_brief", None),
            "timemmd_energy": ("market_fact", "<<source>>"),
            "amazon_assortment": ("review", None),
            "stocknet_portfolio": ("post", None),
        }
        if task == "cyberpatch":
            source = None if information_contract == TASK_ELIGIBLE_INFORMATION_CONTRACT else "<<cve_id>>"
            return [LayoutDocument("<<doc_type>>", slot, source) for slot in slots]
        doc_type, source = kinds[task]
        return [LayoutDocument(doc_type, slot, source) for slot in slots]
    docs = []
    for doc in instance.text_docs:
        if task == "timemmd_energy":
            docs.append(LayoutDocument("market_fact", doc.text, str(doc.metadata.get("source", "market fact"))))
        elif task == "cyberpatch":
            source = (
                None
                if information_contract == TASK_ELIGIBLE_INFORMATION_CONTRACT
                else str(doc.metadata.get("cve_id", "unknown CVE"))
            )
            docs.append(LayoutDocument(str(doc.doc_type), doc.text, source))
        elif task == "amazon_assortment":
            docs.append(LayoutDocument("review", doc.text))
        elif task == "stocknet_portfolio":
            docs.append(LayoutDocument("post", doc.text))
        else:
            docs.append(LayoutDocument("market_brief", doc.text))
    return docs


def _layout_prompt(
    task: str,
    *,
    mode: str,
    instance: Instance | None,
    json_schema: dict,
    prompt_version: str,
    context: Mapping[str, Any] | None,
    optimizer_config: Mapping[str, Any] | None,
    information_contract: str | None,
    decoder_schema: bool,
) -> str:
    from textpredopt.representations.prompt_layout import (
        render_extraction_layout,
    )

    if task not in (
        "demandshift_inventory",
        "timemmd_energy",
        "amazon_assortment",
        "cyberpatch",
        "stocknet_portfolio",
    ):
        raise ValueError(f"No prompt renderer registered for task {task!r}")
    resolved = _resolved_context(task, context, instance, optimizer_config)
    return render_extraction_layout(
        task=task,
        documents=_layout_documents(task, instance, information_contract),
        json_schema=json_schema,
        prompt_version=prompt_version,
        mode=mode,
        context=resolved,
        decoder_schema=decoder_schema,
    )


def _append_decision_context(
    prompt: str,
    *,
    mode: str,
    task: str,
    context: Mapping[str, Any] | None,
    instance: Instance | None = None,
    prompt_version: str | None = None,
    optimizer_config: Mapping[str, Any] | None = None,
) -> str:
    """Append the controlled context with a matched information boundary.

    Both modes receive the same allowlisted anchor inputs.  Only the
    decision-aware mode receives the formulation, objective, and constraint
    instructions that explain how those inputs will be consumed downstream.
    """

    resolved = _resolved_context(task, context, instance, optimizer_config)
    registered_setting = render_registered_prompt_setting(prompt_version)
    setting_prefix = f"{registered_setting}\n\n" if registered_setting else ""
    if mode == "prediction_only":
        rendered = render_anchor_inputs(resolved, prompt_version=prompt_version)
    else:
        rendered = render_optimization_context(resolved, prompt_version=prompt_version)
    return f"{setting_prefix}{rendered}\n\n{prompt}"


def task_representation_kind(task: str | None = None) -> str:
    """Return the representation label used by the corresponding task arm."""

    return {
        "demandshift_inventory": "semantic_json",
        "timemmd_energy": "timemmd_semantic_json",
        "amazon_assortment": "amazon_reviews_semantic_json",
        "cyberpatch": "cyber_semantic_json",
        "stocknet_portfolio": "stocknet_semantic_json",
    }[normalize_task(task)]
