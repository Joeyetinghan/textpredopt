"""Hosted JSON extractor for CyberActWait vulnerability text."""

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
    normalize_information_contract,
    task_json_prompt,
    task_json_prompt_template,
)


BOOL_FIELDS = (
    "mentions_remote",
    "mentions_code_execution",
    "mentions_unauthenticated",
    "mentions_privilege_escalation",
    "mentions_sql_injection",
    "mentions_xss",
    "mentions_path_traversal",
    "mentions_deserialization",
    "mentions_memory_corruption",
    "mentions_denial_of_service",
    "mentions_zero_day",
    "mentions_public_exploit",
    "mentions_patch_available",
)

SCORE_FIELDS = ("severity_signal", "exploitability_signal")


def cyber_risk_json_schema() -> dict[str, Any]:
    """Return the JSON schema for the CyberPatch risk extraction payload."""
    properties: dict[str, Any] = {
        name: {"type": "boolean"}
        for name in BOOL_FIELDS
    }
    properties.update(
        {
            name: {"type": "integer", "minimum": 0, "maximum": 4}
            for name in SCORE_FIELDS
        }
    )
    properties["confidence"] = {"type": "number", "minimum": 0.0, "maximum": 1.0}
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": properties,
        "required": [*BOOL_FIELDS, *SCORE_FIELDS, "confidence"],
    }


def cyber_risk_template() -> dict[str, float]:
    """Return the all-zero CyberPatch risk payload."""
    payload: dict[str, float] = {name: 0.0 for name in BOOL_FIELDS}
    payload.update({name: 0.0 for name in SCORE_FIELDS})
    payload["confidence"] = 0.0
    return payload


def _number(value: Any, *, minimum: float, maximum: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Expected numeric value, got {type(value)!r}")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError("Expected finite numeric value")
    return max(minimum, min(maximum, converted))


def validate_cyber_risk_payload(payload: Mapping[str, Any]) -> dict[str, float]:
    """Validate and clip a CyberPatch risk payload to the schema fields."""
    if not isinstance(payload, Mapping):
        raise ValueError("Cyber risk payload must be a mapping")
    output = cyber_risk_template()
    for name in BOOL_FIELDS:
        value = payload.get(name)
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be boolean")
        output[name] = float(value)
    for name in SCORE_FIELDS:
        output[name] = _number(payload.get(name), minimum=0.0, maximum=4.0)
    output["confidence"] = _number(payload.get("confidence"), minimum=0.0, maximum=1.0)
    return output


def render_cyber_risk_prompt(
    *, document_blocks: Sequence[str], json_schema: dict[str, Any], prompt_version: str
) -> str:
    """Return the vulnerability prompt around already-formatted documents.

    Keeping this renderer at module scope lets the isolated CLI transport use
    exactly the same task wording and schema framing as the hosted arm.
    """

    schema_text = json.dumps(json_schema, sort_keys=True)
    docs = "\n\n".join(document_blocks)
    return (
        "You extract decision-useful vulnerability prioritization signals from CVE text. "
        "Use only the provided text, not outside knowledge. "
        "Return exactly one JSON object and do not include prose. "
        "Scores are ordinal: 0 means absent/low, 4 means very strong. "
        f"Prompt version: {prompt_version}. "
        f"Schema: {schema_text}\n\n"
        f"CVE text:\n{docs}"
    )


class CyberLLMJsonExtractor(CachedHostedExtractor):
    """Hosted JSON baseline that extracts vulnerability-risk text signals."""

    representation_kind = "cyber_semantic_json"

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
        information_contract: str | None = None,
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
        self.information_contract = normalize_information_contract(information_contract)
        self._optimizer_config = (
            None if optimizer_config is None else dict(optimizer_config)
        )
        self.json_schema = cyber_risk_json_schema()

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
    def _document_block(doc_type: Any, cve_id: Any, text: Any) -> str:
        """Return the block one document occupies inside the prompt."""

        return f"{doc_type} ({cve_id}):\n{text}"

    def _render_prompt(self, document_blocks: Sequence[str]) -> str:
        """Return the prompt wrapped around already-formatted document blocks."""
        return render_cyber_risk_prompt(
            document_blocks=document_blocks,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
        )

    def _prompt(self, instance: Instance) -> str:
        context = optimization_context("cyberpatch", instance, self._optimizer_config)
        return task_json_prompt(
            task="cyberpatch",
            instance=instance,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
            information_contract=self.information_contract,
        )

    def prompt_template(self) -> str:
        """Return the rendered prompt with placeholders in every document slot."""

        context = optimization_context("cyberpatch", None, self._optimizer_config)
        return task_json_prompt_template(
            task="cyberpatch",
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
            information_contract=self.information_contract,
        )

    def cache_identity(self, instance: Instance) -> dict[str, Any]:
        context = optimization_context("cyberpatch", instance, self._optimizer_config)
        return extraction_identity(
            extractor="cyber_llm_json",
            provider=self.provider,
            model=self.model,
            prompt_version=self.prompt_version,
            prompt_template=self.prompt_template(),
            schema=self.json_schema,
            schema_version=self.schema_version,
            temperature=self.temperature,
            num_predict=self.num_predict,
            documents=(
                [
                    {"doc_type": doc.doc_type, "text": doc.text}
                    for doc in instance.text_docs
                ]
                if self.information_contract == "task_eligible_feature_policy_v2"
                else [
                    {
                        "doc_type": doc.doc_type,
                        "cve_id": doc.metadata.get("cve_id"),
                        "text": doc.text,
                    }
                    for doc in instance.text_docs
                ]
            ),
            prompt_mode=self.prompt_mode,
            information_contract=self.information_contract,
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
            return validate_cyber_risk_payload(raw_output), True
        except Exception:  # noqa: BLE001 - any malformed reply takes the neutral fallback.
            return cyber_risk_template(), False
