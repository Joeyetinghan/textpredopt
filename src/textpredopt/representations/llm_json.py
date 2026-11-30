"""Hosted structured JSON extractor with schema validation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from textpredopt.harness.schemas import (
    Instance,
    inventory_semantic_template,
    validate_inventory_semantic_payload,
)
from textpredopt.representations.cache import CacheStore, extraction_identity
from textpredopt.representations.hosted import (
    create_hosted_client,
    hosted_request_identity,
)
from textpredopt.representations.interface import CachedHostedExtractor
from textpredopt.representations.prompt_core import (
    task_json_prompt,
    task_json_prompt_template,
)
from textpredopt.representations.decision_context import (
    normalize_prompt_mode,
    optimization_context,
    optimization_context_hash,
)


class LLMJsonExtractor(CachedHostedExtractor):
    """Extract the frozen inventory semantic schema from a market brief."""

    representation_kind = "semantic_json"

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
        json_schema: dict[str, Any],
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
        self.json_schema = json_schema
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

    def _prompt(self, instance: Instance) -> str:
        context = optimization_context(
            "demandshift_inventory", instance, self._optimizer_config
        )
        return task_json_prompt(
            task="demandshift_inventory",
            instance=instance,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
        )

    def prompt_template(self) -> str:
        """Return the rendered prompt with placeholders for the documents."""

        context = optimization_context(
            "demandshift_inventory", None, self._optimizer_config
        )
        return task_json_prompt_template(
            task="demandshift_inventory",
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
        )

    def cache_identity(self, instance: Instance) -> dict[str, Any]:
        context = optimization_context(
            "demandshift_inventory", instance, self._optimizer_config
        )
        return extraction_identity(
            extractor="llm_json",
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
            return validate_inventory_semantic_payload(raw_output), True
        except Exception:  # noqa: BLE001 - any malformed reply takes the neutral fallback.
            return inventory_semantic_template(), False
