"""Extractor factory."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from textpredopt.harness.schemas import inventory_json_schema
from textpredopt.representations.amazon_llm_json import AmazonLLMJsonExtractor
from textpredopt.representations.cache import CacheStore
from textpredopt.representations.cli_json import CliJsonExtractor
from textpredopt.representations.cyber_llm_json import CyberLLMJsonExtractor
from textpredopt.representations.cyber_lexicon import CyberLexiconExtractor
from textpredopt.representations.embeddings import (
    HostedEmbeddingExtractor,
    load_local_tokenizer,
)
from textpredopt.representations.entity_date_probe import EntityDateProbeExtractor
from textpredopt.representations.interface import BaseExtractor
from textpredopt.representations.llm_json import LLMJsonExtractor
from textpredopt.representations.local_bge_cpu import (
    build_local_bge_cpu_extractor,
)
from textpredopt.representations.noisy import NoisySemanticExtractor
from textpredopt.representations.oracle import OracleSemanticExtractor
from textpredopt.representations.regex_lexicon import RegexLexiconExtractor
from textpredopt.representations.shuffled_text import ShuffledTextExtractor
from textpredopt.representations.stocknet_llm_json import StockNetLLMJsonExtractor
from textpredopt.representations.structured_only import StructuredOnlyExtractor
from textpredopt.representations.tfidf import TfidfExtractor
from textpredopt.representations.timemmd_llm_json import TimeMMDLLMJsonExtractor
from textpredopt.representations.prompt_core import (
    task_from_schema_version,
    task_json_schema,
)
from textpredopt.representations.frozen_schemas_v1 import frozen_schema_name
from textpredopt.representations.frozen_schema_extractors_v1 import (
    FROZEN_EXTRACTOR_CLASSES,
)


def _hosted_options(config: dict[str, Any]) -> dict[str, float | int | None]:
    return {
        "timeout_seconds": (
            None if config.get("timeout_seconds") is None else int(config["timeout_seconds"])
        ),
        "request_interval_seconds": (
            None
            if config.get("request_interval_seconds") is None
            else float(config["request_interval_seconds"])
        ),
        "retry_base_seconds": (
            None if config.get("retry_base_seconds") is None else float(config["retry_base_seconds"])
        ),
        "retry_max_seconds": (
            None if config.get("retry_max_seconds") is None else float(config["retry_max_seconds"])
        ),
    }


def _api_profile_options(config: dict[str, Any]) -> dict[str, Any]:
    """Return opt-in hosted API profile settings for JSON extractors."""

    profile = config.get("api_profile")
    if profile is None:
        if config.get("api_settings") is not None:
            raise ValueError("api_settings requires an explicit api_profile")
        return {}
    settings = config.get("api_settings")
    if settings is not None and not isinstance(settings, Mapping):
        raise ValueError("api_settings must be a mapping when supplied")
    return {
        "api_profile": str(profile),
        "api_settings": (None if settings is None else dict(settings)),
    }


def _num_predict(config: dict[str, Any]) -> int | None:
    value = config.get("num_predict")
    return None if value is None else int(value)


def _structured_output_options(config: dict[str, Any]) -> dict[str, Any]:
    """Return explicit structured-output compatibility settings."""

    return {
        "supports_json_schema": (
            None
            if config.get("supports_json_schema") is None
            else bool(config.get("supports_json_schema"))
        ),
        "response_format": (
            None
            if config.get("response_format") is None
            else str(config.get("response_format"))
        ),
        "allow_schema_fallback": bool(config.get("allow_schema_fallback", False)),
        "schema_fallback_max_retries": int(
            config.get("schema_fallback_max_retries", 0)
        ),
    }


def build_extractor(
    config: dict[str, Any],
    *,
    cache_store: CacheStore | None = None,
    client: Any | None = None,
    optimizer_config: Mapping[str, Any] | None = None,
) -> BaseExtractor:
    """Build one extractor from its config.

    ``cache_store`` is only materialized for the arms that use it, so building a
    non-LLM arm touches neither the extraction cache nor the filesystem.
    """

    extractor_type = config["extractor"]
    schema_version = config.get("schema_version", "demandshift_inventory_v1")

    def store() -> CacheStore:
        nonlocal cache_store
        if cache_store is None:
            cache_store = CacheStore()
        return cache_store

    if extractor_type == "structured_only":
        return StructuredOnlyExtractor(
            extractor_id=config["extractor_id"], schema_version=schema_version
        )
    if extractor_type == "shuffled_text":
        wrapped_config = config.get("wrapped_extractor")
        if not isinstance(wrapped_config, dict):
            raise ValueError("shuffled_text requires a wrapped_extractor config mapping")
        return ShuffledTextExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            wrapped_extractor=build_extractor(
                wrapped_config,
                cache_store=cache_store,
                client=client,
                optimizer_config=optimizer_config,
            ),
            seed=int(config.get("seed", 0)),
        )
    if extractor_type == "entity_date_probe":
        wrapped_config = config.get("wrapped_extractor")
        if not isinstance(wrapped_config, dict):
            raise ValueError("entity_date_probe requires a wrapped_extractor config mapping")
        entity_fields = config.get("entity_fields")
        if not isinstance(entity_fields, list) or not entity_fields:
            raise ValueError("entity_date_probe requires a non-empty entity_fields list")
        return EntityDateProbeExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            wrapped_extractor=build_extractor(
                wrapped_config,
                cache_store=cache_store,
                client=client,
                optimizer_config=optimizer_config,
            ),
            entity_fields=entity_fields,
            anchor_field=str(config.get("anchor_field", "")),
            anchor_label=str(config.get("anchor_label", "Decision date")),
            prompt_version=str(config.get("prompt_version", "v1")),
            client=client,
        )
    if extractor_type == "regex_lexicon":
        return RegexLexiconExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
        )
    if extractor_type == "tfidf":
        return TfidfExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            max_features=int(config.get("max_features", 5000)),
            ngram_range=tuple(config.get("ngram_range", [1, 2])),
        )
    if extractor_type == "cyber_lexicon":
        return CyberLexiconExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
        )
    if frozen_schema_name(schema_version) is not None and extractor_type == "cli_json":
        raise ValueError(
            "cli_json does not support frozen schema versions yet; "
            f"got schema_version {schema_version!r}"
        )
    if (
        frozen_schema_name(schema_version) is not None
        and extractor_type in FROZEN_EXTRACTOR_CLASSES
    ):
        # Opt-in frozen schemas (version 1): selected only by schema_version.
        frozen_kwargs: dict[str, Any] = {}
        if extractor_type == "cyber_llm_json":
            frozen_kwargs["information_contract"] = config.get("information_contract")
        return FROZEN_EXTRACTOR_CLASSES[extractor_type](
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            provider=config["provider"],
            model=config["model"],
            prompt_version=str(config.get("prompt_version", "v1")),
            prompt_mode=str(config.get("prompt_mode", "prediction_only")),
            temperature=float(config.get("temperature", 0.0)),
            max_retries=int(config.get("max_retries", 0)),
            **_hosted_options(config),
            **_api_profile_options(config),
            **_structured_output_options(config),
            num_predict=_num_predict(config),
            cache_store=store(),
            client=client,
            optimizer_config=optimizer_config,
            **frozen_kwargs,
        )
    if extractor_type == "cyber_llm_json":
        return CyberLLMJsonExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            provider=config["provider"],
            model=config["model"],
            prompt_version=str(config.get("prompt_version", "v1")),
            prompt_mode=str(config.get("prompt_mode", "prediction_only")),
            temperature=float(config.get("temperature", 0.0)),
            max_retries=int(config.get("max_retries", 0)),
            **_hosted_options(config),
            **_api_profile_options(config),
            **_structured_output_options(config),
            num_predict=_num_predict(config),
            cache_store=store(),
            client=client,
            optimizer_config=optimizer_config,
            information_contract=config.get("information_contract"),
        )
    if extractor_type == "amazon_llm_json":
        return AmazonLLMJsonExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            provider=config["provider"],
            model=config["model"],
            prompt_version=str(config.get("prompt_version", "v1")),
            prompt_mode=str(config.get("prompt_mode", "prediction_only")),
            temperature=float(config.get("temperature", 0.0)),
            max_retries=int(config.get("max_retries", 0)),
            **_hosted_options(config),
            **_api_profile_options(config),
            **_structured_output_options(config),
            num_predict=_num_predict(config),
            cache_store=store(),
            client=client,
            optimizer_config=optimizer_config,
        )
    if extractor_type == "stocknet_llm_json":
        return StockNetLLMJsonExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            provider=config["provider"],
            model=config["model"],
            prompt_version=str(config.get("prompt_version", "v1")),
            prompt_mode=str(config.get("prompt_mode", "prediction_only")),
            temperature=float(config.get("temperature", 0.0)),
            max_retries=int(config.get("max_retries", 0)),
            **_hosted_options(config),
            **_api_profile_options(config),
            **_structured_output_options(config),
            num_predict=_num_predict(config),
            cache_store=store(),
            client=client,
            optimizer_config=optimizer_config,
        )
    if extractor_type == "timemmd_llm_json":
        return TimeMMDLLMJsonExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            provider=config["provider"],
            model=config["model"],
            prompt_version=str(config.get("prompt_version", "v1")),
            prompt_mode=str(config.get("prompt_mode", "prediction_only")),
            temperature=float(config.get("temperature", 0.0)),
            max_retries=int(config.get("max_retries", 0)),
            **_hosted_options(config),
            **_api_profile_options(config),
            **_structured_output_options(config),
            num_predict=_num_predict(config),
            cache_store=store(),
            client=client,
            optimizer_config=optimizer_config,
        )
    if extractor_type == "oracle":
        return OracleSemanticExtractor(
            extractor_id=config["extractor_id"], schema_version=schema_version
        )
    if extractor_type == "noisy":
        return NoisySemanticExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            noise_scale=float(config.get("noise_scale", 0.25)),
            seed=int(config.get("seed", 0)),
        )
    if extractor_type == "embeddings":
        strict_runtime = bool(config.get("strict_runtime", False))
        tokenizer_path = config.get("tokenizer_path")
        tokenizer_sha256 = config.get("tokenizer_sha256")
        tokenizer = config.get("tokenizer")
        if strict_runtime and tokenizer is None and tokenizer_path is not None:
            tokenizer = load_local_tokenizer(
                tokenizer_path,
                revision=str(config.get("tokenizer_revision", "")),
                expected_sha256=str(tokenizer_sha256 or ""),
            )
        return HostedEmbeddingExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            provider=config["provider"],
            model=config["model"],
            output_dimensionality=(
                128
                if "output_dimensionality" not in config
                else (
                    None
                    if config.get("output_dimensionality") is None
                    else int(config["output_dimensionality"])
                )
            ),
            document_aggregation=str(config.get("document_aggregation", "concat")),
            max_retries=int(config.get("max_retries", 0)),
            **_hosted_options(config),
            cache_store=store(),
            client=client,
            supports_dimensions=(
                None
                if config.get("supports_dimensions") is None
                else bool(config.get("supports_dimensions"))
            ),
            truncate_embeddings=(
                None
                if config.get("truncate_embeddings") is None
                else bool(config.get("truncate_embeddings"))
            ),
            model_revision=(
                None
                if config.get("model_revision") is None
                else str(config["model_revision"])
            ),
            tokenizer_revision=(
                None
                if config.get("tokenizer_revision") is None
                else str(config["tokenizer_revision"])
            ),
            max_input_tokens=(
                None
                if config.get("max_input_tokens") is None
                else int(config["max_input_tokens"])
            ),
            truncation_policy=(
                None
                if config.get("truncation_policy") is None
                else str(config["truncation_policy"])
            ),
            truncation_side=(
                None
                if config.get("truncation_side") is None
                else str(config["truncation_side"])
            ),
            pooling_type=(
                None
                if config.get("pooling_type") is None
                else str(config["pooling_type"])
            ),
            normalize_embeddings=(
                None
                if config.get("normalize_embeddings") is None
                else bool(config["normalize_embeddings"])
            ),
            post_document_mean_normalization=bool(
                config.get("post_document_mean_normalization", False)
            ),
            runtime_settings=(
                None
                if config.get("runtime_settings") is None
                else dict(config["runtime_settings"])
            ),
            deployment_receipt=(
                None
                if config.get("deployment_receipt") is None
                else dict(config["deployment_receipt"])
            ),
            tokenizer=tokenizer,
            tokenizer_path=tokenizer_path,
            tokenizer_sha256=tokenizer_sha256,
            token_counter=config.get("token_counter"),
            normalization_tolerance=float(
                config.get("normalization_tolerance", 1e-4)
            ),
            strict_runtime=strict_runtime,
        )
    if extractor_type == "embeddings_local_cpu":
        return build_local_bge_cpu_extractor(config, cache_store=cache_store)
    if extractor_type == "llm_json":
        return LLMJsonExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            provider=config["provider"],
            model=config["model"],
            prompt_version=str(config.get("prompt_version", "v1")),
            prompt_mode=str(config.get("prompt_mode", "prediction_only")),
            temperature=float(config.get("temperature", 0.0)),
            max_retries=int(config.get("max_retries", 0)),
            json_schema=inventory_json_schema(),
            **_hosted_options(config),
            **_api_profile_options(config),
            **_structured_output_options(config),
            num_predict=_num_predict(config),
            cache_store=store(),
            client=client,
            optimizer_config=optimizer_config,
        )
    if extractor_type == "cli_json":
        cli_task = str(config.get("task") or task_from_schema_version(schema_version))
        return CliJsonExtractor(
            extractor_id=config["extractor_id"],
            schema_version=schema_version,
            provider=str(config["provider"]),
            model=(None if config.get("model") is None else str(config["model"])),
            gemini_generation_config=config.get("gemini_generation_config"),
            temperature=(config.get("temperature") if "temperature" in config else None),
            max_output_tokens=(
                config.get("max_output_tokens")
                if "max_output_tokens" in config
                else None
            ),
            thinking_config=config.get("thinking_config"),
            prompt_version=str(config.get("prompt_version", "v1")),
            prompt_mode=str(config.get("prompt_mode", "prediction_only")),
            reasoning_effort=(
                None
                if config.get("reasoning_effort") is None
                else str(config["reasoning_effort"])
            ),
            timeout_seconds=(
                None if config.get("timeout_seconds") is None else float(config["timeout_seconds"])
            ),
            max_retries=int(config.get("max_retries", 0)),
            json_schema=task_json_schema(cli_task),
            cache_store=store(),
            run_record_dir=config.get("run_record_dir", "artifacts/runs"),
            runner=client,
            task=cli_task,
            isolate=(
                None if config.get("isolate") is None else bool(config.get("isolate"))
            ),
            stdin_mode=(
                None if config.get("stdin_mode") is None else str(config["stdin_mode"])
            ),
            cli_path=(None if config.get("cli_path") is None else str(config["cli_path"])),
            isolation_root=(
                None
                if config.get("isolation_root") is None
                else str(config["isolation_root"])
            ),
            sandbox_command=config.get("sandbox_command"),
            sandbox_allowlist=(
                config.get("sandbox_allowlist")
                if config.get("sandbox_allowlist") is not None
                else config.get("sandbox_command_allowlist")
            ),
            sandbox_command_sha256=(
                config.get("sandbox_command_sha256")
                if config.get("sandbox_command_sha256") is not None
                else config.get("sandbox_digest")
            ),
            codex_feature_policy=config.get("codex_feature_policy"),
            credential_env=config.get("credential_env"),
            credential_files=config.get("credential_files"),
            repeat_index=int(config.get("repeat_index", 0)),
            run_context=(
                None
                if config.get("run_context") is None
                else dict(config["run_context"])
            ),
            optimizer_config=optimizer_config,
        )
    raise ValueError(f"Unsupported extractor: {extractor_type}")
