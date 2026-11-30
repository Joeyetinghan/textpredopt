"""Extractor protocol and the cache-served base for hosted extractors."""

from __future__ import annotations

import copy
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from textpredopt.harness.schemas import ExtractionRecord, Instance
from textpredopt.representations.cache import (
    CacheEntry,
    CacheStore,
    extraction_cache_key,
)
from textpredopt.representations.hosted import (
    HostedResponseError,
    redact_endpoint_url,
)
from textpredopt.representations.json_utils import NonFiniteJSONError, ensure_finite_json


class BaseExtractor(ABC):
    """Extractor interface used by the benchmark pipeline."""

    extractor_id: str
    representation_kind: str
    schema_version: str

    def fit(self, instances: list[Instance]) -> None:
        del instances

    @abstractmethod
    def extract(self, instance: Instance) -> ExtractionRecord:
        raise NotImplementedError

    def extract_all(self, instances: list[Instance]) -> list[ExtractionRecord]:
        return [self.extract(instance) for instance in instances]


class CachedHostedExtractor(BaseExtractor):
    """Hosted extractor whose per-document output comes from the cache.

    Subclasses supply four things: the exact prompt they render around a
    document (:meth:`prompt_template`), the cache identity of a document
    (:meth:`cache_identity`), the model call (:meth:`call_model`), and the
    parser (:meth:`parse_output`).  This class owns cache lookup, the
    ``read``-mode guard, call timing, and record construction, so every hosted
    arm enforces the same offline contract.
    """

    #: Whether the extraction record carries the raw model output.  Embedding
    #: arms set this to ``False`` because the vector is already the payload.
    record_raw_output: bool = True

    #: Schema object handed to the client, hashed into the cache identity.
    #: ``None`` for arms, such as the embedding ones, that send no schema.
    json_schema: dict[str, Any] | None = None

    cache_store: CacheStore

    def prompt_template(self) -> str:
        """Return the exact prompt rendered around a document.

        Every document slot carries a fixed placeholder, so the result depends
        on the instructions, the schema text, and the document framing, but not
        on any one document.  The cache identity hashes it, which is what makes
        an unversioned prompt edit invalidate cached entries.
        """

        raise NotImplementedError

    def cache_identity(self, instance: Instance) -> dict[str, Any]:
        """Return the payload identifying this document for this extractor."""

        raise NotImplementedError

    def call_model(self, instance: Instance) -> Any:
        """Call the hosted model and return its raw output."""

        raise NotImplementedError

    def parse_output(self, raw_output: Any) -> tuple[dict[str, Any], bool]:
        """Return validated features and whether parsing succeeded."""

        raise NotImplementedError

    def model_error_payload(self, error: HostedResponseError) -> tuple[dict[str, Any], bool]:
        """Return a neutral representation for a provider-level failure.

        Structured extractors override their parser to return their schema's
        neutral vector for malformed output, so using ``None`` here preserves
        that shape for truncation and other fail-closed response errors.  The
        generic empty mapping is safe for representations with no fixed schema.
        """

        del error
        try:
            return self.parse_output(None)
        except Exception:  # noqa: BLE001 - failure paths must remain fail-closed.
            return {}, False

    def cache_metadata(
        self,
        instance: Instance,
        *,
        raw_output: Any,
        payload: dict[str, Any],
        parse_ok: bool,
    ) -> dict[str, Any]:
        """Return bounded provenance stored beside one cache entry."""

        del instance, raw_output, payload, parse_ok
        client = getattr(self, "client", None)
        metadata: dict[str, Any] = {}
        if client is not None:
            endpoint_kind = getattr(client, "endpoint_kind", None)
            endpoint_base_url = getattr(client, "base_url", None)
            if endpoint_kind is not None:
                metadata["endpoint_kind"] = str(endpoint_kind)
            if endpoint_base_url is not None:
                # A base URL is useful for distinguishing local deployments,
                # but credentials and response bodies never enter metadata.
                metadata["endpoint_base_url"] = redact_endpoint_url(endpoint_base_url)
            response_format_mode = getattr(client, "response_format_mode", None)
            if response_format_mode is not None:
                # This is especially important for vLLM: json_object means
                # the schema was prompt-only and must be audited downstream.
                metadata["response_format_mode"] = str(response_format_mode)
            if getattr(client, "schema_fallback_attempted", False):
                metadata["schema_fallback_attempted"] = True
                metadata["schema_fallback_max_retries"] = int(
                    getattr(client, "schema_fallback_max_retries", 0)
                )
            api_profile = getattr(client, "api_profile", None)
            if api_profile is not None:
                metadata["api_profile"] = str(api_profile)
                metadata["api_settings"] = copy.deepcopy(
                    dict(getattr(client, "api_settings", {}))
                )
        for name in ("max_retries", "timeout_seconds", "request_interval_seconds"):
            value = getattr(self, name, None)
            if value is not None:
                metadata[name] = value
        return metadata

    def cache_key(self, instance: Instance) -> str:
        """Return the cache key for one document."""

        return extraction_cache_key(self.cache_identity(instance))

    def cache_entry(self, instance: Instance) -> CacheEntry:
        """Return the cached entry for one document, computing it on a miss."""

        identity = self.cache_identity(instance)
        key = extraction_cache_key(identity)
        entry = self.cache_store.load_entry(key)
        if entry is not None:
            self.cache_store.note_extractor_id(entry, self.extractor_id)
            return entry
        self.cache_store.require_cached(self.extractor_id, [key])
        started = time.perf_counter()
        response_error: HostedResponseError | None = None
        response_evidence: dict[str, Any] | None = None
        try:
            raw_output = self.call_model(instance)
            candidate_evidence = getattr(raw_output, "response_evidence", None)
            if isinstance(candidate_evidence, Mapping):
                response_evidence = dict(candidate_evidence)
            # Injected clients and SDKs can return already-decoded mappings,
            # bypassing the strict textual JSON parser.  Keep one shared
            # finite-value boundary before task-specific validation.
            ensure_finite_json(raw_output)
        except NonFiniteJSONError as exc:
            response_error = HostedResponseError(
                "Extractor returned non-finite structured JSON",
                reason="non_finite_json",
                metadata={"path": exc.path, "value": repr(exc.value)},
            )
            raw_output = {
                "error": {
                    "type": type(exc).__name__,
                    "reason": response_error.reason,
                    "metadata": dict(response_error.metadata),
                }
            }
            payload, parse_ok = self.model_error_payload(response_error)
        except HostedResponseError as exc:
            # Provider truncation, malformed JSON, and missing output are
            # model-level failures.  Cache a neutral, parse-failed result so a
            # staged replay is deterministic and never retries a known-bad
            # response behind the user's back.
            response_error = exc
            response_evidence = dict(exc.response_evidence or {})
            raw_output = exc.raw_response
            if raw_output is None:
                raw_output = {
                    "error": {
                        "type": type(exc).__name__,
                        "reason": exc.reason,
                        "metadata": dict(exc.metadata),
                    }
                }
            payload, parse_ok = self.model_error_payload(exc)
        else:
            try:
                payload, parse_ok = self.parse_output(raw_output)
            except Exception:  # noqa: BLE001 - malformed outputs fail closed.
                raw_output = {"error": {"type": "parse_error"}}
                payload, parse_ok = self.model_error_payload(
                    HostedResponseError(
                        "Extractor parser rejected the model output",
                        reason="parse_error",
                    )
                )
        elapsed_seconds = time.perf_counter() - started
        metadata = self.cache_metadata(
            instance,
            raw_output=raw_output,
            payload=payload,
            parse_ok=parse_ok,
        )
        metadata = {
            **metadata,
            "status": "ok" if parse_ok else "failed",
        }
        if response_error is not None:
            metadata = {
                **metadata,
                "error_reason": response_error.reason,
                "error_metadata": dict(response_error.metadata),
            }
        if response_evidence:
            # Keep full provider envelopes and partial text in the private
            # extraction cache.  ``usage`` is copied to the top level because
            # pilot receipts intentionally report provider counts only when
            # the provider supplied them; absent fields remain absent.
            metadata["response_evidence"] = response_evidence
            if isinstance(response_evidence.get("usage"), Mapping):
                metadata["usage"] = dict(response_evidence["usage"])
        entry = CacheEntry(
            key=key,
            extractor_ids=[self.extractor_id],
            identity=identity,
            raw_output=raw_output,
            payload=payload,
            parse_ok=parse_ok,
            elapsed_seconds=elapsed_seconds,
            metadata=metadata,
        )
        self.cache_store.store_entry(entry)
        return entry

    def extract(self, instance: Instance) -> ExtractionRecord:
        entry = self.cache_entry(instance)
        return ExtractionRecord(
            instance_id=instance.instance_id,
            extractor_id=self.extractor_id,
            representation_kind=self.representation_kind,
            schema_version=self.schema_version,
            features=dict(entry.payload),
            raw_output_optional=entry.raw_output if self.record_raw_output else None,
            parse_ok=entry.parse_ok,
            cache_key=entry.key,
        )

    def extract_all(self, instances: list[Instance]) -> list[ExtractionRecord]:
        """Fail once for the whole split rather than on the first missing document."""

        self.cache_store.require_cached(
            self.extractor_id, [self.cache_key(instance) for instance in instances]
        )
        return [self.extract(instance) for instance in instances]
