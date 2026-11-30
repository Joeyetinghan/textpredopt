"""Hosted client implementations for Gemini, OpenAI, Anthropic, and Ollama."""

from __future__ import annotations

import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from base64 import b64encode
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from textpredopt.representations.structured_decoding_v1 import (
    VLLM_JSON_SCHEMA_V1,
    build_vllm_chat_body,
    decoding_identity,
    is_vllm_json_schema_v1,
)
from textpredopt.representations.json_utils import (
    NonFiniteJSONError,
    ensure_finite_json,
    strict_json_loads,
)

try:
    import ollama
except ImportError:  # pragma: no cover - exercised when env is missing optional deps.
    ollama = None


_RESPONSE_TEXT_PREFIX_CHARS = 1024
_USAGE_FIELD_NAMES = (
    "prompt_eval_count",
    "eval_count",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "input_tokens",
    "output_tokens",
    "input_token_count",
    "output_token_count",
)
_DURATION_FIELD_NAMES = (
    "total_duration",
    "load_duration",
    "prompt_eval_duration",
    "eval_duration",
    "latency_ms",
    "latency_seconds",
)

# Versioned, opt-in settings for the provider API pilot.  Keeping these values
# here gives the wire payload and the cache/request identity one source of
# truth.  A missing profile deliberately leaves the historical payloads
# untouched.
PROVIDER_API_PROFILE_V1 = "provider_api_60cell_v1"
_PROVIDER_API_PROFILE_MODELS = {
    "openai": "gpt-5.6-luna",
    "anthropic": "claude-haiku-4-5-20251001",
    "gemini": "gemini-3.1-flash-lite",
}
_PROVIDER_API_ENDPOINT_KINDS = {
    "openai": "openai_responses",
    "anthropic": "anthropic_messages",
    "gemini": "gemini_generate_content",
}
_PROVIDER_API_PROFILE_SETTINGS: dict[str, dict[str, Any]] = {
    "openai": {
        "reasoning_effort": "max",
        "temperature": None,
        "top_p": None,
        "max_output_tokens": 25000,
        "tools": [],
        "store": False,
        "structured_output": "text.format json_schema strict=true",
    },
    "anthropic": {
        "anthropic_version": "2023-06-01",
        "temperature": 0.0,
        "top_p": None,
        "thinking": None,
        "max_tokens": 25000,
        "tools": [],
        "structured_output": "output_config.format json_schema",
    },
    "gemini": {
        "temperature": 0.0,
        "thinking_level": "minimal",
        "maxOutputTokens": 25000,
        "tools": [],
        "structured_output": "responseMimeType application/json + responseJsonSchema",
    },
}

# The isolated Qwen v3 pilot opts into this stricter native Ollama completion
# contract.  ``None`` remains the historical default for all other Ollama
# callers, whose SDK fixtures and legacy servers may omit completion status.
OLLAMA_COMPLETION_STATUS_POLICY_V1 = "ollama_done_true_stop_v1"


def _resolved_api_profile(
    provider: str,
    api_profile: str | None,
    api_settings: Mapping[str, Any] | None,
) -> tuple[str | None, dict[str, Any]]:
    """Resolve and validate one versioned provider API profile.

    Profile settings are deliberately strict.  A malformed or mismatched
    profile is a configuration error before dispatch; it must never be turned
    into a retryable provider/parse failure.
    """

    supplied = dict(api_settings or {})
    if api_profile is None:
        if supplied:
            raise ValueError("api_settings requires an explicit api_profile")
        return None, {}
    profile = str(api_profile)
    if profile != PROVIDER_API_PROFILE_V1:
        raise ValueError(f"Unsupported hosted api_profile: {profile!r}")
    provider_key = str(provider).strip().lower()
    if provider_key == "claude":
        provider_key = "anthropic"
    expected = _PROVIDER_API_PROFILE_SETTINGS.get(provider_key)
    if expected is None:
        raise ValueError(
            f"api_profile {profile!r} is unsupported for provider {provider_key!r}"
        )
    unknown = sorted(set(supplied).difference(expected))
    if unknown:
        raise ValueError(
            f"api_settings contains unsupported {provider_key} fields: {unknown}"
        )
    for key, value in supplied.items():
        if value != expected[key]:
            raise ValueError(
                f"api_settings[{key!r}]={value!r} does not match the "
                f"{profile} {provider_key} setting {expected[key]!r}"
            )
    # Deep-copy the list-valued tools setting so callers cannot mutate the
    # identity after construction.
    resolved = {
        key: (list(value) if isinstance(value, list) else value)
        for key, value in expected.items()
    }
    return profile, resolved


def hosted_request_identity(
    provider: str,
    *,
    api_profile: str | None = None,
    api_settings: Mapping[str, Any] | None = None,
    response_format: str | None = None,
) -> dict[str, Any]:
    """Return versioned API settings for cache/request identities.

    Legacy callers receive an empty mapping, preserving their historical
    identity shape.  Opt-in callers receive the complete resolved settings,
    including fields whose wire value is ``null``.  The opt-in
    ``vllm_json_schema_v1`` decoding mode adds ``structured_decoding``; every
    other ``response_format`` leaves the identity unchanged.
    """

    extra = decoding_identity(response_format)
    profile, settings = _resolved_api_profile(provider, api_profile, api_settings)
    if profile is None:
        return extra
    provider_key = str(provider).strip().lower()
    if provider_key == "claude":
        provider_key = "anthropic"
    return {
        "api_profile": profile,
        "api_settings": settings,
        "endpoint_kind": _PROVIDER_API_ENDPOINT_KINDS[provider_key],
        **extra,
    }


def _validate_profile_model(provider: str, api_profile: str | None, model: str) -> None:
    """Reject a profile/model mismatch before a provider request is sent."""

    if api_profile is None:
        return
    provider_key = str(provider).strip().lower()
    if provider_key == "claude":
        provider_key = "anthropic"
    expected = _PROVIDER_API_PROFILE_MODELS[provider_key]
    if str(model) != expected:
        raise ValueError(
            f"{api_profile} requires model {expected!r} for {provider_key}; "
            f"received {model!r}"
        )


def _validate_returned_profile_model(
    provider: str,
    api_profile: str | None,
    requested_model: str,
    response: Any,
    response_evidence: Mapping[str, Any],
) -> None:
    """Fail closed when a completed profile response lacks/changes model ID."""

    if api_profile is None:
        return
    returned = None
    for name in ("model", "modelVersion", "model_version"):
        value = _read_field(response, name)
        if value is not None:
            returned = str(value)
            break
    if returned is None:
        raise HostedResponseError(
            "Hosted profile response omitted its returned model identity",
            reason="model_identity_missing",
            raw_response=response,
            response_evidence=response_evidence,
        )
    if returned != str(requested_model):
        raise HostedResponseError(
            "Hosted profile response returned a different model identity",
            reason="model_identity_mismatch",
            metadata={"requested_model": str(requested_model), "returned_model": returned},
            raw_response=response,
            response_evidence=response_evidence,
        )


def _json_safe(value: Any, *, _seen: set[int] | None = None) -> Any:
    """Convert a provider response into a finite, cache-serializable value.

    Native SDK responses are often Pydantic/dataclass objects and malformed
    transport fixtures may be bytes.  The audit record must retain those
    values without allowing an opaque SDK object or a non-JSON float to make
    the cache write fail.  Bytes are represented losslessly as base64.
    """

    seen = _seen if _seen is not None else set()
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"non_finite": repr(value)}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {
            "encoding": "base64",
            "data": b64encode(bytes(value)).decode("ascii"),
        }
    object_id = id(value)
    if object_id in seen:
        return "<recursive-response>"
    seen.add(object_id)
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(nested, _seen=seen)
            for key, nested in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_json_safe(nested, _seen=seen) for nested in value]
    for method_name in ("model_dump", "dict"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                return _json_safe(method(), _seen=seen)
            except (TypeError, ValueError):
                pass
    attributes = getattr(value, "__dict__", None)
    if isinstance(attributes, Mapping):
        return _json_safe(attributes, _seen=seen)
    return repr(value)


def _response_evidence(response: Any, text: str = "") -> dict[str, Any]:
    """Build request-scoped provider evidence before output validation."""

    evidence: dict[str, Any] = {"raw_response": _json_safe(response)}
    transport_evidence = getattr(response, "transport_evidence", None)
    if isinstance(transport_evidence, Mapping):
        # ``_post_json`` attaches this private, request-scoped record to a
        # dict subclass.  Keeping it outside the wire mapping avoids changing
        # the provider response while ensuring client timing/status survive
        # parsing failures and successful extraction alike.
        evidence.update(copy_mapping(transport_evidence))
    if text:
        evidence["response_text_prefix"] = text[:_RESPONSE_TEXT_PREFIX_CHARS]
    usage: dict[str, Any] = {}
    durations: dict[str, Any] = {}
    for name in _USAGE_FIELD_NAMES:
        value = _read_field(response, name)
        if value is not None:
            usage[name] = _json_safe(value)
    for name in _DURATION_FIELD_NAMES:
        value = _read_field(response, name)
        if value is not None:
            durations[name] = _json_safe(value)
    # Official API responses nest usage under ``usage`` (OpenAI/Anthropic) or
    # ``usageMetadata`` (Gemini).  Preserve the provider mapping and expose a
    # small canonical set used by the budget reconciler, while keeping the
    # historical flat Ollama evidence unchanged.
    nested_usage = _read_field(response, "usage")
    if nested_usage is not None:
        safe_nested_usage = _json_safe(nested_usage)
        if isinstance(safe_nested_usage, Mapping):
            evidence["provider_usage"] = dict(safe_nested_usage)
            for name, value in safe_nested_usage.items():
                usage.setdefault(str(name), value)
            for source, target in (
                ("prompt_tokens", "input_tokens"),
                ("input_tokens", "input_tokens"),
                ("completion_tokens", "output_tokens"),
                ("output_tokens", "output_tokens"),
                ("total_tokens", "total_tokens"),
            ):
                if source in safe_nested_usage:
                    usage.setdefault(target, safe_nested_usage[source])
            details = safe_nested_usage.get("output_tokens_details")
            if isinstance(details, Mapping) and "reasoning_tokens" in details:
                usage.setdefault("reasoning_tokens", details["reasoning_tokens"])
            input_details = safe_nested_usage.get("input_tokens_details")
            if isinstance(input_details, Mapping) and "cached_tokens" in input_details:
                usage.setdefault("cached_input_tokens", input_details["cached_tokens"])
            for source, target in (
                ("cache_read_input_tokens", "cached_input_tokens"),
                ("cache_creation_input_tokens", "cache_creation_input_tokens"),
            ):
                if source in safe_nested_usage:
                    usage.setdefault(target, safe_nested_usage[source])
    usage_metadata = _read_field(response, "usageMetadata")
    if usage_metadata is not None:
        safe_metadata = _json_safe(usage_metadata)
        if isinstance(safe_metadata, Mapping):
            evidence["provider_usage_metadata"] = dict(safe_metadata)
            for source, target in (
                ("promptTokenCount", "input_tokens"),
                ("cachedContentTokenCount", "cached_input_tokens"),
                ("candidatesTokenCount", "output_tokens"),
                ("thoughtsTokenCount", "reasoning_tokens"),
                ("totalTokenCount", "total_tokens"),
            ):
                if source in safe_metadata:
                    usage[target] = safe_metadata[source]
    if usage:
        evidence["usage"] = usage
    if durations:
        evidence["durations"] = durations
    for name in ("done_reason", "finish_reason", "finishReason", "stop_reason"):
        value = _read_field(response, name)
        if value is not None:
            evidence["finish_reason"] = _json_safe(value)
            break
    for name in ("model", "modelVersion", "model_version"):
        value = _read_field(response, name)
        if value is not None:
            evidence["returned_model_id"] = _json_safe(value)
            break
    return evidence


def copy_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    """Copy small evidence mappings without importing ``copy`` globally."""

    return {str(key): _json_safe(nested) for key, nested in value.items()}


class _HostedHTTPResponse(dict[str, Any]):
    """Decoded HTTP JSON plus request-local transport evidence."""

    def __init__(
        self, payload: Mapping[str, Any], *, transport_evidence: Mapping[str, Any]
    ) -> None:
        super().__init__(payload)
        self.transport_evidence = copy_mapping(transport_evidence)


def _http_header_value(headers: Any, name: str) -> str | None:
    """Read one non-secret HTTP header for request evidence."""

    if headers is None:
        return None
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    try:
        value = getter(name)
    except (AttributeError, KeyError, TypeError):
        return None
    if value is None:
        return None
    return str(value)


def _http_status_code(response: Any) -> int | None:
    """Return a response status without depending on one urllib test double."""

    value = getattr(response, "status", None)
    if value is None:
        getcode = getattr(response, "getcode", None)
        if callable(getcode):
            try:
                value = getcode()
            except (AttributeError, OSError, TypeError):
                value = None
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _http_transport_evidence(
    *,
    started_at: float,
    attempts: int,
    status: int | None = None,
    headers: Any = None,
    error: BaseException | None = None,
    endpoint: str | None = None,
) -> dict[str, Any]:
    """Build bounded transport evidence before provider output parsing."""

    evidence: dict[str, Any] = {
        "client_elapsed_seconds": max(0.0, float(time.perf_counter() - started_at)),
        "http_attempts": int(attempts),
    }
    if status is not None:
        evidence["http_status"] = int(status)
    content_type = _http_header_value(headers, "Content-Type")
    if content_type is not None:
        evidence["http_content_type"] = content_type
    if error is not None:
        evidence["transport_error_type"] = type(error).__name__
    if endpoint is not None:
        evidence["endpoint"] = redact_endpoint_url(endpoint)
    return evidence


def _http_body_evidence(
    raw_body: Any,
    transport_evidence: Mapping[str, Any],
) -> dict[str, Any]:
    """Keep the exact response body beside parsed/raw response evidence."""

    evidence = _response_evidence(raw_body)
    evidence["http_raw_body"] = _json_safe(raw_body)
    evidence.update(copy_mapping(transport_evidence))
    return evidence


class HostedJSONResult(dict[str, Any]):
    """Parsed JSON payload with request-local provider evidence.

    A ``dict`` subclass keeps existing extractor/client callers compatible
    while preventing a shared ``last_response`` slot from mixing concurrent
    requests.  The attributes are copied into the private cache/trace by the
    caller that owns this request.
    """

    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        response_evidence: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(payload)
        self.response_evidence = dict(response_evidence or {})


class HostedResponseError(RuntimeError):
    """A provider returned a response that cannot be used as model output.

    ``reason`` and ``metadata`` remain small and structured.  If the provider
    returned a response, its request-local evidence is retained separately so
    a run fails closed without turning a partial response into a forecast.
    """

    def __init__(
        self,
        message: str,
        *,
        reason: str,
        metadata: Mapping[str, Any] | None = None,
        raw_response: Any = None,
        response_evidence: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = str(reason)
        self.metadata = dict(metadata or {})
        self.raw_response = _json_safe(raw_response) if raw_response is not None else None
        self.response_evidence = dict(response_evidence or {})
        if raw_response is not None and not self.response_evidence:
            self.response_evidence = _response_evidence(raw_response)


def redact_endpoint_url(value: Any) -> str:
    """Return a URL suitable for bounded provenance metadata.

    Base URLs are operator metadata, but query strings and userinfo commonly
    carry API keys or bearer credentials.  Keep the scheme, host, port, and
    path needed to identify a local deployment while dropping those fields.
    """

    raw = str(value)
    try:
        parts = urlsplit(raw)
        hostname = parts.hostname
        if hostname is None:
            # A relative or malformed URL can leave credentials in ``path``
            # (for example ``user:secret@host/v1``).  Returning the path here
            # would defeat the purpose of this helper, so use the opaque
            # marker used by the exception path instead.
            return "<redacted-url>"
        host = hostname
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        try:
            port = parts.port
        except ValueError:
            port = None
        if port is not None:
            host = f"{host}:{port}"
        return urlunsplit((parts.scheme, host, parts.path, "", ""))
    except (TypeError, ValueError):
        # A malformed deployment URL should never make a cache write fail, and
        # returning the opaque marker avoids copying a possible secret.
        return "<redacted-url>"


def _read_field(response: Any, key: str) -> Any:
    """Read a field from a dict, SDK object, or mapping-like test double."""

    if isinstance(response, Mapping):
        return response.get(key)
    value = getattr(response, key, None)
    if value is not None:
        return value
    try:
        return response[key]
    except (KeyError, TypeError, IndexError):
        return None


def _text_from_content(content: Any) -> str:
    """Extract text from OpenAI/Ollama content parts without guessing prose."""

    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes, bytearray)):
        return "".join(_text_from_content(part) for part in content)
    if isinstance(content, Mapping) or content is not None:
        value = _read_field(content, "text")
        if isinstance(value, str):
            return value
        if isinstance(value, Mapping) or value is not None:
            nested = _read_field(value, "value")
            if isinstance(nested, str):
                return nested
        value = _read_field(content, "content")
        if value is not None:
            return _text_from_content(value)
    return ""


def _json_object_from_text(
    text: str,
    *,
    provider: str,
    response: Any = None,
) -> HostedJSONResult:
    """Parse one provider text part, rejecting malformed/non-object replies."""

    evidence = _response_evidence(response, text) if response is not None else {}

    try:
        parsed = strict_json_loads(text)
    except NonFiniteJSONError as exc:
        raise HostedResponseError(
            f"{provider} returned non-finite JSON",
            reason="non_finite_json",
            metadata={"path": exc.path, "value": repr(exc.value)},
            raw_response=response,
            response_evidence=evidence,
        ) from exc
    except (TypeError, ValueError) as exc:
        raise HostedResponseError(
            f"{provider} returned invalid JSON",
            reason="invalid_json",
            metadata={"text_chars": len(text)},
            raw_response=response,
            response_evidence=evidence,
        ) from exc
    if not isinstance(parsed, dict):
        raise HostedResponseError(
            f"{provider} returned JSON of type {type(parsed).__name__}, expected object",
            reason="json_not_object",
            metadata={"json_type": type(parsed).__name__},
            raw_response=response,
            response_evidence=evidence,
        )
    try:
        ensure_finite_json(parsed)
    except NonFiniteJSONError as exc:
        raise HostedResponseError(
            f"{provider} returned non-finite JSON",
            reason="non_finite_json",
            metadata={"path": exc.path, "value": repr(exc.value)},
            raw_response=response,
            response_evidence=evidence,
        ) from exc
    return HostedJSONResult(parsed, response_evidence=evidence)


def _validated_vector(values: Any, *, provider: str) -> list[float]:
    """Validate one embedding vector before it enters a representation."""

    if values is None or isinstance(values, (str, bytes, bytearray, Mapping)):
        raise HostedResponseError(
            f"{provider} embedding response did not contain a vector",
            reason="missing_embedding",
        )
    try:
        output = [float(item) for item in values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise HostedResponseError(
            f"{provider} embedding response contained a non-numeric vector",
            reason="invalid_embedding",
        ) from exc
    if not output:
        raise HostedResponseError(
            f"{provider} embedding response contained an empty vector",
            reason="missing_embedding",
        )
    if not all(math.isfinite(item) for item in output):
        raise HostedResponseError(
            f"{provider} embedding response contained a non-finite vector",
            reason="invalid_embedding",
        )
    return output


def _response_incomplete(response: Any) -> tuple[str, dict[str, Any]] | None:
    """Return a structured reason when a generation was cut off."""

    status = _read_field(response, "status")
    if isinstance(status, str) and status.lower() in {
        "incomplete",
        "failed",
        "cancelled",
        "in_progress",
        "queued",
    }:
        details = _read_field(response, "incomplete_details")
        reason = _read_field(details, "reason") if details is not None else None
        normalized_reason = (
            str(reason).strip().lower()
            if isinstance(reason, str) and reason.strip()
            else status.lower()
        )
        return normalized_reason, {
            "status": status,
            "incomplete_reason": reason,
        }
    done_reason = _read_field(response, "done_reason")
    if isinstance(done_reason, str) and done_reason.lower() in {
        "length",
        "max_tokens",
        "max_output_tokens",
        "limit",
        "safety",
        "content_filter",
        "blocked",
        "refusal",
        "recitation",
        "blocklist",
        "prohibited_content",
        "spii",
    }:
        return done_reason.lower(), {"done_reason": done_reason}
    finish_reason = _read_field(response, "finish_reason")
    if isinstance(finish_reason, str) and finish_reason.lower() in {
        "length",
        "max_tokens",
        "max_output_tokens",
        "limit",
        "safety",
        "content_filter",
        "blocked",
        "refusal",
        "recitation",
        "blocklist",
        "prohibited_content",
        "spii",
    }:
        return finish_reason.lower(), {"finish_reason": finish_reason}
    done = _read_field(response, "done")
    if done is False:
        return "stream_incomplete", {"done": False}
    return None


def _generation_failure_reason(reason: str) -> str:
    """Map a provider status to the bounded failure class we record."""

    if reason in {"failed", "cancelled"}:
        return "provider_error"
    if reason in {
        "safety",
        "content_filter",
        "blocked",
        "refusal",
        "recitation",
        "blocklist",
        "prohibited_content",
        "spii",
    }:
        return "provider_refusal"
    return "truncated"


def load_env_file(path: str | Path = ".env") -> None:
    """Set missing environment variables from a KEY=VALUE file; absent files are ignored."""
    env_path = Path(path)
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class HostedClient(ABC):
    #: Stable semantic label used in cache/run provenance.  It describes the
    #: wire contract, not a host name or an API key.
    """Abstract client for a hosted or local LLM endpoint."""
    endpoint_kind = "hosted"

    def __init__(
        self,
        api_key: str | None,
        max_retries: int = 0,
        timeout_seconds: int = 30,
        request_interval_seconds: float = 0.0,
        retry_base_seconds: float = 2.0,
        retry_max_seconds: float = 300.0,
        api_profile: str | None = None,
        api_settings: Mapping[str, Any] | None = None,
    ) -> None:
        if int(max_retries) != max_retries or int(max_retries) < 0:
            raise ValueError("max_retries must be a non-negative integer")
        if not math.isfinite(float(timeout_seconds)) or float(timeout_seconds) <= 0.0:
            raise ValueError("timeout_seconds must be finite and positive")
        if not math.isfinite(float(request_interval_seconds)) or float(request_interval_seconds) < 0.0:
            raise ValueError("request_interval_seconds must be finite and non-negative")
        if not math.isfinite(float(retry_base_seconds)) or float(retry_base_seconds) < 0.0:
            raise ValueError("retry_base_seconds must be finite and non-negative")
        if not math.isfinite(float(retry_max_seconds)) or float(retry_max_seconds) < 0.0:
            raise ValueError("retry_max_seconds must be finite and non-negative")
        self.api_key = api_key
        self.max_retries = int(max_retries)
        self.timeout_seconds = float(timeout_seconds)
        self.request_interval_seconds = float(request_interval_seconds)
        self.retry_base_seconds = float(retry_base_seconds)
        self.retry_max_seconds = max(self.retry_base_seconds, float(retry_max_seconds))
        self._last_request_at = 0.0
        self.api_profile: str | None = None
        self.api_settings: dict[str, Any] = {}

    def _configure_api_profile(
        self,
        provider: str,
        api_profile: str | None,
        api_settings: Mapping[str, Any] | None,
    ) -> None:
        profile, settings = _resolved_api_profile(
            provider, api_profile, api_settings
        )
        if profile is not None and self.max_retries != 0:
            raise ValueError(
                f"{profile} requires max_retries=0; received {self.max_retries}"
            )
        self.api_profile, self.api_settings = profile, settings

    def _wait_for_request_slot(self) -> None:
        if self.request_interval_seconds <= 0.0:
            return
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.request_interval_seconds - elapsed
        if remaining > 0.0:
            time.sleep(remaining)

    @staticmethod
    def _retry_after_seconds(headers: Any) -> float | None:
        raw_value = headers.get("Retry-After") if headers is not None else None
        if raw_value is None:
            return None
        try:
            return max(0.0, float(raw_value))
        except (TypeError, ValueError):
            return None

    def _backoff_seconds(self, attempt: int, headers: Any = None) -> float:
        retry_after = self._retry_after_seconds(headers)
        if retry_after is not None:
            return min(self.retry_max_seconds, retry_after)
        return min(self.retry_max_seconds, self.retry_base_seconds * (2.0**attempt))

    @staticmethod
    def _is_retryable_http(code: int) -> bool:
        return code in {408, 409, 425, 429, 500, 502, 503, 504}

    def _post_json(self, url: str, payload: dict[str, Any], headers: dict[str, str]) -> dict[str, Any]:
        started_at = time.perf_counter()
        try:
            encoded_payload = json.dumps(payload, allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise HostedResponseError(
                "Hosted API request payload was not valid JSON",
                reason="invalid_request",
                metadata={"error_type": type(exc).__name__},
            ) from exc
        request = urllib.request.Request(
            url=url,
            data=encoded_payload,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        last_error: Exception | None = None
        attempts = 0
        for attempt in range(self.max_retries + 1):
            attempts = attempt + 1
            self._wait_for_request_slot()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                    self._last_request_at = time.monotonic()
                    raw_body = response.read()
                    transport_evidence = _http_transport_evidence(
                        started_at=started_at,
                        attempts=attempts,
                        status=_http_status_code(response),
                        headers=getattr(response, "headers", None),
                    )
                    parsed: Any = None
                    try:
                        parsed = strict_json_loads(raw_body.decode("utf-8"))
                        ensure_finite_json(parsed)
                    except NonFiniteJSONError as exc:
                        raise HostedResponseError(
                            "Hosted API returned non-finite JSON",
                            reason="non_finite_json",
                            metadata={"path": exc.path, "value": repr(exc.value)},
                            raw_response=parsed if parsed is not None else raw_body,
                            response_evidence=_http_body_evidence(
                                raw_body, transport_evidence
                            ),
                        ) from exc
                    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                        raise HostedResponseError(
                            "Hosted API returned invalid JSON",
                            reason="invalid_response",
                            metadata={"error_type": type(exc).__name__},
                            raw_response=raw_body,
                            response_evidence=_http_body_evidence(
                                raw_body, transport_evidence
                            ),
                        ) from exc
                    if not isinstance(parsed, Mapping):
                        raise HostedResponseError(
                            "Hosted API returned a non-object JSON response",
                            reason="invalid_response",
                            metadata={"json_type": type(parsed).__name__},
                            raw_response=parsed,
                            response_evidence=_http_body_evidence(
                                raw_body, transport_evidence
                            ),
                        )
                    return _HostedHTTPResponse(
                        dict(parsed), transport_evidence=transport_evidence
                    )
            except urllib.error.HTTPError as exc:
                last_error = exc
                self._last_request_at = time.monotonic()
                if attempt >= self.max_retries or not self._is_retryable_http(exc.code):
                    break
                sleep_seconds = self._backoff_seconds(attempt, exc.headers)
                print(
                    f"Hosted API HTTP {exc.code}; retrying in {sleep_seconds:.1f}s "
                    f"(attempt {attempt + 1}/{self.max_retries})",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(sleep_seconds)
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                last_error = exc
                self._last_request_at = time.monotonic()
                if attempt >= self.max_retries:
                    break
                sleep_seconds = self._backoff_seconds(attempt)
                print(
                    f"Hosted API request error; retrying in {sleep_seconds:.1f}s "
                    f"(attempt {attempt + 1}/{self.max_retries}; "
                    f"error_type={type(exc).__name__})",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(sleep_seconds)
        if isinstance(last_error, urllib.error.HTTPError):
            raw_response: Any = None
            try:
                body = last_error.read()
            except Exception:  # noqa: BLE001 - error bodies are best-effort evidence.
                body = b""
            if body:
                try:
                    raw_response = strict_json_loads(body.decode("utf-8"))
                    ensure_finite_json(raw_response)
                except Exception:  # noqa: BLE001 - preserve the opaque body safely.
                    raw_response = body
            if raw_response is None:
                raw_response = {"http_status": int(last_error.code)}
            transport_evidence = _http_transport_evidence(
                started_at=started_at,
                attempts=attempts,
                status=int(last_error.code),
                headers=last_error.headers,
            )
            response_evidence = _http_body_evidence(body, transport_evidence)
            # Keep the parsed error object (when available) and the original
            # bytes as separate fields; parsing must never erase wire evidence.
            response_evidence["raw_response"] = _json_safe(raw_response)
            http_reason = getattr(last_error, "reason", None)
            if http_reason is not None:
                response_evidence["http_reason"] = str(http_reason)
            raise HostedResponseError(
                "Hosted API request failed",
                reason="provider_error",
                metadata={
                    "http_status": int(last_error.code),
                    "attempts": attempts,
                },
                raw_response=raw_response,
                response_evidence=response_evidence,
            ) from last_error
        transport_evidence = _http_transport_evidence(
            started_at=started_at,
            attempts=attempts,
            error=last_error,
            endpoint=url,
        )
        raise HostedResponseError(
            "Hosted API request failed",
            reason="transport_error",
            metadata={
                "error_type": type(last_error).__name__ if last_error is not None else "unknown",
                "attempts": attempts,
            },
            response_evidence=transport_evidence,
        ) from last_error

    @abstractmethod
    def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
        raise NotImplementedError

    @abstractmethod
    def extract_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
    ) -> dict[str, Any]:
        raise NotImplementedError


class GeminiHostedClient(HostedClient):
    """Client for the Gemini generateContent endpoint."""
    endpoint_kind = "gemini_generate_content"

    def __init__(
        self,
        api_key: str,
        max_retries: int = 0,
        timeout_seconds: int = 30,
        request_interval_seconds: float = 0.0,
        retry_base_seconds: float = 2.0,
        retry_max_seconds: float = 300.0,
        api_profile: str | None = None,
        api_settings: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            request_interval_seconds=request_interval_seconds,
            retry_base_seconds=retry_base_seconds,
            retry_max_seconds=retry_max_seconds,
        )
        self._configure_api_profile("gemini", api_profile, api_settings)
        self.base_url = "https://generativelanguage.googleapis.com/v1beta"

    def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
        payload: dict[str, Any] = {
            "model": f"models/{model}" if not model.startswith("models/") else model,
            "content": {"parts": [{"text": text}]},
            "taskType": "SEMANTIC_SIMILARITY",
        }
        if output_dimensionality is not None:
            payload["outputDimensionality"] = int(output_dimensionality)
        response = self._post_json(
            url=f"{self.base_url}/{payload['model']}:embedContent",
            payload=payload,
            headers={"x-goog-api-key": self.api_key},
        )
        error = _read_field(response, "error")
        if error:
            raise HostedResponseError(
                "Gemini embedding returned an error",
                reason="provider_error",
                metadata={"error_type": str(_read_field(error, "status") or "unknown")},
            )
        embedding = _read_field(response, "embedding")
        return _validated_vector(
            _read_field(embedding, "values"), provider="Gemini"
        )

    def extract_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
    ) -> dict[str, Any]:
        _validate_profile_model("gemini", self.api_profile, model)
        model_name = f"models/{model}" if not model.startswith("models/") else model
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": float(temperature),
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            },
        }
        if self.api_profile is not None:
            generation_config = payload["generationConfig"]
            generation_config["temperature"] = float(self.api_settings["temperature"])
            generation_config["thinkingConfig"] = {
                "thinkingLevel": str(self.api_settings["thinking_level"])
            }
            generation_config["maxOutputTokens"] = int(
                self.api_settings["maxOutputTokens"]
            )
        response = self._post_json(
            url=f"{self.base_url}/{model_name}:generateContent",
            payload=payload,
            headers={"x-goog-api-key": self.api_key},
        )
        response_evidence = _response_evidence(response)
        error = _read_field(response, "error")
        if error:
            raise HostedResponseError(
                "Gemini generation returned an error",
                reason="provider_error",
                metadata={"error_type": str(_read_field(error, "status") or "unknown")},
                raw_response=response,
                response_evidence=response_evidence,
            )
        incomplete = _response_incomplete(response)
        if incomplete is not None:
            reason, metadata = incomplete
            raise HostedResponseError(
                f"Gemini generation ended before completion ({reason})",
                reason=_generation_failure_reason(reason),
                metadata=metadata,
                raw_response=response,
                response_evidence=response_evidence,
            )
        _validate_returned_profile_model(
            "gemini", self.api_profile, model, response, response_evidence
        )
        candidates = _read_field(response, "candidates") or []
        if not candidates:
            raise HostedResponseError(
                "Gemini response did not contain candidates",
                reason="missing_output",
                raw_response=response,
                response_evidence=response_evidence,
            )
        candidate = candidates[0]
        candidate_reason = _read_field(candidate, "finishReason") or _read_field(
            candidate, "finish_reason"
        )
        if isinstance(candidate_reason, str):
            normalized_candidate_reason = candidate_reason.strip().upper()
            if normalized_candidate_reason in {"MAX_TOKENS", "LENGTH"}:
                raise HostedResponseError(
                    "Gemini generation ended at its output limit",
                    reason="truncated",
                    metadata={"finish_reason": candidate_reason},
                    raw_response=response,
                    response_evidence=response_evidence,
                )
            if self.api_profile is not None:
                if normalized_candidate_reason in {
                    "SAFETY",
                    "RECITATION",
                    "BLOCKLIST",
                    "PROHIBITED_CONTENT",
                    "SPII",
                }:
                    raise HostedResponseError(
                        "Gemini generation was refused by the provider",
                        reason="provider_refusal",
                        metadata={"finish_reason": candidate_reason},
                        raw_response=response,
                        response_evidence=response_evidence,
                    )
                if normalized_candidate_reason != "STOP":
                    raise HostedResponseError(
                        "Gemini generation ended with an unsupported status",
                        reason="provider_error",
                        metadata={"finish_reason": candidate_reason},
                        raw_response=response,
                        response_evidence=response_evidence,
                    )
        elif self.api_profile is not None:
            raise HostedResponseError(
                "Gemini profile response omitted its finish status",
                reason="provider_status_missing",
                raw_response=response,
                response_evidence=response_evidence,
            )
        content = _read_field(candidate, "content") or {}
        parts = _read_field(content, "parts") or []
        text = _text_from_content(parts)
        if not text.strip():
            raise HostedResponseError(
                "Gemini response did not contain text output",
                reason="missing_output",
                raw_response=response,
                response_evidence=_response_evidence(response, text),
            )
        return _json_object_from_text(text, provider="Gemini", response=response)


class AnthropicHostedClient(HostedClient):
    """Anthropic Messages client with opt-in strict structured output."""

    endpoint_kind = "anthropic_messages"

    def __init__(
        self,
        api_key: str,
        max_retries: int = 0,
        timeout_seconds: int = 30,
        base_url: str = "https://api.anthropic.com/v1",
        request_interval_seconds: float = 0.0,
        retry_base_seconds: float = 2.0,
        retry_max_seconds: float = 300.0,
        anthropic_version: str = "2023-06-01",
        api_profile: str | None = None,
        api_settings: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            request_interval_seconds=request_interval_seconds,
            retry_base_seconds=retry_base_seconds,
            retry_max_seconds=retry_max_seconds,
        )
        self._configure_api_profile("anthropic", api_profile, api_settings)
        self.base_url = base_url.rstrip("/")
        if self.api_profile is not None and str(anthropic_version) != str(
            self.api_settings["anthropic_version"]
        ):
            raise ValueError(
                "anthropic_version does not match provider_api_60cell_v1"
            )
        self.anthropic_version = (
            str(self.api_settings["anthropic_version"])
            if self.api_profile is not None
            else str(anthropic_version)
        )
        if not self.anthropic_version:
            raise ValueError("anthropic_version must be non-empty")

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,
            "anthropic-version": self.anthropic_version,
        }

    def embed(
        self, *, text: str, model: str, output_dimensionality: int | None = None
    ) -> list[float]:
        del text, model, output_dimensionality
        raise HostedResponseError(
            "Anthropic Messages does not provide an embedding operation",
            reason="unsupported_operation",
        )

    def extract_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
    ) -> dict[str, Any]:
        _validate_profile_model("anthropic", self.api_profile, model)
        schema_instruction = json.dumps(schema, sort_keys=True)
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 1024,
            "temperature": float(temperature),
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Return one JSON object only. "
                        f"Follow this JSON schema exactly: {schema_instruction}\n\n{prompt}"
                    ),
                }
            ],
        }
        if self.api_profile is not None:
            payload["temperature"] = float(self.api_settings["temperature"])
            payload["max_tokens"] = int(self.api_settings["max_tokens"])
            # The profile intentionally sends no tools, top_p, or thinking
            # controls.  The strict output contract is explicit and versioned.
            payload["output_config"] = {
                "format": {
                    "type": "json_schema",
                    "schema": schema,
                }
            }
        response = self._post_json(
            url=f"{self.base_url}/messages",
            payload=payload,
            headers=self._headers(),
        )
        response_evidence = _response_evidence(response)
        error = _read_field(response, "error")
        if error:
            raise HostedResponseError(
                "Anthropic Messages API returned an error",
                reason="provider_error",
                metadata={
                    "error_type": str(_read_field(error, "type") or "unknown")
                },
                raw_response=response,
                response_evidence=response_evidence,
            )
        incomplete = _response_incomplete(response)
        stop_reason = _read_field(response, "stop_reason")
        if incomplete is None and isinstance(stop_reason, str):
            normalized_stop_reason = stop_reason.strip().lower()
            if normalized_stop_reason in {"max_tokens", "length", "limit"}:
                incomplete = (normalized_stop_reason, {"stop_reason": stop_reason})
        if incomplete is not None:
            reason, metadata = incomplete
            raise HostedResponseError(
                f"Anthropic generation ended before completion ({reason})",
                reason=_generation_failure_reason(reason),
                metadata=metadata,
                raw_response=response,
                response_evidence=response_evidence,
            )
        if self.api_profile is not None:
            if not isinstance(stop_reason, str) or not stop_reason.strip():
                raise HostedResponseError(
                    "Anthropic profile response omitted its stop status",
                    reason="provider_status_missing",
                    raw_response=response,
                    response_evidence=response_evidence,
                )
            normalized_stop_reason = stop_reason.strip().lower()
            if normalized_stop_reason in {
                "refusal",
                "safety",
                "content_filter",
                "blocked",
            }:
                raise HostedResponseError(
                    "Anthropic generation was refused by the provider",
                    reason="provider_refusal",
                    metadata={"stop_reason": stop_reason},
                    raw_response=response,
                    response_evidence=response_evidence,
                )
            if normalized_stop_reason != "end_turn":
                raise HostedResponseError(
                    "Anthropic generation ended with an unsupported status",
                    reason="provider_error",
                    metadata={"stop_reason": stop_reason},
                    raw_response=response,
                    response_evidence=response_evidence,
                )
        _validate_returned_profile_model(
            "anthropic", self.api_profile, model, response, response_evidence
        )
        content = _read_field(response, "content") or []
        text = _text_from_content(content)
        if not text.strip():
            raise HostedResponseError(
                "Anthropic Messages response did not contain text output",
                reason="missing_output",
                raw_response=response,
                response_evidence=_response_evidence(response, text),
            )
        return _json_object_from_text(text, provider="Anthropic Messages", response=response)


class OpenAIHostedClient(HostedClient):
    """Official OpenAI client: structured extraction uses ``/responses``."""

    endpoint_kind = "openai_responses"

    def __init__(
        self,
        api_key: str | None,
        max_retries: int = 0,
        timeout_seconds: int = 30,
        base_url: str = "https://api.openai.com/v1",
        request_interval_seconds: float = 0.0,
        retry_base_seconds: float = 2.0,
        retry_max_seconds: float = 300.0,
        api_profile: str | None = None,
        api_settings: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            request_interval_seconds=request_interval_seconds,
            retry_base_seconds=retry_base_seconds,
            retry_max_seconds=retry_max_seconds,
        )
        self._configure_api_profile("openai", api_profile, api_settings)
        self.base_url = base_url.rstrip("/")

    def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
        payload: dict[str, Any] = {"model": model, "input": text, "encoding_format": "float"}
        if output_dimensionality is not None:
            payload["dimensions"] = int(output_dimensionality)
        response = self._post_json(
            url=f"{self.base_url}/embeddings",
            payload=payload,
            headers=(
                {"Authorization": f"Bearer {self.api_key}"}
                if self.api_key
                else {}
            ),
        )
        rows = _read_field(response, "data")
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], Mapping):
            raise HostedResponseError(
                "OpenAI embedding response did not contain data[0]",
                reason="missing_embedding",
            )
        return _validated_vector(
            _read_field(rows[0], "embedding"), provider="OpenAI"
        )

    def extract_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
    ) -> dict[str, Any]:
        _validate_profile_model("openai", self.api_profile, model)
        schema_instruction = json.dumps(schema, sort_keys=True)
        payload: dict[str, Any] = {
            "model": model,
            "temperature": float(temperature),
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "textpredopt_extraction",
                    "strict": True,
                    "schema": schema,
                }
            },
            "input": (
                "Return one JSON object only. "
                f"Follow this JSON schema exactly: {schema_instruction}\n\n{prompt}"
            ),
        }
        if self.api_profile is not None:
            # Luna's reasoning profile does not accept temperature/top_p.  Do
            # not send either field, and bind the exact profile settings in the
            # identity used by the caller.
            payload.pop("temperature", None)
            payload["reasoning"] = {"effort": str(self.api_settings["reasoning_effort"])}
            payload["max_output_tokens"] = int(self.api_settings["max_output_tokens"])
            payload["tools"] = list(self.api_settings["tools"])
            # Keep Responses requests stateless and explicit for the pilot.
            # The value is part of the resolved profile and therefore also
            # part of the request/cache identity.
            payload["store"] = bool(self.api_settings["store"])
        response = self._post_json(
            url=f"{self.base_url}/responses",
            payload=payload,
            headers=(
                {"Authorization": f"Bearer {self.api_key}"}
                if self.api_key
                else {}
            ),
        )
        response_evidence = _response_evidence(response)
        error = _read_field(response, "error")
        if error:
            raise HostedResponseError(
                "OpenAI Responses API returned an error",
                reason="provider_error",
                metadata={"error_type": str(_read_field(error, "type") or "unknown")},
                raw_response=response,
                response_evidence=response_evidence,
            )
        incomplete = _response_incomplete(response)
        if incomplete is not None:
            reason, metadata = incomplete
            raise HostedResponseError(
                f"OpenAI Responses generation ended before completion ({reason})",
                reason=_generation_failure_reason(reason),
                metadata=metadata,
                raw_response=response,
                response_evidence=response_evidence,
            )
        if self.api_profile is not None:
            status = _read_field(response, "status")
            if not isinstance(status, str) or not status.strip():
                raise HostedResponseError(
                    "OpenAI profile response omitted its completion status",
                    reason="provider_status_missing",
                    raw_response=response,
                    response_evidence=response_evidence,
                )
            if status.strip().lower() != "completed":
                raise HostedResponseError(
                    "OpenAI Responses generation ended with an unsupported status",
                    reason="provider_error",
                    metadata={"status": status},
                    raw_response=response,
                    response_evidence=response_evidence,
                )
        _validate_returned_profile_model(
            "openai", self.api_profile, model, response, response_evidence
        )
        output_text = _read_field(response, "output_text")
        if isinstance(output_text, str) and output_text.strip():
            return _json_object_from_text(
                output_text, provider="OpenAI Responses", response=response
            )
        output = _read_field(response, "output") or []
        for item in output:
            content_items = _read_field(item, "content") or []
            for content in content_items:
                parsed = _read_field(content, "parsed")
                if isinstance(parsed, dict):
                    try:
                        ensure_finite_json(parsed)
                    except NonFiniteJSONError as exc:
                        raise HostedResponseError(
                            "OpenAI Responses returned non-finite JSON",
                            reason="non_finite_json",
                            metadata={"path": exc.path, "value": repr(exc.value)},
                            raw_response=response,
                            response_evidence=_response_evidence(response),
                        ) from exc
                    return HostedJSONResult(
                        parsed, response_evidence=_response_evidence(response)
                    )
                if _read_field(content, "type") == "output_text":
                    text = _text_from_content(content)
                    if text.strip():
                        return _json_object_from_text(
                            text, provider="OpenAI Responses", response=response
                        )
        raise HostedResponseError(
            "OpenAI Responses response did not contain output text",
            reason="missing_output",
            raw_response=response,
            response_evidence=response_evidence,
        )


class OpenAICompatibleHostedClient(HostedClient):
    """OpenAI-compatible client for vLLM and other self-hosted endpoints.

    These servers conventionally expose ``/chat/completions`` and
    ``/embeddings``.  They do not generally implement OpenAI's Responses API,
    so this class intentionally has separate semantics from
    :class:`OpenAIHostedClient`: the official ``openai`` provider remains on
    ``/responses`` while ``vllm``/``openai_compatible`` uses chat completions.
    """

    endpoint_kind = "openai_compatible_chat_completions"

    def __init__(
        self,
        api_key: str | None = None,
        max_retries: int = 0,
        timeout_seconds: int = 30,
        base_url: str = "http://127.0.0.1:8000/v1",
        request_interval_seconds: float = 0.0,
        retry_base_seconds: float = 2.0,
        retry_max_seconds: float = 300.0,
        num_predict: int | None = None,
        supports_dimensions: bool = False,
        supports_json_schema: bool = False,
        response_format: str | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            request_interval_seconds=request_interval_seconds,
            retry_base_seconds=retry_base_seconds,
            retry_max_seconds=retry_max_seconds,
        )
        self.base_url = base_url.rstrip("/")
        self.num_predict = None if num_predict is None else int(num_predict)
        self.supports_dimensions = bool(supports_dimensions)
        self.structured_decoding_v1 = is_vllm_json_schema_v1(response_format)
        if self.structured_decoding_v1:
            # Opt-in: strict schema-constrained decoding with pinned sampling
            # and thinking off (see ``structured_decoding_v1``).
            self.supports_json_schema = True
        elif response_format is not None:
            normalized_format = str(response_format).strip().lower().replace("-", "_")
            if normalized_format not in {"json_schema", "json_object"}:
                raise ValueError(
                    "response_format must be 'json_schema', 'json_object' or "
                    f"'{VLLM_JSON_SCHEMA_V1}'"
                )
            self.supports_json_schema = normalized_format == "json_schema"
        else:
            self.supports_json_schema = bool(supports_json_schema)
        self.response_format_mode = (
            VLLM_JSON_SCHEMA_V1
            if self.structured_decoding_v1
            else "json_schema"
            if self.supports_json_schema
            else "json_object_prompt_only"
        )

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}"}

    def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
        payload: dict[str, Any] = {"model": model, "input": text, "encoding_format": "float"}
        if output_dimensionality is not None and self.supports_dimensions:
            payload["dimensions"] = int(output_dimensionality)
        response = self._post_json(
            url=f"{self.base_url}/embeddings",
            payload=payload,
            headers=self._headers(),
        )
        rows = _read_field(response, "data")
        if not isinstance(rows, list) or not rows or not isinstance(rows[0], Mapping):
            raise HostedResponseError(
                "OpenAI-compatible embedding response did not contain data[0]",
                reason="missing_embedding",
            )
        return _validated_vector(
            _read_field(rows[0], "embedding"), provider="OpenAI-compatible"
        )

    def extract_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
    ) -> dict[str, Any]:
        if self.structured_decoding_v1:
            payload = build_vllm_chat_body(
                model=model,
                prompt=prompt,
                schema=schema,
                temperature=temperature,
                max_tokens=self.num_predict,
            )
            return self._chat_json_from_payload(payload)
        schema_instruction = json.dumps(schema, sort_keys=True)
        payload: dict[str, Any] = {
            "model": model,
            "temperature": float(temperature),
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Return one JSON object only. Follow this JSON schema exactly: "
                        f"{schema_instruction}\n\n{prompt}"
                    ),
                }
            ],
            # JSON-object mode is the interoperable fallback. The schema is
            # always in the prompt, and the downstream extractor performs
            # strict validation even when the server advertises JSON mode.
            "response_format": (
                {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "textpredopt_extraction",
                        "strict": True,
                        "schema": schema,
                    },
                }
                if self.supports_json_schema
                else {"type": "json_object"}
            ),
            "stream": False,
        }
        if self.num_predict is not None:
            payload["max_tokens"] = self.num_predict
        return self._chat_json_from_payload(payload)

    def _chat_json_from_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        response = self._post_json(
            url=f"{self.base_url}/chat/completions",
            payload=payload,
            headers=self._headers(),
        )
        error = _read_field(response, "error")
        if error:
            raise HostedResponseError(
                "OpenAI-compatible chat response returned an error",
                reason="provider_error",
                metadata={"error_type": str(_read_field(error, "type") or "unknown")},
            )
        incomplete = _response_incomplete(response)
        if incomplete is not None:
            reason, metadata = incomplete
            raise HostedResponseError(
                f"OpenAI-compatible generation ended before completion ({reason})",
                reason=_generation_failure_reason(reason),
                metadata=metadata,
            )
        choices = _read_field(response, "choices") or []
        if not choices:
            raise HostedResponseError(
                "OpenAI-compatible chat response did not contain choices",
                reason="missing_output",
            )
        choice = choices[0]
        finish_reason = _read_field(choice, "finish_reason")
        if isinstance(finish_reason, str) and finish_reason.lower() in {
            "length",
            "max_tokens",
            "max_output_tokens",
            "limit",
        }:
            raise HostedResponseError(
                "OpenAI-compatible generation ended at its output limit",
                reason="truncated",
                metadata={"finish_reason": finish_reason},
            )
        message = _read_field(choice, "message")
        text = _text_from_content(_read_field(message, "content"))
        if not text.strip():
            raise HostedResponseError(
                "OpenAI-compatible chat response did not contain message content",
                reason="missing_output",
            )
        return _json_object_from_text(text, provider="OpenAI-compatible chat")


class OllamaHostedClient(HostedClient):
    """Client for the Ollama native endpoint."""
    endpoint_kind = "ollama_native"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        max_retries: int = 0,
        timeout_seconds: int = 30,
        sdk_client: Any | None = None,
        request_interval_seconds: float = 0.0,
        retry_base_seconds: float = 2.0,
        retry_max_seconds: float = 300.0,
        num_predict: int = 1024,
        truncate: bool = False,
        allow_schema_fallback: bool = False,
        schema_fallback_max_retries: int = 0,
        completion_status_policy: str | None = None,
        num_ctx: int | None = None,
        num_gpu: int | None = None,
        num_thread: int | None = None,
        think: bool | None = None,
    ) -> None:
        super().__init__(
            api_key=None,
            max_retries=max_retries,
            timeout_seconds=timeout_seconds,
            request_interval_seconds=request_interval_seconds,
            retry_base_seconds=retry_base_seconds,
            retry_max_seconds=retry_max_seconds,
        )
        self.base_url = base_url.rstrip("/")
        # ``think`` is opt-in: ``None`` (default) sends no ``think`` field, so
        # existing payloads (for example the Gemma lane) are byte-identical.
        if think is not None and not isinstance(think, bool):
            raise ValueError("think must be a bool or None")
        self.think = think
        # Bounds generation: a model that cannot close the requested JSON schema
        # would otherwise generate until the request timeout, and every retry
        # would hang the same way. Bounded, a runaway is a truncated output that
        # fails to parse and takes the neutral fallback, so the run continues.
        self.num_predict = int(num_predict)
        if num_ctx is not None:
            if isinstance(num_ctx, bool) or int(num_ctx) != num_ctx or int(num_ctx) <= 0:
                raise ValueError("num_ctx must be a positive integer when explicitly configured")
            self.num_ctx = int(num_ctx)
        else:
            # ``None`` is deliberate: legacy Ollama callers retain the SDK/
            # server default and no ``num_ctx`` field is added to their wire
            # payload.
            self.num_ctx = None
        if num_gpu is not None:
            if isinstance(num_gpu, bool) or int(num_gpu) != num_gpu or int(num_gpu) < 0:
                raise ValueError("num_gpu must be a non-negative integer when explicitly configured")
            self.num_gpu = int(num_gpu)
        else:
            # Preserve the legacy Ollama wire payload: an omitted option lets
            # the server retain its configured default.  CPU-only profiles
            # opt in explicitly with ``num_gpu=0``.
            self.num_gpu = None
        if num_thread is not None:
            if isinstance(num_thread, bool) or int(num_thread) != num_thread or int(num_thread) <= 0:
                raise ValueError("num_thread must be a positive integer when explicitly configured")
            self.num_thread = int(num_thread)
        else:
            self.num_thread = None
        # Embedding truncation is opt-in.  Silent truncation changes the
        # representation while still reporting success; strict mode lets the
        # provider reject an overlong document and records a parse failure.
        self.truncate = bool(truncate)
        if int(schema_fallback_max_retries) != schema_fallback_max_retries:
            raise ValueError("schema_fallback_max_retries must be an integer")
        if int(schema_fallback_max_retries) < 0:
            raise ValueError("schema_fallback_max_retries must be non-negative")
        self.allow_schema_fallback = bool(allow_schema_fallback)
        self.schema_fallback_max_retries = int(schema_fallback_max_retries)
        if completion_status_policy not in {
            None,
            OLLAMA_COMPLETION_STATUS_POLICY_V1,
        }:
            raise ValueError(
                "unsupported Ollama completion_status_policy: "
                f"{completion_status_policy!r}"
            )
        self.completion_status_policy = completion_status_policy
        self.response_format_mode = "json_schema"
        self.schema_fallback_attempted = False
        if sdk_client is not None:
            self.sdk_client = sdk_client
            return
        if ollama is None:
            raise RuntimeError("ollama is required for Ollama requests. Install it with `pip install ollama`.")
        self.sdk_client = ollama.Client(host=self.base_url, timeout=self.timeout_seconds)

    def _call_with_retries(
        self, method_name: str, *, retry_budget: int | None = None, **kwargs: Any
    ) -> Any:
        method = getattr(self.sdk_client, method_name)
        last_error: Exception | None = None
        budget = self.max_retries if retry_budget is None else int(retry_budget)
        for attempt in range(budget + 1):
            self._wait_for_request_slot()
            try:
                result = method(**kwargs)
                self._last_request_at = time.monotonic()
                return result
            except Exception as exc:  # noqa: BLE001 - provider SDK raises its own exception types.
                last_error = exc
                self._last_request_at = time.monotonic()
                if attempt >= budget:
                    break
                sleep_seconds = self._backoff_seconds(attempt)
                print(
                    f"Ollama API request error; retrying in {sleep_seconds:.1f}s "
                    f"(attempt {attempt + 1}/{budget})",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(sleep_seconds)
        raise RuntimeError(f"Ollama API request failed: {last_error}") from last_error

    @staticmethod
    def _read_field(response: Any, key: str) -> Any:
        return _read_field(response, key)

    def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
        del output_dimensionality
        payload: dict[str, Any] = {
            "model": model,
            "input": text,
            "truncate": self.truncate,
        }
        try:
            response = self._call_with_retries("embed", **payload)
        except RuntimeError as exc:
            raise HostedResponseError(
                "Ollama API request failed",
                reason="transport_error",
                metadata={"error_type": type(exc).__name__},
            ) from exc
        error = self._read_field(response, "error")
        if error:
            raise HostedResponseError(
                "Ollama embedding returned an error",
                reason="provider_error",
                metadata={"error_type": str(self._read_field(error, "type") or "unknown")},
            )
        if self._read_field(response, "truncated") is True:
            raise HostedResponseError(
                "Ollama embedding response reports truncation",
                reason="truncated",
                metadata={"truncated": True},
            )
        embeddings = self._read_field(response, "embeddings") or []
        if not embeddings:
            one = self._read_field(response, "embedding")
            if one is not None:
                embeddings = [one]
        if not embeddings:
            raise HostedResponseError(
                "Ollama embedding response did not contain embeddings",
                reason="missing_embedding",
            )
        return _validated_vector(embeddings[0], provider="Ollama")

    def extract_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
    ) -> dict[str, Any]:
        # These fields are consumed by the owning cache record immediately
        # after this request.  Reset them per request so an opt-in compatibility
        # fallback cannot label later schema-successful requests.
        self.response_format_mode = "json_schema"
        self.schema_fallback_attempted = False

        def _chat(response_format: Any) -> dict[str, Any]:
            options: dict[str, Any] = {
                "temperature": float(temperature),
                "num_predict": self.num_predict,
            }
            if self.num_ctx is not None:
                options["num_ctx"] = self.num_ctx
            if self.num_gpu is not None:
                options["num_gpu"] = self.num_gpu
            if self.num_thread is not None:
                options["num_thread"] = self.num_thread
            chat_kwargs: dict[str, Any] = {}
            if self.think is not None:
                chat_kwargs["think"] = self.think
            return self._call_with_retries(
                "chat",
                model=model,
                messages=[{"role": "user", "content": prompt}],
                stream=False,
                format=response_format,
                options=options,
                **chat_kwargs,
            )

        try:
            response = _chat(schema)
        except RuntimeError as exc:
            # Schema-constrained decoding ("format" carrying a JSON Schema object)
            # arrived in Ollama 0.5. Older servers accept only the string "json"
            # and reject a schema with a 400 whose body mentions unmarshalling
            # into a string field. A compatibility call is deliberately opt-in
            # and has its own retry budget: max_retries=0 therefore means one
            # schema request and no hidden second request.
            body = str(exc).lower()
            if (
                not self.allow_schema_fallback
                or "unmarshal" not in body
                or "format" not in body
            ):
                raise HostedResponseError(
                    "Ollama API request failed",
                    reason="transport_error",
                    metadata={"error_type": type(exc).__name__},
                ) from exc
            try:
                self.schema_fallback_attempted = True
                self.response_format_mode = "json_object_prompt_only_compatibility"
                response = self._call_with_retries(
                    "chat",
                    retry_budget=self.schema_fallback_max_retries,
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    stream=False,
                    format="json",
                    options={
                        "temperature": float(temperature),
                        "num_predict": self.num_predict,
                        **({} if self.num_ctx is None else {"num_ctx": self.num_ctx}),
                        **({} if self.num_gpu is None else {"num_gpu": self.num_gpu}),
                        **({} if self.num_thread is None else {"num_thread": self.num_thread}),
                    },
                )
            except RuntimeError as retry_exc:
                raise HostedResponseError(
                    "Ollama API request failed",
                    reason="transport_error",
                    metadata={"error_type": type(retry_exc).__name__},
                ) from retry_exc
        # Snapshot this request before any completion-status or JSON-schema
        # decision.  Ollama returns usage/duration fields beside a partial
        # message when ``done_reason=length``; checking that field first used
        # to discard the response that explains the failure.
        message = self._read_field(response, "message") or {}
        text = _text_from_content(self._read_field(message, "content"))
        response_evidence = _response_evidence(response, text)
        error = self._read_field(response, "error")
        if error:
            raise HostedResponseError(
                "Ollama chat returned an error",
                reason="provider_error",
                metadata={"error_type": str(self._read_field(error, "type") or "unknown")},
                raw_response=response,
                response_evidence=response_evidence,
            )
        incomplete = _response_incomplete(response)
        if incomplete is not None:
            reason, metadata = incomplete
            raise HostedResponseError(
                f"Ollama generation ended before completion ({reason})",
                reason=_generation_failure_reason(reason),
                metadata=metadata,
                raw_response=response,
                response_evidence=response_evidence,
            )
        if self.completion_status_policy == OLLAMA_COMPLETION_STATUS_POLICY_V1:
            done = self._read_field(response, "done")
            done_reason = self._read_field(response, "done_reason")
            if done is not True or not (
                isinstance(done_reason, str)
                and done_reason.strip().lower() == "stop"
            ):
                raise HostedResponseError(
                    "Ollama profile response omitted an explicit done=true/stop "
                    "completion status",
                    reason="provider_status_missing",
                    metadata={
                        "completion_status_policy": self.completion_status_policy,
                        "done": done,
                        "done_reason": done_reason,
                    },
                    raw_response=response,
                    response_evidence=response_evidence,
                )
        if not text:
            raise HostedResponseError(
                "Ollama chat response did not contain message content",
                reason="missing_output",
                raw_response=response,
                response_evidence=response_evidence,
            )
        return _json_object_from_text(
            text,
            provider="Ollama chat",
            response=response,
        )


def create_hosted_client(
    provider: str,
    max_retries: int = 0,
    timeout_seconds: int | None = None,
    request_interval_seconds: float | None = None,
    retry_base_seconds: float | None = None,
    retry_max_seconds: float | None = None,
    num_predict: int | None = None,
    truncate_embeddings: bool | None = None,
    supports_dimensions: bool | None = None,
    supports_json_schema: bool | None = None,
    response_format: str | None = None,
    allow_schema_fallback: bool | None = None,
    schema_fallback_max_retries: int = 0,
    api_profile: str | None = None,
    api_settings: Mapping[str, Any] | None = None,
    anthropic_version: str | None = None,
    num_ctx: int | None = None,
    num_thread: int | None = None,
) -> HostedClient:
    """Build the client for one provider, reading credentials from the environment.

    ``num_predict`` bounds Ollama and OpenAI-compatible generation; the
    official hosted providers ignore it.  ``num_ctx`` and ``num_thread`` are
    opt-in and are sent only to Ollama when explicitly supplied.
    ``truncate_embeddings`` is an
    explicit opt-in for native Ollama embeddings; strict mode is the default.
    """

    load_env_file()
    timeout = (
        int(os.environ.get("HOSTED_API_TIMEOUT_SECONDS", "30"))
        if timeout_seconds is None
        else int(timeout_seconds)
    )
    configured_interval = 0.0 if request_interval_seconds is None else float(request_interval_seconds)
    env_min_interval = os.environ.get("HOSTED_API_MIN_INTERVAL_SECONDS")
    interval = (
        configured_interval
        if env_min_interval is None
        else max(configured_interval, float(env_min_interval))
    )
    retry_base = (
        float(os.environ.get("HOSTED_API_RETRY_BASE_SECONDS", "2.0"))
        if retry_base_seconds is None
        else float(retry_base_seconds)
    )
    retry_max = (
        float(os.environ.get("HOSTED_API_RETRY_MAX_SECONDS", "300.0"))
        if retry_max_seconds is None
        else float(retry_max_seconds)
    )
    env_truncate = os.environ.get("OLLAMA_EMBED_TRUNCATE")
    truncate = (
        (env_truncate or "").strip().lower() in {"1", "true", "yes", "on"}
        if truncate_embeddings is None
        else bool(truncate_embeddings)
    )
    env_schema_fallback = os.environ.get("OLLAMA_ALLOW_SCHEMA_FALLBACK", "0")
    schema_fallback = (
        env_schema_fallback.strip().lower() in {"1", "true", "yes", "on"}
        if allow_schema_fallback is None
        else bool(allow_schema_fallback)
    )
    provider_normalized = provider.lower()
    if api_profile is not None and provider_normalized not in {
        "openai",
        "anthropic",
        "claude",
        "gemini",
    }:
        raise ValueError(
            f"api_profile {api_profile!r} is unsupported for provider {provider!r}"
        )
    if api_profile is None and api_settings is not None:
        raise ValueError("api_settings requires an explicit api_profile")
    if provider_normalized == "gemini":
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required for Gemini requests")
        return GeminiHostedClient(
            api_key=api_key,
            max_retries=max_retries,
            timeout_seconds=timeout,
            request_interval_seconds=interval,
            retry_base_seconds=retry_base,
            retry_max_seconds=retry_max,
            api_profile=api_profile,
            api_settings=api_settings,
        )
    if provider_normalized in {"anthropic", "claude"}:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for Anthropic requests")
        base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1")
        version = (
            str(anthropic_version)
            if anthropic_version is not None
            else os.environ.get("ANTHROPIC_VERSION", "2023-06-01")
        )
        return AnthropicHostedClient(
            api_key=api_key,
            max_retries=max_retries,
            timeout_seconds=timeout,
            base_url=base_url,
            request_interval_seconds=interval,
            retry_base_seconds=retry_base,
            retry_max_seconds=retry_max,
            anthropic_version=version,
            api_profile=api_profile,
            api_settings=api_settings,
        )
    if provider_normalized == "openai":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAI requests")
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        return OpenAIHostedClient(
            api_key=api_key,
            max_retries=max_retries,
            timeout_seconds=timeout,
            base_url=base_url,
            request_interval_seconds=interval,
            retry_base_seconds=retry_base,
            retry_max_seconds=retry_max,
            api_profile=api_profile,
            api_settings=api_settings,
        )
    if provider_normalized in {
        "openai_compatible",
        "openai-compatible",
        "vllm",
        "vllm_openai",
        "vllm-openai",
    }:
        if provider_normalized == "vllm" or provider_normalized in {"vllm_openai", "vllm-openai"}:
            base_url = os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
            api_key = os.environ.get("VLLM_API_KEY")
        else:
            base_url = os.environ.get(
                "OPENAI_COMPATIBLE_BASE_URL",
                os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
            )
            api_key = os.environ.get("OPENAI_COMPATIBLE_API_KEY")
        configured_dimensions = os.environ.get("OPENAI_COMPATIBLE_SUPPORTS_DIMENSIONS", "0")
        dimension_support = (
            configured_dimensions.strip().lower() in {"1", "true", "yes", "on"}
            if supports_dimensions is None
            else bool(supports_dimensions)
        )
        configured_schema_support = os.environ.get("VLLM_SUPPORTS_JSON_SCHEMA", "0")
        schema_support = (
            configured_schema_support.strip().lower() in {"1", "true", "yes", "on"}
            if supports_json_schema is None
            else bool(supports_json_schema)
        )
        return OpenAICompatibleHostedClient(
            api_key=api_key,
            max_retries=max_retries,
            timeout_seconds=timeout,
            base_url=base_url,
            request_interval_seconds=interval,
            retry_base_seconds=retry_base,
            retry_max_seconds=retry_max,
            num_predict=num_predict,
            supports_dimensions=dimension_support,
            supports_json_schema=schema_support,
            response_format=response_format,
        )
    if provider_normalized == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        return OllamaHostedClient(
            base_url=base_url,
            max_retries=max_retries,
            timeout_seconds=timeout,
            request_interval_seconds=interval,
            retry_base_seconds=retry_base,
            retry_max_seconds=retry_max,
            **({} if num_predict is None else {"num_predict": int(num_predict)}),
            **({} if num_ctx is None else {"num_ctx": int(num_ctx)}),
            **({} if num_thread is None else {"num_thread": int(num_thread)}),
            truncate=truncate,
            allow_schema_fallback=schema_fallback,
            schema_fallback_max_retries=schema_fallback_max_retries,
        )
    raise ValueError(f"Unsupported hosted provider: {provider}")
