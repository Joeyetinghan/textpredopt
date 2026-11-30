"""Tests for hosted model clients and request handling."""

from __future__ import annotations

import base64
import io
import json
import urllib.error
from types import SimpleNamespace
from typing import Any

from pathlib import Path

import pytest

import textpredopt.extraction.hosted as hosted_module
import textpredopt.representations.hosted as hosted_impl
from textpredopt.extraction.hosted import (
    AnthropicHostedClient,
    GeminiHostedClient,
    HostedResponseError,
    OllamaHostedClient,
    OpenAICompatibleHostedClient,
    OpenAIHostedClient,
    create_hosted_client,
    redact_endpoint_url,
)
from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.prediction.direct import DirectLLMPredictor
from textpredopt.representations.base import build_extractor
from textpredopt.representations.cache import CacheStore
from textpredopt.representations.interface import CachedHostedExtractor


class StubOllamaSDKClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def embed(self, **kwargs: Any) -> dict:
        self.calls.append(("embed", kwargs))
        if kwargs["model"] == "embeddinggemma":
            return {"embeddings": [[0.1, 0.2, 0.3]]}
        raise AssertionError(f"Unexpected embed call: {kwargs}")

    def chat(self, **kwargs: Any) -> dict:
        self.calls.append(("chat", kwargs))
        return {"message": {"content": '{"confidence": 0.5, "global_state": {"demand_regime": 1, "trend_score": 0, "volatility_regime": "medium", "event_type": "festival"}, "group_or_item_effects": {"cat_1_shift": 0.4, "cat_2_shift": 0.2, "cat_3_shift": 0.0, "cat_4_shift": 0.0}, "risk_signals": {"supply_risk": 0.2}}'}}


def test_create_ollama_client_reads_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ood-node:11434")
    created: dict[str, object] = {}

    class FakeClient:
        def __init__(self, *, host: str, timeout: int) -> None:
            created["host"] = host
            created["timeout"] = timeout

    monkeypatch.setattr(hosted_module, "ollama", SimpleNamespace(Client=FakeClient))
    client = create_hosted_client("ollama", max_retries=1)
    assert isinstance(client, OllamaHostedClient)
    assert client.base_url == "http://ood-node:11434"
    assert created == {"host": "http://ood-node:11434", "timeout": 30}


def test_create_anthropic_profile_is_credential_gated_and_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://anthropic/v1")
    client = create_hosted_client(
        "anthropic",
        api_profile="provider_api_60cell_v1",
    )
    assert isinstance(client, AnthropicHostedClient)
    assert client.base_url == "http://anthropic/v1"
    assert client.api_profile == "provider_api_60cell_v1"
    assert client.api_settings["max_tokens"] == 25000


def test_create_anthropic_client_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        create_hosted_client("anthropic")


def test_hosted_min_interval_env_is_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOSTED_API_MIN_INTERVAL_SECONDS", "15")

    class FakeClient:
        def __init__(self, *, host: str, timeout: int) -> None:
            pass

    monkeypatch.setattr(hosted_module, "ollama", SimpleNamespace(Client=FakeClient))
    client = create_hosted_client("ollama", max_retries=1, request_interval_seconds=4.0)
    assert client.request_interval_seconds == 15.0


def test_ollama_client_uses_sdk_embed_and_chat_calls() -> None:
    sdk_client = StubOllamaSDKClient()
    client = OllamaHostedClient(base_url="http://127.0.0.1:11434", sdk_client=sdk_client)
    embedding = client.embed(text="hello", model="embeddinggemma", output_dimensionality=32)
    extraction = client.extract_json(
        prompt="extract this",
        schema={"type": "object"},
        model="llama3.1",
        temperature=0.0,
    )
    assert embedding == [0.1, 0.2, 0.3]
    assert extraction["global_state"]["event_type"] == "festival"
    assert sdk_client.calls[0][0] == "embed"
    assert sdk_client.calls[0][1]["model"] == "embeddinggemma"
    assert "dimensions" not in sdk_client.calls[0][1]
    assert sdk_client.calls[1][0] == "chat"
    assert sdk_client.calls[1][1]["format"] == {"type": "object"}
    assert sdk_client.calls[1][1]["stream"] is False


def test_ollama_cpu_options_are_opt_in_and_bound_to_chat_wire() -> None:
    sdk_client = StubOllamaSDKClient()
    client = OllamaHostedClient(
        sdk_client=sdk_client,
        num_ctx=16384,
        num_gpu=0,
        num_thread=1,
    )
    client.extract_json(
        prompt="extract this",
        schema={"type": "object"},
        model="qwen2.5:3b",
        temperature=0.0,
    )
    options = sdk_client.calls[-1][1]["options"]
    assert options["num_ctx"] == 16384
    assert options["num_gpu"] == 0
    assert options["num_thread"] == 1

    legacy_sdk = StubOllamaSDKClient()
    OllamaHostedClient(sdk_client=legacy_sdk).extract_json(
        prompt="extract this",
        schema={"type": "object"},
        model="legacy",
        temperature=0.0,
    )
    legacy_options = legacy_sdk.calls[-1][1]["options"]
    assert "num_gpu" not in legacy_options
    assert "num_thread" not in legacy_options


class _StubHTTPClient(OpenAIHostedClient):
    def __init__(self, response: dict) -> None:
        super().__init__(api_key="test-key", base_url="http://fake/v1")
        self.response = response
        self.calls: list[tuple[str, dict, dict]] = []

    def _post_json(self, url: str, payload: dict, headers: dict) -> dict:
        self.calls.append((url, payload, headers))
        return self.response


class _FakeHTTPResponse:
    def __init__(
        self,
        body: bytes,
        *,
        status: int = 200,
        content_type: str = "application/json",
    ) -> None:
        self._body = body
        self.status = status
        self.headers = {"Content-Type": content_type}

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def _profile_http_client_and_response(provider: str) -> tuple[Any, dict[str, Any]]:
    if provider == "openai":
        return (
            OpenAIHostedClient(
                api_key="test-key",
                base_url="http://fake/v1",
                api_profile="provider_api_60cell_v1",
            ),
            {
                "status": "completed",
                "model": "gpt-5.6-luna",
                "output_text": '{"x": 1}',
                "usage": {"input_tokens": 4, "output_tokens": 2},
            },
        )
    if provider == "anthropic":
        return (
            AnthropicHostedClient(
                api_key="test-key",
                base_url="http://fake/v1",
                api_profile="provider_api_60cell_v1",
            ),
            {
                "model": "claude-haiku-4-5-20251001",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": '{"x": 1}'}],
                "usage": {"input_tokens": 4, "output_tokens": 2},
            },
        )
    if provider == "gemini":
        client = GeminiHostedClient(
            api_key="test-key",
            api_profile="provider_api_60cell_v1",
        )
        client.base_url = "http://fake/v1"
        return (
            client,
            {
                "modelVersion": "gemini-3.1-flash-lite",
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {"parts": [{"text": '{"x": 1}'}]},
                    }
                ],
                "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2},
            },
        )
    raise AssertionError(provider)


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_profile_http_success_retains_client_transport_evidence(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, response = _profile_http_client_and_response(provider)
    calls: list[tuple[Any, float]] = []

    def urlopen(request: Any, *, timeout: float) -> _FakeHTTPResponse:
        calls.append((request, timeout))
        return _FakeHTTPResponse(json.dumps(response).encode("utf-8"))

    monkeypatch.setattr(hosted_impl.urllib.request, "urlopen", urlopen)
    result = client.extract_json(
        prompt="p",
        schema={"type": "object"},
        model={
            "openai": "gpt-5.6-luna",
            "anthropic": "claude-haiku-4-5-20251001",
            "gemini": "gemini-3.1-flash-lite",
        }[provider],
        temperature=0.0,
    )

    assert result == {"x": 1}
    assert len(calls) == 1
    assert result.response_evidence["client_elapsed_seconds"] >= 0.0
    assert result.response_evidence["http_status"] == 200
    assert result.response_evidence["http_content_type"] == "application/json"
    assert result.response_evidence["http_attempts"] == 1
    if provider == "openai":
        request_payload = json.loads(calls[0][0].data.decode("utf-8"))
        assert request_payload["store"] is False


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_profile_http_error_preserves_status_mime_and_raw_body(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = _profile_http_client_and_response(provider)
    body = b'{"error":{"type":"rate_limit","message":"blocked"}}'
    calls: list[Any] = []

    def urlopen(request: Any, *, timeout: float) -> _FakeHTTPResponse:
        calls.append((request, timeout))
        raise urllib.error.HTTPError(
            request.full_url,
            429,
            "Too Many Requests",
            {"Content-Type": "application/problem+json"},
            io.BytesIO(body),
        )

    monkeypatch.setattr(hosted_impl.urllib.request, "urlopen", urlopen)
    with pytest.raises(HostedResponseError) as raised:
        client.extract_json(
            prompt="p",
            schema={"type": "object"},
            model={
                "openai": "gpt-5.6-luna",
                "anthropic": "claude-haiku-4-5-20251001",
                "gemini": "gemini-3.1-flash-lite",
            }[provider],
            temperature=0.0,
        )
    error = raised.value
    assert error.reason == "provider_error"
    assert error.raw_response["error"]["type"] == "rate_limit"
    assert error.response_evidence["raw_response"] == error.raw_response
    assert error.response_evidence["http_status"] == 429
    assert error.response_evidence["http_content_type"] == "application/problem+json"
    assert error.response_evidence["http_attempts"] == 1
    assert (
        base64.b64decode(error.response_evidence["http_raw_body"]["data"])
        == body
    )
    assert len(calls) == 1


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_profile_transport_error_is_terminal_without_retry(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = _profile_http_client_and_response(provider)
    calls: list[Any] = []

    def urlopen(request: Any, *, timeout: float) -> _FakeHTTPResponse:
        calls.append((request, timeout))
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(hosted_impl.urllib.request, "urlopen", urlopen)
    with pytest.raises(HostedResponseError) as raised:
        client.extract_json(
            prompt="p",
            schema={"type": "object"},
            model={
                "openai": "gpt-5.6-luna",
                "anthropic": "claude-haiku-4-5-20251001",
                "gemini": "gemini-3.1-flash-lite",
            }[provider],
            temperature=0.0,
        )
    error = raised.value
    assert error.reason == "transport_error"
    assert error.response_evidence["transport_error_type"] == "URLError"
    assert error.response_evidence["client_elapsed_seconds"] >= 0.0
    assert error.response_evidence["http_attempts"] == 1
    assert len(calls) == 1


def test_profile_rejects_nonzero_retry_budget_before_dispatch() -> None:
    with pytest.raises(ValueError, match="max_retries=0"):
        OpenAIHostedClient(
            api_key="test-key",
            max_retries=1,
            api_profile="provider_api_60cell_v1",
        )


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_profile_missing_completion_status_is_terminal(provider: str) -> None:
    if provider == "openai":
        client = OpenAIHostedClient(
            api_key="test-key", api_profile="provider_api_60cell_v1"
        )
        response = {
            "model": "gpt-5.6-luna",
            "output_text": '{"x": 1}',
        }
        model = "gpt-5.6-luna"
    elif provider == "anthropic":
        client = AnthropicHostedClient(
            api_key="test-key", api_profile="provider_api_60cell_v1"
        )
        response = {
            "model": "claude-haiku-4-5-20251001",
            "content": [{"type": "text", "text": '{"x": 1}'}],
        }
        model = "claude-haiku-4-5-20251001"
    else:
        client = GeminiHostedClient(
            api_key="test-key", api_profile="provider_api_60cell_v1"
        )
        response = {
            "modelVersion": "gemini-3.1-flash-lite",
            "candidates": [
                {"content": {"parts": [{"text": '{"x": 1}'}]}}
            ],
        }
        model = "gemini-3.1-flash-lite"
    client._post_json = lambda **_: response  # type: ignore[method-assign]
    with pytest.raises(HostedResponseError) as raised:
        client.extract_json(
            prompt="p", schema={"type": "object"}, model=model, temperature=0.0
        )
    assert raised.value.reason == "provider_status_missing"


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_profile_refusal_or_safety_status_rejects_partial_json(provider: str) -> None:
    if provider == "openai":
        client = OpenAIHostedClient(
            api_key="test-key", api_profile="provider_api_60cell_v1"
        )
        response = {
            "status": "incomplete",
            "incomplete_details": {"reason": "content_filter"},
            "model": "gpt-5.6-luna",
            "output_text": '{"x": 1}',
        }
        model = "gpt-5.6-luna"
    elif provider == "anthropic":
        client = AnthropicHostedClient(
            api_key="test-key", api_profile="provider_api_60cell_v1"
        )
        response = {
            "model": "claude-haiku-4-5-20251001",
            "stop_reason": "refusal",
            "content": [{"type": "text", "text": '{"x": 1}'}],
        }
        model = "claude-haiku-4-5-20251001"
    else:
        client = GeminiHostedClient(
            api_key="test-key", api_profile="provider_api_60cell_v1"
        )
        response = {
            "modelVersion": "gemini-3.1-flash-lite",
            "candidates": [
                {
                    "finishReason": "SAFETY",
                    "content": {"parts": [{"text": '{"x": 1}'}]},
                }
            ],
        }
        model = "gemini-3.1-flash-lite"
    client._post_json = lambda **_: response  # type: ignore[method-assign]
    with pytest.raises(HostedResponseError) as raised:
        client.extract_json(
            prompt="p", schema={"type": "object"}, model=model, temperature=0.0
        )
    assert raised.value.reason == "provider_refusal"


def test_gemini_route_does_not_alias_google_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        create_hosted_client("gemini", api_profile="provider_api_60cell_v1")


def test_openai_responses_parser_uses_responses_endpoint_and_output_text() -> None:
    client = _StubHTTPClient(
        {
            "status": "completed",
            "output": [
                {"type": "message", "content": [{"type": "output_text", "text": '{"x": 1}'}]}
            ],
        }
    )

    assert client.extract_json(
        prompt="p", schema={"type": "object"}, model="gpt-test", temperature=0.0
    ) == {"x": 1}
    assert client.calls[0][0] == "http://fake/v1/responses"
    assert "input" in client.calls[0][1]
    assert client.calls[0][1]["text"]["format"] == {
        "type": "json_schema",
        "name": "textpredopt_extraction",
        "strict": True,
        "schema": {"type": "object"},
    }


def test_openai_responses_truncation_is_explicit() -> None:
    client = _StubHTTPClient(
        {
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [],
        }
    )

    with pytest.raises(HostedResponseError, match="before completion"):
        client.extract_json(
            prompt="p", schema={"type": "object"}, model="gpt-test", temperature=0.0
        )


def test_openai_luna_profile_binds_supported_payload_and_usage_evidence() -> None:
    client = OpenAIHostedClient(
        api_key="test-key",
        base_url="http://fake/v1",
        api_profile="provider_api_60cell_v1",
        api_settings={"reasoning_effort": "max"},
    )
    calls: list[dict[str, Any]] = []
    response = {
        "status": "completed",
        "model": "gpt-5.6-luna",
        "output_text": '{"x": 1}',
        "usage": {
            "input_tokens": 11,
            "output_tokens": 5,
            "total_tokens": 16,
            "output_tokens_details": {"reasoning_tokens": 2},
        },
    }

    def post_json(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return response

    client._post_json = post_json  # type: ignore[method-assign]
    result = client.extract_json(
        prompt="p", schema={"type": "object"}, model="gpt-5.6-luna", temperature=0.0
    )
    assert result == {"x": 1}
    payload = calls[0]["payload"]
    assert payload["reasoning"] == {"effort": "max"}
    assert payload["max_output_tokens"] == 25000
    assert payload["tools"] == []
    assert payload["store"] is False
    assert "temperature" not in payload
    assert "top_p" not in payload
    assert result.response_evidence["returned_model_id"] == "gpt-5.6-luna"
    assert result.response_evidence["usage"]["input_tokens"] == 11
    assert result.response_evidence["usage"]["reasoning_tokens"] == 2


def test_gemini_flash_lite_profile_binds_thinking_and_usage_evidence() -> None:
    client = GeminiHostedClient(
        api_key="test-key",
        api_profile="provider_api_60cell_v1",
    )
    calls: list[dict[str, Any]] = []
    response = {
        "modelVersion": "gemini-3.1-flash-lite",
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {"parts": [{"text": '{"x": 2}'}]},
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 13,
            "candidatesTokenCount": 7,
            "thoughtsTokenCount": 1,
            "totalTokenCount": 21,
        },
    }

    def post_json(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return response

    client._post_json = post_json  # type: ignore[method-assign]
    result = client.extract_json(
        prompt="p", schema={"type": "object"}, model="gemini-3.1-flash-lite", temperature=0.9
    )
    assert result == {"x": 2}
    generation = calls[0]["payload"]["generationConfig"]
    assert generation["temperature"] == 0.0
    assert generation["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert generation["maxOutputTokens"] == 25000
    assert result.response_evidence["returned_model_id"] == "gemini-3.1-flash-lite"
    assert result.response_evidence["usage"] == {
        "input_tokens": 13,
        "output_tokens": 7,
        "reasoning_tokens": 1,
        "total_tokens": 21,
    }


def test_anthropic_haiku_profile_uses_messages_schema_and_retains_usage() -> None:
    client = AnthropicHostedClient(
        api_key="test-key",
        base_url="http://fake/v1",
        api_profile="provider_api_60cell_v1",
    )
    calls: list[dict[str, Any]] = []
    response = {
        "model": "claude-haiku-4-5-20251001",
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": '{"x": 3}'}],
        "usage": {
            "input_tokens": 17,
            "output_tokens": 4,
            "cache_read_input_tokens": 2,
        },
    }

    def post_json(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return response

    client._post_json = post_json  # type: ignore[method-assign]
    result = client.extract_json(
        prompt="p", schema={"type": "object"}, model="claude-haiku-4-5-20251001", temperature=0.8
    )
    assert result == {"x": 3}
    assert calls[0]["url"].endswith("/messages")
    assert calls[0]["headers"]["anthropic-version"] == "2023-06-01"
    payload = calls[0]["payload"]
    assert payload["max_tokens"] == 25000
    assert payload["temperature"] == 0.0
    assert payload["output_config"]["format"] == {
        "type": "json_schema",
        "schema": {"type": "object"},
    }
    assert "tools" not in payload
    assert result.response_evidence["returned_model_id"] == "claude-haiku-4-5-20251001"
    assert result.response_evidence["usage"]["cached_input_tokens"] == 2


def test_api_profile_rejects_mismatched_settings_before_dispatch() -> None:
    with pytest.raises(ValueError, match="does not match"):
        OpenAIHostedClient(
            api_key="test-key",
            api_profile="provider_api_60cell_v1",
            api_settings={"reasoning_effort": "low"},
        )


def test_openai_store_false_is_profile_identity_and_legacy_identity_is_unchanged() -> None:
    profile_identity = hosted_impl.hosted_request_identity(
        "openai", api_profile="provider_api_60cell_v1"
    )
    assert profile_identity["api_settings"]["store"] is False
    assert profile_identity["endpoint_kind"] == "openai_responses"
    assert hosted_impl.hosted_request_identity("openai") == {}

    with pytest.raises(ValueError, match="does not match"):
        hosted_impl.hosted_request_identity(
            "openai",
            api_profile="provider_api_60cell_v1",
            api_settings={"store": True},
        )


def test_profile_returned_model_mismatch_is_terminal_with_raw_evidence() -> None:
    client = OpenAIHostedClient(
        api_key="test-key", api_profile="provider_api_60cell_v1"
    )
    response = {
        "status": "completed",
        "model": "gpt-5.6-terra",
        "output_text": '{"x": 1}',
        "usage": {"input_tokens": 3, "output_tokens": 1},
    }
    client._post_json = lambda **_: response  # type: ignore[method-assign]
    with pytest.raises(HostedResponseError, match="different model identity") as raised:
        client.extract_json(
            prompt="p",
            schema={"type": "object"},
            model="gpt-5.6-luna",
            temperature=0.0,
        )
    assert raised.value.reason == "model_identity_mismatch"
    assert raised.value.response_evidence["usage"]["input_tokens"] == 3


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic"])
def test_profile_parse_failures_retain_raw_response_and_usage(provider: str) -> None:
    if provider == "openai":
        client = OpenAIHostedClient(
            api_key="test-key", api_profile="provider_api_60cell_v1"
        )
        response = {
            "status": "completed",
            "model": "gpt-5.6-luna",
            "output_text": "{",
            "usage": {"input_tokens": 8, "output_tokens": 2},
        }
    elif provider == "gemini":
        client = GeminiHostedClient(
            api_key="test-key", api_profile="provider_api_60cell_v1"
        )
        response = {
            "modelVersion": "gemini-3.1-flash-lite",
            "candidates": [
                {"content": {"parts": [{"text": "{"}]}, "finishReason": "STOP"}
            ],
            "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 2},
        }
    else:
        client = AnthropicHostedClient(
            api_key="test-key", api_profile="provider_api_60cell_v1"
        )
        response = {
            "model": "claude-haiku-4-5-20251001",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "{"}],
            "usage": {"input_tokens": 8, "output_tokens": 2},
        }
    client._post_json = lambda **_: response  # type: ignore[method-assign]
    with pytest.raises(HostedResponseError, match="invalid JSON") as raised:
        client.extract_json(
            prompt="p",
            schema={"type": "object"},
            model={
                "openai": "gpt-5.6-luna",
                "gemini": "gemini-3.1-flash-lite",
                "anthropic": "claude-haiku-4-5-20251001",
            }[provider],
            temperature=0.0,
        )
    error = raised.value
    assert error.raw_response is not None
    assert error.response_evidence["raw_response"] == error.raw_response
    assert error.response_evidence["usage"]["input_tokens"] == 8



def test_opt_in_api_profile_reaches_semantic_and_direct_identities(tmp_path: Path) -> None:
    profile = "provider_api_60cell_v1"
    semantic = build_extractor(
        {
            "extractor": "llm_json",
            "extractor_id": "semantic-profile",
            "schema_version": "demandshift_inventory_v1",
            "provider": "openai",
            "model": "gpt-5.6-luna",
            "api_profile": profile,
        },
        cache_store=CacheStore(tmp_path / "semantic", mode="read"),
    )
    semantic_instance = Instance(
        instance_id="semantic-profile-instance",
        split="train",
        text_docs=[TextDocument(doc_id="d", doc_type="note", text="anchor")],
        structured_covariates={"context": {}, "skus": []},
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )
    semantic_identity = semantic.cache_identity(semantic_instance)
    assert semantic_identity["options"]["api_profile"] == profile
    assert semantic_identity["options"]["api_settings"]["max_output_tokens"] == 25000
    assert semantic_identity["options"]["api_settings"]["store"] is False
    assert semantic_identity["options"]["endpoint_kind"] == "openai_responses"

    direct = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "openai",
            "model": "gpt-5.6-luna",
            "api_profile": profile,
            "cache_dir": str(tmp_path / "direct"),
        }
    )
    direct_instance = Instance(
        instance_id="direct-profile-instance",
        split="train",
        text_docs=[TextDocument(doc_id="d", doc_type="note", text="anchor")],
        structured_covariates={
            "context": {
                "task_type": "demandshift",
                "anchor_date": "2025-01-01",
                "region": "NE",
                "season_week": 2,
            },
            "skus": [{"sku_id": "s", "base_demand": 1.0}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )
    direct_identity = direct._request_identity(
        direct_instance, direct.prompt_for(direct_instance), phase="train"
    )
    assert direct_identity["api_profile"] == profile
    assert direct_identity["api_settings"]["reasoning_effort"] == "max"
    assert direct_identity["api_settings"]["store"] is False
    assert direct_identity["endpoint_kind"] == "openai_responses"

    legacy = DirectLLMPredictor(
        {"task": "demandshift_inventory", "provider": "fake", "cache_dir": str(tmp_path / "legacy")}
    )
    legacy_identity = legacy._request_identity(
        direct_instance, legacy.prompt_for(direct_instance), phase="train"
    )
    assert "api_profile" not in legacy_identity


class _StubCompatibleClient(OpenAICompatibleHostedClient):
    def __init__(self, *, supports_json_schema: bool = False) -> None:
        super().__init__(
            api_key=None,
            base_url="http://vllm/v1",
            num_predict=64,
            supports_json_schema=supports_json_schema,
        )
        self.calls: list[tuple[str, dict, dict]] = []

    def _post_json(self, url: str, payload: dict, headers: dict) -> dict:
        self.calls.append((url, payload, headers))
        if url.endswith("/embeddings"):
            return {"data": [{"embedding": [0.1, 0.2]}]}
        return {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": '{"x": 2}'},
                }
            ]
        }


def test_vllm_uses_chat_completions_and_does_not_require_an_api_key() -> None:
    client = _StubCompatibleClient()

    assert client.extract_json(
        prompt="p", schema={"type": "object"}, model="Qwen/test", temperature=0.0
    ) == {"x": 2}
    assert client.embed(text="p", model="BAAI/test") == [0.1, 0.2]
    assert client.calls[0][0] == "http://vllm/v1/chat/completions"
    assert client.calls[1][0] == "http://vllm/v1/embeddings"
    assert "Authorization" not in client.calls[0][2]
    assert client.calls[0][1]["response_format"] == {"type": "json_object"}


def test_vllm_uses_server_json_schema_when_configured() -> None:
    client = _StubCompatibleClient(supports_json_schema=True)

    client.extract_json(
        prompt="p", schema={"type": "object"}, model="Qwen/test", temperature=0.0
    )

    assert client.response_format_mode == "json_schema"
    assert client.calls[0][1]["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "textpredopt_extraction",
            "strict": True,
            "schema": {"type": "object"},
        },
    }


def test_structured_json_rejects_non_finite_constants() -> None:
    client = _StubCompatibleClient()

    def response(*, url: str, payload: dict, headers: dict) -> dict:
        del url, payload, headers
        return {"choices": [{"message": {"content": '{"x": NaN}'}}]}

    client._post_json = response
    with pytest.raises(HostedResponseError, match="non-finite") as raised:
        client.extract_json(
            prompt="p", schema={"type": "object"}, model="Qwen/test", temperature=0.0
        )
    assert raised.value.reason == "non_finite_json"


def test_ollama_schema_compatibility_is_not_an_implicit_second_call() -> None:
    class UnsupportedSchemaSDK:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def chat(self, **kwargs: Any) -> dict:
            self.calls.append(kwargs)
            raise RuntimeError("cannot unmarshal object into string field format")

    sdk = UnsupportedSchemaSDK()
    client = OllamaHostedClient(sdk_client=sdk, max_retries=0)
    with pytest.raises(HostedResponseError):
        client.extract_json(
            prompt="p", schema={"type": "object"}, model="qwen", temperature=0.0
        )
    assert len(sdk.calls) == 1


def test_ollama_schema_compatibility_attempt_is_explicitly_budgeted() -> None:
    class UnsupportedSchemaSDK:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def chat(self, **kwargs: Any) -> dict:
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                raise RuntimeError("cannot unmarshal object into string field format")
            return {"message": {"content": '{"x": 1}'}}

    sdk = UnsupportedSchemaSDK()
    client = OllamaHostedClient(
        sdk_client=sdk,
        max_retries=0,
        allow_schema_fallback=True,
        schema_fallback_max_retries=0,
    )
    assert client.extract_json(
        prompt="p", schema={"type": "object"}, model="qwen", temperature=0.0
    ) == {"x": 1}
    assert len(sdk.calls) == 2
    assert sdk.calls[1]["format"] == "json"
    assert client.response_format_mode == "json_object_prompt_only_compatibility"


def test_ollama_schema_fallback_state_is_request_scoped() -> None:
    class FallbackThenSchemaSDK:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def chat(self, **kwargs: Any) -> dict:
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                raise RuntimeError("cannot unmarshal object into string field format")
            return {"message": {"content": '{"x": 1}'}}

    sdk = FallbackThenSchemaSDK()
    client = OllamaHostedClient(
        sdk_client=sdk,
        max_retries=0,
        allow_schema_fallback=True,
        schema_fallback_max_retries=0,
    )

    client.extract_json(
        prompt="first", schema={"type": "object"}, model="qwen", temperature=0.0
    )
    assert client.schema_fallback_attempted is True
    assert client.response_format_mode == "json_object_prompt_only_compatibility"

    client.extract_json(
        prompt="second", schema={"type": "object"}, model="qwen", temperature=0.0
    )
    assert client.schema_fallback_attempted is False
    assert client.response_format_mode == "json_schema"
    assert sdk.calls[2]["format"] == {"type": "object"}


def test_create_vllm_client_uses_vllm_endpoint_without_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.setenv("VLLM_BASE_URL", "http://node:8000/v1")
    client = create_hosted_client("vllm", num_predict=32)
    assert isinstance(client, OpenAICompatibleHostedClient)
    assert client.base_url == "http://node:8000/v1"
    assert client.api_key is None
    assert client.num_predict == 32
    assert client.max_retries == 0


@pytest.mark.parametrize("provider", ["vllm", "openai_compatible"])
def test_local_clients_ignore_openai_api_key(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-forwarded")
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    client = create_hosted_client(provider)
    assert client.api_key is None


def test_gemini_embedding_rejects_non_finite_values() -> None:
    client = GeminiHostedClient(api_key="secret", max_retries=0)
    client._post_json = lambda **kwargs: {
        "embedding": {"values": [0.1, float("nan")]}
    }
    with pytest.raises(HostedResponseError, match="non-finite"):
        client.embed(text="hello", model="gemini-embedding-001")


def test_endpoint_base_url_redaction_drops_credentials_and_query() -> None:
    assert redact_endpoint_url(
        "https://user:secret@vllm.example/v1?api_key=secret#fragment"
    ) == "https://vllm.example/v1"


def test_ollama_embedding_truncation_is_rejected() -> None:
    class TruncatedSDK:
        def embed(self, **kwargs: Any) -> dict:
            del kwargs
            return {"embeddings": [[0.1]], "truncated": True}

    client = OllamaHostedClient(sdk_client=TruncatedSDK())
    with pytest.raises(HostedResponseError, match="truncation"):
        client.embed(text="too long", model="embeddinggemma")


def test_ollama_truncation_retains_partial_response_and_provider_stats() -> None:
    partial = '{"predictions":[{"sku_id":"s","q10":0.0'

    class TruncatedSDK:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def chat(self, **kwargs: Any) -> dict[str, Any]:
            self.calls.append(kwargs)
            return {
                "message": {"role": "assistant", "content": partial},
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 2610,
                "eval_count": 512,
                "load_duration": 1_234,
                "prompt_eval_duration": 4_240,
                "eval_duration": 8_401,
                "total_duration": 12_641,
            }

    sdk = TruncatedSDK()
    client = OllamaHostedClient(sdk_client=sdk, max_retries=0)
    with pytest.raises(HostedResponseError, match="before completion") as raised:
        client.extract_json(
            prompt="p", schema={"type": "object"}, model="qwen", temperature=0.0
        )

    error = raised.value
    assert len(sdk.calls) == 1
    assert error.reason == "truncated"
    assert error.raw_response["message"]["content"] == partial
    assert error.response_evidence["response_text_prefix"] == partial
    assert error.response_evidence["usage"] == {
        "prompt_eval_count": 2610,
        "eval_count": 512,
    }
    assert error.response_evidence["durations"]["total_duration"] == 12_641
    assert error.response_evidence["finish_reason"] == "length"


def test_ollama_v3_completion_status_accepts_explicit_stop() -> None:
    class CompletedSDK:
        def chat(self, **_: Any) -> dict[str, Any]:
            return {
                "message": {"content": '{"x": 1}'},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 7,
                "eval_count": 3,
                "total_duration": 11,
            }

    result = OllamaHostedClient(
        sdk_client=CompletedSDK(),
        max_retries=0,
        completion_status_policy="ollama_done_true_stop_v1",
    ).extract_json(
        prompt="p", schema={"type": "object"}, model="qwen", temperature=0.0
    )
    assert result == {"x": 1}
    assert result.response_evidence["raw_response"]["done_reason"] == "stop"
    assert result.response_evidence["usage"] == {
        "prompt_eval_count": 7,
        "eval_count": 3,
    }


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (
            {"message": {"content": '{"x": 1}'}, "prompt_eval_count": 7},
            "provider_status_missing",
        ),
        (
            {
                "message": {"content": '{"x": 1}'},
                "done": True,
                "prompt_eval_count": 7,
            },
            "provider_status_missing",
        ),
        (
            {
                "message": {"content": '{"x": 1}'},
                "done": False,
                "prompt_eval_count": 7,
            },
            "truncated",
        ),
        (
            {
                "message": {"content": '{"x": 1}'},
                "done": True,
                "done_reason": "length",
                "prompt_eval_count": 7,
            },
            "truncated",
        ),
        (
            {
                "message": {"content": '{"x": 1}'},
                "done": True,
                "done_reason": "refusal",
                "prompt_eval_count": 7,
            },
            "provider_refusal",
        ),
    ],
)
def test_ollama_v3_completion_status_rejects_nonterminal_or_missing_status(
    response: dict[str, Any], reason: str
) -> None:
    class StatusSDK:
        def chat(self, **_: Any) -> dict[str, Any]:
            return response

    client = OllamaHostedClient(
        sdk_client=StatusSDK(),
        max_retries=0,
        completion_status_policy="ollama_done_true_stop_v1",
    )
    with pytest.raises(HostedResponseError) as raised:
        client.extract_json(
            prompt="p", schema={"type": "object"}, model="qwen", temperature=0.0
        )
    assert raised.value.reason == reason
    assert raised.value.raw_response == response
    assert raised.value.response_evidence["usage"]["prompt_eval_count"] == 7


def test_ollama_success_retains_request_scoped_usage_without_shared_state() -> None:
    class SuccessfulSDK:
        def __init__(self, content: str) -> None:
            self.content = content

        def chat(self, **_: Any) -> dict[str, Any]:
            return {
                "message": {"content": self.content},
                "done_reason": "stop",
                "prompt_eval_count": 3,
                "eval_count": 2,
                "total_duration": 5,
            }

    result = OllamaHostedClient(
        sdk_client=SuccessfulSDK('{"x": 1}')
    ).extract_json(prompt="p", schema={"type": "object"}, model="qwen", temperature=0.0)
    assert result == {"x": 1}
    assert result.response_evidence["usage"] == {
        "prompt_eval_count": 3,
        "eval_count": 2,
    }
    assert result.response_evidence["durations"] == {"total_duration": 5}
    assert result.response_evidence["finish_reason"] == "stop"


def test_ollama_malformed_byte_content_is_retained_as_lossless_audit_value() -> None:
    raw_bytes = b'{"x":'

    class MalformedSDK:
        def chat(self, **_: Any) -> dict[str, Any]:
            return {"message": {"content": raw_bytes}}

    client = OllamaHostedClient(sdk_client=MalformedSDK())
    with pytest.raises(HostedResponseError) as raised:
        client.extract_json(
            prompt="p", schema={"type": "object"}, model="qwen", temperature=0.0
        )
    encoded = raised.value.raw_response["message"]["content"]
    assert encoded["encoding"] == "base64"
    assert base64.b64decode(encoded["data"]) == raw_bytes


def test_cached_semantic_failure_keeps_provider_envelope_and_has_no_payload(tmp_path: Path) -> None:
    partial = '{"x": 1'

    class TruncatedSDK:
        def chat(self, **_: Any) -> dict[str, Any]:
            return {
                "message": {"content": partial},
                "done_reason": "length",
                "prompt_eval_count": 11,
                "eval_count": 4,
                "total_duration": 99,
            }

    class TinyExtractor(CachedHostedExtractor):
        extractor_id = "tiny-hosted-evidence"
        representation_kind = "tiny"
        schema_version = "tiny_v1"

        def __init__(self, root: Path) -> None:
            self.client = OllamaHostedClient(sdk_client=TruncatedSDK())
            self.cache_store = CacheStore(root, mode="readwrite")

        def cache_identity(self, instance: Instance) -> dict[str, Any]:
            return {"instance_id": instance.instance_id, "extractor": self.extractor_id}

        def call_model(self, instance: Instance) -> Any:
            return self.client.extract_json(
                prompt=instance.instance_id,
                schema={"type": "object"},
                model="qwen",
                temperature=0.0,
            )

        def parse_output(self, raw_output: Any) -> tuple[dict[str, Any], bool]:
            if not isinstance(raw_output, dict) or "x" not in raw_output:
                return {}, False
            return {"x": raw_output["x"]}, True

    instance = Instance(
        instance_id="tiny-1",
        split="val",
        text_docs=[TextDocument(doc_id="d", doc_type="note", text="anchor")],
        structured_covariates={},
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )
    extractor = TinyExtractor(tmp_path / "cache")
    entry = extractor.cache_entry(instance)
    assert entry.parse_ok is False
    assert entry.payload == {}
    assert entry.raw_output["message"]["content"] == partial
    assert entry.metadata["status"] == "failed"
    assert entry.metadata["usage"]["eval_count"] == 4
    assert entry.metadata["response_evidence"]["finish_reason"] == "length"
    # The serialized cache must preserve the same private audit evidence.
    on_disk = json.loads(extractor.cache_store.entry_path(entry.key).read_text())
    assert on_disk["raw_output"]["message"]["content"] == partial
    assert on_disk["metadata"]["response_evidence"]["usage"]["prompt_eval_count"] == 11


def test_cached_semantic_success_keeps_provider_envelope_and_stats(tmp_path: Path) -> None:
    class SuccessfulSDK:
        def chat(self, **_: Any) -> dict[str, Any]:
            return {
                "message": {"content": '{"x": 1}'},
                "done_reason": "stop",
                "prompt_eval_count": 3,
                "eval_count": 2,
                "total_duration": 5,
            }

    class TinyExtractor(CachedHostedExtractor):
        extractor_id = "tiny-hosted-success-evidence"
        representation_kind = "tiny"
        schema_version = "tiny_v1"

        def __init__(self, root: Path) -> None:
            self.client = OllamaHostedClient(sdk_client=SuccessfulSDK())
            self.cache_store = CacheStore(root, mode="readwrite")

        def cache_identity(self, instance: Instance) -> dict[str, Any]:
            return {"instance_id": instance.instance_id, "extractor": self.extractor_id}

        def call_model(self, instance: Instance) -> Any:
            return self.client.extract_json(
                prompt=instance.instance_id,
                schema={"type": "object"},
                model="qwen",
                temperature=0.0,
            )

        def parse_output(self, raw_output: Any) -> tuple[dict[str, Any], bool]:
            if not isinstance(raw_output, dict) or "x" not in raw_output:
                return {}, False
            return {"x": raw_output["x"]}, True

    instance = Instance(
        instance_id="tiny-success-1",
        split="val",
        text_docs=[TextDocument(doc_id="d", doc_type="note", text="anchor")],
        structured_covariates={},
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )
    extractor = TinyExtractor(tmp_path / "cache")
    entry = extractor.cache_entry(instance)
    assert entry.parse_ok is True
    assert entry.payload == {"x": 1}
    assert entry.metadata["usage"] == {"prompt_eval_count": 3, "eval_count": 2}
    evidence = entry.metadata["response_evidence"]
    assert evidence["response_text_prefix"] == '{"x": 1}'
    assert evidence["durations"] == {"total_duration": 5}
    assert evidence["finish_reason"] == "stop"

    on_disk = json.loads(extractor.cache_store.entry_path(entry.key).read_text())
    assert on_disk["metadata"]["response_evidence"]["raw_response"]["message"]["content"] == '{"x": 1}'


def test_real_ollama_sdk_responses_survive_semantic_and_direct_serialization(
    tmp_path: Path,
) -> None:
    """Exercise the installed Pydantic SDK models, rather than dict stubs."""

    ollama = pytest.importorskip("ollama")
    ChatResponse = ollama.ChatResponse
    Message = ollama.Message

    success_semantic_text = '{"x": 1}'
    failure_text = '{"x": 1'
    success_direct_text = (
        '{"predictions":[{"sku_id":"s","q10":0.0,"q50":1.0,"q90":2.0}]}'
    )
    failure_direct_text = '{"predictions":[{"sku_id":"s","q10":0.0'

    def response(*, content: str, done_reason: str, total_duration: int) -> Any:
        return ChatResponse(
            model="qwen2.5:3b",
            created_at="2026-09-19T00:00:00Z",
            done=True,
            done_reason=done_reason,
            total_duration=total_duration,
            load_duration=1_000,
            prompt_eval_count=13,
            prompt_eval_duration=2_000,
            eval_count=7,
            eval_duration=3_000,
            message=Message(role="assistant", content=content),
        )

    class OneResponseSDK:
        def __init__(self, value: Any) -> None:
            self.value = value
            self.calls = 0

        def chat(self, **_: Any) -> Any:
            self.calls += 1
            return self.value

    class TinyExtractor(CachedHostedExtractor):
        extractor_id = "tiny-typed-ollama-evidence"
        representation_kind = "tiny"
        schema_version = "tiny_v1"

        def __init__(self, root: Path, sdk_response: Any) -> None:
            self.client = OllamaHostedClient(
                sdk_client=OneResponseSDK(sdk_response), max_retries=0
            )
            self.cache_store = CacheStore(root, mode="readwrite")

        def cache_identity(self, instance: Instance) -> dict[str, Any]:
            return {"instance_id": instance.instance_id, "extractor": self.extractor_id}

        def call_model(self, instance: Instance) -> Any:
            return self.client.extract_json(
                prompt=instance.instance_id,
                schema={"type": "object"},
                model="qwen2.5:3b",
                temperature=0.0,
            )

        def parse_output(self, raw_output: Any) -> tuple[dict[str, Any], bool]:
            if not isinstance(raw_output, dict) or "x" not in raw_output:
                return {}, False
            return {"x": raw_output["x"]}, True

    semantic_instance = Instance(
        instance_id="typed-semantic",
        split="val",
        text_docs=[TextDocument(doc_id="d", doc_type="note", text="anchor")],
        structured_covariates={},
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )
    semantic_success_extractor = TinyExtractor(
        tmp_path / "semantic-success",
        response(content=success_semantic_text, done_reason="stop", total_duration=50_000),
    )
    semantic_success = semantic_success_extractor.cache_entry(semantic_instance)
    assert semantic_success.parse_ok is True
    assert semantic_success.payload == {"x": 1}
    success_evidence = semantic_success.metadata["response_evidence"]
    assert success_evidence["raw_response"]["message"]["content"] == success_semantic_text
    assert success_evidence["response_text_prefix"] == success_semantic_text
    assert success_evidence["usage"] == {
        "prompt_eval_count": 13,
        "eval_count": 7,
    }
    assert success_evidence["durations"] == {
        "total_duration": 50_000,
        "load_duration": 1_000,
        "prompt_eval_duration": 2_000,
        "eval_duration": 3_000,
    }
    assert success_evidence["finish_reason"] == "stop"
    semantic_success_disk = json.loads(
        semantic_success_extractor.cache_store.entry_path(semantic_success.key).read_text()
    )
    assert (
        semantic_success_disk["metadata"]["response_evidence"]["raw_response"]["model"]
        == "qwen2.5:3b"
    )

    semantic_failure_extractor = TinyExtractor(
        tmp_path / "semantic-failure",
        response(content=failure_text, done_reason="length", total_duration=60_000),
    )
    semantic_failure = semantic_failure_extractor.cache_entry(semantic_instance)
    assert semantic_failure.parse_ok is False
    assert semantic_failure.payload == {}
    failure_evidence = semantic_failure.metadata["response_evidence"]
    assert failure_evidence["raw_response"]["message"]["content"] == failure_text
    assert failure_evidence["response_text_prefix"] == failure_text
    assert failure_evidence["usage"] == {
        "prompt_eval_count": 13,
        "eval_count": 7,
    }
    assert failure_evidence["durations"]["total_duration"] == 60_000
    assert failure_evidence["finish_reason"] == "length"
    semantic_failure_disk = json.loads(
        semantic_failure_extractor.cache_store.entry_path(semantic_failure.key).read_text()
    )
    assert semantic_failure_disk["payload"] == {}
    assert (
        semantic_failure_disk["metadata"]["response_evidence"]["response_text_prefix"]
        == failure_text
    )

    direct_instance = Instance(
        instance_id="typed-direct",
        split="val",
        text_docs=[TextDocument(doc_id="d", doc_type="note", text="anchor")],
        structured_covariates={
            "context": {
                "task_type": "demandshift",
                "anchor_date": "2025-01-01",
                "region": "NE",
                "season_week": 2,
            },
            "skus": [{"sku_id": "s", "base_demand": 10.0}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={"sku_targets": [{"sku_id": "s", "realized_demand": 1.0}]},
        optimization_metadata={"oracle_quantiles": {"q50": 1.0}, "capacity": 4.0},
    )
    direct_success_root = tmp_path / "direct-success"
    direct_success = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "ollama",
            "model": "qwen2.5:3b",
            "cache_dir": str(direct_success_root / "cache"),
            "timeout_seconds": 30,
        },
        client=OllamaHostedClient(
            sdk_client=OneResponseSDK(
                response(
                    content=success_direct_text,
                    done_reason="stop",
                    total_duration=70_000,
                )
            ),
            max_retries=0,
        ),
        trace_dir=direct_success_root / "traces",
    ).predict_instance(direct_instance)
    assert direct_success.parse_ok is True
    assert len(direct_success.prediction_records) == 1
    assert direct_success.response_evidence["raw_response"]["message"]["content"] == success_direct_text
    assert direct_success.trace["response_evidence"]["usage"]["eval_count"] == 7
    assert direct_success.trace["response_evidence"]["durations"]["total_duration"] == 70_000
    direct_success_disk = json.loads(
        (direct_success_root / "cache")
        .joinpath(direct_success.cache_key[:2], f"{direct_success.cache_key}.json")
        .read_text()
    )
    assert direct_success_disk["parse_ok"] is True
    assert direct_success_disk["metadata"]["response_evidence"]["finish_reason"] == "stop"

    direct_failure_root = tmp_path / "direct-failure"
    direct_failure = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "ollama",
            "model": "qwen2.5:3b",
            "cache_dir": str(direct_failure_root / "cache"),
            "timeout_seconds": 30,
        },
        client=OllamaHostedClient(
            sdk_client=OneResponseSDK(
                response(
                    content=failure_direct_text,
                    done_reason="length",
                    total_duration=80_000,
                )
            ),
            max_retries=0,
        ),
        trace_dir=direct_failure_root / "traces",
    ).predict_instance(direct_instance)
    assert direct_failure.parse_ok is False
    assert direct_failure.output is None
    assert direct_failure.prediction_records == []
    assert direct_failure.raw_output["message"]["content"] == failure_direct_text
    assert direct_failure.trace["status"] == "failed"
    assert direct_failure.trace["response_evidence"]["response_text_prefix"] == failure_direct_text
    assert direct_failure.trace["response_evidence"]["usage"]["prompt_eval_count"] == 13
    assert direct_failure.trace["response_evidence"]["durations"]["total_duration"] == 80_000
    direct_failure_disk = json.loads(
        (direct_failure_root / "cache")
        .joinpath(direct_failure.cache_key[:2], f"{direct_failure.cache_key}.json")
        .read_text()
    )
    assert direct_failure_disk["parse_ok"] is False
    assert direct_failure_disk["payload"] == {}
    assert direct_failure_disk["metadata"]["response_evidence"]["finish_reason"] == "length"
