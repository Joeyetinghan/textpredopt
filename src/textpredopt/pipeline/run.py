"""Send built requests to a backend and save replies for offline evaluation."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from http.client import HTTPException
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from textpredopt.prediction.direct import validate_direct_output

from ._io import digest, json_rows, json_text, require_distinct_output, write_jsonl
from .configuration import GEMMA_REVISIONS, MODELS

VLLM_DEFAULT_URL = "http://localhost:8000/v1"
REQUEST_TIMEOUT_SECONDS = 300
FUEL_RESPONSE_MAX_BYTES = 65_536
Transport = Callable[[str, dict[str, Any]], dict[str, Any]]
_CHECKPOINT_SHA = re.compile(r"[0-9a-fA-F]{40}")
_REVISION_ID = re.compile(r"(?:[\w.-]+/[\w.-]+|gemma-4[\w.-]+)@[\w.-]+", re.ASCII)
_GEMMA_REVISIONS_BY_ALIAS = {MODELS[key]: sha for key, sha in GEMMA_REVISIONS.items()}


class Backend(Protocol):
    """An inference backend yields one normalized reply for each submitted ID."""

    def replies(self, requests: list[dict[str, Any]]) -> Iterable[dict[str, Any]]:
        """Return replies keyed by the request ID, in any order."""


def load_requests(path: Path) -> list[dict[str, Any]]:
    """Read a request bundle and reject duplicate IDs."""
    requests = list(json_rows(path))
    if not requests:
        raise ValueError("Request bundle is empty")
    if len({row["id"] for row in requests}) != len(requests):
        raise ValueError("Duplicate request IDs")
    return requests


def is_fuel_direct(request: dict[str, Any]) -> bool:
    """Return whether a request is a Fuel Purchase Timing Direct request."""
    return request.get("task") == "timemmd" and request.get("method") == "direct"


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant: {name}")


def parse_fuel_direct_json(text: str) -> Any:
    """Parse a Fuel Direct reply as the archived parser did.

    The reply may not exceed 65,536 UTF-8 bytes, may not repeat an object key at any
    depth, and may not contain NaN or infinity constants. Raises ``ValueError``.
    """
    if len(text.encode("utf-8")) > FUEL_RESPONSE_MAX_BYTES:
        raise ValueError("response exceeds the byte bound")
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("response is nested too deeply") from exc


def _checkpoint_sha(model: str) -> str | None:
    revision = model.rsplit("@", 1)[-1]
    return revision.lower() if _CHECKPOINT_SHA.fullmatch(revision) else None


def same_served_model(first: str, second: str) -> bool:
    """Compare exact identities, including equivalent bare and qualified checkpoints."""
    if first == second:
        return True
    sha = _checkpoint_sha(first)
    if sha is None or sha != _checkpoint_sha(second):
        return False
    if "@" not in first or "@" not in second:
        return True
    return first.split("@", 1)[0].removeprefix("google/") == second.split("@", 1)[0].removeprefix("google/")


def normalize_reply(request: dict[str, Any], text: str, finish: str, *, served_model: str | None = None) -> dict[str, Any]:
    """Classify transport success and required keys before task-specific parsing."""
    reply: dict[str, Any] = {"id": request["id"], "status": finish, "raw_output": None}
    if served_model and served_model != request["body"]["model"]:
        if (_CHECKPOINT_SHA.fullmatch(served_model) or _REVISION_ID.fullmatch(served_model)
                or re.fullmatch(r"[\w.-]+@[0-9a-fA-F]{40}", served_model, re.ASCII)
                or re.fullmatch(r"gpt-6-luna[-.\w]*", served_model)):
            reply["served_model"] = served_model
        else:
            reply["served_model"] = "served-id-sha256:" + digest(served_model.encode("utf-8", errors="surrogatepass"))
    if finish != "stop":
        return reply
    try:
        payload = parse_fuel_direct_json(text) if is_fuel_direct(request) else json.loads(text)
        json_text(payload).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        reply["status"] = "invalid_json"
        return reply
    schema = request["schema"]
    properties = schema.get("properties", {})
    if (not isinstance(payload, dict) or not set(schema.get("required", properties)) <= payload.keys()
            or (schema.get("additionalProperties") is False and payload.keys() - properties.keys())):
        reply["status"] = "invalid_keys"
        return reply
    rows = properties.get("predictions", {})
    if rows.get("type") == "array":
        values = payload.get("predictions")
        if not isinstance(values, list) or not rows.get("minItems", 0) <= len(values) <= rows.get("maxItems", len(values)):
            reply["status"] = "invalid_rows"
            return reply
    reply.update(status="ok", raw_output=payload)
    return reply


def _post_json(url: str, body: dict[str, Any]) -> dict[str, Any]:
    request = Request(url, data=json_text(body).encode("utf-8"),
                      headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
        return json.load(response)


class VLLMBackend:
    """Run Gemma requests against a local vLLM chat-completions server."""

    def __init__(self, base_url: str | None = None, *, transport: Transport = _post_json) -> None:
        """Read the server base from the environment unless supplied explicitly."""
        self.url = (base_url or os.environ.get("TEXTPREDOPT_VLLM_URL", VLLM_DEFAULT_URL)).rstrip("/")
        self.model_revision = os.environ.get("TEXTPREDOPT_VLLM_MODEL_REVISION")
        if self.model_revision and not _CHECKPOINT_SHA.fullmatch(self.model_revision):
            raise ValueError("TEXTPREDOPT_VLLM_MODEL_REVISION must be a 40-character checkpoint SHA")
        self.transport = transport

    def _request_reply(self, request: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self.transport(f"{self.url}/chat/completions", request["body"])
        except HTTPError as exc:
            if exc.code not in (400, 408, 413, 422, 429) and not 500 <= exc.code < 600:
                raise
            exc.close()
            return normalize_reply(request, "", f"http_{exc.code}")
        except URLError as exc:
            status = "transport_timeout" if isinstance(exc.reason, TimeoutError) else "transport_error"
            return normalize_reply(request, "", status)
        except TimeoutError:
            return normalize_reply(request, "", "transport_timeout")
        except (OSError, HTTPException):
            return normalize_reply(request, "", "transport_error")
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
            return normalize_reply(request, "", "transport_invalid_response")
        choices = response.get("choices") if isinstance(response, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return normalize_reply(request, "", "transport_invalid_response")
        choice = choices[0]
        finish = choice.get("finish_reason") or "missing_finish_reason"
        if not isinstance(finish, str) or not finish.isascii():
            return normalize_reply(request, "", "transport_invalid_response")
        if finish.startswith(("http_", "transport_")):
            return normalize_reply(request, "", finish)

        alias = request["body"]["model"]
        revision = self.model_revision or _GEMMA_REVISIONS_BY_ALIAS.get(alias)
        served = response.get("model")
        if served is not None and (not isinstance(served, str) or not served):
            return normalize_reply(request, "", "transport_invalid_response")
        configured = served is None or served == alias
        if configured:
            served = f"{alias}@{revision.lower()}" if revision else None
        elif revision and (reported := _checkpoint_sha(served)) and reported != revision.lower():
            raise ValueError(f"Served checkpoint {reported} differs from configured SHA {revision} for {alias}")
        message = choice.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        reply = normalize_reply(request, content if isinstance(content, str) else "", finish, served_model=served)
        if configured and served is not None:
            reply["served_model_source"] = "configured"
        return reply

    def replies(self, requests: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        """Send one chat request at a time with the built decoding settings."""
        if any(request["body"]["model"] == MODELS["gpt6_luna"] for request in requests):
            raise ValueError("GPT-6-Luna requests require the OpenAI Batch backend")
        for request in requests:
            reply = self._request_reply(request)
            if is_fuel_direct(request) and request["body"]["model"] == MODELS["gemma_e2b"]:
                reply["attempt"] = 1
                if fuel_reply_is_invalid(reply, request.get("expected_ids")):
                    retry = self._request_reply(request)
                    first_model, second_model = reply.get("served_model"), retry.get("served_model")
                    if first_model and second_model and not same_served_model(first_model, second_model):
                        raise ValueError(f"Conflicting served model identities across Fuel attempts for {request['id']}")
                    retry.update(attempt=2, first_attempt_status=reply["status"])
                    reply = retry
            yield reply


def fuel_reply_is_invalid(reply: dict[str, Any], expected_ids: Sequence[str] | None = None) -> bool:
    """Return whether a Fuel Direct reply is invalid output that earns one fresh attempt.

    A reply is invalid if the model finished without a usable stop (including a cut-off
    reply), or if evaluation would reject its rows. The rows are checked with the same
    validation evaluation uses: exactly ``sku_id`` and a finite probability in [0, 1],
    and, when ``expected_ids`` is given, each listed series exactly once in the listed
    order. Failed calls such as HTTP errors are final and are not requested again.
    """
    if reply["status"].startswith(("http_", "transport_")):
        return False
    if reply["status"] != "ok":
        return True
    try:
        validate_direct_output("timemmd_energy", reply["raw_output"], expected_ids=expected_ids,
                               prediction_kind="binary_probability", strict_target_order=True)
    except ValueError:
        return True
    return False


def run_requests(bundle: Path, output: Path, backend: Backend) -> int:
    """Run a bundle and publish replies once every request ID has an answer."""
    require_distinct_output(output, bundle)
    requests = load_requests(bundle)
    expected = {request["id"] for request in requests}
    seen: set[str] = set()

    def _checked_replies() -> Iterator[dict[str, Any]]:
        for reply in backend.replies(requests):
            request_id = reply["id"]
            if request_id not in expected or request_id in seen:
                raise ValueError(f"Unexpected or duplicate reply ID: {request_id}")
            seen.add(request_id)
            yield reply
        if seen != expected:
            raise ValueError(f"Backend returned {len(seen)} of {len(expected)} replies")

    write_jsonl(output, _checked_replies())
    return len(seen)
