"""Fuel Direct keeps the archived parser limits, the single fresh attempt, and a Batch-valid Luna schema."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request
from unittest.mock import Mock

import pytest

from textpredopt.harness.schemas import Instance, PredictionRecord, TextDocument
from textpredopt.pipeline import evaluate as evaluation, run
from textpredopt.pipeline._io import json_rows, write_jsonl
from textpredopt.pipeline.build import RequestBuilder, luna_direct_schema
from textpredopt.pipeline.configuration import GEMMA_REVISIONS, MODELS, config
from textpredopt.pipeline.forecast import FitData
from textpredopt.pipeline.periods import MaterializedPeriod
from textpredopt.pipeline.replies import Replies
from textpredopt.pipeline.run import FUEL_RESPONSE_MAX_BYTES, VLLMBackend, normalize_reply, run_requests
from textpredopt.prediction.direct import direct_json_schema

SCHEMA = direct_json_schema("timemmd_energy", prediction_kind="binary_probability")
GOOD = json.dumps({"predictions": [{"sku_id": "a", "probability": 0.25}]})
STRICT_KEYWORDS = {"type", "properties", "required", "additionalProperties", "enum", "description",
                   "minimum", "maximum", "items", "anyOf"}


def _request(model: str = "gemma_e2b", task: str = "timemmd") -> dict[str, Any]:
    return {"id": "r1", "task": task, "method": "direct", "schema": SCHEMA,
            "body": {"model": MODELS[model], "messages": [{"role": "user", "content": "p"}]}}


def strict_problems(schema: dict[str, Any], path: str = "$") -> list[str]:
    """Copy of the Batch bundle check: allowed keywords, closed objects, all properties required."""
    out = [f"{path}: keyword {key}" for key in schema if key not in STRICT_KEYWORDS]
    if schema.get("type") == "object":
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is not False:
            out.append(f"{path}: additionalProperties not false")
        if sorted(schema.get("required", [])) != sorted(props):
            out.append(f"{path}: required != properties")
        for key, value in props.items():
            out += strict_problems(value, f"{path}.{key}")
    if isinstance(schema.get("items"), dict):
        out += strict_problems(schema["items"], path + "[]")
    for item in schema.get("anyOf", []):
        out += strict_problems(item, path + "|")
    return out


def test_duplicate_keys_are_rejected_at_any_depth() -> None:
    """A repeated probability would otherwise keep its last value."""
    top = '{"predictions": [{"sku_id": "a", "probability": 0.1, "probability": 0.9}]}'
    nested = '{"predictions": [{"sku_id": "a", "probability": 0.1}], "predictions": []}'
    for text in (top, nested):
        assert normalize_reply(_request(), text, "stop")["status"] == "invalid_json"
    assert normalize_reply(_request(), GOOD, "stop")["status"] == "ok"
    # Other tasks keep the plain parser.
    assert normalize_reply(_request(task="amazon"), top, "stop")["status"] != "invalid_json"


def test_oversize_and_nonfinite_replies_are_rejected() -> None:
    """The archived parser bounds the reply at 65,536 bytes and refuses NaN."""
    padded = GOOD[:-1] + ',"x":"' + "y" * FUEL_RESPONSE_MAX_BYTES + '"}'
    assert normalize_reply(_request(), padded, "stop")["status"] == "invalid_json"
    nan = '{"predictions": [{"sku_id": "a", "probability": NaN}]}'
    assert normalize_reply(_request(), nan, "stop")["status"] == "invalid_json"


def _backend(texts: list[str], calls: list[int]) -> VLLMBackend:
    def transport(url: str, body: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        return {"choices": [{"finish_reason": "stop", "message": {"content": texts[min(len(calls), len(texts)) - 1]}}]}
    return VLLMBackend("http://localhost:8000/v1", transport=transport)


def test_e2b_retries_once_and_only_after_an_invalid_reply() -> None:
    """A valid first reply is kept, an invalid one gets exactly one fresh attempt, and the ID is unchanged."""
    calls: list[int] = []
    [kept] = _backend([GOOD, GOOD], calls).replies([_request()])
    assert len(calls) == 1 and kept["attempt"] == 1 and kept["status"] == "ok"
    calls.clear()
    [retried] = _backend(["not json", GOOD, GOOD], calls).replies([_request()])
    assert len(calls) == 2 and retried["id"] == "r1"
    assert (retried["attempt"], retried["first_attempt_status"], retried["status"]) == (2, "invalid_json", "ok")
    calls.clear()
    [failed] = _backend(["not json", "still not json", GOOD], calls).replies([_request()])
    assert len(calls) == 2 and failed["status"] == "invalid_json" and failed["attempt"] == 2
    calls.clear()
    out_of_range = json.dumps({"predictions": [{"sku_id": "a", "probability": 1.5}]})
    [range_reply] = _backend([out_of_range, GOOD], calls).replies([_request()])
    assert len(calls) == 2 and range_reply["status"] == "ok" and range_reply["attempt"] == 2


def test_other_models_and_tasks_make_one_attempt() -> None:
    """Only Gemma-E2B Fuel Direct requests are requested again."""
    for request in (_request("gemma_e4b"), _request("gemma_e2b", task="amazon")):
        calls: list[int] = []
        [reply] = _backend(["not json", GOOD], calls).replies([request])
        assert len(calls) == 1 and "attempt" not in reply and reply["status"] == "invalid_json"


def _response(content: str, model: str | None = None) -> dict[str, Any]:
    response: dict[str, Any] = {"choices": [{"finish_reason": "stop", "message": {"content": content}}]}
    if model is not None:
        response["model"] = model
    return response


@pytest.mark.parametrize("failure,status", [
    (408, "http_408"), (429, "http_429"), (503, "http_503"),
    (TimeoutError(), "transport_timeout"), (URLError(TimeoutError()), "transport_timeout"),
    (ConnectionResetError(), "transport_error"), (b"<html>", "transport_invalid_response"),
])
def test_request_failure_keeps_bundle_complete(
    failure: int | Exception | bytes, status: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay the failed Fuel request through fallback after saving both successes."""
    bundle, output = tmp_path / "requests.jsonl", tmp_path / "replies.jsonl"
    period = MaterializedPeriod("timemmd", "1", 13, tmp_path)
    test = [Instance(key, "test_id", [TextDocument("doc", "Fuel prices rose.", "market_fact")],
                     {"skus": [{"sku_id": "a"}]}, None, {}, {})
            for key in ("first", "failed", "last")]
    builder = RequestBuilder("gemma_e2b", "direct", "timemmd", config("timemmd")["optimizer"])
    write_jsonl(bundle, ({**builder.request(week), "id": week.instance_id, "model": "gemma_e2b",
                          "task": "timemmd", "method": "direct", "expected_ids": ["a"],
                          "members": [[period.unit, week.split, week.instance_id]]} for week in test))
    good = json.dumps(_response(GOOD)).encode()
    outcomes = iter((good, failure, good))

    def urlopen(request: Request, *, timeout: int) -> BytesIO:
        result = next(outcomes)
        if isinstance(result, int):
            raise HTTPError(request.full_url, result, "test failure", {}, BytesIO())
        if isinstance(result, Exception):
            raise result
        assert timeout == run.REQUEST_TIMEOUT_SECONDS
        return BytesIO(result)

    monkeypatch.setattr(run, "urlopen", urlopen)
    assert run_requests(bundle, output, VLLMBackend()) == 3
    first, failed, last = json_rows(output)
    assert [(row["id"], row["status"], row["attempt"]) for row in (first, failed, last)] == [
        ("first", "ok", 1), ("failed", status, 1), ("last", "ok", 1),
    ]
    assert failed["raw_output"] is None and "served_model" not in failed
    assert builder.direct is not None and builder.direct.output_policy is not None
    fallback = PredictionRecord("failed", "a", "notext", split="test_id", prediction_kind="binary_probability",
                                probability=0.75, raw_probability=0.75,
                                output_policy=builder.direct.output_policy.identity())
    forecast = Mock(return_value=([fallback], {}))
    monkeypatch.setattr(evaluation, "forecast", forecast)
    [result] = evaluation._predict(period, FitData("timemmd", 13, [], [], test), ("direct",), ("linear",),
                                   tmp_path, "gemma_e2b", Replies(bundle, output), None, "validation_loss")
    forecast.assert_called_once()
    assert forecast.call_args.args[1:3] == ("linear", "notext")
    assert result.selected["fallback_count"] == 1
    assert {record.instance_id: record.probability for record in result.records} == {
        "first": 0.25, "failed": 0.75, "last": 0.25,
    }


@pytest.mark.parametrize("model_format", ["omitted", "alias", "bare", "qualified", "tag"])
def test_vllm_resolves_response_identity(model_format: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the configured SHA for aliases and preserve reported checkpoints."""
    monkeypatch.delenv("TEXTPREDOPT_VLLM_MODEL_REVISION", raising=False)
    alias, sha = MODELS["gemma_e2b"], GEMMA_REVISIONS["gemma_e2b"]
    reported = {"omitted": None, "alias": alias, "bare": sha, "qualified": f"gemma-4-E2B-it@{sha}",
                "tag": f"{alias}@release-1"}[model_format]
    [reply] = VLLMBackend(transport=lambda *_: _response(GOOD, reported)).replies([_request()])
    assert reply["served_model"] == (f"{alias}@{sha}" if reported in (None, alias) else reported)
    assert reply.get("served_model_source") == ("configured" if reported in (None, alias) else None)


@pytest.mark.parametrize("override", [None, "1" * 40])
@pytest.mark.parametrize("attempt", [1, 2])
def test_vllm_rejects_a_checkpoint_different_from_the_config(
    override: str | None, attempt: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a checkpoint mismatch on either Fuel attempt, including with an environment override."""
    monkeypatch.delenv("TEXTPREDOPT_VLLM_MODEL_REVISION", raising=False)
    if override:
        monkeypatch.setenv("TEXTPREDOPT_VLLM_MODEL_REVISION", override)
    responses = iter([_response("invalid")] * (attempt - 1) + [_response(GOOD, "2" * 40)])
    with pytest.raises(ValueError, match="differs from configured SHA"):
        list(VLLMBackend(transport=lambda *_: next(responses)).replies([_request()]))


def test_fuel_retry_records_the_second_response_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """A known checkpoint can appear as a qualified ID and a bare SHA on successive attempts."""
    sha = "3" * 40
    monkeypatch.setenv("TEXTPREDOPT_VLLM_MODEL_REVISION", sha)
    responses = iter((_response("invalid", f"{MODELS['gemma_e2b']}@{sha}"), _response(GOOD, sha)))
    [reply] = VLLMBackend(transport=lambda *_: next(responses)).replies([_request()])
    assert (reply["attempt"], reply["status"], reply["served_model"]) == (2, "ok", sha)
    assert "served_model_source" not in reply


def test_fuel_retry_rejects_conflicting_revision_ids() -> None:
    """Reject a model change across attempts even when the reported revisions are opaque tags."""
    alias = MODELS["gemma_e2b"]
    responses = iter((_response("invalid", f"{alias}@release-1"), _response(GOOD, f"{alias}@release-2")))
    with pytest.raises(ValueError, match="Conflicting served model identities"):
        list(VLLMBackend(transport=lambda *_: next(responses)).replies([_request()]))


def test_luna_fuel_wire_schema_passes_the_strict_check() -> None:
    """The archived schema has seven strict-mode violations and the wire copy has none."""
    assert len(strict_problems(SCHEMA)) == 7
    wire = luna_direct_schema("timemmd", SCHEMA)
    assert strict_problems(wire) == []
    assert SCHEMA["properties"]["predictions"]["minItems"] == 1
    assert SCHEMA["properties"]["predictions"]["items"]["properties"]["sku_id"]["minLength"] == 1
    assert "$schema" in SCHEMA and "x-forecast-statistic" in SCHEMA


@pytest.mark.parametrize("key", ["x-prediction-kind", "$schema", "title"])
def test_wire_schema_drops_annotations(key: str) -> None:
    """Annotations are removed from the copy only."""
    assert key not in luna_direct_schema("timemmd", SCHEMA)
