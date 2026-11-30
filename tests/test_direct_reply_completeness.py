"""Fuel Direct retries follow evaluation's row validation, and absent Direct replies are errors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from textpredopt.pipeline.configuration import MODELS
from textpredopt.pipeline.run import VLLMBackend, fuel_reply_is_invalid
from textpredopt.pipeline.replies import Replies
from textpredopt.prediction.direct import direct_json_schema

SCHEMA = direct_json_schema("timemmd_energy", prediction_kind="binary_probability")
IDS = ["a", "b"]


def _text(order: list[str]) -> str:
    return json.dumps({"predictions": [{"sku_id": sku, "probability": 0.3} for sku in order]})


def _request() -> dict[str, Any]:
    return {"id": "r1", "task": "timemmd", "method": "direct", "schema": SCHEMA, "expected_ids": IDS,
            "body": {"model": MODELS["gemma_e2b"], "messages": [{"role": "user", "content": "p"}]}}


def _run(texts: list[str]) -> tuple[dict[str, Any], int]:
    calls: list[int] = []

    def transport(url: str, body: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        text = texts[min(len(calls), len(texts)) - 1]
        return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}

    [reply] = VLLMBackend("http://localhost:8000/v1", transport=transport).replies([_request()])
    return reply, len(calls)


@pytest.mark.parametrize("bad", [["a", "a"], ["b", "a"], ["a"], ["a", "b", "c"], ["a", "x"]])
def test_wrong_series_ids_earn_one_fresh_attempt(bad: list[str]) -> None:
    """Duplicated, reordered, missing, or unexpected IDs are retried, and the ID is unchanged."""
    reply, calls = _run([_text(bad), _text(IDS)])
    assert calls == 2 and reply["id"] == "r1"
    assert (reply["attempt"], reply["first_attempt_status"], reply["status"]) == (2, "ok", "ok")


def test_correct_ids_are_kept_without_a_retry() -> None:
    """A reply listing every series once in order makes one attempt."""
    reply, calls = _run([_text(IDS), _text(["b", "a"])])
    assert calls == 1 and reply["attempt"] == 1


def test_classifier_uses_expected_ids() -> None:
    """The same reply is valid or invalid depending on the expected series IDs."""
    reply = {"status": "ok", "raw_output": json.loads(_text(["b", "a"]))}
    assert fuel_reply_is_invalid(reply, IDS) is True
    assert fuel_reply_is_invalid(reply, ["b", "a"]) is False
    assert fuel_reply_is_invalid({"status": "http_400", "raw_output": None}, IDS) is False


def _replies(tmp_path: Path, rows: list[dict[str, Any]]) -> Replies:
    request = {"id": "r1", "model": "m", "task": "timemmd", "method": "direct", "body": {},
               "members": [["2012-01", "test_id", "w1"]]}
    bundle, output = tmp_path / "requests.jsonl", tmp_path / "replies.jsonl"
    bundle.write_text(json.dumps(request) + "\n")
    output.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return Replies(bundle, output)


class _Builder:
    model, task, method = "m", "timemmd", "direct"

    def request(self, instance: Any) -> dict[str, Any]:
        return {"body": {}}


class _Period:
    unit = "2012-01"


class _Instance:
    instance_id = "w1"


def test_absent_direct_reply_raises_and_terminal_results_fall_back(tmp_path: Path) -> None:
    """No row for a Direct request is an error, while explicit failures return None."""
    args = (_Builder(), _Period(), "test_id", _Instance())
    with pytest.raises(ValueError, match="No inference reply"):
        _replies(tmp_path, []).get(*args)
    missing = {"id": "r1", "status": "missing_execution", "raw_output": None}
    assert _replies(tmp_path, [missing]).get(*args) is None
    invalid = {"id": "r1", "status": "invalid_json", "raw_output": None}
    assert _replies(tmp_path, [invalid]).get(*args) is None
