"""Tests for the credential-free CLI JSON extraction backend."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

from textpredopt.data.synthetic_provider import SyntheticLatentProvider
from textpredopt.harness.schemas import (
    Instance,
    TextDocument,
    inventory_json_schema,
    inventory_semantic_template,
)
from textpredopt.representations.cache import CacheStore, ExtractionCacheMiss
from textpredopt.representations.cli_json import (
    CliJsonExtractor,
    _redact_sensitive_text,
)


_HISTORICAL_V1_DOCS = (
    "Planner summary for week 12: Working view is that demand was broadly steady. "
    "momentum faded as the week progressed. read-through was uneven across banners. "
    "no single external catalyst dominated the week. Personal care was a touch softer "
    "than plan. Household ran softer than expected. Replenishment was mostly on time "
    "and inbound flow looked stable. The read is useful, but it is not perfectly clean "
    "across every banner.",
    "Supplier bulletin: Replenishment was mostly on time and inbound flow looked stable. "
    "Household availability looked more comfortable as sell-through softened. Some "
    "suburban accounts said the move was less pronounced outside the top stores.",
)
_HISTORICAL_V1_PROMPT_SHA256 = (
    "547a2839f445238cc4e2f958dd4a489e6e46a5577062ba7868ac53159c5b9675"
)
_HISTORICAL_V1_CACHE_KEY = "205f8744007d47ba3e1b18b77472ac415d8c32bc"


class FakeRunner:
    """Return configured subprocess results without invoking an installed CLI."""

    def __init__(self, responses: list[str | BaseException]) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append((command, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return subprocess.CompletedProcess(command, 0, stdout=response, stderr="")


def _instance():
    provider = SyntheticLatentProvider(
        dataset_id="cli_json_test",
        split_sizes={"train": 1, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
    )
    return provider.build("train", seed=4)[0]


def _historical_v1_instance() -> Instance:
    return Instance(
        instance_id="demandshift_inventory_v1-train-0000",
        split="train",
        text_docs=[
            TextDocument(
                doc_id=f"historical-{index}",
                doc_type="market_brief",
                text=text,
            )
            for index, text in enumerate(_HISTORICAL_V1_DOCS)
        ],
        structured_covariates={},
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )


def _payload() -> dict[str, Any]:
    payload = inventory_semantic_template()
    payload["global_state"]["demand_regime"] = 1
    payload["confidence"] = 0.75
    return payload


def _extractor(
    tmp_path: Path,
    runner: FakeRunner,
    *,
    max_retries: int = 0,
    cache_mode: str = "readwrite",
) -> CliJsonExtractor:
    return CliJsonExtractor(
        extractor_id="cli_test",
        schema_version="demandshift_inventory_v1",
        provider="codex",
        model="gpt-test",
        prompt_version="v1",
        reasoning_effort="low",
        timeout_seconds=3.0,
        max_retries=max_retries,
        json_schema=inventory_json_schema(),
        cache_store=CacheStore(tmp_path / "cache", mode=cache_mode),
        run_record_dir=tmp_path / "artifacts" / "runs",
        runner=runner,
    )


def _records(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "artifacts" / "runs" / "cli_test.cli_json.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_legacy_v1_prompt_and_cache_key_match_frozen_golden(tmp_path: Path) -> None:
    """The historical DemandShift argv contract remains byte-identical."""

    extractor = CliJsonExtractor(
        extractor_id="cli_json_claude",
        schema_version="demandshift_inventory_v1",
        provider="claude",
        model=None,
        prompt_version="v1",
        max_retries=1,
        cache_store=CacheStore(tmp_path / "cache"),
        runner=FakeRunner([]),
    )
    instance = _historical_v1_instance()
    prompt = extractor.prompt_for(instance)

    assert hashlib.sha256(prompt.encode("utf-8")).hexdigest() == (
        _HISTORICAL_V1_PROMPT_SHA256
    )
    assert extractor._cache_key(
        instance,
        prompt,
        request_identity={"legacy_v1_golden": True},
    ) == _HISTORICAL_V1_CACHE_KEY


def test_legacy_v1_compatibility_does_not_route_v2_through_old_prompt(
    tmp_path: Path,
) -> None:
    extractor = CliJsonExtractor(
        extractor_id="cli_json_v2",
        schema_version="demandshift_inventory_v1",
        task="demandshift_inventory",
        provider="claude",
        model=None,
        prompt_version="v2",
        cache_store=CacheStore(tmp_path / "cache"),
        runner=FakeRunner([]),
        isolate=False,
    )
    instance = _instance()
    prompt = extractor.prompt_for(instance)

    assert "Anchor-visible optimization inputs" in prompt
    assert extractor._cache_key(
        instance,
        prompt,
        request_identity={"v2": True},
    ) != _HISTORICAL_V1_CACHE_KEY


def test_current_nonisolated_v1_optimizer_prompt_keeps_anchor_context(
    tmp_path: Path,
) -> None:
    extractor = CliJsonExtractor(
        extractor_id="cli_json_current_v1",
        schema_version="demandshift_inventory_v1",
        task="demandshift_inventory",
        provider="claude",
        model=None,
        prompt_version="v1",
        prompt_mode="prediction_only",
        optimizer_config={"capacity": 17.0},
        cache_store=CacheStore(tmp_path / "cache"),
        runner=FakeRunner([]),
        isolate=False,
    )
    prompt = extractor.prompt_for(_instance())

    assert "Anchor-visible optimization inputs" in prompt
    assert '"capacity":17.0' in prompt
    assert _HISTORICAL_V1_PROMPT_SHA256 != hashlib.sha256(
        prompt.encode("utf-8")
    ).hexdigest()


def test_gemini_generation_alias_preserves_historical_request_identity(
    tmp_path: Path,
) -> None:
    extractor = CliJsonExtractor(
        extractor_id="fixture",
        schema_version="demandshift_inventory_v1",
        provider="gemini",
        model="gemini-2.5-flash",
        temperature=0.0,
        isolate=True,
        cache_store=CacheStore(tmp_path),
    )

    receipt = extractor._gemini_generation_controls_receipt()
    assert receipt["model_alias"] == "_".join(("textpredopt", "bench", "a9d12cac900198e7"))


def test_trace_redaction_removes_url_credentials_and_bearer_tokens() -> None:
    text = (
        "https://user:password@example.test/v1?api_key=secret&x=ok "
        "Authorization: Bearer bearer-secret"
    )
    redacted = _redact_sensitive_text(text)
    assert "password" not in redacted
    assert "secret" not in redacted
    assert "bearer-secret" not in redacted
    assert "<redacted>" in redacted


@pytest.mark.parametrize(
    "text",
    [
        "api_key=plain-secret",
        '"access_token": "json-secret"',
        "Authorization: Basic basic-secret",
    ],
)
def test_trace_redaction_removes_assignment_and_header_secrets(text: str) -> None:
    redacted = _redact_sensitive_text(text)

    assert "secret" not in redacted
    assert "<redacted>" in redacted


def test_cli_json_parses_clean_json_and_uses_safe_codex_command(tmp_path: Path) -> None:
    runner = FakeRunner([json.dumps(_payload())])
    record = _extractor(tmp_path, runner).extract(_instance())

    assert record.parse_ok
    assert record.features == _payload()
    command, kwargs = runner.calls[0]
    assert command[:2] == ["codex", "exec"]
    assert "--sandbox" in command
    assert "--skip-git-repo-check" in command
    assert kwargs["input"] == ""
    assert kwargs["timeout"] == 3.0
    saved = _records(tmp_path)
    assert saved[0]["provider"] == "codex"
    assert saved[0]["model"] == "gpt-test"
    assert saved[0]["parse_ok"] is True
    assert saved[0]["retry_count"] == 0
    assert saved[0]["raw_output"] == json.dumps(_payload())


def test_cli_json_parses_fenced_json(tmp_path: Path) -> None:
    runner = FakeRunner([f"```json\n{json.dumps(_payload())}\n```"])

    record = _extractor(tmp_path, runner).extract(_instance())

    assert record.parse_ok
    assert record.features["confidence"] == 0.75


def test_cli_json_parses_trailing_object_from_codex_transcript(tmp_path: Path) -> None:
    runner = FakeRunner([f"starting run\ntokens used: 19\n{json.dumps(_payload())}\n"])

    record = _extractor(tmp_path, runner).extract(_instance())

    assert record.parse_ok
    assert record.features["global_state"]["demand_regime"] == 1


def test_cli_json_retries_malformed_output_and_records_neutral_result(tmp_path: Path) -> None:
    runner = FakeRunner(["not json", "also not json"])

    record = _extractor(tmp_path, runner, max_retries=1).extract(_instance())

    assert not record.parse_ok
    assert record.features == inventory_semantic_template()
    assert len(runner.calls) == 2
    saved = _records(tmp_path)
    assert [item["retry_count"] for item in saved] == [0, 1]
    assert [item["parse_ok"] for item in saved] == [False, False]
    assert saved[-1]["raw_output"] == "also not json"


def test_cli_json_handles_timeouts_without_invoking_a_real_cli(tmp_path: Path) -> None:
    timeout = subprocess.TimeoutExpired(["codex", "exec"], 3.0, output="partial response")
    runner = FakeRunner([timeout, timeout])

    record = _extractor(tmp_path, runner, max_retries=1).extract(_instance())

    assert not record.parse_ok
    assert record.features == inventory_semantic_template()
    saved = _records(tmp_path)
    assert len(saved) == 2
    assert all(item["error"] == "CLI call timed out" for item in saved)
    assert saved[0]["raw_output"] == "partial response"


def test_read_mode_refuses_to_call_the_cli_on_a_miss(tmp_path: Path) -> None:
    """An offline replay fails loudly instead of quietly starting to spend calls."""

    guard = FakeRunner([json.dumps(_payload())])
    with pytest.raises(ExtractionCacheMiss) as raised:
        _extractor(tmp_path, guard, cache_mode="read").extract(_instance())
    assert "cli_test" in str(raised.value)
    assert guard.calls == []


def test_read_mode_still_serves_a_cached_response(tmp_path: Path) -> None:
    """A staged response replays in read mode without touching the CLI."""

    filler = FakeRunner([json.dumps(_payload())])
    first = _extractor(tmp_path, filler).extract(_instance())
    assert len(filler.calls) == 1

    guard = FakeRunner([])
    second = _extractor(tmp_path, guard, cache_mode="read").extract(_instance())
    assert guard.calls == []
    assert second.features == first.features
    assert second.cache_key == first.cache_key
