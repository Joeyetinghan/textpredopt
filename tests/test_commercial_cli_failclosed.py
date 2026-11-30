"""Offline fail-closed tests for the commercial CLI parser boundary.

The fakes below never invoke Claude or Gemini.  They exercise the transport
envelope checks that must run before task JSON is admitted as a forecast.
"""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
import subprocess
from typing import Any

import pytest

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.prediction.direct import DirectLLMPredictor
from textpredopt.representations.cache import CacheStore
from textpredopt.representations.cli_json import CliJsonExtractor
from textpredopt.representations.prompt_core import task_json_schema, task_json_template


TASKS = [
    ("demandshift_inventory", "demandshift_inventory_v1"),
    ("timemmd_energy", "timemmd_energy_v1"),
    ("amazon_assortment", "amazon_reviews_v1"),
    ("cyberpatch", "cyberactwait_v1"),
    ("stocknet_portfolio", "stocknet_portfolio_continuous_v1"),
]


def _semantic_payload(task: str) -> dict[str, Any]:
    payload = task_json_template(task)
    boolean_fields = {
        "reports_realized_change", "multi_week_trend", "policy_or_geopolitical_event",
        "background_only", "mentions_return_or_refund", "mentions_alternative_product",
        "mentions_gift_or_seasonal_use", "mentions_seller_or_delivery_problem",
        "mentions_remote", "mentions_code_execution", "mentions_unauthenticated",
        "mentions_privilege_escalation", "mentions_sql_injection", "mentions_xss",
        "mentions_path_traversal", "mentions_deserialization", "mentions_memory_corruption",
        "mentions_denial_of_service", "mentions_zero_day", "mentions_public_exploit",
        "mentions_patch_available", "reports_realized_move", "tweets_disagree",
        "retail_promotion", "analyst_action",
    }
    for key in boolean_fields:
        if key in payload:
            payload[key] = False
    return payload


def _semantic_envelope(task: str, model: str = "claude-test", **overrides: Any) -> str:
    root: dict[str, Any] = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "model": model,
        "result": json.dumps(_semantic_payload(task), sort_keys=True),
    }
    root.update(overrides)
    return json.dumps(root, sort_keys=True)


def _gemini_semantic_envelope(
    task: str, model: str = "gemini-test", **overrides: Any
) -> str:
    root: dict[str, Any] = {
        "type": "result",
        "status": "success",
        "is_error": False,
        "model": model,
        "response": json.dumps(_semantic_payload(task), sort_keys=True),
        "stats": {"models": {model: {"tokens": {"total": 3}}}},
    }
    root.update(overrides)
    return json.dumps(root, sort_keys=True)


def _codex_semantic_envelope(task: str, model: str = "codex-test", **overrides: Any) -> str:
    root: dict[str, Any] = {
        "type": "result",
        "status": "success",
        "model": model,
        "response": json.dumps(_semantic_payload(task), sort_keys=True),
    }
    root.update(overrides)
    return json.dumps(root, sort_keys=True)


def _instance() -> Instance:
    return Instance(
        instance_id="cli-direct-val-1",
        split="val",
        text_docs=[TextDocument(doc_id="d1", doc_type="note", text="anchor-valid note")],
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


def _direct_payload() -> dict[str, Any]:
    return {"predictions": [{"sku_id": "s", "q10": 0.0, "q50": 1.0, "q90": 2.0}]}


class _Runner:
    def __init__(self, stdout: str, *, returncode: int | None = 0, stderr: str = "") -> None:
        self.stdout = stdout
        self.returncode = returncode
        self.stderr = stderr
        self.calls: list[list[str]] = []

    def __call__(self, command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(command)
        return subprocess.CompletedProcess(
            command, self.returncode, stdout=self.stdout, stderr=self.stderr
        )


def _sandbox_binding(tmp_path: Path) -> tuple[list[str], dict[str, object]]:
    launcher = tmp_path / "offline-test-launcher"
    launcher.write_text("#!/bin/sh\nexec \"$@\"\n", encoding="utf-8")
    launcher.chmod(launcher.stat().st_mode | 0o100)
    command = [str(launcher)]
    return command, {
        "argv": command,
        "path": str(launcher),
        "sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
    }


def _codex_feature_policy() -> dict[str, object]:
    return {
        "verified": True,
        "unified_exec": False,
        "tools": False,
        "search": False,
        "memory": False,
    }


def _direct_arm(tmp_path: Path, runner: _Runner) -> DirectLLMPredictor:
    return DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "claude",
            "transport": "cli",
            "model": "claude-test",
            "cache_dir": str(tmp_path / "cache"),
            "max_retries": 0,
            # The runner is a deterministic boundary double; no provider call.
            "isolate": False,
        },
        runner=runner,
        trace_dir=tmp_path / "traces",
    )


def _isolated_direct_arm(
    tmp_path: Path,
    runner: _Runner,
    *,
    provider: str,
) -> DirectLLMPredictor:
    sandbox_command, sandbox_allowlist = _sandbox_binding(tmp_path)
    return DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": provider,
            "transport": "cli",
            "model": f"{provider}-test",
            "cache_dir": str(tmp_path / "cache"),
            "max_retries": 0,
            "isolate": True,
            "stdin_mode": "stdin",
            "sandbox_command": sandbox_command,
            "sandbox_allowlist": sandbox_allowlist,
            "codex_feature_policy": _codex_feature_policy(),
        },
        runner=runner,
        trace_dir=tmp_path / "traces",
    )


def _isolated_extractor(
    tmp_path: Path,
    runner: _Runner,
    *,
    provider: str,
    model: str,
    task: str = "demandshift_inventory",
    schema_version: str = "demandshift_inventory_v1",
) -> CliJsonExtractor:
    sandbox_command, sandbox_allowlist = _sandbox_binding(tmp_path)
    return CliJsonExtractor(
        extractor_id=f"isolated_{provider}_{task}",
        schema_version=schema_version,
        task=task,
        provider=provider,
        model=model,
        json_schema=task_json_schema(task),
        cache_store=CacheStore(tmp_path / "cache"),
        run_record_dir=tmp_path / "runs",
        runner=runner,
        isolate=True,
        stdin_mode="stdin",
        sandbox_command=sandbox_command,
        sandbox_allowlist=sandbox_allowlist,
        codex_feature_policy=_codex_feature_policy(),
    )


def test_direct_cli_preserves_claude_temperature_none_and_parses_success(
    tmp_path: Path,
) -> None:
    runner = _Runner(json.dumps({"status": "success", "result": json.dumps(_direct_payload())}))
    result = _direct_arm(tmp_path, runner).predict_instance(_instance())

    assert result.parse_ok
    assert result.prediction_records[0].quantiles["q50"] == 1.0
    assert result.trace["request_identity"]["decoding"]["temperature"] is None
    assert result.trace["raw_output"] == runner.stdout


@pytest.mark.parametrize(
    "envelope",
    [
        {"status": "error", "result": json.dumps(_direct_payload())},
        {"status": "success", "refusal": "policy", "result": json.dumps(_direct_payload())},
        {"status": "success", "truncated": True, "result": json.dumps(_direct_payload())},
        {"status": "success", "tool_use": {"name": "shell"}, "result": json.dumps(_direct_payload())},
        {"status": "success", "result": json.dumps({"status": "success", "result": json.dumps(_direct_payload())})},
    ],
)
def test_direct_cli_rejects_failed_or_recursive_envelopes(
    tmp_path: Path, envelope: dict[str, Any]
) -> None:
    raw = json.dumps(envelope, sort_keys=True)
    result = _direct_arm(tmp_path, _Runner(raw)).predict_instance(_instance())

    assert result.parse_ok is False
    assert result.prediction_records == []
    assert result.raw_output == raw
    assert result.trace["raw_output"] == raw


def test_direct_cli_nonzero_exit_cannot_admit_valid_stdout(tmp_path: Path) -> None:
    raw = json.dumps(_direct_payload(), sort_keys=True)
    result = _direct_arm(
        tmp_path, _Runner(raw, returncode=1, stderr="provider failure")
    ).predict_instance(_instance())

    assert result.parse_ok is False
    assert result.prediction_records == []
    assert result.raw_output == raw
    assert result.trace["returncode"] == 1
    assert "zero exit" in result.error


def test_direct_gemini_cli_alias_uses_the_shared_bounded_parser(tmp_path: Path) -> None:
    payload = _direct_payload()
    raw = json.dumps(
        {
            "type": "result",
            "status": "success",
            "model": "gemini-test",
            "response": json.dumps(payload),
            "stats": {"models": {"gemini-test": {}}},
        }
    )
    runner = _Runner(raw)
    predictor = DirectLLMPredictor(
        {
            "task": "demandshift_inventory",
            "provider": "gemini_cli",
            "transport": "cli",
            "model": "gemini-test",
            "cache_dir": str(tmp_path / "cache"),
            "max_retries": 0,
            "isolate": False,
        },
        runner=runner,
        trace_dir=tmp_path / "traces",
    )

    result = predictor.predict_instance(_instance())

    assert predictor._cli().provider == "gemini"
    assert result.parse_ok
    assert result.prediction_records[0].quantiles["q50"] == 1.0


def test_claude_cli_candidate_defaults_keep_uncontrolled_temperature_none(
    tmp_path: Path,
) -> None:
    predictor = _direct_arm(tmp_path, _Runner(""))

    candidates = predictor._candidate_settings(None)

    assert candidates
    assert all(candidate["temperature"] is None for candidate in candidates)


def test_claude_cli_rejects_explicit_zero_temperature_in_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="omit temperature"):
        DirectLLMPredictor(
            {
                "task": "demandshift_inventory",
                "provider": "claude",
                "transport": "cli",
                "model": "claude-test",
                "temperature": 0.0,
                "isolate": True,
                "cache_dir": str(tmp_path / "cache"),
            },
            runner=_Runner(""),
            trace_dir=tmp_path / "traces",
        )


def test_claude_cli_extractor_rejects_explicit_zero_temperature(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="temperature"):
        CliJsonExtractor(
            extractor_id="claude_temperature_zero",
            schema_version="demandshift_inventory_v1",
            task="demandshift_inventory",
            provider="claude",
            model="claude-test",
            temperature=0.0,
            json_schema=task_json_schema("demandshift_inventory"),
            cache_store=CacheStore(tmp_path / "cache"),
            runner=_Runner(""),
            isolate=True,
            sandbox_command=["offline-test-launcher"],
        )


@pytest.mark.parametrize("provider", ["claude", "codex", "gemini"])
@pytest.mark.parametrize("kind", ["missing_model", "wrong_model", "missing_status", "bare"])
def test_isolated_direct_cli_requires_provider_identity_and_success_envelope(
    tmp_path: Path, provider: str, kind: str
) -> None:
    model = f"{provider}-test"
    if provider == "claude":
        root: Any = json.loads(_semantic_envelope("demandshift_inventory", model=model))
        root["result"] = json.dumps(_direct_payload())
        if kind == "bare":
            raw = json.dumps(_direct_payload(), sort_keys=True)
        else:
            if kind == "missing_model":
                root.pop("model")
            elif kind == "wrong_model":
                root["model"] = "other-model"
            elif kind == "missing_status":
                root.pop("subtype")
            raw = json.dumps(root, sort_keys=True)
    elif provider == "codex":
        root = json.loads(_codex_semantic_envelope("demandshift_inventory", model=model))
        root["response"] = json.dumps(_direct_payload())
        if kind == "bare":
            raw = json.dumps(_direct_payload(), sort_keys=True)
        else:
            if kind == "missing_model":
                root.pop("model")
            elif kind == "wrong_model":
                root["model"] = "other-model"
            elif kind == "missing_status":
                root.pop("status")
            raw = json.dumps(root, sort_keys=True)
    else:
        root = json.loads(_gemini_semantic_envelope("demandshift_inventory", model=model))
        root["response"] = json.dumps(_direct_payload())
        if kind == "bare":
            raw = json.dumps(_direct_payload(), sort_keys=True)
        else:
            if kind == "missing_model":
                root["model"] = None
                root.pop("stats", None)
            elif kind == "wrong_model":
                root["model"] = "other-model"
            elif kind == "missing_status":
                root.pop("status")
            raw = json.dumps(root, sort_keys=True)

    runner = _Runner(raw)
    result = _isolated_direct_arm(tmp_path, runner, provider=provider).predict_instance(
        _instance()
    )

    assert result.parse_ok is False
    assert result.prediction_records == []
    assert result.raw_output == raw
    assert result.trace["raw_output"] == raw


@pytest.mark.parametrize("provider", ["claude", "codex", "gemini"])
def test_isolated_direct_cli_accepts_only_verified_success_envelope(
    tmp_path: Path, provider: str
) -> None:
    if provider == "claude":
        raw = json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "model": "claude-test",
                "result": json.dumps(_direct_payload()),
            },
            sort_keys=True,
        )
    elif provider == "codex":
        raw = json.dumps(
            {
                "type": "result",
                "status": "success",
                "model": "codex-test",
                "response": json.dumps(_direct_payload()),
            },
            sort_keys=True,
        )
    else:
        raw = json.dumps(
            {
                "type": "result",
                "status": "success",
                "model": "gemini-test",
                "response": json.dumps(_direct_payload()),
                "stats": {"models": {"gemini-test": {}}},
            },
            sort_keys=True,
        )
    result = _isolated_direct_arm(tmp_path, _Runner(raw), provider=provider).predict_instance(
        _instance()
    )

    assert result.parse_ok
    assert result.prediction_records[0].quantiles["q50"] == 1.0


@pytest.mark.parametrize(
    "root",
    [
        {"type": "result", "status": "error", "model": "codex-test"},
        {
            "type": "result",
            "status": "success",
            "model": "codex-test",
            "refusal": "policy",
        },
        {
            "type": "result",
            "status": "success",
            "model": "codex-test",
            "tool_use": {"name": "shell"},
        },
        {"predictions": _direct_payload()["predictions"]},
        {"type": "result", "status": "success", "model": "other-model", "response": json.dumps(_direct_payload())},
    ],
)
def test_isolated_direct_codex_rejects_unverified_envelopes(
    tmp_path: Path, root: dict[str, Any]
) -> None:
    root = dict(root)
    root.setdefault("response", json.dumps(_direct_payload()))
    raw = json.dumps(root, sort_keys=True)

    result = _isolated_direct_arm(
        tmp_path, _Runner(raw), provider="codex"
    ).predict_instance(_instance())

    assert result.parse_ok is False
    assert result.prediction_records == []
    assert result.raw_output == raw
    assert result.trace["raw_output"] == raw


@pytest.mark.parametrize("task,schema_version", TASKS)
def test_isolated_claude_requires_success_status_and_model_for_all_tasks(
    task: str, schema_version: str, tmp_path: Path
) -> None:
    extractor = CliJsonExtractor(
        extractor_id=f"claude_{task}",
        schema_version=schema_version,
        task=task,
        provider="claude",
        model="claude-test",
        json_schema=task_json_schema(task),
        cache_store=CacheStore(tmp_path / task),
        runner=_Runner(""),
        isolate=True,
        sandbox_command=["offline-test-launcher"],
    )
    features, parse_ok, error = extractor._parse_detailed(_semantic_envelope(task))

    assert parse_ok, error
    assert features == _semantic_payload(task)


@pytest.mark.parametrize("provider", ["claude", "codex", "gemini"])
@pytest.mark.parametrize("task,schema_version", TASKS)
def test_isolated_semantic_dispatch_admits_only_verified_provider_envelope(
    provider: str, task: str, schema_version: str, tmp_path: Path
) -> None:
    model = f"{provider}-test"
    if provider == "claude":
        raw = _semantic_envelope(task, model=model)
    elif provider == "gemini":
        raw = _gemini_semantic_envelope(task, model=model)
    else:
        raw = _codex_semantic_envelope(task, model=model)
    extractor = _isolated_extractor(
        tmp_path,
        _Runner(raw),
        provider=provider,
        model=model,
        task=task,
        schema_version=schema_version,
    )

    record = extractor.extract(_instance())

    assert record.parse_ok
    assert record.features == _semantic_payload(task)
    assert record.raw_output_optional == raw


@pytest.mark.parametrize("task,schema_version", TASKS)
@pytest.mark.parametrize(
    "root,expected",
    [
        ({"type": "result", "model": "claude-test"}, "status"),
        ({"type": "result", "subtype": "error_during_execution", "model": "claude-test"}, "status"),
        ({"type": "result", "subtype": "success", "is_error": True, "model": "claude-test"}, "refusal"),
        ({"type": "tool_use", "subtype": "success", "model": "claude-test"}, "tool"),
        ({"type": "result", "subtype": "success", "model": "other-model"}, "model"),
    ],
)
def test_isolated_claude_failures_never_fall_back_to_nested_task_json(
    task: str,
    schema_version: str,
    root: dict[str, Any],
    expected: str,
    tmp_path: Path,
) -> None:
    root = dict(root)
    root["result"] = json.dumps(_semantic_payload(task))
    extractor = CliJsonExtractor(
        extractor_id=f"claude_failures_{task}",
        schema_version=schema_version,
        task=task,
        provider="claude",
        model="claude-test",
        json_schema=task_json_schema(task),
        cache_store=CacheStore(tmp_path / expected / task),
        runner=_Runner(""),
        isolate=True,
        sandbox_command=["offline-test-launcher"],
    )
    features, parse_ok, error = extractor._parse_detailed(json.dumps(root))

    assert parse_ok is False
    assert features == task_json_template(task)
    assert expected in str(error).lower()


@pytest.mark.parametrize(
    "root",
    [
        {"type": "result", "status": "error", "model": "codex-test"},
        {
            "type": "result",
            "status": "success",
            "model": "codex-test",
            "refusal": "policy",
        },
        {
            "type": "tool_use",
            "status": "success",
            "model": "codex-test",
        },
        {"response": json.dumps(_semantic_payload("demandshift_inventory"))},
    ],
)
def test_isolated_codex_failures_never_fall_back_to_nested_task_json(
    tmp_path: Path, root: dict[str, Any]
) -> None:
    root = dict(root)
    if root.get("type") == "result" and "response" not in root:
        root["response"] = json.dumps(_semantic_payload("demandshift_inventory"))
    raw = json.dumps(root, sort_keys=True)
    extractor = _isolated_extractor(
        tmp_path,
        _Runner(raw),
        provider="codex",
        model="codex-test",
    )

    record = extractor.extract(_instance())

    assert record.parse_ok is False
    assert record.features == task_json_template("demandshift_inventory")
    assert record.raw_output_optional == raw


@pytest.mark.parametrize("field", ["truncated", "incomplete", "cancelled"])
def test_isolated_claude_incomplete_terminal_metadata_is_failed_closed(
    tmp_path: Path, field: str
) -> None:
    raw = _semantic_envelope("demandshift_inventory", **{field: True})
    record = _isolated_extractor(
        tmp_path,
        _Runner(raw),
        provider="claude",
        model="claude-test",
    ).extract(_instance())

    assert record.parse_ok is False
    assert record.features == task_json_template("demandshift_inventory")
    assert record.raw_output_optional == raw


@pytest.mark.parametrize("status", [None, "incomplete", "cancelled", "safety", "error"])
def test_isolated_gemini_requires_explicit_success_status(
    status: str | None, tmp_path: Path
) -> None:
    root: dict[str, Any] = {
        "type": "result",
        "model": "gemini-test",
        "response": json.dumps(_semantic_payload("demandshift_inventory")),
        "stats": {"models": {"gemini-test": {"tokens": {"total": 3}}}},
    }
    if status is not None:
        root["status"] = status
    extractor = CliJsonExtractor(
        extractor_id=f"gemini_status_{status}",
        schema_version="demandshift_inventory_v1",
        task="demandshift_inventory",
        provider="gemini",
        model="gemini-test",
        json_schema=task_json_schema("demandshift_inventory"),
        cache_store=CacheStore(tmp_path / str(status)),
        runner=_Runner(""),
        isolate=True,
        sandbox_command=["offline-test-launcher"],
    )

    features, parse_ok, error = extractor._parse_detailed(json.dumps(root))
    assert parse_ok is (status == "success")
    assert features == _semantic_payload("demandshift_inventory")
    if status != "success":
        assert "terminal" in str(error).lower()


@pytest.mark.parametrize(
    "field,value",
    [
        ("is_error", True),
        ("refusal", "policy"),
        ("truncated", True),
        ("incomplete", True),
        ("error", "quota"),
    ],
)
def test_isolated_gemini_failure_metadata_is_failed_closed(
    tmp_path: Path, field: str, value: Any
) -> None:
    raw = _gemini_semantic_envelope(
        "demandshift_inventory", **{field: value}
    )
    record = _isolated_extractor(
        tmp_path,
        _Runner(raw),
        provider="gemini",
        model="gemini-test",
    ).extract(_instance())

    assert record.parse_ok is False
    assert record.features == task_json_template("demandshift_inventory")
    assert record.raw_output_optional == raw


def test_isolated_gemini_null_model_without_resolution_is_failed_closed(
    tmp_path: Path,
) -> None:
    raw = _gemini_semantic_envelope(
        "demandshift_inventory", model=None, stats=None
    )
    record = _isolated_extractor(
        tmp_path,
        _Runner(raw),
        provider="gemini",
        model="gemini-test",
    ).extract(_instance())

    assert record.parse_ok is False
    assert record.features == task_json_template("demandshift_inventory")
    assert record.raw_output_optional == raw


def test_isolated_semantic_missing_returncode_is_failed_closed_and_traced(
    tmp_path: Path,
) -> None:
    raw = _semantic_envelope("demandshift_inventory")
    record = _isolated_extractor(
        tmp_path,
        _Runner(raw, returncode=None),
        provider="claude",
        model="claude-test",
    ).extract(_instance())

    assert record.parse_ok is False
    assert record.raw_output_optional == raw
    trace = json.loads(
        next((tmp_path / "runs").glob("*.jsonl")).read_text(encoding="utf-8")
    )
    assert trace["returncode"] is None
    assert trace["raw_output"] == raw
