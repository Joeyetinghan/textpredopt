"""Deterministic subprocess-boundary tests for the isolated CLI adapter."""

from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path
import stat
import sys

import pytest

from textpredopt.data.synthetic_provider import SyntheticLatentProvider
from textpredopt.harness.schemas import inventory_json_schema
from textpredopt.representations.cache import CacheStore
from textpredopt.representations.cli_json import CliJsonExtractor
from textpredopt.representations.prompt_core import task_json_schema


def _instance():
    provider = SyntheticLatentProvider(
        dataset_id="cli_isolation_test",
        split_sizes={
            "train": 1,
            "val": 1,
            "test_id": 1,
            "test_ood_style": 1,
            "test_ood_regime": 1,
        },
    )
    return provider.build("train", seed=4)[0]


def _payload(task: str) -> dict:
    if task == "demandshift_inventory":
        payload = {
            "global_state": {
                "demand_regime": 0,
                "trend_score": 0,
                "volatility_regime": "medium",
                "event_type": "none",
            },
            "group_or_item_effects": {"cat_1": 0, "cat_2": 0, "cat_3": 0, "cat_4": 0},
            "risk_signals": {"supply_risk": 0},
            "confidence": 0.5,
        }
    elif task == "timemmd_energy":
        payload = {
            "reports_realized_change": False,
            "multi_week_trend": False,
            "policy_or_geopolitical_event": False,
            "background_only": False,
            "reported_price_direction": 0,
            "wholesale_or_crude_direction": 0,
            "expected_price_direction": 0,
            "supply_pressure": 0,
            "demand_pressure": 0,
            "confidence": 0.5,
        }
    elif task == "amazon_assortment":
        payload = {
            "mentions_return_or_refund": False,
            "mentions_alternative_product": False,
            "mentions_gift_or_seasonal_use": False,
            "mentions_seller_or_delivery_problem": False,
            "reliability_signal": 0,
            "fit_or_compatibility_signal": 0,
            "value_signal": 0,
            "repeat_purchase_signal": 0,
            "satisfaction_trend": 0,
            "confidence": 0.5,
        }
    elif task == "cyberpatch":
        payload = {
            name: False
            for name in (
                "mentions_remote", "mentions_code_execution", "mentions_unauthenticated",
                "mentions_privilege_escalation", "mentions_sql_injection", "mentions_xss",
                "mentions_path_traversal", "mentions_deserialization", "mentions_memory_corruption",
                "mentions_denial_of_service", "mentions_zero_day", "mentions_public_exploit",
                "mentions_patch_available",
            )
        }
        payload.update({"severity_signal": 0, "exploitability_signal": 0, "confidence": 0.5})
    else:
        payload = {
            "reports_realized_move": False,
            "tweets_disagree": False,
            "retail_promotion": False,
            "analyst_action": False,
            "expected_price_direction": 0,
            "news_sentiment": 0,
            "event_type": "none",
            "confidence": 0.5,
        }
    return payload


def _fake_cli(path: Path, payload: dict, audit_path: Path) -> Path:
    script = path / "fake_cli.py"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import hashlib, json, os, pathlib, sys\n"
        f"payload = {json.dumps(payload)!r}\n"
        "attempt = pathlib.Path(os.environ['TEXTPREDOPT_CLI_ATTEMPT_DIR'])\n"
        "credential = pathlib.Path(os.environ['GEMINI_CLI_HOME']) / 'credentials.json'\n"
        "audit = {'argv': sys.argv[1:], 'cwd': os.getcwd(), 'stdin': sys.stdin.read(), "
        "'env_keys': sorted(os.environ), 'home': os.environ.get('HOME'), "
        "'attempt_files': sorted(p.name for p in attempt.iterdir()), "
        "'credential_contents': credential.read_text() if credential.exists() else None, "
        "'credential_token': os.environ.get('FAKE_CLI_TOKEN')}\n"
        f"pathlib.Path({str(audit_path)!r}).write_text(json.dumps(audit), encoding='utf-8')\n"
        "print(json.dumps({'type': 'result', 'status': 'success', 'model': 'fake-model', "
        "'response': json.dumps(json.loads(payload)), 'stats': {"
        "'models': {'fake-model': {'api': {'totalRequests': 1, 'totalErrors': 0, "
        "'totalLatencyMs': 7}, 'tokens': {'input': 3, 'prompt': 3, "
        "'candidates': 2, 'total': 5, 'cached': 0, 'thoughts': 0, 'tool': 0}}}, "
        "'tools': {'totalCalls': 0}}}))\n"
        "print('deterministic stderr', file=sys.stderr)\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def _fake_sandbox(path: Path) -> list[str]:
    launcher = path / "fake_sandbox.py"
    launcher.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        "os.execv(sys.argv[1], sys.argv[1:])\n",
        encoding="utf-8",
    )
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR)
    # The isolated launcher identity gate rejects ambient symlink aliases.
    # Pin the interpreter's concrete file so this fixture exercises the
    # wrapper boundary without relying on PATH or a mutable symlink.
    return [str(Path(sys.executable).resolve()), str(launcher)]


def _sandbox_allowlist(command: list[str]) -> dict[str, object]:
    return {
        "argv": command,
        "executables": {
            token: hashlib.sha256(Path(token).read_bytes()).hexdigest()
            for token in command
            if "/" in token
        },
    }


@pytest.mark.parametrize(
    "task,schema_version",
    [
        ("demandshift_inventory", "demandshift_inventory_v1"),
        ("timemmd_energy", "timemmd_energy_v1"),
        ("amazon_assortment", "amazon_reviews_v1"),
        ("cyberpatch", "cyberactwait_v1"),
        ("stocknet_portfolio", "stocknet_portfolio_continuous_v1"),
    ],
)
def test_isolated_fake_cli_sees_only_prompt_and_clean_process_boundary(
    tmp_path: Path, task: str, schema_version: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    audit_path = tmp_path / "fake-audit.json"
    credential_source = tmp_path / "credential-source.json"
    credential_source.write_text('{"token":"fake-token"}', encoding="utf-8")
    monkeypatch.setenv("FAKE_CLI_TOKEN", "fake-token")
    executable = _fake_cli(tmp_path, _payload(task), audit_path)
    sandbox_command = _fake_sandbox(tmp_path)
    extractor = CliJsonExtractor(
        extractor_id=f"isolated_{task}",
        schema_version=schema_version,
        task=task,
        provider="gemini",
        model="fake-model",
        json_schema=task_json_schema(task),
        cache_store=CacheStore(tmp_path / "cache"),
        run_record_dir=tmp_path / "runs",
        cli_path=executable,
        isolate=True,
        stdin_mode="stdin",
        isolation_root=tmp_path / "isolation",
        sandbox_command=sandbox_command,
        sandbox_allowlist=_sandbox_allowlist(sandbox_command),
        credential_env={"FAKE_CLI_TOKEN": "FAKE_CLI_TOKEN"},
        credential_files={"credentials.json": credential_source},
    )

    instance = _instance()
    prompt = extractor.prompt_for(instance)
    record = extractor.extract(instance)

    assert record.parse_ok
    assert record.features == _payload(task)
    observed = json.loads(audit_path.read_text(encoding="utf-8"))
    assert observed["stdin"] == prompt
    assert Path(observed["cwd"]) != Path.cwd()
    assert not (Path(observed["cwd"]) / "pyproject.toml").exists()
    assert observed["home"] != str(Path.home())
    assert "ANTHROPIC_API_KEY" not in observed["env_keys"]
    assert "GEMINI_API_KEY" not in observed["env_keys"]
    assert observed["credential_contents"] == '{"token":"fake-token"}'
    assert observed["credential_token"] == "fake-token"
    assert "TEXTPREDOPT_CLI_ISOLATED" in observed["env_keys"]
    assert not (Path(observed["cwd"]) / "gemini-config").exists()

    trace_path = tmp_path / "runs" / f"isolated_{task}.cli_json.jsonl"
    trace = json.loads(trace_path.read_text().splitlines()[0])
    assert trace["task"] == task
    assert trace["model"] == "fake-model"
    assert trace["prompt_sha256"]
    assert trace["input_sha256"] == hashlib_sha256(prompt)
    assert trace["raw_stderr"] == "deterministic stderr\n"
    assert trace["provider_usage"]["fake-model"]["tokens"]["total"] == 5
    assert trace["provider_latency_ms"] == 7
    assert trace["stdout_path"] and Path(trace["stdout_path"]).is_file()
    assert trace["parse_ok"] is True
    assert trace["status"] == "ok"
    assert trace["failure_class"] is None
    assert trace["request_identity_sha256"]
    assert trace["input_sha256"] == hashlib_sha256(prompt)
    assert trace["input_reference"]["sha256"] == hashlib_sha256(prompt)
    assert trace["output_bytes"] > 0


def test_credential_alias_is_redacted_from_trace_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Credential handoff remains secret even when the child name is benign."""

    audit_path = tmp_path / "fake-audit.json"
    executable = _fake_cli(tmp_path, _payload("demandshift_inventory"), audit_path)
    monkeypatch.setenv("SOURCE_TOKEN", "alias-secret")
    sandbox_command = _fake_sandbox(tmp_path)
    extractor = CliJsonExtractor(
        extractor_id="credential_alias",
        schema_version="demandshift_inventory_v1",
        task="demandshift_inventory",
        provider="gemini",
        model="fake-model",
        json_schema=task_json_schema("demandshift_inventory"),
        cache_store=CacheStore(tmp_path / "cache"),
        run_record_dir=tmp_path / "runs",
        cli_path=executable,
        isolate=True,
        stdin_mode="stdin",
        isolation_root=tmp_path / "isolation",
        sandbox_command=sandbox_command,
        sandbox_allowlist=_sandbox_allowlist(sandbox_command),
        credential_env={"FOO": "SOURCE_TOKEN"},
    )

    extractor.extract(_instance())

    trace = json.loads(
        (tmp_path / "runs" / "credential_alias.cli_json.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert trace["env"]["FOO"] == "<redacted>"
    assert "alias-secret" not in json.dumps(trace, sort_keys=True)


def hashlib_sha256(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def test_real_isolation_fails_closed_without_explicit_sandbox_launcher(
    tmp_path: Path,
) -> None:
    audit_path = tmp_path / "should-not-run.json"
    executable = _fake_cli(tmp_path, _payload("demandshift_inventory"), audit_path)
    extractor = CliJsonExtractor(
        extractor_id="requires_sandbox",
        schema_version="demandshift_inventory_v1",
        task="demandshift_inventory",
        provider="gemini",
        model="fake-model",
        json_schema=task_json_schema("demandshift_inventory"),
        cache_store=CacheStore(tmp_path / "cache"),
        run_record_dir=tmp_path / "runs",
        cli_path=executable,
        isolate=True,
        stdin_mode="stdin",
        isolation_root=tmp_path / "isolation",
    )

    record = extractor.extract(_instance())

    assert not record.parse_ok
    assert not audit_path.exists()
    trace = json.loads(
        (tmp_path / "runs" / "requires_sandbox.cli_json.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert trace["status"] == "failed"
    assert trace["failure_class"] == "sandbox_configuration"


def test_injected_runner_cannot_bypass_sandbox_gate(tmp_path: Path) -> None:
    class Runner:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, *_args, **_kwargs):
            self.calls += 1
            raise AssertionError("sandbox gate should run before an injected runner")

    runner = Runner()
    extractor = CliJsonExtractor(
        extractor_id="injected_runner_requires_sandbox",
        schema_version="demandshift_inventory_v1",
        task="demandshift_inventory",
        provider="gemini",
        model="fake-model",
        json_schema=task_json_schema("demandshift_inventory"),
        cache_store=CacheStore(tmp_path / "cache"),
        run_record_dir=tmp_path / "runs",
        runner=runner,
        isolate=True,
        stdin_mode="stdin",
    )

    record = extractor.extract(_instance())

    assert record.parse_ok is False
    assert runner.calls == 0
    trace = json.loads(
        (tmp_path / "runs" / "injected_runner_requires_sandbox.cli_json.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    assert trace["failure_class"] == "sandbox_configuration"


def test_isolated_cli_requires_explicit_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="explicit model"):
        CliJsonExtractor(
            extractor_id="missing_isolated_model",
            schema_version="demandshift_inventory_v1",
            task="demandshift_inventory",
            provider="gemini",
            model=None,
            json_schema=task_json_schema("demandshift_inventory"),
            cache_store=CacheStore(tmp_path / "cache"),
            isolate=True,
            sandbox_command=["offline-test-launcher"],
        )


def test_credential_handoff_cannot_override_isolation_controls(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="HOME"):
        CliJsonExtractor(
            extractor_id="bad_credential_target",
            schema_version="demandshift_inventory_v1",
            task="demandshift_inventory",
            provider="gemini",
            model="fake-model",
            json_schema=task_json_schema("demandshift_inventory"),
            cache_store=CacheStore(tmp_path / "cache"),
            credential_env={"HOME": "HOME_SECRET"},
        )


@pytest.mark.parametrize("provider", ["claude", "codex", "gemini"])
def test_isolated_provider_commands_are_noninteractive_and_do_not_put_prompt_in_argv(
    tmp_path: Path, provider: str
) -> None:
    extractor = CliJsonExtractor(
        extractor_id="command_test",
        schema_version="demandshift_inventory_v1",
        provider=provider,
        model="model-x",
        json_schema=inventory_json_schema(),
        cache_store=CacheStore(tmp_path / "cache"),
        isolate=True,
        stdin_mode="stdin",
    )
    command = extractor._command("secret prompt")
    assert "secret prompt" not in command
    if provider == "codex":
        assert command[:2] == ["codex", "exec"]
        assert ["--sandbox", "read-only"] == command[2:4]
        assert "--ephemeral" in command
        assert "--ignore-user-config" in command
        assert "--ignore-rules" in command
        for feature in (
            "apps",
            "hooks",
            "plugins",
            "skill_search",
            "skill_mcp_dependency_install",
            "browser_use",
            "browser_use_external",
            "browser_use_full_cdp_access",
            "computer_use",
            "shell_tool",
            "memories",
            "in_app_browser",
            "in_app_local_automation",
            "tool_suggest",
            "sleep_tool",
            "view_image",
            "tool_call_mcp_elicitation",
            "enable_mcp_apps",
            "codex_apps_mcp_2026_07_28",
            "mcp_2026_07_28",
        ):
            assert ["--disable", feature] == command[
                command.index("--disable", command.index(feature) - 1)
                : command.index("--disable", command.index(feature) - 1) + 2
            ]
    elif provider == "claude":
        assert command[:2] == ["claude", "-p"]
        assert "--tools" in command and "--no-session-persistence" in command
    else:
        assert command[0] == "gemini"
        assert "--sandbox" in command and "--approval-mode" in command
