"""Isolated, credential-free JSON extraction through local model CLIs.

The command-line arm is intentionally a transport adapter.  It does not read
labels or repository files and it does not contain a provider SDK.  In its
isolated mode each attempt gets a fresh working directory, home directory and
provider configuration roots, a reduced environment, noninteractive argv,
and a single prompt on stdin. These controls are process hygiene only: they do
not prevent a child from opening an absolute host path. Real subprocess
extraction therefore fails closed unless an explicit model and OS-level sandbox
launcher are configured with sandbox_command. Every attempt is written to an
append-only JSONL trace with hashes and raw stdout/stderr references before the
next retry is started.

The original ``cli_json`` constructor and argv layout remain available when
``isolate=False``.  This keeps old local configurations and their flat raw
cache entries readable while new configurations can opt into the auditable
boundary explicitly.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any
import uuid

from textpredopt.harness.schemas import ExtractionRecord, Instance
from textpredopt.representations.cache import (
    LEGACY_CACHE_NAMESPACE,
    CacheStore,
    ExtractionCacheMiss,
    stable_cache_key,
)
from textpredopt.representations.decision_context import (
    normalize_prompt_mode,
    optimization_context,
    optimization_context_hash,
)
from textpredopt.representations.interface import BaseExtractor
from textpredopt.representations.json_utils import (
    NonFiniteJSONError,
    ensure_finite_json,
    strict_json_loads,
)
from textpredopt.representations.prompt_core import (
    inventory_json_prompt,
    inventory_json_prompt_template,
    normalize_task,
    task_from_schema_version,
    task_json_prompt,
    task_json_prompt_template,
    task_json_schema,
    task_json_template,
    task_representation_kind,
    validate_task_json_payload,
)

SubprocessRunner = Callable[..., subprocess.CompletedProcess[str]]


_SENSITIVE_ENV_NAME = re.compile(
    r"(?:key|token|secret|password|passwd|credential|authorization|auth)",
    re.IGNORECASE,
)
_URL_USERINFO = re.compile(r"(?P<scheme>\b[a-z][a-z0-9+.-]*://)(?P<userinfo>[^/\s@]+)@", re.I)
_URL_QUERY_SECRET = re.compile(
    r"(?P<prefix>[?&](?:api[_-]?key|token|secret|password|passwd|credential|signature|sig)=)"
    r"(?P<value>[^&#\s]*)",
    re.IGNORECASE,
)
_BEARER_SECRET = re.compile(r"(?P<prefix>\bBearer\s+)(?P<value>[^\s,;]+)", re.IGNORECASE)
_SECRET_ASSIGNMENT = re.compile(
    r"(?P<prefix>(?<![A-Za-z0-9_-])['\"]?"
    r"(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|secret|"
    r"password|passwd|credential|signature|sig)['\"]?\s*[:=]\s*['\"]?)"
    r"(?P<value>[^'\"\s,;&}\]]+)",
    re.IGNORECASE,
)
_AUTHORIZATION_SECRET = re.compile(
    r"(?P<prefix>\b(?:authorization|proxy-authorization)\s*:\s*"
    r"(?:Basic|Token)\s+)(?P<value>[^\s,;]+)",
    re.IGNORECASE,
)
_ISOLATION_CONTROL_ENV = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "PWD",
        "TMPDIR",
        "XDG_CONFIG_HOME",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
        "CODEX_HOME",
        "GEMINI_CLI_HOME",
        "PYTHONNOUSERSITE",
        "PYTHONDONTWRITEBYTECODE",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_CONFIG_GLOBAL",
        "GIT_TERMINAL_PROMPT",
        "CI",
        "NO_COLOR",
        "TEXTPREDOPT_CLI_ISOLATED",
        "TEXTPREDOPT_CLI_ATTEMPT_DIR",
    }
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)

# A sandbox launcher is part of the security boundary.  Its path is therefore
# not enough: a caller can point the adapter at a writable wrapper, or put a
# different executable earlier on PATH.  ``sandbox_command_allowlist`` accepts
# either the compact form ``{"path": ..., "sha256": ...}`` or an
# ``{"executables": {path: sha256}}`` map.  The latter is useful for a
# shell-free interpreter-plus-script test launcher, where both files need to
# be pinned.  ``sandbox_command_sha256`` is retained as a convenient one-file
# shorthand.
_SANDBOX_ALLOWLIST_PATH_KEYS = ("path", "realpath", "requested", "executable")
_SANDBOX_ALLOWLIST_DIGEST_KEYS = ("sha256", "digest", "sha")

_CODEX_REQUIRED_DISABLED_FEATURES = ("unified_exec", "tools", "search", "memory")
_CODEX_DISABLED_FEATURE_ALIASES = {
    "memories": "memory",
    "search_tool": "search",
    "standalone_web_search": "search",
}


class SandboxConfigurationError(RuntimeError):
    """Raised when an isolated real subprocess lacks an OS-level launcher."""


class CredentialHandoffError(RuntimeError):
    """Raised when an explicitly requested credential handoff is invalid."""


def _redact_sensitive_text(value: Any) -> str:
    """Redact URL credentials and common token forms before writing a trace."""

    text = _as_text(value)
    text = _URL_USERINFO.sub(lambda match: f"{match.group('scheme')}<redacted>@", text)
    text = _URL_QUERY_SECRET.sub(lambda match: f"{match.group('prefix')}<redacted>", text)
    text = _BEARER_SECRET.sub(lambda match: f"{match.group('prefix')}<redacted>", text)
    text = _AUTHORIZATION_SECRET.sub(
        lambda match: f"{match.group('prefix')}<redacted>", text
    )
    return _SECRET_ASSIGNMENT.sub(
        lambda match: f"{match.group('prefix')}<redacted>", text
    )


def _redact_env_value(name: str, value: Any) -> str:
    """Keep benign environment values while never persisting secret values."""

    if _SENSITIVE_ENV_NAME.search(name):
        return "<redacted>"
    return _redact_sensitive_text(value)


def _redact_trace_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _redact_trace_value(nested)
            for key, nested in value.items()
        }
    if isinstance(value, list):
        return [_redact_trace_value(nested) for nested in value]
    if isinstance(value, tuple):
        return [_redact_trace_value(nested) for nested in value]
    if isinstance(value, str):
        return _redact_sensitive_text(value)
    return value


def _sha256_file(path: Path) -> str | None:
    """Hash one regular file without following a symlink supplied by a caller."""

    try:
        if path.is_symlink() or not path.is_file():
            return None
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_mapping(value: Mapping[str, str]) -> str:
    encoded = json.dumps(dict(sorted(value.items())), sort_keys=True, separators=(",", ":"))
    return _sha256_text(encoded)


def _normalize_sha256(value: Any, *, field_name: str) -> str:
    """Validate one hexadecimal SHA-256 value used by an isolation gate."""

    digest = str(value).strip().lower()
    if not _SHA256_RE.fullmatch(digest):
        raise ValueError(f"{field_name} must be a 64-character SHA-256 hex digest")
    return digest


def _allowlist_entry(value: Mapping[str, Any], *, field_name: str) -> tuple[str, str] | None:
    """Normalize one path/digest launcher allowlist entry."""

    path_value = next(
        (value.get(name) for name in _SANDBOX_ALLOWLIST_PATH_KEYS if value.get(name) is not None),
        None,
    )
    digest_value = next(
        (value.get(name) for name in _SANDBOX_ALLOWLIST_DIGEST_KEYS if value.get(name) is not None),
        None,
    )
    if path_value is None and digest_value is None:
        return None
    if path_value is None or digest_value is None:
        raise ValueError(f"{field_name} entries require both path and sha256")
    path = str(path_value).strip()
    if not path:
        raise ValueError(f"{field_name} path must be non-empty")
    return path, _normalize_sha256(digest_value, field_name=f"{field_name}.sha256")


def _normalize_sandbox_allowlist(
    value: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, str], tuple[str, ...] | None]:
    """Normalize explicit launcher path/digest pins and optional argv pin.

    The returned path map is keyed by the path as written in the config.  The
    runtime verifier also compares its resolved realpath, so aliases cannot
    silently select a different file.  ``argv`` is optional and may contain
    the adapter's ``{root}`` placeholder; when supplied it binds the launcher
    command shape in addition to binding file contents.
    """

    if value is None:
        return {}, None
    entries: dict[str, str] = {}
    expected_argv: tuple[str, ...] | None = None

    def add_entry(entry: Mapping[str, Any], *, field_name: str) -> None:
        normalized = _allowlist_entry(entry, field_name=field_name)
        if normalized is None:
            raise ValueError(f"{field_name} must contain a launcher path and digest")
        path, digest = normalized
        previous = entries.get(path)
        if previous is not None and previous != digest:
            raise ValueError(f"{field_name} contains conflicting digests for {path!r}")
        entries[path] = digest

    if isinstance(value, Mapping):
        for key in ("argv", "command"):
            if key in value:
                raw_argv = value[key]
                if isinstance(raw_argv, str) or not isinstance(raw_argv, Sequence):
                    raise ValueError(f"sandbox allowlist {key} must be a sequence")
                expected_argv = tuple(str(part) for part in raw_argv)
                if not expected_argv or any(not part for part in expected_argv):
                    raise ValueError(f"sandbox allowlist {key} must be non-empty")
                break
        direct = _allowlist_entry(value, field_name="sandbox_allowlist")
        if direct is not None:
            add_entry(value, field_name="sandbox_allowlist")
        executables = value.get("executables")
        if executables is not None:
            if not isinstance(executables, Mapping):
                raise ValueError("sandbox_allowlist.executables must be a mapping")
            for path, digest in executables.items():
                add_entry(
                    {"path": path, "sha256": digest},
                    field_name="sandbox_allowlist.executables",
                )
        # A mapping of path -> digest is accepted as a concise allowlist.  Do
        # not mistake the structured keys above for executable paths.
        reserved = {
            "argv",
            "command",
            "executables",
            *(_SANDBOX_ALLOWLIST_PATH_KEYS),
            *(_SANDBOX_ALLOWLIST_DIGEST_KEYS),
        }
        for path, digest in value.items():
            if str(path) in reserved:
                continue
            if isinstance(digest, str):
                add_entry(
                    {"path": path, "sha256": digest},
                    field_name="sandbox_allowlist",
                )
    else:
        if isinstance(value, str):
            raise ValueError("sandbox_allowlist must be a mapping or sequence")
        for index, entry in enumerate(value):
            if not isinstance(entry, Mapping):
                raise ValueError(f"sandbox_allowlist[{index}] must be a mapping")
            add_entry(entry, field_name=f"sandbox_allowlist[{index}]")
    return entries, expected_argv


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _strip_markdown_fences(output: str) -> str:
    """Remove Markdown code-fence lines while preserving enclosed JSON."""

    return "\n".join(
        line for line in output.splitlines() if not line.strip().startswith("```")
    )


def _balanced_json_objects(output: str) -> list[str]:
    """Return balanced JSON-object substrings in their original order."""

    cleaned = _strip_markdown_fences(output)
    candidates: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, character in enumerate(cleaned):
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            if depth == 0:
                start = index
            depth += 1
        elif character == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(cleaned[start : index + 1])
                start = None
    return candidates


def _last_balanced_json_object(output: str) -> dict[str, Any]:
    """Parse the last balanced JSON object in command output.

    This helper is retained for callers of the original private parser.  The
    task-aware parser below additionally unwraps common provider envelopes.
    """

    candidates = _balanced_json_objects(output)
    if not candidates:
        raise ValueError("No balanced JSON object found in CLI output")
    payload = strict_json_loads(candidates[-1])
    if not isinstance(payload, dict):
        raise ValueError("CLI JSON output must be an object")
    return payload


def _nested_json_values(value: Any) -> list[Any]:
    """Yield an object and likely response envelopes, deepest values first."""

    values: list[Any] = [value]
    if isinstance(value, Mapping):
        for key in ("result", "response", "output", "text", "content", "data", "message"):
            nested = value.get(key)
            if isinstance(nested, (Mapping, list, str)):
                values.extend(_nested_json_values(nested))
    elif isinstance(value, list):
        for nested in value:
            if isinstance(nested, (Mapping, list, str)):
                values.extend(_nested_json_values(nested))
    return values


def _json_candidates(output: str) -> list[Any]:
    """Parse direct and nested JSON objects from a CLI transcript."""

    parsed: list[Any] = []
    for source in reversed(_balanced_json_objects(output)):
        try:
            root = strict_json_loads(source)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        for value in _nested_json_values(root):
            if isinstance(value, str):
                for nested_source in reversed(_balanced_json_objects(value)):
                    try:
                        parsed.append(strict_json_loads(nested_source))
                    except (TypeError, ValueError, json.JSONDecodeError):
                        continue
            else:
                parsed.append(value)
    return parsed


_GEMINI_DENY_ALL_POLICY = """# Generated for one isolated textpredopt request.
[[rule]]
toolName = "*"
decision = "deny"
priority = 999
"""


_GEMINI_GENERATION_KEYS = frozenset(
    {"temperature", "maxOutputTokens", "thinkingConfig"}
)
_GEMINI_GENERATION_KEY_ALIASES = {
    "max_output_tokens": "maxOutputTokens",
    "thinking_config": "thinkingConfig",
}
_GEMINI_MODEL_CONFIG_SOURCE = (
    "modelConfigs.customAliases.<alias>.modelConfig.generateContentConfig"
)


def _normalize_gemini_generation_config(
    *,
    provider: str,
    model: str | None,
    isolate: bool,
    max_retries: int,
    generation_config: Mapping[str, Any] | None,
    temperature: float | int | None,
    max_output_tokens: int | None,
    thinking_config: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Validate settings that Gemini CLI 0.60.0 forwards to the SDK.

    The CLI's source-documented route is ``settings.modelConfigs``.  A
    requested generation setting is therefore strict: it needs a concrete
    model and the isolated settings-file route.  Legacy calls with no
    generation settings retain their historical behavior explicitly.
    """

    supplied_convenience = {
        "temperature": temperature,
        "maxOutputTokens": max_output_tokens,
        "thinkingConfig": thinking_config,
    }
    supplied_convenience = {
        key: value for key, value in supplied_convenience.items() if value is not None
    }
    if generation_config is None:
        raw: dict[str, Any] = {}
    elif not isinstance(generation_config, Mapping):
        raise ValueError("gemini_generation_config must be a mapping")
    else:
        raw = {}
        for raw_key, value in generation_config.items():
            key = _GEMINI_GENERATION_KEY_ALIASES.get(str(raw_key), str(raw_key))
            if key in raw:
                raise ValueError(
                    f"gemini generation setting {key!r} was supplied more than once"
                )
            raw[key] = value
    for key, value in supplied_convenience.items():
        if key in raw:
            raise ValueError(
                f"gemini generation setting {key!r} was supplied more than once"
            )
        raw[key] = value

    if provider == "claude":
        # Claude Code exposes output length through its CLI/environment, but
        # does not expose Gemini's temperature or generation-config controls.
        # Accept only the explicit output cap so the isolated child can
        # receive the documented CLAUDE_CODE_MAX_OUTPUT_TOKENS setting.
        unsupported = set(supplied_convenience) - {"maxOutputTokens"}
        if generation_config is not None or unsupported:
            raise ValueError(
                "Claude CLI supports only max_output_tokens through this adapter; "
                "temperature and Gemini generation settings are unsupported"
            )
        if "maxOutputTokens" in supplied_convenience:
            value = supplied_convenience["maxOutputTokens"]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("Claude max_output_tokens must be a positive integer")
        return None

    if not raw:
        if provider != "gemini" and supplied_convenience:
            raise ValueError(
                "temperature, max_output_tokens, and thinking_config are supported "
                "only by the gemini provider"
            )
        return None
    if provider != "gemini":
        raise ValueError(
            "gemini_generation_config and Gemini generation settings require provider='gemini'"
        )
    if not isolate:
        raise ValueError(
            "Gemini generation settings require isolate=True so the audited "
            "settings route is used before subprocess execution"
        )
    if max_retries != 0:
        raise ValueError(
            "Gemini generation settings require max_retries=0; outer retries "
            "would exceed the one-request generation cap"
        )
    if model is None or not str(model).strip():
        raise ValueError(
            "Gemini generation settings require a concrete model; automatic or "
            "missing model selection is unsupported"
        )
    normalized_model = str(model).strip()
    model_id = normalized_model.removeprefix("models/")
    # Gemini CLI's availability policy intentionally routes Gemini 3 and
    # flash-lite models through fallback chains.  A strict generation request
    # cannot allow that policy to change the requested model or its caps.
    if not model_id.startswith("gemini-"):
        raise ValueError(
            "Gemini generation settings require a concrete gemini-* model id; "
            "aliases are unsupported"
        )
    lower_model_id = model_id.lower()
    if lower_model_id.startswith("gemini-3") or "flash-lite" in lower_model_id:
        raise ValueError(
            f"Gemini strict generation settings do not support {normalized_model!r}: "
            "its CLI availability policy may select a fallback model"
        )

    unknown = sorted(set(raw) - _GEMINI_GENERATION_KEYS)
    if unknown:
        raise ValueError(
            "Unsupported Gemini generation setting(s): " + ", ".join(unknown)
        )
    normalized: dict[str, Any] = {}
    if "temperature" in raw:
        value = raw["temperature"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Gemini temperature must be a finite number")
        value = float(value)
        if not math.isfinite(value) or value < 0.0 or value > 2.0:
            raise ValueError("Gemini temperature must be finite and in [0, 2]")
        normalized["temperature"] = value
    if "maxOutputTokens" in raw:
        value = raw["maxOutputTokens"]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError("Gemini maxOutputTokens must be a positive integer")
        normalized["maxOutputTokens"] = value
    if "thinkingConfig" in raw:
        value = raw["thinkingConfig"]
        if not isinstance(value, Mapping) or not value:
            raise ValueError("Gemini thinkingConfig must be a non-empty mapping")
        unknown_thinking = sorted(
            set(str(key) for key in value) -
            {"includeThoughts", "thinkingBudget", "thinkingLevel"}
        )
        if unknown_thinking:
            raise ValueError(
                "Unsupported Gemini thinkingConfig setting(s): "
                + ", ".join(unknown_thinking)
            )
        thinking: dict[str, Any] = {}
        if "includeThoughts" in value:
            include_thoughts = value["includeThoughts"]
            if not isinstance(include_thoughts, bool):
                raise ValueError("Gemini thinkingConfig.includeThoughts must be boolean")
            thinking["includeThoughts"] = include_thoughts
        if "thinkingBudget" in value:
            budget = value["thinkingBudget"]
            if isinstance(budget, bool) or not isinstance(budget, int) or budget < -1:
                raise ValueError(
                    "Gemini thinkingConfig.thinkingBudget must be an integer >= -1"
                )
            thinking["thinkingBudget"] = budget
        if "thinkingLevel" in value:
            level = value["thinkingLevel"]
            if not isinstance(level, str) or not level.strip():
                raise ValueError("Gemini thinkingConfig.thinkingLevel must be a string")
            thinking["thinkingLevel"] = level.strip()
        normalized["thinkingConfig"] = thinking
    return normalized


def _gemini_settings(
    *,
    model: str | None = None,
    generation_config: Mapping[str, Any] | None = None,
    model_alias: str | None = None,
) -> dict[str, Any]:
    """Return settings that keep one Gemini request hermetic and bounded.

    The generation settings are written through the source-documented
    ``modelConfigs.customAliases`` and ``customOverrides`` route.  The exact
    model override preserves the cap if the CLI re-resolves the model after an
    availability transition.
    """

    settings: dict[str, Any] = {
        "general": {
            "enableAutoUpdate": False,
            "enableAutoUpdateNotification": False,
            "maxAttempts": 1,
            "retryFetchErrors": False,
            "plan": {"modelRouting": False},
        },
        "privacy": {"usageStatisticsEnabled": False},
        "telemetry": {
            "enabled": False,
            "traces": False,
            "logPrompts": False,
            "useCollector": False,
        },
        "experimental": {"autoMemory": False},
        "context": {
            "fileName": [f"__{LEGACY_CACHE_NAMESPACE}_disabled_context__"],
            "includeDirectories": [],
            "loadMemoryFromIncludeDirectories": False,
        },
        "admin": {
            "extensions": {"enabled": False},
            "mcp": {"enabled": False},
        },
        "tools": {"sandbox": False},
    }
    if generation_config is not None:
        if model is None or model_alias is None:
            raise ValueError(
                "Gemini generation settings require model and model_alias in settings"
            )
        model_config = {
            "model": model,
            "generateContentConfig": _redact_trace_value(dict(generation_config)),
        }
        settings["modelConfigs"] = {
            "customAliases": {model_alias: {"modelConfig": model_config}},
            "customOverrides": [
                {"match": {"model": model_alias}, "modelConfig": model_config},
                {"match": {"model": model}, "modelConfig": model_config},
            ],
        }
    return settings


def _gemini_generation_control_receipt(
    *,
    model: str | None = None,
    generation_config: Mapping[str, Any] | None = None,
    model_alias: str | None = None,
) -> dict[str, Any]:
    """Describe source-proven settings without claiming runtime application.

    The local fake runner can verify the serialized settings, but only a real
    provider response can verify what generation config was accepted.  The
    receipt therefore keeps ``runtime_verified`` false until such evidence
    exists and never records a requested value as applied merely because it
    was written to settings.json.
    """

    if generation_config is None:
        field_status = {
            "requested": None,
            "settings_written": False,
            "runtime_verified": False,
            "status": "not_requested",
        }
        return {
            "status": "not_requested",
            "settings_written": False,
            "runtime_verified": False,
            "settings_path_audited": _GEMINI_MODEL_CONFIG_SOURCE,
            "temperature": dict(field_status),
            "max_output_tokens": dict(field_status),
            "thinking": dict(field_status),
        }

    def field_status(key: str, receipt_key: str) -> dict[str, Any]:
        requested = generation_config.get(key)
        return {
            "requested": _redact_trace_value(requested),
            "settings_key": receipt_key,
            "settings_written": requested is not None,
            "runtime_verified": False,
            "status": (
                "source_proven_settings_written"
                if requested is not None
                else "not_requested"
            ),
        }

    return {
        "status": "source_proven_settings_written",
        "settings_written": True,
        "runtime_verified": False,
        "settings_path_audited": _GEMINI_MODEL_CONFIG_SOURCE,
        "model": model,
        "model_alias": model_alias,
        "generation_config": _redact_trace_value(dict(generation_config)),
        "retry_controls": {
            "general.maxAttempts": 1,
            "general.retryFetchErrors": False,
            "policy": "single_concrete_model_required",
        },
        "temperature": field_status("temperature", "temperature"),
        "max_output_tokens": field_status(
            "maxOutputTokens", "maxOutputTokens"
        ),
        "thinking": field_status("thinkingConfig", "thinkingConfig"),
    }


def _write_gemini_isolation_controls(
    root: Path,
    gemini_config: Path,
    *,
    model: str | None = None,
    generation_config: Mapping[str, Any] | None = None,
    model_alias: str | None = None,
) -> None:
    """Write per-attempt Gemini settings and a source-correct deny policy."""

    (gemini_config / "settings.json").write_text(
        json.dumps(
            _gemini_settings(
                model=model,
                generation_config=generation_config,
                model_alias=model_alias,
            ),
            sort_keys=True,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (root / "gemini-deny-all.toml").write_text(
        _GEMINI_DENY_ALL_POLICY,
        encoding="utf-8",
    )


def _json_object_roots(output: str) -> list[dict[str, Any]]:
    """Parse top-level JSON objects from JSON or JSONL provider output."""

    roots: list[dict[str, Any]] = []
    for source in _balanced_json_objects(output):
        try:
            value = strict_json_loads(source)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(value, Mapping):
            roots.append(dict(value))
    return roots


def _gemini_message_text(value: Any) -> str:
    """Extract text parts from one Gemini stream message content value."""

    if isinstance(value, str):
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return "".join(
            str(part.get("text", ""))
            for part in value
            if isinstance(part, Mapping) and isinstance(part.get("text"), str)
        )
    return ""


def _provider_nonnegative_number(value: Any) -> int | float | None:
    """Normalize optional provider timing/count metadata without inventing it."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        return None
    if number.is_integer():
        return int(number)
    return number


def _first_provider_number(value: Mapping[str, Any], names: Sequence[str]) -> int | float | None:
    for name in names:
        if name in value:
            normalized = _provider_nonnegative_number(value[name])
            if normalized is not None:
                return normalized
    return None


_TERMINAL_SUCCESS_STATUSES = frozenset(
    {"success", "succeeded", "completed", "complete", "ok", "done"}
)


# These fields are transport metadata, rather than task-level forecast
# fields.  In an isolated request any non-empty value means that the child
# reported a refusal, incomplete generation, safety/tool activity, or an
# execution failure.  Keeping this list shared across the provider parsers
# prevents a scalar error (for example ``"error": "quota"``) from being
# missed simply because it is not a mapping.
_CLI_FAILURE_KEYS = frozenset(
    {
        "error",
        "errors",
        "failure",
        "failures",
        "refusal",
        "refused",
        "tool",
        "tools",
        "tool_use",
        "tool_call",
        "tool_calls",
        "truncated",
        "incomplete",
        "cancelled",
        "canceled",
        "safety",
        "safety_filter",
        "permission_denials",
    }
)


def _nonempty_metadata(value: Any) -> bool:
    """Return whether a provider metadata value represents an event."""

    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (Mapping, Sequence)):
        return bool(value)
    # Numeric/error sentinel values are unusual, but treating them as an
    # event is safer than admitting a nested forecast after an ambiguous
    # provider response.
    return True


def _failure_metadata(root: Mapping[str, Any]) -> list[Any]:
    """Collect scalar and structured provider failure metadata from a root."""

    failures: list[Any] = []
    for key in ("is_error", "isError"):
        if key in root and _nonempty_metadata(root[key]):
            failures.append({key: root[key]})
    for key in _CLI_FAILURE_KEYS:
        if key in root and _nonempty_metadata(root[key]):
            failures.append({key: root[key]})
    return failures


def _claude_output_metadata(
    output: str,
    *,
    expected_model: str | None = None,
) -> dict[str, Any]:
    """Validate the terminal Claude CLI envelope before parsing task JSON.

    Claude's JSON print mode emits a terminal ``type=result`` object with a
    successful ``subtype`` and a concrete model identity.  A nested task JSON
    object is usable only after those transport-level checks pass.  This keeps
    refusals, safety/tool events, and incomplete output from becoming a
    forecast merely because they contain a valid-looking nested object.
    """

    roots = _json_object_roots(output)
    response_parts: list[str] = []
    models: list[str] = []
    terminal_statuses: list[str] = []
    errors: list[Any] = []
    tool_events: list[dict[str, Any]] = []
    for root in roots:
        root_type = str(root.get("type", "")).lower()
        if root_type in {"tool_use", "tool_result", "tool_call", "tool"}:
            tool_events.append(root)
        errors.extend(_failure_metadata(root))
        stop_reason = root.get("stop_reason", root.get("stopReason"))
        if isinstance(stop_reason, str) and stop_reason.strip().lower() not in {
            "end_turn", "stop", "completed", "success", "done"
        }:
            errors.append({"stop_reason": stop_reason})
        for key in ("model", "model_id", "modelId", "resolved_model", "resolvedModel"):
            value = root.get(key)
            if isinstance(value, str) and value:
                models.append(value)
        if root_type == "result" or any(
            isinstance(root.get(key), str) for key in ("subtype", "status")
        ):
            status = root.get("subtype", root.get("status"))
            if isinstance(status, str):
                terminal_statuses.append(status.strip().lower())
            if isinstance(root.get("result"), str):
                response_parts.append(root["result"])
            elif isinstance(root.get("response"), str):
                response_parts.append(root["response"])
            elif isinstance(root.get("output"), str):
                response_parts.append(root["output"])
            elif isinstance(root.get("content"), str):
                response_parts.append(root["content"])
            elif isinstance(root.get("content"), Sequence):
                text = _gemini_message_text(root.get("content"))
                if text:
                    response_parts.append(text)
    # A successful terminal result must be present, and every reported
    # terminal status must be successful.  Do not accept status-less output.
    strict_error: str | None = None
    if not terminal_statuses:
        strict_error = "Claude terminal success status is missing"
    elif any(status not in _TERMINAL_SUCCESS_STATUSES for status in terminal_statuses):
        strict_error = f"Claude terminal status is not successful: {terminal_statuses!r}"
    elif errors:
        strict_error = "Claude reported refusal, error, safety, or permission activity"
    elif tool_events:
        strict_error = "Claude emitted tool activity in a strict no-tool request"
    elif not models:
        strict_error = "Claude actual model evidence is missing"
    elif expected_model and any(model != expected_model for model in models):
        strict_error = (
            f"Claude resolved model {models[0]!r}, expected {expected_model!r}"
        )
    elif len(set(models)) > 1:
        strict_error = f"Claude resolved multiple models: {models!r}"
    elif not response_parts:
        strict_error = "Claude terminal response text is missing"
    return {
        "roots": roots,
        "response_text": "".join(response_parts) if response_parts else None,
        "resolved_models": list(dict.fromkeys(models)),
        "terminal_statuses": terminal_statuses,
        "strict_error": strict_error,
    }


def _codex_output_metadata(
    output: str,
    *,
    expected_model: str | None = None,
) -> dict[str, Any]:
    """Validate an isolated Codex JSON transcript before admitting task JSON.

    Codex's JSONL surface has changed names across CLI versions (``result``,
    ``response``, and an ``item.agent_message`` are all seen in private
    runs).  The transport contract is therefore intentionally small and
    provider-neutral: an explicit successful terminal status, a concrete
    model identity, response text, and no refusal/error/tool metadata.  A
    bare task object has none of these proofs and fails closed.
    """

    roots = _json_object_roots(output)
    response_parts: list[str] = []
    models: list[str] = []
    terminal_statuses: list[str] = []
    errors: list[Any] = []
    tool_events: list[dict[str, Any]] = []
    for root in roots:
        root_type = str(root.get("type", root.get("event", ""))).lower()
        if root_type in {"tool_use", "tool_result", "tool_call", "tool"}:
            tool_events.append(root)
        errors.extend(_failure_metadata(root))
        for key in ("model", "model_id", "modelId", "resolved_model", "resolvedModel", "model_identifier"):
            value = root.get(key)
            if isinstance(value, str) and value.strip():
                models.append(value.strip())
        for key in ("status", "subtype"):
            value = root.get(key)
            if isinstance(value, str):
                terminal_statuses.append(value.strip().lower())
        stop_reason = root.get("stop_reason", root.get("stopReason"))
        if isinstance(stop_reason, str) and stop_reason.strip().lower() not in {
            "end_turn", "stop", "completed", "success", "done"
        }:
            errors.append({"stop_reason": stop_reason})
        for key in ("result", "response", "output", "content", "message"):
            value = root.get(key)
            if isinstance(value, str) and value:
                response_parts.append(value)
        item = root.get("item")
        if isinstance(item, Mapping):
            errors.extend(_failure_metadata(item))
            item_type = str(item.get("type", "")).lower()
            if item_type in {"tool_use", "tool_result", "tool_call", "tool"}:
                tool_events.append(dict(item))
            for key in ("model", "model_id", "modelId", "resolved_model", "resolvedModel", "model_identifier"):
                value = item.get(key)
                if isinstance(value, str) and value.strip():
                    models.append(value.strip())
            item_status = item.get("status", item.get("subtype"))
            if isinstance(item_status, str):
                terminal_statuses.append(item_status.strip().lower())
            for key in ("text", "result", "response", "output", "content", "message"):
                value = item.get(key)
                if isinstance(value, str) and value:
                    response_parts.append(value)
        nested_result = root.get("result")
        if isinstance(nested_result, Mapping):
            errors.extend(_failure_metadata(nested_result))
            nested_status = nested_result.get("status", nested_result.get("subtype"))
            if isinstance(nested_status, str):
                terminal_statuses.append(nested_status.strip().lower())
            for key in ("model", "model_id", "modelId", "resolved_model", "resolvedModel", "model_identifier"):
                value = nested_result.get(key)
                if isinstance(value, str) and value.strip():
                    models.append(value.strip())
            for key in ("response", "output", "content", "message", "text"):
                value = nested_result.get(key)
                if isinstance(value, str) and value:
                    response_parts.append(value)

    strict_error: str | None = None
    if not terminal_statuses:
        strict_error = "Codex terminal success status is missing"
    elif any(status not in _TERMINAL_SUCCESS_STATUSES for status in terminal_statuses):
        strict_error = f"Codex terminal status is not successful: {terminal_statuses!r}"
    elif errors:
        strict_error = "Codex reported refusal, error, safety, or incomplete activity"
    elif tool_events:
        strict_error = "Codex emitted tool activity in a strict no-tool request"
    elif not models:
        strict_error = "Codex actual model evidence is missing"
    elif expected_model and any(model != expected_model for model in models):
        strict_error = (
            f"Codex resolved model {models[0]!r}, expected {expected_model!r}"
        )
    elif len(set(models)) > 1:
        strict_error = f"Codex resolved multiple models: {models!r}"
    elif not response_parts:
        strict_error = "Codex terminal response text is missing"
    return {
        "roots": roots,
        "response_text": "".join(response_parts) if response_parts else None,
        "resolved_models": list(dict.fromkeys(models)),
        "terminal_statuses": terminal_statuses,
        "strict_error": strict_error,
    }


def _gemini_output_metadata(output: str, *, expected_model: str | None = None) -> dict[str, Any]:
    """Read Gemini's response envelope without treating metadata as task JSON.

    Gemini JSON mode places model text under ``response``.  Stream JSON places
    it in assistant ``message`` events and puts usage/timing in the final
    ``result.stats`` event.  Only those text-bearing fields are returned in
    ``response_text``; stats and tool events remain metadata.
    """

    roots = _json_object_roots(output)
    response_parts: list[str] = []
    assistant_parts: list[str] = []
    stats: Mapping[str, Any] | None = None
    requested_models: list[str] = []
    reported_models: list[str] = []
    errors: list[Any] = []
    tool_events: list[dict[str, Any]] = []
    result_statuses: list[str] = []

    for root in roots:
        event_type = str(root.get("type", root.get("event", ""))).lower()
        nested_result = (
            root.get("result") if isinstance(root.get("result"), Mapping) else None
        )
        errors.extend(_failure_metadata(root))
        if isinstance(root.get("response"), str):
            response_parts.append(str(root["response"]))
        if event_type == "message":
            role = str(root.get("role", "")).lower()
            if role in {"assistant", "agent", "model"}:
                message = _gemini_message_text(root.get("content"))
                if message:
                    assistant_parts.append(message)
        if event_type == "init" and isinstance(root.get("model"), str):
            requested_models.append(str(root["model"]))
            reported_models.append(str(root["model"]))
        if event_type in {"tool_use", "tool_result", "tool_call", "tool"}:
            tool_events.append(root)
        if event_type == "error":
            errors.append(root.get("error", root))
        status_value = root.get("status")
        if not isinstance(status_value, str) and nested_result is not None:
            status_value = nested_result.get("status")
        if isinstance(status_value, str) and event_type in {
            "result", "complete", "completed", "done", ""
        }:
            result_statuses.append(str(status_value))
        if isinstance(root.get("model"), str) and event_type in {
            "result", "complete", "completed", "done"
        }:
            reported_models.append(str(root["model"]))
        if isinstance(root.get("stats"), Mapping):
            stats = root["stats"]
        if nested_result is not None:
            nested_response = nested_result.get("response")
            if isinstance(nested_response, str):
                response_parts.append(nested_response)
            nested_error = nested_result.get("error")
            if _nonempty_metadata(nested_error):
                errors.append({"error": nested_error})
            errors.extend(_failure_metadata(nested_result))
            nested_stats = nested_result.get("stats")
            if isinstance(nested_stats, Mapping):
                stats = nested_stats

    response_text: str | None
    if assistant_parts:
        response_text = "".join(assistant_parts)
    elif response_parts:
        response_text = "".join(response_parts)
    else:
        response_text = None

    model_stats = stats.get("models") if isinstance(stats, Mapping) else None
    actual_models = (
        [str(name) for name in model_stats.keys() if str(name).strip()]
        if isinstance(model_stats, Mapping) and model_stats
        else list(dict.fromkeys(model for model in reported_models if model.strip()))
    )
    usage: Mapping[str, Any] | None = None
    if isinstance(model_stats, Mapping):
        # ``stats.models`` also contains API timing-only entries.  Report
        # provider usage only when Gemini supplied a non-empty token mapping;
        # retain the complete model stats separately for auditability.
        token_models = {
            str(name): value
            for name, value in model_stats.items()
            if isinstance(value, Mapping)
            and isinstance(value.get("tokens"), Mapping)
            and bool(value.get("tokens"))
        }
        usage = token_models or None
    latency_by_model: dict[str, Any] = {}
    requests_by_model: dict[str, Any] = {}
    if isinstance(model_stats, Mapping):
        for name, value in model_stats.items():
            if not isinstance(value, Mapping):
                continue
            api = value.get("api")
            sources = [value]
            if isinstance(api, Mapping):
                sources.insert(0, api)
            latency = next(
                (
                    number
                    for source in sources
                    if isinstance(source, Mapping)
                    for number in [
                        _first_provider_number(
                            source,
                            (
                                "totalLatencyMs",
                                "total_latency_ms",
                                "latencyMs",
                                "latency_ms",
                                "providerLatencyMs",
                                "provider_latency_ms",
                            ),
                        )
                    ]
                    if number is not None
                ),
                None,
            )
            requests = next(
                (
                    number
                    for source in sources
                    if isinstance(source, Mapping)
                    for number in [
                        _first_provider_number(
                            source,
                            (
                                "totalRequests",
                                "total_requests",
                                "requestCount",
                                "request_count",
                                "requests",
                            ),
                        )
                    ]
                    if number is not None
                ),
                None,
            )
            if latency is not None:
                latency_by_model[str(name)] = latency
            if requests is not None:
                requests_by_model[str(name)] = requests
    # Some Gemini CLI versions put aggregate counters beside ``models``.  Keep
    # these optional and bind them to the sole reported model when one exists;
    # absence remains an explicit unknown below.
    aggregate_sources: list[Mapping[str, Any]] = []
    if isinstance(stats, Mapping):
        aggregate_sources.append(stats)
        aggregate_api = stats.get("api")
        if isinstance(aggregate_api, Mapping):
            aggregate_sources.insert(0, aggregate_api)
    aggregate_latency = next(
        (
            number
            for source in aggregate_sources
            for number in [
                _first_provider_number(
                    source,
                    (
                        "totalLatencyMs",
                        "total_latency_ms",
                        "latencyMs",
                        "latency_ms",
                        "providerLatencyMs",
                        "provider_latency_ms",
                    ),
                )
            ]
            if number is not None
        ),
        None,
    )
    aggregate_requests = next(
        (
            number
            for source in aggregate_sources
            for number in [
                _first_provider_number(
                    source,
                    (
                        "totalRequests",
                        "total_requests",
                        "requestCount",
                        "request_count",
                        "requests",
                    ),
                )
            ]
            if number is not None
        ),
        None,
    )
    aggregate_model = actual_models[0] if len(actual_models) == 1 else None
    if aggregate_model is not None:
        if aggregate_latency is not None and not latency_by_model:
            latency_by_model[aggregate_model] = aggregate_latency
        if aggregate_requests is not None and not requests_by_model:
            requests_by_model[aggregate_model] = aggregate_requests

    provider_latency_ms: Any | None = None
    if len(latency_by_model) == 1:
        provider_latency_ms = next(iter(latency_by_model.values()))
    provider_request_count: Any | None = None
    if len(requests_by_model) == 1:
        # This is Gemini's own API request counter.  Do not infer it from the
        # adapter retry count or from elapsed time.
        provider_request_count = next(iter(requests_by_model.values()))
    provider_duration_ms = (
        _first_provider_number(
            stats,
            ("duration_ms", "durationMs", "totalDurationMs", "total_duration_ms"),
        )
        if isinstance(stats, Mapping)
        else None
    )
    tools_stats = stats.get("tools") if isinstance(stats, Mapping) else None
    tool_calls = (
        tools_stats.get("totalCalls")
        if isinstance(tools_stats, Mapping) and "totalCalls" in tools_stats
        else None
    )
    tool_activity = bool(tool_events) or (
        isinstance(tool_calls, (int, float)) and tool_calls > 0
    )

    strict_error: str | None = None
    normalized_statuses = [status.strip().lower() for status in result_statuses]
    result_status = result_statuses[-1] if result_statuses else None
    if not normalized_statuses:
        strict_error = "Gemini terminal success status is missing"
    elif any(status not in _TERMINAL_SUCCESS_STATUSES for status in normalized_statuses):
        strict_error = f"Gemini terminal status is not successful: {result_statuses!r}"
    elif len(actual_models) > 1:
        strict_error = f"Gemini resolved multiple models: {actual_models!r}"
    elif not actual_models:
        strict_error = "Gemini actual model evidence is missing"
    elif reported_models and any(model not in actual_models for model in reported_models):
        strict_error = (
            "Gemini reported model evidence is inconsistent: "
            f"{reported_models!r} versus {actual_models!r}"
        )
    elif expected_model and actual_models[0] != expected_model:
        strict_error = (
            f"Gemini resolved model {actual_models[0]!r}, expected {expected_model!r}"
        )
    elif tool_activity:
        strict_error = "Gemini emitted tool activity in a strict no-tool request"
    elif errors:
        strict_error = "Gemini reported an error event"

    return {
        "roots": roots,
        "response_text": response_text,
        "stats": stats,
        "requested_models": requested_models,
        "resolved_models": actual_models,
        "usage": usage,
        "usage_status": "reported" if usage is not None else "unknown",
        "provider_latency_ms": provider_latency_ms,
        "provider_latency_by_model": latency_by_model,
        "provider_latency_status": (
            "reported"
            if any(value is not None for value in latency_by_model.values())
            else "unknown"
        ),
        "provider_duration_ms": provider_duration_ms,
        "provider_duration_status": (
            "reported" if provider_duration_ms is not None else "unknown"
        ),
        "provider_requests_by_model": requests_by_model,
        "provider_request_count": provider_request_count,
        "provider_request_count_status": (
            "reported"
            if any(value is not None for value in requests_by_model.values())
            else "unknown"
        ),
        "tool_events": tool_events,
        "tool_calls": tool_calls,
        "errors": errors,
        "result_status": result_status,
        "strict_error": strict_error,
    }


def _usage_from_output(output: str) -> Any | None:
    """Return provider-reported usage metadata when a response contains it."""

    def find(value: Any) -> Any | None:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                if str(key).lower() in {"usage", "usage_metadata", "token_usage"}:
                    return nested
            for nested in value.values():
                found = find(nested)
                if found is not None:
                    return found
        elif isinstance(value, list):
            for nested in value:
                found = find(nested)
                if found is not None:
                    return found
        return None

    for value in _json_candidates(output):
        found = find(value)
        if found is not None:
            return found
    return None


class CliJsonExtractor(BaseExtractor):
    """Extract one of the five task JSON contracts through a local CLI.

    ``isolate=True`` is the audited mode.  It runs with a fresh clean process
    boundary for every retry and sends the prompt on stdin.  ``isolate=False``
    preserves the pre-existing argv transport for old private runs.
    """

    representation_kind = "semantic_json"

    def __init__(
        self,
        *,
        extractor_id: str,
        schema_version: str,
        provider: str,
        json_schema: dict[str, Any] | None = None,
        cache_store: CacheStore,
        model: str | None = None,
        gemini_generation_config: Mapping[str, Any] | None = None,
        temperature: float | int | None = None,
        max_output_tokens: int | None = None,
        thinking_config: Mapping[str, Any] | None = None,
        prompt_version: str = "v1",
        reasoning_effort: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int = 0,
        run_record_dir: str | Path = "artifacts/runs",
        runner: SubprocessRunner | None = None,
        task: str | None = None,
        isolate: bool | None = None,
        stdin_mode: str | None = None,
        cli_path: str | Path | None = None,
        isolation_root: str | Path | None = None,
        sandbox_command: Sequence[str] | str | None = None,
        sandbox_allowlist: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        sandbox_command_allowlist: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
        sandbox_command_sha256: str | Mapping[str, str] | None = None,
        sandbox_digest: str | Mapping[str, str] | None = None,
        codex_feature_policy: Mapping[str, Any] | None = None,
        credential_env: Mapping[str, str] | Sequence[str] | None = None,
        credential_files: Mapping[str, str | Path] | None = None,
        repeat_index: int = 0,
        run_context: Mapping[str, Any] | None = None,
        prompt_mode: str = "prediction_only",
        optimizer_config: Mapping[str, Any] | None = None,
    ) -> None:
        provider = str(provider).strip().lower()
        # Direct configs use ``gemini_cli`` to distinguish this transport from
        # hosted Gemini clients.  The underlying CLI protocol is still the
        # registered ``gemini`` provider and shares its parser/settings path.
        if provider == "gemini_cli":
            provider = "gemini"
        if provider not in {"claude", "codex", "gemini"}:
            raise ValueError("cli_json provider must be 'claude', 'codex', or 'gemini'")
        if reasoning_effort is not None and provider not in {"codex", "claude"}:
            raise ValueError(
                "reasoning_effort is supported only by the codex and claude providers"
            )
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive when supplied")
        if stdin_mode is not None and stdin_mode not in {"argv", "stdin"}:
            raise ValueError("stdin_mode must be 'argv' or 'stdin'")
        if repeat_index < 0:
            raise ValueError("repeat_index must be non-negative")

        self.extractor_id = extractor_id
        self.schema_version = schema_version
        self.provider = provider
        self.model = model or None
        self.prompt_version = prompt_version
        self.prompt_mode = normalize_prompt_mode(prompt_mode)
        self.reasoning_effort = reasoning_effort
        self.max_output_tokens = (
            None if max_output_tokens is None else int(max_output_tokens)
        )
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.task = normalize_task(task or task_from_schema_version(schema_version))
        self.json_schema = json_schema or task_json_schema(self.task)
        self.cache_store = cache_store
        self.run_record_dir = Path(run_record_dir)
        self._runner_injected = runner is not None
        self.runner = runner or subprocess.run
        # Real subprocess use defaults to the isolated boundary.  A supplied
        # runner with no explicit setting retains the old in-process test
        # double contract, which is why the historical unit tests can keep
        # asserting their argv and empty-stdin details.
        self.isolate = (runner is None) if isolate is None else bool(isolate)
        if self.isolate and not self.model:
            raise ValueError(
                "isolate=True requires an explicit model so the provider "
                "identity cannot fall back silently"
            )
        # Old callers that inject a runner and omit the new option continue to
        # see the old empty-stdin/argv contract.  Isolated configs always use
        # stdin unless they explicitly request the legacy transport.
        self.stdin_mode = stdin_mode or ("stdin" if self.isolate else "argv")
        self.gemini_generation_config = _normalize_gemini_generation_config(
            provider=provider,
            model=self.model,
            isolate=self.isolate,
            max_retries=max_retries,
            generation_config=gemini_generation_config,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_config=thinking_config,
        )
        if cli_path is None:
            self.cli_path = None
        else:
            raw_cli_path = str(cli_path)
            # A configured path is resolved before changing cwd to the clean
            # attempt directory; bare provider names still resolve through
            # the sanitized child PATH.
            self.cli_path = (
                str(Path(raw_cli_path).expanduser().resolve())
                if "/" in raw_cli_path
                else raw_cli_path
            )
        self.isolation_root = None if isolation_root is None else Path(isolation_root)
        self.sandbox_command = self._normalize_sandbox_command(sandbox_command)
        if sandbox_allowlist is not None and sandbox_command_allowlist is not None:
            raise ValueError(
                "Provide only one of sandbox_allowlist and sandbox_command_allowlist"
            )
        raw_allowlist = (
            sandbox_allowlist
            if sandbox_allowlist is not None
            else sandbox_command_allowlist
        )
        self.sandbox_allowlist, self.sandbox_allowlist_argv = _normalize_sandbox_allowlist(
            raw_allowlist
        )
        if sandbox_command_sha256 is not None and sandbox_digest is not None:
            raise ValueError(
                "Provide only one of sandbox_command_sha256 and sandbox_digest"
            )
        shorthand_digest = (
            sandbox_command_sha256
            if sandbox_command_sha256 is not None
            else sandbox_digest
        )
        self.sandbox_command_sha256 = self._normalize_sandbox_digest_map(
            shorthand_digest
        )
        for path, digest in self.sandbox_command_sha256.items():
            previous = self.sandbox_allowlist.get(path)
            if previous is not None and previous != digest:
                raise ValueError(
                    f"Conflicting sandbox digest pins for launcher path {path!r}"
                )
            self.sandbox_allowlist[path] = digest
        if codex_feature_policy is not None and not isinstance(
            codex_feature_policy, Mapping
        ):
            raise ValueError("codex_feature_policy must be a mapping when supplied")
        self.codex_feature_policy = (
            None if codex_feature_policy is None else dict(codex_feature_policy)
        )
        self.credential_env = self._normalize_credential_env(credential_env)
        self.credential_files = {
            str(target): str(source)
            for target, source in (credential_files or {}).items()
        }
        self.repeat_index = repeat_index
        self.run_context = dict(run_context or {})
        self._optimizer_config = (
            None if optimizer_config is None else dict(optimizer_config)
        )
        self.representation_kind = task_representation_kind(self.task)

    def _uses_legacy_v1_prompt(self) -> bool:
        """Identify the pre-task-aware DemandShift argv prompt contract.

        Historical v1 CLI runs hashed the inventory prompt directly and sent
        no anchor or optimizer context.  Keep that byte contract available
        only when the caller has not opted into the current task-aware
        optimizer contract.  Isolated requests and configured optimizer
        prompts remain on the task-aware route; v2 is never routed through
        this compatibility path.
        """

        return (
            not self.isolate
            and self.task == "demandshift_inventory"
            and self.prompt_version == "v1"
            and self.prompt_mode == "prediction_only"
            and self._optimizer_config is None
        )

    def _gemini_generation_alias(self) -> str | None:
        """Return the deterministic custom alias for one strict request."""

        if self.gemini_generation_config is None:
            return None
        material = json.dumps(
            {
                "model": self.model,
                "generateContentConfig": self.gemini_generation_config,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return f"{LEGACY_CACHE_NAMESPACE}_{_sha256_text(material)[:16]}"

    def _gemini_model_argument(self) -> str | None:
        """Use the strict alias only when settings are explicitly requested."""

        return self._gemini_generation_alias() or self.model

    def _gemini_generation_controls_receipt(self) -> dict[str, Any]:
        return _gemini_generation_control_receipt(
            model=self.model,
            generation_config=self.gemini_generation_config,
            model_alias=self._gemini_generation_alias(),
        )

    @staticmethod
    def _normalize_sandbox_command(
        value: Sequence[str] | str | None,
    ) -> tuple[str, ...] | None:
        if value is None:
            return None
        if isinstance(value, str):
            command = (value,)
        else:
            command = tuple(str(part) for part in value)
        if not command or any(not part for part in command):
            raise ValueError("sandbox_command must contain a non-empty command")
        return command

    @staticmethod
    def _normalize_sandbox_digest_map(
        value: str | Mapping[str, str] | None,
    ) -> dict[str, str]:
        if value is None:
            return {}
        if isinstance(value, Mapping):
            return {
                str(path): _normalize_sha256(
                    digest, field_name="sandbox_command_sha256"
                )
                for path, digest in value.items()
            }
        return {"__default__": _normalize_sha256(value, field_name="sandbox_command_sha256")}

    @staticmethod
    def _normalize_credential_env(
        value: Mapping[str, str] | Sequence[str] | None,
    ) -> dict[str, str]:
        if value is None:
            return {}
        if isinstance(value, Mapping):
            pairs = ((str(child), str(parent)) for child, parent in value.items())
        else:
            if isinstance(value, str):
                raise ValueError("credential_env must be a mapping or sequence of names")
            pairs = ((str(name), str(name)) for name in value)
        normalized = dict(pairs)
        for child, parent in normalized.items():
            if not child or not parent:
                raise ValueError("credential_env names must be non-empty")
            if child in _ISOLATION_CONTROL_ENV:
                raise ValueError(
                    f"credential_env cannot override isolated process variable {child!r}"
                )
        return normalized

    def prompt_for(self, instance: Instance) -> str:
        """Return the exact task-aware prompt sent to the local CLI."""

        if self._uses_legacy_v1_prompt():
            return inventory_json_prompt(
                instance=instance,
                json_schema=self.json_schema,
                prompt_version=self.prompt_version,
            )
        context = optimization_context(self.task, instance, self._optimizer_config)
        return task_json_prompt(
            task=self.task,
            instance=instance,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
            # The CLI sends only the prompt, so the layout keeps the raw schema.
            decoder_schema=False,
        )

    def prompt_template(self) -> str:
        """Return the task prompt with fixed document placeholders."""

        if self._uses_legacy_v1_prompt():
            return inventory_json_prompt_template(
                json_schema=self.json_schema,
                prompt_version=self.prompt_version,
            )
        context = optimization_context(self.task, None, self._optimizer_config)
        return task_json_prompt_template(
            task=self.task,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
            prompt_mode=self.prompt_mode,
            context=context,
            optimizer_config=self._optimizer_config,
            # The CLI sends only the prompt, so the layout keeps the raw schema.
            decoder_schema=False,
        )

    def _executable(self) -> str:
        return self.cli_path or self.provider

    @staticmethod
    def _first_metadata_value(
        metadata: Mapping[str, Any],
        names: Sequence[str],
    ) -> Any | None:
        for name in names:
            if name in metadata and metadata[name] is not None:
                return metadata[name]
        return None

    def _trace_context(self, instance: Instance) -> dict[str, Any]:
        """Resolve optional task/run fields without inventing unavailable data."""

        metadata = instance.optimization_metadata
        context = dict(self.run_context)
        context.setdefault("task_id", self.task)
        context.setdefault("arm_id", self.extractor_id)
        context.setdefault("split", instance.split)
        context.setdefault(
            "origin_or_seed",
            self._first_metadata_value(
                metadata,
                ("origin_or_seed", "origin", "seed", "origin_id"),
            ),
        )
        context.setdefault(
            "item_id",
            self._first_metadata_value(metadata, ("item_id", "sku_id", "asset_id", "cve_id")),
        )
        context.setdefault(
            "decision_event_key",
            self._first_metadata_value(
                metadata,
                ("decision_event_key", "event_key", "decision_id"),
            ),
        )
        context.setdefault("dataset_id", metadata.get("dataset_id"))
        context.setdefault("registry_task", metadata.get("registry_task"))
        return context

    @staticmethod
    def _executable_file_identity(requested: str) -> dict[str, Any]:
        """Return a stable executable identity without invoking it for --version."""

        path = (
            Path(requested).expanduser()
            if "/" in requested
            else Path(shutil.which(requested) or requested)
        )
        try:
            resolved = str(path.resolve(strict=True))
        except OSError:
            resolved = None
        resolved_path = None if resolved is None else Path(resolved)
        digest = None if resolved_path is None else _sha256_file(resolved_path)
        return {
            "requested": requested,
            "realpath": resolved,
            "sha256": digest,
            # Running a version command can load credentials or perform other
            # provider-specific work, so an unknown version is explicit.
            "version": None,
            "identity_method": "realpath+sha256" if digest else "requested",
        }

    def _credential_file_identity(self) -> dict[str, Any]:
        return {
            target: {
                "sha256": _sha256_file(Path(source).expanduser()),
            }
            for target, source in sorted(self.credential_files.items())
        }

    def _request_identity(self, instance: Instance, prompt: str) -> dict[str, Any]:
        """Return every declared input affecting one CLI request."""

        input_material = prompt if self.stdin_mode == "stdin" else ""
        context = self._trace_context(instance)
        decision_context = optimization_context(
            self.task, instance, self._optimizer_config
        )
        # Both modes carry the same allowlisted anchor inputs.
        decision_context_sha256 = optimization_context_hash(decision_context)
        executable_identity = self._executable_file_identity(self._executable())
        sandbox_identity = (
            None
            if self.sandbox_command is None
            else {
                "argv": list(self.sandbox_command),
                "executables": [
                    self._executable_file_identity(token)
                    for token in self.sandbox_command
                    if token == self.sandbox_command[0] or "/" in token
                ],
                "allowlist": _redact_trace_value(dict(self.sandbox_allowlist)),
                "allowlisted_argv": (
                    None
                    if self.sandbox_allowlist_argv is None
                    else _redact_trace_value(list(self.sandbox_allowlist_argv))
                ),
            }
        )
        credential_env_identity = {
            child: {
                "source_name": parent,
                "sha256": (
                    None
                    if os.environ.get(parent) is None
                    else _sha256_text(os.environ[parent])
                ),
            }
            for child, parent in sorted(self.credential_env.items())
        }
        return {
            "identity_version": 1,
            "kind": "cli_json",
            "task": self.task,
            "schema_version": self.schema_version,
            "schema_sha256": _sha256_text(
                json.dumps(self.json_schema, sort_keys=True, separators=(",", ":"))
            ),
            "prompt_version": self.prompt_version,
            "prompt_mode": self.prompt_mode,
            "optimization_context_hash": decision_context_sha256,
            "prompt_sha256": _sha256_text(prompt),
            "prompt_template_sha256": _sha256_text(self.prompt_template()),
            "provider": self.provider,
            "model": self.model,
            "decoding": {
                "reasoning_effort": self.reasoning_effort,
                "max_output_tokens": self.max_output_tokens,
            },
            "gemini_generation_controls": (
                self._gemini_generation_controls_receipt()
                if self.provider == "gemini"
                else None
            ),
            "repeat_index": self.repeat_index,
            "instance_id": instance.instance_id,
            "split": instance.split,
            "origin_or_seed": context.get("origin_or_seed"),
            "context": {
                name: context.get(name)
                for name in (
                    "task_id",
                    "registry_task",
                    "dataset_id",
                    "phase",
                    "arm_id",
                    "source_manifest_sha256",
                    "config_sha256",
                )
            },
            "input_sha256": _sha256_text(input_material),
            "input_bytes": len(input_material.encode("utf-8")),
            "supplied_input_sha256": _sha256_text(prompt),
            "argv_prompt_sha256": (
                _sha256_text(prompt) if self.stdin_mode == "argv" else None
            ),
            "document_ids": [document.doc_id for document in instance.text_docs],
            "transport": {
                "stdin_mode": self.stdin_mode,
                "isolate": self.isolate,
                "timeout_seconds": self.timeout_seconds,
                "sandbox_command": (
                    None
                    if self.sandbox_command is None
                    else _redact_trace_value(list(self.sandbox_command))
                ),
            },
            "codex_feature_policy": (
                None
                if self.codex_feature_policy is None
                else _redact_trace_value(dict(self.codex_feature_policy))
            ),
            "executable": executable_identity,
            "sandbox": sandbox_identity,
            "credential_env": credential_env_identity,
            "credential_files": self._credential_file_identity(),
        }

    @staticmethod
    def _request_identity_hash(identity: Mapping[str, Any]) -> str:
        return _sha256_text(
            json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        )

    def _sandbox_argv(self, root: Path | None) -> list[str]:
        if self.sandbox_command is None:
            return []
        replacements = {
            "{root}": "" if root is None else str(root),
            "{cwd}": "" if root is None else str(root),
            "{home}": "" if root is None else str(root / "home"),
            "{tmp}": "" if root is None else str(root / "tmp"),
        }
        return [
            next(
                (
                    replacement
                    for placeholder, replacement in replacements.items()
                    if token == placeholder
                ),
                token,
            )
            for token in self.sandbox_command
        ]

    @staticmethod
    def _sandbox_path_tokens(command: Sequence[str]) -> list[str]:
        """Return file-like launcher argv tokens whose contents can be pinned."""

        tokens: list[str] = []
        for token in command:
            if token in {"{root}", "{cwd}", "{home}", "{tmp}"}:
                continue
            if "/" in token:
                tokens.append(token)
        return tokens

    @staticmethod
    def _sandbox_resolved_identity(token: str) -> dict[str, Any]:
        """Resolve one launcher token without running it or consulting a CLI."""

        path = Path(token).expanduser() if "/" in token else Path(shutil.which(token) or token)
        is_symlink = path.is_symlink()
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            resolved = None
        return {
            "requested": token,
            "realpath": None if resolved is None else str(resolved),
            "sha256": None if resolved is None else _sha256_file(resolved),
            "is_symlink": is_symlink,
        }

    def _sandbox_identity(self) -> dict[str, Any]:
        """Describe the configured launcher and its current file digests."""

        command = list(self.sandbox_command or ())
        identities = [
            self._sandbox_resolved_identity(token)
            for token in self._sandbox_path_tokens(command)
        ]
        return {
            "argv": _redact_trace_value(command) if command else None,
            "allowlist": _redact_trace_value(dict(self.sandbox_allowlist)),
            "expected_argv": (
                None
                if self.sandbox_allowlist_argv is None
                else _redact_trace_value(list(self.sandbox_allowlist_argv))
            ),
            "tokens": identities,
            "verified": False,
        }

    def _verify_sandbox_command(self) -> dict[str, Any]:
        """Fail closed unless every launcher file is explicitly digest pinned.

        Verification happens immediately before creating an attempt directory
        and before invoking either ``subprocess.run`` or an injected runner.
        This is deliberately independent of the child's stdout: a wrapper
        cannot forge a successful response or a sandbox receipt by returning
        provider-looking JSON.
        """

        if not self.sandbox_command:
            raise SandboxConfigurationError(
                "isolate=True requires an explicit sandbox_command"
            )
        if not self.sandbox_allowlist and not self.sandbox_command_sha256:
            raise SandboxConfigurationError(
                "isolate=True requires an explicit allowlisted sandbox command "
                "identity and SHA-256 digest"
            )
        command = list(self.sandbox_command)
        if self.sandbox_allowlist_argv is not None:
            expected = list(self.sandbox_allowlist_argv)
            if len(expected) != len(command) or any(
                configured != actual and configured not in {"{root}", "{cwd}", "{home}", "{tmp}"}
                for configured, actual in zip(expected, command)
            ):
                raise SandboxConfigurationError(
                    "sandbox_command does not match its explicit allowlisted argv"
                )
        path_tokens = self._sandbox_path_tokens(command)
        if not path_tokens:
            raise SandboxConfigurationError(
                "sandbox_command must use an absolute, digest-pinned launcher path"
            )
        identities = [self._sandbox_resolved_identity(token) for token in path_tokens]
        if (
            identities[0]["realpath"] is None
            or identities[0]["sha256"] is None
            or identities[0]["is_symlink"]
        ):
            raise SandboxConfigurationError(
                "sandbox launcher executable is missing or is not a regular file"
            )
        # A bare command name is resolved through the ambient PATH and is not
        # an explicit identity.  Requiring an absolute configured token keeps
        # PATH changes from replacing a trusted launcher between trace and run.
        if "/" not in command[0]:
            raise SandboxConfigurationError(
                "sandbox_command must name its launcher with an absolute path"
            )
        expected_default = self.sandbox_command_sha256.get("__default__")
        for identity in identities:
            requested = str(identity["requested"])
            realpath = str(identity["realpath"])
            observed = str(identity["sha256"])
            if identity["is_symlink"]:
                raise SandboxConfigurationError(
                    f"sandbox launcher token {requested!r} must not be a symlink"
                )
            expected = self.sandbox_allowlist.get(requested)
            if expected is None:
                expected = self.sandbox_allowlist.get(realpath)
            if expected is None and expected_default is not None:
                # The shorthand applies to a one-file launcher only.  It must
                # not accidentally bless an interpreter-plus-script wrapper.
                if len(identities) != 1:
                    raise SandboxConfigurationError(
                        "sandbox_command_sha256 shorthand cannot pin a multi-file launcher"
                    )
                expected = expected_default
            if expected is None:
                raise SandboxConfigurationError(
                    f"sandbox launcher token {requested!r} has no allowlisted digest"
                )
            expected_path = next(
                (
                    path
                    for path in self.sandbox_allowlist
                    if path not in {"__default__", "argv"}
                    and (
                        path == requested
                        or path == realpath
                        or Path(path).expanduser().resolve(strict=False).as_posix() == realpath
                    )
                ),
                None,
            )
            if expected_path is not None and expected_path not in {requested, realpath}:
                # Keep a path pin explicit when an alias resolves to another
                # location.  The digest alone cannot establish that the
                # intended launcher was selected.
                raise SandboxConfigurationError(
                    f"sandbox launcher identity changed for {requested!r}"
                )
            if observed != expected:
                raise SandboxConfigurationError(
                    f"sandbox launcher SHA-256 mismatch for {requested!r}"
                )
        result = self._sandbox_identity()
        result["verified"] = True
        return result

    def _verify_codex_feature_policy(self) -> None:
        """Require an explicit, verified no-tool Codex feature declaration.

        The installed Codex build has historically reported ``unified_exec``
        as enabled even when a feature override asks for it to be false.  A
        generic ``--disable`` list is therefore not evidence that an isolated
        request is tool-free.  Isolated Codex use remains unavailable unless a
        checked-in/runtime-bound policy explicitly records all four required
        surfaces as disabled.  The outer OS launcher is still mandatory and
        is verified independently by :meth:`_verify_sandbox_command`.
        """

        policy = self.codex_feature_policy
        if policy is None:
            raise SandboxConfigurationError(
                "Codex isolated mode requires a verified codex_feature_policy "
                "for unified_exec, tools, search, and memory"
            )
        if policy.get("verified") is False or policy.get("enforced") is False:
            raise SandboxConfigurationError(
                "Codex feature policy explicitly does not prove enforcement"
            )
        normalized: dict[str, Any] = {}
        for raw_name, state in policy.items():
            name = _CODEX_DISABLED_FEATURE_ALIASES.get(str(raw_name), str(raw_name))
            normalized[name] = state
        missing = [
            name
            for name in _CODEX_REQUIRED_DISABLED_FEATURES
            if name not in normalized
        ]
        if missing:
            raise SandboxConfigurationError(
                "Codex feature policy must explicitly disable: " + ", ".join(missing)
            )
        enabled = [
            name
            for name in _CODEX_REQUIRED_DISABLED_FEATURES
            if normalized[name] not in (False, 0, "disabled", "verified_disabled")
        ]
        if enabled:
            raise SandboxConfigurationError(
                "Codex feature policy leaves enabled: " + ", ".join(enabled)
            )

    def _command(
        self,
        prompt: str,
        *,
        root: Path | None = None,
        record_responses_path: Path | None = None,
    ) -> list[str]:
        """Build a list argv with no shell interpolation."""

        executable = self._executable()
        if not self.isolate:
            if self.provider == "claude":
                command = [executable, "-p", prompt]
                if self.model is not None:
                    command.extend(["--model", self.model])
                return command
            if self.provider == "codex":
                command = [executable, "exec"]
                if self.model is not None:
                    command.extend(["--model", self.model])
                command.extend(["--sandbox", "read-only", "--skip-git-repo-check"])
                if self.reasoning_effort is not None:
                    command.extend(["--config", f"model_reasoning_effort={self.reasoning_effort}"])
                command.append(prompt)
                return command
            command = [executable, "-p", prompt]
            if self.model is not None:
                command.extend(["--model", self.model])
            return command

        if self.provider == "claude":
            # ``-p`` is print/noninteractive mode.  Empty tools and disabled
            # session persistence keep the command from using tools or writing
            # conversational memory; the clean HOME/config dirs enforce the
            # same boundary for settings that are not expressible as flags.
            command = [
                executable,
                "-p",
                "--output-format",
                "json",
                "--no-session-persistence",
                "--safe-mode",
                "--bare",
                "--disable-slash-commands",
                "--permission-prompts",
                "none",
                "--tools",
                "",
            ]
            if self.model is not None:
                command.extend(["--model", self.model])
        elif self.provider == "codex":
            command = [
                executable,
                "exec",
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--ephemeral",
                "--ignore-user-config",
                "--ignore-rules",
                "--color",
                "never",
            ]
            if self.model is not None:
                command.extend(["--model", self.model])
            if self.reasoning_effort is not None:
                command.extend(["--config", f"model_reasoning_effort={self.reasoning_effort}"])
            # These switches close the provider's optional tool, app, memory,
            # hook, plugin, skill, and MCP surfaces for an isolated request.
            # The OS-level launcher remains the authoritative filesystem,
            # process, and network boundary; unified_exec is deliberately not
            # treated as disabled because this Codex build keeps that feature
            # enabled even when its feature override is false.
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
                # These four names are part of the isolated-request contract.
                # The feature policy gate above refuses to run when the
                # installed CLI cannot prove that the switches are effective.
                "unified_exec",
                "tools",
                "search",
                "memory",
            ):
                command.extend(["--disable", feature])
        else:
            command = [
                executable,
                "--approval-mode",
                "plan",
                "--output-format",
                "json",
                "-e",
                "none",
            ]
            if self.sandbox_command is None:
                command.insert(1, "--sandbox")
            model_argument = self._gemini_model_argument()
            if model_argument is not None:
                command.extend(["--model", model_argument])
            if root is not None:
                command.extend(["--policy", str(root / "gemini-deny-all.toml")])
            if record_responses_path is not None:
                command.extend(["--record-responses", str(record_responses_path)])

        if self.stdin_mode == "argv":
            command.append(prompt)
        return [*self._sandbox_argv(root), *command]

    def _new_isolation(self, attempt_id: str) -> tuple[Path, dict[str, str]]:
        """Create clean working, home, and configuration roots with a reduced child environment."""

        # Verify the outer launcher before creating any child-visible files and
        # before calling an injected runner.  The runner is only a transport
        # seam for deterministic tests; it is never an isolation exemption.
        self._verify_sandbox_command()
        if self.provider == "codex":
            self._verify_codex_feature_policy()
        for child_name, parent_name in self.credential_env.items():
            if parent_name not in os.environ:
                raise CredentialHandoffError(
                    f"Credential environment source {parent_name!r} is not set"
                )
        for target_name, source_name in self.credential_files.items():
            target = Path(target_name)
            source = Path(source_name).expanduser()
            if target.is_absolute() or ".." in target.parts or not target.parts:
                raise CredentialHandoffError(
                    "credential_files targets must be relative paths inside the "
                    "isolated provider config directory"
                )
            if source.is_symlink() or not source.is_file():
                raise CredentialHandoffError(
                    f"Credential config source {source} must be an existing regular file"
                )
        base = self.isolation_root
        if base is None:
            base = Path(tempfile.gettempdir()) / "textpredopt_cli"
        base.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix=f"{self.extractor_id}-{attempt_id}-", dir=base))
        home = root / "home"
        tmp = root / "tmp"
        xdg_config = root / "xdg-config"
        xdg_cache = root / "xdg-cache"
        xdg_data = root / "xdg-data"
        xdg_state = root / "xdg-state"
        provider_config = root / self.provider
        claude_config = root / "claude-config"
        codex_config = root / "codex-config"
        gemini_config = root / "gemini-config"
        for directory in (
            home,
            tmp,
            xdg_config,
            xdg_cache,
            xdg_data,
            xdg_state,
            provider_config,
            claude_config,
            codex_config,
            gemini_config,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        if self.provider == "gemini":
            _write_gemini_isolation_controls(
                root,
                gemini_config,
                model=self.model,
                generation_config=self.gemini_generation_config,
                model_alias=self._gemini_generation_alias(),
            )

        # PATH is needed to find a normal installed CLI; all other inherited
        # values are dropped unless they are locale/process-display basics.
        env: dict[str, str] = {}
        for key in ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM"):
            if key in os.environ:
                env[key] = os.environ[key]
        env.setdefault("PATH", os.defpath)
        env.setdefault("LANG", "C.UTF-8")
        env.update(
            {
                "HOME": str(home),
                "USER": "codex-cli",
                "LOGNAME": "codex-cli",
                "PWD": str(root),
                "TMPDIR": str(tmp),
                "XDG_CONFIG_HOME": str(xdg_config),
                "XDG_CACHE_HOME": str(xdg_cache),
                "XDG_DATA_HOME": str(xdg_data),
                "XDG_STATE_HOME": str(xdg_state),
                "CLAUDE_CONFIG_DIR": str(claude_config),
                "CODEX_HOME": str(codex_config),
                "GEMINI_CLI_HOME": str(gemini_config),
                "PYTHONNOUSERSITE": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_TERMINAL_PROMPT": "0",
                "CI": "1",
                "NO_COLOR": "1",
                "TEXTPREDOPT_CLI_ISOLATED": "1",
                "TEXTPREDOPT_CLI_ATTEMPT_DIR": str(root),
            }
        )
        if self.provider == "claude" and self.max_output_tokens is not None:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(self.max_output_tokens)
        for child_name, parent_name in self.credential_env.items():
            if parent_name not in os.environ:
                raise CredentialHandoffError(
                    f"Credential environment source {parent_name!r} is not set"
                )
            env[child_name] = os.environ[parent_name]

        provider_config_roots = {
            "claude": claude_config,
            "codex": codex_config,
            "gemini": gemini_config,
        }
        config_root = provider_config_roots[self.provider]
        for target_name, source_name in self.credential_files.items():
            target = Path(target_name)
            source = Path(source_name).expanduser()
            if target.is_absolute() or ".." in target.parts or not target.parts:
                raise CredentialHandoffError(
                    "credential_files targets must be relative paths inside the "
                    "isolated provider config directory"
                )
            if source.is_symlink() or not source.is_file():
                raise CredentialHandoffError(
                    f"Credential config source {source} must be an existing regular file"
                )
            destination = config_root / target
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                with source.open("rb") as source_stream, destination.open("wb") as dest_stream:
                    shutil.copyfileobj(source_stream, dest_stream)
                os.chmod(destination, 0o600)
            except OSError as exc:
                self._cleanup_isolation(root)
                raise CredentialHandoffError(
                    f"Could not stage credential config {target_name!r}: "
                    f"{type(exc).__name__}"
                ) from exc
        return root, env

    @staticmethod
    def _cleanup_isolation(root: Path) -> None:
        """Remove config, home, and child-created files while retaining trace refs."""

        for child in root.iterdir():
            if child.name in {"stdout.txt", "stderr.txt", "prompt.txt", "input.txt"}:
                continue
            try:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
            except OSError:
                # Cleanup is best effort after the child has exited.  The
                # trace records the attempt and does not claim full erasure
                # when the host filesystem refuses removal.
                continue

    def _redact_runtime_text(self, value: Any) -> str:
        """Redact structured secrets and explicitly handed-off env values."""

        text = _redact_sensitive_text(value)
        # A child can print a credential under a neutral alias, without an
        # ``api_key=`` or ``Bearer`` label.  Replace the exact values that this
        # extractor explicitly handed over before retaining any output.
        secret_values = {
            os.environ.get(parent)
            for parent in self.credential_env.values()
            if os.environ.get(parent)
        }
        for secret in sorted(secret_values, key=len, reverse=True):
            text = text.replace(secret, "<redacted>")
        return text

    @staticmethod
    def _timeout_output(exc: subprocess.TimeoutExpired, field: str) -> str:
        value = getattr(exc, field, "")
        return _as_text(value)

    def _preserve_gemini_recording(
        self,
        source: Path | None,
        attempt_id: str,
    ) -> dict[str, Any]:
        """Copy Gemini's raw provider recording before attempt cleanup.

        The child writes inside the isolated root so an external launcher only
        needs to expose the dedicated attempt output directory.  The durable
        copy is redacted with the same rules as stdout/stderr before its hash
        is recorded.
        """

        reference: dict[str, Any] = {
            "path": None,
            "exists": False,
            "sha256": None,
            "bytes": None,
        }
        if source is None:
            return reference
        target = self.run_record_dir / (
            f"{self.extractor_id}.{attempt_id}.gemini-provider.jsonl"
        )
        reference["path"] = str(target)
        try:
            if source.is_symlink() or not source.is_file():
                return reference
            raw = source.read_text(encoding="utf-8")
            redacted = self._redact_runtime_text(raw)
            self.run_record_dir.mkdir(parents=True, exist_ok=True)
            target.write_text(redacted, encoding="utf-8")
            reference.update(
                {
                    "exists": True,
                    "sha256": _sha256_text(redacted),
                    "bytes": len(redacted.encode("utf-8")),
                }
            )
        except (OSError, UnicodeError):
            # The trace must say that the provider reference is unavailable;
            # it must never substitute stdout or a synthetic usage record.
            return reference
        return reference

    def _run_once(self, prompt: str, retry_count: int) -> dict[str, Any]:
        attempt_id = uuid.uuid4().hex
        root: Path | None = None
        provider_recording_path: Path | None = None
        provider_recording_ref: dict[str, Any] = {
            "path": None,
            "exists": False,
            "sha256": None,
            "bytes": None,
        }
        env: dict[str, str] = {}
        input_text = prompt if self.stdin_mode == "stdin" else ""
        started_monotonic = time.monotonic()
        started_utc = datetime.now(UTC).isoformat()
        stdout = ""
        stderr = ""
        returncode: int | None = None
        error: str | None = None
        command: list[str] = []
        sandbox_identity: dict[str, Any] | None = None
        prompt_path: str | None = None
        input_path: str | None = None
        kwargs: dict[str, Any] = {
            "input": input_text,
            "text": True,
            "capture_output": True,
            "timeout": self.timeout_seconds,
            "check": False,
        }
        try:
            if self.isolate:
                root, env = self._new_isolation(attempt_id)
                sandbox_identity = self._sandbox_identity()
                sandbox_identity["verified"] = True
            if self.provider == "gemini" and root is not None:
                provider_recording_path = root / "gemini-provider-responses.jsonl"
            command = self._command(
                prompt,
                root=root,
                record_responses_path=provider_recording_path,
            )
            if root is not None:
                prompt_file = root / "prompt.txt"
                input_file = root / "input.txt"
                prompt_file.write_text(prompt, encoding="utf-8")
                input_file.write_text(input_text, encoding="utf-8")
                prompt_path = str(prompt_file)
                input_path = str(input_file)
                kwargs.update({"cwd": str(root), "env": env})
            completed = self.runner(command, **kwargs)
            stdout = _as_text(getattr(completed, "stdout", ""))
            stderr = _as_text(getattr(completed, "stderr", ""))
            returncode = getattr(completed, "returncode", None)
            # ``subprocess.CompletedProcess.returncode`` is an integer for a
            # completed process.  A missing or boolean value is an incomplete
            # runner result, and must not be treated as a successful transport
            # merely because stdout happens to contain valid JSON.
            if type(returncode) is not int or returncode != 0:
                error = f"CLI exited with status {returncode}"
                if stderr.strip():
                    error = f"{error}: {stderr.strip()}"
        except SandboxConfigurationError as exc:
            error = str(exc)
            stderr = str(exc)
        except CredentialHandoffError as exc:
            error = str(exc)
            stderr = str(exc)
        except FileNotFoundError as exc:
            error = f"The {self.provider!r} CLI was not found on PATH"
            stderr = str(exc)
        except subprocess.TimeoutExpired as exc:
            stdout = self._timeout_output(exc, "stdout")
            stderr = self._timeout_output(exc, "stderr")
            error = "CLI call timed out"
        except OSError as exc:
            error = f"CLI invocation failed: {type(exc).__name__}: {exc}"
            stderr = str(exc)
        except Exception as exc:  # noqa: BLE001 - trace unexpected runner failures.
            error = f"CLI invocation failed: {type(exc).__name__}: {exc}"
            stderr = str(exc)
        finished_utc = datetime.now(UTC).isoformat()
        elapsed_seconds = time.monotonic() - started_monotonic
        if root is not None:
            try:
                (root / "stdout.txt").write_text(
                    self._redact_runtime_text(stdout), encoding="utf-8"
                )
                (root / "stderr.txt").write_text(
                    self._redact_runtime_text(stderr), encoding="utf-8"
                )
            finally:
                if self.provider == "gemini":
                    provider_recording_ref = self._preserve_gemini_recording(
                        provider_recording_path,
                        attempt_id,
                    )
                self._cleanup_isolation(root)
        return {
            "attempt_id": attempt_id,
            "retry_count": retry_count,
            "argv": command,
            "cwd": None if root is None else str(root),
            "env": env,
            "input": input_text,
            "prompt_path": prompt_path,
            "input_path": input_path,
            "stdout": stdout,
            "stderr": stderr,
            "returncode": returncode,
            "error": error,
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "elapsed_seconds": elapsed_seconds,
            "raw_provider_response_ref": provider_recording_ref,
            "sandbox_identity": sandbox_identity,
        }

    def _parse_detailed(self, raw_output: str) -> tuple[dict[str, Any], bool, str | None]:
        errors: list[str] = []
        if self.provider == "gemini" and self.isolate:
            metadata = _gemini_output_metadata(
                raw_output,
                expected_model=self.model,
            )
            if metadata["strict_error"]:
                return task_json_template(self.task), False, metadata["strict_error"]
            response_text = metadata.get("response_text")
            if not response_text:
                return (
                    task_json_template(self.task),
                    False,
                    "Gemini response/assistant text is missing",
                )
            candidates = _json_candidates(response_text)
        elif self.provider == "claude" and self.isolate:
            metadata = _claude_output_metadata(
                raw_output,
                expected_model=self.model,
            )
            if metadata["strict_error"]:
                return task_json_template(self.task), False, metadata["strict_error"]
            response_text = metadata.get("response_text")
            if not response_text:
                return (
                    task_json_template(self.task),
                    False,
                    "Claude terminal response text is missing",
                )
            candidates = _json_candidates(response_text)
        elif self.provider == "codex" and self.isolate:
            metadata = _codex_output_metadata(
                raw_output,
                expected_model=self.model,
            )
            if metadata["strict_error"]:
                return task_json_template(self.task), False, metadata["strict_error"]
            response_text = metadata.get("response_text")
            if not response_text:
                return (
                    task_json_template(self.task),
                    False,
                    "Codex terminal response text is missing",
                )
            candidates = _json_candidates(response_text)
        else:
            candidates = _json_candidates(raw_output)
        for candidate in candidates:
            if not isinstance(candidate, Mapping):
                continue
            try:
                ensure_finite_json(candidate)
                return validate_task_json_payload(self.task, candidate), True, None
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                errors.append(str(exc))
        if not _balanced_json_objects(raw_output):
            return task_json_template(self.task), False, "No balanced JSON object found"
        detail = errors[-1] if errors else "No task JSON object found"
        return task_json_template(self.task), False, detail

    def _parse(self, raw_output: str) -> tuple[dict[str, Any], bool]:
        """Parse one response, retaining the original private two-tuple API."""

        features, parse_ok, _ = self._parse_detailed(raw_output)
        return features, parse_ok

    def _resolved_model_from_output(self, output: str) -> str | None:
        """Extract a backend-resolved model name when a CLI reports one."""

        if self.provider == "gemini":
            models = _gemini_output_metadata(output).get("resolved_models", [])
            return models[0] if len(models) == 1 else None

        candidate_keys = {
            "resolved_model",
            "resolvedmodel",
            "actual_backend_model",
            "model_id",
            "model_identifier",
        }

        def find(value: Any) -> str | None:
            if isinstance(value, Mapping):
                for key, nested in value.items():
                    if str(key).lower() in candidate_keys and isinstance(nested, str):
                        return nested
                for nested in value.values():
                    found = find(nested)
                    if found is not None:
                        return found
            elif isinstance(value, list):
                for nested in value:
                    found = find(nested)
                    if found is not None:
                        return found
            return None

        for value in _json_candidates(output):
            resolved = find(value)
            if resolved:
                return resolved
        return None

    @staticmethod
    def _failure_class(error: str | None, parse_error: str | None) -> str | None:
        detail = str(error or parse_error or "").lower()
        if not detail:
            return None
        if parse_error and not error:
            return "parse"
        if "sandbox" in detail:
            return "sandbox_configuration"
        if "credential" in detail:
            return "credential_handoff"
        if "timed out" in detail or "timeout" in detail:
            return "timeout"
        if "not found" in detail:
            return "cli_not_found"
        if "exited with status" in detail:
            return "cli_exit"
        if "cache" in detail:
            return "cache"
        if "invocation failed" in detail:
            return "cli_invocation"
        return "unknown"

    def _write_run_record(
        self,
        *,
        instance: Instance,
        cache_key: str,
        request_identity: Mapping[str, Any],
        prompt: str,
        attempt: Mapping[str, Any],
        parse_ok: bool,
        parse_error: str | None,
        cached: bool,
        retry_history: list[dict[str, Any]],
    ) -> None:
        self.run_record_dir.mkdir(parents=True, exist_ok=True)
        stdout = _as_text(attempt.get("stdout", ""))
        stderr = _as_text(attempt.get("stderr", ""))
        root_value = attempt.get("cwd")
        stdout_path = attempt.get("stdout_path")
        stderr_path = attempt.get("stderr_path")
        if root_value and stdout_path is None:
            stdout_path = str(Path(str(root_value)) / "stdout.txt")
        if root_value and stderr_path is None:
            stderr_path = str(Path(str(root_value)) / "stderr.txt")
        prompt_path = attempt.get("prompt_path")
        input_path = attempt.get("input_path")
        input_text = _as_text(attempt.get("input", ""))
        # ``prompt_sha256`` identifies the logical request; ``input_sha256``
        # identifies the actual bytes supplied on stdin.  In legacy argv mode
        # stdin is intentionally empty, so the two hashes are allowed to
        # differ.
        input_material = input_text
        env = attempt.get("env") if isinstance(attempt.get("env"), Mapping) else {}
        env_text = {
            # A credential may intentionally be handed to the child under a
            # neutral alias (for example ``FOO``).  The alias is still a
            # secret-bearing field, so redact by configured handoff as well
            # as by conventional environment-name heuristics.
            str(key): (
                "<redacted>"
                if str(key) in self.credential_env
                else _redact_env_value(str(key), value)
            )
            for key, value in env.items()
        }
        error = attempt.get("error")
        if parse_error and not error:
            error = f"parse failed: {parse_error}"
        error = None if error is None else self._redact_runtime_text(error)
        trace_stdout = self._redact_runtime_text(stdout)
        trace_stderr = self._redact_runtime_text(stderr)
        context = self._trace_context(instance)
        request_identity_sha256 = self._request_identity_hash(request_identity)
        failure_class = self._failure_class(
            str(attempt.get("error")) if attempt.get("error") else None,
            parse_error,
        )
        claude_metadata = (
            _claude_output_metadata(stdout, expected_model=self.model)
            if self.provider == "claude" and self.isolate
            else None
        )
        resolved_model = self._resolved_model_from_output(stdout)
        if claude_metadata is not None:
            claude_models = list(claude_metadata.get("resolved_models", []))
            if claude_models:
                resolved_model = claude_models[0]
        gemini_metadata = (
            _gemini_output_metadata(stdout, expected_model=self.model)
            if self.provider == "gemini"
            else None
        )
        provider_usage = (
            gemini_metadata.get("usage")
            if gemini_metadata is not None
            else _usage_from_output(stdout)
        )
        provider_stats = (
            gemini_metadata.get("stats") if gemini_metadata is not None else None
        )
        resolved_models = (
            list(gemini_metadata.get("resolved_models", []))
            if gemini_metadata is not None
            else ([resolved_model] if resolved_model is not None else [])
        )
        raw_provider_response_ref = attempt.get("raw_provider_response_ref")
        if not isinstance(raw_provider_response_ref, Mapping):
            raw_provider_response_ref = {
                "path": None,
                "exists": False,
                "sha256": None,
                "bytes": None,
            }
        status = "ok" if parse_ok else "failed"
        if cached and parse_ok:
            status = "cached"
        record = {
            "trace_version": 3,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "started_utc": attempt.get("started_utc"),
            "started_at": attempt.get("started_utc"),
            "finished_utc": attempt.get("finished_utc"),
            "elapsed_seconds": float(attempt.get("elapsed_seconds", 0.0)),
            "elapsed_wall_seconds": float(attempt.get("elapsed_seconds", 0.0)),
            "instance_id": instance.instance_id,
            "extractor_id": self.extractor_id,
            "task": self.task,
            "schema_version": self.schema_version,
            "provider": self.provider,
            "model": (
                None if self.model is None else _redact_sensitive_text(self.model)
            ),
            "prompt_version": self.prompt_version,
            "prompt_mode": self.prompt_mode,
            "optimization_context_hash": request_identity.get(
                "optimization_context_hash"
            ),
            "resolved_model": (
                None
                if resolved_model is None
                else _redact_sensitive_text(resolved_model)
            ),
            "resolved_models": [
                _redact_sensitive_text(model_name) for model_name in resolved_models
            ],
            "provider_requested_models": (
                []
                if gemini_metadata is None
                else [
                    _redact_sensitive_text(model_name)
                    for model_name in gemini_metadata.get("requested_models", [])
                ]
            ),
            "decoding": {
                "reasoning_effort": self.reasoning_effort,
                "max_output_tokens": self.max_output_tokens,
            },
            "gemini_generation_controls": (
                self._gemini_generation_controls_receipt()
                if self.provider == "gemini"
                else None
            ),
            "task_id": context.get("task_id"),
            "registry_task": context.get("registry_task"),
            "dataset_id": context.get("dataset_id"),
            "origin_or_seed": context.get("origin_or_seed"),
            "split": context.get("split"),
            "phase": context.get("phase"),
            "arm_id": context.get("arm_id"),
            "run_id": context.get("run_id"),
            "item_id": context.get("item_id"),
            "document_ids": [document.doc_id for document in instance.text_docs],
            "decision_event_key": context.get("decision_event_key"),
            "source_manifest_sha256": context.get("source_manifest_sha256"),
            "config_sha256": context.get("config_sha256"),
            "runtime_sha256": _sha256_file(Path(__file__).resolve()),
            "settings": {
                "model": (
                    None if self.model is None else _redact_sensitive_text(self.model)
                ),
                "prompt_version": self.prompt_version,
                "prompt_mode": self.prompt_mode,
                "optimization_context_hash": request_identity.get(
                    "optimization_context_hash"
                ),
                "reasoning_effort": self.reasoning_effort,
                "gemini_generation_controls": (
                    self._gemini_generation_controls_receipt()
                    if self.provider == "gemini"
                    else None
                ),
                "timeout_seconds": self.timeout_seconds,
                "max_retries": self.max_retries,
                "isolate": self.isolate,
                "stdin_mode": self.stdin_mode,
                "cli_path": _redact_sensitive_text(self._executable()),
                "sandbox_command": (
                    None
                    if self.sandbox_command is None
                    else _redact_trace_value(list(self.sandbox_command))
                ),
                "sandbox_identity": _redact_trace_value(
                    attempt.get("sandbox_identity")
                    if isinstance(attempt.get("sandbox_identity"), Mapping)
                    else request_identity.get("sandbox")
                ),
                "credential_env": sorted(self.credential_env),
                "credential_files": sorted(self.credential_files),
            },
            "argv": [
                self._redact_runtime_text(value)
                for value in attempt.get("argv", [])
            ],
            "cwd": root_value,
            "env": env_text,
            "env_key_names": sorted(env_text),
            "env_sha256": _sha256_mapping(env_text) if env_text else None,
            "prompt_sha256": _sha256_text(prompt),
            "prompt_reference": {
                "path": prompt_path,
                "sha256": _sha256_text(prompt),
                "bytes": len(prompt.encode("utf-8")),
            },
            "json_schema_sha256": _sha256_text(
                json.dumps(self.json_schema, sort_keys=True, separators=(",", ":"))
            ),
            "input_sha256": _sha256_text(input_material),
            "input_bytes": len(input_material.encode("utf-8")),
            "input_reference": {
                "path": input_path,
                "sha256": _sha256_text(input_material),
                "bytes": len(input_material.encode("utf-8")),
            },
            "stdout_sha256": _sha256_text(stdout),
            "stderr_sha256": _sha256_text(stderr),
            # ``raw_output`` is retained for compatibility with the original
            # flat trace; the explicit fields make stdout/stderr unambiguous.
            "request_identity": _redact_trace_value(dict(request_identity)),
            "request_identity_sha256": request_identity_sha256,
            "raw_output": trace_stdout,
            "raw_stdout": trace_stdout,
            "raw_stderr": trace_stderr,
            "stdout": trace_stdout,
            "stderr": trace_stderr,
            "stdout_path": stdout_path,
            "stderr_path": stderr_path,
            "returncode": attempt.get("returncode"),
            "usage": _redact_trace_value(provider_usage),
            "provider_stats": _redact_trace_value(provider_stats),
            "provider_usage": _redact_trace_value(provider_usage),
            "provider_usage_status": (
                gemini_metadata.get("usage_status")
                if gemini_metadata is not None
                else ("reported" if provider_usage is not None else "unknown")
            ),
            "provider_latency_ms": (
                None
                if gemini_metadata is None
                else gemini_metadata.get("provider_latency_ms")
            ),
            "provider_latency_by_model": (
                None
                if gemini_metadata is None
                else _redact_trace_value(
                    gemini_metadata.get("provider_latency_by_model")
                )
            ),
            "provider_latency_status": (
                "unknown"
                if gemini_metadata is None
                else gemini_metadata.get("provider_latency_status")
            ),
            "provider_duration_ms": (
                None
                if gemini_metadata is None
                else gemini_metadata.get("provider_duration_ms")
            ),
            "provider_duration_status": (
                "unknown"
                if gemini_metadata is None
                else gemini_metadata.get("provider_duration_status")
            ),
            "provider_requests_by_model": (
                None
                if gemini_metadata is None
                else _redact_trace_value(
                    gemini_metadata.get("provider_requests_by_model")
                )
            ),
            "provider_request_count": (
                None
                if gemini_metadata is None
                else gemini_metadata.get("provider_request_count")
            ),
            "provider_request_count_status": (
                "unknown"
                if gemini_metadata is None
                else gemini_metadata.get("provider_request_count_status")
            ),
            "gemini_tool_events": (
                []
                if gemini_metadata is None
                else _redact_trace_value(gemini_metadata.get("tool_events", []))
            ),
            "raw_provider_response_ref": _redact_trace_value(
                dict(raw_provider_response_ref)
            ),
            "output_bytes": len(stdout.encode("utf-8")),
            "cpu_seconds": None,
            "peak_rss_mib": None,
            "gpu_seconds": None,
            "storage_bytes": None,
            "resources": {
                "cpu_seconds": None,
                "peak_rss_mib": None,
                "gpu_seconds": None,
                "storage_bytes": None,
            },
            "parse_ok": parse_ok,
            "parse_error": parse_error,
            "retry_count": int(attempt.get("retry_count", 0)),
            "retry_history": list(retry_history),
            "cached": cached,
            "cache_key": cache_key,
            "error": error,
            "failure": error,
            "status": status,
            "failure_class": failure_class,
            "timing": {
                "elapsed_seconds": float(attempt.get("elapsed_seconds", 0.0)),
                "provider_latency_ms": (
                    None
                    if gemini_metadata is None
                    else gemini_metadata.get("provider_latency_ms")
                ),
                "provider_duration_ms": (
                    None
                    if gemini_metadata is None
                    else gemini_metadata.get("provider_duration_ms")
                ),
            },
        }
        path = self.run_record_dir / f"{self.extractor_id}.cli_json.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

    def _cache_key(
        self,
        instance: Instance,
        prompt: str,
        *,
        request_identity: Mapping[str, Any] | None = None,
    ) -> str:
        identity = request_identity or self._request_identity(instance, prompt)
        payload: dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "kind": "cli_json",
            "prompt": prompt,
            "instance_id": instance.instance_id,
        }
        # Keep the legacy key shape for the original DemandShift argv arm;
        # isolated/task-aware calls must be separated by task and transport
        # settings even when their document ids happen to coincide.
        if (
            self.isolate
            or self.task != "demandshift_inventory"
            or self.prompt_mode != "prediction_only"
        ):
            return stable_cache_key({"request_identity": identity})
        return stable_cache_key(payload)

    def extract(self, instance: Instance) -> ExtractionRecord:
        """Extract one instance, recording every attempt and retry."""

        prompt = self.prompt_for(instance)
        request_identity = self._request_identity(instance, prompt)
        cache_key = self._cache_key(
            instance,
            prompt,
            request_identity=request_identity,
        )
        cached = self.cache_store.get(cache_key)
        if cached is None and self.cache_store.mode == "read":
            raise ExtractionCacheMiss(
                f"Extraction cache miss for extractor {self.extractor_id!r}: "
                f"instance {instance.instance_id!r} has no cached response at "
                f"{self.cache_store.path_for(cache_key)}. Rerun with "
                "`--extraction-cache readwrite` to fill misses live."
            )
        if cached is not None:
            raw_output = _as_text(cached)
            features, parse_ok, parse_error = self._parse_detailed(raw_output)
            self._write_run_record(
                instance=instance,
                cache_key=cache_key,
                request_identity=request_identity,
                prompt=prompt,
                attempt={
                    "attempt_id": "cached",
                    "retry_count": 0,
                    "argv": [],
                    "cwd": None,
                    "env": {},
                    "input": prompt if self.stdin_mode == "stdin" else "",
                    "stdout": raw_output,
                    "stderr": "",
                    "returncode": 0,
                    "error": None,
                    "started_utc": None,
                    "finished_utc": None,
                    "elapsed_seconds": 0.0,
                },
                parse_ok=parse_ok,
                parse_error=parse_error,
                cached=True,
                retry_history=[],
            )
            return ExtractionRecord(
                instance_id=instance.instance_id,
                extractor_id=self.extractor_id,
                representation_kind=self.representation_kind,
                schema_version=self.schema_version,
                features=features,
                raw_output_optional=raw_output,
                parse_ok=parse_ok,
                cache_key=cache_key,
            )

        final_output = ""
        final_features = task_json_template(self.task)
        final_parse_ok = False
        retry_history: list[dict[str, Any]] = []
        for retry_count in range(self.max_retries + 1):
            attempt = self._run_once(prompt, retry_count)
            raw_output = _as_text(attempt.get("stdout", ""))
            parse_error: str | None = None
            if attempt.get("error"):
                features = task_json_template(self.task)
                parse_ok = False
                parse_error = str(attempt.get("error"))
            else:
                features, parse_ok, parse_error = self._parse_detailed(raw_output)
            history_item = {
                "retry_count": retry_count,
                "returncode": attempt.get("returncode"),
                "parse_ok": parse_ok,
                "error": self._redact_runtime_text(
                    attempt.get("error") or parse_error or ""
                ) or None,
                "elapsed_seconds": float(attempt.get("elapsed_seconds", 0.0)),
            }
            retry_history.append(history_item)
            self._write_run_record(
                instance=instance,
                cache_key=cache_key,
                request_identity=request_identity,
                prompt=prompt,
                attempt=attempt,
                parse_ok=parse_ok,
                parse_error=parse_error,
                cached=False,
                retry_history=retry_history,
            )
            final_output = raw_output
            final_features = features
            final_parse_ok = parse_ok
            if parse_ok:
                break
        self.cache_store.set(cache_key, final_output)
        return ExtractionRecord(
            instance_id=instance.instance_id,
            extractor_id=self.extractor_id,
            representation_kind=self.representation_kind,
            schema_version=self.schema_version,
            features=final_features,
            raw_output_optional=final_output,
            parse_ok=final_parse_ok,
            cache_key=cache_key,
        )
