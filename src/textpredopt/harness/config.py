"""Config loading utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

#: Environment variable naming the root of the staged benchmark data tree.
#:
#: Configs refer to staged data as ``${TEXTPREDOPT_DATA}/<dataset>/<file>`` rather
#: than by absolute path, so that a checkout is runnable on any machine. When the
#: variable is unset it defaults to ``data/`` in the current working directory, which is
#: also where ``scripts/download_cyberpatch_data.py`` stages by default.
DATA_ROOT_ENV_VAR = "TEXTPREDOPT_DATA"

_REPO_ROOT = Path(__file__).resolve().parents[3]


def data_root() -> Path:
    """Return the staged-data root, from the environment or the default."""

    configured = os.environ.get(DATA_ROOT_ENV_VAR)
    return Path(configured).expanduser() if configured else Path.cwd() / "data"


def manifest_safe_path(path: str | Path) -> str | dict[str, Any]:
    """Return ``path`` in a form a checked-in manifest can carry.

    A manifest must never record a contributor's absolute filesystem layout.
    A path inside the staged-data root is written as
    ``${TEXTPREDOPT_DATA}/<relative>``; one inside the repository but outside
    the data root (a config file, a test fixture) is written relative to the
    repository root instead. Anything outside both -- an unusual out-of-tree
    override -- is reduced to its basename with a ``path_outside_data_root``
    flag rather than leaked verbatim.
    """

    if not path:
        return str(path)
    resolved = Path(path).resolve()
    for root, prefix in (
        (data_root(), f"${{{DATA_ROOT_ENV_VAR}}}"),
        (_REPO_ROOT, ""),
    ):
        try:
            relative = resolved.relative_to(Path(root).resolve())
        except ValueError:
            continue
        relative_str = relative.as_posix()
        if relative_str == ".":
            return prefix or "."
        return f"{prefix}/{relative_str}" if prefix else relative_str
    return {"basename": resolved.name, "path_outside_data_root": True}


def expand_config_values(value: Any) -> Any:
    """Recursively expand ``${VAR}`` and ``~`` in string config values."""

    if isinstance(value, str):
        expanded = value.replace(f"${{{DATA_ROOT_ENV_VAR}}}", str(data_root()))
        return os.path.expanduser(os.path.expandvars(expanded))
    if isinstance(value, dict):
        return {key: expand_config_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_config_values(item) for item in value]
    return value


def load_config(path: str | Path) -> dict[str, Any]:
    """Load one config file and expand its ``${VAR}`` and ``~`` references.

    Configs and the task registry carry a ``.yaml`` extension but are JSON
    documents, parsed with :func:`json.loads`. A YAML-only construct -- a
    comment, an unquoted key, a trailing comma -- is a parse error, so the
    error names the file and says which format it must be in.
    """

    config_path = Path(path)
    try:
        payload = json.loads(config_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{config_path} is not valid JSON: {exc.msg} (line {exc.lineno}, "
            f"column {exc.colno}). Config files use a .yaml extension but must "
            f"contain JSON; the loader calls json.loads and reads no YAML."
        ) from exc
    return expand_config_values(payload)


def resolve_relative_path(base_path: str | Path, maybe_relative: str | Path) -> Path:
    """Resolve a config-relative path against the config that referenced it."""

    candidate = Path(maybe_relative)
    if candidate.is_absolute():
        return candidate
    return Path(base_path).parent / candidate
