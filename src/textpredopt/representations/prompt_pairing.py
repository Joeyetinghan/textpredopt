"""Deterministic prompt-mode pairing for bounded candidate grids.

Decision-aware semantic extraction is a prompt treatment of the same semantic
output contract.  When it is included in a validation grid, the treatment must
share the ordinary arm's candidate budget with prediction-only extraction.  A
pairing manifest therefore names the prompt versions once and expands each
version into the two prompt modes in a stable order.

The helpers in this module are deliberately transport agnostic.  They are used
by config validation and by local tests; model calls never happen here.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from textpredopt.harness.config import load_config
from textpredopt.representations.decision_context import (
    PROMPT_MODES,
    normalize_prompt_mode,
)


PAIRING_MANIFEST_VERSION = "prompt_mode_pairing_v1"
PAIRING_MANIFEST_TYPE = "semantic_prompt_pairing"
ORDINARY_CANDIDATE_BUDGET = 6
DEFAULT_PROMPT_VERSIONS: tuple[str, ...] = (
    "v1",
    "v1_candidate_2",
    "v1_candidate_3",
)


def _as_prompt_versions(value: Any, *, default: Sequence[str]) -> list[str]:
    if value is None:
        values = list(default)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        values = [str(item) for item in value]
    else:
        raise ValueError("prompt_versions must be a non-empty list")
    if not values or any(not item.strip() for item in values):
        raise ValueError("prompt_versions must contain non-empty strings")
    if len(set(values)) != len(values):
        raise ValueError("prompt_versions must not contain duplicates")
    return values


def _as_prompt_modes(value: Any) -> list[str]:
    if value is None:
        values = list(PROMPT_MODES)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        values = [normalize_prompt_mode(str(item)) for item in value]
    else:
        raise ValueError("prompt_modes must be a non-empty list")
    if not values or set(values) != set(PROMPT_MODES):
        raise ValueError(
            "prompt_modes must contain both prediction_only and decision_aware"
        )
    # The order is part of the selection contract.  Always use the declared
    # canonical order so a reordered JSON list cannot change tie resolution.
    return list(PROMPT_MODES)


def paired_prompt_candidates(
    *,
    prompt_versions: Sequence[str] | None = None,
    prompt_modes: Sequence[str] | None = None,
    candidate_budget: int = ORDINARY_CANDIDATE_BUDGET,
    temperature: float | int | None = 0.0,
    extra: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return paired prompt candidates in deterministic tie order.

    The default is three prompt-version slots crossed with the two modes,
    yielding six candidates.  ``candidate_budget`` counts these paired rows,
    so adding the decision-aware treatment does not silently turn an ordinary
    six-candidate arm into a twelve-candidate arm.
    """

    if isinstance(candidate_budget, bool) or int(candidate_budget) != candidate_budget:
        raise ValueError("candidate_budget must be an integer")
    budget = int(candidate_budget)
    if budget <= 0 or budget > ORDINARY_CANDIDATE_BUDGET:
        raise ValueError(
            f"candidate_budget must be between 1 and {ORDINARY_CANDIDATE_BUDGET}"
        )
    versions = _as_prompt_versions(prompt_versions, default=DEFAULT_PROMPT_VERSIONS)
    modes = _as_prompt_modes(prompt_modes)
    rows: list[dict[str, Any]] = []
    for version_index, version in enumerate(versions):
        for mode in modes:
            if len(rows) >= budget:
                break
            row: dict[str, Any] = {
                "candidate_index": len(rows),
                "prompt_pair_index": version_index,
                "prompt_version": version,
                "prompt_mode": mode,
            }
            if temperature is not None:
                row["temperature"] = float(temperature)
            if extra:
                row.update(copy.deepcopy(dict(extra)))
            # The mode/version pair is the identity; duplicate rows would make
            # a stable tie order meaningless and can accidentally share cache
            # entries under a renamed candidate.
            rows.append(row)
        if len(rows) >= budget:
            break
    if len(rows) != budget:
        raise ValueError(
            f"prompt_versions and prompt_modes provide only {len(rows)} candidates "
            f"for budget {budget}"
        )
    return rows


def expand_extractor_config_pairing(
    config: Mapping[str, Any],
    *,
    candidate_budget: int | None = None,
) -> list[dict[str, Any]]:
    """Expand one extractor config carrying ``prompt_pairing``.

    Each returned row is a regular extractor config accepted by
    :func:`textpredopt.representations.base.build_extractor`.  The base
    extractor id is suffixed with a stable candidate/mode label, while all
    schema/provider settings remain unchanged.
    """

    raw_pairing = config.get("prompt_pairing")
    if raw_pairing is None:
        return [copy.deepcopy(dict(config))]
    if not isinstance(raw_pairing, Mapping):
        raise ValueError("prompt_pairing must be a mapping")
    budget_value = (
        candidate_budget
        if candidate_budget is not None
        else raw_pairing.get("candidate_budget", ORDINARY_CANDIDATE_BUDGET)
    )
    candidates = paired_prompt_candidates(
        prompt_versions=raw_pairing.get("prompt_versions"),
        prompt_modes=raw_pairing.get("prompt_modes"),
        candidate_budget=int(budget_value),
        temperature=config.get("temperature", 0.0),
    )
    base_id = str(config.get("extractor_id", "extractor"))
    output: list[dict[str, Any]] = []
    for candidate in candidates:
        item = copy.deepcopy(dict(config))
        item.pop("prompt_pairing", None)
        item["extractor_id"] = (
            f"{base_id}__candidate_{int(candidate['candidate_index']) + 1}_"
            f"{candidate['prompt_mode']}"
        )
        item["prompt_version"] = str(candidate["prompt_version"])
        item["prompt_mode"] = str(candidate["prompt_mode"])
        item["pairing_manifest_version"] = PAIRING_MANIFEST_VERSION
        item["pairing_candidate_index"] = int(candidate["candidate_index"])
        item["candidate_budget"] = len(candidates)
        output.append(item)
    return output


def load_prompt_pairing_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate a checked-in prompt pairing manifest.

    Pairing metadata is a separate config kind.  It is never passed to
    ``build_extractor``; every task/mode entry must instead resolve to a real
    extractor config with the ordinary extractor schema.
    """

    manifest_path = Path(path)
    payload = load_config(manifest_path)
    if payload.get("manifest_type") != PAIRING_MANIFEST_TYPE:
        raise ValueError(
            f"prompt pairing manifest_type must be {PAIRING_MANIFEST_TYPE}"
        )
    if payload.get("manifest_version") != PAIRING_MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported prompt pairing manifest version: {payload.get('manifest_version')!r}"
        )
    pairing = payload.get("prompt_pairing")
    if not isinstance(pairing, Mapping):
        raise ValueError("prompt pairing manifest requires a prompt_pairing mapping")
    # Validate the budget and order at load time, before a pilot can allocate
    # work.  The manifest itself remains JSON so it is easy to archive with a
    # run receipt.
    paired_prompt_candidates(
        prompt_versions=pairing.get("prompt_versions"),
        prompt_modes=pairing.get("prompt_modes"),
        candidate_budget=int(pairing.get("candidate_budget", ORDINARY_CANDIDATE_BUDGET)),
    )
    tasks = payload.get("tasks")
    if not isinstance(tasks, Mapping) or not tasks:
        raise ValueError("prompt pairing manifest requires non-empty tasks")
    for task, task_config in tasks.items():
        if not isinstance(task_config, Mapping):
            raise ValueError(f"prompt pairing task {task!r} must be a mapping")
        for mode in PROMPT_MODES:
            resolved = manifest_task_config_path(
                manifest_path, payload, str(task), mode
            )
            config = load_config(resolved)
            missing = {
                field for field in ("extractor", "extractor_id", "schema_version")
                if field not in config
            }
            if missing:
                raise ValueError(
                    f"prompt pairing task {task!r} {mode} config {resolved} "
                    f"is not an extractor config; missing {sorted(missing)}"
                )
    return payload


def manifest_task_config_path(
    manifest_path: str | Path,
    manifest: Mapping[str, Any],
    task: str,
    mode: str,
) -> Path:
    """Resolve one manifest task/mode entry to a regular extractor config.

    Paths are relative to the manifest, which keeps the contract independent
    of the caller's current directory.  Absolute paths are rejected so a
    checked-in manifest cannot silently bind a run to one contributor's
    machine.
    """

    normalized_mode = normalize_prompt_mode(mode)
    tasks = manifest.get("tasks")
    if not isinstance(tasks, Mapping):
        raise ValueError("prompt pairing manifest requires non-empty tasks")
    task_config = tasks.get(task)
    if not isinstance(task_config, Mapping):
        raise ValueError(f"prompt pairing manifest has no task {task!r}")
    raw_path = task_config.get(normalized_mode)
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(
            f"prompt pairing task {task!r} requires a {normalized_mode} config path"
        )
    candidate = Path(raw_path)
    if candidate.is_absolute():
        raise ValueError(
            f"prompt pairing task {task!r} {normalized_mode} path must be relative"
        )
    resolved = (Path(manifest_path).resolve().parent / candidate).resolve()
    if not resolved.is_file():
        raise ValueError(
            f"prompt pairing task {task!r} {normalized_mode} config does not exist: "
            f"{resolved}"
        )
    return resolved


def manifest_candidates(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the manifest's six ordered candidate rows for audit output."""

    pairing = manifest.get("prompt_pairing")
    if not isinstance(pairing, Mapping):
        raise ValueError("manifest requires prompt_pairing")
    return paired_prompt_candidates(
        prompt_versions=pairing.get("prompt_versions"),
        prompt_modes=pairing.get("prompt_modes"),
        candidate_budget=int(pairing.get("candidate_budget", ORDINARY_CANDIDATE_BUDGET)),
    )


def candidate_manifest_digest(manifest: Mapping[str, Any]) -> str:
    """Return a stable digest for the manifest's declared pairing contract."""

    pairing = manifest.get("prompt_pairing")
    if not isinstance(pairing, Mapping):
        raise ValueError("manifest requires prompt_pairing")
    encoded = json.dumps(
        {
            "manifest_version": manifest.get("manifest_version"),
            # Hash the canonical expansion rather than the spelling/order of a
            # JSON list.  The loader always applies this same order before a
            # pilot receives the manifest, so reformatting a manifest cannot
            # change tie resolution or split its identity.
            "prompt_pairing": {
                "candidate_budget": int(
                    pairing.get("candidate_budget", ORDINARY_CANDIDATE_BUDGET)
                ),
                "candidates": manifest_candidates(manifest),
            },
            "tasks": manifest.get("tasks"),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    import hashlib

    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
