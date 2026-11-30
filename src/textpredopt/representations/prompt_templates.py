"""Registered prompt settings shared by semantic and direct prediction arms.

The benchmark keeps the treatment contrast in the prompt instructions.  A
registered setting may be used by either arm, but it never changes the schema,
anchor inputs, demonstrations, decoding budget, or downstream context.  The
small registry makes the setting text auditable and gives request identities a
stable digest for the rendered treatment.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

from textpredopt.compat import dataclass


FAIR_GRID_PROFILE = "fair_grid_v1"
"""Registered six-slot profile: three settings paired across two modes."""


@dataclass(frozen=True, slots=True)
class RegisteredPromptSetting:
    """One shared, information-neutral instruction treatment."""

    setting_id: str
    instruction: str


REGISTERED_PROMPT_SETTINGS: tuple[RegisteredPromptSetting, ...] = (
    RegisteredPromptSetting(
        setting_id="evidence_neutral_v1",
        instruction=(
            "Use only explicit evidence in the supplied anchor-valid inputs. "
            "Treat unsupported signals as neutral; do not use outside knowledge."
        ),
    ),
    RegisteredPromptSetting(
        setting_id="conflict_uncertainty_v1",
        instruction=(
            "Use only explicit evidence in the supplied anchor-valid inputs. "
            "When evidence conflicts, represent uncertainty rather than "
            "choosing an unsupported side; do not use outside knowledge."
        ),
    ),
    RegisteredPromptSetting(
        setting_id="corroboration_v1",
        instruction=(
            "Use only explicit evidence in the supplied anchor-valid inputs. "
            "Give greater weight to signals corroborated by multiple supplied "
            "items; do not use outside knowledge."
        ),
    ),
)

REGISTERED_PROMPT_SETTING_IDS: tuple[str, ...] = tuple(
    setting.setting_id for setting in REGISTERED_PROMPT_SETTINGS
)

_SETTING_BY_ID = {setting.setting_id: setting for setting in REGISTERED_PROMPT_SETTINGS}

PROMPT_FIX_V2 = "prompt_fix_v2"
"""Opt-in template revision id (display-only prompt fixes F1 and F2).

A prompt version label opts in by ending with ``"+prompt_fix_v2"``, for example
``"evidence_neutral_v1+prompt_fix_v2"``.  The label is printed in the prompt
("Prompt version: ...") and is part of every cache identity, so responses
cannot collide with those of the unsuffixed (published) prompts.  Labels
without the suffix render exactly as before.
"""

PROMPT_LAYOUT_V1 = "prompt_layout_v1"
"""Opt-in template revision id: sectioned, readable prompt layout.

Renders the extraction and direct prompts as titled sections (task, rules,
decision context, inputs, output fields, tagged documents) instead of one
paragraph followed by raw JSON.  It carries the same information as the
default prompts.  It stacks with ``prompt_fix_v2``, for example
``"evidence_neutral_v1+prompt_fix_v2+prompt_layout_v1"``.
"""

DIRECT_FIX_V1 = "direct_fix_v1"
"""Opt-in revision id for the direct arm: exact row count and verbatim ids.

The direct prompt then states how many prediction rows to return and lists the
row identifiers to copy character for character.  The direct predictor also
builds a per-instance output schema (``minItems == maxItems == row count`` and
an identifier enum), so constrained decoding enforces both.  It stacks with the
other revisions, for example ``"evidence_neutral_v1+direct_fix_v1"``.  It has
no effect on the extraction prompts.
"""

PROMPT_REVISION_SEPARATOR = "+"

KNOWN_PROMPT_REVISIONS: tuple[str, ...] = (PROMPT_FIX_V2, PROMPT_LAYOUT_V1, DIRECT_FIX_V1)


def split_prompt_revisions(
    prompt_version: str | None,
) -> tuple[str | None, tuple[str, ...]]:
    """Return ``(base_label, revisions)`` for a possibly suffixed label.

    Every ``+name`` suffix must be a known revision and may appear once, in
    any order.  An unknown or repeated revision raises ``ValueError``.
    """

    if prompt_version is None:
        return None, ()
    text = str(prompt_version)
    base, *suffixes = text.split(PROMPT_REVISION_SEPARATOR)
    seen: list[str] = []
    for suffix in suffixes:
        if suffix not in KNOWN_PROMPT_REVISIONS:
            raise ValueError(
                f"Unknown prompt revision {suffix!r} in prompt version {text!r}; "
                f"known revisions: {', '.join(KNOWN_PROMPT_REVISIONS)}"
            )
        if suffix in seen:
            raise ValueError(f"Repeated prompt revision {suffix!r} in {text!r}")
        seen.append(suffix)
    return base, tuple(seen)


def split_prompt_revision(prompt_version: str | None) -> tuple[str | None, str | None]:
    """Return ``(base_label, revisions)``; the second item is ``None`` by default.

    Several revisions are joined with ``"+"`` in the order written.  Use
    :func:`split_prompt_revisions` for the tuple form.
    """

    base, revisions = split_prompt_revisions(prompt_version)
    return base, (PROMPT_REVISION_SEPARATOR.join(revisions) if revisions else None)


def prompt_fix_v2_enabled(prompt_version: str | None) -> bool:
    """Whether ``prompt_version`` selects the ``prompt_fix_v2`` revision."""

    return PROMPT_FIX_V2 in split_prompt_revisions(prompt_version)[1]


def prompt_layout_v1_enabled(prompt_version: str | None) -> bool:
    """Whether ``prompt_version`` selects the ``prompt_layout_v1`` revision."""

    return PROMPT_LAYOUT_V1 in split_prompt_revisions(prompt_version)[1]


def direct_fix_v1_enabled(prompt_version: str | None) -> bool:
    """Whether ``prompt_version`` selects the ``direct_fix_v1`` revision."""

    return DIRECT_FIX_V1 in split_prompt_revisions(prompt_version)[1]


def get_registered_prompt_setting(
    setting_id: str | None,
) -> RegisteredPromptSetting | None:
    """Return a setting by exact id, or ``None`` for legacy custom labels."""

    if setting_id is None:
        return None
    # A revision suffix selects display fixes only; the setting text is the base's.
    return _SETTING_BY_ID.get(str(split_prompt_revision(setting_id)[0]))


def render_registered_prompt_setting(setting_id: str | None) -> str:
    """Render the auditable instruction block for a registered setting.

    Unknown labels intentionally render an empty block.  Existing callers may
    use arbitrary historical ``prompt_version`` strings; those labels keep
    their old behavior and are not silently mapped to a treatment.
    """

    setting = get_registered_prompt_setting(setting_id)
    if setting is None:
        return ""
    return (
        f"Registered prompt setting: {setting.setting_id}.\n"
        f"Registered instruction: {setting.instruction}"
    )


def prompt_setting_digest(setting_id: str | None) -> str | None:
    """Return a stable digest of a registered id and its rendered instruction."""

    setting = get_registered_prompt_setting(setting_id)
    if setting is None:
        return None
    payload = f"{setting.setting_id}\n{setting.instruction}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def fair_profile_setting_ids() -> tuple[str, ...]:
    """Return the immutable setting order used by the fair six-slot grid."""

    return REGISTERED_PROMPT_SETTING_IDS


def registered_prompt_settings() -> Sequence[dict[str, Any]]:
    """Return JSON-ready registry rows for manifests and audit receipts."""

    return tuple(
        {"setting_id": setting.setting_id, "instruction": setting.instruction}
        for setting in REGISTERED_PROMPT_SETTINGS
    )


__all__ = [
    "FAIR_GRID_PROFILE",
    "DIRECT_FIX_V1",
    "KNOWN_PROMPT_REVISIONS",
    "PROMPT_FIX_V2",
    "PROMPT_LAYOUT_V1",
    "direct_fix_v1_enabled",
    "prompt_fix_v2_enabled",
    "prompt_layout_v1_enabled",
    "split_prompt_revision",
    "split_prompt_revisions",
    "REGISTERED_PROMPT_SETTINGS",
    "REGISTERED_PROMPT_SETTING_IDS",
    "RegisteredPromptSetting",
    "fair_profile_setting_ids",
    "get_registered_prompt_setting",
    "prompt_setting_digest",
    "registered_prompt_settings",
    "render_registered_prompt_setting",
]
