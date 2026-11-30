"""Narrow direct-prediction API for one registered fixed prompt row.

This module is additive to the historical multi-candidate selector. It first
validates the complete registered six-candidate profile, then evaluates only
the row named by the caller. Training instances are available to ``fit`` and
validation instances to that row's validation evidence. Test instances are
accepted only by the separate scoring function after the matching singleton
validation selection exists.

The API does not enable provider access. The supplied ``DirectLLMPredictor``
retains its configured client, cache, and transport behavior.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from textpredopt.harness.schemas import Instance, PredictionRecord
from textpredopt.prediction.direct import (
    DIRECT_PROMPT_MODES,
    DirectLLMPredictor,
    DirectSelectionResult,
    validate_direct_evaluation_splits,
)
from textpredopt.representations.prompt_templates import (
    FAIR_GRID_PROFILE,
    REGISTERED_PROMPT_SETTING_IDS,
)


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class DirectFixedRowBinding:
    """The validated singleton row selected from a complete fair profile."""

    row_id: str
    task: str
    selection_profile: str
    prompt_version: str
    prompt_mode: str
    candidate: Mapping[str, Any]
    candidate_sha256: str
    candidate_profile_sha256: str


@dataclass(frozen=True, slots=True)
class DirectFixedRowValidation:
    """Validation-only evidence for one prebound direct row."""

    binding: DirectFixedRowBinding
    predictor_id: str
    selection: DirectSelectionResult

    def to_dict(self) -> dict[str, Any]:
        """Return the fixed-row binding and its validation-only evidence."""

        return {
            "api_version": "direct_fixed_row_v1",
            "row_id": self.binding.row_id,
            "task": self.binding.task,
            "selection_profile": self.binding.selection_profile,
            "validation_selection_scope": "single_ex_ante_bound_candidate",
            "prompt_version": self.binding.prompt_version,
            "prompt_mode": self.binding.prompt_mode,
            "candidate": copy.deepcopy(dict(self.binding.candidate)),
            "candidate_sha256": self.binding.candidate_sha256,
            "candidate_profile_sha256": self.binding.candidate_profile_sha256,
            "predictor_id": self.predictor_id,
            "validation_selection": self.selection.to_dict(),
        }


def bind_direct_fixed_row(
    predictor: DirectLLMPredictor,
    *,
    row_id: str,
    prompt_version: str,
    prompt_mode: str,
    candidate_profile: Sequence[Mapping[str, Any]] | None = None,
) -> DirectFixedRowBinding:
    """Validate all six registered candidates and bind exactly one row.

    No fit, prompt construction, cache lookup, or provider call occurs here.
    ``candidate_profile`` must contain all six rows explicitly; this function
    does not use the low-level selector's fallback candidate generation.
    """

    if predictor.selection_profile != FAIR_GRID_PROFILE:
        raise ValueError(
            "Fixed direct rows require predictor selection_profile="
            f"{FAIR_GRID_PROFILE!r}"
        )
    configured_profile = list(predictor._candidate_config)
    if len(configured_profile) != 6:
        raise ValueError(
            "Fixed direct rows require the predictor's configured complete "
            f"six-candidate {FAIR_GRID_PROFILE} profile"
        )
    configured = predictor._candidate_settings(
        configured_profile,
        selection_profile=FAIR_GRID_PROFILE,
    )
    predictor._validate_fair_candidate_grid(configured)
    normalized = configured
    if candidate_profile is not None:
        supplied = list(candidate_profile)
        if len(supplied) != 6:
            raise ValueError(
                f"{FAIR_GRID_PROFILE} fixed rows require the complete six-candidate profile"
            )
        normalized = predictor._candidate_settings(
            supplied,
            selection_profile=FAIR_GRID_PROFILE,
        )
        predictor._validate_fair_candidate_grid(normalized)
        if normalized != configured:
            raise ValueError(
                "Explicit fixed direct candidate profile must match the predictor's "
                "configured profile in exact order and normalized settings"
            )

    expected_settings = set(REGISTERED_PROMPT_SETTING_IDS)
    for candidate in normalized:
        if candidate["prompt_setting_id"] not in expected_settings:
            raise ValueError("Fixed direct profile contains an unregistered prompt setting")
        if candidate["prompt_version"] != candidate["prompt_setting_id"]:
            raise ValueError(
                "Fixed direct fair-profile versions must match their registered setting ids"
            )

    version = str(prompt_version)
    mode = str(prompt_mode)
    if version not in expected_settings:
        raise ValueError(f"Unregistered fixed direct prompt version: {version!r}")
    if mode not in DIRECT_PROMPT_MODES:
        raise ValueError(f"Unsupported fixed direct prompt mode: {mode!r}")
    expected_row_id = f"{predictor.task}::direct::{version}::{mode}"
    if str(row_id) != expected_row_id:
        raise ValueError(
            "Fixed direct row id does not match task/version/mode; "
            f"expected {expected_row_id!r}"
        )

    matches = [
        candidate
        for candidate in normalized
        if candidate["prompt_version"] == version
        and candidate["prompt_setting_id"] == version
        and candidate["prompt_mode"] == mode
    ]
    if len(matches) != 1:
        raise ValueError(
            "Fixed direct row must bind exactly one candidate from the complete profile; "
            f"found {len(matches)}"
        )
    candidate = copy.deepcopy(dict(matches[0]))
    profile_digest = _canonical_sha256(normalized)
    return DirectFixedRowBinding(
        row_id=expected_row_id,
        task=predictor.task,
        selection_profile=FAIR_GRID_PROFILE,
        prompt_version=version,
        prompt_mode=mode,
        candidate=candidate,
        candidate_sha256=_canonical_sha256(candidate),
        candidate_profile_sha256=profile_digest,
    )


def validate_direct_fixed_row(
    predictor: DirectLLMPredictor,
    train_instances: Sequence[Instance],
    val_instances: Sequence[Instance],
    *,
    row_id: str,
    prompt_version: str,
    prompt_mode: str,
    optimizer_config: Mapping[str, Any],
    candidate_profile: Sequence[Mapping[str, Any]] | None = None,
    criterion: str = "decision",
) -> DirectFixedRowValidation:
    """Fit on train and score one preselected candidate on validation only."""

    binding = bind_direct_fixed_row(
        predictor,
        row_id=row_id,
        prompt_version=prompt_version,
        prompt_mode=prompt_mode,
        candidate_profile=candidate_profile,
    )
    if not isinstance(optimizer_config, Mapping) or not optimizer_config:
        raise ValueError("Fixed direct validation requires an optimizer configuration")

    # The full fair grid was validated above. Passing only the ex ante bound
    # candidate prevents cross-style or cross-mode selection in this call.
    configured_profile = predictor.selection_profile
    try:
        selection = predictor.select(
            train_instances,
            val_instances,
            candidates=[dict(binding.candidate)],
            optimizer_config=dict(optimizer_config),
            criterion=criterion,
            selection_config={"selection_profile": None},
        )
    finally:
        # The low-level singleton select temporarily clears its selection
        # profile so it does not demand six candidates again. Restore the
        # predictor's configured profile for any later audited fixed-row use.
        predictor.selection_profile = configured_profile
    if (
        selection.selection_split != "val"
        or selection.test_called_during_selection
        or len(selection.candidates) != 1
        or selection.selected_candidate != dict(binding.candidate)
        or selection.candidates[0].hyperparameters != dict(binding.candidate)
    ):
        raise RuntimeError("Direct fixed-row validation did not preserve its singleton binding")
    return DirectFixedRowValidation(
        binding=binding,
        predictor_id=predictor.predictor_id,
        selection=selection,
    )


def predict_direct_fixed_row_test(
    predictor: DirectLLMPredictor,
    test_instances: Sequence[Instance],
    validation: DirectFixedRowValidation,
) -> list[PredictionRecord]:
    """Score one held-out split using the exact previously validated row.

    Test labels are not inspected by this function. The ordinary direct test
    guard remains active; no ``allow_unselected_test`` bypass is used.
    """

    if not test_instances:
        raise ValueError("Fixed direct test scoring requires a non-empty test split")
    if validation.predictor_id != predictor.predictor_id:
        raise ValueError("Fixed direct validation belongs to a different predictor")
    if predictor.selection is not validation.selection:
        raise ValueError("Fixed direct validation is no longer the active selection")
    if validation.binding.task != predictor.task:
        raise ValueError("Fixed direct validation belongs to a different task")
    if (
        len(validation.selection.candidates) != 1
        or validation.selection.selected_candidate != dict(validation.binding.candidate)
        or validation.selection.candidates[0].hyperparameters
        != dict(validation.binding.candidate)
        or validation.selection.selection_split != "val"
        or validation.selection.test_called_during_selection
    ):
        raise ValueError("Fixed direct validation receipt does not bind one validation row")
    if _canonical_sha256(validation.binding.candidate) != validation.binding.candidate_sha256:
        raise ValueError("Fixed direct candidate binding digest mismatch")

    splits = {str(instance.split) for instance in test_instances}
    if len(splits) != 1:
        raise ValueError("Fixed direct test scoring accepts exactly one split at a time")
    split = next(iter(splits))
    validate_direct_evaluation_splits([split])
    return predictor.predict_split(
        test_instances,
        phase="test",
        candidate=dict(validation.binding.candidate),
    )


__all__ = [
    "DirectFixedRowBinding",
    "DirectFixedRowValidation",
    "bind_direct_fixed_row",
    "predict_direct_fixed_row_test",
    "validate_direct_fixed_row",
]
