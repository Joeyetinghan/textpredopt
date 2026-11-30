"""Versioned, validated structure for multi-seed benchmark reports."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import hashlib
import json
from math import isfinite
from typing import Any

from textpredopt.compat import dataclass


MULTISEED_REPORT_SCHEMA_VERSION = "textpredopt_multiseed_v2"
"""Schema emitted by the current multi-seed runner and required by conformance."""

PRE_PROVENANCE_SCHEMA_VERSIONS = frozenset({"textpredopt_multiseed_v1"})
"""Report versions written before per-arm extractor provenance was recorded.

A report at one of these versions names its arms but records nothing about the
extractor configuration behind each name, so a shuffled-text control cannot be
distinguished from any other array stored under a shuffled name. Loading one is
an error rather than a silent pass.
"""

SHUFFLED_EXTRACTOR_TYPE = "shuffled_text"
"""Extractor type whose arms must additionally record what they wrap."""

_PROVENANCE_GUIDANCE = (
    "Regenerate the report with python -m textpredopt.harness.multiseed."
)


@dataclass(frozen=True, slots=True)
class MultiSeedReport(Mapping[str, Any]):
    """A validated multi-seed report with an explicit schema version.

    The mapping interface preserves the concise report access used by the
    reporting and conformance code while making the versioned contract explicit.
    """

    schema_version: str
    payload: dict[str, Any]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MultiSeedReport":
        """Validate and wrap a decoded multi-seed report payload."""

        version = payload.get("schema_version")
        if version in PRE_PROVENANCE_SCHEMA_VERSIONS:
            raise ValueError(
                "Multiseed report predates provenance recording: found "
                f"{version!r}, expected {MULTISEED_REPORT_SCHEMA_VERSION!r}. It "
                "records no per-arm extractor provenance, so a shuffled-text "
                f"control cannot be verified. {_PROVENANCE_GUIDANCE}"
            )
        if version != MULTISEED_REPORT_SCHEMA_VERSION:
            found = "missing" if version is None else repr(version)
            raise ValueError(
                "Multiseed report schema is outdated: expected "
                f"{MULTISEED_REPORT_SCHEMA_VERSION!r}, found {found}. "
                "Regenerate the report with python -m "
                "textpredopt.harness.multiseed."
            )
        _require_string(payload, "config")
        _require_list_of_ints(payload, "seeds")
        _require_string(payload, "reference_extractor")
        _require_int(payload, "bootstrap_samples")
        results = _require_mapping(payload, "results")
        _require_mapping(payload, "ranking_agreement")
        _require_mapping(payload, "pairwise_ordering_flips")
        _require_mapping(payload, "selection")
        _require_mapping(payload, "hyperparameter_sensitivity")
        prediction_kind = payload.get("prediction_kind")
        prediction_metric = payload.get("prediction_metric")
        if prediction_kind is not None or prediction_metric is not None:
            if prediction_kind not in {"quantile", "binary_probability"}:
                raise ValueError(
                    "Multiseed report prediction_kind must be 'quantile' or "
                    "'binary_probability'"
                )
            expected_metric = (
                "brier_loss"
                if prediction_kind == "binary_probability"
                else "mean_pinball_loss"
            )
            if prediction_metric != expected_metric:
                raise ValueError(
                    "Multiseed report prediction_metric disagrees with "
                    "prediction_kind"
                )
        else:
            expected_metric = None
        if expected_metric is not None:
            expected_validation_metric = (
                "validation_brier_loss"
                if expected_metric == "brier_loss"
                else "validation_pinball_loss_demand_units"
            )
            for arm_id, selection_payload in payload["selection"].items():
                if not isinstance(selection_payload, Mapping):
                    raise ValueError(
                        f"Multiseed selection for {arm_id!r} must be an object"
                    )
                selected_kind = selection_payload.get("prediction_kind")
                selected_metric = selection_payload.get("prediction_metric")
                if selected_kind is not None and selected_kind != prediction_kind:
                    raise ValueError(
                        f"Multiseed selection prediction_kind disagrees for {arm_id!r}"
                    )
                if selected_metric is not None and selected_metric != expected_metric:
                    raise ValueError(
                        f"Multiseed selection prediction_metric disagrees for {arm_id!r}"
                    )
                validation = selection_payload.get("validation_metric_by_criterion")
                if isinstance(validation, Mapping):
                    predictive = validation.get("predictive")
                    if isinstance(predictive, Mapping) and predictive.get("metric") != expected_validation_metric:
                        raise ValueError(
                            f"Multiseed selection validation metric disagrees for {arm_id!r}"
                        )
        for arm, split_results in results.items():
            if not isinstance(arm, str) or not isinstance(split_results, Mapping):
                raise ValueError("Multiseed report results must map string arms to splits")
            for split, result in split_results.items():
                if not isinstance(split, str) or not isinstance(result, Mapping):
                    raise ValueError("Multiseed report results must map string splits to objects")
                regret = _require_list(result, "per_instance_regret")
                _validate_optional_document_groups(result, regret)
                if expected_metric is not None and "prediction" not in result:
                    raise ValueError(
                        "Multiseed report result must retain prediction metrics "
                        "when prediction metadata is declared"
                    )
                _validate_optional_prediction(
                    result, regret, expected_metric=expected_metric
                )
                negative_fraction = result.get("negative_regret_fraction")
                if isinstance(negative_fraction, bool) or not isinstance(
                    negative_fraction, (int, float)
                ):
                    raise ValueError(
                        "Multiseed report result requires numeric "
                        "negative_regret_fraction"
                    )
        _require_arm_provenance(payload, results)
        _validate_optional_prompt_panels(payload, payload["seeds"])
        return cls(schema_version=version, payload=payload)

    def __getitem__(self, key: str) -> Any:
        """Return one validated report field."""

        return self.payload[key]

    def __iter__(self) -> Iterator[str]:
        """Iterate report field names."""

        return iter(self.payload)

    def __len__(self) -> int:
        """Return the number of serialized report fields."""

        return len(self.payload)

    def to_dict(self) -> dict[str, Any]:
        """Return the serializable validated payload."""

        return dict(self.payload)


def _validate_optional_document_groups(
    result: Mapping[str, Any], regret: list[Any]
) -> None:
    """Check the optional document-group field against the regret arrays.

    A report written before the field existed omits it and stays valid. A
    report that carries it must carry one label per scored instance, because a
    grouping that does not line up with the numbers cannot be resampled with
    them.
    """

    groups = result.get("per_instance_document_group")
    if groups is None:
        return
    if not isinstance(groups, list) or len(groups) != len(regret):
        raise ValueError(
            "per_instance_document_group must hold one label group per seed, "
            "aligned with per_instance_regret"
        )
    for labels, values in zip(groups, regret):
        if (
            not isinstance(labels, list)
            or not isinstance(values, list)
            or len(labels) != len(values)
            or not all(isinstance(label, str) for label in labels)
        ):
            raise ValueError(
                "per_instance_document_group must hold one string label per "
                "scored instance"
            )
    unit = result.get("bootstrap_unit")
    if unit is not None and not isinstance(unit, str):
        raise ValueError("bootstrap_unit must be a string when present")


def _validate_optional_prediction(
    result: Mapping[str, Any],
    regret: list[Any],
    *,
    expected_metric: str | None = None,
) -> None:
    """Validate the held-out prediction summary when a report retains it.

    Version-2 reports written before prediction summaries were added remain
    readable so frozen evidence is not rewritten. Newly generated reports
    carry the values that were already computed for ranking diagnostics.
    """

    prediction = result.get("prediction")
    if prediction is None:
        return
    if not isinstance(prediction, Mapping):
        raise ValueError("Multiseed report prediction summary must be an object")
    metric = prediction.get("metric")
    if metric not in {"mean_pinball_loss", "brier_loss"}:
        raise ValueError(
            "Multiseed report prediction metric must be 'mean_pinball_loss' or "
            "'brier_loss'"
        )
    if expected_metric is not None and metric != expected_metric:
        raise ValueError(
            "Multiseed report prediction metric disagrees with report prediction_kind"
        )
    prediction_kind = prediction.get("prediction_kind")
    if prediction_kind is not None:
        expected_prediction_kind = (
            "binary_probability" if metric == "brier_loss" else "quantile"
        )
        if prediction_kind != expected_prediction_kind:
            raise ValueError(
                "Multiseed report prediction_kind disagrees with prediction metric"
            )
    selection_criterion = prediction.get("selection_criterion")
    if selection_criterion is not None and selection_criterion not in {
        "predictive",
        "decision",
    }:
        raise ValueError(
            "prediction.selection_criterion must be 'predictive' or 'decision'"
        )
    losses = _require_list(prediction, "per_instance_loss")
    if len(losses) != len(regret):
        raise ValueError(
            "prediction.per_instance_loss must align with per_instance_regret"
        )
    for prediction_values, regret_values in zip(losses, regret):
        if (
            not isinstance(prediction_values, list)
            or not isinstance(regret_values, list)
            or len(prediction_values) != len(regret_values)
        ):
            raise ValueError(
                "prediction.per_instance_loss must align with each seed's "
                "per_instance_regret"
            )
        _validate_finite_numbers(
            prediction_values, "prediction.per_instance_loss"
        )
    for field in ("mean", "paired_mean_difference"):
        _require_finite_number(prediction, field, prefix="prediction")

    per_seed_mean = prediction.get("per_seed_mean")
    if per_seed_mean is not None:
        if not isinstance(per_seed_mean, list) or len(per_seed_mean) != len(losses):
            raise ValueError(
                "prediction.per_seed_mean must align with per_instance_loss"
            )
        _validate_finite_numbers(per_seed_mean, "prediction.per_seed_mean")

    paired_per_seed = prediction.get("paired_per_seed_differences")
    if paired_per_seed is not None:
        if not isinstance(paired_per_seed, list) or len(paired_per_seed) != len(
            losses
        ):
            raise ValueError(
                "prediction.paired_per_seed_differences must align with "
                "per_instance_loss"
            )
        _validate_finite_numbers(
            paired_per_seed, "prediction.paired_per_seed_differences"
        )

    for field in ("sd_across_seeds", "sem_across_seeds", "win_rate_over_seeds"):
        if field in prediction:
            _require_finite_number(prediction, field, prefix="prediction")

    interval = prediction.get("paired_bootstrap_95_ci")
    if interval is not None:
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValueError(
                "prediction.paired_bootstrap_95_ci must be a two-number array"
            )
        _validate_finite_numbers(interval, "prediction.paired_bootstrap_95_ci")
    unit = prediction.get("bootstrap_unit")
    if unit is not None and not isinstance(unit, str):
        raise ValueError("prediction.bootstrap_unit must be a string when present")


def _require_finite_number(
    payload: Mapping[str, Any], field: str, *, prefix: str
) -> None:
    value = payload.get(field)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(float(value))
    ):
        raise ValueError(f"Multiseed report {prefix} requires finite numeric field {field!r}")


def _validate_optional_prompt_panels(
    payload: Mapping[str, Any], seeds: list[int]
) -> None:
    """Validate new paired prompt panels without changing historical reports.

    The fields are optional because frozen v2 reports predate the direct and
    semantic pairing experiments.  When present, every mode must retain its
    own validation selection and finite Q2/Q3 arrays; a missing or neutral
    failure vector therefore cannot be serialized as an apparently valid
    forecast.
    """

    report_kind = payload.get("prediction_kind")
    report_metric = payload.get("prediction_metric")
    for field, direct in (
        ("prompt_pairing", False),
        ("direct_prompt_panels", True),
    ):
        panel = payload.get(field)
        if panel is None:
            continue
        if not isinstance(panel, Mapping):
            raise ValueError(f"Multiseed report {field} must be an object")
        panel_kind = panel.get("prediction_kind", report_kind)
        panel_metric = panel.get("prediction_metric", report_metric)
        if panel_kind is not None or panel_metric is not None:
            if panel_kind not in {"quantile", "binary_probability"}:
                raise ValueError(
                    f"Multiseed report {field}.prediction_kind is invalid"
                )
            expected_panel_metric = (
                "brier_loss"
                if panel_kind == "binary_probability"
                else "mean_pinball_loss"
            )
            if panel_metric != expected_panel_metric:
                raise ValueError(
                    f"Multiseed report {field}.prediction_metric disagrees with "
                    "prediction_kind"
                )
        for budget_field, expected in (
            ("prompt_candidate_budget", 6),
            ("prompt_settings_per_mode", 3),
        ):
            value = panel.get(budget_field)
            if isinstance(value, bool) or not isinstance(value, int) or value != expected:
                raise ValueError(
                    f"Multiseed report {field}.{budget_field} must equal {expected}"
                )
        configurations = panel.get("validated_configurations_per_seed")
        if (
            isinstance(configurations, bool)
            or not isinstance(configurations, int)
            or configurations <= 0
        ):
            raise ValueError(
                f"Multiseed report {field}.validated_configurations_per_seed "
                "must be a positive integer"
            )
        modes = panel.get("modes")
        if not isinstance(modes, Mapping) or set(modes) != {
            "prediction_only",
            "decision_aware",
        }:
            raise ValueError(
                f"Multiseed report {field}.modes must contain both prompt modes"
            )
        for mode, mode_payload in modes.items():
            if not isinstance(mode_payload, Mapping):
                raise ValueError(f"Multiseed report {field}.{mode} must be an object")
            if not direct:
                candidate_arm_ids = mode_payload.get("candidate_arm_ids")
                if not isinstance(candidate_arm_ids, list) or len(candidate_arm_ids) != 3:
                    raise ValueError(
                        f"Multiseed report {field}.{mode}.candidate_arm_ids must "
                        "contain three settings"
                    )
            selection = mode_payload.get("selection")
            if not isinstance(selection, Mapping) or set(selection) != {
                "predictive",
                "decision",
            }:
                raise ValueError(
                    f"Multiseed report {field}.{mode}.selection must contain both criteria"
                )
            for criterion in ("predictive", "decision"):
                selected = selection[criterion]
                if direct:
                    rows = selected
                else:
                    rows = selected.get("selected_per_seed") if isinstance(selected, Mapping) else None
                if not isinstance(rows, list) or len(rows) != len(seeds):
                    raise ValueError(
                        f"Multiseed report {field}.{mode}.{criterion} selection "
                        "must align with seeds"
                    )
                for row in rows:
                    if not isinstance(row, Mapping):
                        raise ValueError(
                            f"Multiseed report {field}.{mode}.{criterion} selection "
                            "rows must be objects"
                        )
                    _require_finite_number(row, "validation_score", prefix=f"{field}.{mode}.{criterion}")
            results = mode_payload.get("results")
            if not isinstance(results, Mapping):
                raise ValueError(f"Multiseed report {field}.{mode}.results must be an object")
            for split, split_payload in results.items():
                if not isinstance(split, str) or not isinstance(split_payload, Mapping):
                    raise ValueError(
                        f"Multiseed report {field}.{mode}.results must map splits to objects"
                    )
                for criterion in ("predictive", "decision"):
                    criterion_payload = split_payload.get(criterion)
                    if not isinstance(criterion_payload, Mapping):
                        raise ValueError(
                            f"Multiseed report {field}.{mode}.{split} omits {criterion}"
                        )
                    for metric in ("q2_prediction_loss", "q3_decision_regret"):
                        metric_payload = criterion_payload.get(metric)
                        if not isinstance(metric_payload, Mapping):
                            raise ValueError(
                                f"Multiseed report {field}.{mode}.{split}.{criterion} "
                                f"omits {metric}"
                            )
                        if metric == "q2_prediction_loss" and metric_payload.get(
                            "metric", panel_metric
                        ) != panel_metric:
                            raise ValueError(
                                f"Multiseed report {field}.{mode}.{split}.{criterion} "
                                "prediction metric disagrees with panel metadata"
                            )
                        per_seed = metric_payload.get("per_seed")
                        if not isinstance(per_seed, list) or len(per_seed) != len(seeds):
                            raise ValueError(
                                f"Multiseed report {field}.{mode}.{split}.{criterion}.{metric} "
                                "must align with seeds"
                            )
                        _validate_finite_numbers(
                            per_seed,
                            f"{field}.{mode}.{split}.{criterion}.{metric}.per_seed",
                        )
                        _require_finite_number(
                            metric_payload,
                            "mean",
                            prefix=f"{field}.{mode}.{split}.{criterion}.{metric}",
                        )
                contrast_key = "paired_mode_contrast" if direct else "paired_contrast"
                contrast = split_payload.get(contrast_key)
                if not isinstance(contrast, Mapping):
                    raise ValueError(
                        f"Multiseed report {field}.{mode}.{split} omits {contrast_key}"
                    )
                for contrast_name, contrast_payload in contrast.items():
                    if not isinstance(contrast_payload, Mapping):
                        raise ValueError(
                            f"Multiseed report {field}.{mode}.{split}.{contrast_name} "
                            "must be an object"
                        )
                    per_seed = contrast_payload.get("per_seed")
                    if not isinstance(per_seed, list) or len(per_seed) != len(seeds):
                        raise ValueError(
                            f"Multiseed report {field}.{mode}.{split}.{contrast_name} "
                            "must align with seeds"
                        )
                    _validate_finite_numbers(
                        per_seed,
                        f"{field}.{mode}.{split}.{contrast_name}.per_seed",
                    )
                    _require_finite_number(
                        contrast_payload,
                        "mean",
                        prefix=f"{field}.{mode}.{split}.{contrast_name}",
                    )
                    interval = contrast_payload.get("paired_bootstrap_95_ci")
                    if interval is not None:
                        if not isinstance(interval, list) or len(interval) != 2:
                            raise ValueError(
                                f"Multiseed report {field}.{mode}.{split}.{contrast_name} "
                                "bootstrap interval must have two values"
                            )
                        _validate_finite_numbers(
                            interval,
                            f"{field}.{mode}.{split}.{contrast_name}.paired_bootstrap_95_ci",
                        )

        # The top-level mode contrast belongs to the three-setting prompt
        # budget analysis.  The fixed evidence_neutral_v1 primary contrast is
        # validated separately below.  The duplicated mode copy is retained
        # for table rendering, so validate it independently.
        mode_contrast = panel.get("paired_mode_contrast")
        if mode_contrast is not None:
            if not isinstance(mode_contrast, Mapping):
                raise ValueError(
                    f"Multiseed report {field}.paired_mode_contrast must be an object"
                )
            for split, split_contrast in mode_contrast.items():
                if not isinstance(split, str) or not isinstance(split_contrast, Mapping):
                    raise ValueError(
                        f"Multiseed report {field}.paired_mode_contrast must map "
                        "splits to objects"
                    )
                for contrast_name, contrast_payload in split_contrast.items():
                    if not isinstance(contrast_payload, Mapping):
                        raise ValueError(
                            f"Multiseed report {field}.paired_mode_contrast.{split}."
                            f"{contrast_name} must be an object"
                        )
                    per_seed = contrast_payload.get("per_seed")
                    if not isinstance(per_seed, list) or len(per_seed) != len(seeds):
                        raise ValueError(
                            f"Multiseed report {field}.paired_mode_contrast.{split}."
                            f"{contrast_name}.per_seed must align with seeds"
                        )
                    _validate_finite_numbers(
                        per_seed,
                        f"{field}.paired_mode_contrast.{split}.{contrast_name}.per_seed",
                    )
                    _require_finite_number(
                        contrast_payload,
                        "mean",
                        prefix=f"{field}.paired_mode_contrast.{split}.{contrast_name}",
                    )
                    interval = contrast_payload.get("paired_bootstrap_95_ci")
                    if interval is not None:
                        if not isinstance(interval, list) or len(interval) != 2:
                            raise ValueError(
                                f"Multiseed report {field}.paired_mode_contrast.{split}."
                                f"{contrast_name}.paired_bootstrap_95_ci must have two values"
                            )
                        _validate_finite_numbers(
                            interval,
                            f"{field}.paired_mode_contrast.{split}.{contrast_name}."
                            "paired_bootstrap_95_ci",
                        )

    prompt_pairing = payload.get("prompt_pairing")
    if isinstance(prompt_pairing, Mapping) and "primary_fixed_prompt" in prompt_pairing:
        primary = prompt_pairing["primary_fixed_prompt"]
        if not isinstance(primary, Mapping):
            raise ValueError(
                "Multiseed report prompt_pairing.primary_fixed_prompt must be an object"
            )
        _validate_primary_fixed_prompt_panel(
            primary,
            seeds,
            top_level_results=payload.get("results"),
            arm_provenance=payload.get("arm_provenance"),
        )


def _validate_primary_fixed_prompt_panel(
    panel: Mapping[str, Any],
    seeds: list[int],
    *,
    top_level_results: Mapping[str, Any] | None = None,
    arm_provenance: Mapping[str, Any] | None = None,
) -> None:
    """Validate the additive fixed-setting primary semantic panel."""

    panel_kind = panel.get("prediction_kind")
    panel_metric = panel.get("prediction_metric")
    if panel_kind is not None or panel_metric is not None:
        if panel_kind not in {"quantile", "binary_probability"}:
            raise ValueError(
                "Multiseed report primary_fixed_prompt.prediction_kind is invalid"
            )
        expected_metric = (
            "brier_loss" if panel_kind == "binary_probability" else "mean_pinball_loss"
        )
        if panel_metric != expected_metric:
            raise ValueError(
                "Multiseed report primary_fixed_prompt.prediction_metric disagrees "
                "with prediction_kind"
            )

    def candidate_payload(value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            raise ValueError("Primary panel candidate must be an object")
        nested = value.get("hyperparameters")
        payload = dict(nested) if isinstance(nested, Mapping) else dict(value)
        if panel_kind == "binary_probability":
            expected_metadata = {
                "prediction_kind": "binary_probability",
                "prediction_metric": "brier_loss",
                "model_family": "numpy_binary_probability_v1",
            }
            for name, expected in expected_metadata.items():
                if name in payload and payload[name] != expected:
                    raise ValueError(
                        f"Primary panel binary candidate metadata {name!r} "
                        "disagrees with the prediction contract"
                    )
            payload = {
                key: item
                for key, item in payload.items()
                if key
                not in {
                    "candidate_id",
                    "candidate_signature",
                    "prediction_kind",
                    "prediction_metric",
                    "model_family",
                }
            }
        return payload

    def candidate_id(value: Any) -> str:
        payload = candidate_payload(value)
        try:
            return json.dumps(payload, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("Primary panel candidate is not JSON serializable") from exc

    def finite_score_pair(value: Any, *, field: str) -> dict[str, float]:
        if not isinstance(value, Mapping):
            raise ValueError(f"{field} must contain predictive and decision scores")
        scores: dict[str, float] = {}
        for criterion in ("predictive", "decision"):
            raw_score = value.get(criterion)
            if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                raise ValueError(f"{field}.{criterion} must be a finite number")
            score = float(raw_score)
            if not isfinite(score):
                raise ValueError(f"{field}.{criterion} must be a finite number")
            scores[criterion] = score
        return scores

    def checked_candidate_grid(
        candidate_grid: Any, *, field: str
    ) -> tuple[list[str], dict[str, dict[str, float]]]:
        if not isinstance(candidate_grid, list) or not candidate_grid:
            raise ValueError(f"{field} must be a non-empty candidate grid")
        candidate_ids: list[str] = []
        candidate_scores: dict[str, dict[str, float]] = {}
        for index, candidate in enumerate(candidate_grid):
            if not isinstance(candidate, Mapping):
                raise ValueError(f"{field}[{index}] must be an object")
            candidate_identifier = candidate.get("candidate_id")
            hyperparameters = candidate.get("hyperparameters")
            if not isinstance(candidate_identifier, str) or not isinstance(
                hyperparameters, Mapping
            ):
                raise ValueError(
                    f"{field}[{index}] requires an id and hyperparameters"
                )
            expected_candidate_id = candidate_id(candidate)
            if candidate_identifier != expected_candidate_id:
                raise ValueError(f"{field}[{index}] id disagrees with hyperparameters")
            if candidate_identifier in candidate_scores:
                raise ValueError(f"{field} contains duplicate ids")
            candidate_ids.append(candidate_identifier)
            candidate_scores[candidate_identifier] = finite_score_pair(
                candidate.get("validation_scores"),
                field=f"{field}[{index}].validation_scores",
            )
        return candidate_ids, candidate_scores

    def validate_selected_candidate(
        *,
        candidate_ids: list[str],
        candidate_scores: Mapping[str, Mapping[str, float]],
        selected_identifier: Any,
        selected_scores: Any,
        criterion: str,
        field: str,
    ) -> dict[str, float]:
        if selected_identifier not in candidate_ids:
            raise ValueError(f"{field} selected candidate is outside its actual grid")
        selected_score_pair = finite_score_pair(
            selected_scores, field=f"{field}.selected_scores"
        )
        expected_scores = candidate_scores[selected_identifier]
        for score_criterion in ("predictive", "decision"):
            if selected_score_pair[score_criterion] != expected_scores[score_criterion]:
                raise ValueError(
                    f"{field} selected scores disagree with candidate inventory"
                )
        criterion_values = [candidate_scores[candidate][criterion] for candidate in candidate_ids]
        best_index = min(
            range(len(criterion_values)), key=lambda index: criterion_values[index]
        )
        if selected_identifier != candidate_ids[best_index]:
            raise ValueError(
                f"{field} selected candidate is not the minimum validation score "
                "(first candidate wins ties)"
            )
        return selected_score_pair

    for field, expected in (
        ("panel_version", "evidence_neutral_v1"),
        ("panel_role", "primary_fixed_prompt_mode_comparison"),
        ("selection_scope", "fixed_prompt_setting_per_mode"),
        ("prompt_version", "evidence_neutral_v1"),
    ):
        if panel.get(field) != expected:
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.{field} must equal {expected!r}"
            )
    if panel.get("selection_among_prompt_settings") is not False:
        raise ValueError(
            "Multiseed report primary_fixed_prompt must not select among prompt settings"
        )
    candidate_arm_ids = panel.get("candidate_arm_ids")
    if not isinstance(candidate_arm_ids, list) or len(candidate_arm_ids) != 6:
        raise ValueError(
            "Multiseed report primary_fixed_prompt.candidate_arm_ids must contain six arms"
        )
    if any(not isinstance(arm_id, str) for arm_id in candidate_arm_ids):
        raise ValueError(
            "Multiseed report primary_fixed_prompt.candidate_arm_ids must contain strings"
        )
    if len(set(candidate_arm_ids)) != 6:
        raise ValueError(
            "Multiseed report primary_fixed_prompt.candidate_arm_ids must be unique"
        )
    mode_arm_ids = panel.get("mode_arm_ids")
    if not isinstance(mode_arm_ids, Mapping) or set(mode_arm_ids) != {
        "prediction_only",
        "decision_aware",
    }:
        raise ValueError(
            "Multiseed report primary_fixed_prompt.mode_arm_ids must contain both modes"
        )
    if any(mode_arm_ids[mode] not in candidate_arm_ids for mode in mode_arm_ids):
        raise ValueError(
            "Multiseed report primary_fixed_prompt mode arm is outside its candidate arms"
        )
    if len(set(mode_arm_ids.values())) != 2:
        raise ValueError(
            "Multiseed report primary_fixed_prompt must contain one distinct "
            "neutral arm per prompt mode"
        )
    budget = panel.get("predictor_candidate_budget")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget not in {3, 6}:
        raise ValueError(
            "Multiseed report primary_fixed_prompt.predictor_candidate_budget must be 3 or 6"
        )
    counts = panel.get("predictor_candidate_budget_by_arm")
    if not isinstance(counts, Mapping) or set(counts) != set(candidate_arm_ids):
        raise ValueError(
            "Multiseed report primary_fixed_prompt predictor counts must cover all six arms"
        )
    for arm_id, count in counts.items():
        if isinstance(count, bool) or not isinstance(count, int) or count != budget:
            raise ValueError(
                f"Multiseed report primary_fixed_prompt predictor count mismatch for {arm_id!r}"
            )
    for field in (
        "predictor_validation_configurations_per_seed",
        "validated_configurations_per_seed",
    ):
        value = panel.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value != 2 * budget:
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.{field} must equal 2*budget"
            )

    coverage = panel.get("reference_coverage")
    if not isinstance(coverage, Mapping):
        raise ValueError(
            "Multiseed report primary_fixed_prompt.reference_coverage is required"
        )
    for field in (
        "declared_reference_arm_ids",
        "present_reference_arm_ids",
        "missing_reference_arm_ids",
    ):
        values = coverage.get(field)
        if not isinstance(values, list) or any(not isinstance(item, str) for item in values):
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.reference_coverage.{field} "
                "must be a list of strings"
            )
        if len(values) != len(set(values)):
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.reference_coverage.{field} "
                "must not contain duplicate arm ids"
            )
    full_grid_claim = coverage.get("full_grid_claim")
    if not isinstance(full_grid_claim, bool):
        raise ValueError(
            "Multiseed report primary_fixed_prompt.reference_coverage.full_grid_claim "
            "must be boolean"
        )
    if full_grid_claim and (
        len(coverage["declared_reference_arm_ids"]) != 3
        or coverage["missing_reference_arm_ids"]
        or coverage.get("status") != "complete"
    ):
        raise ValueError(
            "A primary full-grid claim requires three declared, present references"
        )
    if not full_grid_claim and coverage.get("status") == "complete":
        raise ValueError(
            "Complete reference coverage cannot be emitted with full_grid_claim=false"
        )
    if coverage.get("status") not in {"complete", "partial_legacy_profile"}:
        raise ValueError(
            "Primary reference coverage status must be complete or partial_legacy_profile"
        )
    if full_grid_claim and set(coverage["present_reference_arm_ids"]) != set(
        coverage["declared_reference_arm_ids"]
    ):
        raise ValueError(
            "A primary full-grid claim must contain exactly its declared references"
        )
    reference_rows = panel.get("reference_rows")
    if not isinstance(reference_rows, Mapping):
        raise ValueError(
            "Multiseed report primary_fixed_prompt.reference_rows is required"
        )
    reference_row_ids = set(reference_rows)
    present_reference_ids = set(coverage["present_reference_arm_ids"])
    declared_reference_ids = set(coverage["declared_reference_arm_ids"])
    missing_reference_ids = set(coverage["missing_reference_arm_ids"])
    if not declared_reference_ids <= present_reference_ids:
        raise ValueError(
            "Primary panel declares references that are absent from present_reference_arm_ids"
        )
    if not declared_reference_ids <= reference_row_ids:
        raise ValueError(
            "Primary panel omits a declared reference baseline row"
        )
    if missing_reference_ids & present_reference_ids:
        raise ValueError(
            "Primary panel marks a present reference as missing"
        )
    if full_grid_claim and not declared_reference_ids <= reference_row_ids:
        raise ValueError(
            "A complete primary grid requires every declared reference row"
        )

    instance_identity = panel.get("instance_identity")
    if not isinstance(instance_identity, Mapping):
        raise ValueError(
            "Multiseed report primary_fixed_prompt.instance_identity is required"
        )
    expected_identity_arm_ids = set(candidate_arm_ids) | present_reference_ids
    if set(instance_identity) != expected_identity_arm_ids:
        raise ValueError(
            "Primary panel instance identities must cover every semantic and "
            "reference arm exactly"
        )
    identity_by_arm: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for arm_id in sorted(expected_identity_arm_ids):
        arm_identity = instance_identity[arm_id]
        if not isinstance(arm_identity, Mapping):
            raise ValueError(f"Primary panel instance identity for {arm_id} is not an object")
        identity_by_arm[arm_id] = {}
        for split, records in arm_identity.items():
            if not isinstance(split, str) or not isinstance(records, list):
                raise ValueError(
                    f"Primary panel instance identity for {arm_id} has invalid split records"
                )
            if len(records) != len(seeds):
                raise ValueError(
                    f"Primary panel instance identity for {arm_id}/{split} must align with seeds"
                )
            checked_records: list[dict[str, Any]] = []
            for index, record in enumerate(records):
                if not isinstance(record, Mapping):
                    raise ValueError(
                        f"Primary panel instance identity for {arm_id}/{split}/{index} is not an object"
                    )
                if record.get("seed") != seeds[index]:
                    raise ValueError(
                        f"Primary panel instance identity seed mismatch for {arm_id}/{split}/{index}"
                    )
                ids = record.get("instance_ids")
                count = record.get("instance_count")
                if (
                    not isinstance(ids, list)
                    or not ids
                    or any(not isinstance(item, str) or not item for item in ids)
                    or len(ids) != len(set(ids))
                    or count != len(ids)
                ):
                    raise ValueError(
                        f"Primary panel instance identity has invalid ids for {arm_id}/{split}/{index}"
                    )
                expected_digest = "sha256:" + hashlib.sha256(
                    json.dumps(ids, separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                if record.get("instance_id_digest") != expected_digest:
                    raise ValueError(
                        f"Primary panel instance identity digest mismatch for {arm_id}/{split}/{index}"
                    )
                checked_records.append({"instance_ids": ids})
            identity_by_arm[arm_id][split] = checked_records
    identity_anchor = candidate_arm_ids[0]
    for arm_id in sorted(expected_identity_arm_ids - {identity_anchor}):
        if identity_by_arm[arm_id] != identity_by_arm[identity_anchor]:
            raise ValueError(
                f"Primary panel paired arms have mismatched ordered instance identities: "
                f"{identity_anchor} versus {arm_id}"
            )
    input_protocol = panel.get("input_protocol_parity")
    if not isinstance(input_protocol, Mapping) or input_protocol.get("status") != "unverified":
        raise ValueError(
            "Primary panel must keep text/history/demonstration parity explicitly unverified"
        )

    mode_settings = panel.get("mode_settings")
    if not isinstance(mode_settings, Mapping) or set(mode_settings) != {
        "prediction_only",
        "decision_aware",
    }:
        raise ValueError(
            "Multiseed report primary_fixed_prompt.mode_settings must contain both modes"
        )
    selection = panel.get("selection")
    if not isinstance(selection, Mapping) or set(selection) != {
        "prediction_only",
        "decision_aware",
    }:
        raise ValueError(
            "Multiseed report primary_fixed_prompt.selection must contain both modes"
        )
    for mode in ("prediction_only", "decision_aware"):
        setting = mode_settings[mode]
        if not isinstance(setting, Mapping) or setting.get("arm_id") != mode_arm_ids[mode]:
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.{mode} setting has the wrong arm"
            )
        if setting.get("prompt_version") != "evidence_neutral_v1":
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.{mode} is not evidence_neutral_v1"
            )
        if setting.get("prompt_mode") != mode:
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.{mode} setting has the wrong prompt mode"
            )
        mode_selection = selection[mode]
        if not isinstance(mode_selection, Mapping) or mode_selection.get("arm_id") != mode_arm_ids[mode]:
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.{mode} selection has the wrong arm"
            )
        if mode_selection.get("prompt_mode") != setting.get("prompt_mode"):
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.{mode} selection has the wrong prompt mode"
            )
        if mode_selection.get("prompt_version") != setting.get("prompt_version"):
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.{mode} selection has the wrong prompt version"
            )
        for criterion in ("predictive", "decision"):
            criterion_selection = mode_selection.get(criterion)
            rows = (
                criterion_selection.get("selected_per_seed")
                if isinstance(criterion_selection, Mapping)
                else None
            )
            if not isinstance(rows, list) or len(rows) != len(seeds):
                raise ValueError(
                    f"Multiseed report primary_fixed_prompt.{mode}.{criterion} "
                    "selection must align with seeds"
                )
            if criterion_selection.get("selection_splits") != ["train", "val"]:
                raise ValueError(
                    f"Multiseed report primary_fixed_prompt.{mode}.{criterion} "
                    "selection used non-validation data"
                )
            if criterion_selection.get("test_called_during_selection") is not False:
                raise ValueError(
                    f"Multiseed report primary_fixed_prompt.{mode}.{criterion} "
                    "selection called test data"
                )
            for row_index, row in enumerate(rows):
                if not isinstance(row, Mapping):
                    raise ValueError(
                        f"Multiseed report primary_fixed_prompt.{mode}.{criterion} "
                        "selection rows must be objects"
                    )
                if row.get("arm_id") != mode_arm_ids[mode] or row.get("prompt_version") != "evidence_neutral_v1":
                    raise ValueError(
                        f"Multiseed report primary_fixed_prompt.{mode}.{criterion} "
                        "selection row is not the fixed arm"
                    )
                if row.get("prompt_mode") != setting.get("prompt_mode"):
                    raise ValueError(
                        f"Multiseed report primary_fixed_prompt.{mode}.{criterion} "
                        "selection row has inconsistent prompt mode"
                    )
                if row.get("seed") != seeds[row_index]:
                    raise ValueError(
                        f"Multiseed report primary_fixed_prompt.{mode}.{criterion} "
                        "selection rows are not seed aligned"
                    )
                _require_finite_number(
                    row,
                    "validation_score",
                    prefix=f"primary_fixed_prompt.{mode}.{criterion}",
                )
                if not isinstance(row.get("predictor_settings"), Mapping):
                    raise ValueError(
                        f"Multiseed report primary_fixed_prompt.{mode}.{criterion} "
                        "selection row omits predictor settings"
                    )
                selection_field = f"primary_fixed_prompt.{mode}.{criterion}"
                candidate_ids, candidate_scores = checked_candidate_grid(
                    row.get("candidate_grid"), field=f"{selection_field}.candidate_grid"
                )
                selected_candidate_id = row.get("predictor_candidate_id")
                selected_settings = row.get("predictor_settings")
                selected_settings_id = candidate_id(selected_settings)
                if selected_candidate_id != selected_settings_id:
                    raise ValueError("Primary panel selected candidate id disagrees with settings")
                receipt = row.get("selection_receipt")
                if not isinstance(receipt, Mapping):
                    raise ValueError("Primary panel selection row omits its source receipt")
                if receipt.get("arm_id") != row.get("arm_id") or receipt.get("seed") != row.get("seed"):
                    raise ValueError("Primary panel source receipt disagrees with selection row")
                receipt_settings = receipt.get("selected_by_criterion")
                receipt_scores = receipt.get("selected_scores")
                if not isinstance(receipt_settings, Mapping) or not isinstance(
                    receipt_scores, Mapping
                ):
                    raise ValueError("Primary panel source receipt omits criterion selections")
                if receipt.get("selection_splits") != ["train", "val"]:
                    raise ValueError("Primary panel source receipt has non-validation selection splits")
                receipt_setting = receipt_settings.get(criterion)
                if candidate_id(receipt_setting) != selected_settings_id:
                    raise ValueError(
                        "Primary panel source receipt selected candidate disagrees "
                        "with the selection row"
                    )
                receipt_score = receipt_scores.get(criterion)
                selected_score_pair = validate_selected_candidate(
                    candidate_ids=candidate_ids,
                    candidate_scores=candidate_scores,
                    selected_identifier=selected_candidate_id,
                    selected_scores=receipt_score,
                    criterion=criterion,
                    field=selection_field,
                )
                if selected_score_pair[criterion] != float(row["validation_score"]):
                    raise ValueError(
                        "Primary panel source receipt score disagrees with the selection row"
                    )

    results = panel.get("results")
    if not isinstance(results, Mapping) or not results:
        raise ValueError("Multiseed report primary_fixed_prompt.results is required")
    expected_result_splits = set(results)
    for arm_id, splits_by_arm in identity_by_arm.items():
        if set(splits_by_arm) != expected_result_splits:
            raise ValueError(
                f"Primary panel instance identities for {arm_id!r} do not cover "
                "exactly the reported splits"
            )

    if reference_row_ids != present_reference_ids:
        raise ValueError(
            "Primary panel reference_rows must cover exactly the present reference arms"
        )

    def _validate_selection_block(
        block: Any,
        *,
        arm_id: str,
        label: str,
    ) -> None:
        if not isinstance(block, Mapping) or block.get("arm_id") != arm_id:
            raise ValueError(f"{label} selection has the wrong arm")
        for criterion in ("predictive", "decision"):
            criterion_block = block.get(criterion)
            rows = (
                criterion_block.get("selected_per_seed")
                if isinstance(criterion_block, Mapping)
                else None
            )
            if not isinstance(rows, list) or len(rows) != len(seeds):
                raise ValueError(f"{label}.{criterion} selection must align with seeds")
            if criterion_block.get("selection_splits") != ["train", "val"]:
                raise ValueError(f"{label}.{criterion} selection used non-validation data")
            if criterion_block.get("test_called_during_selection") is not False:
                raise ValueError(f"{label}.{criterion} selection called test data")
            for row_index, row in enumerate(rows):
                if not isinstance(row, Mapping):
                    raise ValueError(f"{label}.{criterion} selection row is not an object")
                if row.get("arm_id") != arm_id or row.get("seed") != seeds[row_index]:
                    raise ValueError(f"{label}.{criterion} selection row has wrong arm or seed")
                _require_finite_number(
                    row, "validation_score", prefix=f"{label}.{criterion}"
                )
                predictor_settings = row.get("predictor_settings")
                if not isinstance(predictor_settings, Mapping):
                    raise ValueError(f"{label}.{criterion} row omits predictor settings")
                candidate_ids, candidate_scores = checked_candidate_grid(
                    row.get("candidate_grid"), field=f"{label}.{criterion}.candidate_grid"
                )
                selected_identifier = row.get("predictor_candidate_id")
                if candidate_id(predictor_settings) != selected_identifier:
                    raise ValueError(
                        f"{label}.{criterion} selected candidate disagrees with settings"
                    )
                receipt = row.get("selection_receipt")
                if not isinstance(receipt, Mapping):
                    raise ValueError(f"{label}.{criterion} row omits its source receipt")
                if receipt.get("arm_id") != arm_id or receipt.get("seed") != seeds[row_index]:
                    raise ValueError(f"{label}.{criterion} source receipt has wrong arm or seed")
                if receipt.get("selection_splits") != ["train", "val"]:
                    raise ValueError(f"{label}.{criterion} source receipt selected test data")
                receipt_settings = receipt.get("selected_by_criterion")
                receipt_scores = receipt.get("selected_scores")
                if not isinstance(receipt_settings, Mapping) or not isinstance(
                    receipt_scores, Mapping
                ):
                    raise ValueError(f"{label}.{criterion} source receipt omits selections")
                if candidate_id(receipt_settings.get(criterion)) != selected_identifier:
                    raise ValueError(f"{label}.{criterion} source receipt selects another candidate")
                selected_score_pair = validate_selected_candidate(
                    candidate_ids=candidate_ids,
                    candidate_scores=candidate_scores,
                    selected_identifier=selected_identifier,
                    selected_scores=receipt_scores.get(criterion),
                    criterion=criterion,
                    field=f"{label}.{criterion}",
                )
                if selected_score_pair[criterion] != float(row["validation_score"]):
                    raise ValueError(f"{label}.{criterion} source receipt score disagrees")

    for reference_arm_id, reference_row in reference_rows.items():
        if not isinstance(reference_row, Mapping):
            raise ValueError(f"Primary panel reference row {reference_arm_id!r} is not an object")
        if reference_row.get("arm_id") != reference_arm_id:
            raise ValueError(f"Primary panel reference row {reference_arm_id!r} has wrong arm")
        extractor_id = reference_row.get("extractor_id")
        if not isinstance(extractor_id, str) or extractor_id != reference_arm_id:
            raise ValueError(f"Primary panel reference row {reference_arm_id!r} has wrong extractor id")
        _validate_selection_block(
            reference_row.get("selection"),
            arm_id=reference_arm_id,
            label=f"primary_fixed_prompt.reference_rows.{reference_arm_id}",
        )
        reference_results = reference_row.get("results")
        if not isinstance(reference_results, Mapping) or set(reference_results) != set(results):
            raise ValueError(f"Primary panel reference row {reference_arm_id!r} has incomplete results")
        for split, split_payload in reference_results.items():
            if not isinstance(split_payload, Mapping):
                raise ValueError(f"Primary panel reference row {reference_arm_id!r} has malformed results")
            for criterion in ("predictive", "decision"):
                criterion_payload = split_payload.get(criterion)
                if not isinstance(criterion_payload, Mapping):
                    raise ValueError(f"Primary panel reference row {reference_arm_id!r} omits {criterion}")
                settings = criterion_payload.get("selected_predictor_settings_per_seed")
                identifiers = criterion_payload.get("selected_predictor_candidate_id_per_seed")
                if not isinstance(settings, list) or len(settings) != len(seeds):
                    raise ValueError(f"Primary panel reference row {reference_arm_id!r} has incomplete settings")
                if not isinstance(identifiers, list) or len(identifiers) != len(seeds):
                    raise ValueError(f"Primary panel reference row {reference_arm_id!r} has incomplete candidate ids")
                for setting, identifier in zip(settings, identifiers):
                    if not isinstance(identifier, str) or candidate_id(setting) != identifier:
                        raise ValueError(f"Primary panel reference row {reference_arm_id!r} has inconsistent candidate ids")
                for metric in ("q2_prediction_loss", "q3_decision_regret"):
                    metric_payload = criterion_payload.get(metric)
                    if not isinstance(metric_payload, Mapping):
                        raise ValueError(f"Primary panel reference row {reference_arm_id!r} omits {metric}")
                    if metric == "q2_prediction_loss" and metric_payload.get(
                        "metric", panel_metric
                    ) != panel_metric:
                        raise ValueError(
                            "Primary panel reference row prediction metric disagrees "
                            "with panel metadata"
                        )
                    per_seed = metric_payload.get("per_seed")
                    if not isinstance(per_seed, list) or len(per_seed) != len(seeds):
                        raise ValueError(f"Primary panel reference row {reference_arm_id!r} has incomplete {metric}")
                    _validate_finite_numbers(per_seed, f"reference_rows.{reference_arm_id}.{split}.{criterion}.{metric}.per_seed")
                    _require_finite_number(metric_payload, "mean", prefix=f"reference_rows.{reference_arm_id}.{split}.{criterion}.{metric}")

    reference_contrasts = panel.get("reference_contrasts")
    if not isinstance(reference_contrasts, Mapping) or set(reference_contrasts) != reference_row_ids:
        raise ValueError("Primary panel reference_contrasts must cover every reference row")
    for reference_arm_id in reference_row_ids:
        reference_contrast = reference_contrasts[reference_arm_id]
        if not isinstance(reference_contrast, Mapping) or set(reference_contrast) != set(results):
            raise ValueError(f"Primary panel contrasts for {reference_arm_id!r} are incomplete")
        for split in results:
            split_contrasts = reference_contrast[split]
            if not isinstance(split_contrasts, Mapping) or set(split_contrasts) != {"prediction_only", "decision_aware"}:
                raise ValueError(f"Primary panel contrasts for {reference_arm_id!r}/{split} omit a mode")
            for mode in ("prediction_only", "decision_aware"):
                mode_contrasts = split_contrasts[mode]
                if not isinstance(mode_contrasts, Mapping) or set(mode_contrasts) != {"predictive", "decision"}:
                    raise ValueError(f"Primary panel contrasts for {reference_arm_id!r}/{split}/{mode} omit a criterion")
                for criterion in ("predictive", "decision"):
                    contrast = mode_contrasts[criterion]
                    if not isinstance(contrast, Mapping):
                        raise ValueError("Primary panel reference contrast must be an object")
                    if contrast.get("semantic_arm_id") != mode_arm_ids[mode] or contrast.get("reference_arm_id") != reference_arm_id or contrast.get("criterion") != criterion:
                        raise ValueError("Primary panel reference contrast provenance disagrees")
                    semantic_ids = contrast.get("semantic_selected_predictor_candidate_id_per_seed")
                    reference_ids_for_contrast = contrast.get("reference_selected_predictor_candidate_id_per_seed")
                    if not isinstance(semantic_ids, list) or len(semantic_ids) != len(seeds) or not isinstance(reference_ids_for_contrast, list) or len(reference_ids_for_contrast) != len(seeds):
                        raise ValueError("Primary panel reference contrast candidate ids are incomplete")
                    primary_ids = results[split][mode][criterion]["selected_predictor_candidate_id_per_seed"]
                    reference_ids_expected = reference_rows[reference_arm_id]["results"][split][criterion]["selected_predictor_candidate_id_per_seed"]
                    if semantic_ids != primary_ids or reference_ids_for_contrast != reference_ids_expected:
                        raise ValueError("Primary panel reference contrast does not use the selected candidates")
                    for metric_name in ("semantic_minus_reference_q2_prediction_loss", "semantic_minus_reference_q3_decision_regret"):
                        metric_payload = contrast.get(metric_name)
                        if not isinstance(metric_payload, Mapping):
                            raise ValueError(f"Primary panel reference contrast omits {metric_name}")
                        per_seed = metric_payload.get("per_seed")
                        if not isinstance(per_seed, list) or len(per_seed) != len(seeds):
                            raise ValueError(f"Primary panel reference contrast {metric_name} is not seed aligned")
                        _validate_finite_numbers(per_seed, f"reference_contrasts.{reference_arm_id}.{split}.{mode}.{criterion}.{metric_name}.per_seed")
                        _require_finite_number(metric_payload, "mean", prefix=f"reference_contrasts.{reference_arm_id}.{split}.{mode}.{criterion}.{metric_name}")
                        interval = metric_payload.get("paired_bootstrap_95_ci")
                        if interval is not None:
                            if not isinstance(interval, list) or len(interval) != 2:
                                raise ValueError("Primary panel reference contrast CI must have two values")
                            _validate_finite_numbers(interval, f"reference_contrasts.{reference_arm_id}.{split}.{mode}.{criterion}.{metric_name}.paired_bootstrap_95_ci")

    for split, split_payload in results.items():
        if not isinstance(split, str) or not isinstance(split_payload, Mapping):
            raise ValueError(
                "Multiseed report primary_fixed_prompt.results must map splits to objects"
            )
        for mode in ("prediction_only", "decision_aware"):
            mode_payload = split_payload.get(mode)
            if not isinstance(mode_payload, Mapping):
                raise ValueError(
                    f"Multiseed report primary_fixed_prompt.{split} omits {mode}"
                )
            for criterion in ("predictive", "decision"):
                criterion_payload = mode_payload.get(criterion)
                if not isinstance(criterion_payload, Mapping):
                    raise ValueError(
                        f"Multiseed report primary_fixed_prompt.{split}.{mode} omits {criterion}"
                    )
                settings = criterion_payload.get("selected_predictor_settings_per_seed")
                if not isinstance(settings, list) or len(settings) != len(seeds):
                    raise ValueError(
                        f"Multiseed report primary_fixed_prompt.{split}.{mode}.{criterion} "
                        "settings must align with seeds"
                    )
                candidate_ids = criterion_payload.get(
                    "selected_predictor_candidate_id_per_seed"
                )
                if not isinstance(candidate_ids, list) or len(candidate_ids) != len(seeds):
                    raise ValueError(
                        f"Multiseed report primary_fixed_prompt.{split}.{mode}.{criterion} "
                        "candidate ids must align with seeds"
                    )
                for setting, selected_id in zip(settings, candidate_ids):
                    if not isinstance(selected_id, str) or candidate_id(setting) != selected_id:
                        raise ValueError(
                            f"Multiseed report primary_fixed_prompt.{split}.{mode}.{criterion} "
                            "selected candidate id disagrees with settings"
                        )
                for metric in ("q2_prediction_loss", "q3_decision_regret"):
                    metric_payload = criterion_payload.get(metric)
                    if not isinstance(metric_payload, Mapping):
                        raise ValueError(
                            f"Multiseed report primary_fixed_prompt.{split}.{mode}.{criterion} "
                            f"omits {metric}"
                        )
                    if metric == "q2_prediction_loss" and metric_payload.get(
                        "metric", panel_metric
                    ) != panel_metric:
                        raise ValueError(
                            "Primary panel prediction metric disagrees with panel metadata"
                        )
                    per_seed = metric_payload.get("per_seed")
                    if not isinstance(per_seed, list) or len(per_seed) != len(seeds):
                        raise ValueError(
                            f"Multiseed report primary_fixed_prompt.{split}.{mode}.{criterion}.{metric} "
                            "must align with seeds"
                        )
                    _validate_finite_numbers(
                        per_seed,
                        f"primary_fixed_prompt.{split}.{mode}.{criterion}.{metric}.per_seed",
                    )
                    _require_finite_number(
                        metric_payload,
                        "mean",
                        prefix=f"primary_fixed_prompt.{split}.{mode}.{criterion}.{metric}",
                    )
        contrast = split_payload.get("paired_mode_contrast")
        if not isinstance(contrast, Mapping):
            raise ValueError(
                f"Multiseed report primary_fixed_prompt.{split} omits paired_mode_contrast"
            )
        for contrast_name in (
            "decision_aware_minus_prediction_only_q2_prediction_loss",
            "decision_aware_minus_prediction_only_q3_decision_regret",
        ):
            contrast_payload = contrast.get(contrast_name)
            if not isinstance(contrast_payload, Mapping):
                raise ValueError(
                    f"Multiseed report primary_fixed_prompt.{split} omits {contrast_name}"
                )
            per_seed = contrast_payload.get("per_seed")
            if not isinstance(per_seed, list) or len(per_seed) != len(seeds):
                raise ValueError(
                    f"Multiseed report primary_fixed_prompt.{split}.{contrast_name} "
                    "must align with seeds"
                )
            _validate_finite_numbers(
                per_seed,
                f"primary_fixed_prompt.{split}.{contrast_name}.per_seed",
            )
            _require_finite_number(
                contrast_payload,
                "mean",
                prefix=f"primary_fixed_prompt.{split}.{contrast_name}",
            )
            interval = contrast_payload.get("paired_bootstrap_95_ci")
            if interval is not None:
                if not isinstance(interval, list) or len(interval) != 2:
                    raise ValueError(
                        f"Multiseed report primary_fixed_prompt.{split}.{contrast_name} "
                        "bootstrap interval must have two values"
                    )
                _validate_finite_numbers(
                    interval,
                    f"primary_fixed_prompt.{split}.{contrast_name}.paired_bootstrap_95_ci",
                )

    if top_level_results is not None or arm_provenance is not None:
        _validate_primary_top_level_bindings(
            panel=panel,
            seeds=seeds,
            panel_results=results,
            top_level_results=top_level_results,
            arm_provenance=arm_provenance,
        )


def _validate_primary_top_level_bindings(
    *,
    panel: Mapping[str, Any],
    seeds: list[int],
    panel_results: Mapping[str, Any],
    top_level_results: Mapping[str, Any] | None,
    arm_provenance: Mapping[str, Any] | None,
) -> None:
    """Bind a primary panel to the scored arms in its enclosing report.

    Standalone panel tests call ``_validate_primary_fixed_prompt_panel`` without
    an enclosing report.  A full ``MultiSeedReport`` has both top-level objects,
    so every primary arm must be present there and its ordered identity must
    agree with the recorded per-instance arrays and provenance digest.
    """

    if not isinstance(top_level_results, Mapping) or not isinstance(
        arm_provenance, Mapping
    ):
        raise ValueError(
            "Primary panel validation requires enclosing top-level results and "
            "arm_provenance"
        )
    instance_identity = panel.get("instance_identity")
    mode_arm_ids = panel.get("mode_arm_ids")
    mode_settings = panel.get("mode_settings")
    if not isinstance(instance_identity, Mapping) or not isinstance(
        mode_arm_ids, Mapping
    ) or not isinstance(mode_settings, Mapping):
        raise ValueError("Primary panel is missing identity or mode provenance")

    primary_arm_ids = set(instance_identity)
    missing_results = sorted(primary_arm_ids - set(top_level_results))
    if missing_results:
        raise ValueError(
            "Primary panel arms are missing from top-level results: "
            + ", ".join(missing_results)
        )
    missing_provenance = sorted(primary_arm_ids - set(arm_provenance))
    if missing_provenance:
        raise ValueError(
            "Primary panel arms are missing from top-level arm_provenance: "
            + ", ".join(missing_provenance)
        )

    expected_splits = set(panel_results)
    for arm_id in sorted(primary_arm_ids):
        top_arm_results = top_level_results[arm_id]
        provenance = arm_provenance[arm_id]
        if not isinstance(top_arm_results, Mapping):
            raise ValueError(
                f"Primary panel top-level results for {arm_id!r} must be an object"
            )
        if not isinstance(provenance, Mapping):
            raise ValueError(
                f"Primary panel top-level arm_provenance for {arm_id!r} must be an object"
            )
        if provenance.get("extractor_id") != arm_id:
            raise ValueError(
                f"Primary panel top-level provenance extractor_id disagrees for {arm_id!r}"
            )
        if provenance.get("seeds") != seeds:
            raise ValueError(
                f"Primary panel top-level provenance seeds disagree for {arm_id!r}"
            )
        provenance_splits = provenance.get("splits")
        if not isinstance(provenance_splits, Mapping):
            raise ValueError(
                f"Primary panel top-level provenance omits splits for {arm_id!r}"
            )
        missing_result_splits = sorted(expected_splits - set(top_arm_results))
        if missing_result_splits:
            raise ValueError(
                f"Primary panel top-level results for {arm_id!r} omit splits: "
                + ", ".join(missing_result_splits)
            )
        missing_provenance_splits = sorted(expected_splits - set(provenance_splits))
        if missing_provenance_splits:
            raise ValueError(
                f"Primary panel top-level provenance for {arm_id!r} omits splits: "
                + ", ".join(missing_provenance_splits)
            )

        for mode in ("prediction_only", "decision_aware"):
            if mode_arm_ids.get(mode) != arm_id:
                continue
            identity = provenance.get("identity")
            setting = mode_settings.get(mode)
            if not isinstance(identity, Mapping) or not isinstance(setting, Mapping):
                raise ValueError(
                    f"Primary panel top-level mode provenance is malformed for {arm_id!r}"
                )
            observed_mode = identity.get(
                "pairing_prompt_mode", identity.get("prompt_mode")
            )
            if observed_mode != setting.get("prompt_mode"):
                raise ValueError(
                    f"Primary panel top-level provenance prompt mode disagrees for {arm_id!r}"
                )
            if identity.get("prompt_version") != "evidence_neutral_v1":
                raise ValueError(
                    f"Primary panel top-level provenance prompt version disagrees for {arm_id!r}"
                )

        for split in sorted(expected_splits):
            identity_records = instance_identity[arm_id][split]
            top_split = top_arm_results[split]
            provenance_split = provenance_splits[split]
            if not isinstance(top_split, Mapping) or not isinstance(
                provenance_split, Mapping
            ):
                raise ValueError(
                    f"Primary panel top-level split binding is malformed for "
                    f"{arm_id}/{split}"
                )
            if not isinstance(identity_records, list) or len(identity_records) != len(seeds):
                raise ValueError(
                    f"Primary panel identity records are not seed aligned for "
                    f"{arm_id}/{split}"
                )
            ids_by_seed: list[list[str]] = []
            for seed_index, identity_record in enumerate(identity_records):
                ids = identity_record.get("instance_ids") if isinstance(identity_record, Mapping) else None
                if not isinstance(ids, list):
                    raise ValueError(
                        f"Primary panel identity record is malformed for "
                        f"{arm_id}/{split}/{seed_index}"
                    )
                ids_by_seed.append(ids)

            expected_counts = [len(ids) for ids in ids_by_seed]
            if provenance_split.get("instance_counts") != expected_counts:
                raise ValueError(
                    f"Primary panel top-level instance counts disagree for "
                    f"{arm_id}/{split}"
                )
            digest_payload = json.dumps(
                ids_by_seed, sort_keys=False, separators=(",", ":")
            )
            expected_digest = "sha256:" + hashlib.sha256(
                digest_payload.encode("utf-8")
            ).hexdigest()
            if provenance_split.get("instance_id_digest") != expected_digest:
                raise ValueError(
                    f"Primary panel top-level instance digest disagrees for "
                    f"{arm_id}/{split}"
                )

            per_instance_regret = top_split.get("per_instance_regret")
            document_groups = top_split.get("per_instance_document_group")
            prediction = top_split.get("prediction")
            selection_criteria = top_split.get("selection_criteria")
            if not isinstance(per_instance_regret, list) or len(per_instance_regret) != len(seeds):
                raise ValueError(
                    f"Primary panel top-level regret arrays are not seed aligned for "
                    f"{arm_id}/{split}"
                )
            if not isinstance(document_groups, list) or len(document_groups) != len(seeds):
                raise ValueError(
                    f"Primary panel top-level document groups are missing for "
                    f"{arm_id}/{split}"
                )
            if not isinstance(prediction, Mapping):
                raise ValueError(
                    f"Primary panel top-level prediction results are missing for "
                    f"{arm_id}/{split}"
                )
            prediction_losses = prediction.get("per_instance_loss")
            if not isinstance(prediction_losses, list) or len(prediction_losses) != len(seeds):
                raise ValueError(
                    f"Primary panel top-level prediction arrays are not seed aligned for "
                    f"{arm_id}/{split}"
                )
            if not isinstance(selection_criteria, Mapping):
                raise ValueError(
                    f"Primary panel top-level criterion results are missing for "
                    f"{arm_id}/{split}"
                )
            for seed_index, ids in enumerate(ids_by_seed):
                for field, values in (
                    ("per_instance_regret", per_instance_regret[seed_index]),
                    ("per_instance_document_group", document_groups[seed_index]),
                    ("prediction.per_instance_loss", prediction_losses[seed_index]),
                ):
                    if not isinstance(values, list) or len(values) != len(ids):
                        raise ValueError(
                            f"Primary panel top-level {field} length disagrees for "
                            f"{arm_id}/{split}/{seed_index}"
                        )
                for criterion in ("predictive", "decision"):
                    criterion_payload = selection_criteria.get(criterion)
                    if not isinstance(criterion_payload, Mapping):
                        raise ValueError(
                            f"Primary panel top-level {criterion} results are missing for "
                            f"{arm_id}/{split}"
                        )
                    for field in (
                        "per_instance_test_regret",
                        "per_instance_test_prediction_loss",
                    ):
                        values_by_seed = criterion_payload.get(field)
                        if (
                            not isinstance(values_by_seed, list)
                            or len(values_by_seed) != len(seeds)
                            or not isinstance(values_by_seed[seed_index], list)
                            or len(values_by_seed[seed_index]) != len(ids)
                        ):
                            raise ValueError(
                                f"Primary panel top-level {criterion}.{field} length "
                                f"disagrees for {arm_id}/{split}/{seed_index}"
                            )


def _validate_finite_numbers(values: list[Any], field: str) -> None:
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(float(value))
        for value in values
    ):
        raise ValueError(f"Multiseed report field {field!r} must contain finite numbers")


def build_multiseed_report(payload: dict[str, Any]) -> MultiSeedReport:
    """Add the current version marker and validate a newly generated report."""

    versioned = {"schema_version": MULTISEED_REPORT_SCHEMA_VERSION, **payload}
    return MultiSeedReport.from_dict(versioned)


def _require_mapping(payload: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    value = payload.get(field)
    if not isinstance(value, Mapping):
        raise ValueError(f"Multiseed report requires object field {field!r}")
    return value


def _require_list(payload: Mapping[str, Any], field: str) -> list[Any]:
    value = payload.get(field)
    if not isinstance(value, list):
        raise ValueError(f"Multiseed report requires array field {field!r}")
    return value


def _require_list_of_ints(payload: Mapping[str, Any], field: str) -> None:
    values = _require_list(payload, field)
    if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
        raise ValueError(f"Multiseed report field {field!r} must contain integers")


def _require_string(payload: Mapping[str, Any], field: str) -> None:
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Multiseed report requires non-empty string field {field!r}")


def _require_int(payload: Mapping[str, Any], field: str) -> None:
    value = payload.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Multiseed report requires integer field {field!r}")


def _require_arm_provenance(
    payload: Mapping[str, Any], results: Mapping[str, Any]
) -> None:
    """Validate that every reported arm states what produced it.

    Each arm records its extractor type and configuration identity, the seeds it
    ran, and per split the per-seed instance counts and the digest of the
    ordered instance ids its per-instance arrays are aligned to. A
    ``shuffled_text`` arm additionally records the extractor it wraps, the
    shuffle seed, and the split each permutation was drawn within.

    Validation covers the shape of that record only. Whether the recorded
    identities, seeds, instances, and shuffled split actually pair a probe with
    its control is the conformance gate's judgement, not the loader's, so a
    forged pairing loads and is then reported as an unauditable contrast.
    """

    provenance = payload.get("arm_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError(
            "Multiseed report predates provenance recording: required object "
            f"field 'arm_provenance' is absent. {_PROVENANCE_GUIDANCE}"
        )
    missing = sorted(set(results) - set(provenance))
    if missing:
        raise ValueError(
            "Multiseed report records no arm_provenance for "
            f"{', '.join(missing)}. {_PROVENANCE_GUIDANCE}"
        )
    for arm, entry in provenance.items():
        if not isinstance(arm, str) or not isinstance(entry, Mapping):
            raise ValueError("Multiseed report arm_provenance must map string arms to objects")
        _require_string(entry, "extractor")
        _require_string(entry, "extractor_id")
        _require_mapping(entry, "identity")
        _require_list_of_ints(entry, "seeds")
        splits = _require_mapping(entry, "splits")
        shuffled = entry.get("extractor") == SHUFFLED_EXTRACTOR_TYPE
        if shuffled:
            wrapped = _require_mapping(entry, "wrapped_extractor")
            _require_string(wrapped, "extractor")
            _require_string(wrapped, "extractor_id")
            _require_mapping(wrapped, "identity")
            _require_int(entry, "shuffle_seed")
        reported_splits = results.get(arm)
        if isinstance(reported_splits, Mapping):
            for split in reported_splits:
                if split not in splits:
                    raise ValueError(
                        f"Multiseed report arm_provenance for {arm!r} omits split {split!r}"
                    )
        for split, record in splits.items():
            if not isinstance(split, str) or not isinstance(record, Mapping):
                raise ValueError(
                    "Multiseed report arm_provenance splits must map string splits to objects"
                )
            _require_list_of_ints(record, "instance_counts")
            _require_string(record, "instance_id_digest")
            if shuffled:
                _require_string(record, "shuffled_within_split")
                _require_int(record, "split_permutation_seed")
