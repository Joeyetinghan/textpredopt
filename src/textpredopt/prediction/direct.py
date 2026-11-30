"""Direct LLM prediction arms.

This module is deliberately separate from ``representations``.  A semantic
extractor turns documents into features and a conventional predictor learns a
mapping from those features to a target.  A direct arm sends the eligible
documents and anchor-time structured inputs to a model and receives the
target prediction itself.  No semantic feature payload is produced.

The public surface is intentionally small:

``build_direct_predictor``
    Construct an arm from a JSON config mapping.
``DirectLLMPredictor.predict_instance``
    Make one request and return an auditable result.  A failed result contains
    no forecast records.
``DirectLLMPredictor.predict_split``
    Return ordinary ``PredictionRecord`` objects for an optimizer after
    checking that every requested instance succeeded.
``DirectLLMPredictor.select``
    Select prompt/settings on validation only.  Training is used only to build
    explicitly enabled demonstrations.

The implementation uses the existing hosted clients and the isolated CLI
runner.  The fake provider is a deterministic, offline fixture backend for
configuration and unit tests; it is not an evaluation model.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from textpredopt.compat import dataclass, field
from textpredopt.eval.decision_metrics import event_weighted_mean
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.harness.schemas import Instance, PredictionRecord
from textpredopt.representations.cache import (
    LEGACY_CACHE_ROOT,
    CacheEntry,
    CacheStore,
)
from textpredopt.representations.cli_json import (
    CliJsonExtractor,
    _claude_output_metadata,
    _codex_output_metadata,
    _gemini_output_metadata,
)
from textpredopt.representations.hosted import (
    HostedResponseError,
    create_hosted_client,
    hosted_request_identity,
)
from textpredopt.representations.json_utils import (
    NonFiniteJSONError,
    ensure_finite_json,
    strict_json_loads,
)
from textpredopt.representations.decision_context import (
    display_anchor_inputs,
    optimization_context,
)
from textpredopt.representations.stocknet_public_view import (
    stocknet_public_view_profile,
)
from textpredopt.representations.prompt_core import normalize_task
from textpredopt.representations.prompt_templates import (
    FAIR_GRID_PROFILE,
    REGISTERED_PROMPT_SETTING_IDS,
    direct_fix_v1_enabled,
    prompt_layout_v1_enabled,
    prompt_setting_digest,
    split_prompt_revision,
    render_registered_prompt_setting,
)
from textpredopt.prediction.output_domains import (
    SHARED_TARGET_DOMAIN_SCHEMA_SUFFIX,
    TargetDomainPolicy,
    project_prediction_matrix,
    resolve_target_domain_policy,
)
from textpredopt.prediction.direct_feature_policy_v2 import (
    DIRECT_INFORMATION_CONTRACT,
    DirectFeaturePolicyState,
    direct_anchor_input_v2,
    fit_direct_feature_policy_state,
    restore_routing_ids,
    routing_sku_ids,
    target_ordinals,
)


DIRECT_SCHEMA_VERSION = "direct_prediction_v1"
"""Version of the direct prediction wire contract."""


# This is an opt-in prompt revision for the DemandShift quantile arm.  The
# wire schema and parser remain the same: the revision only makes the
# cardinality/order/serialization requirements explicit and therefore gets a
# distinct prompt/cache identity.  Historical prompts that omit this version
# retain their byte-compatible behavior.
DEMANDSHIFT_DIRECT_PROMPT_V2 = "demandshift_direct_quantiles_v2"
"""Versioned DemandShift direct prompt with an explicit quantile self-check."""


# ``None`` deliberately means the historical direct input contract.  Keeping
# the legacy value implicit preserves request/cache identities for existing
# configs; a new primary config opts into the fitted information contract
# explicitly so removing ``anchor_date`` cannot reuse an old response.
LEGACY_INFORMATION_CONTRACT = "direct_anchor_v1"
FITTED_INFORMATION_CONTRACT = "fitted_anchor_v1"
_INFORMATION_CONTRACTS = frozenset(
    {LEGACY_INFORMATION_CONTRACT, FITTED_INFORMATION_CONTRACT, DIRECT_INFORMATION_CONTRACT}
)


def canonical_information_contract(value: Any | None) -> str | None:
    """Normalize an optional direct input contract.

    Historical direct configs omit this key and retain their original
    ``anchor_date``-inclusive payload.  The explicit fitted contract mirrors
    the fitted feature input boundary by excluding date-valued anchor fields.
    """

    if value is None or str(value).strip() == "":
        return None
    normalized = str(value).strip().lower().replace("-", "_")
    if normalized not in _INFORMATION_CONTRACTS:
        raise ValueError(
            "Unsupported direct information_contract; choose "
            f"{LEGACY_INFORMATION_CONTRACT!r}, {FITTED_INFORMATION_CONTRACT!r}, "
            f"or {DIRECT_INFORMATION_CONTRACT!r}"
        )
    return normalized


def _response_id_field(information_contract: str | None) -> str:
    """Return the model-visible response join field for an input contract."""

    return (
        "target_ordinal"
        if canonical_information_contract(information_contract) == DIRECT_INFORMATION_CONTRACT
        else "sku_id"
    )


# Binary event tasks have a separate, explicit probability wire contract.  The
# legacy direct path remains quantile based when ``prediction_kind`` is omitted
# (all historical configs therefore retain their existing schema and IDs).
BINARY_PROBABILITY_KIND = "binary_probability"
LEGACY_QUANTILE_KIND = "quantile"
BINARY_PROBABILITY_TASKS = frozenset({"timemmd_energy", "cyberpatch"})
BINARY_PROBABILITY_SCHEMA_VERSIONS = {
    "timemmd_energy": "timemmd_energy_binary_probability_direct_v1",
    "cyberpatch": "cyberpatch_binary_probability_direct_v1",
}

_BINARY_EVENT_DESCRIPTIONS = {
    "timemmd_energy": (
        "the next weekly price rise exceeds the one-week carrying-cost "
        "threshold"
    ),
    "cyberpatch": (
        "the anchored CVE is added to CISA's Known Exploited Vulnerabilities "
        "catalogue"
    ),
}


# The ordinary unsigned predictor grid has three regularization values crossed
# with two target transforms.  Direct arms have no fitted predictor or feature
# width to tune, so their prompt/decoding settings get the same six candidate
# slots.  Keeping this as a named contract prevents a direct arm from silently
# inheriting the twelve-slot TF-IDF grid.
DIRECT_CANDIDATE_BUDGET = 6
"""Maximum prompt/settings candidates evaluated by one direct arm."""


DIRECT_PROMPT_MODES: tuple[str, str] = ("prediction_only", "decision_aware")
"""Prompt modes that form the paired direct treatment contrast."""


_DIRECT_EVALUATION_SPLITS = frozenset(
    split for split in VALID_SPLITS if split != "train"
)
"""Splits on which a direct model may request a forecast.

Direct selection has one separate, stricter boundary (``train`` for fitting
and ``val`` for scoring).  A model request may therefore target validation or
one of the registered test/diagnostic splits, but it must never target the
training split or an ad-hoc split name that could bypass the harness split
contract.
"""

_DIRECT_HELDOUT_SPLITS = frozenset(
    split for split in VALID_SPLITS if split.startswith("test")
)


def validate_direct_evaluation_splits(splits: Sequence[str]) -> list[str]:
    """Validate the held-out split list declared by a direct experiment.

    ``val`` is reserved for validation-only candidate selection and is
    materialized by the runner automatically.  A direct experiment's
    ``evaluation_splits`` therefore may contain only registered ``test*``
    splits; duplicate declarations are rejected rather than silently collapsed,
    and this check runs before a provider is asked to build any rows.
    """

    if isinstance(splits, (str, bytes, bytearray)):
        raise ValueError(
            "Direct experiments must declare evaluation_splits as a sequence "
            "of held-out test splits"
        )
    values = [str(split) for split in splits]
    if not values:
        raise ValueError("Direct experiments must declare at least one evaluation split")
    invalid = [split for split in values if split not in _DIRECT_HELDOUT_SPLITS]
    if invalid:
        allowed = ", ".join(sorted(_DIRECT_HELDOUT_SPLITS))
        raise ValueError(
            "Direct experiments may evaluate only registered held-out test "
            f"splits ({allowed}); invalid={invalid!r}"
        )
    duplicates: list[str] = []
    seen: set[str] = set()
    for split in values:
        if split in seen and split not in duplicates:
            duplicates.append(split)
        seen.add(split)
    if duplicates:
        raise ValueError(
            "Direct experiments must declare each evaluation split at most once; "
            f"duplicates={duplicates!r}"
        )
    return values


def _validate_direct_request_split(split: Any) -> str:
    """Validate the split boundary before assembling a prompt or cache key."""

    if not isinstance(split, str) or split not in VALID_SPLITS:
        allowed = ", ".join(sorted(_DIRECT_EVALUATION_SPLITS))
        raise ValueError(
            "Direct model requests require one registered evaluation split "
            f"({allowed}); received {split!r}"
        )
    if split == "train":
        raise ValueError("Direct model requests are not made for the training split")
    return split


def _validate_direct_phase(split: str, phase: str | None) -> str:
    """Bind the trace phase to the split that produced the request."""

    expected = "validation" if split == "val" else "test"
    if phase is None:
        return expected
    normalized = str(phase).strip().lower()
    if normalized not in {"validation", "test"}:
        raise ValueError(
            "Direct prediction phase must be 'validation' or 'test'; "
            f"received {phase!r}"
        )
    if normalized != expected:
        raise ValueError(
            f"Direct prediction phase {normalized!r} is incompatible with "
            f"split {split!r}; expected {expected!r}"
        )
    return normalized


class DirectPredictionError(RuntimeError):
    """Base error for a direct arm that cannot produce a valid forecast."""


class DirectRuntimeBlocked(DirectPredictionError):
    """Raised when an experiment explicitly disables direct requests."""


class DirectLeakageError(ValueError):
    """Raised when an input contains a target or oracle field."""


class DirectCacheMiss(DirectPredictionError):
    """Raised when read-only mode has no response for a direct request."""


class DirectPredictionFailure(DirectPredictionError):
    """Raised when one or more direct responses cannot be used as forecasts."""

    def __init__(self, results: Sequence["DirectPredictionResult"]) -> None:
        safe_results: list[DirectPredictionResult] = []
        for index, result in enumerate(results):
            if normalize_task(result.task) != "stocknet_portfolio":
                safe_results.append(result)
                continue
            # An exception is a diagnostic surface.  Keep the normal
            # DirectPredictionResult returned by predict_instance untouched
            # for private joins/scoring, but give StockNet callers a redacted
            # failure snapshot that cannot serialize IDs, model output, or
            # provider evidence through ``exc.results``.
            safe_result = copy.copy(result)
            safe_result.instance_id = f"stocknet-result-{index:04d}"
            safe_result.cache_key = "redacted"
            safe_result.request_identity_sha256 = "redacted"
            safe_result.prediction_records = []
            safe_result.output = None
            safe_result.raw_output = None
            safe_result.trace = {
                "privacy_redaction_version": "stocknet_direct_failure_result_v1",
                "parse_ok": bool(result.parse_ok),
                "status": "ok" if result.parse_ok else "failed",
            }
            safe_result.failure_class = (
                result.failure_class
                if result.failure_class
                in {
                    "sandbox_configuration",
                    "credential_handoff",
                    "timeout",
                    "cache",
                    "parse",
                    "provider",
                    "unknown",
                }
                else (None if result.parse_ok else "unknown")
            )
            safe_result.error = (
                None if result.parse_ok else "StockNet direct result details omitted"
            )
            safe_result.response_evidence = None
            safe_result.projected_output = None
            safe_results.append(safe_result)
        failures = [result for result in safe_results if not result.parse_ok]
        details = "; ".join(
            f"failure {index}: {result.failure_class or 'unknown'}"
            for index, result in enumerate(failures)
        )
        super().__init__(f"Direct prediction failed for {len(failures)} instance(s): {details}")
        self.results = safe_results


@dataclass(frozen=True, slots=True)
class _TaskContract:
    """Output and input contract for one registered task."""

    task: str
    schema_version: str
    minimum: float
    maximum: float
    context_fields: frozenset[str]
    sku_fields: frozenset[str]
    sku_prefixes: tuple[str, ...] = ()


_CONTRACTS: dict[str, _TaskContract] = {
    "demandshift_inventory": _TaskContract(
        task="demandshift_inventory",
        schema_version="demandshift_inventory_direct_v1",
        minimum=0.0,
        maximum=1_000_000.0,
        context_fields=frozenset(
            {
                "task_type",
                "anchor_date",
                "region",
                "season_week",
            }
        ),
        sku_fields=frozenset(
            {
                "sku_id",
                "category",
                "base_demand",
                "lagged_sales_mean",
                "lagged_sales_std",
                "margin",
                "price",
                "promo_flag",
                "region_bucket",
                "season_week",
                "store_index",
                "unit_cost",
            }
        ),
    ),
    "timemmd_energy": _TaskContract(
        task="timemmd_energy",
        schema_version="timemmd_energy_direct_v1",
        minimum=0.0,
        maximum=1.0,
        context_fields=frozenset(
            {
                "task_type",
                "anchor_date",
                "anchor_week_start",
                "horizon_weeks",
                "holding_cost_rate",
                "num_text_docs",
                "month",
                "week_of_year",
                "is_summer_driving_season",
            }
        ),
        sku_fields=frozenset(
            {
                "sku_id",
                "price",
                "price_mean",
                "price_std",
                "holding_cost",
                "consumption_units",
                "spread_vs_national",
            }
        ),
        sku_prefixes=("price_lag_", "return_lag_"),
    ),
    "amazon_assortment": _TaskContract(
        task="amazon_assortment",
        schema_version="amazon_assortment_direct_v1",
        minimum=0.0,
        maximum=1_000_000.0,
        context_fields=frozenset(
            {
                "task_type",
                "anchor_date",
                "target_quarter",
                "quarter_of_year",
                "horizon_quarters",
                "demand_scale",
                "num_text_docs",
            }
        ),
        sku_fields=frozenset(
            {
                "sku_id",
                "history_listing_age_quarters",
                "history_reviews_to_anchor",
                "history_mean_rating_to_anchor",
                "history_prior_quarter_reviews",
                "history_prior_year_reviews",
                "history_prior_quarter_mean_rating",
                "history_prior_quarter_share_five_star",
                "history_prior_quarter_share_low_star",
                "history_prior_quarter_mean_helpful_votes",
            }
        ),
        sku_prefixes=("history_demand_lag_",),
    ),
    "cyberpatch": _TaskContract(
        task="cyberpatch",
        schema_version="cyberpatch_direct_v1",
        minimum=0.0,
        maximum=1.0,
        context_fields=frozenset(
            {
                "task_type",
                "anchor_date",
                "horizon_days",
            }
        ),
        sku_fields=frozenset(
            {
                "sku_id",
                "cvss_base_score",
                "cvss_attack_vector",
                "cvss_attack_complexity",
                "cvss_privileges_required",
                "cvss_user_interaction",
                "cwe_id",
                "has_cwe",
                "published_age_days",
                "epss_at_anchor",
                "epss_percentile_at_anchor",
                "epss_feature_date",
                "missing_epss",
                "missing_cvss",
            }
        ),
    ),
    "stocknet_portfolio": _TaskContract(
        task="stocknet_portfolio",
        schema_version="stocknet_portfolio_direct_v1",
        minimum=-1.0,
        maximum=1.0,
        context_fields=frozenset(
            {
                "task_type",
                "horizon_days",
                "target_weekday",
                "num_text_docs",
            }
        ),
        sku_fields=frozenset(
            {
                "sku_id",
                "sector",
                "realized_volatility_20",
                "return_lag_1",
                "return_lag_5",
                "return_lag_20",
                "volume_zscore_20",
            }
        ),
        # The registered rolling cell fixes the volatility window at 20
        # trading days.  Keep this field exact: a future/extra
        # ``realized_volatility_*`` name must never become eligible merely
        # because it shares a prefix with the anchor-time feature.
        sku_prefixes=("volume_zscore_",),
    ),
}


_TASK_ALIASES = {
    "demandshift": "demandshift_inventory",
    "demandshift_inventory": "demandshift_inventory",
    "demandshift_inventory_v1": "demandshift_inventory",
    "demandshift_inventory_v2": "demandshift_inventory",
    "timemmd": "timemmd_energy",
    "timemmd_energy": "timemmd_energy",
    "timemmd_energy_v1": "timemmd_energy",
    "amazon": "amazon_assortment",
    "amazon_assortment": "amazon_assortment",
    "amazon_reviews": "amazon_assortment",
    "amazon_reviews_v1": "amazon_assortment",
    "cyber": "cyberpatch",
    "cyberpatch": "cyberpatch",
    "cyberactwait": "cyberpatch",
    "cyberactwait_v1": "cyberpatch",
    "stocknet": "stocknet_portfolio",
    "stocknet_portfolio": "stocknet_portfolio",
    "stocknet_portfolio_continuous_v1": "stocknet_portfolio",
}


# These names are target/oracle values.  ``target_quarter`` and
# ``target_weekday`` are deliberately absent: they are anchor-known calendar
# context in the adapters, whereas the target *value* is never in the prompt.
_FORBIDDEN_KEY_PARTS = (
    "realized_demand",
    "realized_return",
    "realized_verified_reviews",
    "realized_risk_event",
    "outcome",
    "target_value",
    "oracle_quantile",
    "oracle",
    "kev_date",
    "price_at_target",
    "close_to_close_return",
    "target_start",
    "target_end",
    "label_value",
)

_FORBIDDEN_EXACT_KEYS = frozenset(
    {
        "action",
        "actions",
        "order",
        "orders",
        "solution",
        "solutions",
        "oracle_action",
        "oracle_actions",
    }
)


def canonical_task(task: str) -> str:
    """Normalize a direct arm task and reject unknown contracts."""

    key = str(task).strip().lower().replace("-", "_")
    # Reuse the representation registry for aliases it already knows, then
    # apply the direct arm's stricter contract registry.
    try:
        key = normalize_task(key)
    except ValueError:
        key = _TASK_ALIASES.get(key, key)
    key = _TASK_ALIASES.get(key, key)
    if key not in _CONTRACTS:
        raise ValueError(
            f"Unsupported direct prediction task {task!r}; choose one of "
            f"{', '.join(sorted(_CONTRACTS))}"
        )
    return key


def direct_contract(task: str) -> _TaskContract:
    """Return the immutable task contract used by prompts and validation."""

    return _CONTRACTS[canonical_task(task)]


def _context_fields_for_information_contract(
    contract: _TaskContract, information_contract: str | None
) -> frozenset[str]:
    """Return the allowlisted context fields for the selected input boundary."""

    effective = (
        canonical_information_contract(information_contract)
        or LEGACY_INFORMATION_CONTRACT
    )
    if effective == FITTED_INFORMATION_CONTRACT:
        # Fitted feature construction drops date-valued string fields.  The
        # direct primary arm follows that same boundary while retaining the
        # legacy contract as the default for historical cache compatibility.
        return contract.context_fields - frozenset({"anchor_date"})
    return contract.context_fields


def canonical_prediction_kind(value: Any | None) -> str:
    """Normalize the opt-in direct output kind.

    Existing direct configs do not declare a kind and are intentionally mapped
    to the historical quantile contract.  A distinct canonical value is used
    in request/cache identities so a probability request can never reuse a
    quantile response.
    """

    if value is None or str(value).strip() == "":
        return LEGACY_QUANTILE_KIND
    kind = str(value).strip().lower().replace("-", "_")
    if kind in {"quantile", "quantiles", "direct_quantile", "direct_quantiles"}:
        return LEGACY_QUANTILE_KIND
    if kind in {BINARY_PROBABILITY_KIND, "probability", "binary_prob"}:
        return BINARY_PROBABILITY_KIND
    raise ValueError(
        "Unsupported direct prediction_kind; choose 'quantile' or "
        "'binary_probability'"
    )


def _infer_prediction_kind_from_schema(schema: Mapping[str, Any]) -> str:
    """Infer the output kind for callers passing an explicit JSON schema."""

    try:
        properties = schema["properties"]["predictions"]["items"]["properties"]
    except (KeyError, TypeError):
        return LEGACY_QUANTILE_KIND
    if isinstance(properties, Mapping) and "probability" in properties:
        return BINARY_PROBABILITY_KIND
    return LEGACY_QUANTILE_KIND


def _response_id_field_from_schema(schema: Mapping[str, Any]) -> str:
    """Return the model-visible row identifier declared by ``schema``.

    The historical direct wire contract names rows with ``sku_id``.  The
    opt-in fitted-anchor contract deliberately replaces that routing identity
    with opaque ``target_ordinal`` values.  Prompt wording must follow the
    schema that is actually sent to the model; hard-coding the historical name
    here would make the fitted v2 contract internally inconsistent.
    """

    try:
        properties = schema["properties"]["predictions"]["items"]["properties"]
    except (KeyError, TypeError):
        raise ValueError("Direct schema does not declare prediction row properties")
    if not isinstance(properties, Mapping):
        raise ValueError("Direct schema prediction row properties must be a mapping")
    fields = [field for field in ("target_ordinal", "sku_id") if field in properties]
    if len(fields) != 1:
        raise ValueError(
            "Direct schema must declare exactly one response identifier: "
            "target_ordinal or sku_id"
        )
    return fields[0]


def direct_row_ids(
    instance: Instance, *, information_contract: str | None = None
) -> list[str]:
    """Return the row identifiers the model must echo, in request order.

    These are the opaque ``t0..tn-1`` ordinals under the fitted_anchor_v2
    contract and the ``sku_id`` values (for example ``ASIN@quarter``) otherwise.
    """

    if canonical_information_contract(information_contract) == DIRECT_INFORMATION_CONTRACT:
        return list(target_ordinals(instance))
    return _target_ids(instance)


def direct_instance_schema(
    base_schema: Mapping[str, Any], row_ids: Sequence[str]
) -> dict[str, Any]:
    """Return ``base_schema`` narrowed to one instance (``direct_fix_v1``).

    ``predictions`` gets ``minItems == maxItems == len(row_ids)`` and the row
    identifier becomes a string enum over ``row_ids``, so constrained decoding
    rejects a wrong row count and an identifier that is not on the list.  JSON
    Schema cannot also forbid a repeated identifier; the output validator does.
    """

    ids = [str(value) for value in row_ids]
    if not ids:
        raise ValueError("direct_instance_schema requires at least one row id")
    if len(set(ids)) != len(ids):
        raise ValueError("direct_instance_schema row ids must be unique")
    schema = copy.deepcopy(dict(base_schema))
    id_field = _response_id_field_from_schema(schema)
    rows = schema["properties"]["predictions"]
    rows["minItems"] = len(ids)
    rows["maxItems"] = len(ids)
    rows["items"]["properties"][id_field] = {"type": "string", "enum": ids}
    return schema


_DIRECT_FIX_V1_BLOCK = (
    "Row requirements:\n"
    "Return exactly <<ROW_COUNT>> prediction rows, one for each identifier "
    "listed below, in the listed order. Copy every <<ROW_ID_FIELD>> exactly as "
    "written, character for character, including any suffix or separator. Do "
    "not shorten, add, rename, or repeat an identifier, and do not add rows.\n"
    "Row identifiers JSON:\n<<ROW_IDENTIFIERS_JSON>>\n"
)

_DIRECT_FIX_V1_QUANTILE_ORDER = (
    "Quantile order (required): the 10th percentile is below the median and "
    "the median is below the 90th percentile, so every row must have "
    "q10 <= q50 <= q90, with q10 the smallest of the three numbers and q90 "
    "the largest. For each row, first choose three numbers, then write the "
    "smallest as q10, the middle one as q50, and the largest as q90. A row "
    "with q10 > q50 or q50 > q90 is invalid. If you are unsure about the "
    "spread, repeat the same number for neighbouring quantiles.\n"
)


def _fill_direct_fix_v1(
    text: str, *, row_ids: Sequence[str], id_field: str
) -> str:
    return (
        text.replace("<<ROW_COUNT>>", str(len(row_ids)))
        .replace("<<ROW_ID_FIELD>>", id_field)
        .replace("<<ROW_IDENTIFIERS_JSON>>", _canonical_json(list(row_ids)))
    )


def _binary_event_description(
    task: str,
    anchor_context: Mapping[str, Any] | None = None,
    *,
    strict_v2_context: bool = False,
) -> str:
    """Render the registered event and its task-declared horizon.

    The historical direct contract keeps its established one-week/180-day
    defaults.  The fitted-anchor-v2 contract carries flattened context keys
    with a ``context.`` namespace; silently falling back there would let a
    prompt describe a different event from the source materializer, so v2
    requires and validates the namespaced horizon.
    """

    normalized_task = canonical_task(task)
    description = _BINARY_EVENT_DESCRIPTIONS.get(normalized_task)
    if description is None:
        raise ValueError(f"No binary event description for task {normalized_task!r}")
    context = dict(anchor_context or {})
    if normalized_task == "timemmd_energy":
        field = "horizon_weeks"
        unit = "week"
        default = 1
    else:
        field = "horizon_days"
        unit = "day"
        default = 180
    context_field = f"context.{field}"
    if strict_v2_context:
        if context_field not in context:
            raise ValueError(
                "fitted_anchor_v2 binary event is missing the task-declared "
                f"{context_field} field"
            )
        horizon = _number(context[context_field], context_field)
        if horizon <= 0.0:
            raise ValueError(
                f"fitted_anchor_v2 {context_field} must be finite and positive"
            )
    else:
        horizon = context.get(field, default)
    # Keep the historical renderer's spelling byte-for-byte for legacy
    # contracts.  Only the strict v2 path normalizes flattened numeric values
    # (which are emitted as floats by the feature policy).
    display_horizon: int | float = horizon
    if strict_v2_context and isinstance(horizon, (int, float)) and float(horizon).is_integer():
        display_horizon = int(horizon)
    preposition = "over" if normalized_task == "timemmd_energy" else "within"
    return f"{description} {preposition} the declared {display_horizon}-{unit} horizon"


def _forecast_statistic_for_kind(kind: str) -> str:
    return "P(Y=1)" if kind == BINARY_PROBABILITY_KIND else "q10/q50/q90"


def _is_binary_probability_task(task: str) -> bool:
    return canonical_task(task) in BINARY_PROBABILITY_TASKS


def _validate_binary_probability_policy(
    task: str, output_policy: TargetDomainPolicy | None
) -> None:
    """Require the shared target policy for the explicit probability branch."""

    if output_policy is None:
        # Standalone schema/validator callers may validate the wire contract
        # before a predictor config is resolved.  The predictor constructor
        # performs the stricter policy requirement before dispatch.
        return
    if output_policy.policy_id != "shared_target_domain_v1":
        raise ValueError(
            "binary_probability direct predictors require "
            "shared_target_domain_v1"
        )
    if output_policy.task != canonical_task(task):
        raise ValueError(
            "binary_probability output policy task does not match direct task"
        )
    if output_policy.target_contract != "binary_event":
        raise ValueError(
            "binary_probability direct predictors require target_contract="
            "'binary_event'"
        )
    if output_policy.lower != 0.0 or output_policy.upper != 1.0:
        raise ValueError(
            "binary_probability direct predictors require shared support [0, 1]"
        )


def _validate_declared_binary_policy_task(
    task: str, config: Mapping[str, Any]
) -> None:
    """Reject a policy/task declaration that disagrees before dispatch.

    ``resolve_target_domain_policy`` receives the predictor task as its
    authoritative task argument.  That is useful for ordinary callers, but a
    binary direct config must fail closed when it also declares a conflicting
    task in the policy block or at the top level; otherwise a provenance
    mismatch could be mistaken for a provider-format failure later.
    """

    declared: list[Any] = []
    if config.get("output_task") is not None:
        declared.append(config.get("output_task"))
    raw_policy = config.get("output_policy")
    if isinstance(raw_policy, Mapping) and raw_policy.get("task") is not None:
        declared.append(raw_policy.get("task"))
    for value in declared:
        normalized = canonical_task(str(value))
        if normalized != task:
            raise ValueError(
                "binary_probability output policy task does not match direct task: "
                f"{normalized!r} != {task!r}"
            )


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _realized_target_value(target: Mapping[str, Any], name: str) -> float:
    """Read the task-neutral scalar used only by validation/demo scoring."""

    for key in (
        "realized_demand",
        "realized_return",
        "realized_verified_reviews",
        "realized_risk_event",
    ):
        if key in target:
            return _number(target[key], name)
    raise ValueError(
        f"{name} has no realized_demand, realized_return, "
        "realized_verified_reviews, or realized_risk_event"
    )


def _key_is_forbidden(key: Any) -> bool:
    lowered = str(key).strip().lower()
    return lowered in _FORBIDDEN_EXACT_KEYS or any(
        part in lowered for part in _FORBIDDEN_KEY_PARTS
    )


def _ensure_no_leakage(value: Any, path: str) -> None:
    """Reject target/oracle keys before an unknown field can be ignored."""

    if isinstance(value, Mapping):
        for key, nested in value.items():
            if _key_is_forbidden(key):
                raise DirectLeakageError(
                    f"Forbidden target/oracle field at {path}.{key}: "
                    "direct prompts cannot contain labels or oracle values"
                )
            _ensure_no_leakage(nested, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, nested in enumerate(value):
            _ensure_no_leakage(nested, f"{path}[{index}]")


_STOCKNET_ANCHOR_VOLATILITY_FIELD = "realized_volatility_20"


def _stocknet_volatility_parent(path: tuple[str | int, ...]) -> bool:
    """Return whether ``path`` is exactly a registered SKU container."""

    return (
        len(path) == 3
        and (
            (path[0] == "structured_covariates" and path[1] == "skus")
            or (path[0] == "direct_input" and path[1] == "targets")
        )
        and isinstance(path[2], int)
    )


def _path_text(path: tuple[str | int, ...]) -> str:
    rendered = ""
    for part in path:
        if isinstance(part, int):
            rendered += f"[{part}]"
        else:
            rendered += f".{part}" if rendered else part
    return rendered


def _ensure_stocknet_volatility_scope(
    value: Any, path: tuple[str | int, ...]
) -> None:
    """Allow StockNet's historical volatility only on a top-level SKU.

    ``_allowed_fields`` intentionally drops unrelated structured fields, but
    silently dropping a second realized-volatility field would make a
    malformed adapter record look valid.  The registered StockNet contract
    has one anchor-time volatility field, so reject every other spelling or
    nested placement before filtering.
    """

    if isinstance(value, Mapping):
        for key, nested in value.items():
            key_text = str(key)
            if key_text.startswith("realized_volatility_") and (
                key_text != _STOCKNET_ANCHOR_VOLATILITY_FIELD
                or not _stocknet_volatility_parent(path)
            ):
                raise DirectLeakageError(
                    f"Unregistered StockNet volatility field at "
                    f"{_path_text(path)}.{key_text}; "
                    "only structured_covariates.skus[*].realized_volatility_20 "
                    "or direct_input.targets[*].realized_volatility_20 is allowed"
                )
            _ensure_stocknet_volatility_scope(nested, path + (key_text,))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, nested in enumerate(value):
            _ensure_stocknet_volatility_scope(nested, path + (index,))


def _json_value(value: Any, path: str) -> Any:
    """Copy primitive anchor inputs while rejecting non-finite numbers."""

    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        number = _number(value, path)
        # Keep integer-looking values as integers to make request identity
        # stable across equivalent adapter records.
        return int(value) if isinstance(value, int) else number
    raise ValueError(f"{path} must be a JSON primitive")


def _allowed_fields(
    mapping: Mapping[str, Any],
    *,
    allowed: frozenset[str],
    prefixes: Sequence[str],
    path: str,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for raw_key, value in mapping.items():
        key = str(raw_key)
        if key not in allowed and not any(key.startswith(prefix) for prefix in prefixes):
            continue
        output[key] = _json_value(value, f"{path}.{key}")
    return output


def _target_ids(instance: Instance) -> list[str]:
    covariates = instance.structured_covariates
    if not isinstance(covariates, Mapping):
        raise DirectLeakageError("structured_covariates must be a mapping")
    skus = covariates.get("skus")
    if not isinstance(skus, list) or not skus:
        raise ValueError("Direct prediction requires a non-empty structured_covariates.skus list")
    ids: list[str] = []
    for index, sku in enumerate(skus):
        if not isinstance(sku, Mapping):
            raise ValueError(f"structured_covariates.skus[{index}] must be a mapping")
        sku_id = sku.get("sku_id")
        if not isinstance(sku_id, str) or not sku_id.strip():
            raise ValueError(f"structured_covariates.skus[{index}].sku_id must be non-empty")
        if sku_id in ids:
            raise ValueError("Duplicate direct prediction target id")
        ids.append(sku_id)
    return ids


def eligible_anchor_input(
    instance: Instance,
    task: str,
    *,
    information_contract: str | None = None,
) -> dict[str, Any]:
    """Build the only instance material allowed in a direct prompt.

    The function intentionally never reads ``uncertainty_targets``,
    ``semantic_targets_optional``, or ``optimization_metadata``.  The latter
    contains costs, capacities, covariance, and hindsight fields needed by the
    optimizer but not available to a forecasting model.  When an explicit
    ``fitted_anchor_v1`` contract is selected, date-valued ``anchor_date`` is
    omitted to match fitted feature construction; an omitted contract keeps
    the historical direct payload.
    """

    contract = direct_contract(task)
    normalized_information_contract = canonical_information_contract(
        information_contract
    )
    if normalized_information_contract == DIRECT_INFORMATION_CONTRACT:
        raise ValueError(
            "fitted_anchor_v2 inputs must be built with direct_anchor_input_v2 and a train-fitted state"
        )
    structured = instance.structured_covariates
    if contract.task == "stocknet_portfolio":
        _ensure_stocknet_volatility_scope(structured, ("structured_covariates",))
    _ensure_no_leakage(structured, "structured_covariates")
    if not isinstance(structured, Mapping):
        raise ValueError("structured_covariates must be a mapping")
    context = structured.get("context", {})
    skus = structured.get("skus", [])
    if not isinstance(context, Mapping):
        raise ValueError("structured_covariates.context must be a mapping")
    if not isinstance(skus, list):
        raise ValueError("structured_covariates.skus must be a list")
    ids = _target_ids(instance)
    safe_context = _allowed_fields(
        context,
        allowed=_context_fields_for_information_contract(
            contract, normalized_information_contract
        ),
        prefixes=(),
        path="structured_covariates.context",
    )
    safe_skus: list[dict[str, Any]] = []
    for index, sku in enumerate(skus):
        if not isinstance(sku, Mapping):
            raise ValueError(f"structured_covariates.skus[{index}] must be a mapping")
        safe = _allowed_fields(
            sku,
            allowed=contract.sku_fields,
            prefixes=contract.sku_prefixes,
            path=f"structured_covariates.skus[{index}]",
        )
        # The identifier is structural, and is required even for a minimally
        # supplied fixture.  It is not a target value.
        if "sku_id" not in safe:
            raise ValueError(f"structured_covariates.skus[{index}] is missing sku_id")
        safe_skus.append(safe)
    if [str(sku["sku_id"]) for sku in safe_skus] != ids:
        raise ValueError("Eligible SKU ids changed during anchor input assembly")
    documents = []
    for document in instance.text_docs:
        # Document metadata is excluded wholesale.  Some adapters retain
        # ratings, publication/target dates, or other post-hoc provenance in
        # metadata, and only the anchor-valid document type and text are model
        # inputs here.  Document ids are retained in the request identity below
        # but are omitted from the model prompt because adapters may encode a
        # split or date in an id.
        documents.append(
            {
                "doc_type": str(document.doc_type),
                "text": str(document.text),
            }
        )
    return {
        "anchor_context": safe_context,
        "targets": safe_skus,
        "documents": documents,
    }


def assert_direct_prompt_input(value: Any, task: str) -> None:
    """Validate the already-filtered direct prompt payload.

    The pilot's generic context guard rejects every ``realized_`` substring,
    which is appropriate for optimizer metadata but too broad for the
    registered StockNet anchor feature.  This direct-specific boundary keeps
    the exact StockNet field eligible while retaining recursive label/oracle
    rejection and refusing extra or nested volatility fields.
    """

    contract = direct_contract(task)
    _ensure_no_leakage(value, "direct_input")
    if contract.task != "stocknet_portfolio":
        return
    if not isinstance(value, Mapping):
        raise DirectLeakageError("direct input must be a mapping")
    _ensure_stocknet_volatility_scope(value, ("direct_input",))
    targets = value.get("targets")
    if not isinstance(targets, list) or not targets:
        raise DirectLeakageError("direct input requires a non-empty targets list")
    for index, target in enumerate(targets):
        if not isinstance(target, Mapping):
            raise DirectLeakageError(f"direct_input.targets[{index}] must be a mapping")
        for key, nested in target.items():
            key_text = str(key)
            if key_text.startswith("realized_volatility_"):
                if key_text != _STOCKNET_ANCHOR_VOLATILITY_FIELD:
                    raise DirectLeakageError(
                        f"Unregistered StockNet volatility field at "
                        f"direct_input.targets[{index}].{key_text}"
                    )
                _number(
                    nested,
                    f"direct_input.targets[{index}].{_STOCKNET_ANCHOR_VOLATILITY_FIELD}",
                )


def direct_input_for_instance(
    instance: Instance,
    task: str,
    *,
    information_contract: str | None = None,
) -> dict[str, Any]:
    """Alias with a descriptive name used by callers and tests."""

    return eligible_anchor_input(
        instance, task, information_contract=information_contract
    )


def eligible_optimization_input(
    instance: Instance,
    task: str,
    optimizer_config: Mapping[str, Any] | None = None,
    *,
    information_contract: str | None = None,
) -> dict[str, Any]:
    """Return the same allowlisted context used by semantic extraction.

    ``Instance.optimization_metadata`` is also the evaluation record: it may
    contain targets, hindsight dates, realized outcomes, oracle solutions,
    coupling identifiers, and source provenance.  Recursive key filtering is
    not a safe boundary because a newly added metadata field could silently
    become model input.  Direct and semantic decision-aware arms therefore
    share the explicit task registry in :mod:`decision_context`.  The optimizer
    config contributes only the registered static numeric settings needed to
    describe the decision context; raw config fields remain excluded.
    """

    opaque_target_ordinals = (
        target_ordinals(instance)
        if canonical_information_contract(information_contract)
        == DIRECT_INFORMATION_CONTRACT
        else None
    )
    if (
        canonical_task(task) == "stocknet_portfolio"
        and canonical_information_contract(information_contract)
        == DIRECT_INFORMATION_CONTRACT
        and stocknet_public_view_profile(instance) is None
    ):
        raise DirectLeakageError(
            "StockNet fitted_anchor_v2 decision prompts require the origin-specific pseudonymized panel"
        )
    return optimization_context(
        task,
        instance,
        optimizer_config,
        opaque_target_ordinals=opaque_target_ordinals,
    )


def _schema_number(
    contract: _TaskContract, *, output_policy: TargetDomainPolicy | None = None
) -> dict[str, Any]:
    if output_policy is not None:
        # The new shared policy validates finite values and quantile ordering at
        # runtime, then projects all accepted forecasts identically for direct
        # and fitted arms.  Keeping JSON Schema free of arbitrary task caps is
        # what permits a finite demand forecast above the legacy 1e6 ceiling.
        return {
            "type": "number",
            "description": (
                "Finite raw target quantile; the registered shared target-domain "
                "policy is applied after validation."
            ),
        }
    return {
        "type": "number",
        "minimum": contract.minimum,
        "maximum": contract.maximum,
    }


def direct_json_schema(
    task: str,
    *,
    output_policy: TargetDomainPolicy | None = None,
    prediction_kind: str | None = None,
    information_contract: str | None = None,
) -> dict[str, Any]:
    """Return the strict task-specific output schema.

    Ordered quantiles cannot be expressed by JSON Schema alone; the validator
    below enforces that second-stage constraint without clipping or repairing a
    response.  Binary probability outputs use a separate exact two-field row
    contract and are available only for TimeMMD and CyberPatch.
    """

    contract = direct_contract(task)
    response_id_field = _response_id_field(information_contract)
    response_id_schema = (
        {"type": "string", "pattern": "^t[0-9]+$", "minLength": 2}
        if response_id_field == "target_ordinal"
        else {"type": "string", "minLength": 1}
    )
    kind = canonical_prediction_kind(prediction_kind)
    if kind == BINARY_PROBABILITY_KIND:
        if contract.task not in BINARY_PROBABILITY_TASKS:
            raise ValueError(
                "binary_probability direct schema is supported only for "
                "timemmd_energy and cyberpatch"
            )
        _validate_binary_probability_policy(contract.task, output_policy)
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": f"{contract.task} binary event probability prediction",
            "x-prediction-kind": BINARY_PROBABILITY_KIND,
            "x-forecast-statistic": "P(Y=1)",
            "x-target-contract": "binary_event",
            "type": "object",
            "additionalProperties": False,
            "required": ["predictions"],
            "properties": {
                "predictions": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": [response_id_field, "probability"],
                        "properties": {
                            response_id_field: response_id_schema,
                            "probability": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 1.0,
                                "description": "Finite P(Y=1) for the declared binary event.",
                            },
                        },
                    },
                }
            },
        }
    if output_policy is not None and output_policy.task != contract.task:
        raise ValueError(
            "Output-domain policy task does not match direct task: "
            f"{output_policy.task!r} != {contract.task!r}"
        )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"{contract.task} direct target prediction",
        "type": "object",
        "additionalProperties": False,
        "required": ["predictions"],
        "properties": {
            "predictions": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [response_id_field, "q10", "q50", "q90"],
                    "properties": {
                        response_id_field: response_id_schema,
                        "q10": _schema_number(contract, output_policy=output_policy),
                        "q50": _schema_number(contract, output_policy=output_policy),
                        "q90": _schema_number(contract, output_policy=output_policy),
                    },
                },
            }
        },
    }


def validate_direct_output(
    task: str,
    payload: Any,
    *,
    expected_ids: Sequence[str] | None = None,
    output_policy: TargetDomainPolicy | None = None,
    prediction_kind: str | None = None,
    information_contract: str | None = None,
    strict_target_order: bool = False,
) -> dict[str, Any]:
    """Validate one model response under the explicit direct output kind.

    Historical direct callers normalize a valid set of response IDs to the
    requested order.  A versioned prompt may opt into ``strict_target_order``
    when its wire contract requires the model to emit rows in that order; the
    opt-in path fails closed instead of normalizing a response.
    """

    contract = direct_contract(task)
    response_id_field = _response_id_field(information_contract)
    kind = canonical_prediction_kind(prediction_kind)
    if kind == BINARY_PROBABILITY_KIND:
        if contract.task not in BINARY_PROBABILITY_TASKS:
            raise ValueError(
                "binary_probability direct output is supported only for "
                "timemmd_energy and cyberpatch"
            )
        _validate_binary_probability_policy(contract.task, output_policy)
        if not isinstance(payload, Mapping):
            raise ValueError("Direct response must be a JSON object")
        if set(payload) != {"predictions"}:
            raise ValueError("Direct response must contain only the predictions field")
        rows = payload.get("predictions")
        if not isinstance(rows, list) or not rows:
            raise ValueError("Direct response predictions must be a non-empty list")
        normalized: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise ValueError(f"predictions[{index}] must be an object")
            if set(row) != {response_id_field, "probability"}:
                raise ValueError(
                    f"predictions[{index}] must contain exactly {response_id_field}, probability"
                )
            response_id = row.get(response_id_field)
            if not isinstance(response_id, str) or not response_id.strip():
                raise ValueError(f"predictions[{index}].{response_id_field} must be non-empty")
            if response_id_field == "target_ordinal" and (
                not response_id.startswith("t") or not response_id[1:].isdigit()
            ):
                raise ValueError(
                    f"predictions[{index}].target_ordinal must match ^t[0-9]+$"
                )
            if response_id in seen:
                raise ValueError(f"Duplicate direct prediction id: {response_id}")
            seen.add(response_id)
            raw_value = row.get("probability")
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                raise ValueError(
                    f"predictions[{index}].probability must be a finite JSON number"
                )
            probability = _number(raw_value, f"predictions[{index}].probability")
            # A direct probability is already a probability-domain forecast.
            # Do not silently clip a malformed response into a valid forecast;
            # the shared policy is recorded and applied to valid scalar output
            # for a lossless trace.
            if not 0.0 <= probability <= 1.0:
                raise ValueError(
                    f"predictions[{index}].probability={probability} outside [0.0, 1.0]"
                )
            normalized.append({response_id_field: response_id, "probability": probability})
        if expected_ids is not None:
            expected = [str(item) for item in expected_ids]
            if set(seen) != set(expected) or len(seen) != len(expected):
                raise ValueError(
                    "Direct response target ids must match eligible ids exactly; "
                    f"expected {expected}, received {[row[response_id_field] for row in normalized]}"
                )
            received = [row[response_id_field] for row in normalized]
            if strict_target_order and received != expected:
                raise ValueError(
                    "Direct response target ids must appear in expected order; "
                    f"expected {expected}, received {received}"
                )
            if received != expected:
                by_id = {row[response_id_field]: row for row in normalized}
                normalized = [by_id[item] for item in expected]
        return {"predictions": normalized}

    if output_policy is not None and output_policy.task != contract.task:
        raise ValueError(
            "Output-domain policy task does not match direct task: "
            f"{output_policy.task!r} != {contract.task!r}"
        )
    if not isinstance(payload, Mapping):
        raise ValueError("Direct response must be a JSON object")
    if set(payload) != {"predictions"}:
        raise ValueError("Direct response must contain only the predictions field")
    rows = payload.get("predictions")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Direct response predictions must be a non-empty list")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"predictions[{index}] must be an object")
        if set(row) != {response_id_field, "q10", "q50", "q90"}:
            raise ValueError(
                f"predictions[{index}] must contain exactly {response_id_field}, q10, q50, q90"
            )
        response_id = row.get(response_id_field)
        if not isinstance(response_id, str) or not response_id.strip():
            raise ValueError(f"predictions[{index}].{response_id_field} must be non-empty")
        if response_id_field == "target_ordinal" and (
            not response_id.startswith("t") or not response_id[1:].isdigit()
        ):
            raise ValueError(
                f"predictions[{index}].target_ordinal must match ^t[0-9]+$"
            )
        if response_id in seen:
            raise ValueError(f"Duplicate direct prediction id: {response_id}")
        seen.add(response_id)
        values: dict[str, float] = {}
        for name in ("q10", "q50", "q90"):
            raw_value = row.get(name)
            # The advertised JSON schema has ``type: number``.  Do not
            # coerce quoted numbers because accepting them would make the
            # runtime validator weaker than the schema sent to the provider.
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                raise ValueError(
                    f"predictions[{index}].{name} must be a finite JSON number"
                )
            values[name] = _number(raw_value, f"predictions[{index}].{name}")
        if output_policy is None:
            for name, value in values.items():
                if not contract.minimum <= value <= contract.maximum:
                    raise ValueError(
                        f"predictions[{index}].{name}={value} outside "
                        f"[{contract.minimum}, {contract.maximum}]"
                    )
        if not values["q10"] <= values["q50"] <= values["q90"]:
            raise ValueError(f"predictions[{index}] quantiles are not ordered")
        normalized.append({response_id_field: response_id, **values})
    if expected_ids is not None:
        expected = [str(item) for item in expected_ids]
        if set(seen) != set(expected) or len(seen) != len(expected):
            raise ValueError(
                f"Direct response target ids must match eligible ids exactly; "
                f"expected {expected}, received {[row[response_id_field] for row in normalized]}"
            )
        received = [row[response_id_field] for row in normalized]
        if strict_target_order and received != expected:
            raise ValueError(
                "Direct response target ids must appear in expected order; "
                f"expected {expected}, received {received}"
            )
        if received != expected:
            by_id = {row[response_id_field]: row for row in normalized}
            normalized = [by_id[item] for item in expected]
    return {"predictions": normalized}


def direct_output_template(
    task: str,
    expected_ids: Sequence[str],
    *,
    prediction_kind: str | None = None,
    information_contract: str | None = None,
) -> dict[str, Any]:
    """Return a finite neutral object for diagnostics, never as a forecast."""

    contract = direct_contract(task)
    response_id_field = _response_id_field(information_contract)
    if canonical_prediction_kind(prediction_kind) == BINARY_PROBABILITY_KIND:
        if contract.task not in BINARY_PROBABILITY_TASKS:
            raise ValueError(
                "binary_probability direct output is supported only for "
                "timemmd_energy and cyberpatch"
            )
        return {
            "predictions": [
                {response_id_field: str(item), "probability": 0.5}
                for item in expected_ids
            ]
        }
    neutral = 0.0 if contract.minimum <= 0.0 <= contract.maximum else contract.minimum
    return {
        "predictions": [
            {
                response_id_field: str(item),
                "q10": neutral,
                "q50": neutral,
                "q90": neutral,
            }
            for item in expected_ids
        ]
    }


def _sha256(value: Any) -> str:
    if isinstance(value, bytes):
        payload = value
    else:
        payload = str(value).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _private_trace_ref(kind: str, value: Any) -> str:
    """Return a stable, non-literal trace reference for private StockNet IDs."""

    return f"sha256:{_sha256(f'stocknet_direct_trace_v1|{kind}|{value}')}"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _json_digest(value: Any) -> str:
    return _sha256(_canonical_json(value))


def _prompt_template(task: str, schema: Mapping[str, Any], prompt_version: str, **kwargs: Any) -> str:
    """Return the direct prompt template (placeholders unfilled).

    ``direct_fix_v1`` appends the row-count and identifier block; every other
    version returns the legacy template unchanged.
    """

    template = _prompt_template_base(task, schema, prompt_version, **kwargs)
    if not direct_fix_v1_enabled(prompt_version):
        return template
    block = _DIRECT_FIX_V1_BLOCK
    if canonical_prediction_kind(kwargs.get("prediction_kind")) != BINARY_PROBABILITY_KIND:
        block = _DIRECT_FIX_V1_QUANTILE_ORDER + block
    return template.rstrip("\n") + "\n" + block


def _prompt_template_base(
    task: str,
    schema: Mapping[str, Any],
    prompt_version: str,
    *,
    prompt_mode: str = "prediction_only",
    prompt_setting_id: str | None = None,
    ordered_quantiles: bool = False,
    prediction_kind: str | None = None,
    event_description: str | None = None,
    decoder_schema: bool = True,
    layout_render: Mapping[str, Any] | None = None,
) -> str:
    if prompt_mode not in {"prediction_only", "decision_aware"}:
        raise ValueError("prompt_mode must be 'prediction_only' or 'decision_aware'")
    kind = canonical_prediction_kind(prediction_kind)
    probability_prompt = kind == BINARY_PROBABILITY_KIND
    response_id_field = _response_id_field_from_schema(schema)
    target_wording = (
        "the conditional event probability P(Y=1) over the declared target horizon"
        if probability_prompt
        else "target quantiles"
    )
    mode_target_wording = (
        "event probabilities"
        if probability_prompt
        else "target quantiles"
    )
    if probability_prompt:
        event_description = event_description or _binary_event_description(task)
        target_wording = (
            f"the conditional probability that {event_description} "
            "(P(Y=1))"
        )
    if prompt_mode == "decision_aware":
        mode_instruction = (
            "The decision-aware mode supplies the static downstream objective and "
            "anchor-time constraints below. Use them only to calibrate the target "
            f"{mode_target_wording}. Never output objective values or decisions.\n"
            "Decision context JSON:\n<<DECISION_CONTEXT_JSON>>\n"
        )
    else:
        mode_instruction = (
            "The prediction-only mode receives the same anchor-visible numerical "
            "inputs as the decision-aware mode, but no downstream objective, "
            f"constraint, or formulation instructions. Return {mode_target_wording} "
            "from the forecasting inputs alone.\n"
            "Anchor-visible optimization inputs JSON:\n<<ANCHOR_INPUTS_JSON>>\n"
        )
    registered_setting = render_registered_prompt_setting(
        prompt_setting_id or prompt_version
    )
    setting_instruction = (
        f"{registered_setting}\n"
        if registered_setting
        else ""
    )
    if probability_prompt:
        output_contract_instruction = (
            "Every prediction row must contain one finite numeric probability in "
            "[0, 1] representing P(Y=1) for the explicit binary event. Do not "
            "return quantiles, actions, objectives, or oracle values.\n"
        )
    elif (
        canonical_task(task) == "demandshift_inventory"
        and split_prompt_revision(prompt_version)[0] == DEMANDSHIFT_DIRECT_PROMPT_V2
    ):
        # The first local Qwen direct call hit the output cap while emitting a
        # verbose object.  The follow-up completed but crossed q10/q50 on one
        # row.  Keep the same JSON wire schema and information boundary while
        # making the model-facing contract explicit.  Validation below remains
        # authoritative and still rejects malformed output; this instruction
        # never sorts, clips, or repairs a response.
        output_contract_instruction = (
            "DemandShift direct quantile output contract v2: emit exactly one "
            "prediction row for every target in the exact order of Input JSON "
            f"targets. Each row must contain exactly {response_id_field}, q10, "
            "q50, and q90 "
            "with finite numeric values. Before emitting each row, check "
            "q10 <= q50 <= q90; keep the checked values as emitted. Do not "
            "sort, clip, repair, add fields, or add prose. Use compact/minified "
            "JSON so the complete object fits within the declared output cap.\n"
        )
    else:
        output_contract_instruction = (
            "Every prediction row must satisfy q10 <= q50 <= q90. "
            "Return finite numeric values and do not clip or reorder them.\n"
            if ordered_quantiles
            else ""
        )
    if prompt_layout_v1_enabled(prompt_version):
        # Opt-in sectioned layout.  ``layout_render`` carries the real inputs;
        # without it the placeholder template used for cache identity is built.
        from textpredopt.representations.prompt_layout import (
            render_direct_layout,
        )

        render = dict(layout_render or {})
        return render_direct_layout(
            task=canonical_task(task),
            schema=schema,
            prompt_version=prompt_version,
            prompt_mode=prompt_mode,
            prompt_setting_id=prompt_setting_id,
            input_payload=render.get("input_payload"),
            anchor_context=render.get("anchor_context") or {},
            demonstrations=render.get("demonstrations"),
            output_contract=output_contract_instruction,
            probability_event=event_description if probability_prompt else None,
            target_noun=mode_target_wording,
            decoder_schema=decoder_schema,
        )
    # The historical quantile prompt already states the target in the mode
    # instruction ("Return target quantiles ...").  The extra sentence that
    # used to be inserted here changes the frozen v1 prompt bytes and therefore
    # its cache identity.  Keep that sentence out of the legacy quantile path;
    # the opt-in probability branch retains its explicit target statement.
    target_instruction = f" Predict {target_wording}." if probability_prompt else ""
    return (
        "You are the direct target forecaster for task "
        f"{canonical_task(task)}. Prompt version: {prompt_version}. "
        f"Prompt mode: {prompt_mode}.\n"
        f"{setting_instruction}"
        f"Predict every eligible target directly from the anchor-valid documents "
        "and structured context. Do not extract semantic labels or explain your "
        "reasoning. Do not use outside knowledge. The input contains no target "
        "outcomes. Training demonstrations, when present, are the only permitted "
        f"labelled history and come from the training split.{target_instruction}\n"
        "Return exactly one JSON object matching this schema, with no prose:\n"
        f"{_canonical_json(schema)}\n"
        f"{output_contract_instruction}"
        "Input JSON:\n<<DIRECT_INPUT_JSON>>\n"
        "Training demonstrations JSON:\n<<TRAINING_DEMONSTRATIONS>>\n"
        f"{mode_instruction}"
    )


def render_direct_prompt(
    *,
    task: str,
    instance: Instance,
    schema: Mapping[str, Any] | None = None,
    prompt_version: str = "v1",
    demonstrations: Sequence[Mapping[str, Any]] = (),
    prompt_mode: str = "prediction_only",
    optimizer_config: Mapping[str, Any] | None = None,
    prompt_setting_id: str | None = None,
    ordered_quantiles: bool = False,
    prediction_kind: str | None = None,
    information_contract: str | None = None,
    feature_state: DirectFeaturePolicyState | None = None,
    decoder_schema: bool = True,
) -> str:
    """Render a direct prompt without reading target or optimizer fields."""

    normalized_task = canonical_task(task)
    if prompt_mode not in {"prediction_only", "decision_aware"}:
        raise ValueError("prompt_mode must be 'prediction_only' or 'decision_aware'")
    selected_schema = dict(
        schema
        or direct_json_schema(
            normalized_task,
            prediction_kind=prediction_kind,
            information_contract=information_contract,
        )
    )
    effective_prediction_kind = canonical_prediction_kind(
        prediction_kind
        if prediction_kind is not None
        else _infer_prediction_kind_from_schema(selected_schema)
    )
    if prediction_kind is not None:
        schema_prediction_kind = _infer_prediction_kind_from_schema(selected_schema)
        if schema_prediction_kind != effective_prediction_kind:
            raise ValueError(
                "Direct prompt schema prediction kind does not match explicit "
                f"prediction_kind={effective_prediction_kind!r}"
            )
    if canonical_information_contract(information_contract) == DIRECT_INFORMATION_CONTRACT:
        if feature_state is None:
            raise ValueError(
                "fitted_anchor_v2 rendering requires a train-fitted feature state"
            )
        input_payload = direct_anchor_input_v2(instance, normalized_task, feature_state)
    else:
        input_payload = eligible_anchor_input(
            instance,
            normalized_task,
            information_contract=information_contract,
        )
    # Both modes receive exactly the same allowlisted numerical/context
    # payload.  The decision-aware mode only adds the formulation text around
    # it; it never receives extra outcomes, actions, or oracle fields.
    decision_payload = eligible_optimization_input(
        instance,
        normalized_task,
        optimizer_config,
        information_contract=information_contract,
    )
    demo_payload = []
    for index, demonstration in enumerate(demonstrations):
        if not isinstance(demonstration, Mapping):
            raise ValueError(f"demonstrations[{index}] must be a mapping")
        if str(demonstration.get("source_split", "")) != "train":
            raise DirectLeakageError(
                "Only demonstrations explicitly sourced from the training split are allowed"
            )
        _ensure_no_leakage(demonstration, f"demonstrations[{index}]")
        demo_payload.append(copy.deepcopy(dict(demonstration)))
    # Display-only renames (``prompt_fix_v2``); a no-op for the default label.
    shown_inputs = display_anchor_inputs(decision_payload, prompt_version=prompt_version)
    shown_payload = (
        decision_payload
        if shown_inputs is decision_payload.get("anchor_inputs", {})
        else {**decision_payload, "anchor_inputs": shown_inputs}
    )
    layout_render = {
        "input_payload": input_payload,
        "anchor_context": shown_payload,
        "demonstrations": demo_payload,
    }
    template = _prompt_template(
        normalized_task,
        selected_schema,
        prompt_version,
        prompt_mode=prompt_mode,
        prompt_setting_id=prompt_setting_id,
        ordered_quantiles=ordered_quantiles,
        prediction_kind=effective_prediction_kind,
        event_description=(
            _binary_event_description(
                normalized_task,
                (
                    input_payload.get("anchor_context")
                    if isinstance(input_payload.get("anchor_context"), Mapping)
                    else input_payload.get("anchor_context_features")
                    if isinstance(input_payload.get("anchor_context_features"), Mapping)
                    else None
                ),
                strict_v2_context=(
                    canonical_information_contract(information_contract)
                    == DIRECT_INFORMATION_CONTRACT
                ),
            )
            if effective_prediction_kind == BINARY_PROBABILITY_KIND
            else None
        ),
        decoder_schema=decoder_schema,
        layout_render=layout_render,
    )
    if direct_fix_v1_enabled(prompt_version):
        template = _fill_direct_fix_v1(
            template,
            row_ids=direct_row_ids(instance, information_contract=information_contract),
            id_field=_response_id_field_from_schema(selected_schema),
        )
    if prompt_layout_v1_enabled(prompt_version):
        return template
    return (
        template.replace("<<DIRECT_INPUT_JSON>>", _canonical_json(input_payload))
        .replace("<<TRAINING_DEMONSTRATIONS>>", _canonical_json(demo_payload))
        .replace("<<DECISION_CONTEXT_JSON>>", _canonical_json(shown_payload))
        .replace(
            "<<ANCHOR_INPUTS_JSON>>",
            _canonical_json(shown_payload.get("anchor_inputs", {})),
        )
    )


def _demonstration_from_training(
    instance: Instance,
    task: str,
    *,
    information_contract: str | None = None,
    feature_state: DirectFeaturePolicyState | None = None,
) -> dict[str, Any]:
    """Make one training-only labelled example without exposing oracle fields."""

    if canonical_information_contract(information_contract) == DIRECT_INFORMATION_CONTRACT:
        if feature_state is None:
            raise ValueError("fitted_anchor_v2 demonstrations require feature state")
        safe_input = direct_anchor_input_v2(instance, task, feature_state)
        output_id_field = "target_ordinal"
    else:
        safe_input = eligible_anchor_input(
            instance, task, information_contract=information_contract
        )
        output_id_field = "sku_id"
    rows = instance.uncertainty_targets.get("sku_targets")
    if not isinstance(rows, list):
        raise ValueError("Training demonstrations require uncertainty_targets.sku_targets")
    observed: list[dict[str, Any]] = []
    by_id = {str(row.get("sku_id")): row for row in rows if isinstance(row, Mapping)}
    private_routing_ids = routing_sku_ids(instance)
    for index, target in enumerate(safe_input["targets"]):
        sku_id = (
            private_routing_ids[index]
            if output_id_field == "target_ordinal"
            else str(target.get("sku_id", private_routing_ids[index]))
        )
        row = by_id.get(sku_id)
        is_stocknet_v2 = (
            canonical_task(task) == "stocknet_portfolio"
            and canonical_information_contract(information_contract)
            == DIRECT_INFORMATION_CONTRACT
        )
        if row is None:
            if canonical_task(task) == "stocknet_portfolio":
                raise ValueError("Training target for StockNet demonstration is missing")
            raise ValueError(f"Training target for demonstration {sku_id!r} is missing")
        value = _realized_target_value(
            row,
            "StockNet training target"
            if is_stocknet_v2
            else f"training target {sku_id}",
        )
        observed.append(
            {output_id_field: target.get(output_id_field, f"t{index}"), "observed_value": value}
        )
    result = {
        "source_split": "train",
        "input": safe_input,
        "observed_targets": observed,
    }
    # StockNet instance ids can contain real tickers and absolute dates.  The
    # direct v2 demonstration already has target ordinals, so this join key
    # stays private in the local fit and is omitted from the provider payload.
    if output_id_field != "target_ordinal":
        result["instance_id"] = instance.instance_id
    return result


_DIRECT_SUCCESS_STATUSES = frozenset(
    {"success", "succeeded", "completed", "complete", "ok", "done"}
)
_DIRECT_SUCCESS_STOP_REASONS = _DIRECT_SUCCESS_STATUSES | {"end_turn", "stop"}
_DIRECT_FAILURE_KEYS = frozenset(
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


def _direct_envelope_has_failure(value: Mapping[str, Any]) -> bool:
    """Reject provider/error metadata before looking inside an envelope."""

    if value.get("is_error") is True or value.get("isError") is True:
        return True
    for key in _DIRECT_FAILURE_KEYS:
        if key not in value:
            continue
        nested = value[key]
        if nested not in (None, False, "", [], {}):
            return True
    for key in ("status", "subtype"):
        status = value.get(key)
        if isinstance(status, str) and status.strip().lower() not in _DIRECT_SUCCESS_STATUSES:
            return True
    for key in ("stop_reason", "stopReason"):
        status = value.get(key)
        if isinstance(status, str) and status.strip().lower() not in _DIRECT_SUCCESS_STOP_REASONS:
            return True
    return False


def _output_candidates(raw_output: Any) -> list[Any]:
    """Return bounded direct JSON candidates from a successful envelope.

    A direct response may be a task object or one provider success envelope
    whose response is a JSON string.  Arbitrary recursive descent is unsafe:
    an error/refusal/tool envelope can otherwise hide a valid-looking nested
    forecast.  We therefore unwrap at most one level and only from an
    envelope with an explicit successful status and no failure metadata.
    """

    values: list[Any] = [raw_output]
    if isinstance(raw_output, str):
        try:
            values.append(strict_json_loads(raw_output))
        except (TypeError, ValueError, NonFiniteJSONError):
            return values
    output: list[Any] = []
    seen: set[int] = set()

    for value in values:
        if id(value) in seen:
            continue
        seen.add(id(value))
        output.append(value)
        if not isinstance(value, Mapping) or _direct_envelope_has_failure(value):
            continue
        # A task object is already a terminal candidate.  Only unwrap a
        # provider envelope when it declares an explicit terminal success.
        status_values = [
            value.get("status"),
            value.get("subtype"),
            value.get("stop_reason"),
            value.get("stopReason"),
        ]
        status = next(
            (item.strip().lower() for item in status_values if isinstance(item, str)),
            None,
        )
        if status not in _DIRECT_SUCCESS_STOP_REASONS:
            continue
        for key in ("result", "output", "response", "content"):
            if key not in value:
                continue
            nested = value[key]
            if isinstance(nested, str):
                try:
                    nested = strict_json_loads(nested)
                except (TypeError, ValueError, NonFiniteJSONError):
                    continue
            # Do not recurse into a second envelope.  If a nested mapping has
            # provider metadata, it must be validated by its own transport.
            if id(nested) in seen:
                continue
            seen.add(id(nested))
            output.append(nested)
    return output


def _parse_direct_output(
    raw_output: Any,
    task: str,
    expected_ids: Sequence[str],
    *,
    output_policy: TargetDomainPolicy | None = None,
    prediction_kind: str | None = None,
    information_contract: str | None = None,
    strict_target_order: bool = False,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for candidate in _output_candidates(raw_output):
        try:
            ensure_finite_json(candidate)
            return validate_direct_output(
                task,
                candidate,
                expected_ids=expected_ids,
                output_policy=output_policy,
                prediction_kind=prediction_kind,
                information_contract=information_contract,
                strict_target_order=strict_target_order,
            )
        except (TypeError, ValueError, NonFiniteJSONError) as exc:
            last_error = exc
    raise ValueError(str(last_error) if last_error is not None else "No direct JSON object found")


def _usage_from_value(value: Any) -> Any | None:
    """Extract bounded provider usage from an output envelope when present."""

    if isinstance(value, Mapping):
        for key in ("usage", "usage_metadata", "token_usage"):
            if key in value and isinstance(value[key], (Mapping, list, tuple)):
                return copy.deepcopy(value[key])
        for nested in value.values():
            found = _usage_from_value(nested)
            if found is not None:
                return found
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for nested in value:
            found = _usage_from_value(nested)
            if found is not None:
                return found
    elif isinstance(value, str):
        try:
            return _usage_from_value(strict_json_loads(value))
        except (TypeError, ValueError, NonFiniteJSONError):
            return None
    return None


def _usage_count(usage: Any, *names: str) -> int | None:
    """Return one normalized token count from provider-specific usage keys."""

    if not isinstance(usage, Mapping):
        return None
    for name in names:
        value = usage.get(name)
        if isinstance(value, bool) or value is None:
            continue
        try:
            number = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if number >= 0:
            return number
    return None


def _provider_timing(response_evidence: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Keep provider-reported timing alongside the local wall-clock timer."""

    if not isinstance(response_evidence, Mapping):
        return None
    timing: dict[str, Any] = {}
    durations = response_evidence.get("durations")
    if isinstance(durations, Mapping):
        timing.update(copy.deepcopy(dict(durations)))
    for name in (
        "client_elapsed_seconds",
        "provider_latency_ms",
        "provider_request_count",
        "provider_duration_ms",
    ):
        if name in response_evidence:
            timing[name] = copy.deepcopy(response_evidence[name])
    return timing or None


def _failure_class(error: Any) -> str:
    detail = str(error or "").lower()
    if "sandbox" in detail:
        return "sandbox_configuration"
    if "credential" in detail:
        return "credential_handoff"
    if "timeout" in detail:
        return "timeout"
    if "cache" in detail:
        return "cache"
    if (
        "parse" in detail
        or "json" in detail
        or "quantile" in detail
        or "probability" in detail
    ):
        return "parse"
    if "provider" in detail or "transport" in detail or "cli" in detail:
        return "provider"
    return "unknown"


@dataclass(slots=True)
class DirectPredictionResult:
    """One direct request's prediction, trace, and terminal status."""

    instance_id: str
    task: str
    split: str
    predictor_id: str
    cache_key: str
    request_identity_sha256: str
    parse_ok: bool
    prediction_records: list[PredictionRecord] = field(default_factory=list)
    output: dict[str, Any] | None = None
    raw_output: Any = None
    trace: dict[str, Any] = field(default_factory=dict)
    failure_class: str | None = None
    error: str | None = None
    response_evidence: dict[str, Any] | None = None
    projected_output: dict[str, Any] | None = None
    projection_value_count: int = 0

    @property
    def predictions(self) -> list[PredictionRecord]:
        """Alias used by callers that do not need the trace wrapper."""

        return self.prediction_records


@dataclass(slots=True)
class DirectSelectionResult:
    """Validation-only candidate selection receipt."""

    predictor_id: str
    task: str
    seed: int
    selected_candidate: dict[str, Any]
    selected_score: float
    candidates: list["DirectCandidateScore"]
    selection_split: str = "val"
    test_called_during_selection: bool = False
    primary_criterion: str = "decision"
    selected_by_criterion: dict[str, dict[str, Any]] = field(default_factory=dict)
    selected_scores: dict[str, dict[str, float]] = field(default_factory=dict)
    refit_on_train_val: bool = False
    candidate_settings_by_mode: dict[str, list[dict[str, Any]]] = field(
        default_factory=dict
    )
    selected_by_mode: dict[str, dict[str, dict[str, Any]]] = field(
        default_factory=dict
    )
    selected_scores_by_mode: dict[str, dict[str, dict[str, float]]] = field(
        default_factory=dict
    )
    selection_profile: str | None = None
    prediction_kind: str = LEGACY_QUANTILE_KIND
    prediction_metric: str = "mean_pinball_loss"
    forecast_statistic: str = "q10/q50/q90"

    def to_dict(self) -> dict[str, Any]:
        return {
            "predictor_id": self.predictor_id,
            "task": self.task,
            "seed": self.seed,
            "selected_candidate": copy.deepcopy(self.selected_candidate),
            "selected_score": float(self.selected_score),
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "selection_split": self.selection_split,
            "test_called_during_selection": self.test_called_during_selection,
            "primary_criterion": self.primary_criterion,
            "selected_by_criterion": copy.deepcopy(self.selected_by_criterion),
            "selected_scores": copy.deepcopy(self.selected_scores),
            "candidate_settings_by_mode": copy.deepcopy(
                self.candidate_settings_by_mode
            ),
            "selected_by_mode": copy.deepcopy(self.selected_by_mode),
            "selected_scores_by_mode": copy.deepcopy(self.selected_scores_by_mode),
            "selection_profile": self.selection_profile,
            "prediction_kind": self.prediction_kind,
            "prediction_metric": self.prediction_metric,
            "forecast_statistic": self.forecast_statistic,
            # The pooled fields above are retained for historical consumers.
            # New paired analyses must use the per-mode fields explicitly.
            "pooled_selection": {
                "analysis_role": "legacy_diagnostic_only",
                "selected_by_criterion": copy.deepcopy(self.selected_by_criterion),
                "selected_scores": copy.deepcopy(self.selected_scores),
            },
            "refit_on_train_val": bool(self.refit_on_train_val),
            "selection_splits": ["train", "val"],
        }


@dataclass(slots=True)
class DirectCandidateScore:
    """Validation panel outcomes for one prompt/settings candidate.

    ``hyperparameters`` deliberately names settings rather than fitted-model
    hyperparameters so the multiseed report can use the same selection schema
    as ordinary arms without constructing a semantic feature table.
    """

    hyperparameters: dict[str, Any]
    predictive: float
    decision: float
    status: str = "ok"
    failures: list[str] = field(default_factory=list)
    predictive_metric: str = "mean_pinball_loss"

    def to_dict(self) -> dict[str, Any]:
        def finite_or_none(value: float) -> float | None:
            return float(value) if math.isfinite(value) else None

        return {
            "hyperparameters": copy.deepcopy(self.hyperparameters),
            "validation_scores": {
                "predictive": finite_or_none(self.predictive),
                "decision": finite_or_none(self.decision),
            },
            # Keep direct-specific names in the receipt because they make the
            # validation panel self-describing outside the generic report.
            "validation_pinball_loss": (
                finite_or_none(self.predictive)
                if self.predictive_metric == "mean_pinball_loss"
                else None
            ),
            "validation_brier_loss": (
                finite_or_none(self.predictive)
                if self.predictive_metric == "brier_loss"
                else None
            ),
            "prediction_metric": self.predictive_metric,
            "validation_decision_regret": finite_or_none(self.decision),
            "status": self.status,
            "failures": list(self.failures),
        }


class _DirectCliBackend(CliJsonExtractor):
    """CLI transport that reuses the hardened isolation implementation."""

    def __init__(self, arm: "DirectLLMPredictor", *, runner: Any | None = None) -> None:
        super().__init__(
            extractor_id=arm.predictor_id,
            schema_version=arm.schema_version,
            provider=arm.provider,
            model=arm.model,
            prompt_version=arm.prompt_version,
            reasoning_effort=arm.reasoning_effort,
            timeout_seconds=arm.timeout_seconds,
            max_retries=0,
            json_schema=arm.schema,
            cache_store=arm.cache_store,
            run_record_dir=arm.trace_dir,
            runner=runner,
            task=arm.task,
            isolate=arm.isolate,
            stdin_mode=arm.stdin_mode,
            cli_path=arm.cli_path,
            isolation_root=arm.isolation_root,
            sandbox_command=arm.sandbox_command,
            sandbox_allowlist=arm.sandbox_allowlist,
            sandbox_command_sha256=arm.sandbox_command_sha256,
            codex_feature_policy=arm.codex_feature_policy,
            credential_env=arm.credential_env,
            credential_files=arm.credential_files,
            repeat_index=arm.repeat_index,
            run_context=arm.run_context,
            max_output_tokens=(
                arm.num_predict
                if not (
                    arm.provider in {"gemini", "gemini_cli"}
                    and arm.gemini_generation_config is not None
                )
                else None
            ),
            gemini_generation_config=(
                arm.gemini_generation_config
                if arm.provider in {"gemini", "gemini_cli"}
                else None
            ),
        )
        self._arm = arm

    def prompt_for(
        self,
        instance: Instance,
        *,
        candidate: Mapping[str, Any] | None = None,
    ) -> str:
        candidate = dict(candidate or {})
        return self._arm.prompt_for(
            instance,
            prompt_version=candidate.get("prompt_version"),
            prompt_setting_id=candidate.get(
                "prompt_setting_id", candidate.get("setting_id")
            ),
            prompt_mode=str(candidate.get("prompt_mode", "prediction_only")),
            # CLI transports send only the prompt, so the schema stays in it.
            decoder_schema=False,
        )

    def prompt_template(self) -> str:
        return self._arm.prompt_template(decoder_schema=False)

    def request_identity_for(
        self,
        instance: Instance,
        prompt: str,
        *,
        phase: str,
        candidate: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        selected_candidate = dict(candidate or {})
        prompt_version = str(
            selected_candidate.get("prompt_version", self._arm.prompt_version)
        )
        prompt_setting_id = str(
            selected_candidate.get(
                "prompt_setting_id",
                selected_candidate.get("setting_id", prompt_version),
            )
        )
        prompt_mode = str(selected_candidate.get("prompt_mode", "prediction_only"))
        identity = super()._request_identity(instance, prompt)
        identity.update(
            {
                "kind": "direct_llm_prediction",
                "prediction_kind": self._arm.prediction_kind,
                "forecast_statistic": self._arm.forecast_statistic,
                "phase": str(phase),
                "task": self._arm.task,
                "schema_version": self._arm.schema_version,
                "schema": copy.deepcopy(self._arm.schema),
                "schema_sha256": _json_digest(self._arm.schema),
                "output_policy": (
                    None
                    if self._arm.output_policy is None
                    else self._arm.output_policy.identity()
                ),
                "output_policy_id": (
                    None
                    if self._arm.output_policy is None
                    else self._arm.output_policy.policy_id
                ),
                "target_contract": (
                    None
                    if self._arm.output_policy is None
                    else self._arm.output_policy.target_contract
                ),
                "prompt_version": prompt_version,
                "prompt_setting_id": prompt_setting_id,
                "prompt_setting_template_sha256": prompt_setting_digest(
                    prompt_setting_id
                ),
                "prompt_mode": prompt_mode,
                "candidate": copy.deepcopy(selected_candidate),
                "prompt_template_sha256": _sha256(
                    self._arm.prompt_template(
                        prompt_version=prompt_version,
                        prompt_setting_id=prompt_setting_id,
                        prompt_mode=prompt_mode,
                        decoder_schema=False,
                    )
                ),
                "decoding": {
                    **self._arm.decoding,
                    "temperature": selected_candidate.get(
                        "temperature", self._arm.temperature
                    ),
                },
            }
        )
        if self._arm.information_contract is not None:
            identity["information_contract"] = self._arm.information_contract
        if self._arm._feature_policy_state is not None:
            identity["feature_policy_identity"] = (
                self._arm._feature_policy_state.identity()
            )
        if (
            self._arm.task == "stocknet_portfolio"
            and self._arm._effective_information_contract
            == DIRECT_INFORMATION_CONTRACT
        ):
            safe_input = direct_anchor_input_v2(
                instance, self._arm.task, self._arm._feature_policy_state
            )
            profile = stocknet_public_view_profile(instance)
            if profile is None:
                raise DirectLeakageError(
                    "StockNet fitted_anchor_v2 CLI identity requires a pseudonymized origin profile"
                )
            identity["input_sha256"] = _json_digest(safe_input)
            identity["input_bytes"] = len(_canonical_json(safe_input).encode("utf-8"))
            identity["stocknet_public_view_profile"] = profile
        return identity

    def run_once(
        self,
        instance: Instance,
        *,
        phase: str,
        candidate: Mapping[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any], dict[str, Any], str]:
        prompt = self.prompt_for(instance, candidate=candidate)
        identity = self.request_identity_for(
            instance, prompt, phase=phase, candidate=candidate
        )
        identity_hash = _json_digest(identity)
        attempt = self._run_once(prompt, 0)
        stdout = attempt.get("stdout", "")
        if not isinstance(stdout, str):
            stdout = str(stdout)
        # Keep the raw stdout and complete attempt record for the audit, but
        # mark every non-zero, missing, or otherwise errored CLI exit before
        # the prediction parser gets a chance to inspect nested JSON.
        if (
            type(attempt.get("returncode")) is not int
            or attempt.get("returncode") != 0
        ):
            attempt.setdefault(
                "transport_gate_error",
                "CLI transport did not report a terminal zero exit status",
            )
        if attempt.get("error"):
            attempt.setdefault(
                "transport_gate_error",
                f"CLI transport failed: {attempt['error']}",
            )
        if self.isolate and not attempt.get("transport_gate_error"):
            if self.provider == "claude":
                metadata = _claude_output_metadata(
                    stdout,
                    expected_model=self.model,
                )
            elif self.provider == "gemini":
                metadata = _gemini_output_metadata(
                    stdout,
                    expected_model=self.model,
                )
            elif self.provider == "codex":
                metadata = _codex_output_metadata(
                    stdout,
                    expected_model=self.model,
                )
            else:
                metadata = None
            if metadata is not None:
                # Keep provider timing/request counters as optional response
                # evidence.  They are observational metadata and never a
                # prerequisite for admitting an otherwise valid response.
                response_evidence: dict[str, Any] = {
                    "raw_response": stdout,
                    "provider": self.provider,
                }
                if metadata.get("usage") is not None:
                    response_evidence["usage"] = copy.deepcopy(metadata["usage"])
                if metadata.get("stats") is not None:
                    response_evidence["provider_stats"] = copy.deepcopy(
                        metadata["stats"]
                    )
                for field_name in (
                    "provider_latency_ms",
                    "provider_latency_by_model",
                    "provider_duration_ms",
                    "provider_requests_by_model",
                    "provider_request_count",
                ):
                    if metadata.get(field_name) is not None:
                        response_evidence[field_name] = copy.deepcopy(
                            metadata[field_name]
                        )
                if response_evidence.keys() - {"raw_response", "provider"}:
                    attempt["response_evidence"] = response_evidence
            if metadata is not None and metadata.get("strict_error"):
                # Keep stdout and the complete attempt record intact.  This
                # gate only prevents a nested task object from being admitted
                # by the direct parser after a malformed provider envelope.
                attempt.setdefault(
                    "transport_gate_error", str(metadata["strict_error"])
                )
        return stdout, attempt, identity, identity_hash


class DirectLLMPredictor:
    """Direct forecast arm with hosted, vLLM, and isolated CLI transports."""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        *,
        task: str | None = None,
        predictor_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        schema_version: str | None = None,
        prompt_version: str = "v1",
        temperature: float = 0.0,
        max_retries: int = 0,
        cache_store: CacheStore | None = None,
        client: Any | None = None,
        trace_dir: str | Path | None = None,
        seed: int = 0,
        run_context: Mapping[str, Any] | None = None,
        runner: Any | None = None,
        optimizer_config: Mapping[str, Any] | None = None,
    ) -> None:
        raw = dict(config or {})
        if task is None:
            task = raw.get("task")
        if task is None:
            raise ValueError("DirectLLMPredictor requires task")
        self.task = canonical_task(str(task))
        contract = direct_contract(self.task)
        # Keep the historical input/cache contract implicit.  New primary
        # configs opt into the fitted boundary explicitly, which removes only
        # the direct-only anchor date from the allowlisted context.
        self.information_contract = canonical_information_contract(
            raw.get("information_contract")
        )
        self._effective_information_contract = (
            self.information_contract or LEGACY_INFORMATION_CONTRACT
        )
        self._feature_policy_state: DirectFeaturePolicyState | None = None
        if self.information_contract == DIRECT_INFORMATION_CONTRACT:
            declared_policy = raw.get("feature_policy_id", "task_eligible_feature_policy_v2")
            if str(declared_policy) != "task_eligible_feature_policy_v2":
                raise ValueError(
                    "fitted_anchor_v2 requires feature_policy_id="
                    "'task_eligible_feature_policy_v2'"
                )
            declared_state = raw.get("feature_policy_state")
            if declared_state is not None:
                self._feature_policy_state = DirectFeaturePolicyState.from_dict(
                    declared_state
                )
        self.prediction_kind = canonical_prediction_kind(
            raw.get("prediction_kind")
        )
        self.forecast_statistic = _forecast_statistic_for_kind(self.prediction_kind)
        configured_statistic = raw.get("forecast_statistic")
        if configured_statistic is not None and str(configured_statistic) != self.forecast_statistic:
            raise ValueError(
                "forecast_statistic does not match prediction_kind: expected "
                f"{self.forecast_statistic!r}"
            )
        if self.prediction_kind == BINARY_PROBABILITY_KIND:
            _validate_declared_binary_policy_task(self.task, raw)
        self.output_policy = resolve_target_domain_policy(raw, task=self.task)
        if self.prediction_kind == BINARY_PROBABILITY_KIND:
            if self.task not in BINARY_PROBABILITY_TASKS:
                raise ValueError(
                    "binary_probability direct predictors are supported only for "
                    "timemmd_energy and cyberpatch"
                )
            if self.output_policy is None:
                raise ValueError(
                    "binary_probability direct predictors require the resolved "
                    "shared_target_domain_v1 output policy"
                )
            _validate_binary_probability_policy(self.task, self.output_policy)
        self.predictor_id = str(
            predictor_id or raw.get("predictor_id") or f"direct_llm_{self.task}"
        )
        self.provider = str(provider or raw.get("provider", "fake")).strip().lower()
        self.transport = str(raw.get("transport", "")) or (
            "cli" if self.provider in {"claude", "codex", "gemini_cli"} else "hosted"
        )
        if self.provider == "fake":
            self.transport = "fake"
        self.model = model if model is not None else raw.get("model", "offline-dummy-direct-v1")
        self.model = None if self.model is None else str(self.model)
        default_schema_version = (
            BINARY_PROBABILITY_SCHEMA_VERSIONS[self.task]
            if self.prediction_kind == BINARY_PROBABILITY_KIND
            else contract.schema_version
        )
        self.schema_version = str(
            schema_version or raw.get("schema_version", default_schema_version)
        )
        if self.prediction_kind == BINARY_PROBABILITY_KIND and self.schema_version != (
            BINARY_PROBABILITY_SCHEMA_VERSIONS[self.task]
        ):
            raise ValueError(
                "binary_probability direct predictors require schema_version "
                f"{BINARY_PROBABILITY_SCHEMA_VERSIONS[self.task]!r}"
            )
        if self.output_policy is not None:
            expected_schema = (
                f"{self.task}{SHARED_TARGET_DOMAIN_SCHEMA_SUFFIX}"
                if self.prediction_kind != BINARY_PROBABILITY_KIND
                else BINARY_PROBABILITY_SCHEMA_VERSIONS[self.task]
            )
            if self.schema_version != expected_schema:
                raise ValueError(
                    "shared_target_domain_v1 requires the explicitly versioned "
                    f"schema {expected_schema!r}"
                )
        # A config value is part of the request identity.  The keyword
        # default is only used when the config leaves the version unspecified;
        # using ``prompt_version or ...`` here would silently discard a
        # configured version because the keyword has a non-empty default.
        self.prompt_version = str(raw.get("prompt_version", prompt_version) or "v1")
        configured_temperature = raw.get("temperature", temperature)
        if self.provider == "claude" and self.transport == "cli":
            if "temperature" in raw and configured_temperature is not None:
                raise ValueError(
                    "Claude Code CLI profiles must omit temperature; the official "
                    "CLI exposes no temperature control"
                )
            # Claude Code's CLI has no temperature flag.  Keep the request
            # identity truthful instead of recording a default that the CLI
            # would silently ignore.
            self.temperature = None
        else:
            self.temperature = float(configured_temperature)
            if not math.isfinite(self.temperature) or self.temperature < 0.0:
                raise ValueError("temperature must be finite and non-negative")
        self.max_retries = int(raw.get("max_retries", max_retries))
        if self.max_retries != 0:
            raise ValueError("Direct prediction requires max_retries=0")
        self.timeout_seconds = (
            None
            if raw.get("timeout_seconds") is None
            else float(raw["timeout_seconds"])
        )
        if self.timeout_seconds is not None and (
            not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0.0
        ):
            raise ValueError("timeout_seconds must be finite and positive")
        self.num_predict = None if raw.get("num_predict") is None else int(raw["num_predict"])
        self.num_ctx = None if raw.get("num_ctx") is None else int(raw["num_ctx"])
        if self.num_ctx is not None and self.num_ctx <= 0:
            raise ValueError("num_ctx must be a positive integer when supplied")
        self.num_thread = None if raw.get("num_thread") is None else int(raw["num_thread"])
        if self.num_thread is not None and self.num_thread <= 0:
            raise ValueError("num_thread must be a positive integer when supplied")
        configured_gemini_generation = raw.get("gemini_generation_config")
        if configured_gemini_generation is not None and not isinstance(
            configured_gemini_generation, Mapping
        ):
            raise ValueError("gemini_generation_config must be a mapping")
        self.gemini_generation_config = (
            None
            if configured_gemini_generation is None
            else dict(configured_gemini_generation)
        )
        self.supports_json_schema = raw.get("supports_json_schema")
        self.response_format = raw.get("response_format")
        self.reasoning_effort = raw.get("reasoning_effort")
        self.api_profile = (
            None if raw.get("api_profile") is None else str(raw.get("api_profile"))
        )
        configured_api_settings = raw.get("api_settings")
        if configured_api_settings is not None and not isinstance(
            configured_api_settings, Mapping
        ):
            raise ValueError("api_settings must be a mapping when supplied")
        if self.api_profile is None and configured_api_settings is not None:
            raise ValueError("api_settings requires an explicit api_profile")
        self.api_settings = (
            None
            if configured_api_settings is None
            else dict(configured_api_settings)
        )
        # Permit the provider-specific settings to be written at the top level
        # in a pilot config while retaining one canonical settings mapping for
        # the wire payload and request identity.
        if self.api_profile is not None:
            self.api_settings = dict(self.api_settings or {})
            for name in (
                "reasoning_effort",
                "max_output_tokens",
                "thinking_level",
                "maxOutputTokens",
                "anthropic_version",
            ):
                if name in raw and name not in self.api_settings:
                    self.api_settings[name] = raw[name]
        self.anthropic_version = (
            None
            if raw.get("anthropic_version") is None
            else str(raw.get("anthropic_version"))
        )
        # Validate profile configuration before a client can be constructed;
        # these are configuration failures, never retryable provider failures.
        self._api_request_identity = hosted_request_identity(
            self.provider,
            api_profile=self.api_profile,
            api_settings=self.api_settings,
            response_format=self.response_format,
        )
        self.schema = direct_json_schema(
            self.task,
            output_policy=self.output_policy,
            prediction_kind=self.prediction_kind,
            information_contract=self.information_contract,
        )
        cache_mode = str(raw.get("cache_mode", "readwrite"))
        cache_root = raw.get("cache_dir")
        self.cache_store = cache_store or CacheStore(
            cache_root if cache_root is not None else Path(LEGACY_CACHE_ROOT) / "direct",
            mode=cache_mode,
        )
        self.trace_dir = Path(trace_dir or raw.get("trace_dir", "artifacts/direct_prediction"))
        self.seed = int(raw.get("seed", seed))
        self.run_context = dict(run_context or raw.get("run_context", {}))
        self.repeat_index = int(raw.get("repeat_index", 0))
        if self.repeat_index < 0:
            raise ValueError("repeat_index must be non-negative")
        self.client = client
        self.runner = runner
        self._hosted_client: Any | None = None
        self._cli_backend: _DirectCliBackend | None = None
        self.isolate = raw.get("isolate")
        self.stdin_mode = raw.get("stdin_mode")
        self.cli_path = raw.get("cli_path")
        self.isolation_root = raw.get("isolation_root")
        self.sandbox_command = raw.get("sandbox_command")
        self.sandbox_allowlist = raw.get(
            "sandbox_allowlist", raw.get("sandbox_command_allowlist")
        )
        self.sandbox_command_sha256 = raw.get(
            "sandbox_command_sha256", raw.get("sandbox_digest")
        )
        self.codex_feature_policy = raw.get("codex_feature_policy")
        self.credential_env = raw.get("credential_env")
        self.credential_files = raw.get("credential_files")
        demo_cfg = raw.get("demonstrations", raw.get("history", {}))
        self.demonstrations_enabled = bool(
            demo_cfg.get("enabled", False) if isinstance(demo_cfg, Mapping) else demo_cfg
        )
        self.max_demonstrations = int(
            demo_cfg.get("max_examples", 8)
            if isinstance(demo_cfg, Mapping)
            else raw.get("max_demonstrations", 8)
        )
        if self.max_demonstrations < 0:
            raise ValueError("max_demonstrations must be non-negative")
        self._training_demonstrations: list[dict[str, Any]] = []
        self._fitted = False
        self._selection: DirectSelectionResult | None = None
        self._optimizer_config = dict(optimizer_config) if optimizer_config is not None else None
        self.selection_profile = (
            None
            if raw.get("selection_profile") is None
            else str(raw.get("selection_profile"))
        )
        self._candidate_config = raw.get("candidates", raw.get("settings_candidates", []))
        if self._candidate_config is None:
            self._candidate_config = []
        if not isinstance(self._candidate_config, list):
            raise ValueError("candidates must be a list")
        self.candidate_budget = int(
            raw.get("candidate_budget", DIRECT_CANDIDATE_BUDGET)
        )
        if self.candidate_budget <= 0 or self.candidate_budget > DIRECT_CANDIDATE_BUDGET:
            raise ValueError(
                "candidate_budget must be between 1 and "
                f"{DIRECT_CANDIDATE_BUDGET} for direct prediction"
            )
        if len(self._candidate_config) > self.candidate_budget:
            raise ValueError(
                f"Direct predictor declares {len(self._candidate_config)} candidates, "
                f"which exceeds its budget of {self.candidate_budget}"
            )
        self.require_selection = bool(raw.get("require_selection", bool(self._candidate_config)))
        self.decoding = {
            "temperature": self.temperature,
            "num_predict": self.num_predict,
            "reasoning_effort": self.reasoning_effort,
        }
        if self.num_ctx is not None:
            self.decoding["num_ctx"] = self.num_ctx
        if self.num_thread is not None:
            self.decoding["num_thread"] = self.num_thread
        if self._api_request_identity:
            self.decoding.update(self._api_request_identity)

    # -------------------------- fit, prompts, and candidates

    def fit(self, train_instances: Sequence[Instance]) -> None:
        """Record training-only demonstrations; do not call a model."""

        for instance in train_instances:
            if instance.split != "train":
                raise ValueError("Direct fit accepts training instances only")
        if self.information_contract == DIRECT_INFORMATION_CONTRACT:
            fitted_state = fit_direct_feature_policy_state(train_instances, self.task)
            if (
                self._feature_policy_state is not None
                and self._feature_policy_state.state_digest != fitted_state.state_digest
            ):
                raise ValueError(
                    "Configured fitted_anchor_v2 feature state does not match "
                    "the supplied training structured inputs"
                )
            # Always derive the active state from the current training split;
            # a serialized state is an integrity check, never a way to fit on
            # validation or test rows.
            self._feature_policy_state = fitted_state
        if self.demonstrations_enabled:
            ordered = list(train_instances)[: self.max_demonstrations]
            self._training_demonstrations = [
                _demonstration_from_training(
                    instance,
                    self.task,
                    information_contract=self._effective_information_contract,
                    feature_state=self._feature_policy_state,
                )
                for instance in ordered
            ]
        else:
            self._training_demonstrations = []
        self._fitted = True

    def _candidate_temperature(self, candidate: Mapping[str, Any]) -> float | None:
        """Resolve a candidate temperature without inventing Claude CLI control."""

        value = candidate.get("temperature", self.temperature)
        if value is None:
            if self.provider == "claude" and self.transport == "cli":
                return None
            raise ValueError("temperature is required for this transport")
        resolved = float(value)
        if not math.isfinite(resolved) or resolved < 0.0:
            raise ValueError("temperature must be finite and non-negative")
        return resolved

    def prompt_for(
        self,
        instance: Instance,
        *,
        demonstrations: Sequence[Mapping[str, Any]] | None = None,
        prompt_version: str | None = None,
        prompt_setting_id: str | None = None,
        schema: Mapping[str, Any] | None = None,
        prompt_mode: str = "prediction_only",
        optimizer_config: Mapping[str, Any] | None = None,
        decoder_schema: bool = True,
    ) -> str:
        return render_direct_prompt(
            task=self.task,
            instance=instance,
            schema=schema or self.schema,
            prompt_version=prompt_version or self.prompt_version,
            prompt_setting_id=prompt_setting_id,
            prompt_mode=prompt_mode,
            optimizer_config=(
                self._optimizer_config if optimizer_config is None else optimizer_config
            ),
            demonstrations=(
                self._training_demonstrations
                if demonstrations is None
                else demonstrations
            ),
            ordered_quantiles=(
                self.output_policy is not None
                and self.prediction_kind != BINARY_PROBABILITY_KIND
            ),
            prediction_kind=self.prediction_kind,
            information_contract=self._effective_information_contract,
            feature_state=self._feature_policy_state,
            decoder_schema=decoder_schema,
        )

    def prompt_template(
        self,
        *,
        prompt_version: str | None = None,
        prompt_setting_id: str | None = None,
        schema: Mapping[str, Any] | None = None,
        prompt_mode: str = "prediction_only",
        decoder_schema: bool = True,
    ) -> str:
        return _prompt_template(
            self.task,
            schema or self.schema,
            prompt_version or self.prompt_version,
            prompt_mode=prompt_mode,
            prompt_setting_id=prompt_setting_id,
            ordered_quantiles=(
                self.output_policy is not None
                and self.prediction_kind != BINARY_PROBABILITY_KIND
            ),
            prediction_kind=self.prediction_kind,
            decoder_schema=decoder_schema,
        )

    def _candidate_settings(
        self,
        candidates: Sequence[Mapping[str, Any]] | None,
        *,
        selection_profile: str | None = None,
    ) -> list[dict[str, Any]]:
        values = list(candidates if candidates is not None else self._candidate_config)
        if not values:
            # The registered fair profile uses the three shared instruction
            # treatments crossed with the two modes.  Historical/custom direct
            # callers keep the previous fallback labels unless they opt into
            # that profile explicitly.
            profile = selection_profile or self.selection_profile
            if profile == FAIR_GRID_PROFILE:
                versions = list(REGISTERED_PROMPT_SETTING_IDS)
            else:
                versions = [
                    self.prompt_version,
                    f"{self.prompt_version}_candidate_2",
                    f"{self.prompt_version}_candidate_3",
                ]
            values = [
                {
                    "prompt_version": version,
                    "temperature": self.temperature,
                    "demonstrations": self.demonstrations_enabled,
                    "prompt_mode": prompt_mode,
                }
                for version in versions
                for prompt_mode in ("prediction_only", "decision_aware")
            ]
        if len(values) > self.candidate_budget:
            raise ValueError(
                f"Direct selection received {len(values)} candidates, exceeding "
                f"the budget of {self.candidate_budget}"
            )
        output: list[dict[str, Any]] = []
        for index, candidate in enumerate(values):
            if not isinstance(candidate, Mapping):
                raise ValueError(f"candidates[{index}] must be a mapping")
            raw_prompt_version = candidate.get("prompt_version", self.prompt_version)
            prompt_version = str(raw_prompt_version)
            raw_setting_id = candidate.get(
                "prompt_setting_id", candidate.get("setting_id", prompt_version)
            )
            prompt_setting_id = str(raw_setting_id)
            # A registered setting id selects the evidence treatment when no
            # separate contract version was supplied.  An explicit non-
            # registered version (for example the opt-in DemandShift v2
            # contract) remains independent of that treatment id.
            if (
                "prompt_version" not in candidate
                and prompt_setting_id in REGISTERED_PROMPT_SETTING_IDS
            ):
                prompt_version = prompt_setting_id
            item = {
                "prompt_version": prompt_version,
                "prompt_setting_id": prompt_setting_id,
                "prediction_kind": self.prediction_kind,
                "temperature": self._candidate_temperature(candidate),
                "demonstrations": bool(
                    candidate.get("demonstrations", self.demonstrations_enabled)
                ),
                "prompt_mode": str(candidate.get("prompt_mode", "prediction_only")),
                "max_examples": int(
                    candidate.get("max_examples", self.max_demonstrations)
                ),
            }
            if item["prompt_mode"] not in {"prediction_only", "decision_aware"}:
                raise ValueError(
                    f"candidates[{index}].prompt_mode must be 'prediction_only' "
                    "or 'decision_aware'"
                )
            # Claude Code's CLI has no temperature control, so its truthful
            # candidate value is ``None``.  Do not pass that sentinel to
            # ``math.isfinite``; ordinary transports still require a finite
            # non-negative number through ``_candidate_temperature``.
            if item["temperature"] is not None and (
                not math.isfinite(item["temperature"])
                or item["temperature"] < 0.0
            ):
                raise ValueError(
                    f"candidates[{index}].temperature must be finite and non-negative"
                )
            if item["max_examples"] < 0:
                raise ValueError(f"candidates[{index}].max_examples must be non-negative")
            output.append(item)
        return output

    @staticmethod
    def _validate_fair_candidate_grid(
        candidates: Sequence[Mapping[str, Any]],
    ) -> None:
        """Validate the registered 2-mode by 3-setting direct profile.

        The check is deliberately scoped to ``fair_grid_v1``.  The
        low-level direct API has historical/custom callers with arbitrary
        candidate counts, and those callers must remain usable.
        """

        if len(candidates) != len(DIRECT_PROMPT_MODES) * len(
            REGISTERED_PROMPT_SETTING_IDS
        ):
            raise ValueError(
                f"{FAIR_GRID_PROFILE} requires exactly six candidates "
                "(three registered settings per prompt mode)"
            )
        by_mode: dict[str, list[Mapping[str, Any]]] = {
            mode: [] for mode in DIRECT_PROMPT_MODES
        }
        for index, candidate in enumerate(candidates):
            mode = str(candidate.get("prompt_mode", "prediction_only"))
            if mode not in by_mode:
                raise ValueError(
                    f"{FAIR_GRID_PROFILE} received unsupported prompt mode "
                    f"at candidate {index}: {mode!r}"
                )
            by_mode[mode].append(candidate)
        expected = set(REGISTERED_PROMPT_SETTING_IDS)
        for mode in DIRECT_PROMPT_MODES:
            rows = by_mode[mode]
            if len(rows) != len(REGISTERED_PROMPT_SETTING_IDS):
                raise ValueError(
                    f"{FAIR_GRID_PROFILE} requires three candidates in "
                    f"each mode; {mode!r} has {len(rows)}"
                )
            setting_ids = [str(row.get("prompt_setting_id", "")) for row in rows]
            if len(set(setting_ids)) != len(setting_ids) or set(setting_ids) != expected:
                raise ValueError(
                    f"{FAIR_GRID_PROFILE} requires each mode to contain "
                    "the three registered setting ids exactly once"
                )

        paired = {
            str(row["prompt_setting_id"]): row for row in by_mode[DIRECT_PROMPT_MODES[0]]
        }
        for row in by_mode[DIRECT_PROMPT_MODES[1]]:
            setting_id = str(row["prompt_setting_id"])
            left = paired[setting_id]
            # Paired rows must have the same information/budget controls.  The
            # only treatment changes are mode instructions and the registered
            # decision-aware formulation block.
            for key in ("temperature", "demonstrations", "max_examples"):
                if left.get(key) != row.get(key):
                    raise ValueError(
                        f"{FAIR_GRID_PROFILE} requires paired setting "
                        f"{setting_id!r} to share {key}"
                    )

    # -------------------------- request identity and transport

    def _origin_or_seed(self, instance: Instance) -> Any:
        context = dict(self.run_context)
        for key in ("origin_or_seed", "origin", "seed", "origin_id"):
            if key in context:
                return context[key]
        return self.seed

    def _redacts_stocknet_private_ids(self, instance: Instance) -> bool:
        return (
            normalize_task(self.task) == "stocknet_portfolio"
            and self._effective_information_contract == DIRECT_INFORMATION_CONTRACT
        )

    def _trace_context(self, instance: Instance, phase: str) -> dict[str, Any]:
        # The v2 direct boundary is assembled from anchor structured inputs and
        # documents only.  Its audit identity must not touch optimizer metadata
        # because that mapping may contain labels, oracle decisions, or
        # hindsight provenance.  Legacy traces retain their exact behavior.
        metadata = (
            {}
            if self._effective_information_contract == DIRECT_INFORMATION_CONTRACT
            else instance.optimization_metadata
        )
        context = dict(self.run_context)
        context.setdefault("task_id", self.task)
        context.setdefault("registry_task", self.task)
        context.setdefault("dataset_id", metadata.get("dataset_id"))
        context.setdefault("origin_or_seed", self._origin_or_seed(instance))
        context.setdefault("split", instance.split)
        context.setdefault("phase", phase)
        context.setdefault("arm_id", self.predictor_id)
        context.setdefault("instance_id", instance.instance_id)
        context.setdefault("item_id", None)
        context.setdefault("decision_event_key", None)
        context.setdefault("source_manifest_sha256", metadata.get("source_manifest_sha256"))
        context.setdefault("config_sha256", metadata.get("config_sha256"))
        context.setdefault("run_id", metadata.get("run_id"))
        if self._redacts_stocknet_private_ids(instance):
            context["instance_id"] = _private_trace_ref("instance", instance.instance_id)
            context["item_id"] = None
            context["decision_event_key"] = None
        return context

    def _request_identity(
        self,
        instance: Instance,
        prompt: str,
        *,
        phase: str,
        candidate: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self._effective_information_contract == DIRECT_INFORMATION_CONTRACT:
            if self._feature_policy_state is None:
                raise ValueError("fitted_anchor_v2 request identity requires feature state")
            safe_input = direct_anchor_input_v2(
                instance, self.task, self._feature_policy_state
            )
        else:
            safe_input = eligible_anchor_input(
                instance,
                self.task,
                information_contract=self._effective_information_contract,
            )
        context = self._trace_context(instance, phase)
        selected_candidate = dict(candidate or {})
        redact_private_ids = self._redacts_stocknet_private_ids(instance)
        identity_instance_id: str = instance.instance_id
        identity_target_ids = (
            routing_sku_ids(instance)
            if self._effective_information_contract == DIRECT_INFORMATION_CONTRACT
            else _target_ids(instance)
        )
        identity_document_ids = [document.doc_id for document in instance.text_docs]
        if redact_private_ids:
            identity_instance_id = _private_trace_ref("instance", instance.instance_id)
            identity_target_ids = [
                _private_trace_ref("target", value) for value in identity_target_ids
            ]
            identity_document_ids = [
                f"document-{index:04d}" for index, _ in enumerate(instance.text_docs)
            ]
        identity = {
            "identity_version": 1,
            "kind": "direct_llm_prediction",
            "prediction_kind": self.prediction_kind,
            "forecast_statistic": self.forecast_statistic,
            "task": self.task,
            "predictor_id": self.predictor_id,
            "schema_version": self.schema_version,
            # Keep both the full schema and its digest in the identity.  The
            # full binding makes cache/trace inspection self-contained, while
            # the digest keeps the canonical cache key compact and stable.
            "schema": copy.deepcopy(self.schema),
            "schema_sha256": _json_digest(self.schema),
            "output_policy": (
                None
                if self.output_policy is None
                else self.output_policy.identity()
            ),
            "output_policy_id": (
                None if self.output_policy is None else self.output_policy.policy_id
            ),
            "target_contract": (
                None
                if self.output_policy is None
                else self.output_policy.target_contract
            ),
            "prompt_version": selected_candidate.get("prompt_version", self.prompt_version),
            "prompt_setting_id": selected_candidate.get(
                "prompt_setting_id",
                selected_candidate.get("prompt_version", self.prompt_version),
            ),
            "prompt_setting_template_sha256": prompt_setting_digest(
                selected_candidate.get(
                    "prompt_setting_id",
                    selected_candidate.get("prompt_version", self.prompt_version),
                )
            ),
            "prompt_mode": selected_candidate.get("prompt_mode", "prediction_only"),
            "optimization_context_hash": _json_digest(
                eligible_optimization_input(
                    instance,
                    self.task,
                    self._optimizer_config,
                    information_contract=self._effective_information_contract,
                )
            ),
            "prompt_sha256": _sha256(prompt),
            "prompt_template_sha256": _sha256(
                self.prompt_template(
                    prompt_version=selected_candidate.get(
                        "prompt_version", self.prompt_version
                    ),
                    prompt_setting_id=selected_candidate.get("prompt_setting_id"),
                    prompt_mode=selected_candidate.get(
                        "prompt_mode", "prediction_only"
                    ),
                )
            ),
            "provider": self.provider,
            "model": self.model,
            "decoding": {
                **self.decoding,
                "temperature": selected_candidate.get("temperature", self.temperature),
            },
            "phase": phase,
            "split": instance.split,
            "origin_or_seed": context.get("origin_or_seed"),
            "run_context": {
                name: context.get(name)
                for name in (
                    "task_id",
                    "registry_task",
                    "dataset_id",
                    "source_manifest_sha256",
                    "config_sha256",
                    "run_id",
                )
            },
            "instance_id": identity_instance_id,
            "document_ids": identity_document_ids,
            # StockNet fitted-anchor identities use digests for private join
            # keys; the in-memory result still retains real IDs for scoring.
            "target_ids": identity_target_ids,
            "input_sha256": _json_digest(safe_input),
            "input_bytes": len(_canonical_json(safe_input).encode("utf-8")),
            "demonstrations_sha256": _json_digest(self._training_demonstrations),
            "repeat_index": self.repeat_index,
            "transport": {
                "transport": self.transport,
                "isolate": self.isolate,
                "stdin_mode": self.stdin_mode,
                "timeout_seconds": self.timeout_seconds,
                "max_retries": 0,
            },
            "candidate": selected_candidate,
        }
        # The original quantile arm predates the explicit prediction-kind and
        # target-domain metadata.  Its prompt/cache identity is frozen by the
        # retained local receipts, so those opt-in fields must stay absent when
        # a historical config omits ``information_contract``.  New fitted or
        # probability contracts take the richer identity below.
        legacy_identity = (
            self.information_contract is None
            and self.prediction_kind == LEGACY_QUANTILE_KIND
            and self.output_policy is None
        )
        if legacy_identity:
            for field_name in (
                "prediction_kind",
                "forecast_statistic",
                "schema",
                "output_policy",
                "output_policy_id",
                "target_contract",
            ):
                identity.pop(field_name, None)
        if self._api_request_identity:
            identity.update(copy.deepcopy(self._api_request_identity))
        # Keep the historical identity shape byte-for-byte compatible when
        # the config omits information_contract.  Explicit primary configs
        # bind the input boundary so their cache entries cannot collide with
        # anchor_date-inclusive direct requests.
        if self.information_contract is not None:
            identity["information_contract"] = self.information_contract
        revision_version = selected_candidate.get("prompt_version", self.prompt_version)
        if direct_fix_v1_enabled(revision_version):
            # The per-instance schema (row count and identifier enum) is part
            # of the request, so it is part of the identity.
            identity["instance_schema_sha256"] = _json_digest(
                self._schema_for(instance, revision_version)
            )
        if self._feature_policy_state is not None:
            identity["feature_policy_identity"] = self._feature_policy_state.identity()
        if (
            self.task == "stocknet_portfolio"
            and self._effective_information_contract == DIRECT_INFORMATION_CONTRACT
        ):
            profile = stocknet_public_view_profile(instance)
            if profile is None:
                raise DirectLeakageError(
                    "StockNet fitted_anchor_v2 request identity requires a pseudonymized origin profile"
                )
            identity["stocknet_public_view_profile"] = profile
        return identity

    def _schema_for(self, instance: Instance, prompt_version: str | None) -> dict[str, Any]:
        """Return the output schema sent for ``instance``.

        The shared schema, unchanged, unless the prompt version carries
        ``direct_fix_v1``: then it is narrowed to the instance's row count and
        identifiers.
        """

        if not direct_fix_v1_enabled(prompt_version):
            return self.schema
        return direct_instance_schema(
            self.schema,
            direct_row_ids(
                instance, information_contract=self._effective_information_contract
            ),
        )

    def _cache_key(self, identity: Mapping[str, Any]) -> str:
        return _json_digest(identity)

    def _hosted(self) -> Any:
        if self.client is not None:
            return self.client
        if self._hosted_client is None:
            if self.provider == "fake":
                self._hosted_client = _FakeDirectClient(self)
            else:
                self._hosted_client = create_hosted_client(
                    self.provider,
                    max_retries=0,
                    timeout_seconds=self.timeout_seconds,
                    num_predict=self.num_predict,
                    supports_json_schema=self.supports_json_schema,
                    response_format=self.response_format,
                    allow_schema_fallback=False,
                    num_ctx=self.num_ctx,
                    num_thread=self.num_thread,
                    api_profile=self.api_profile,
                    api_settings=self.api_settings,
                    anthropic_version=self.anthropic_version,
                )
        return self._hosted_client

    def _cli(self) -> _DirectCliBackend:
        if self._cli_backend is None:
            self._cli_backend = _DirectCliBackend(self, runner=self.runner)
        return self._cli_backend

    def _call_transport(
        self,
        instance: Instance,
        prompt: str,
        *,
        phase: str,
        candidate: Mapping[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        if self.transport == "cli":
            stdout, attempt, cli_identity, _ = self._cli().run_once(
                instance, phase=phase, candidate=candidate
            )
            # Keep the direct identity's exact prompt and candidate fields,
            # while retaining the CLI executable/sandbox identity from the
            # hardened backend.
            metadata: dict[str, Any] = {
                "attempt": attempt,
                "backend_identity": cli_identity,
            }
            if isinstance(attempt.get("response_evidence"), Mapping):
                metadata["response_evidence"] = copy.deepcopy(
                    attempt["response_evidence"]
                )
            return stdout, metadata
        request_schema = self._schema_for(
            instance, candidate.get("prompt_version", self.prompt_version)
        )
        if self.transport == "fake":
            result = self._hosted().extract_json(
                prompt=prompt,
                schema=request_schema,
                model=self.model or "offline-dummy-direct-v1",
                temperature=float(candidate.get("temperature", self.temperature)),
            )
            return result, {
                "response_evidence": copy.deepcopy(
                    getattr(result, "response_evidence", {})
                )
            }
        result = self._hosted().extract_json(
            prompt=prompt,
            schema=request_schema,
            model=self.model or "",
            temperature=float(candidate.get("temperature", self.temperature)),
        )
        return result, {
            "response_evidence": copy.deepcopy(
                getattr(result, "response_evidence", {})
            )
        }

    # -------------------------- prediction and trace

    def _trace_path(self) -> Path:
        return self.trace_dir / f"{self.predictor_id}.direct.jsonl"

    def _write_trace(self, record: Mapping[str, Any]) -> None:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        path = self._trace_path()
        with path.open("a", encoding="utf-8") as stream:
            stream.write(_canonical_json(dict(record)) + "\n")

    def _project_output(
        self, output: dict[str, Any] | None
    ) -> tuple[dict[str, Any] | None, tuple[int, ...] | None, int]:
        """Project a parsed payload without repairing parser failures."""

        if output is None or self.output_policy is None:
            return output, None, 0
        rows = output.get("predictions")
        if not isinstance(rows, list):
            raise ValueError("Validated direct output has no predictions list")
        if self.prediction_kind == BINARY_PROBABILITY_KIND:
            raw_values = np.asarray(
                [float(row["probability"]) for row in rows], dtype=float
            )
            if raw_values.ndim != 1 or not np.all(np.isfinite(raw_values)):
                raise ValueError("Validated direct probabilities must be finite")
            projected_values = np.maximum(raw_values, float(self.output_policy.lower))
            if self.output_policy.upper is not None:
                projected_values = np.minimum(
                    projected_values, float(self.output_policy.upper)
                )
            if not np.all(np.isfinite(projected_values)):
                raise ValueError("Probability support projection produced non-finite values")
            counts = tuple(
                int(projected != raw)
                for raw, projected in zip(raw_values, projected_values)
            )
            projected_rows = [
                {"sku_id": str(row["sku_id"]), "probability": float(value)}
                for row, value in zip(rows, projected_values)
            ]
            return (
                {"predictions": projected_rows},
                counts,
                int(sum(counts)),
            )
        raw_matrix = np.asarray(
            [
                [float(row["q10"]), float(row["q50"]), float(row["q90"])]
                for row in rows
            ],
            dtype=float,
        )
        projected, counts, total = project_prediction_matrix(
            raw_matrix, self.output_policy
        )
        projected_rows = []
        for row, values in zip(rows, projected):
            projected_rows.append(
                {
                    "sku_id": str(row["sku_id"]),
                    "q10": float(values[0]),
                    "q50": float(values[1]),
                    "q90": float(values[2]),
                }
            )
        return {"predictions": projected_rows}, counts, total

    def _annotate_projection_trace(
        self,
        trace: dict[str, Any],
        *,
        instance: Instance,
        raw_output: dict[str, Any] | None,
        projected_output: dict[str, Any] | None,
        projection_counts: tuple[int, ...] | None,
        projection_value_count: int,
    ) -> None:
        if self.output_policy is None:
            return
        trace["output_policy"] = self.output_policy.identity()
        if self._redacts_stocknet_private_ids(instance):
            def public_payload(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
                if not isinstance(payload, Mapping):
                    return None
                rows = payload.get("predictions")
                if not isinstance(rows, list):
                    return None
                field_names = (
                    ("probability",)
                    if self.prediction_kind == BINARY_PROBABILITY_KIND
                    else ("q10", "q50", "q90")
                )
                safe_rows: list[dict[str, Any]] = []
                for index, row in enumerate(rows):
                    if not isinstance(row, Mapping):
                        return None
                    safe_row: dict[str, Any] = {"target_ordinal": f"t{index}"}
                    for field_name in field_names:
                        value = row.get(field_name)
                        if isinstance(value, (int, float)) and not isinstance(value, bool):
                            safe_row[field_name] = float(value)
                    safe_rows.append(safe_row)
                return {"predictions": safe_rows}

            trace["raw_prediction_payload"] = public_payload(raw_output)
            trace["projected_prediction_payload"] = public_payload(projected_output)
            trace["privacy_redaction_version"] = "stocknet_direct_trace_v1"
        else:
            trace["raw_prediction_payload"] = copy.deepcopy(raw_output)
            trace["projected_prediction_payload"] = copy.deepcopy(projected_output)
        trace["projection_counts_by_record"] = list(projection_counts or ())
        trace["projection_value_count"] = int(projection_value_count)
        trace["projection_record_count"] = int(
            sum(count > 0 for count in (projection_counts or ()))
        )
        if self.prediction_kind == BINARY_PROBABILITY_KIND:
            trace["raw_probability_values"] = [
                float(row["probability"])
                for row in (raw_output or {}).get("predictions", [])
            ] if isinstance(raw_output, Mapping) else []
            trace["projected_probability_values"] = [
                float(row["probability"])
                for row in (projected_output or {}).get("predictions", [])
            ] if isinstance(projected_output, Mapping) else []
            trace["probability_projection_counts"] = list(projection_counts or ())
            trace["probability_projection_value_count"] = int(projection_value_count)

    def _cached_result(
        self,
        instance: Instance,
        entry: CacheEntry,
        *,
        identity: Mapping[str, Any],
        phase: str,
        started_at: str,
        prompt: str,
    ) -> DirectPredictionResult:
        request_hash = _json_digest(identity)
        response_evidence = (entry.metadata or {}).get("response_evidence")
        if not isinstance(response_evidence, Mapping):
            response_evidence = None
        usage = (
            response_evidence.get("usage")
            if isinstance(response_evidence, Mapping)
            else None
        ) or _usage_from_value(entry.raw_output)
        trace = self._trace_record(
            instance,
            identity=identity,
            phase=phase,
            started_at=started_at,
            elapsed=0.0,
            raw_output=entry.raw_output,
            parse_ok=entry.parse_ok,
            cache_key=entry.key,
            cached=True,
            usage=usage,
            error=(entry.metadata or {}).get("error_reason"),
            response_evidence=response_evidence,
        )
        trace["prompt"] = prompt
        output = dict(entry.payload) if isinstance(entry.payload, Mapping) else None
        projected_output, projection_counts, projection_value_count = (
            self._project_output(output) if entry.parse_ok else (None, None, 0)
        )
        records = (
            self._prediction_records(
                instance,
                output,
                projected_output=projected_output,
                projection_counts=projection_counts,
                seed=self.seed,
            )
            if entry.parse_ok and output is not None and projected_output is not None
            else []
        )
        self._annotate_projection_trace(
            trace,
            instance=instance,
            raw_output=output,
            projected_output=projected_output,
            projection_counts=projection_counts,
            projection_value_count=projection_value_count,
        )
        result = DirectPredictionResult(
            instance_id=instance.instance_id,
            task=self.task,
            split=instance.split,
            predictor_id=self.predictor_id,
            cache_key=entry.key,
            request_identity_sha256=request_hash,
            parse_ok=bool(entry.parse_ok),
            prediction_records=records,
            output=output,
            raw_output=entry.raw_output,
            trace=trace,
            failure_class=None if entry.parse_ok else _failure_class((entry.metadata or {}).get("error_reason")),
            error=None if entry.parse_ok else str((entry.metadata or {}).get("error_reason") or "cached direct response failed"),
            response_evidence=(
                copy.deepcopy(dict(response_evidence))
                if isinstance(response_evidence, Mapping)
                else None
            ),
            projected_output=projected_output,
            projection_value_count=projection_value_count,
        )
        self._write_trace(trace)
        return result

    def _trace_record(
        self,
        instance: Instance,
        *,
        identity: Mapping[str, Any],
        phase: str,
        started_at: str,
        elapsed: float,
        raw_output: Any,
        parse_ok: bool,
        cache_key: str,
        cached: bool,
        usage: Any | None,
        error: Any = None,
        attempt: Mapping[str, Any] | None = None,
        response_evidence: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        context = self._trace_context(instance, phase)
        raw_text = raw_output if isinstance(raw_output, str) else _canonical_json(raw_output)
        output_bytes = len(raw_text.encode("utf-8"))
        failure_class = None if parse_ok else _failure_class(error)
        attempt = dict(attempt or {})
        redact_private_ids = self._redacts_stocknet_private_ids(instance)
        trace_identity = copy.deepcopy(dict(identity))
        trace_document_ids = [document.doc_id for document in instance.text_docs]
        trace_raw_output: Any = raw_output
        trace_raw_response: Any = (
            response_evidence.get("raw_response", raw_output)
            if isinstance(response_evidence, Mapping)
            else raw_output
        )
        trace_response_evidence = (
            copy.deepcopy(dict(response_evidence))
            if isinstance(response_evidence, Mapping)
            else None
        )
        trace_usage = usage
        trace_error = None if error is None else str(error)
        if redact_private_ids:
            trace_identity["instance_id"] = _private_trace_ref(
                "instance", instance.instance_id
            )
            trace_identity["target_ids"] = [
                _private_trace_ref("target", value)
                for value in routing_sku_ids(instance)
            ]
            trace_identity["document_ids"] = [
                f"document-{index:04d}" for index, _ in enumerate(instance.text_docs)
            ]
            trace_document_ids = list(trace_identity["document_ids"])
            trace_raw_output = None
            trace_raw_response = None
            trace_response_evidence = None
            trace_usage = None
            trace_error = (
                None
                if error is None
                else "StockNet fitted-anchor response failed; details omitted"
            )
        trace = {
            "trace_version": 1,
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "started_at": started_at,
            "elapsed_wall_seconds": float(elapsed),
            "cpu_seconds": None,
            "peak_rss_mib": None,
            "run_id": context.get("run_id"),
            "task_id": context.get("task_id"),
            "registry_task": context.get("registry_task"),
            "dataset_id": context.get("dataset_id"),
            "origin_or_seed": context.get("origin_or_seed"),
            "split": instance.split,
            "phase": phase,
            "arm_id": self.predictor_id,
            "extractor_id": None,
            "prediction_kind": self.prediction_kind,
            "forecast_statistic": self.forecast_statistic,
            "schema_version": self.schema_version,
            "output_policy": (
                None
                if self.output_policy is None
                else self.output_policy.identity()
            ),
            "output_policy_id": (
                None if self.output_policy is None else self.output_policy.policy_id
            ),
            "target_contract": (
                None
                if self.output_policy is None
                else self.output_policy.target_contract
            ),
            "prompt_version": identity.get("prompt_version", self.prompt_version),
            "prompt_sha256": identity.get("prompt_sha256"),
            "provider": self.provider,
            "model": self.model,
            "decoding": identity.get("decoding", self.decoding),
            "request_identity_sha256": _json_digest(identity),
            "cache_key": cache_key,
            "instance_id": context.get("instance_id"),
            "item_id": context.get("item_id"),
            "document_ids": trace_document_ids,
            "decision_event_key": context.get("decision_event_key"),
            "source_manifest_sha256": context.get("source_manifest_sha256"),
            "config_sha256": context.get("config_sha256"),
            "runtime_sha256": _sha256(Path(__file__).read_bytes()),
            "input_bytes": int(identity.get("input_bytes", 0)),
            "output_bytes": output_bytes,
            "input_tokens": _usage_count(
                usage,
                "input_tokens",
                "prompt_tokens",
                "input_token_count",
                "prompt_eval_count",
            ),
            "output_tokens": _usage_count(
                usage,
                "output_tokens",
                "completion_tokens",
                "output_token_count",
                "eval_count",
            ),
            "provider_timing": _provider_timing(response_evidence),
            "parse_ok": bool(parse_ok),
            "retry_count": 0,
            "status": "cached" if cached and parse_ok else ("ok" if parse_ok else "failed"),
            "failure_class": failure_class,
            "error": trace_error,
            "usage": trace_usage,
            "raw_output": trace_raw_output,
            "raw_response": trace_raw_response,
            "response_evidence": trace_response_evidence,
            "prompt": None,
            "request_identity": trace_identity,
            "cached": bool(cached),
            "returncode": attempt.get("returncode"),
            "retry_history": [],
        }
        if redact_private_ids:
            trace["privacy_redaction_version"] = "stocknet_direct_trace_v1"
            trace["raw_output_redacted"] = True
            trace["raw_response_redacted"] = True
            trace["response_evidence_redacted"] = response_evidence is not None
        return trace

    def _prediction_records(
        self,
        instance: Instance,
        output: Mapping[str, Any] | None,
        *,
        projected_output: Mapping[str, Any] | None = None,
        projection_counts: Sequence[int] | None = None,
        seed: int,
    ) -> list[PredictionRecord]:
        if output is None:
            return []
        raw_rows = output.get("predictions")
        if not isinstance(raw_rows, list):
            return []
        projected_rows = (
            raw_rows
            if projected_output is None
            else projected_output.get("predictions")
        )
        if not isinstance(projected_rows, list) or len(projected_rows) != len(raw_rows):
            raise ValueError("Projected direct output must preserve prediction rows")
        if self.prediction_kind == BINARY_PROBABILITY_KIND:
            records: list[PredictionRecord] = []
            for index, (raw_row, projected_row) in enumerate(
                zip(raw_rows, projected_rows)
            ):
                kwargs = {
                    "instance_id": instance.instance_id,
                    "sku_id": str(projected_row["sku_id"]),
                    "predictor_id": self.predictor_id,
                    "split": instance.split,
                    "seed": int(seed),
                    "prediction_kind": BINARY_PROBABILITY_KIND,
                    "probability": float(projected_row["probability"]),
                    "raw_probability": float(raw_row["probability"]),
                    "output_policy": self.output_policy.identity()
                    if self.output_policy is not None
                    else None,
                    "probability_projection_count": (
                        0
                        if projection_counts is None
                        else int(projection_counts[index])
                    ),
                }
                # The shared schema agent owns the exact dataclass branch.  It
                # intentionally receives explicit keyword fields so a
                # probability can never be serialized as q50/quantiles.
                records.append(PredictionRecord(**kwargs))
            return records
        return [
            PredictionRecord(
                instance_id=instance.instance_id,
                sku_id=str(projected_row["sku_id"]),
                predictor_id=self.predictor_id,
                quantiles={
                    "q10": float(projected_row["q10"]),
                    "q50": float(projected_row["q50"]),
                    "q90": float(projected_row["q90"]),
                },
                split=instance.split,
                seed=int(seed),
                raw_quantiles={
                    "q10": float(raw_row["q10"]),
                    "q50": float(raw_row["q50"]),
                    "q90": float(raw_row["q90"]),
                }
                if self.output_policy is not None
                else None,
                output_policy_id=(
                    None
                    if self.output_policy is None
                    else self.output_policy.policy_id
                ),
                projection_count=(
                    0
                    if projection_counts is None
                    else int(projection_counts[index])
                ),
            )
            for index, (raw_row, projected_row) in enumerate(
                zip(raw_rows, projected_rows)
            )
        ]

    def predict_instance(
        self,
        instance: Instance,
        *,
        phase: str | None = None,
        candidate: Mapping[str, Any] | None = None,
        allow_unselected_test: bool = False,
    ) -> DirectPredictionResult:
        """Run one request; malformed output yields no prediction records."""

        split = _validate_direct_request_split(instance.split)
        phase = _validate_direct_phase(split, phase)
        if self.output_policy is not None:
            # This checks only the declared task/label contract, never the
            # target value.  In particular, a StockNet historical binary
            # instance cannot silently enter the continuous excess-return
            # policy.
            self.output_policy.validate_instances([instance])
        if instance.split.startswith("test") and self.require_selection and self._selection is None:
            if not allow_unselected_test:
                raise ValueError(
                    "Direct test prediction requires validation-only prompt/settings selection"
                )
        # Once validation selection has completed, an omitted candidate on a
        # test request means the selected settings.  This keeps a direct arm
        # from accidentally evaluating the base prompt after selection while
        # still allowing explicit candidate requests for the multiseed grid.
        if candidate is None and instance.split.startswith("test") and self._selection is not None:
            candidate = self._selection.selected_candidate
        candidate = dict(candidate or {})
        prompt_version = str(candidate.get("prompt_version", self.prompt_version))
        prompt_setting_id = str(
            candidate.get("prompt_setting_id", candidate.get("setting_id", prompt_version))
        )
        # A registered setting id selects the evidence block; it does not
        # replace an explicitly selected contract version.  The v2 pilot
        # pairs ``prompt_version=demandshift_direct_quantiles_v2`` with
        # ``prompt_setting_id=evidence_neutral_v1``.  Collapsing those fields
        # here would silently route the request back to the legacy prompt and
        # disable the v2 strict-order parser.
        if (
            "prompt_version" not in candidate
            and prompt_setting_id in REGISTERED_PROMPT_SETTING_IDS
        ):
            prompt_version = prompt_setting_id
        candidate["prompt_version"] = prompt_version
        candidate["prompt_setting_id"] = prompt_setting_id
        candidate_kind = canonical_prediction_kind(
            candidate.get("prediction_kind", self.prediction_kind)
        )
        if candidate_kind != self.prediction_kind:
            raise ValueError(
                "Candidate prediction_kind does not match the direct predictor"
            )
        # Keep the historical candidate/identity shape unchanged for the
        # implicit quantile contract.  Explicit information or probability
        # contracts bind their prediction kind in the richer v2 identity.
        if not (
            self.information_contract is None
            and self.prediction_kind == LEGACY_QUANTILE_KIND
            and self.output_policy is None
        ):
            candidate["prediction_kind"] = self.prediction_kind
        temperature = self._candidate_temperature(candidate)
        demo_enabled = bool(candidate.get("demonstrations", self.demonstrations_enabled))
        prompt_mode = str(candidate.get("prompt_mode", "prediction_only"))
        max_examples = int(candidate.get("max_examples", self.max_demonstrations))
        demonstrations = self._training_demonstrations[:max_examples] if demo_enabled else []
        prompt = self.prompt_for(
            instance,
            demonstrations=demonstrations,
            prompt_version=prompt_version,
            prompt_setting_id=prompt_setting_id,
            prompt_mode=prompt_mode,
        )
        identity = self._request_identity(instance, prompt, phase=phase, candidate=candidate)
        identity["demonstrations_sha256"] = _json_digest(demonstrations)
        identity["demonstrations_enabled"] = demo_enabled
        identity["demonstrations_count"] = len(demonstrations)
        # The numerical/context block is shared by both modes and must be
        # represented in both request identities.
        identity["decision_context_sha256"] = _json_digest(
            eligible_optimization_input(
                instance,
                self.task,
                self._optimizer_config,
                information_contract=self._effective_information_contract,
            )
        )
        cache_key = self._cache_key(identity)
        request_hash = _json_digest(identity)
        started_at = datetime.now(UTC).isoformat()
        cached = self.cache_store.load_entry(cache_key)
        if cached is not None:
            return self._cached_result(
                instance,
                cached,
                identity=identity,
                phase=phase,
                started_at=started_at,
                prompt=prompt,
            )
        if self.cache_store.mode == "read":
            if self._redacts_stocknet_private_ids(instance):
                error = DirectCacheMiss(
                    f"Direct prediction cache miss for {self.predictor_id!r}: "
                    f"StockNet instance details omitted; key {cache_key}"
                )
            else:
                error = DirectCacheMiss(
                    f"Direct prediction cache miss for {self.predictor_id!r}: "
                    f"{instance.instance_id!r} key {cache_key}"
                )
            trace = self._trace_record(
                instance,
                identity=identity,
                phase=phase,
                started_at=started_at,
                elapsed=0.0,
                raw_output={"error": str(error)},
                parse_ok=False,
                cache_key=cache_key,
                cached=False,
                usage=None,
                error="cache_miss",
            )
            self._write_trace(trace)
            raise error

        started = time.perf_counter()
        raw_output: Any = None
        output: dict[str, Any] | None = None
        projected_output: dict[str, Any] | None = None
        projection_counts: tuple[int, ...] | None = None
        projection_value_count = 0
        parse_ok = False
        error_text: str | None = None
        attempt: dict[str, Any] = {}
        response_evidence: dict[str, Any] | None = None
        try:
            raw_output, transport_metadata = self._call_transport(
                instance,
                prompt,
                phase=phase,
                candidate={**candidate, "temperature": temperature},
            )
            if isinstance(transport_metadata, Mapping):
                attempt = dict(transport_metadata.get("attempt") or {})
                candidate_evidence = transport_metadata.get("response_evidence")
                if isinstance(candidate_evidence, Mapping) and candidate_evidence:
                    response_evidence = dict(candidate_evidence)
                if self.transport == "cli" and attempt.get("transport_gate_error"):
                    # ``raw_output`` remains the exact stdout captured by the
                    # runner, while this gate prevents any nested JSON from
                    # becoming a forecast after a failed CLI attempt.
                    raise ValueError(str(attempt["transport_gate_error"]))
            if response_evidence is None:
                candidate_evidence = getattr(raw_output, "response_evidence", None)
                if isinstance(candidate_evidence, Mapping) and candidate_evidence:
                    response_evidence = dict(candidate_evidence)
            output = _parse_direct_output(
                raw_output,
                self.task,
                target_ordinals(instance)
                if self._effective_information_contract == DIRECT_INFORMATION_CONTRACT
                else _target_ids(instance),
                output_policy=self.output_policy,
                prediction_kind=self.prediction_kind,
                information_contract=self._effective_information_contract,
                strict_target_order=(
                    canonical_task(self.task) == "demandshift_inventory"
                    and split_prompt_revision(prompt_version)[0]
                    == DEMANDSHIFT_DIRECT_PROMPT_V2
                ),
            )
            if self._effective_information_contract == DIRECT_INFORMATION_CONTRACT:
                # The wire response is validated against opaque per-request
                # ordinals, then restored to real join keys outside the model
                # boundary before projection and PredictionRecord creation.
                output = restore_routing_ids(output, instance)
            projected_output, projection_counts, projection_value_count = (
                self._project_output(output)
            )
            parse_ok = True
        except HostedResponseError as exc:
            error_text = f"{exc.reason}: {exc}"
            response_evidence = dict(exc.response_evidence or {}) or response_evidence
            raw_output = exc.raw_response
            if raw_output is None:
                raw_output = {
                    "error": {
                        "type": type(exc).__name__,
                        "reason": exc.reason,
                        "metadata": dict(exc.metadata),
                    }
                }
        except Exception as exc:  # noqa: BLE001 - terminal provider/parse failure is traced.
            error_text = f"{type(exc).__name__}: {exc}"
            output = None
            projected_output = None
            projection_counts = None
            projection_value_count = 0
            if raw_output is None:
                raw_output = {"error": {"type": type(exc).__name__, "message": str(exc)}}
        elapsed = time.perf_counter() - started
        entry = CacheEntry(
            key=cache_key,
            extractor_ids=[self.predictor_id],
            identity=identity,
            raw_output=raw_output,
            payload=output or {},
            parse_ok=parse_ok,
            elapsed_seconds=elapsed,
            metadata={
                "kind": "direct_llm_prediction",
                "prediction_kind": self.prediction_kind,
                "status": "ok" if parse_ok else "failed",
                "failure_class": None if parse_ok else _failure_class(error_text),
                "error_reason": error_text,
                "retry_count": 0,
                "provider": self.provider,
                "model": self.model,
                "response_evidence": copy.deepcopy(response_evidence),
                "usage": (
                    copy.deepcopy(response_evidence.get("usage"))
                    if isinstance(response_evidence, Mapping)
                    else None
                ),
                "output_policy": (
                    None
                    if self.output_policy is None
                    else self.output_policy.identity()
                ),
                "projection_value_count": int(projection_value_count),
                "projection_record_count": int(
                    sum(count > 0 for count in (projection_counts or ()))
                ),
            },
        )
        self.cache_store.store_entry(entry)
        trace = self._trace_record(
            instance,
            identity=identity,
            phase=phase,
            started_at=started_at,
            elapsed=elapsed,
            raw_output=raw_output,
            parse_ok=parse_ok,
            cache_key=cache_key,
            cached=False,
            usage=(
                response_evidence.get("usage")
                if isinstance(response_evidence, Mapping)
                else None
            ) or _usage_from_value(raw_output),
            error=error_text,
            attempt=attempt,
            response_evidence=response_evidence,
        )
        # Keep the prompt in the raw trace.  It is bounded by the adapter's
        # document caps and is needed to audit exactly what was sent.
        trace["prompt"] = prompt
        self._annotate_projection_trace(
            trace,
            instance=instance,
            raw_output=output,
            projected_output=projected_output,
            projection_counts=projection_counts,
            projection_value_count=projection_value_count,
        )
        self._write_trace(trace)
        records = (
            self._prediction_records(
                instance,
                output,
                projected_output=projected_output,
                projection_counts=projection_counts,
                seed=self.seed,
            )
            if parse_ok and output is not None and projected_output is not None
            else []
        )
        return DirectPredictionResult(
            instance_id=instance.instance_id,
            task=self.task,
            split=instance.split,
            predictor_id=self.predictor_id,
            cache_key=cache_key,
            request_identity_sha256=request_hash,
            parse_ok=parse_ok,
            prediction_records=records,
            output=output,
            raw_output=raw_output,
            trace=trace,
            failure_class=None if parse_ok else _failure_class(error_text),
            error=error_text,
            response_evidence=response_evidence,
            projected_output=projected_output,
            projection_value_count=projection_value_count,
        )

    def predict_split_results(
        self,
        instances: Sequence[Instance],
        *,
        phase: str | None = None,
        candidate: Mapping[str, Any] | None = None,
        allow_unselected_test: bool = False,
    ) -> list[DirectPredictionResult]:
        """Return auditable results, including terminal failures."""

        if not instances:
            return []
        splits = {instance.split for instance in instances}
        if len(splits) != 1:
            raise ValueError("Direct prediction requests must contain one split at a time")
        return [
            self.predict_instance(
                instance,
                phase=phase,
                candidate=candidate,
                allow_unselected_test=allow_unselected_test,
            )
            for instance in instances
        ]

    def predict_split(
        self,
        instances: Sequence[Instance],
        *,
        phase: str | None = None,
        candidate: Mapping[str, Any] | None = None,
        allow_unselected_test: bool = False,
    ) -> list[PredictionRecord]:
        """Return optimizer-compatible records or fail the split."""

        results = self.predict_split_results(
            instances,
            phase=phase,
            candidate=candidate,
            allow_unselected_test=allow_unselected_test,
        )
        failures = [result for result in results if not result.parse_ok]
        if failures:
            raise DirectPredictionFailure(results)
        return [record for result in results for record in result.prediction_records]

    def predict_records(self, *args: Any, **kwargs: Any) -> list[PredictionRecord]:
        """Explicit alias for :meth:`predict_split`."""

        return self.predict_split(*args, **kwargs)

    def predict(self, instance: Instance, **kwargs: Any) -> DirectPredictionResult:
        """Alias for one-instance prediction."""

        return self.predict_instance(instance, **kwargs)

    # -------------------------- validation-only selection

    @staticmethod
    def pinball_loss(instances: Sequence[Instance], records: Sequence[PredictionRecord]) -> float:
        """Mean q10/q50/q90 pinball loss, used only after validation requests."""

        targets: dict[tuple[str, str], float] = {}
        for instance in instances:
            for target in instance.uncertainty_targets.get("sku_targets", []):
                if not isinstance(target, Mapping):
                    raise ValueError("Invalid validation target row")
                targets[(instance.instance_id, str(target["sku_id"]))] = (
                    _realized_target_value(target, "validation target")
                )
        expected_keys = set(targets)
        observed_keys: set[tuple[str, str]] = set()
        losses: list[float] = []
        for record in records:
            key = (record.instance_id, record.sku_id)
            if key not in targets:
                raise ValueError(f"Prediction has no validation target for {key}")
            if key in observed_keys:
                raise ValueError(f"Duplicate validation prediction for {key}")
            observed_keys.add(key)
            target = targets[key]
            for name, quantile in (("q10", 0.10), ("q50", 0.50), ("q90", 0.90)):
                value = float(record.quantiles[name])
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite validation prediction for {key}")
                error = target - value
                losses.append(max(quantile * error, (quantile - 1.0) * error))
        if observed_keys != expected_keys:
            missing = sorted(expected_keys - observed_keys)
            extra = sorted(observed_keys - expected_keys)
            raise ValueError(
                "Validation predictions must cover every target exactly once; "
                f"missing={missing}, extra={extra}"
            )
        if not losses:
            raise ValueError("Cannot score an empty validation split")
        return float(sum(losses) / len(losses))

    @staticmethod
    def brier_loss(
        instances: Sequence[Instance], records: Sequence[PredictionRecord]
    ) -> float:
        """Mean Brier loss for explicit binary-event probability records.

        The target is deliberately read only after validation responses have
        been returned.  Exact one-to-one instance/SKU coverage and binary
        realized labels are required; a malformed panel cannot become a
        neutral score or a valid forecast.
        """

        targets: dict[tuple[str, str], float] = {}
        for instance in instances:
            rows = instance.uncertainty_targets.get("sku_targets")
            if not isinstance(rows, list):
                raise ValueError("Binary validation target rows are required")
            for target in rows:
                if not isinstance(target, Mapping):
                    raise ValueError("Invalid binary validation target row")
                sku_id = target.get("sku_id")
                if not isinstance(sku_id, str) or not sku_id.strip():
                    raise ValueError("Binary validation target sku_id must be non-empty")
                if "realized_risk_event" not in target:
                    raise ValueError(
                        "binary_probability validation requires realized_risk_event"
                    )
                label = _number(
                    target["realized_risk_event"],
                    "binary validation realized_risk_event",
                )
                if label not in {0.0, 1.0}:
                    raise ValueError(
                        "binary validation realized_risk_event must be 0 or 1"
                    )
                key = (instance.instance_id, sku_id)
                if key in targets:
                    raise ValueError(f"Duplicate binary validation target for {key}")
                targets[key] = label
        expected_keys = set(targets)
        observed_keys: set[tuple[str, str]] = set()
        losses: list[float] = []
        for record in records:
            if canonical_prediction_kind(
                getattr(record, "prediction_kind", None)
            ) != BINARY_PROBABILITY_KIND:
                raise ValueError("Brier loss requires binary_probability records")
            key = (record.instance_id, record.sku_id)
            if key not in targets:
                raise ValueError(f"Prediction has no binary validation target for {key}")
            if key in observed_keys:
                raise ValueError(f"Duplicate binary validation prediction for {key}")
            observed_keys.add(key)
            probability = getattr(record, "probability", None)
            if isinstance(probability, bool) or probability is None:
                raise ValueError(f"Missing binary validation probability for {key}")
            probability = _number(probability, f"binary validation probability {key}")
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"Binary validation probability outside [0, 1] for {key}")
            losses.append((probability - targets[key]) ** 2)
        if observed_keys != expected_keys:
            missing = sorted(expected_keys - observed_keys)
            extra = sorted(observed_keys - expected_keys)
            raise ValueError(
                "Binary validation predictions must cover every target exactly once; "
                f"missing={missing}, extra={extra}"
            )
        if not losses:
            raise ValueError("Cannot score an empty binary validation split")
        return float(sum(losses) / len(losses))

    def select(
        self,
        train_instances: Sequence[Instance],
        val_instances: Sequence[Instance],
        *,
        candidates: Sequence[Mapping[str, Any]] | None = None,
        seed: int | None = None,
        optimizer_config: Mapping[str, Any] | None = None,
        criterion: str = "decision",
        selection_config: Mapping[str, Any] | None = None,
    ) -> DirectSelectionResult:
        """Choose prompt/settings on validation and never call test.

        Every candidate is scored on the appropriate predictive panel (Brier
        for explicit probabilities, pinball for legacy quantiles) and the
        configured downstream decision panel.  ``criterion`` only controls
        which of those already-computed panels supplies the primary selected
        candidate; ties are resolved by candidate order, matching the ordinary
        harness grid.
        """

        if any(instance.split != "train" for instance in train_instances):
            raise ValueError("Direct selection training inputs must be split='train'")
        if any(instance.split != "val" for instance in val_instances):
            raise ValueError("Direct selection inputs must be split='val'")
        self.fit(train_instances)
        has_decision_panel = optimizer_config is not None
        configured = dict(selection_config or {})
        selection_profile = configured.get("selection_profile", self.selection_profile)
        if selection_profile is not None:
            selection_profile = str(selection_profile)
        self.selection_profile = selection_profile
        candidate_list = self._candidate_settings(
            candidates,
            selection_profile=selection_profile,
        )
        if selection_profile == FAIR_GRID_PROFILE:
            self._validate_fair_candidate_grid(candidate_list)
        selected_criterion = str(configured.get("criterion", criterion))
        if not has_decision_panel and selected_criterion == "decision":
            selected_criterion = "predictive"
        if selected_criterion not in {"predictive", "decision"}:
            raise ValueError("selection criterion must be 'predictive' or 'decision'")
        if optimizer_config is None:
            # A direct unit caller may only need predictive selection.  The
            # harness always supplies an optimizer, so the explicit fallback
            # keeps the low-level API useful without inventing a decision.
            optimizer_config = {
                "optimizer": "newsvendor_saa",
                "scenario_probabilities": [0.25, 0.5, 0.25],
            }
        # Keep the decision context used by prompt rendering in sync with the
        # optimizer panel even when the low-level API supplies its fallback.
        self._optimizer_config = dict(optimizer_config)
        receipts: list[DirectCandidateScore] = []
        all_results: list[DirectPredictionResult] = []
        for index, candidate in enumerate(candidate_list):
            # Candidate-specific demonstration use is explicit and remains
            # training-only; no candidate sees validation labels in its prompt.
            predictive_metric = (
                "brier_loss"
                if self.prediction_kind == BINARY_PROBABILITY_KIND
                else "mean_pinball_loss"
            )
            results = self.predict_split_results(
                val_instances,
                phase="validation",
                candidate=candidate,
            )
            all_results.extend(results)
            if any(not result.parse_ok for result in results):
                predictive = math.inf
                decision = math.inf
                status = "failed"
                failures = [
                    result.failure_class or "unknown"
                    for result in results
                    if not result.parse_ok
                ]
            else:
                records = [
                    record for result in results for record in result.prediction_records
                ]
                if self.prediction_kind == BINARY_PROBABILITY_KIND:
                    predictive = self.brier_loss(val_instances, records)
                else:
                    predictive = self.pinball_loss(val_instances, records)
                if has_decision_panel:
                    from textpredopt.prediction.selection import (
                        decision_event_keys,
                        decision_records,
                    )

                    decisions = decision_records(
                        list(val_instances),
                        records,
                        dict(optimizer_config),
                        seed=self.seed if seed is None else int(seed),
                    )
                    decision = float(
                        event_weighted_mean(
                            [float(record.regret) for record in decisions],
                            decision_event_keys(
                                list(val_instances), dict(optimizer_config)
                            ),
                        )
                    )
                else:
                    # The low-level unit API permits predictive-only selection;
                    # the harness always supplies an optimizer and therefore
                    # always reports a genuine decision panel.
                    decision = predictive
                status = "ok"
                failures = []
            receipts.append(
                DirectCandidateScore(
                    hyperparameters=copy.deepcopy(candidate),
                    predictive=float(predictive),
                    decision=float(decision),
                    status=status,
                    failures=failures,
                    predictive_metric=predictive_metric,
                )
            )
        # The two prompt modes are paired treatment panels.  A mode whose
        # entire requested validation panel failed has no evidence that can
        # be substituted by the other mode's forecasts.  Fail closed before
        # pooled criterion selection would otherwise hide that missing panel.
        for prompt_mode in {
            str(candidate.get("prompt_mode", "prediction_only"))
            for candidate in candidate_list
        }:
            mode_scores = [
                score
                for score in receipts
                if str(score.hyperparameters.get("prompt_mode", "prediction_only"))
                == prompt_mode
            ]
            for panel in ("predictive", "decision"):
                if mode_scores and not any(
                    math.isfinite(float(getattr(score, panel)))
                    for score in mode_scores
                ):
                    raise DirectPredictionFailure(all_results)
        mode_order = tuple(
            dict.fromkeys(
                str(candidate.get("prompt_mode", "prediction_only"))
                for candidate in candidate_list
            )
        )
        candidate_settings_by_mode = {
            prompt_mode: [
                copy.deepcopy(candidate)
                for candidate in candidate_list
                if str(candidate.get("prompt_mode", "prediction_only"))
                == prompt_mode
            ]
            for prompt_mode in mode_order
        }
        selected_by_mode: dict[str, dict[str, dict[str, Any]]] = {}
        selected_scores_by_mode: dict[str, dict[str, dict[str, float]]] = {}
        for prompt_mode in mode_order:
            mode_scores = [
                (index, score)
                for index, score in enumerate(receipts)
                if str(score.hyperparameters.get("prompt_mode", "prediction_only"))
                == prompt_mode
            ]
            mode_selected: dict[str, dict[str, Any]] = {}
            mode_score_rows: dict[str, dict[str, float]] = {}
            for name in ("predictive", "decision"):
                available = [
                    (index, score)
                    for index, score in mode_scores
                    if math.isfinite(float(getattr(score, name)))
                ]
                if not available:
                    # The fail-closed check above normally raises first.  Keep
                    # this guard for a future score panel added to the receipt.
                    continue
                _, selected_score = min(
                    available,
                    key=lambda item: (float(getattr(item[1], name)), item[0]),
                )
                mode_selected[name] = copy.deepcopy(selected_score.hyperparameters)
                mode_score_rows[name] = {
                    "predictive": float(selected_score.predictive),
                    "decision": float(selected_score.decision),
                }
            if mode_scores and (
                "predictive" not in mode_selected or "decision" not in mode_selected
            ):
                raise DirectPredictionFailure(all_results)
            selected_by_mode[prompt_mode] = mode_selected
            selected_scores_by_mode[prompt_mode] = mode_score_rows
        finite_candidates = [
            (index, score)
            for index, score in enumerate(receipts)
            if math.isfinite(getattr(score, selected_criterion))
        ]
        if not finite_candidates:
            raise DirectPredictionFailure(all_results)
        selected_by_criterion: dict[str, dict[str, Any]] = {}
        selected_scores: dict[str, dict[str, float]] = {}
        for name in ("predictive", "decision"):
            available = [
                (index, score)
                for index, score in enumerate(receipts)
                if math.isfinite(getattr(score, name))
            ]
            if not available:
                # A failed panel has no selected candidate.  The receipt still
                # reports its status and keeps the successful panel available.
                continue
            selected_index, selected_score = min(
                available,
                key=lambda item: (float(getattr(item[1], name)), item[0]),
            )
            selected_by_criterion[name] = copy.deepcopy(
                selected_score.hyperparameters
            )
            selected_scores[name] = {
                "predictive": float(selected_score.predictive),
                "decision": float(selected_score.decision),
            }
        # A panel with no finite candidate has no valid forecast/evidence.  Do
        # not fall back to the other panel or let a missing mapping become an
        # accidental selection.
        if selected_criterion not in selected_by_criterion:
            raise DirectPredictionFailure(all_results)
        selected_candidate = selected_by_criterion[selected_criterion]
        score = selected_scores[selected_criterion][selected_criterion]
        self._selection = DirectSelectionResult(
            predictor_id=self.predictor_id,
            task=self.task,
            seed=self.seed if seed is None else int(seed),
            selected_candidate=copy.deepcopy(selected_candidate),
            selected_score=float(score),
            candidates=receipts,
            primary_criterion=selected_criterion,
            selected_by_criterion=selected_by_criterion,
            selected_scores=selected_scores,
            candidate_settings_by_mode=candidate_settings_by_mode,
            selected_by_mode=selected_by_mode,
            selected_scores_by_mode=selected_scores_by_mode,
            selection_profile=selection_profile,
            prediction_kind=self.prediction_kind,
            prediction_metric=(
                "brier_loss"
                if self.prediction_kind == BINARY_PROBABILITY_KIND
                else "mean_pinball_loss"
            ),
            forecast_statistic=self.forecast_statistic,
        )
        return self._selection

    @property
    def selection(self) -> DirectSelectionResult | None:
        return self._selection


class _FakeDirectClient:
    """Deterministic local backend used only by offline configs and tests."""

    endpoint_kind = "offline_fake_direct"
    base_url = "offline://direct"

    def __init__(self, arm: DirectLLMPredictor) -> None:
        self.arm = arm
        self.calls: list[dict[str, Any]] = []

    def extract_json(
        self,
        *,
        prompt: str,
        schema: dict[str, Any],
        model: str,
        temperature: float,
    ) -> dict[str, Any]:
        del schema
        self.calls.append(
            {"prompt": prompt, "model": model, "temperature": float(temperature)}
        )
        start_marker = "Input JSON:\n"
        end_marker = "\nTraining demonstrations JSON:"
        start = prompt.find(start_marker)
        end = prompt.find(end_marker, start + len(start_marker)) if start >= 0 else -1
        if start < 0 or end < 0:
            raise ValueError("offline fake backend could not locate direct input")
        input_payload = strict_json_loads(
            prompt[start + len(start_marker) : end]
        )
        targets = input_payload.get("targets", [])
        response_id_field = _response_id_field(self.arm.information_contract)
        contract = direct_contract(self.arm.task)
        if self.arm.prediction_kind == BINARY_PROBABILITY_KIND:
            return {
                "predictions": [
                    {response_id_field: str(target[response_id_field]), "probability": 0.5}
                    for target in targets
                ]
            }
        neutral = 0.0 if contract.minimum <= 0.0 <= contract.maximum else contract.minimum
        return {
            "predictions": [
                {
                    response_id_field: str(target[response_id_field]),
                    "q10": neutral,
                    "q50": neutral,
                    "q90": neutral,
                }
                for target in targets
            ]
        }


def build_direct_predictor(
    config: Mapping[str, Any],
    *,
    cache_store: CacheStore | None = None,
    client: Any | None = None,
    trace_dir: str | Path | None = None,
    runner: Any | None = None,
    run_context: Mapping[str, Any] | None = None,
) -> DirectLLMPredictor:
    """Build a direct arm from a config mapping without contacting a backend."""

    payload = dict(config)
    if payload.get("predictor") not in {None, "direct_llm", "direct_prediction", "direct_llm_prediction"}:
        raise ValueError(
            "Direct predictor config must set predictor to direct_llm or direct_prediction"
        )
    return DirectLLMPredictor(
        payload,
        cache_store=cache_store,
        client=client,
        trace_dir=trace_dir,
        runner=runner,
        run_context=run_context,
    )


def is_direct_predictor_config(config: Mapping[str, Any] | None) -> bool:
    """Return whether a predictor config selects the direct LLM path."""

    if not isinstance(config, Mapping):
        return False
    return str(config.get("predictor", "")).strip().lower() in {
        "direct_llm",
        "direct_prediction",
        "direct_llm_prediction",
    }


__all__ = [
    "BINARY_PROBABILITY_KIND",
    "BINARY_PROBABILITY_SCHEMA_VERSIONS",
    "BINARY_PROBABILITY_TASKS",
    "DIRECT_SCHEMA_VERSION",
    "DEMANDSHIFT_DIRECT_PROMPT_V2",
    "DirectCacheMiss",
    "DirectLeakageError",
    "DirectLLMPredictor",
    "DirectPredictionError",
    "DirectPredictionFailure",
    "DirectRuntimeBlocked",
    "DirectPredictionResult",
    "DirectSelectionResult",
    "DirectCandidateScore",
    "DIRECT_CANDIDATE_BUDGET",
    "DIRECT_PROMPT_MODES",
    "FAIR_GRID_PROFILE",
    "build_direct_predictor",
    "canonical_task",
    "canonical_prediction_kind",
    "assert_direct_prompt_input",
    "direct_contract",
    "direct_input_for_instance",
    "direct_instance_schema",
    "direct_json_schema",
    "direct_output_template",
    "direct_row_ids",
    "eligible_anchor_input",
    "render_direct_prompt",
    "is_direct_predictor_config",
    "validate_direct_evaluation_splits",
    "validate_direct_output",
]
