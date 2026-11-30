"""Safe, anchor-time context for the decision-aware extraction prompt.

The decision-aware arm gives a semantic extractor enough information to know
what the downstream decision structure consumes.  It deliberately uses an
allowlist of optimization inputs rather than serializing an ``Instance``:
targets, oracle quantities, split/evaluation metadata, and source/repository
provenance are therefore unable to enter the prompt by accident.

The returned context is orientation only.  The extractor still returns the
same task schema and is explicitly told not to return a decision or a numeric
forecast.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from textpredopt.harness.schemas import Instance

PromptMode = Literal["prediction_only", "decision_aware"]
PROMPT_MODES: tuple[str, ...] = ("prediction_only", "decision_aware")
DECISION_CONTEXT_VERSION = "decision_context_v2"


_TASK_ALIASES: dict[str, str] = {
    "demandshift": "demandshift_inventory",
    "demandshift_inventory": "demandshift_inventory",
    "demandshift_inventory_v1": "demandshift_inventory",
    "demandshift_inventory_v2": "demandshift_inventory",
    "timemmd": "timemmd_energy",
    "timemmd_energy": "timemmd_energy",
    "timemmd_energy_v1": "timemmd_energy",
    "amazon": "amazon_assortment",
    "amazon_assortment": "amazon_assortment",
    "amazon_assortment_v1": "amazon_assortment",
    "amazon_reviews": "amazon_assortment",
    "amazon_reviews_v1": "amazon_assortment",
    "cyber": "cyberpatch",
    "cyberpatch": "cyberpatch",
    "cyberpatch_v1": "cyberpatch",
    "cyberactwait": "cyberpatch",
    "cyberactwait_v1": "cyberpatch",
    "stocknet": "stocknet_portfolio",
    "stocknet_portfolio": "stocknet_portfolio",
    "stocknet_portfolio_v1": "stocknet_portfolio",
    "stocknet_portfolio_continuous_v1": "stocknet_portfolio",
}


def normalize_prompt_mode(prompt_mode: str | None) -> PromptMode:
    """Validate a prompt-mode setting, defaulting to the historical arm."""

    value = "prediction_only" if prompt_mode is None else str(prompt_mode).strip()
    if value not in PROMPT_MODES:
        choices = ", ".join(PROMPT_MODES)
        raise ValueError(f"prompt_mode must be one of {choices}; got {prompt_mode!r}")
    return value  # type: ignore[return-value]


def _canonical_task(task: str | None) -> str:
    value = "demandshift_inventory" if task is None else str(task).strip().lower().replace("-", "_")
    try:
        return _TASK_ALIASES[value]
    except KeyError as exc:
        raise ValueError(f"Unsupported decision-aware task {task!r}") from exc


def _finite_number(value: Any) -> int | float | None:
    """Return a JSON-safe finite number, or ``None`` for an unusable value."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    converted = float(value)
    if not math.isfinite(converted):
        return None
    if isinstance(value, int):
        return int(value)
    return converted


def _number_if_present(source: Mapping[str, Any], name: str) -> int | float | None:
    value = _finite_number(source.get(name))
    return value


def _aligned_values(
    value: Any,
    *,
    routing_ids: Sequence[str] | None = None,
    target_ordinals: Sequence[str] | None = None,
    field_name: str,
) -> list[Any]:
    """Return per-target values in routing order for the v2 direct boundary."""

    if isinstance(value, Mapping):
        pairs = [(str(key), nested) for key, nested in value.items()]
        if target_ordinals is not None:
            if routing_ids is None:
                raise ValueError(f"{field_name} cannot be aligned without routing ids")
            by_id = {key: nested for key, nested in pairs}
            if len(by_id) != len(pairs) or set(by_id) != set(routing_ids):
                raise ValueError(
                    f"{field_name} must contain exactly the declared routing ids"
                )
            values = [by_id[str(routing_id)] for routing_id in routing_ids]
        else:
            values = [nested for _, nested in pairs]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        values = list(value)
    else:
        return []
    if target_ordinals is not None and len(values) != len(target_ordinals):
        raise ValueError(
            f"{field_name} must have one value per target ordinal; "
            f"expected {len(target_ordinals)}, received {len(values)}"
        )
    return values


def _item_records(
    metadata: Mapping[str, Any],
    allowed_fields: Sequence[str],
    *,
    routing_ids: Sequence[str] | None = None,
    target_ordinals: Sequence[str] | None = None,
    field_name: str = "optimization_metadata.sku_params",
) -> list[dict[str, int | float | str]]:
    """Extract anonymous, finite item parameters from list or mapping forms.

    Item identifiers are intentionally discarded.  They are not needed to
    explain the form of the downstream optimization and can carry product,
    repository, or source-corpus context into an otherwise text-only prompt.
    """

    raw = metadata.get("sku_params")
    if target_ordinals is not None:
        expected_ids = [str(value) for value in (routing_ids or ())]
        if isinstance(raw, Mapping):
            # Mapping keys carry the join identity.  If a producer redundantly
            # includes ``sku_id`` inside a value, require that copy to agree
            # before discarding the identifier from the prompt.
            for key, item in raw.items():
                if not isinstance(item, Mapping):
                    continue
                embedded = item.get("sku_id")
                if embedded is not None and str(embedded) != str(key):
                    raise ValueError(
                        f"{field_name} embedded sku_id must match its mapping key"
                    )
        elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
            # A bare sequence has no safe way to recover a permutation after
            # the direct boundary replaces real IDs with t0..tN.  Require an
            # explicit ID on every record and verify the declared order before
            # anonymizing it; silently accepting length-only alignment would
            # misbind costs to the wrong forecast target.
            sequence_ids: list[str] = []
            for index, item in enumerate(raw):
                if not isinstance(item, Mapping):
                    raise ValueError(
                        f"{field_name}[{index}] must include an explicit sku_id"
                    )
                embedded = item.get("sku_id")
                if not isinstance(embedded, str) or not embedded.strip():
                    raise ValueError(
                        f"{field_name}[{index}] must include an explicit sku_id"
                    )
                sequence_ids.append(embedded.strip())
            if sequence_ids != expected_ids:
                raise ValueError(
                    f"{field_name} sequence sku_id order must match declared routing order"
                )
    values = _aligned_values(
        raw,
        routing_ids=routing_ids,
        target_ordinals=target_ordinals,
        field_name=field_name,
    )
    records: list[dict[str, int | float | str]] = []
    for item in values:
        if not isinstance(item, Mapping):
            continue
        record: dict[str, int | float | str] = {}
        for field_name in allowed_fields:
            number = _number_if_present(item, field_name)
            if number is not None:
                record[field_name] = number
        if target_ordinals is not None:
            record = {"target_ordinal": str(target_ordinals[len(records)]), **record}
        if record:
            records.append(record)
    return records


def _numeric_vector(
    value: Any,
    *,
    routing_ids: Sequence[str] | None = None,
    target_ordinals: Sequence[str] | None = None,
    field_name: str = "optimization input",
) -> list[int | float] | None:
    """Convert an aligned vector to finite scalar values without identifiers."""

    values = _aligned_values(
        value,
        routing_ids=routing_ids,
        target_ordinals=target_ordinals,
        field_name=field_name,
    )
    if not values and value not in ({}, [], ()):
        return None
    output: list[int | float] = []
    for item in values:
        number = _finite_number(item)
        if number is None:
            return None
        output.append(number)
    return output


def _numeric_matrix(value: Any) -> list[list[int | float]] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return None
    rows: list[list[int | float]] = []
    for row in value:
        vector = _numeric_vector(row)
        if vector is None:
            return None
        rows.append(vector)
    return rows


def _assets_count(metadata: Mapping[str, Any]) -> int | None:
    assets = metadata.get("assets")
    if isinstance(assets, Sequence) and not isinstance(assets, (str, bytes, bytearray)):
        return len(assets)
    value = _finite_number(metadata.get("group_size"))
    return None if value is None else int(value)


def _stocknet_direct_portfolio_inputs(
    metadata: Mapping[str, Any],
    *,
    routing_ids: Sequence[str] | None,
    target_ordinals: Sequence[str] | None,
) -> dict[str, Any]:
    """Validate and anonymize StockNet's portfolio-level direct inputs.

    The routing ticker and covariance asset names are used only in this local
    alignment step.  They are never returned, interpolated into errors, or
    added to model-facing context.
    """

    import numpy as np

    if routing_ids is None or target_ordinals is None or len(routing_ids) != 1:
        raise ValueError("StockNet direct context requires exactly one private target")
    if list(target_ordinals) != ["t0"]:
        raise ValueError("StockNet direct context requires target ordinal t0")

    raw_assets = metadata.get("covariance_assets")
    if not isinstance(raw_assets, Sequence) or isinstance(
        raw_assets, (str, bytes, bytearray)
    ):
        raise ValueError("StockNet covariance assets must be a non-empty ordered list")
    assets = [str(value) for value in raw_assets]
    if not assets or any(not value.strip() for value in assets) or len(set(assets)) != len(assets):
        raise ValueError("StockNet covariance assets must be non-empty and unique")
    declared_assets = metadata.get("assets")
    if not isinstance(declared_assets, Sequence) or isinstance(
        declared_assets, (str, bytes, bytearray)
    ):
        raise ValueError("StockNet assets must match the covariance asset order")
    if [str(value) for value in declared_assets] != assets:
        raise ValueError("StockNet assets must match the covariance asset order")

    target_id = str(routing_ids[0])
    if target_id not in assets:
        raise ValueError("StockNet target is absent from the private covariance order")
    target_index = assets.index(target_id)
    size = len(assets)

    raw_matrix = metadata.get("covariance_matrix", metadata.get("covariance"))
    matrix = _numeric_matrix(raw_matrix)
    if matrix is None or len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError("StockNet covariance matrix must be finite and square")
    if "covariance_matrix" in metadata and "covariance" in metadata:
        alias_matrix = _numeric_matrix(metadata.get("covariance"))
        if alias_matrix != matrix:
            raise ValueError("StockNet covariance matrix aliases disagree")
    numeric_matrix = np.asarray(matrix, dtype=float)
    if not np.allclose(numeric_matrix, numeric_matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("StockNet covariance matrix must be symmetric")
    eigenvalues = np.linalg.eigvalsh(numeric_matrix)
    if float(eigenvalues.min()) < -1e-10:
        raise ValueError("StockNet covariance matrix must be positive semidefinite")

    raw_row = metadata.get("covariance_row")
    row = _numeric_vector(raw_row)
    if row is None or len(row) != size:
        raise ValueError("StockNet covariance row must match the portfolio dimension")
    if any(
        not math.isclose(float(actual), float(expected), rel_tol=1e-8, abs_tol=1e-12)
        for actual, expected in zip(row, matrix[target_index], strict=True)
    ):
        raise ValueError("StockNet covariance row does not match the private target row")

    raw_weights = metadata.get("previous_weights")
    if not isinstance(raw_weights, Mapping):
        raise ValueError("StockNet previous weights must be a complete asset mapping")
    weights_by_asset = {str(key): _finite_number(value) for key, value in raw_weights.items()}
    if len(weights_by_asset) != len(raw_weights) or set(weights_by_asset) != set(assets):
        raise ValueError("StockNet previous weights must match the covariance assets")
    if any(value is None or float(value) < 0 for value in weights_by_asset.values()):
        raise ValueError("StockNet previous weights must be finite and non-negative")
    if not math.isclose(
        sum(float(value) for value in weights_by_asset.values()), 1.0,
        rel_tol=1e-8, abs_tol=1e-8,
    ):
        raise ValueError("StockNet previous weights must sum to one")
    previous_weight = _finite_number(metadata.get("previous_weight"))
    target_weight = weights_by_asset[target_id]
    if previous_weight is None or not math.isclose(
        float(previous_weight), float(target_weight), rel_tol=1e-8, abs_tol=1e-8
    ):
        raise ValueError("StockNet scalar previous weight must match the private target")

    # Put this instance's asset first.  Remaining peers preserve the source
    # order, so every numeric vector and both matrix axes remain aligned.  This
    # stable anonymous order does not hide all possible statistical inference
    # about peer ranks; no raw identifier or ticker-to-ordinal crosswalk is
    # exposed by the context.
    permutation = [target_index, *(index for index in range(size) if index != target_index)]
    anonymized_matrix = [
        [matrix[row_index][column_index] for column_index in permutation]
        for row_index in permutation
    ]
    anonymized_row = [row[index] for index in permutation]
    anonymized_weights = [float(weights_by_asset[assets[index]]) for index in permutation]
    return {
        "asset_ordinals": [f"a{index}" for index in range(size)],
        "target_asset_alignment": [
            {"target_ordinal": "t0", "asset_ordinal": "a0"}
        ],
        "covariance_row": anonymized_row,
        "previous_weights": anonymized_weights,
        "covariance_matrix": anonymized_matrix,
    }


_FORM: dict[str, dict[str, Any]] = {
    "demandshift_inventory": {
        "optimization_form": "newsvendor_capacitated",
        "objective": "maximize scenario-weighted expected profit from nonnegative order quantities",
        "constraints": ["q_i >= 0 for every item", "sum_i q_i <= capacity"],
    },
    "timemmd_energy": {
        "optimization_form": "threshold_act_wait",
        "objective": "minimize expected act-or-wait cost across items",
        "constraints": ["a_i is binary: act or wait", "each item is decided independently"],
    },
    "amazon_assortment": {
        "optimization_form": "mnl_assortment",
        "objective": "maximize expected MNL revenue from the offered products",
        "constraints": ["x_i is binary: offer or omit", "sum_i x_i <= cardinality"],
    },
    "cyberpatch": {
        "optimization_form": "budget_knapsack",
        "objective": "maximize expected loss avoided minus action costs",
        "constraints": ["a_i is binary: patch or wait", "sum_i patch_cost_i * a_i <= shared budget"],
    },
    "stocknet_portfolio": {
        "optimization_form": "mean_variance_portfolio",
        "objective": "maximize expected return minus risk_aversion times covariance risk and turnover cost",
        "constraints": ["w_i >= 0", "sum_i w_i = 1", "w_i <= position_limit"],
    },
}


def canonical_optimization_form(task: str | None) -> str:
    """Return the registered downstream optimization form for ``task``."""

    return str(_FORM[_canonical_task(task)]["optimization_form"])


def canonical_objective(task: str | None) -> str:
    """Return the stable natural-language objective contract for ``task``."""

    return str(_FORM[_canonical_task(task)]["objective"])


def canonical_constraints(task: str | None) -> tuple[str, ...]:
    """Return the stable ordered constraint contract for ``task``."""

    return tuple(str(item) for item in _FORM[_canonical_task(task)]["constraints"])


TIMEMMD_DISPLAY_NAMES: dict[str, str] = {
    "loss_if_exploited": "loss_if_price_rises",
    "patch_cost": "prebuy_cost",
    "residual_loss_if_patched": "residual_loss_if_prebought",
}
"""Display-only key names for ``timemmd_energy`` ``sku_params`` records.

Fuel Purchase Timing shares CyberPatch's act-or-wait metadata keys.  Under the
``prompt_fix_v2`` revision the prompt text shows these names instead; metadata,
optimizer, scoring and output schemas keep the original keys.  The new names
sort in the same order as the old ones, and ``wait_cost`` is unchanged.
"""


def display_anchor_inputs(
    context: Mapping[str, Any], *, prompt_version: str | None = None
) -> Any:
    """Return ``context['anchor_inputs']`` as shown to the model.

    Default (no ``prompt_fix_v2`` revision, or any task but ``timemmd_energy``)
    returns the inputs unchanged.  Otherwise returns a copy with the
    ``sku_params`` keys renamed by :data:`TIMEMMD_DISPLAY_NAMES`.
    """

    from textpredopt.representations.prompt_templates import prompt_fix_v2_enabled

    inputs = context.get("anchor_inputs", {})
    if (
        not prompt_fix_v2_enabled(prompt_version)
        or context.get("task") != "timemmd_energy"
        or not isinstance(inputs, Mapping)
        or "sku_params" not in inputs
    ):
        return inputs
    renamed = dict(inputs)
    renamed["sku_params"] = [
        {TIMEMMD_DISPLAY_NAMES.get(key, key): value for key, value in record.items()}
        for record in inputs["sku_params"]
    ]
    return renamed


def _anchor_inputs(
    task: str,
    metadata: Mapping[str, Any],
    *,
    routing_ids: Sequence[str] | None = None,
    target_ordinals: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build the task-specific allowlisted optimization inputs."""

    if task == "demandshift_inventory":
        inputs: dict[str, Any] = {}
        capacity = _number_if_present(metadata, "capacity")
        if capacity is not None:
            inputs["capacity"] = capacity
        params = _item_records(
            metadata,
            ("sell_price", "unit_cost", "salvage_value"),
            routing_ids=routing_ids,
            target_ordinals=target_ordinals,
        )
        if params:
            inputs["sku_params"] = params
        return inputs

    if task == "timemmd_energy":
        params = _item_records(
            metadata,
            ("patch_cost", "wait_cost", "loss_if_exploited", "residual_loss_if_patched"),
            routing_ids=routing_ids,
            target_ordinals=target_ordinals,
        )
        return {"sku_params": params} if params else {}

    if task == "amazon_assortment":
        inputs = {}
        count = _assets_count(metadata)
        if count is not None:
            inputs["candidate_count"] = count
        for name in ("cardinality", "margin_rate", "demand_scale", "prior_attraction"):
            number = _number_if_present(metadata, name)
            if number is not None:
                inputs[name] = number
        # The rolling MNL structure needs one prior attraction per candidate;
        # this value is the anchor-time lagged attraction for the current row.
        prior_values = _numeric_vector(
            metadata.get("prior_attractions"),
            routing_ids=routing_ids,
            target_ordinals=target_ordinals,
            field_name="optimization_metadata.prior_attractions",
        )
        if prior_values is not None:
            inputs["prior_attractions"] = prior_values
        return inputs

    if task == "cyberpatch":
        inputs = {}
        budget_fraction = _number_if_present(metadata, "budget_fraction")
        if budget_fraction is not None:
            inputs["budget_fraction"] = budget_fraction
        params = _item_records(
            metadata,
            ("patch_cost", "wait_cost", "loss_if_exploited", "residual_loss_if_patched"),
            routing_ids=routing_ids,
            target_ordinals=target_ordinals,
        )
        if params:
            inputs["sku_params"] = params
        return inputs

    if task == "stocknet_portfolio":
        inputs = {}
        count = _assets_count(metadata)
        if count is not None:
            inputs["asset_count"] = count
        for name in (
            "cash_rate_daily",
            "risk_aversion",
            "position_limit",
            "turnover_cost",
            "previous_weight",
            "covariance_observations",
            "covariance_lookback_days",
            "covariance_ridge",
        ):
            number = _number_if_present(metadata, name)
            if number is not None:
                inputs[name] = number
        if target_ordinals is not None:
            inputs.update(
                _stocknet_direct_portfolio_inputs(
                    metadata,
                    routing_ids=routing_ids,
                    target_ordinals=target_ordinals,
                )
            )
            return inputs
        for source_name, output_name in (
            ("covariance_row", "covariance_row"),
            ("previous_weights", "previous_weights"),
        ):
            vector = _numeric_vector(
                metadata.get(source_name),
                routing_ids=routing_ids,
                target_ordinals=target_ordinals,
                field_name=f"optimization_metadata.{source_name}",
            )
            if vector is not None:
                inputs[output_name] = vector
        matrix = _numeric_matrix(
            metadata.get("covariance_matrix", metadata.get("covariance"))
        )
        if matrix is not None:
            inputs["covariance_matrix"] = matrix
        return inputs

    raise ValueError(f"No optimization context registered for task {task!r}")


# These are static, decision-relevant optimizer settings.  They are kept
# separate from the instance metadata allowlist because the direct arm may
# receive them from the optimizer configuration rather than from each
# instance.  Solver names, seeds, oracle settings, and arbitrary config keys
# are intentionally excluded.
_OPTIMIZER_INPUT_FIELDS: dict[str, tuple[str, ...]] = {
    "demandshift_inventory": ("capacity",),
    "timemmd_energy": ("threshold_override",),
    "amazon_assortment": ("cardinality", "margin_rate", "demand_scale"),
    "cyberpatch": ("budget_fraction",),
    "stocknet_portfolio": ("risk_aversion", "position_limit", "turnover_cost"),
}


def _optimizer_inputs(
    task: str, optimizer_config: Mapping[str, Any] | None
) -> dict[str, int | float]:
    """Return only registered finite scalar settings from an optimizer config."""

    if not isinstance(optimizer_config, Mapping):
        return {}
    return {
        name: number
        for name in _OPTIMIZER_INPUT_FIELDS[task]
        if (number := _number_if_present(optimizer_config, name)) is not None
    }


def _instance_routing_ids(instance: Instance | None) -> list[str] | None:
    if instance is None:
        return None
    structured = instance.structured_covariates
    raw_skus = structured.get("skus") if isinstance(structured, Mapping) else None
    if not isinstance(raw_skus, Sequence) or isinstance(raw_skus, (str, bytes, bytearray)):
        raise ValueError("v2 decision context requires structured_covariates.skus")
    routing_ids: list[str] = []
    for index, sku in enumerate(raw_skus):
        if not isinstance(sku, Mapping):
            raise ValueError(f"structured_covariates.skus[{index}] must be a mapping")
        value = sku.get("sku_id")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("v2 decision context requires non-empty routing sku_id values")
        routing_ids.append(value.strip())
    if not routing_ids or len(set(routing_ids)) != len(routing_ids):
        raise ValueError("v2 decision context requires unique routing sku_id values")
    return routing_ids


def optimization_context(
    task: str | None,
    instance: Instance | None = None,
    optimizer_config: Mapping[str, Any] | None = None,
    *,
    opaque_target_ordinals: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return the complete allowlisted context for one anchor instance.

    ``instance=None`` returns the static, input-free template used for prompt
    identity rendering.  When supplied, ``optimizer_config`` contributes only
    the registered finite scalar settings in ``_OPTIMIZER_INPUT_FIELDS``.
    Prompt mode controls whether the textual formulation is rendered; it does
    not control which allowlisted anchor inputs are available.
    """

    canonical = _canonical_task(task)
    form = _FORM[canonical]
    metadata = {} if instance is None else instance.optimization_metadata
    routing_ids = _instance_routing_ids(instance) if opaque_target_ordinals is not None else None
    if opaque_target_ordinals is not None:
        target_ordinals = [str(value) for value in opaque_target_ordinals]
        if routing_ids is None or len(target_ordinals) != len(routing_ids):
            raise ValueError("opaque target ordinals must align with routing targets")
        if target_ordinals != [f"t{index}" for index in range(len(target_ordinals))]:
            raise ValueError("opaque target ordinals must be canonical t0..tN")
    else:
        target_ordinals = None
    anchor_inputs = _anchor_inputs(
        canonical,
        metadata,
        routing_ids=routing_ids,
        target_ordinals=target_ordinals,
    )
    if target_ordinals is not None:
        # Every per-target vector in this context uses the same explicit
        # ordinal order; raw routing IDs never cross the direct v2 boundary.
        anchor_inputs["target_ordinals"] = target_ordinals
    # Configuration values are a fallback/override for static optimizer
    # inputs.  Instance metadata remains the source for item-specific values;
    # the merge only admits the explicit scalar allowlist above.
    anchor_inputs.update(_optimizer_inputs(canonical, optimizer_config))
    return {
        "context_version": DECISION_CONTEXT_VERSION,
        "task": canonical,
        "optimization_form": canonical_optimization_form(canonical),
        "objective": canonical_objective(canonical),
        "constraints": list(canonical_constraints(canonical)),
        "anchor_inputs": anchor_inputs,
    }


def optimization_context_hash(context: Mapping[str, Any]) -> str:
    """Hash the exact allowlisted context carried by a request."""

    encoded = json.dumps(
        dict(context), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def render_optimization_context(
    context: Mapping[str, Any], *, prompt_version: str | None = None
) -> str:
    """Render one deterministic, concise context block for a prompt."""

    constraints = "\n".join(f"- {item}" for item in context.get("constraints", []))
    inputs = json.dumps(
        display_anchor_inputs(context, prompt_version=prompt_version),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return (
        "Downstream optimization context for feature orientation (anchor-visible inputs only):\n"
        f"optimization_form: {context.get('optimization_form', '')}\n"
        f"Objective: {context.get('objective', '')}\n"
        f"Constraints:\n{constraints}\n"
        f"Anchor-visible optimization inputs: {inputs}\n"
        "Use this context only to interpret which text signals may matter. "
        "Return the required semantic feature schema exactly; do not return a decision, action, probability, or numeric forecast."
    )


def render_anchor_inputs(
    context: Mapping[str, Any], *, prompt_version: str | None = None
) -> str:
    """Render the numeric/context section shared by both prompt modes.

    Prediction-only prompting receives this section verbatim.  The
    decision-aware renderer includes the same JSON under the full formulation
    block, so the treatment contrast is limited to objective, constraint, and
    optimization-form instructions.
    """

    inputs = json.dumps(
        display_anchor_inputs(context, prompt_version=prompt_version),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return (
        "Anchor-visible optimization inputs (shared across prompt modes): "
        f"{inputs}\n"
        "Use these inputs only as numeric/context covariates. Return the "
        "required semantic feature schema exactly; do not return a decision, "
        "action, probability, or numeric forecast."
    )


def prediction_only_context_hash(context: Mapping[str, Any] | None = None) -> str:
    """Return the hash for the context shared with prediction-only prompts."""

    return optimization_context_hash({} if context is None else context)
