"""Opt-in fitted-side task-eligible feature policy v2.

This module is intentionally isolated from the historical feature builder.  A
caller has to construct :class:`TaskEligibleFeaturePolicy` explicitly and fit
it on training instances before transforming validation or test instances.
The default v1 path therefore keeps its old feature names, cache identities,
and feature coordinates.

The policy operates at the structured-feature boundary.  It removes routing
identifiers and literal dates, retains registered categories and finite
anchor-time numerics, and gives the few approved persistent entities a
training-only vocabulary with one fixed unknown bucket.  Semantic extraction
features are kept, but a per-item semantic mapping is selected by row and
emitted under fixed field names so an identifier never becomes a semantic
feature coordinate.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from textpredopt.benchmark.schemas import ExtractionRecord, Instance
from textpredopt.compat import dataclass
from textpredopt.prediction.features import (
    INTERACTION_PREFIX,
    DictVectorizerLite,
    FeatureTable,
)


FEATURE_POLICY_ID = "task_eligible_feature_policy_v2"
FEATURE_POLICY_VERSION = "v2"
UNKNOWN_ENTITY = "__UNKNOWN__"

TASK_IDS: tuple[str, ...] = (
    "demandshift_inventory",
    "timemmd_energy",
    "amazon_assortment",
    "cyberpatch",
    "stocknet_portfolio",
)

_TASK_ALIASES = {
    "demandshift": "demandshift_inventory",
    "demandshift_inventory": "demandshift_inventory",
    "timemmd": "timemmd_energy",
    "timemmd_energy": "timemmd_energy",
    "timemmd_energy_act_wait": "timemmd_energy",
    "amazon": "amazon_assortment",
    "amazon_assortment": "amazon_assortment",
    "amazon_reviews": "amazon_assortment",
    "amazon_reviews_quarterly_demand": "amazon_assortment",
    "cyber": "cyberpatch",
    "cyberpatch": "cyberpatch",
    "cyber_threshold_act_wait": "cyberpatch",
    "cyberactwait": "cyberpatch",
    "stocknet": "stocknet_portfolio",
    "stocknet_portfolio": "stocknet_portfolio",
}


@dataclass(frozen=True, slots=True)
class TaskFeatureSpec:
    """Frozen field registry for one task."""

    task_id: str
    persistent_entity_name: str | None
    context_categories: tuple[str, ...]
    sku_categories: tuple[str, ...]


_SPECS: dict[str, TaskFeatureSpec] = {
    "demandshift_inventory": TaskFeatureSpec(
        task_id="demandshift_inventory",
        persistent_entity_name="sku_id",
        context_categories=("region", "region_bucket"),
        sku_categories=("category", "region_bucket"),
    ),
    "timemmd_energy": TaskFeatureSpec(
        task_id="timemmd_energy",
        persistent_entity_name="sku_id",
        context_categories=(),
        sku_categories=(),
    ),
    "amazon_assortment": TaskFeatureSpec(
        task_id="amazon_assortment",
        persistent_entity_name="base_item_id",
        context_categories=(),
        sku_categories=(),
    ),
    "cyberpatch": TaskFeatureSpec(
        task_id="cyberpatch",
        persistent_entity_name=None,
        context_categories=(),
        sku_categories=(
            "cwe_id",
            "cvss_attack_vector",
            "cvss_attack_complexity",
            "cvss_privileges_required",
            "cvss_user_interaction",
        ),
    ),
    "stocknet_portfolio": TaskFeatureSpec(
        task_id="stocknet_portfolio",
        persistent_entity_name="sku_id",
        context_categories=(),
        sku_categories=("sector",),
    ),
}

# Names which describe labels, split membership, routing, or literal dates.
# The test suite also exercises these names in nested mappings to ensure the
# exclusion happens before generic flattening.
_EXCLUDED_NAMES = frozenset(
    {
        "instance_id",
        "sku_id",
        "cve_id",
        "item_id",
        "asset_id",
        "record_id",
        "target_id",
        "document_id",
        "split_semantic",
        "task_type",
        "label",
        "label_type",
        "realized_demand",
        "realized_return",
        "realized_verified_reviews",
        "realized_risk_event",
        "realized_outcome",
        "oracle_quantiles",
        "oracle_solution",
        "outcome",
        "target_quarter",
        "target_start",
        "target_end",
        "target_date",
        "anchor_date",
        "anchor_week_start",
        "observation_date",
        "source_observation_date",
        "label_observation_date",
        "published_date",
        "epss_feature_date",
        "kev_date",
        "date",
        "timestamp",
        "split",
        "split_name",
    }
)
_DYNAMIC_SEMANTIC_NAMES = frozenset(
    {
        "per_item",
        "per_item_effects",
        "item_effects",
        "sku_effects",
        "asset_effects",
        "cve_effects",
    }
)
_ENTITY_SOURCE_KEYS = frozenset({"sku_id", "base_item_id"})


def _registry_digest() -> str:
    """Digest the static policy registry that defines feature eligibility.

    A serialized state is only meaningful with the same registered task
    roles, exclusion rules, and semantic alignment rules.  Keeping this
    digest in the state makes a copied or stale state fail closed instead of
    silently changing coordinates when the registry evolves.
    """

    return _sha256(
        {
            "policy_id": FEATURE_POLICY_ID,
            "policy_version": FEATURE_POLICY_VERSION,
            "task_ids": list(TASK_IDS),
            "aliases": sorted(_TASK_ALIASES.items()),
            "specs": {
                task: {
                    "persistent_entity_name": spec.persistent_entity_name,
                    "context_categories": list(spec.context_categories),
                    "sku_categories": list(spec.sku_categories),
                }
                for task, spec in sorted(_SPECS.items())
            },
            "excluded_names": sorted(_EXCLUDED_NAMES),
            "dynamic_semantic_names": sorted(_DYNAMIC_SEMANTIC_NAMES),
            "entity_source_keys": sorted(_ENTITY_SOURCE_KEYS),
            "unknown_entity": UNKNOWN_ENTITY,
        }
    )


def _is_amazon_quarter_label(value: Any) -> bool:
    """Mirror the adapter's ``parse_quarter_label`` validation contract."""

    text = str(value).strip().upper()
    if "Q" not in text:
        return False
    year_text, quarter_text = text.split("Q", 1)
    try:
        int(year_text)
        quarter = int(quarter_text)
    except (TypeError, ValueError):
        return False
    return 1 <= quarter <= 4


def normalize_task(task: str) -> str:
    """Return one registered task ID."""

    key = str(task).strip().lower().replace("-", "_")
    try:
        return _TASK_ALIASES[key]
    except KeyError as exc:
        raise ValueError(f"Unsupported feature-policy task: {task!r}") from exc


def task_feature_spec(task: str) -> TaskFeatureSpec:
    """Return the immutable field registry for ``task``."""

    return _SPECS[normalize_task(task)]


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _leaf_name(name: str) -> str:
    return str(name).rsplit(".", 1)[-1].strip().lower()


def _is_excluded_name(name: str) -> bool:
    """Reject labels, IDs, split fields, and unregistered date-like leaves."""

    leaf = _leaf_name(name)
    if leaf in _EXCLUDED_NAMES:
        return True
    if leaf.endswith("_date") or leaf.endswith("_timestamp"):
        return True
    if leaf.startswith("realized_") or leaf.startswith("oracle_"):
        return True
    if leaf.startswith("target_"):
        return True
    # Absolute quarter labels are date-like bookkeeping; quarter_of_year is a
    # registered calendar feature and is intentionally retained.
    if leaf in {"quarter", "year_month", "week_start"}:
        return True
    return False


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _flatten_eligible(
    payload: Mapping[str, Any],
    *,
    prefix: str,
    categories: frozenset[str],
) -> dict[str, float]:
    """Flatten only registered strings and finite anchor-time numerics."""

    output: dict[str, float] = {}
    for raw_key, value in payload.items():
        key = str(raw_key)
        leaf = _leaf_name(key)
        if _is_excluded_name(key) or leaf in _ENTITY_SOURCE_KEYS:
            continue
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            output.update(
                _flatten_eligible(value, prefix=name, categories=categories)
            )
            continue
        number = _finite_number(value)
        if number is not None:
            output[name] = number
            continue
        if isinstance(value, str):
            if leaf in categories and value.strip():
                output[f"{name}={value}"] = 1.0
            continue
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            # Numeric vectors are already registered numeric inputs; strings in
            # arbitrary lists are not admitted because their coordinate
            # semantics are not registered by this policy.
            for index, item in enumerate(value):
                item_number = _finite_number(item)
                if item_number is not None:
                    output[f"{name}[{index}]"] = item_number
    return output


def _entity_value(spec: TaskFeatureSpec, sku: Mapping[str, Any]) -> str | None:
    if spec.persistent_entity_name is None:
        return None
    if spec.persistent_entity_name == "base_item_id":
        explicit = sku.get("base_item_id")
        if isinstance(explicit, str) and explicit.strip():
            return explicit.strip()
        raw = sku.get("sku_id")
        if isinstance(raw, str):
            # The adapter constructs this key as ``item_id@quarter_label``.
            # Split the final validated quarter suffix so an item ID containing
            # ``@`` remains collision-safe (``a@b@2024Q1`` -> ``a@b``).
            base, separator, quarter = raw.strip().rpartition("@")
            if separator and base and _is_amazon_quarter_label(quarter):
                return base
        return None
    raw = sku.get(spec.persistent_entity_name)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _target_for_sku(instance: Instance, sku_id: str) -> Mapping[str, Any]:
    targets = instance.uncertainty_targets.get("sku_targets", [])
    if not isinstance(targets, Sequence):
        raise ValueError("Instance uncertainty_targets.sku_targets must be a sequence")
    for target in targets:
        if isinstance(target, Mapping) and str(target.get("sku_id")) == sku_id:
            return target
    raise ValueError(f"Missing target for feature row {instance.instance_id!r}/{sku_id!r}")


def _realized_value(target: Mapping[str, Any]) -> float:
    for key in (
        "realized_risk_event",
        "realized_demand",
        "realized_return",
        "realized_verified_reviews",
    ):
        if key in target:
            value = _finite_number(target[key])
            if value is None:
                raise ValueError(f"Target field {key!r} must be finite")
            return value
    raise ValueError("No supported realized target field is present")


def _oracle_vector(target: Mapping[str, Any]) -> list[float]:
    raw = target.get("oracle_quantiles", {})
    if not isinstance(raw, Mapping):
        return [0.0, 0.0, 0.0]
    return [float(raw.get(key, 0.0)) for key in ("q10", "q50", "q90")]


def _semantic_flatten(value: Any, prefix: str) -> dict[str, float]:
    """Flatten semantic values while suppressing identifier leaves."""

    if isinstance(value, Mapping):
        output: dict[str, float] = {}
        for key, nested in value.items():
            key_text = str(key)
            if _is_excluded_name(key_text) or _leaf_name(key_text) in _ENTITY_SOURCE_KEYS:
                continue
            output.update(_semantic_flatten(nested, f"{prefix}.{key_text}"))
        return output
    number = _finite_number(value)
    if number is not None:
        return {prefix: number}
    if isinstance(value, str) and value.strip():
        return {f"{prefix}={value}": 1.0}
    return {}


def _semantic_row_features(
    extraction: ExtractionRecord | None,
    *,
    sku_id: str,
    row_index: int,
    row_count: int,
    row_ids: Sequence[str] | None = None,
) -> dict[str, float]:
    """Keep fixed semantic fields and align dynamic fields to the current row.

    Dynamic semantic maps are accepted only when their keys cover every SKU
    exactly (or are the explicit zero-based row-index form).  A partial map
    would otherwise silently turn one item's semantic signal into a missing
    feature, which changes the fitted coordinate semantics.
    """

    if extraction is None:
        return {}
    if not extraction.parse_ok:
        raise ValueError(f"Cannot use failed extraction {extraction.instance_id!r}")
    ordered_row_ids = tuple(str(value) for value in (row_ids or (sku_id,)))
    if len(ordered_row_ids) != row_count or len(set(ordered_row_ids)) != row_count:
        raise ValueError("Semantic extraction row ids must be complete and unique")
    if not 0 <= row_index < row_count or ordered_row_ids[row_index] != str(sku_id):
        raise ValueError("Semantic extraction row index does not match its SKU id")
    output: dict[str, float] = {}
    for raw_key, value in extraction.features.items():
        key = str(raw_key)
        if _leaf_name(key) not in _DYNAMIC_SEMANTIC_NAMES:
            output.update(_semantic_flatten(value, f"extract::{key}"))
            continue
        selected: Any = None
        if isinstance(value, Mapping):
            key_by_text = {str(item): item for item in value}
            if len(key_by_text) != len(value):
                raise ValueError(
                    f"Semantic field {key!r} has colliding mapping keys"
                )
            actual_keys = set(key_by_text)
            sku_keys = set(ordered_row_ids)
            index_keys = {str(index) for index in range(row_count)}
            if actual_keys == sku_keys:
                selected = value[key_by_text[str(sku_id)]]
            elif actual_keys == index_keys:
                selected = value[key_by_text[str(row_index)]]
            else:
                raise ValueError(
                    f"Semantic field {key!r} must contain exactly the SKU ids "
                    "or every zero-based row index"
                )
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            if len(value) != row_count:
                raise ValueError(
                    f"Semantic field {key!r} sequence length must equal SKU count"
                )
            selected = value[row_index]
        else:
            raise ValueError(
                f"Semantic field {key!r} must be an aligned mapping or sequence"
            )
        if selected is not None:
            # The key is the fixed semantic field name; the routing ID used to
            # select it is deliberately absent from the resulting coordinate.
            output.update(_semantic_flatten(selected, f"extract::{key}"))
    return output


@dataclass(frozen=True, slots=True)
class TaskFeatureState:
    """Train-only state needed to transform later splits."""

    policy_id: str
    task_id: str
    train_row_count: int
    train_row_hash: str
    entity_vocabularies: dict[str, tuple[str, ...]]
    feature_names: tuple[str, ...]
    state_digest: str
    registry_digest: str = ""

    def identity(self) -> dict[str, Any]:
        """Return the fitted policy identifiers and training-row hashes."""
        return {
            "feature_policy_id": self.policy_id,
            "feature_policy_version": FEATURE_POLICY_VERSION,
            "feature_policy_task": self.task_id,
            "feature_policy_registry_digest": self.registry_digest,
            "feature_state_digest": self.state_digest,
            "feature_train_row_hash": self.train_row_hash,
            # The historical key is retained for compatibility; this explicit
            # name makes clear that the policy state hash is row-ID based.
            "feature_train_row_id_hash": self.train_row_hash,
            "feature_policy_fit_split": "train",
            "vectorizer_feature_names_digest": _sha256(list(self.feature_names)),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the training vocabulary and ordered feature names."""
        return {
            "policy_id": self.policy_id,
            "task_id": self.task_id,
            "train_row_count": self.train_row_count,
            "train_row_hash": self.train_row_hash,
            "entity_vocabularies": {
                key: list(value) for key, value in sorted(self.entity_vocabularies.items())
            },
            "feature_names": list(self.feature_names),
            "state_digest": self.state_digest,
            "registry_digest": self.registry_digest,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TaskFeatureState":
        """Validate and restore a serialized feature policy state."""
        if not isinstance(payload, Mapping):
            raise ValueError("Feature-policy state must be a mapping")
        expected_keys = {
            "policy_id",
            "task_id",
            "train_row_count",
            "train_row_hash",
            "entity_vocabularies",
            "feature_names",
            "state_digest",
            "registry_digest",
        }
        if set(payload) != expected_keys:
            raise ValueError(
                "Feature-policy state keys must be exactly "
                f"{sorted(expected_keys)}"
            )
        if str(payload.get("policy_id")) != FEATURE_POLICY_ID:
            raise ValueError("Unsupported feature-policy state identity")
        if str(payload.get("registry_digest")) != _registry_digest():
            raise ValueError("Feature-policy registry digest mismatch")
        vocab = payload.get("entity_vocabularies", {})
        names = payload.get("feature_names", [])
        if (
            not isinstance(vocab, Mapping)
            or isinstance(vocab, (str, bytes, bytearray))
            or not isinstance(names, Sequence)
            or isinstance(names, (str, bytes, bytearray))
        ):
            raise ValueError("Malformed feature-policy state")
        task_id = normalize_task(str(payload.get("task_id")))
        spec = task_feature_spec(task_id)
        expected_vocab_keys = (
            {str(spec.persistent_entity_name)}
            if spec.persistent_entity_name is not None
            else set()
        )
        if {str(key) for key in vocab} != expected_vocab_keys:
            raise ValueError("Feature-policy state vocabulary keys do not match task registry")
        train_row_count = payload.get("train_row_count")
        if isinstance(train_row_count, bool) or not isinstance(train_row_count, int) or train_row_count <= 0:
            raise ValueError("Feature-policy train_row_count must be a positive integer")
        train_row_hash = payload.get("train_row_hash")
        state_digest = payload.get("state_digest")
        if (
            not isinstance(train_row_hash, str)
            or len(train_row_hash) != 64
            or any(char not in "0123456789abcdef" for char in train_row_hash)
            or not isinstance(state_digest, str)
            or len(state_digest) != 64
            or any(char not in "0123456789abcdef" for char in state_digest)
        ):
            raise ValueError("Feature-policy state hashes must be lowercase SHA-256 values")
        if any(not isinstance(name, str) for name in names):
            raise ValueError("Feature-policy feature names must be strings")
        feature_names = tuple(names)
        if any(not name for name in feature_names) or len(set(feature_names)) != len(feature_names):
            raise ValueError("Feature-policy feature names must be non-empty and unique")
        if tuple(sorted(feature_names)) != feature_names:
            raise ValueError("Feature-policy feature names must use canonical sorted order")
        vocabularies: dict[str, tuple[str, ...]] = {}
        for key, value in vocab.items():
            if not isinstance(key, str) or not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
                raise ValueError("Feature-policy entity vocabularies must be string sequences")
            sequence = tuple(value)
            if not sequence or sequence[0] != UNKNOWN_ENTITY:
                raise ValueError("Feature-policy vocabularies must start with the unknown bucket")
            if any(not isinstance(item, str) or not item for item in sequence):
                raise ValueError("Feature-policy vocabulary values must be non-empty strings")
            if len(set(sequence)) != len(sequence) or tuple(sorted(sequence[1:])) != sequence[1:]:
                raise ValueError("Feature-policy vocabulary values must be unique and sorted")
            vocabularies[key] = tuple(sequence)
        state = cls(
            policy_id=str(payload["policy_id"]),
            task_id=task_id,
            train_row_count=train_row_count,
            train_row_hash=train_row_hash,
            entity_vocabularies=vocabularies,
            feature_names=feature_names,
            state_digest=state_digest,
            registry_digest=str(payload["registry_digest"]),
        )
        if state.state_digest != _state_digest_payload(state):
            raise ValueError("Feature-policy state digest mismatch")
        return state


def _state_digest_payload(state: TaskFeatureState) -> str:
    return _sha256(
        {
            "policy_id": state.policy_id,
            "task_id": state.task_id,
            "train_row_count": state.train_row_count,
            "train_row_hash": state.train_row_hash,
            "registry_digest": state.registry_digest,
            "entity_vocabularies": {
                key: list(value) for key, value in sorted(state.entity_vocabularies.items())
            },
            "feature_names": list(state.feature_names),
        }
    )


class TaskEligibleFeaturePolicy:
    """Fit and apply the registered v2 structured-feature policy."""

    policy_id = FEATURE_POLICY_ID

    def __init__(self, task: str, *, target_field: str | None = None) -> None:
        """Bind a task and an optional explicit training target field."""
        self.target_field = target_field
        self.task_id = normalize_task(task)
        self.spec = task_feature_spec(self.task_id)

    def _validate_train(self, instances: Sequence[Instance]) -> list[Instance]:
        rows = list(instances)
        if not rows:
            raise ValueError("Feature-policy fitting requires non-empty training instances")
        if any(instance.split != "train" for instance in rows):
            raise ValueError("Feature-policy state must be fitted on train instances only")
        return rows

    def _skus(self, instance: Instance) -> list[Mapping[str, Any]]:
        raw = instance.structured_covariates.get("skus")
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)) or not raw:
            raise ValueError("structured_covariates.skus must be a non-empty sequence")
        if any(not isinstance(item, Mapping) for item in raw):
            raise ValueError("structured_covariates.skus entries must be mappings")
        skus = [item for item in raw if isinstance(item, Mapping)]
        sku_ids = [str(item.get("sku_id", "")).strip() for item in skus]
        if any(not sku_id for sku_id in sku_ids):
            raise ValueError("Every SKU row needs a non-empty routing sku_id")
        if len(set(sku_ids)) != len(sku_ids):
            raise ValueError("structured_covariates.skus contains duplicate routing sku_id values")
        return skus

    def _entity_values(self, instances: Sequence[Instance]) -> list[str]:
        if self.spec.persistent_entity_name is None:
            return []
        values: list[str] = []
        for instance in instances:
            for sku in self._skus(instance):
                value = _entity_value(self.spec, sku)
                if value is not None:
                    values.append(value)
        return values

    def _fit_vocabularies(self, instances: Sequence[Instance]) -> dict[str, tuple[str, ...]]:
        field = self.spec.persistent_entity_name
        if field is None:
            return {}
        values = self._entity_values(instances)
        # Eligibility is a static task-role decision in ``_SPECS``.  Once a
        # field is declared persistent, every distinct train value is retained,
        # including singleton values; validation/test values outside this
        # frozen vocabulary map to the one registered unknown bucket.
        return {str(field): tuple([UNKNOWN_ENTITY, *sorted(set(values))])}

    def _row_features(
        self,
        instance: Instance,
        extraction: ExtractionRecord | None,
        *,
        vocabularies: Mapping[str, tuple[str, ...]],
        row_index: int,
        row_count: int,
        row_ids: Sequence[str],
        interactions: bool,
    ) -> dict[str, float]:
        context = instance.structured_covariates.get("context", {})
        if not isinstance(context, Mapping):
            raise ValueError("structured_covariates.context must be a mapping")
        row = _flatten_eligible(
            context,
            prefix="context",
            categories=frozenset(self.spec.context_categories),
        )
        skus = self._skus(instance)
        sku = skus[row_index]
        row.update(
            _flatten_eligible(
                sku,
                prefix="sku",
                categories=frozenset(self.spec.sku_categories),
            )
        )
        entity_field = self.spec.persistent_entity_name
        if entity_field is not None and entity_field in vocabularies:
            value = _entity_value(self.spec, sku) or UNKNOWN_ENTITY
            vocabulary = vocabularies[entity_field]
            mapped = value if value in vocabulary else UNKNOWN_ENTITY
            row[f"sku.{entity_field}={mapped}"] = 1.0
        row.update(
            _semantic_row_features(
                extraction,
                sku_id=str(sku.get("sku_id", "")),
                row_index=row_index,
                row_count=row_count,
                row_ids=row_ids,
            )
        )
        if interactions and extraction is not None:
            effects = extraction.features.get("group_or_item_effects")
            category = str(sku.get("category", ""))
            base_demand = _finite_number(sku.get("base_demand")) or 0.0
            if isinstance(effects, Mapping):
                for effect_category, effect_value in sorted(effects.items()):
                    number = _finite_number(effect_value)
                    if number is None:
                        continue
                    bound = number * float(category == str(effect_category))
                    row[f"{INTERACTION_PREFIX}eff_x_cat.{effect_category}"] = bound
                    row[f"{INTERACTION_PREFIX}eff_x_cat_x_base.{effect_category}"] = bound * base_demand
        return row

    def _rows(
        self,
        instances: Sequence[Instance],
        extractions: Sequence[ExtractionRecord] | None,
        *,
        vocabularies: Mapping[str, tuple[str, ...]],
        interactions: bool,
    ) -> tuple[list[tuple[str, str]], list[dict[str, float]], list[float], list[list[float]], list[str]]:
        records = list(extractions or [])
        extraction_ids = [str(record.instance_id) for record in records]
        if len(extraction_ids) != len(set(extraction_ids)):
            raise ValueError("Semantic extraction records contain duplicate instance ids")
        expected_ids = [str(instance.instance_id) for instance in instances]
        if extraction_ids and extraction_ids != expected_ids:
            raise ValueError(
                "Semantic extraction records must cover instances in exact input order"
            )
        extraction_map = {record.instance_id: record for record in records}
        row_keys: list[tuple[str, str]] = []
        rows: list[dict[str, float]] = []
        realized: list[float] = []
        oracle: list[list[float]] = []
        splits: list[str] = []
        for instance in instances:
            skus = self._skus(instance)
            extraction = extraction_map.get(instance.instance_id)
            row_ids = [str(sku.get("sku_id", "")).strip() for sku in skus]
            for index, sku in enumerate(skus):
                sku_id = str(sku.get("sku_id", ""))
                if not sku_id:
                    raise ValueError("Every SKU row needs a routing sku_id")
                target = _target_for_sku(instance, sku_id)
                row_keys.append((instance.instance_id, sku_id))
                rows.append(
                    self._row_features(
                        instance,
                        extraction,
                        vocabularies=vocabularies,
                        row_index=index,
                        row_count=len(skus),
                        row_ids=row_ids,
                        interactions=interactions,
                    )
                )
                realized.append(_realized_value(target) if self.target_field is None else float(target[self.target_field]))
                oracle.append(_oracle_vector(target))
                splits.append(instance.split)
        return row_keys, rows, realized, oracle, splits

    def fit(
        self,
        train_instances: Sequence[Instance],
        train_extractions: Sequence[ExtractionRecord] | None = None,
        *,
        interactions: bool = False,
    ) -> TaskFeatureState:
        """Fit vocabulary and feature coordinates on train rows only."""

        rows = self._validate_train(train_instances)
        vocabularies = self._fit_vocabularies(rows)
        row_keys, feature_rows, _, _, _ = self._rows(
            rows,
            train_extractions,
            vocabularies=vocabularies,
            interactions=interactions,
        )
        # Include a zero-valued unknown coordinate even when no training row is
        # unseen.  This makes validation/test unknown handling deterministic.
        marker_rows = list(feature_rows)
        for field, vocabulary in vocabularies.items():
            del vocabulary
            marker_rows.append({f"sku.{field}={UNKNOWN_ENTITY}": 0.0})
        vectorizer = DictVectorizerLite().fit(marker_rows)
        train_row_hash = _sha256(
            [
                {
                    "instance_id": instance_id,
                    "sku_id": sku_id,
                }
                for instance_id, sku_id in row_keys
            ]
        )
        state_without_digest = TaskFeatureState(
            policy_id=FEATURE_POLICY_ID,
            task_id=self.task_id,
            train_row_count=len(row_keys),
            train_row_hash=train_row_hash,
            entity_vocabularies={
                key: tuple(value) for key, value in sorted(vocabularies.items())
            },
            feature_names=tuple(vectorizer.feature_names_),
            state_digest="",
            registry_digest=_registry_digest(),
        )
        digest = _state_digest_payload(state_without_digest)
        return TaskFeatureState(
            policy_id=state_without_digest.policy_id,
            task_id=state_without_digest.task_id,
            train_row_count=state_without_digest.train_row_count,
            train_row_hash=state_without_digest.train_row_hash,
            entity_vocabularies=state_without_digest.entity_vocabularies,
            feature_names=state_without_digest.feature_names,
            state_digest=digest,
            registry_digest=state_without_digest.registry_digest,
        )

    @staticmethod
    def vectorizer(state: TaskFeatureState) -> DictVectorizerLite:
        """Reconstruct the exact train-fitted coordinate map from state."""

        if not isinstance(state, TaskFeatureState):
            raise ValueError("Feature-policy vectorizer requires TaskFeatureState")
        if state.registry_digest != _registry_digest():
            raise ValueError("Feature-policy registry digest mismatch")
        if state.state_digest != _state_digest_payload(state):
            raise ValueError("Feature-policy state digest mismatch")
        vectorizer = DictVectorizerLite()
        vectorizer.feature_names_ = list(state.feature_names)
        vectorizer.index_ = {name: index for index, name in enumerate(state.feature_names)}
        return vectorizer

    def transform(
        self,
        instances: Sequence[Instance],
        extractions: Sequence[ExtractionRecord] | None,
        state: TaskFeatureState,
        *,
        interactions: bool = False,
    ) -> FeatureTable:
        """Transform any later split using the frozen train-only state."""

        if state.policy_id != FEATURE_POLICY_ID or state.task_id != self.task_id:
            raise ValueError("Feature-policy state does not match this policy")
        if state.registry_digest != _registry_digest():
            raise ValueError("Feature-policy registry digest mismatch")
        if state.state_digest != _state_digest_payload(state):
            raise ValueError("Feature-policy state digest mismatch")
        row_keys, rows, realized, oracle, splits = self._rows(
            list(instances),
            extractions,
            vocabularies=state.entity_vocabularies,
            interactions=interactions,
        )
        matrix = self.vectorizer(state).transform(rows)
        return FeatureTable(
            row_keys=row_keys,
            splits=splits,
            feature_names=list(state.feature_names),
            feature_dicts=rows,
            matrix=matrix,
            realized=np.asarray(realized, dtype=float),
            oracle_quantiles=np.asarray(oracle, dtype=float),
        )

    def fit_transform(
        self,
        train_instances: Sequence[Instance],
        train_extractions: Sequence[ExtractionRecord] | None = None,
        *,
        interactions: bool = False,
    ) -> tuple[TaskFeatureState, FeatureTable]:
        """Fit the policy on training inputs and transform those same rows."""
        state = self.fit(train_instances, train_extractions, interactions=interactions)
        return state, self.transform(
            train_instances,
            train_extractions,
            state,
            interactions=interactions,
        )


def bind_feature_policy_identity(
    identity: Mapping[str, Any],
    state: TaskFeatureState,
    *,
    source_config_identity: Any | None = None,
) -> dict[str, Any]:
    """Add policy/state identity to a config, cache, or result identity."""

    output = dict(identity)
    output.update(state.identity())
    if source_config_identity is not None:
        output["source_config_identity"] = source_config_identity
    return output


def policy_config_identity(
    config: Mapping[str, Any],
    *,
    task: str,
    state: TaskFeatureState | None = None,
    source_config_identity: Any | None = None,
) -> dict[str, Any]:
    """Return an opt-in config identity without mutating legacy config."""

    output = dict(config)
    output["feature_policy_id"] = FEATURE_POLICY_ID
    output["feature_policy_version"] = FEATURE_POLICY_VERSION
    output["feature_policy_task"] = normalize_task(task)
    if state is not None:
        output.update(state.identity())
    if source_config_identity is not None:
        output["source_config_identity"] = source_config_identity
    return output


__all__ = [
    "FEATURE_POLICY_ID",
    "FEATURE_POLICY_VERSION",
    "UNKNOWN_ENTITY",
    "TASK_IDS",
    "TaskFeatureSpec",
    "TaskFeatureState",
    "TaskEligibleFeaturePolicy",
    "bind_feature_policy_identity",
    "normalize_task",
    "policy_config_identity",
    "task_feature_spec",
]
