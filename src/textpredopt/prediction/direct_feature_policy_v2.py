"""Opt-in direct ``fitted_anchor_v2`` structured-input boundary.

The direct arm has a different output contract from a fitted predictor, but its
structured information boundary must be the same.  This module is deliberately
small and has no dependency on the direct transport or on target fields.  It
uses the registered task policy helpers for field eligibility and entity-role
semantics, then serializes a sparse model payload.  Registered persistent
entity roles use the same train-vocabulary feature coordinates as the fitted
arm; real ``sku_id`` values remain available to the caller for response joins
and are represented in the output boundary by opaque target ordinals.

The state is fitted from ``Instance.structured_covariates`` on train rows only.
It does not inspect ``uncertainty_targets``, ``semantic_targets_optional``, or
``optimization_metadata``.  A state loaded from JSON is strict and digest
checked before it can transform validation/test rows.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from textpredopt.benchmark.schemas import Instance
from textpredopt.prediction.task_eligible_feature_policy import (
    FEATURE_POLICY_ID,
    FEATURE_POLICY_VERSION,
    UNKNOWN_ENTITY,
    TaskFeatureSpec,
    _entity_value,
    _flatten_eligible,
    _registry_digest,
    _sha256,
    normalize_task,
    task_feature_spec,
)
from textpredopt.representations.stocknet_public_view import (
    assert_stocknet_private_routing_ids_absent,
    assert_stocknet_public_text_safe,
    stocknet_public_view_profile,
)
from textpredopt.representations.stocknet_pseudonymization import CONTRACT as STOCKNET_PSEUDONYMIZATION_CONTRACT
from textpredopt.representations.stocknet_pseudonymization_v2 import CONTRACT as STOCKNET_PSEUDONYMIZATION_CONTRACT_V2


DIRECT_INFORMATION_CONTRACT = "fitted_anchor_v2"
SUPPORTED_STOCKNET_PSEUDONYMIZATION_CONTRACTS = frozenset(
    {STOCKNET_PSEUDONYMIZATION_CONTRACT, STOCKNET_PSEUDONYMIZATION_CONTRACT_V2}
)
DIRECT_FEATURE_STATE_VERSION = "direct_structured_v3"
DIRECT_FEATURE_STATE_SCOPE = "structured_anchor_only"
TARGET_ORDINAL_FIELD = "target_ordinal"
STOCKNET_PUBLIC_ASSET_ID_FIELD = "stocknet_public_asset_id"

_STOCKNET_PUBLIC_ASSET_ID_RE = re.compile(r"^<TICKER:(?:[0-9a-f]{24}|UNKNOWN)>$")
_STOCKNET_PROFILE_FIELDS = frozenset(
    {"contract", "version", "origin_id", "salt_id", "mapping_digest", "train_fit_digest"}
)


class DirectFeaturePolicyError(ValueError):
    """Raised when the opt-in direct information boundary is malformed."""


def _stocknet_profile(instance: Instance) -> dict[str, str]:
    """Return the validated public origin profile required by direct StockNet."""

    try:
        profile = stocknet_public_view_profile(instance)
    except (TypeError, ValueError) as exc:
        raise DirectFeaturePolicyError(
            f"StockNet fitted_anchor_v2 requires a valid pseudonymized origin profile: {exc}"
        ) from exc
    if profile is None:
        raise DirectFeaturePolicyError(
            "StockNet fitted_anchor_v2 requires the origin-specific pseudonymized panel"
        )
    if profile.get("contract") not in SUPPORTED_STOCKNET_PSEUDONYMIZATION_CONTRACTS:
        raise DirectFeaturePolicyError("StockNet pseudonymization contract mismatch")
    return {str(key): str(value) for key, value in profile.items()}


def _stocknet_public_asset_id(instance: Instance) -> str:
    """Read one provider-supplied ticker token, never deriving it from sku_id."""

    _stocknet_profile(instance)
    if not instance.text_docs:
        raise DirectFeaturePolicyError(
            "StockNet fitted_anchor_v2 requires a public asset token on documents"
        )
    values: list[str] = []
    for index, document in enumerate(instance.text_docs):
        value = document.metadata.get(STOCKNET_PUBLIC_ASSET_ID_FIELD)
        if not isinstance(value, str) or not _STOCKNET_PUBLIC_ASSET_ID_RE.fullmatch(value):
            raise DirectFeaturePolicyError(
                f"StockNet document {index} requires an opaque {STOCKNET_PUBLIC_ASSET_ID_FIELD}"
            )
        values.append(value)
    if len(set(values)) != 1:
        raise DirectFeaturePolicyError(
            "StockNet documents disagree on their public asset pseudonym"
        )
    return values[0]


def _canonical_stocknet_profile(value: Any) -> dict[str, str] | None:
    """Validate a serialized origin profile carried by fitted feature state."""

    if value is None:
        return None
    if not isinstance(value, Mapping) or {str(key) for key in value} != _STOCKNET_PROFILE_FIELDS:
        raise DirectFeaturePolicyError("StockNet feature state has a malformed public profile")
    profile = {str(key): str(item) for key, item in value.items()}
    if profile["contract"] not in SUPPORTED_STOCKNET_PSEUDONYMIZATION_CONTRACTS:
        raise DirectFeaturePolicyError("StockNet feature state pseudonymization contract mismatch")
    if not profile["version"].strip() or not profile["origin_id"].strip() or not profile["salt_id"].strip():
        raise DirectFeaturePolicyError("StockNet feature state profile is missing public identity fields")
    if not _hash_ok(profile["mapping_digest"]) or not _hash_ok(profile["train_fit_digest"]):
        raise DirectFeaturePolicyError("StockNet feature state profile digests must be SHA-256")
    return profile


_FORBIDDEN_PARTS = (
    "realized_demand",
    "realized_return",
    "realized_verified_reviews",
    "realized_risk_event",
    "target_value",
    "oracle",
    "outcome",
    "label_value",
    "kev_date",
    "price_at_target",
    "close_to_close_return",
    "target_start",
    "target_end",
)
_FORBIDDEN_EXACT = frozenset(
    {"action", "actions", "solution", "solutions", "oracle_action", "oracle_actions"}
)
_DYNAMIC_ALIGNMENT_NAMES = frozenset(
    {"per_item", "per_item_effects", "item_effects", "sku_effects", "asset_effects", "cve_effects"}
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _hash_ok(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _forbidden_key(key: Any) -> bool:
    lowered = str(key).strip().lower()
    return lowered in _FORBIDDEN_EXACT or any(part in lowered for part in _FORBIDDEN_PARTS)


def _assert_no_target_fields(value: Any, path: str) -> None:
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if _forbidden_key(key):
                raise DirectFeaturePolicyError(
                    f"forbidden target/oracle field at {path}.{key}"
                )
            _assert_no_target_fields(nested, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, nested in enumerate(value):
            _assert_no_target_fields(nested, f"{path}[{index}]")


def _skus(instance: Instance) -> list[Mapping[str, Any]]:
    structured = instance.structured_covariates
    if not isinstance(structured, Mapping):
        raise DirectFeaturePolicyError("structured_covariates must be a mapping")
    raw = structured.get("skus")
    if not isinstance(raw, list) or not raw:
        raise DirectFeaturePolicyError("structured_covariates.skus must be a non-empty list")
    output: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for index, value in enumerate(raw):
        if not isinstance(value, Mapping):
            raise DirectFeaturePolicyError(f"structured_covariates.skus[{index}] must be a mapping")
        sku_id = value.get("sku_id")
        if not isinstance(sku_id, str) or not sku_id.strip():
            raise DirectFeaturePolicyError(f"structured_covariates.skus[{index}].sku_id must be non-empty")
        sku_id = sku_id.strip()
        if sku_id in seen:
            raise DirectFeaturePolicyError("duplicate routing sku_id")
        seen.add(sku_id)
        output.append(value)
    return output


def routing_sku_ids(instance: Instance) -> list[str]:
    """Return the real output/join keys in their declared target order."""

    return [str(sku["sku_id"]) for sku in _skus(instance)]


def target_ordinals(instance: Instance) -> list[str]:
    """Return stable per-request opaque keys for model-visible output rows."""

    return [f"t{index}" for index, _ in enumerate(_skus(instance))]


def _validate_dynamic_alignment(value: Any, *, sku_ids: Sequence[str], path: str) -> None:
    """Reject partial per-item maps/sequences instead of silently dropping them."""

    if isinstance(value, Mapping):
        for key, nested in value.items():
            key_text = str(key)
            if key_text.lower() in _DYNAMIC_ALIGNMENT_NAMES:
                if isinstance(nested, Mapping):
                    keys = {str(item) for item in nested}
                    if keys != set(sku_ids):
                        raise DirectFeaturePolicyError(
                            f"{path}.{key_text} must contain exactly the SKU ids"
                        )
                elif isinstance(nested, Sequence) and not isinstance(nested, (str, bytes, bytearray)):
                    if len(nested) != len(sku_ids):
                        raise DirectFeaturePolicyError(
                            f"{path}.{key_text} sequence length must equal SKU count"
                        )
                else:
                    raise DirectFeaturePolicyError(
                        f"{path}.{key_text} must be an aligned mapping or sequence"
                    )
            _validate_dynamic_alignment(nested, sku_ids=sku_ids, path=f"{path}.{key_text}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, nested in enumerate(value):
            _validate_dynamic_alignment(nested, sku_ids=sku_ids, path=f"{path}[{index}]")


def _anchor_parts(instance: Instance) -> tuple[Mapping[str, Any], list[Mapping[str, Any]]]:
    structured = instance.structured_covariates
    if not isinstance(structured, Mapping):
        raise DirectFeaturePolicyError("structured_covariates must be a mapping")
    _assert_no_target_fields(structured, "structured_covariates")
    skus = _skus(instance)
    sku_ids = [str(sku["sku_id"]) for sku in skus]
    _validate_dynamic_alignment(structured, sku_ids=sku_ids, path="structured_covariates")
    context = structured.get("context", {})
    if not isinstance(context, Mapping):
        raise DirectFeaturePolicyError("structured_covariates.context must be a mapping")
    return context, skus


def _entity_value_for_state(
    spec: TaskFeatureSpec,
    sku: Mapping[str, Any],
    vocabularies: Mapping[str, tuple[str, ...]],
    *,
    public_entity_value: str | None = None,
) -> tuple[str, str] | None:
    """Return the fitted feature field and train-vocabulary value.

    Persistent entity roles are model-visible predictor features in the
    registered fitted policy.  The direct anchor must therefore use the same
    canonical ``sku.<field>=<mapped-value>`` coordinate; only the separate
    response routing field remains opaque and ordinal.
    """

    field = spec.persistent_entity_name
    if field is None or field not in vocabularies:
        return None
    if spec.task_id == "stocknet_portfolio":
        if public_entity_value is None:
            raise DirectFeaturePolicyError(
                "StockNet fitted_anchor_v2 entity features require the provider-supplied public asset token"
            )
        value = public_entity_value
    else:
        value = _entity_value(spec, sku) or UNKNOWN_ENTITY
    vocabulary = vocabularies[field]
    mapped = value if value in vocabulary else UNKNOWN_ENTITY
    return str(field), mapped


def _row_features(
    context: Mapping[str, Any],
    sku: Mapping[str, Any],
    spec: TaskFeatureSpec,
    vocabularies: Mapping[str, tuple[str, ...]],
    *,
    public_entity_value: str | None = None,
) -> dict[str, float]:
    row = _flatten_eligible(
        context, prefix="context", categories=frozenset(spec.context_categories)
    )
    row.update(
        _flatten_eligible(
            sku, prefix="sku", categories=frozenset(spec.sku_categories)
        )
    )
    entity = _entity_value_for_state(
        spec, sku, vocabularies, public_entity_value=public_entity_value
    )
    if entity is not None:
        field, mapped = entity
        # Match the fitted policy's train-vocabulary feature coordinate.  The
        # response still uses target_ordinal and is restored to the routing
        # identifier only after output validation.
        row[f"sku.{field}={mapped}"] = 1.0
    return row


def _context_features(context: Mapping[str, Any], spec: TaskFeatureSpec) -> dict[str, float]:
    """Flatten context without manufacturing a per-SKU entity coordinate."""

    return _flatten_eligible(
        context, prefix="context", categories=frozenset(spec.context_categories)
    )


def _train_anchor_row(instance: Instance, spec: TaskFeatureSpec, vocabularies: Mapping[str, tuple[str, ...]]) -> dict[str, Any]:
    context, skus = _anchor_parts(instance)
    return {
        "instance_id": instance.instance_id,
        "context": _context_features(context, spec),
        "sku_rows": [
            {
                "sku_id": str(sku["sku_id"]),
                "features": _row_features(context, sku, spec, vocabularies),
            }
            for sku in skus
        ],
    }


def _fit_vocabularies(instances: Sequence[Instance], spec: TaskFeatureSpec) -> dict[str, tuple[str, ...]]:
    field = spec.persistent_entity_name
    if field is None:
        return {}
    values: list[str] = []
    for instance in instances:
        _, skus = _anchor_parts(instance)
        public_asset_id = (
            _stocknet_public_asset_id(instance)
            if spec.task_id == "stocknet_portfolio"
            else None
        )
        for sku in skus:
            value = (
                public_asset_id
                if spec.task_id == "stocknet_portfolio"
                else _entity_value(spec, sku)
            )
            if value is not None:
                values.append(value)
    return {field: (UNKNOWN_ENTITY, *sorted(set(values)))}


class DirectFeaturePolicyState:
    """Strict train-only state for the direct structured boundary."""

    def __init__(
        self,
        *,
        policy_id: str,
        task_id: str,
        train_row_count: int,
        train_sku_count: int,
        train_row_hash: str,
        train_anchor_input_hash: str,
        entity_vocabularies: Mapping[str, Sequence[str]],
        feature_names: Sequence[str],
        state_digest: str,
        registry_digest: str,
        stocknet_pseudonymization_profile: Mapping[str, Any] | None = None,
        fit_split: str = "train",
        state_scope: str = DIRECT_FEATURE_STATE_SCOPE,
    ) -> None:
        self.policy_id = str(policy_id)
        self.task_id = normalize_task(task_id)
        self.train_row_count = int(train_row_count)
        self.train_sku_count = int(train_sku_count)
        self.train_row_hash = str(train_row_hash)
        self.train_anchor_input_hash = str(train_anchor_input_hash)
        self.entity_vocabularies = {
            str(key): tuple(str(item) for item in value)
            for key, value in sorted(entity_vocabularies.items())
        }
        self.feature_names = tuple(str(name) for name in feature_names)
        self.state_digest = str(state_digest)
        self.registry_digest = str(registry_digest)
        self.stocknet_pseudonymization_profile = _canonical_stocknet_profile(
            stocknet_pseudonymization_profile
        )
        self.fit_split = str(fit_split)
        self.state_scope = str(state_scope)

    def _payload(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "task_id": self.task_id,
            "train_row_count": self.train_row_count,
            "train_sku_count": self.train_sku_count,
            "train_row_hash": self.train_row_hash,
            "train_anchor_input_hash": self.train_anchor_input_hash,
            "entity_vocabularies": {
                key: list(value) for key, value in sorted(self.entity_vocabularies.items())
            },
            "feature_names": list(self.feature_names),
            "registry_digest": self.registry_digest,
            "stocknet_pseudonymization_profile": self.stocknet_pseudonymization_profile,
            "fit_split": self.fit_split,
            "state_scope": self.state_scope,
        }

    def identity(self) -> dict[str, Any]:
        return {
            "feature_policy_id": self.policy_id,
            "feature_policy_version": FEATURE_POLICY_VERSION,
            "feature_policy_task": self.task_id,
            "feature_policy_registry_digest": self.registry_digest,
            "feature_state_digest": self.state_digest,
            "feature_train_row_hash": self.train_row_hash,
            "feature_train_anchor_input_hash": self.train_anchor_input_hash,
            "feature_train_row_count": self.train_row_count,
            "feature_train_sku_count": self.train_sku_count,
            "vectorizer_feature_names_digest": _digest(list(self.feature_names)),
            "feature_state_scope": self.state_scope,
            "feature_policy_fit_split": self.fit_split,
            "information_contract": DIRECT_INFORMATION_CONTRACT,
        }

    def to_dict(self) -> dict[str, Any]:
        payload = self._payload()
        payload["state_digest"] = self.state_digest
        payload["state_version"] = DIRECT_FEATURE_STATE_VERSION
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DirectFeaturePolicyState":
        if not isinstance(payload, Mapping):
            raise DirectFeaturePolicyError("direct feature state must be a mapping")
        expected = {
            "policy_id", "task_id", "train_row_count", "train_sku_count",
            "train_row_hash", "train_anchor_input_hash", "entity_vocabularies",
            "feature_names", "state_digest", "registry_digest",
            "stocknet_pseudonymization_profile", "fit_split", "state_scope",
            "state_version",
        }
        if set(payload) != expected:
            raise DirectFeaturePolicyError(
                f"direct feature state keys must be exactly {sorted(expected)}"
            )
        if payload["state_version"] != DIRECT_FEATURE_STATE_VERSION:
            raise DirectFeaturePolicyError("unsupported direct feature state version")
        if payload["policy_id"] != FEATURE_POLICY_ID:
            raise DirectFeaturePolicyError("direct feature policy id mismatch")
        if payload["registry_digest"] != _registry_digest():
            raise DirectFeaturePolicyError("direct feature policy registry mismatch")
        task_id = normalize_task(str(payload["task_id"]))
        spec = task_feature_spec(task_id)
        profile = _canonical_stocknet_profile(
            payload["stocknet_pseudonymization_profile"]
        )
        if (task_id == "stocknet_portfolio") != (profile is not None):
            raise DirectFeaturePolicyError(
                "StockNet direct feature state must bind exactly one public origin profile"
            )
        vocab = payload["entity_vocabularies"]
        names = payload["feature_names"]
        if not isinstance(vocab, Mapping) or not isinstance(names, Sequence) or isinstance(names, (str, bytes, bytearray)):
            raise DirectFeaturePolicyError("malformed direct feature state vocabulary/names")
        expected_vocab = {str(spec.persistent_entity_name)} if spec.persistent_entity_name else set()
        if {str(key) for key in vocab} != expected_vocab:
            raise DirectFeaturePolicyError("direct entity vocabulary keys do not match registry")
        if (
            isinstance(payload["train_row_count"], bool)
            or not isinstance(payload["train_row_count"], int)
            or payload["train_row_count"] <= 0
        ):
            raise DirectFeaturePolicyError("train_row_count must be positive")
        if (
            isinstance(payload["train_sku_count"], bool)
            or not isinstance(payload["train_sku_count"], int)
            or payload["train_sku_count"] <= 0
        ):
            raise DirectFeaturePolicyError("train_sku_count must be positive")
        for field, values in vocab.items():
            if not isinstance(field, str) or not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
                raise DirectFeaturePolicyError("direct entity vocabularies must be string sequences")
            values = tuple(values)
            if not values or values[0] != UNKNOWN_ENTITY or any(not isinstance(value, str) or not value for value in values):
                raise DirectFeaturePolicyError("direct entity vocabulary has invalid unknown bucket")
            if len(set(values)) != len(values) or tuple(sorted(values[1:])) != values[1:]:
                raise DirectFeaturePolicyError("direct entity vocabulary must be unique and sorted")
        if any(not isinstance(name, str) or not name for name in names):
            raise DirectFeaturePolicyError("direct feature names must be non-empty strings")
        names = tuple(names)
        if tuple(sorted(names)) != names or len(set(names)) != len(names):
            raise DirectFeaturePolicyError("direct feature names must be canonical sorted unique")
        for key in ("train_row_hash", "train_anchor_input_hash", "state_digest"):
            if not _hash_ok(payload[key]):
                raise DirectFeaturePolicyError(f"{key} must be a lowercase SHA-256")
        state = cls(
            policy_id=str(payload["policy_id"]), task_id=task_id,
            train_row_count=int(payload["train_row_count"]),
            train_sku_count=int(payload["train_sku_count"]),
            train_row_hash=str(payload["train_row_hash"]),
            train_anchor_input_hash=str(payload["train_anchor_input_hash"]),
            entity_vocabularies=vocab, feature_names=names,
            state_digest=str(payload["state_digest"]),
            registry_digest=str(payload["registry_digest"]),
            stocknet_pseudonymization_profile=profile,
            fit_split=str(payload["fit_split"]), state_scope=str(payload["state_scope"]),
        )
        if state.fit_split != "train" or state.state_scope != DIRECT_FEATURE_STATE_SCOPE:
            raise DirectFeaturePolicyError("direct feature state must be train-fitted structured state")
        if state.state_digest != _digest(state._payload()):
            raise DirectFeaturePolicyError("direct feature state digest mismatch")
        return state


def fit_direct_feature_policy_state(train_instances: Sequence[Instance], task: str) -> DirectFeaturePolicyState:
    """Fit direct structured state from train rows without reading labels."""

    rows = list(train_instances)
    if not rows:
        raise DirectFeaturePolicyError("direct feature policy needs non-empty training instances")
    if any(instance.split != "train" for instance in rows):
        raise DirectFeaturePolicyError("direct feature policy state must be fitted on train only")
    task_id = normalize_task(task)
    spec = task_feature_spec(task_id)
    profiles = (
        [_stocknet_profile(instance) for instance in rows]
        if task_id == "stocknet_portfolio"
        else []
    )
    if profiles and any(profile != profiles[0] for profile in profiles[1:]):
        raise DirectFeaturePolicyError(
            "StockNet train rows must share one origin-specific pseudonymization profile"
        )
    profile = profiles[0] if profiles else None
    vocab = _fit_vocabularies(rows, spec)
    all_features: list[dict[str, float]] = []
    anchor_rows: list[dict[str, Any]] = []
    train_row_keys: list[dict[str, Any]] = []
    train_sku_count = 0
    for row_ordinal, instance in enumerate(rows):
        context, skus = _anchor_parts(instance)
        public_asset_id = (
            _stocknet_public_asset_id(instance)
            if task_id == "stocknet_portfolio"
            else None
        )
        context_features = _context_features(context, spec)
        for sku in skus:
            all_features.append(
                _row_features(
                    context,
                    sku,
                    spec,
                    vocab,
                    public_entity_value=public_asset_id,
                )
            )
        marker = (
            {f"sku.{spec.persistent_entity_name}={UNKNOWN_ENTITY}": 0.0}
            if spec.persistent_entity_name
            else {}
        )
        all_features.append({**context_features, **marker})
        fitted_skus = [
            {
                "public_entity_id": (
                    public_asset_id
                    if task_id == "stocknet_portfolio"
                    else str(sku["sku_id"])
                ),
                "features": _row_features(
                    context,
                    sku,
                    spec,
                    vocab,
                    public_entity_value=public_asset_id,
                ),
            }
            for sku in skus
        ]
        if task_id == "stocknet_portfolio":
            # These hashes are included in direct prompts as train-state
            # identity.  Build StockNet identities only from row ordinals,
            # opaque target ordinals, and the provider's public pseudonym;
            # hashing private instance IDs or real sku_id values would still
            # expose a dictionary-attackable encoding of them.
            anchor_rows.append(
                {
                    "train_row_ordinal": row_ordinal,
                    "context": context_features,
                    "skus": [
                        {
                            "target_ordinal": f"t{index}",
                            **fitted_sku,
                        }
                        for index, fitted_sku in enumerate(fitted_skus)
                    ],
                }
            )
            train_row_keys.extend(
                {
                    "train_row_ordinal": row_ordinal,
                    "target_ordinal": f"t{index}",
                }
                for index, _sku in enumerate(skus)
            )
        else:
            anchor_rows.append(
                {
                    "instance_id": instance.instance_id,
                    "context": context_features,
                    "skus": fitted_skus,
                }
            )
            train_row_keys.extend(
                {"instance_id": instance.instance_id, "sku_id": str(sku["sku_id"])}
                for sku in skus
            )
        train_sku_count += len(skus)
    feature_names = tuple(sorted({name for row in all_features for name in row}))
    train_row_hash = _digest(train_row_keys)
    train_anchor_input_hash = _digest(anchor_rows)
    state = DirectFeaturePolicyState(
        policy_id=FEATURE_POLICY_ID, task_id=task_id,
        train_row_count=len(rows), train_sku_count=train_sku_count,
        train_row_hash=train_row_hash,
        train_anchor_input_hash=train_anchor_input_hash,
        entity_vocabularies=vocab, feature_names=feature_names,
        state_digest="", registry_digest=_registry_digest(),
        stocknet_pseudonymization_profile=profile,
    )
    state.state_digest = _digest(state._payload())
    return state


def direct_anchor_input_v2(
    instance: Instance, task: str, state: DirectFeaturePolicyState
) -> dict[str, Any]:
    """Build a sparse v2 model payload using a frozen train-only state."""

    task_id = normalize_task(task)
    if state.task_id != task_id or state.registry_digest != _registry_digest():
        raise DirectFeaturePolicyError("direct feature state does not match task/registry")
    if state.state_digest != _digest(state._payload()):
        raise DirectFeaturePolicyError("direct feature state digest mismatch")
    context, skus = _anchor_parts(instance)
    task_spec = task_feature_spec(task_id)
    public_asset_id: str | None = None
    if task_id == "stocknet_portfolio":
        profile = _stocknet_profile(instance)
        if profile != state.stocknet_pseudonymization_profile:
            raise DirectFeaturePolicyError(
                "StockNet validation/test profile does not match the train-fitted origin profile"
            )
        public_asset_id = _stocknet_public_asset_id(instance)
        try:
            assert_stocknet_public_text_safe(
                instance.text_docs, profile=profile
            )
        except (TypeError, ValueError) as exc:
            raise DirectFeaturePolicyError(
                f"StockNet fitted_anchor_v2 documents are not pseudonymized safely: {exc}"
            ) from exc
    names = set(state.feature_names)
    context_features = {
        key: float(value)
        for key, value in _context_features(context, task_spec).items()
        if key in names
    }
    targets = []
    for index, sku in enumerate(skus):
        raw = _row_features(
            context,
            sku,
            task_spec,
            state.entity_vocabularies,
            public_entity_value=public_asset_id,
        )
        targets.append(
            {
                TARGET_ORDINAL_FIELD: f"t{index}",
                "features": {key: float(value) for key, value in raw.items() if key in names},
            }
        )
    documents = [
        {"doc_type": str(document.doc_type), "text": str(document.text)}
        for document in instance.text_docs
    ]
    if task_id == "stocknet_portfolio":
        try:
            assert_stocknet_private_routing_ids_absent(
                documents,
                private_ids=routing_sku_ids(instance),
            )
        except (TypeError, ValueError) as exc:
            raise DirectFeaturePolicyError(
                f"StockNet fitted_anchor_v2 documents are not pseudonymized safely: {exc}"
            ) from exc
    return {
        "information_contract": DIRECT_INFORMATION_CONTRACT,
        "feature_policy": state.identity(),
        "anchor_context_features": context_features,
        "targets": targets,
        "documents": documents,
    }


def restore_routing_ids(payload: Mapping[str, Any], instance: Instance) -> dict[str, Any]:
    """Map validated opaque response ordinals back to real join keys."""

    expected = target_ordinals(instance)
    routing = routing_sku_ids(instance)
    rows = payload.get("predictions") if isinstance(payload, Mapping) else None
    if not isinstance(rows, list):
        raise DirectFeaturePolicyError("direct v2 response must contain predictions")
    normalized: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping) or TARGET_ORDINAL_FIELD not in row:
            raise DirectFeaturePolicyError("direct v2 response row lacks target_ordinal")
        ordinal = str(row[TARGET_ORDINAL_FIELD])
        if ordinal not in expected:
            raise DirectFeaturePolicyError("unknown direct v2 target ordinal")
        output = {key: value for key, value in row.items() if key != TARGET_ORDINAL_FIELD}
        output["sku_id"] = routing[expected.index(ordinal)]
        normalized.append(output)
    return {"predictions": normalized}


__all__ = [
    "DIRECT_FEATURE_STATE_SCOPE",
    "DIRECT_FEATURE_STATE_VERSION",
    "DIRECT_INFORMATION_CONTRACT",
    "DirectFeaturePolicyError",
    "DirectFeaturePolicyState",
    "TARGET_ORDINAL_FIELD",
    "direct_anchor_input_v2",
    "fit_direct_feature_policy_state",
    "restore_routing_ids",
    "routing_sku_ids",
    "target_ordinals",
]
