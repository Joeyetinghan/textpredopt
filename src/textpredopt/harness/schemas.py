"""Frozen benchmark schemas and validation helpers."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from textpredopt.harness.dataset_versioning import (
    CATEGORY_KEYS,
    EVENT_TYPES,
    SCHEMA_VERSION,
    VALID_SPLITS,
    VOLATILITY_REGIMES,
)
from textpredopt.compat import dataclass, field

JSONDict = dict[str, Any]
_BINARY_SHARED_POLICY_ID = "shared_target_domain_v1"


class SchemaValidationError(ValueError):
    """Raised when a benchmark record violates the frozen contract."""


def _require_non_empty_string(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(f"{name} must be a non-empty string")
    return value


def _require_mapping(name: str, value: Any) -> JSONDict:
    if not isinstance(value, dict):
        raise SchemaValidationError(f"{name} must be a dict")
    return dict(value)


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise SchemaValidationError(f"{name} must be a bool")
    return value


def _require_number(name: str, value: Any) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise SchemaValidationError(f"{name} must be numeric")
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise SchemaValidationError(f"{name} must be finite") from exc
    if not math.isfinite(converted):
        raise SchemaValidationError(f"{name} must be finite")
    return converted


def _coerce_text_docs(items: Iterable[Any]) -> list["TextDocument"]:
    docs: list[TextDocument] = []
    for item in items:
        docs.append(item if isinstance(item, TextDocument) else TextDocument.from_dict(item))
    if not docs:
        raise SchemaValidationError("text_docs must be non-empty")
    return docs


@dataclass(slots=True)
class TextDocument:
    doc_id: str
    text: str
    doc_type: str
    metadata: JSONDict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.doc_id = _require_non_empty_string("doc_id", self.doc_id)
        self.text = _require_non_empty_string("text", self.text)
        self.doc_type = _require_non_empty_string("doc_type", self.doc_type)
        self.metadata = _require_mapping("metadata", self.metadata)

    def to_dict(self) -> JSONDict:
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "doc_type": self.doc_type,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TextDocument":
        return cls(
            doc_id=payload["doc_id"],
            text=payload["text"],
            doc_type=payload["doc_type"],
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass(slots=True)
class Instance:
    instance_id: str
    split: str
    text_docs: list[TextDocument]
    structured_covariates: JSONDict
    semantic_targets_optional: JSONDict | None
    uncertainty_targets: JSONDict
    optimization_metadata: JSONDict

    def __post_init__(self) -> None:
        self.instance_id = _require_non_empty_string("instance_id", self.instance_id)
        if self.split not in VALID_SPLITS:
            raise SchemaValidationError(f"Unsupported split: {self.split}")
        self.text_docs = _coerce_text_docs(self.text_docs)
        self.structured_covariates = _require_mapping(
            "structured_covariates", self.structured_covariates
        )
        if self.semantic_targets_optional is not None:
            self.semantic_targets_optional = validate_inventory_semantic_payload(
                self.semantic_targets_optional
            )
        self.uncertainty_targets = _require_mapping("uncertainty_targets", self.uncertainty_targets)
        self.optimization_metadata = _require_mapping(
            "optimization_metadata", self.optimization_metadata
        )

    def to_dict(self) -> JSONDict:
        return {
            "instance_id": self.instance_id,
            "split": self.split,
            "text_docs": [doc.to_dict() for doc in self.text_docs],
            "structured_covariates": self.structured_covariates,
            "semantic_targets_optional": self.semantic_targets_optional,
            "uncertainty_targets": self.uncertainty_targets,
            "optimization_metadata": self.optimization_metadata,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Instance":
        return cls(
            instance_id=payload["instance_id"],
            split=payload["split"],
            text_docs=list(payload["text_docs"]),
            structured_covariates=dict(payload["structured_covariates"]),
            semantic_targets_optional=payload.get("semantic_targets_optional"),
            uncertainty_targets=dict(payload["uncertainty_targets"]),
            optimization_metadata=dict(payload["optimization_metadata"]),
        )


@dataclass(slots=True)
class ExtractionRecord:
    instance_id: str
    extractor_id: str
    representation_kind: str
    schema_version: str
    features: JSONDict
    raw_output_optional: Any | None
    parse_ok: bool
    cache_key: str

    def __post_init__(self) -> None:
        self.instance_id = _require_non_empty_string("instance_id", self.instance_id)
        self.extractor_id = _require_non_empty_string("extractor_id", self.extractor_id)
        self.representation_kind = _require_non_empty_string(
            "representation_kind", self.representation_kind
        )
        self.schema_version = _require_non_empty_string("schema_version", self.schema_version)
        self.features = _require_mapping("features", self.features)
        self.parse_ok = _require_bool("parse_ok", self.parse_ok)
        self.cache_key = _require_non_empty_string("cache_key", self.cache_key)

    def to_dict(self) -> JSONDict:
        return {
            "instance_id": self.instance_id,
            "extractor_id": self.extractor_id,
            "representation_kind": self.representation_kind,
            "schema_version": self.schema_version,
            "features": self.features,
            "raw_output_optional": self.raw_output_optional,
            "parse_ok": self.parse_ok,
            "cache_key": self.cache_key,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ExtractionRecord":
        return cls(
            instance_id=payload["instance_id"],
            extractor_id=payload["extractor_id"],
            representation_kind=payload["representation_kind"],
            schema_version=payload["schema_version"],
            features=dict(payload["features"]),
            raw_output_optional=payload.get("raw_output_optional"),
            parse_ok=payload["parse_ok"],
            cache_key=payload["cache_key"],
        )


@dataclass(slots=True)
class PredictionRecord:
    instance_id: str
    sku_id: str
    predictor_id: str
    # ``quantiles`` remains in the historical positional slot.  New
    # probability records leave it ``None`` and carry an explicit scalar
    # probability branch below.  Defaults keep both keyword and old
    # positional construction backward compatible.
    quantiles: JSONDict | None = None
    split: str = ""
    seed: int = 0
    raw_quantiles: JSONDict | None = None
    output_policy_id: str | None = None
    projection_count: int = 0
    prediction_kind: str | None = None
    probability: float | None = None
    raw_probability: float | None = None
    output_policy: JSONDict | None = None
    probability_projection_count: int = 0

    def __post_init__(self) -> None:
        self.instance_id = _require_non_empty_string("instance_id", self.instance_id)
        self.sku_id = _require_non_empty_string("sku_id", self.sku_id)
        self.predictor_id = _require_non_empty_string("predictor_id", self.predictor_id)
        if self.split not in VALID_SPLITS:
            raise SchemaValidationError(f"Unsupported split: {self.split}")
        if not isinstance(self.seed, int):
            raise SchemaValidationError("seed must be an integer")

        # Historical payloads do not carry ``prediction_kind``.  Treating a
        # missing value as the legacy quantile branch preserves their exact
        # serialization while allowing the new branch to omit quantiles.
        if self.prediction_kind is None:
            self.prediction_kind = "quantile"
        self.prediction_kind = _require_non_empty_string(
            "prediction_kind", self.prediction_kind
        )
        if self.prediction_kind == "binary_probability":
            self._validate_probability_branch()
        elif self.prediction_kind in {"quantile", "quantile_forecast"}:
            self.prediction_kind = "quantile"
            self._validate_quantile_branch()
        else:
            raise SchemaValidationError(
                f"Unsupported prediction_kind: {self.prediction_kind!r}"
            )

    def _validate_quantile_branch(self) -> None:
        if self.quantiles is None:
            raise SchemaValidationError("quantile records require quantiles")
        self.quantiles = _require_mapping("quantiles", self.quantiles)
        for name in ("q10", "q50", "q90"):
            self.quantiles[name] = _require_number(f"quantiles.{name}", self.quantiles[name])
        if self.raw_quantiles is not None:
            self.raw_quantiles = _require_mapping("raw_quantiles", self.raw_quantiles)
            for name in ("q10", "q50", "q90"):
                self.raw_quantiles[name] = _require_number(
                    f"raw_quantiles.{name}", self.raw_quantiles[name]
                )
            if not (
                self.raw_quantiles["q10"]
                <= self.raw_quantiles["q50"]
                <= self.raw_quantiles["q90"]
            ):
                raise SchemaValidationError("raw_quantiles must be ordered")
        if self.output_policy_id is not None:
            self.output_policy_id = _require_non_empty_string(
                "output_policy_id", self.output_policy_id
            )
            if self.raw_quantiles is None:
                raise SchemaValidationError(
                    "output_policy_id requires lossless raw_quantiles"
                )
            if not (
                self.quantiles["q10"]
                <= self.quantiles["q50"]
                <= self.quantiles["q90"]
            ):
                raise SchemaValidationError(
                    "projected quantiles must be ordered for output-domain records"
                )
        if isinstance(self.projection_count, bool) or not isinstance(
            self.projection_count, int
        ):
            raise SchemaValidationError("projection_count must be a non-negative integer")
        if self.projection_count < 0 or self.projection_count > 3:
            raise SchemaValidationError("projection_count must be between 0 and 3")
        if self.output_policy_id is None and (
            self.raw_quantiles is not None or self.projection_count != 0
        ):
            raise SchemaValidationError(
                "raw_quantiles and projection_count require output_policy_id"
            )
        if any(
            value is not None
            for value in (self.probability, self.raw_probability, self.output_policy)
        ) or self.probability_projection_count != 0:
            raise SchemaValidationError(
                "probability fields require prediction_kind='binary_probability'"
            )

    def _validate_probability_branch(self) -> None:
        if self.quantiles not in (None, {}):
            raise SchemaValidationError(
                "binary probability records must omit quantiles"
            )
        # An empty mapping is an allowed internal compatibility placeholder;
        # it is never serialized by the probability branch.
        self.quantiles = None
        if self.raw_quantiles is not None:
            raise SchemaValidationError(
                "binary probability records must omit raw_quantiles"
            )
        if self.output_policy_id is not None or self.projection_count != 0:
            raise SchemaValidationError(
                "binary probability records use full output_policy and "
                "probability_projection_count"
            )
        if self.probability is None:
            raise SchemaValidationError("binary probability records require probability")
        self.probability = _require_number("probability", self.probability)
        if not 0.0 <= self.probability <= 1.0:
            raise SchemaValidationError("probability must lie in [0, 1]")
        if self.raw_probability is None:
            raise SchemaValidationError(
                "binary probability records require explicit raw_probability"
            )
        self.raw_probability = _require_number("raw_probability", self.raw_probability)
        if isinstance(self.probability_projection_count, bool) or not isinstance(
            self.probability_projection_count, int
        ):
            raise SchemaValidationError(
                "probability_projection_count must be a non-negative integer"
            )
        if self.probability_projection_count < 0 or self.probability_projection_count > 1:
            raise SchemaValidationError(
                "probability_projection_count must be 0 or 1"
            )
        changed = self.raw_probability != self.probability
        if changed != bool(self.probability_projection_count):
            raise SchemaValidationError(
                "probability_projection_count must match raw/projected probability"
            )
        if self.output_policy is None:
            raise SchemaValidationError(
                "binary probability records require full output_policy"
            )
        self.output_policy = _require_mapping("output_policy", self.output_policy)
        for name in ("policy_id", "target_contract", "lower", "upper"):
            if name not in self.output_policy:
                raise SchemaValidationError(
                    f"output_policy is missing resolved field {name!r}"
                )
        policy_id = _require_non_empty_string(
            "output_policy.policy_id", self.output_policy["policy_id"]
        )
        if policy_id != _BINARY_SHARED_POLICY_ID:
            raise SchemaValidationError(
                "binary probability output_policy.policy_id must be "
                f"the registered {_BINARY_SHARED_POLICY_ID!r}"
            )
        _require_non_empty_string(
            "output_policy.target_contract", self.output_policy["target_contract"]
        )
        if self.output_policy["target_contract"] != "binary_event":
            raise SchemaValidationError(
                "binary probability output_policy.target_contract must be 'binary_event'"
            )
        lower = _require_number("output_policy.lower", self.output_policy["lower"])
        if self.output_policy["upper"] is None:
            raise SchemaValidationError("binary output_policy.upper must be finite")
        upper = _require_number("output_policy.upper", self.output_policy["upper"])
        if lower != 0.0 or upper != 1.0:
            raise SchemaValidationError(
                "binary output_policy support must equal the registered [0, 1] domain"
            )

    def to_dict(self) -> JSONDict:
        payload = {
            "instance_id": self.instance_id,
            "sku_id": self.sku_id,
            "predictor_id": self.predictor_id,
            "split": self.split,
            "seed": self.seed,
        }
        if self.prediction_kind == "binary_probability":
            payload.update(
                {
                    "prediction_kind": "binary_probability",
                    "probability": self.probability,
                    "raw_probability": self.raw_probability,
                    "output_policy": self.output_policy,
                    "probability_projection_count": self.probability_projection_count,
                }
            )
            return payload
        payload["quantiles"] = self.quantiles
        if self.output_policy_id is not None:
            payload.update(
                {
                    "raw_quantiles": self.raw_quantiles,
                    "output_policy_id": self.output_policy_id,
                    "projection_count": self.projection_count,
                }
            )
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PredictionRecord":
        kind = payload.get("prediction_kind")
        if kind == "binary_probability":
            return cls(
                instance_id=payload["instance_id"],
                sku_id=payload["sku_id"],
                predictor_id=payload["predictor_id"],
                quantiles={},
                split=payload["split"],
                seed=int(payload["seed"]),
                prediction_kind="binary_probability",
                probability=payload.get("probability"),
                raw_probability=payload.get("raw_probability"),
                output_policy=(
                    None
                    if payload.get("output_policy") is None
                    else dict(payload["output_policy"])
                ),
                probability_projection_count=int(
                    payload.get("probability_projection_count", 0)
                ),
            )
        return cls(
            instance_id=payload["instance_id"],
            sku_id=payload["sku_id"],
            predictor_id=payload["predictor_id"],
            quantiles=dict(payload["quantiles"]),
            split=payload["split"],
            seed=int(payload["seed"]),
            raw_quantiles=(
                None
                if payload.get("raw_quantiles") is None
                else dict(payload["raw_quantiles"])
            ),
            output_policy_id=payload.get("output_policy_id"),
            projection_count=int(payload.get("projection_count", 0)),
        )


@dataclass(slots=True)
class DecisionRecord:
    instance_id: str
    optimizer_id: str
    orders_by_sku: JSONDict
    objective_value: float
    realized_profit: float
    regret: float

    def __post_init__(self) -> None:
        self.instance_id = _require_non_empty_string("instance_id", self.instance_id)
        self.optimizer_id = _require_non_empty_string("optimizer_id", self.optimizer_id)
        self.orders_by_sku = _require_mapping("orders_by_sku", self.orders_by_sku)
        self.objective_value = _require_number("objective_value", self.objective_value)
        self.realized_profit = _require_number("realized_profit", self.realized_profit)
        self.regret = _require_number("regret", self.regret)

    def to_dict(self) -> JSONDict:
        return {
            "instance_id": self.instance_id,
            "optimizer_id": self.optimizer_id,
            "orders_by_sku": self.orders_by_sku,
            "objective_value": self.objective_value,
            "realized_profit": self.realized_profit,
            "regret": self.regret,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DecisionRecord":
        return cls(
            instance_id=payload["instance_id"],
            optimizer_id=payload["optimizer_id"],
            orders_by_sku=dict(payload["orders_by_sku"]),
            objective_value=float(payload["objective_value"]),
            realized_profit=float(payload["realized_profit"]),
            regret=float(payload["regret"]),
        )


def inventory_semantic_template() -> JSONDict:
    return {
        "global_state": {
            "demand_regime": 0,
            "trend_score": 0,
            "volatility_regime": "medium",
            "event_type": "none",
        },
        "group_or_item_effects": {name: 0.0 for name in CATEGORY_KEYS},
        "risk_signals": {"supply_risk": 0.0},
        "confidence": 0.0,
    }


def inventory_json_schema() -> JSONDict:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "global_state": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "demand_regime": {"type": "integer", "minimum": -2, "maximum": 2},
                    "trend_score": {"type": "integer", "minimum": -2, "maximum": 2},
                    "volatility_regime": {"type": "string", "enum": list(VOLATILITY_REGIMES)},
                    "event_type": {"type": "string", "enum": list(EVENT_TYPES)},
                },
                "required": [
                    "demand_regime",
                    "trend_score",
                    "volatility_regime",
                    "event_type",
                ],
            },
            "group_or_item_effects": {
                "type": "object",
                "additionalProperties": False,
                "properties": {name: {"type": "number"} for name in CATEGORY_KEYS},
                "required": list(CATEGORY_KEYS),
            },
            "risk_signals": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"supply_risk": {"type": "number", "minimum": 0.0, "maximum": 1.0}},
                "required": ["supply_risk"],
            },
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "required": ["global_state", "group_or_item_effects", "risk_signals", "confidence"],
    }


def validate_inventory_semantic_payload(payload: Mapping[str, Any]) -> JSONDict:
    if not isinstance(payload, Mapping):
        raise SchemaValidationError("Semantic payload must be a mapping")
    out = inventory_semantic_template()
    global_state = _require_mapping("global_state", payload.get("global_state"))
    group_effects = _require_mapping("group_or_item_effects", payload.get("group_or_item_effects"))
    risk_signals = _require_mapping("risk_signals", payload.get("risk_signals"))
    out["global_state"]["demand_regime"] = int(
        _require_number("global_state.demand_regime", global_state.get("demand_regime"))
    )
    out["global_state"]["trend_score"] = int(
        _require_number("global_state.trend_score", global_state.get("trend_score"))
    )
    volatility = _require_non_empty_string(
        "global_state.volatility_regime", global_state.get("volatility_regime")
    )
    event_type = _require_non_empty_string("global_state.event_type", global_state.get("event_type"))
    if volatility not in VOLATILITY_REGIMES:
        raise SchemaValidationError(f"Invalid volatility_regime: {volatility}")
    if event_type not in EVENT_TYPES:
        raise SchemaValidationError(f"Invalid event_type: {event_type}")
    out["global_state"]["volatility_regime"] = volatility
    out["global_state"]["event_type"] = event_type
    for key in CATEGORY_KEYS:
        out["group_or_item_effects"][key] = _require_number(
            f"group_or_item_effects.{key}", group_effects.get(key)
        )
    out["risk_signals"]["supply_risk"] = max(
        0.0,
        min(1.0, _require_number("risk_signals.supply_risk", risk_signals.get("supply_risk"))),
    )
    out["confidence"] = max(0.0, min(1.0, _require_number("confidence", payload.get("confidence"))))
    return out


def flatten_features(payload: Mapping[str, Any], prefix: str = "") -> dict[str, float]:
    flat: dict[str, float] = {}
    for key, value in payload.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flat.update(flatten_features(value, name))
        elif isinstance(value, bool):
            flat[name] = float(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flat[name] = float(value)
        elif isinstance(value, str):
            flat[f"{name}={value}"] = 1.0
        elif isinstance(value, list):
            for index, item in enumerate(value):
                child_name = f"{name}[{index}]"
                if isinstance(item, Mapping):
                    flat.update(flatten_features(item, child_name))
                elif isinstance(item, str):
                    flat[f"{child_name}={item}"] = 1.0
                elif isinstance(item, (int, float)) and not isinstance(item, bool):
                    flat[child_name] = float(item)
        elif value is None:
            continue
        else:
            raise SchemaValidationError(f"Unsupported feature value type for {name}: {type(value)!r}")
    return flat


def schema_version() -> str:
    return SCHEMA_VERSION
