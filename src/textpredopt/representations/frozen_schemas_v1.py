"""Provide pinned extraction schemas for the paper pipeline.

The schemas cover Inventory Planning, Fuel Purchase Timing, Retail Assortment,
Patch Prioritization, and Stock Portfolio. Build uses them to render Pred and
Dec requests. Evaluate uses them to validate replies and supply neutral features
when parsing fails. Each schema is a packaged JSON file with a fixed SHA-256.

Opt-in is by schema version name: an extractor config whose ``schema_version``
is one of :data:`FROZEN_SCHEMA_VERSIONS` builds the frozen-schema extractor
classes in :mod:`textpredopt.representations.frozen_schema_extractors_v1`.

Field types (the only ones the schema rule allows):

``boolean``
    JSON ``true``/``false``; stored as 1.0/0.0.
``signed_score``
    A number in [-1, 1].  Graded values such as 0.33, 0.67, 0.5 or 1 are
    ordinary members of this range; the field definition, not the validator,
    says which values it uses.
``bounded_score`` and ``confidence``
    A number in [0, 1].
``categorical``
    One of the listed levels (the first level is ``none`` for every frozen
    categorical field and is the neutral default).

The validator rejects a reply that is not an object, lacks a field, has a field
of the wrong type (a boolean where a number is expected, a string for a
boolean), a non-finite number, or a categorical value outside its levels.
Numbers outside a field's range are clamped into it, the convention of the
existing validators.  Keys that are not frozen fields are dropped.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from functools import lru_cache
from importlib.resources import files
from typing import Any

FROZEN_SCHEMA_DIR = files(__package__).joinpath("schemas")

#: sha256 of each shipped frozen schema file, which holds only the ordered field
#: definitions.  A file that differs is not loaded.
FROZEN_SCHEMA_PINS: dict[str, str] = {
    "inventory_planning": "a987e7914ac7b92395f530add1755cba3b6fe5942b0d3506930c3d2dc1bb22c6",
    "fuel_purchase_timing": "cc1ef2fca1f8ae6683810476b6b3c5517e83281230878121f71237b6e7528558",
    "stock_portfolio": "8cb53903dad8f6d320eb6d37890c6e0e1aa3d8fac1134b0ef20eb61f51f91b48",
    "patch_prioritization": "c0e40fe24f9b5e0190e9025ef880e3a76bd1d06e1d8a3cdf9e5a69dbfa3e4fc1",
    "product_assortment": "23322ad14a580917d838806059ed497ac742150e562ffdbd71d1b319edd222ca",
}

#: Explicit opt-in Inventory schema, version 2 (Pred and Dec rerun). v1 stays the default and keeps its pin.
V2_SCHEMA_VERSION = "inventory_planning_frozen_v2"
FROZEN_SCHEMA_PINS_V2: dict[str, str] = {
    "inventory_planning": "424e732ccd3c6703126a0f407b1cffac76b63649c2561414369cb3dd5e5986a1",
}
#: Canonical (sorted keys, compact) sha256 of the v2 decoder json_schema.
INVENTORY_V2_JSON_SCHEMA_SHA256 = "bda43b1c0c915356edbd4db3b690fc9890330bd19fed3e382634ef24450b114c"
V2_FILE_NAMES: dict[str, str] = {"inventory_planning": "inventory_planning_v2.json"}

#: Frozen schema name -> (canonical task id of the registry, extractor type).
FROZEN_SCHEMA_TASKS: dict[str, tuple[str, str]] = {
    "inventory_planning": ("demandshift_inventory", "llm_json"),
    "fuel_purchase_timing": ("timemmd_energy", "timemmd_llm_json"),
    "stock_portfolio": ("stocknet_portfolio", "stocknet_llm_json"),
    "patch_prioritization": ("cyberpatch", "cyber_llm_json"),
    "product_assortment": ("amazon_assortment", "amazon_llm_json"),
}

#: ``schema_version`` value of an extractor config that opts in.
FROZEN_SCHEMA_VERSIONS: dict[str, str] = {
    f"{name}_frozen_v1": name for name in FROZEN_SCHEMA_PINS
}
FROZEN_SCHEMA_VERSIONS[V2_SCHEMA_VERSION] = "inventory_planning"

FIELD_TYPES = ("boolean", "signed_score", "bounded_score", "categorical", "confidence")
MAX_FIELDS = 16

SIGNED_MINIMUM = -1.0
SIGNED_MAXIMUM = 1.0


class FrozenSchemaError(ValueError):
    """Raised when a frozen schema file is missing, altered or malformed."""


def frozen_schema_name(schema_version: str | None) -> str | None:
    """Return the frozen schema name for an opt-in schema version, else ``None``."""

    if schema_version is None:
        return None
    return FROZEN_SCHEMA_VERSIONS.get(str(schema_version))


def _finite_number(value: Any, *, minimum: float, maximum: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Expected a number, got {type(value)!r}")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError("Expected a finite number")
    return max(minimum, min(maximum, converted))


class FrozenSchema:
    """One loaded, hash-checked frozen schema."""

    def __init__(self, name: str, raw: bytes, version: str = "v1") -> None:
        """Load the frozen field definitions from their JSON bytes."""
        self.name = name
        self.sha256 = hashlib.sha256(raw).hexdigest()
        document = json.loads(raw)
        fields = document.get("fields")
        if not isinstance(fields, list) or not fields:
            raise FrozenSchemaError(f"{name}: no fields")
        if len(fields) > MAX_FIELDS:
            raise FrozenSchemaError(f"{name}: more than {MAX_FIELDS} fields")
        seen: set[str] = set()
        for field in fields:
            field_name = field.get("name")
            if not field_name or field_name in seen:
                raise FrozenSchemaError(f"{name}: empty or repeated field name")
            seen.add(field_name)
            if field.get("type") not in FIELD_TYPES:
                raise FrozenSchemaError(f"{name}.{field_name}: unknown type")
            if not str(field.get("definition", "")).strip():
                raise FrozenSchemaError(f"{name}.{field_name}: no definition")
            if field["type"] == "categorical":
                levels = field.get("levels")
                if not levels or levels[0] != "none" or len(set(levels)) != len(levels):
                    raise FrozenSchemaError(f"{name}.{field_name}: bad levels")
        if fields[-1]["name"] != "confidence" or fields[-1]["type"] != "confidence":
            raise FrozenSchemaError(f"{name}: last field must be confidence")
        self.fields: tuple[dict[str, Any], ...] = tuple(fields)
        self.field_names: tuple[str, ...] = tuple(f["name"] for f in fields)
        self.task, self.extractor_type = FROZEN_SCHEMA_TASKS[name]
        self.schema_version = f"{name}_frozen_{version}"

    def json_schema(self) -> dict[str, Any]:
        """Return the JSON schema the decoder receives and the prompt prints."""

        properties: dict[str, Any] = {}
        for field in self.fields:
            kind = field["type"]
            node: dict[str, Any]
            if kind == "boolean":
                node = {"type": "boolean"}
            elif kind == "signed_score":
                node = {"type": "number", "minimum": SIGNED_MINIMUM, "maximum": SIGNED_MAXIMUM}
            elif kind in ("bounded_score", "confidence"):
                node = {"type": "number", "minimum": 0.0, "maximum": 1.0}
            else:
                node = {"type": "string", "enum": list(field["levels"])}
            node["description"] = field["definition"]
            properties[field["name"]] = node
        return {
            "type": "object",
            "additionalProperties": False,
            "properties": properties,
            "required": list(self.field_names),
        }

    def template(self) -> dict[str, Any]:
        """Return the neutral vector used when a reply cannot be parsed."""

        return {
            field["name"]: ("none" if field["type"] == "categorical" else 0.0)
            for field in self.fields
        }

    def validate(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Validate one model reply; raise ``ValueError`` when it is malformed."""

        if not isinstance(payload, Mapping):
            raise ValueError(f"{self.name} payload must be a mapping")
        output = self.template()
        for field in self.fields:
            name = field["name"]
            if name not in payload:
                raise ValueError(f"{name} is missing")
            value = payload[name]
            kind = field["type"]
            if kind == "boolean":
                if not isinstance(value, bool):
                    raise ValueError(f"{name} must be boolean")
                output[name] = float(value)
            elif kind == "signed_score":
                output[name] = _finite_number(
                    value, minimum=SIGNED_MINIMUM, maximum=SIGNED_MAXIMUM
                )
            elif kind in ("bounded_score", "confidence"):
                output[name] = _finite_number(value, minimum=0.0, maximum=1.0)
            else:
                if not isinstance(value, str) or value not in field["levels"]:
                    raise ValueError(f"{name} must be one of {field['levels']}")
                output[name] = value
        return output


@lru_cache(maxsize=None)
def load_frozen_schema(name: str) -> FrozenSchema:
    """Load one frozen schema after checking its file hash against the pin."""

    if name not in FROZEN_SCHEMA_PINS:
        raise FrozenSchemaError(f"Unknown frozen schema {name!r}")
    path = FROZEN_SCHEMA_DIR / f"{name}.json"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise FrozenSchemaError(f"Cannot read frozen schema file {path}") from exc
    digest = hashlib.sha256(raw).hexdigest()
    if digest != FROZEN_SCHEMA_PINS[name]:
        raise FrozenSchemaError(
            f"Frozen schema {name} sha256 {digest} differs from the pin "
            f"{FROZEN_SCHEMA_PINS[name]}"
        )
    return FrozenSchema(name, raw)


@lru_cache(maxsize=None)
def load_frozen_schema_v2(name: str = "inventory_planning") -> FrozenSchema:
    """Load the explicit v2 schema after checking its file hash and decoder-schema hash."""

    if name not in FROZEN_SCHEMA_PINS_V2:
        raise FrozenSchemaError(f"No v2 frozen schema for {name!r}")
    path = FROZEN_SCHEMA_DIR.joinpath(V2_FILE_NAMES[name])
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise FrozenSchemaError(f"Cannot read frozen schema file {path}") from exc
    digest = hashlib.sha256(raw).hexdigest()
    if digest != FROZEN_SCHEMA_PINS_V2[name]:
        raise FrozenSchemaError(
            f"Frozen schema {name} v2 sha256 {digest} differs from the pin {FROZEN_SCHEMA_PINS_V2[name]}"
        )
    schema = FrozenSchema(name, raw, version="v2")
    canonical = json.dumps(schema.json_schema(), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != INVENTORY_V2_JSON_SCHEMA_SHA256:
        raise FrozenSchemaError(f"{name} v2 decoder schema hash differs from the frozen value")
    return schema


def load_frozen_schema_for_version(schema_version: str) -> FrozenSchema:
    """Load the frozen schema registered for a schema version string."""
    if schema_version == V2_SCHEMA_VERSION:
        return load_frozen_schema_v2("inventory_planning")
    name = frozen_schema_name(schema_version)
    if name is None:
        raise FrozenSchemaError(f"{schema_version!r} is not a frozen schema version")
    return load_frozen_schema(name)


__all__ = [
    "FROZEN_SCHEMA_DIR",
    "FROZEN_SCHEMA_PINS",
    "FROZEN_SCHEMA_TASKS",
    "FROZEN_SCHEMA_VERSIONS",
    "FrozenSchema",
    "FrozenSchemaError",
    "FROZEN_SCHEMA_PINS_V2",
    "INVENTORY_V2_JSON_SCHEMA_SHA256",
    "V2_SCHEMA_VERSION",
    "load_frozen_schema_v2",
    "frozen_schema_name",
    "load_frozen_schema",
    "load_frozen_schema_for_version",
]
