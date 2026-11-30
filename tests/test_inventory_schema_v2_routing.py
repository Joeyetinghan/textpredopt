"""Explicit v2 Inventory schema selection for Pred and Dec; v1 stays the default."""

from __future__ import annotations

import hashlib
import json

import pytest

from textpredopt.pipeline.build import RequestBuilder, extraction_engine
from textpredopt.pipeline.configuration import config
from textpredopt.representations import frozen_schemas_v1 as fs

V2_FILE_SHA = "424e732ccd3c6703126a0f407b1cffac76b63649c2561414369cb3dd5e5986a1"
V2_JSON_SHA = "bda43b1c0c915356edbd4db3b690fc9890330bd19fed3e382634ef24450b114c"


def _canonical(schema) -> str:
    return hashlib.sha256(json.dumps(schema, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def test_v2_file_and_decoder_pins() -> None:
    schema = fs.load_frozen_schema_v2("inventory_planning")
    assert schema.sha256 == V2_FILE_SHA
    assert _canonical(schema.json_schema()) == V2_JSON_SHA
    assert schema.schema_version == "inventory_planning_frozen_v2"


@pytest.mark.parametrize("method", ["pred", "dec"])
def test_default_is_v1_and_v2_is_explicit(method: str) -> None:
    optimizer = config("demandshift")["optimizer"]
    v1 = extraction_engine("gemma_e2b", method, "demandshift", optimizer)
    assert v1.json_schema == fs.load_frozen_schema("inventory_planning").json_schema()
    assert fs.load_frozen_schema("inventory_planning").sha256 == fs.FROZEN_SCHEMA_PINS["inventory_planning"]
    v2 = extraction_engine("gemma_e2b", method, "demandshift", optimizer, schema_version="v2")
    assert v2.json_schema == fs.load_frozen_schema_v2("inventory_planning").json_schema()
    assert v2.json_schema != v1.json_schema
    assert _canonical(v2.json_schema) == V2_JSON_SHA
    assert v2.frozen_schema.schema_version == "inventory_planning_frozen_v2"
    builder = RequestBuilder("gemma_e2b", method, "demandshift", optimizer, "v2")
    assert builder.schema_version == "v2" and builder.extractor.json_schema == v2.json_schema


def test_v2_not_available_elsewhere_or_for_direct() -> None:
    with pytest.raises(ValueError):
        extraction_engine("gemma_e2b", "pred", "timemmd", config("timemmd")["optimizer"], schema_version="v2")
    with pytest.raises(ValueError):
        RequestBuilder("gemma_e2b", "direct", "demandshift", config("demandshift")["optimizer"], "v2")


def test_v2_pin_mismatch_is_refused(monkeypatch) -> None:
    fs.load_frozen_schema_v2.cache_clear()
    monkeypatch.setitem(fs.FROZEN_SCHEMA_PINS_V2, "inventory_planning", "0" * 64)
    with pytest.raises(fs.FrozenSchemaError):
        fs.load_frozen_schema_v2("inventory_planning")
    fs.load_frozen_schema_v2.cache_clear()
