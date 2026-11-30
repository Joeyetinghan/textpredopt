"""Direct requests match the archived Fuel prompts and the schemas each model received."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.pipeline._io import digest, json_rows, json_text
from textpredopt.pipeline.build import RequestBuilder, build_requests, luna_direct_schema
from textpredopt.pipeline.configuration import config
from textpredopt.pipeline.fuel import EmbargoedFuelPeriod, fuel_origin_id
from textpredopt.pipeline.replies import Replies, direct_records
from textpredopt.prediction.direct import direct_json_schema

SKUS = ("us_national", "east_coast")
CONTEXT = {
    "task_type": "timemmd_energy_act_wait", "anchor_date": "2012-04-15", "horizon_weeks": 1,
    "label_type": "binary", "label_observation_date": "2012-04-22", "holding_cost_rate": 0.005,
    "num_text_docs": 1, "split_semantic": "test_id", "month": 4, "is_summer_driving_season": False,
    "week_of_year": 15,
}


def _row(week: str, documents: list[str]) -> dict[str, Any]:
    sku_fields = ("price", "price_mean", "price_std", "holding_cost", "consumption_units", "spread_vs_national",
                  "price_lag_0", "price_lag_1", "price_lag_2", "price_lag_3", "return_lag_1", "return_lag_2",
                  "return_lag_3")
    return {
        "instance_id": f"timemmd_energy::{week}", "split": "test_id", "semantic_targets_optional": None,
        "uncertainty_targets": {},
        "structured_covariates": {
            "context": {**CONTEXT, "num_text_docs": len(documents)},
            "skus": [{"sku_id": sku, **{field: 1.5 for field in sku_fields}} for sku in SKUS],
        },
        "text_docs": [{"doc_id": f"d{index}", "text": text, "doc_type": "market_fact", "metadata": {"source": "s"}}
                      for index, text in enumerate(documents)],
        "optimization_metadata": {
            "successor_origin_id": fuel_origin_id(13), "anchor_week_start": week,
            "sku_params": [{"sku_id": sku, "patch_cost": 1.0} for sku in SKUS],
        },
    }


@pytest.fixture
def fuel(tmp_path: Path) -> EmbargoedFuelPeriod:
    """Stage one Fuel test period with a week that has a document and a week that has none."""
    rows = [_row("2012-04-09", ["Prices rose."]), _row("2012-04-16", [])]
    raw = ("\n".join(json.dumps(row) for row in rows) + "\n").encode("utf-8")
    (tmp_path / "inputs").mkdir()
    (tmp_path / "inputs" / "test_id.jsonl").write_bytes(raw)
    manifest = {"embargo_days": 7, "informational_only": False, "origin_id": fuel_origin_id(13),
                "input_file_sha256": {"test_id": digest(raw)}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return EmbargoedFuelPeriod(13, tmp_path)


def _content(request: dict[str, Any]) -> str:
    body = request["body"]
    return body["input"][0]["content"] if "input" in body else body["messages"][-1]["content"]


@pytest.mark.parametrize("model", ["gpt6_luna", "gemma_e4b"])
def test_fuel_direct_prompt_keeps_date_and_count(fuel: EmbargoedFuelPeriod, model: str) -> None:
    """The archived Fuel prompt names version v1, shows the date and count, and sets no row constraints."""
    builder = RequestBuilder(model, "direct", "timemmd", config("timemmd")["optimizer"])
    week = fuel.direct_features()[0]
    request = builder.request(week)
    prompt = _content(request)
    assert prompt.startswith("You are the direct target forecaster for task timemmd_energy. Prompt version: v1. ")
    assert '"anchor_date":"2012-04-15"' in prompt and '"num_text_docs":1' in prompt
    assert "Prices rose." in prompt and "Row identifiers JSON" not in prompt
    schema = request["schema"]
    assert schema == direct_json_schema("timemmd_energy", prediction_kind="binary_probability")
    assert "enum" not in schema["properties"]["predictions"]["items"]["properties"]["sku_id"]
    assert schema["properties"]["predictions"]["minItems"] == 1


def test_fuel_empty_week_lists_no_documents(fuel: EmbargoedFuelPeriod) -> None:
    """A week without documents keeps an empty list and a zero count, with no placeholder text."""
    empty = fuel.direct_features()[1]
    assert empty.text_docs == []
    prompt = _content(RequestBuilder("gemma_e4b", "direct", "timemmd", config("timemmd")["optimizer"]).request(empty))
    assert '"documents":[]' in prompt and '"num_text_docs":0' in prompt and "placeholder" not in prompt
    assert fuel.features("test_id")[1].text_docs[0].text == "-"


def test_fuel_direct_builds_only_test_weeks(fuel: EmbargoedFuelPeriod, tmp_path: Path) -> None:
    """Fuel Direct has one request per test week, and Luna receives the archived binary schema."""
    bundle = tmp_path / "requests.jsonl"
    assert build_requests([fuel], model="gpt6_luna", methods=("direct",), output=bundle) == 2
    rows = list(json_rows(bundle))
    assert {tuple(row["members"][0][1:2]) for row in rows} == {("test_id",)}
    assert {row["body"]["text"]["format"]["schema"] == luna_direct_schema("timemmd", row["schema"])
            for row in rows} == {True}


def test_fuel_direct_parser_requires_listed_order(fuel: EmbargoedFuelPeriod, tmp_path: Path) -> None:
    """Replies with reordered, repeated, or out-of-range series fall back, and a valid reply is kept."""
    builder = RequestBuilder("gemma_e4b", "direct", "timemmd", config("timemmd")["optimizer"])
    good = {"predictions": [{"sku_id": sku, "probability": 0.25} for sku in SKUS]}
    swapped = {"predictions": [{"sku_id": sku, "probability": 0.25} for sku in reversed(SKUS)]}
    outside = {"predictions": [{"sku_id": sku, "probability": 1.5} for sku in SKUS]}
    replies = Mock(spec=Replies)
    replies.get.side_effect = [good, swapped]
    records, failed = direct_records(builder, fuel, fuel.features("test_id"), replies, tmp_path)
    assert failed == {"timemmd_energy::2012-04-16"}
    assert [(item.sku_id, item.probability) for item in records] == [(sku, 0.25) for sku in SKUS]
    replies.get.side_effect = [good, outside]
    assert direct_records(builder, fuel, fuel.features("test_id"), replies, tmp_path)[1] == {
        "timemmd_energy::2012-04-16"}


def _instance(ids: tuple[str, ...]) -> Instance:
    return Instance("i", "test_id", [TextDocument("d", "Public text", "description")],
                    {"context": {"task_type": "x"}, "skus": [{"sku_id": item} for item in ids]}, None, {}, {})


@pytest.mark.parametrize("task", ["demandshift", "cyberpatch"])
def test_legacy_e2b_direct_uses_the_shared_schema(task: str) -> None:
    """The configured legacy prompt sends the shared schema, so malformed rows can reach fallback."""
    settings = config(task)["optimizer"]
    legacy = RequestBuilder("gemma_e2b", "direct", task, settings).request(_instance(("a", "b")))
    current = RequestBuilder("gemma_e4b", "direct", task, settings).request(_instance(("a", "b")))
    legacy_rows = legacy["schema"]["properties"]["predictions"]
    current_rows = current["schema"]["properties"]["predictions"]
    assert "maxItems" not in legacy_rows and legacy_rows["minItems"] == 1
    assert legacy_rows["items"]["properties"]["sku_id"] == {"type": "string", "minLength": 1}
    assert current_rows["minItems"] == current_rows["maxItems"] == 2
    assert current_rows["items"]["properties"]["sku_id"]["enum"] == ["a", "b"]


@pytest.mark.parametrize("task", ["demandshift", "amazon", "cyberpatch", "stocknet"])
def test_luna_direct_schema_matches_the_batch_bundles(task: str) -> None:
    """Luna drops root keys, row bounds, and per-request identifier enums, and keeps the Inventory enum."""
    ids = ("a", "b")
    builder = RequestBuilder("gpt6_luna", "direct", task, config(task)["optimizer"])
    request = builder.request(_instance(ids))
    sent = request["body"]["text"]["format"]["schema"]
    rows = sent["properties"]["predictions"]
    assert "$schema" not in sent and "title" not in sent
    assert "minItems" not in rows and "maxItems" not in rows
    sku = rows["items"]["properties"]["sku_id"]
    assert sku == ({"type": "string", "enum": list(ids)} if task == "demandshift" else {"type": "string"})
    kept = request["schema"]["properties"]["predictions"]
    assert kept["minItems"] == 2 and kept["items"]["properties"]["sku_id"]["enum"] == list(ids)
    assert request["id"] == digest(json_text(request["body"]).encode("utf-8"))


def test_luna_schema_edit_leaves_the_input_unchanged() -> None:
    """The wire schema is a copy, so the input schema is unchanged."""
    base = direct_json_schema("timemmd_energy", prediction_kind="binary_probability")
    snapshot = json.dumps(base, sort_keys=True)
    assert luna_direct_schema("timemmd", base) is not base
    narrowed = RequestBuilder("gpt6_luna", "direct", "amazon", config("amazon")["optimizer"]).request(
        _instance(("a", "b")))["schema"]
    before = json.dumps(narrowed, sort_keys=True)
    luna_direct_schema("amazon", narrowed)
    assert json.dumps(narrowed, sort_keys=True) == before
    assert json.dumps(base, sort_keys=True) == snapshot
