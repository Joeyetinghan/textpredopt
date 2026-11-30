"""Test Inventory public decision features and the identifiers of published runs."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from textpredopt.experiments.inventory_control import run_seed
from textpredopt.harness.io import write_jsonl
from textpredopt.harness.schemas import ExtractionRecord, Instance, PredictionRecord
from textpredopt.pipeline import evaluate as evaluator
from textpredopt.pipeline.evaluate import _AliasedExtractor
from textpredopt.pipeline.periods import MaterializedPeriod, public_decision_inputs
from textpredopt.representations.interface import BaseExtractor

# Hashed identifier of test_id row 0 of seed 7 in the archived predictions.
HASHED_ID = "demandshift_inventory_v2_public_decision_inputs_v1::s07::test_id::10adfe8265478382"
PERIOD_ID = "demandshift_inventory_v2-test_id-0000"
LONG_ID = f"demandshift_inventory_v2_public_parity_v1_seed_07::seed-7::test_id::{PERIOD_ID}"
REGISTERED_NO_TEXT_ID = f"demandshift_inventory_v2_public_decision_inputs_v1::b34864541006281782848c7d::test_id::{LONG_ID}"


@pytest.fixture
def instance() -> Instance:
    return Instance.from_dict({
        "instance_id": PERIOD_ID, "split": "test_id", "text_docs": [{"doc_id": "d0", "text": "brief", "doc_type": "brief", "metadata": {}}], "uncertainty_targets": {},
        "structured_covariates": {"context": {"week": 3}, "skus": [{"sku_id": "a", "price": 9.0}, {"sku_id": "b", "price": 8.0}]},
        "optimization_metadata": {"capacity": 50.0, "sku_params": [
            {"sku_id": "a", "sell_price": 9.5, "unit_cost": 5.5, "salvage_value": 1.0},
            {"sku_id": "b", "sell_price": 8.5, "unit_cost": 4.5, "salvage_value": 0.5}]},
    })


def test_decision_inputs_are_added_per_sku_and_to_the_context(instance: Instance) -> None:
    (view,) = public_decision_inputs([instance], "boosted", 7)
    assert view.structured_covariates["context"] == {"week": 3, "public_decision_capacity": 50.0}
    first, second = view.structured_covariates["skus"]
    assert (first["public_sell_price"], first["public_unit_cost"], first["public_salvage_value"]) == (9.5, 5.5, 1.0)
    assert (second["public_sell_price"], second["public_unit_cost"], second["public_salvage_value"]) == (8.5, 4.5, 0.5)
    assert first["price"] == 9.0 and instance.structured_covariates["context"] == {"week": 3}
    assert view.optimization_metadata == instance.optimization_metadata


def test_default_predictor_input_identifiers_follow_the_family(instance: Instance) -> None:
    """Keep the predictor input conventions used by the Inventory control."""
    assert public_decision_inputs([instance], "linear", 7)[0].instance_id == HASHED_ID
    for family in ("boosted", "direct"):
        assert public_decision_inputs([instance], family, 7)[0].instance_id == LONG_ID
    assert (public_decision_inputs([instance], "linear", 8, id_convention="registered-no-text")
            == public_decision_inputs([instance], "linear", 8))


def test_inventory_control_preserves_seed_7_linear_no_text_regret(tmp_path: Path) -> None:
    """The paper control uses the default linear identifiers for No-text."""
    rows = run_seed(7, ("linear",), tmp_path, shuffle=False)
    (no_text,) = (row for row in rows if row["method"] == "No-text")
    assert round(no_text["regret"], 3) == 64.507


def test_published_inventory_methods_use_their_test_identifiers(
    instance: Instance, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evaluate mixed identifier conventions with the same forecasts in one test period."""
    arms = {
        ("boosted", "No-text"): LONG_ID,
        ("boosted", "Gemma-E4B-Pred"): HASHED_ID,
        ("boosted", "TF-IDF"): LONG_ID,
        ("boosted", "Gemma-E4B-Dec"): HASHED_ID,
        ("boosted", "Granite-Emb"): LONG_ID,
        ("linear", "Granite-Emb"): HASHED_ID,
        ("linear", "No-text"): REGISTERED_NO_TEXT_ID,
        ("direct", "Gemma-E4B-Direct"): HASHED_ID,
        ("direct", "Gemma-E2B-Direct"): PERIOD_ID,
    }
    quantiles = {"q10": 3.0, "q50": 10.0, "q90": 20.0}
    skus = ("a", "b")
    targets = {"sku_targets": [
        {"sku_id": sku, "realized_demand": 8.0, "oracle_quantiles": quantiles} for sku in skus
    ]}
    for split in ("train", "val", "test_id"):
        item = replace(instance, split=split, uncertainty_targets=targets)
        write_jsonl([item], tmp_path / f"{split}.jsonl")
    records = [
        PredictionRecord(PERIOD_ID, sku, "stub", split="test_id", seed=7, quantiles=quantiles)
        for sku in skus
    ]
    forecasts = [evaluator.Forecast(family, method, records, {}) for family, method in arms]
    monkeypatch.setattr(evaluator, "_predict", lambda *_args: forecasts)
    period = MaterializedPeriod("demandshift", "7", 7, tmp_path)
    rows = evaluator.evaluate_period(
        period, methods=("notext", "pred", "tfidf", "dec", "granite", "direct"),
        families=("linear", "boosted"), work=tmp_path,
    )
    assert {(row["predictor"], row["method"]) for row in rows} == arms.keys()
    for (family, method), expected_id in arms.items():
        commit = tmp_path / "predictions" / f"demandshift-7-{family}-{method}.commit.json"
        payload = json.loads(commit.read_text(encoding="utf-8"))
        assert {row["instance_id"] for row in payload["predictions"]} == {expected_id}, method
    assert len({row["loss"] for row in rows}) == 1
    regrets_by_id: dict[str, set[float]] = {}
    for row in rows:
        expected_id = arms[row["predictor"], row["method"]]
        regrets_by_id.setdefault(expected_id, set()).add(row["regret"])
    assert all(len(regrets) == 1 for regrets in regrets_by_id.values())
    assert regrets_by_id[LONG_ID] != regrets_by_id[HASHED_ID]


class _Stub(BaseExtractor):
    extractor_id = "stub"

    def fit(self, instances: list[Instance]) -> None:
        self.fitted = [item.instance_id for item in instances]

    def extract(self, instance: Instance) -> Any:
        return ExtractionRecord(instance.instance_id, "stub", "x", "v1", {}, None, True, instance.instance_id)

    def extract_all(self, instances: list[Instance]) -> list[Any]:
        return [self.extract(item) for item in instances]


def test_aliased_extractor_looks_up_period_identifiers_and_returns_view_identifiers(instance: Instance) -> None:
    (view,) = public_decision_inputs([instance], "linear", 7)
    inner = _Stub()
    aliased = _AliasedExtractor(inner, {view.instance_id: instance.instance_id})
    aliased.fit([view])
    assert inner.fitted == [PERIOD_ID]
    assert aliased.extract(view).instance_id == view.instance_id
    assert aliased.extract_all([replace(view)])[0].instance_id == HASHED_ID
    assert aliased.extractor_id == "stub"
