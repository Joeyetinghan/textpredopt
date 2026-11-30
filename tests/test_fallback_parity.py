"""Regression tests for the Direct fallback scope and invalid-reply counts."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from textpredopt.harness.schemas import Instance, PredictionRecord, TextDocument
from textpredopt.pipeline import evaluate as evaluation
from textpredopt.pipeline.build import RequestBuilder
from textpredopt.pipeline.configuration import config
from textpredopt.pipeline.forecast import FitData
from textpredopt.pipeline.patching import _direct
from textpredopt.pipeline.periods import MaterializedPeriod
from textpredopt.pipeline.replies import Replies


def _retail(model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> evaluation.Forecast:
    test = [Instance(str(i), "test_id", [TextDocument("review", "Synthetic review", "review")],
                     {}, None, {}, {"coupling_key": family})
            for i, family in enumerate(("A", "A", "B"))]

    def records(name: str) -> list[PredictionRecord]:
        return [PredictionRecord(i.instance_id, "sku", name, {"q10": 1, "q50": 2, "q90": 3}, i.split) for i in test]

    monkeypatch.setattr(evaluation, "direct_records", Mock(return_value=(records("direct")[1:], {"0"})))
    monkeypatch.setattr(evaluation, "forecast", Mock(return_value=(records("notext"), {})))
    period = MaterializedPeriod("amazon", "13", 13, tmp_path)
    result, = evaluation._predict(period, FitData("amazon", 13, [], [], test), ["direct"], ["linear"],
                                  tmp_path, model, Mock(spec=Replies), None, "validation_loss")
    return result


@pytest.mark.parametrize("model", ["gemma_e2b", "gemma_e4b"])
def test_small_gemma_retail_direct_replaces_only_invalid_products(
        model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _retail(model, tmp_path, monkeypatch)
    assert result.selected["invalid_reply_count"] == 1
    assert result.selected["fallback_count"] == 1
    assert {r.instance_id: r.predictor_id for r in result.records} == {"0": "notext", "1": "direct", "2": "direct"}


@pytest.mark.parametrize("model", ["gemma_31b", "gpt6_luna"])
def test_other_retail_direct_models_replace_whole_family(
        model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = _retail(model, tmp_path, monkeypatch)
    assert result.selected["invalid_reply_count"] == 1
    assert result.selected["fallback_count"] == 2
    assert {r.instance_id: r.predictor_id for r in result.records} == {"0": "notext", "1": "notext", "2": "direct"}


def test_monthly_patch_direct_reports_invalid_reply_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    items = [Instance(name, "test_id", [TextDocument("doc", "Public description", "description")],
                      {"context": {"task_type": "cyberpatch"}, "skus": [{"sku_id": name}]}, None, {}, {})
             for name in ("a", "b")]
    period = SimpleNamespace(task="cyberpatch", unit="2025-06", costs={"a": {}, "b": {}}, features=lambda split: items)
    builder = RequestBuilder("gemma_31b", "direct", "cyberpatch", config("cyberpatch")["monthly_optimizer"])
    good = PredictionRecord("a", "a", "direct", {"q10": 0.1, "q50": 0.4, "q90": 0.8}, "test_id")
    monkeypatch.setattr("textpredopt.pipeline.patching.direct_records", Mock(return_value=([good], {"b"})))
    monkeypatch.setattr("textpredopt.pipeline.patching.predicted_probability_from_record", lambda record: 0.4)
    monkeypatch.setattr("textpredopt.pipeline.patching._MonthlyFeatures", Mock())
    monkeypatch.setattr("textpredopt.pipeline.patching._monthly_forecasts",
                        Mock(return_value={"linear": ({"a": 0.2, "b": 0.3}, {})}))
    probabilities, counts = _direct(period, {}, builder, Mock(spec=Replies), tmp_path)
    assert probabilities == {"a": 0.4, "b": 0.3}
    assert counts == {"usable_count": 1, "fallback_count": 1, "invalid_reply_count": 1}
