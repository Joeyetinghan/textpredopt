"""Every Fuel method in the paper evaluation fits with the Table 2 predictor settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from textpredopt.harness.schemas import ExtractionRecord, Instance
from textpredopt.pipeline import forecast as forecast_module
from textpredopt.pipeline.forecast import FitData, forecast

METHODS = ("notext", "tfidf", "granite", "embgemma", "pred", "dec")


class _Captured(Exception):
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


class _Stub:
    """Stands in for an embedding or reply extractor."""

    def fit(self, instances: list[Instance]) -> None:
        return None

    def extract_all(self, instances: list[Instance]) -> list[ExtractionRecord]:
        return []


def _capture(monkeypatch):
    def select(**kwargs):
        raise _Captured(**kwargs)

    def candidates(train, validation, **kwargs):
        raise _Captured(**kwargs)

    monkeypatch.setattr(forecast_module.selection, "select_from_splits", select)
    monkeypatch.setattr(forecast_module.registered, "hgb_candidates", candidates)


def _resolve(family: str, method: str, *, paper: bool):
    extractor = _Stub() if method in {"granite", "embgemma", "pred", "dec"} else None
    data = FitData("timemmd", 22, [], [], [], paper_inputs=paper)
    with pytest.raises(_Captured) as caught:
        forecast(data, family, method, Path("."), extractor=extractor)
    return caught.value.kwargs


@pytest.mark.parametrize("family", ["linear", "boosted"])
@pytest.mark.parametrize("method", METHODS)
def test_fuel_paper_methods_use_table2_predictor(monkeypatch: pytest.MonkeyPatch, family: str, method: str) -> None:
    _capture(monkeypatch)
    got = _resolve(family, method, paper=True)
    predictor = got["predictor_config"] if family == "linear" else got["predictor_cfg"]
    extractor = got["extractor_config"] if family == "linear" else got["extractor_cfg"]
    assert predictor["predictor_id"] == "binary_probability_timemmd_v2"
    assert predictor["feature_policy_id"] is None
    assert got["seed"] == 0
    if method in {"granite", "embgemma", "pred", "dec"}:
        assert extractor["extractor"] == "structured_only"
        assert extractor["extractor_id"] == method


@pytest.mark.parametrize("method", ["pred", "dec", "granite", "embgemma"])
def test_default_fuel_inputs_keep_default_predictor(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    _capture(monkeypatch)
    got = _resolve("linear", method, paper=False)
    assert got["predictor_config"]["predictor_id"] != "binary_probability_timemmd_v2"
    assert got["seed"] == 22
