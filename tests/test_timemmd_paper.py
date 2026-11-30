"""Verify the paper Fuel embargo and compare regenerated origins with the archive."""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from scripts import materialize_timemmd_paper
from textpredopt.adapters.timemmd_energy import TimeMMDEnergyProvider
from textpredopt.adapters.timemmd_energy_preprocess import FactRow
from scripts.materialize_timemmd_paper import SPLITS, _documents, _index_text, materialize
from textpredopt.harness.config import data_root
from textpredopt.pipeline._io import json_rows
from textpredopt.pipeline.fuel import FUEL_INPUTS, EmbargoedFuelPeriod, fuel_origin_id
from textpredopt.pipeline.periods import open_period


def test_paper_materializer_checks_pinned_sources_before_building(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    monkeypatch.setattr(materialize_timemmd_paper, "sha256_file", lambda path: "different")
    with pytest.raises(ValueError, match="Time-MMD source differs from its pin: timemmd/"):
        materialize_timemmd_paper.main([])


def test_paper_embargo_uses_the_week_ending_at_the_cutoff() -> None:
    key = date(2024, 4, 22)
    cutoff = key - timedelta(days=7)
    provider = TimeMMDEnergyProvider(FUEL_INPUTS, "unused")

    def fact(index: int, end: date, text: str, channel: str = "search") -> FactRow:
        return FactRow(f"timemmd_energy_{channel}", "example.csv", index, end - timedelta(days=6), end, text)

    facts = [
        fact(1, cutoff, "Prices as of April 15, 2024."),
        fact(2, cutoff, "April 9, 2024 and April 16, 2024."),
        fact(3, cutoff + timedelta(days=1), "Prices as of April 9, 2024."),
        fact(4, cutoff - timedelta(days=7), "Prices stable."),
        fact(5, cutoff, "Prices fell.", "report"),
    ]
    indexed = _index_text(facts)
    docs = _documents(provider, key, "test_id", indexed)
    assert [doc["text"] for doc in docs] == [facts[0].text]
    assert docs[0]["metadata"]["effective_date"] == cutoff.isoformat()
    assert [doc["text"] for doc in _documents(provider, key, "test_ood_style", indexed)] == [facts[4].text]


def _fields(row: dict[str, Any]) -> dict[str, Any]:
    context = row["structured_covariates"]["context"]
    costs = row["optimization_metadata"]["sku_params"]
    return {
        "text_docs": row["text_docs"],
        "num_text_docs": context["num_text_docs"],
        "label_observation_date": context["label_observation_date"],
        **{field: {sku["sku_id"]: sku[field] for sku in costs}
           for field in ("loss_if_exploited", "residual_loss_if_patched")},
    }


def test_paper_fuel_matches_archived_origins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = os.environ.get("TEXTPREDOPT_FUEL_ARCHIVE")
    if not archive:
        pytest.skip("Set TEXTPREDOPT_FUEL_ARCHIVE to the archived seven-day Fuel input root")
    root = Path(archive).expanduser()
    output = tmp_path / FUEL_INPUTS
    counts = materialize(data_root() / "timemmd", output)
    assert counts == (36, 37, 21, 16, 25, 35, 27, 29, 22, 15)
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    matched: Counter[str] = Counter()
    for seed, count in enumerate(counts, start=13):
        origin = fuel_origin_id(seed)
        old = root / origin
        new = output / origin
        reference = json.loads((old / "manifest.json").read_text())
        manifest = json.loads((new / "manifest.json").read_text())
        assert manifest["split_counts"] == reference["split_counts"]
        assert manifest["input_file_sha256"] == reference["input_file_sha256"]
        assert manifest["label_file_sha256"] == reference["label_source"]["v4_label_file_sha256"]

        expected = list(json_rows(old / "inputs/test_id.jsonl"))
        built = list(json_rows(new / "inputs/test_id.jsonl"))
        assert len(expected) == len(built) == count
        assert [row["instance_id"] for row in built] == [row["instance_id"] for row in expected]
        matched["week keys"] += count
        for current, archived in zip(built, expected, strict=True):
            for field, value in _fields(current).items():
                assert value == _fields(archived)[field], (origin, current["instance_id"], field)
                matched[field] += 1

        # Exercise the default reader and verify it joins the separately staged labels.
        period = open_period("timemmd", seed)
        assert isinstance(period, EmbargoedFuelPeriod)
        assert [row.instance_id for row in period.features("test_id")] == [row["instance_id"] for row in expected]
        assert all(row.uncertainty_targets for row in period.labeled("test_id"))
    assert all(value == 263 for value in matched.values())
    print(", ".join(f"{name}: {value}/263" for name, value in matched.items()))
    print(f"Archived digests: {len(counts) * len(SPLITS)} input splits and the same number of label splits")
