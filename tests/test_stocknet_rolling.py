"""Focused offline checks for StockNet continuous rolling-origin data."""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import ModuleType

import pytest
import numpy as np

from textpredopt.adapters.stocknet import StockNetPortfolioProvider
from textpredopt.adapters.stocknet_preprocess import load_price_history


FIXTURE_ROOT = Path("tests/fixtures/stocknet")


def _config(tmp_path: Path | None = None) -> dict[str, object]:
    price_dir = FIXTURE_ROOT / "price" / "raw"
    tweet_dir = FIXTURE_ROOT / "tweet" / "raw"
    if tmp_path is not None:
        price_dir = tmp_path / "price" / "raw"
        tweet_dir = tmp_path / "tweet" / "raw"
        price_dir.mkdir(parents=True)
        tweet_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(FIXTURE_ROOT / "tweet" / "raw", tweet_dir)
        for source in (FIXTURE_ROOT / "price" / "raw").glob("*.csv"):
            shutil.copy2(source, price_dir / source.name)
    return {
        "dataset_id": "stocknet_rolling_test",
        "price_dir": str(price_dir),
        "tweet_dir": str(tweet_dir),
        "holdout_sector": "",
        "min_target_date": "2014-01-15",
        "train_end_date": "2014-02-28",
        "val_end_date": "2014-03-14",
        "label_observation_date": "2014-05-30",
        "enable_regime_split": False,
        "lookback_days": 5,
        "text_window_hours": 24,
        "max_tweets_per_instance": 4,
        "max_text_characters": 400,
        "portfolio_formulation": "continuous_mean_variance",
        "cash_rate_daily": 0.0001,
        "risk_aversion": 5.0,
        "position_limit": 0.25,
        "turnover_cost": 0.001,
        "covariance_lookback_days": 10,
        "covariance_ridge": 1e-8,
        "sampling_blocks": 1,
        "label_type": "next_day_excess_return",
        "text_provenance": "as_of_anchor",
    }


def _provider(tmp_path: Path | None = None) -> StockNetPortfolioProvider:
    return StockNetPortfolioProvider(**_config(tmp_path))


def _materializer_module() -> ModuleType:
    path = Path("scripts/materialize_stocknet_rolling.py")
    spec = importlib.util.spec_from_file_location("stocknet_rolling_materializer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load rolling materializer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("paper_clock", "expected"),
    [(True, ["old", "Market’s"]), (False, ["Market&rsquo;s"])],
)
def test_paper_clock_normalizes_loaded_tweets_before_applying_character_cap(
    tmp_path: Path, paper_clock: bool, expected: list[str]
) -> None:
    tweet_dir = tmp_path / "AAPL"
    tweet_dir.mkdir()
    (tweet_dir / "2014-01-15").write_text(
        "\n".join(
            json.dumps({"id_str": str(hour), "created_at": f"Wed Jan 15 {hour}:00:00 +0000 2014", "text": text})
            for hour, text in [(12, "old"), (13, "Market&amp;rsquo;s")]
        ),
        encoding="utf-8",
    )
    provider = StockNetPortfolioProvider(**{
        **_config(), "tweet_dir": tmp_path, "paper_clock": paper_clock, "max_text_characters": 12,
    })
    history = load_price_history(FIXTURE_ROOT / "price" / "raw" / "AAPL.csv", ticker="AAPL")
    target = date(2014, 1, 16)
    rows = provider._candidates_for_ticker(
        history, first_target=target, last_target=target, assign_split=lambda *_: "train",
        counters={"train": {"eligible_before_text": 0}},
    )
    assert len(rows) == 1
    assert [tweet.text for tweet in rows[0][1].tweets] == expected


def test_continuous_target_is_next_day_excess_return() -> None:
    built = _provider().build_all(seed=13)
    row = built["test_id"][0]
    target = row.uncertainty_targets["sku_targets"][0]
    raw = float(target["close_to_close_return"])
    assert target["label_type"] == "next_day_excess_return"
    assert target["realized_demand"] == pytest.approx(raw - 0.0001)
    assert target["realized_risk_event"] == pytest.approx(raw - 0.0001)
    assert target["realized_return"] == pytest.approx(raw - 0.0001)
    assert "position_size" not in row.structured_covariates["context"]
    assert "transaction_cost_rate" not in row.structured_covariates["context"]
    assert "budget_fraction" not in row.optimization_metadata
    assert "sku_params" not in row.optimization_metadata


def test_covariance_is_aligned_and_strictly_before_anchor() -> None:
    built = _provider().build_all(seed=13)
    rows = built["test_id"]
    assert rows
    for row in rows:
        metadata = row.optimization_metadata
        assets = metadata["covariance_assets"]
        covariance = metadata["covariance_matrix"]
        assert metadata["covariance_end_date"] < metadata["anchor_date"]
        assert len(covariance) == len(assets)
        assert all(len(values) == len(assets) for values in covariance)
        assert len(metadata["covariance_row"]) == len(assets)
        previous = metadata["previous_weights"]
        assert list(previous) == list(assets)
        assert sum(previous.values()) == pytest.approx(1.0)
        assert metadata["position_limit"] == pytest.approx(0.25)
        assert metadata["risk_aversion"] == pytest.approx(5.0)
        assert metadata["turnover_cost"] == pytest.approx(0.001)


def test_anchor_day_price_cannot_change_covariance(tmp_path: Path) -> None:
    original = _provider()
    baseline = original.build_all(seed=13)["test_id"]
    target_row = next(row for row in baseline if row.structured_covariates["skus"][0]["sku_id"] == "AAPL")
    target_day = target_row.optimization_metadata["target_date"]
    anchor_day = target_row.optimization_metadata["anchor_date"]

    changed_root = tmp_path / "changed"
    changed = _provider(changed_root)
    price_path = changed_root / "price" / "raw" / "AAPL.csv"
    with price_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    for row in rows:
        if row["Date"] == anchor_day:
            row["Adj Close"] = str(float(row["Adj Close"]) * 3.0)
            break
    else:
        raise AssertionError(f"fixture has no anchor row {anchor_day}")
    with price_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    changed_rows = changed.build_all(seed=13)["test_id"]
    changed_row = next(
        row
        for row in changed_rows
        if row.structured_covariates["skus"][0]["sku_id"] == "AAPL"
        and row.optimization_metadata["target_date"] == target_day
    )
    assert np.allclose(
        changed_row.optimization_metadata["covariance_matrix"],
        target_row.optimization_metadata["covariance_matrix"],
    )


def test_materializer_writes_ten_distinct_chronological_origins(tmp_path: Path) -> None:
    module = _materializer_module()
    config = _config()
    manifest = module.materialize(
        config, output_dir=tmp_path / "rolling", seed=13, origins=10
    )
    assert manifest["rolling_origins"]["distinct_target_dates"] == 10
    assert manifest["rolling_origins"]["target_dates"] == sorted(
        manifest["rolling_origins"]["target_dates"]
    )
    seed_map = manifest["rolling_origins"]["seed_to_origin"]
    assert [item["seed"] for item in seed_map] == list(range(13, 23))
    assert len({item["target_date"] for item in seed_map}) == 10
    assert all(
        (tmp_path / "rolling" / item["path"] / "manifest.json").exists()
        for item in seed_map
    )
    output = tmp_path / "rolling" / "s13" / "instances"
    # Read only the materialized JSONL here so the test remains independent of
    # the optimizer and of the runtime materialized provider.
    test_rows = [
        json.loads(line)
        for line in (output / "test_id.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    observed = sorted(
        {row["optimization_metadata"]["target_date"] for row in test_rows}
    )
    assert observed == manifest["rolling_origins"]["target_dates"][:1]
    assert len(observed) == 1
    assert len({row["instance_id"] for row in test_rows}) == len(test_rows)
    assert all(
        row["optimization_metadata"]["rolling_origin_count"] == 10
        for row in test_rows
    )
    train_dates = [
        json.loads(line)["optimization_metadata"]["target_date"]
        for line in (output / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_dates = [
        json.loads(line)["optimization_metadata"]["target_date"]
        for line in (output / "val.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    history_dates = train_dates + val_dates
    assert history_dates and max(history_dates) < min(observed)


def _assert_no_leaked_path(value: object, *, tmp_root: str) -> None:
    """Recursively assert no manifest string is absolute or names ``tmp_root``."""

    if isinstance(value, str):
        assert not value.startswith("/"), value
        assert tmp_root not in value, value
    elif isinstance(value, dict):
        for item in value.values():
            _assert_no_leaked_path(item, tmp_root=tmp_root)
    elif isinstance(value, list):
        for item in value:
            _assert_no_leaked_path(item, tmp_root=tmp_root)


def test_manifest_records_no_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every manifest the rolling materializer writes must be path-free.

    A manifest is data other people (and other machines) read; recording the
    staging machine's absolute output directory leaks a contributor's home
    directory or cluster path. With ``TEXTPREDOPT_DATA`` pointed at ``tmp_path``,
    every path the manifest records must resolve underneath it and be written
    as ``${TEXTPREDOPT_DATA}/...`` rather than verbatim.
    """

    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    module = _materializer_module()
    config = _config()
    manifest = module.materialize(
        config, output_dir=tmp_path / "rolling", seed=13, origins=10
    )

    _assert_no_leaked_path(manifest, tmp_root=str(tmp_path))
    assert manifest["output_dir"] == "${TEXTPREDOPT_DATA}/rolling"

    for item in manifest["rolling_origins"]["seed_to_origin"]:
        origin_manifest = json.loads(
            (tmp_path / "rolling" / item["path"] / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        _assert_no_leaked_path(origin_manifest, tmp_root=str(tmp_path))
        assert origin_manifest["output_dir"] == f"${{TEXTPREDOPT_DATA}}/rolling/{item['path']}"


def test_stock_staging_pseudonymizes_tweets_and_solver_joins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the staged files and model requests from one tiny StockNet origin."""
    from textpredopt.pipeline.build import RequestBuilder, build_requests
    from textpredopt.pipeline.configuration import config
    from textpredopt.pipeline.periods import MaterializedPeriod

    settings = _config(tmp_path)
    settings["ticker_lexicon"] = {"AAPL": ["Apple Inc"]}
    id_prefix = "815928112345"
    for index, source in enumerate(sorted((tmp_path / "tweet/raw/AAPL").iterdir())):
        first, *rest = source.read_text(encoding="utf-8").splitlines()
        row = json.loads(first)
        raw_id = f"{id_prefix}{index:06d}"
        row.update(id=int(raw_id), id_str=raw_id)
        row["text"] = (
            "Apple Inc and $AAPL outlook versus $FOREIGNTAGABCDE "
            "by @test_account on 2014-03-01 https://example.invalid/raw"
        )
        source.write_text("\n".join([json.dumps(row), *rest]) + "\n", encoding="utf-8")

    root = tmp_path / "staged"
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    monkeypatch.setenv("TEXTPREDOPT_STOCKNET_PSEUDONYM_KEY", "synthetic-test-key-for-stocknet")
    _materializer_module().materialize(settings, output_dir=root, seed=13, origins=1)
    period = MaterializedPeriod("stocknet", "1", 13, root / "s13" / "instances")
    test = period.labeled("test_id")
    training = period.labeled("train")
    assert training and test
    train_docs = {doc.doc_id for row in training for doc in row.text_docs}
    test_docs = {doc.doc_id for row in test for doc in row.text_docs}
    assert train_docs.isdisjoint(test_docs)
    sample = next(row for row in test if row.text_docs)
    numbered = replace(sample, text_docs=[replace(doc, doc_id=f"document-{index:04d}")
                                         for index, doc in enumerate(sample.text_docs)])
    for method in ("pred", "direct"):
        builder = RequestBuilder("gemma_e2b", method, "stocknet", config("stocknet")["optimizer"])
        assert builder.request(sample)["body"] == builder.request(numbered)["body"]
    representative = next(doc for row in test for doc in row.text_docs if "outlook versus" in doc.text)
    asset = representative.metadata["stocknet_public_asset_id"]
    assert f"{asset} and {asset} outlook versus <TICKER:" in representative.text
    assert representative.doc_id.startswith("document-")
    for row in test:
        sku, = row.structured_covariates["skus"]
        target, = row.uncertainty_targets["sku_targets"]
        assert sku["sku_id"] == target["sku_id"]
        assert sku["sku_id"].isalpha() and sku["sku_id"].isupper()
        assert sku["sku_id"] in row.optimization_metadata["covariance_assets"]
        assert sku["sku_id"] in row.optimization_metadata["previous_weights"]
    assert "AAPL" in {row.structured_covariates["skus"][0]["sku_id"] for row in test}
    requests = tmp_path / "requests.jsonl"
    assert build_requests([period], model="gemma_e2b", methods=("pred", "direct"), output=requests) > 0
    serialized = requests.read_text(encoding="utf-8") + "".join(
        path.read_text(encoding="utf-8") for path in root.rglob("*") if path.is_file()
    )
    for original in ("Apple Inc", "FOREIGNTAGABCDE", "test_account", "example.invalid", id_prefix):
        assert original not in serialized
