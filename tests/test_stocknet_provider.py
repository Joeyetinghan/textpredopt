"""Offline checks for the StockNet portfolio provider's splits and instances."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from textpredopt.adapters.stocknet import StockNetPortfolioProvider
from textpredopt.adapters.stocknet_preprocess import market_close_utc, sector_of
from textpredopt.harness.config import load_config
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.harness.runner import build_provider

TINY_CONFIG = Path("configs/dataset/stocknet_portfolio_tiny.yaml")
ORDERED_SPLITS = ("train", "val", "test_ood_regime", "test_id")


def _provider(**overrides: object) -> StockNetPortfolioProvider:
    """Build the tiny provider from its tracked config, with overrides."""

    config = load_config(TINY_CONFIG)
    config.update(overrides)
    provider = build_provider(config)
    assert isinstance(provider, StockNetPortfolioProvider)
    return provider


def _anchor_dates(instances: list) -> list[date]:
    return [
        date.fromisoformat(instance.optimization_metadata["anchor_date"])
        for instance in instances
    ]


# ------------------------------------------------------------ split integrity


def test_no_instance_id_appears_in_two_splits() -> None:
    """Each (ticker, trading day) belongs to exactly one split."""

    built = _provider().build_all(seed=13)
    counts = Counter(
        instance.instance_id
        for instances in built.values()
        for instance in instances
    )
    assert [instance_id for instance_id, count in counts.items() if count > 1] == []


def test_the_temporal_splits_have_strictly_ordered_anchor_ranges() -> None:
    """Train, validation, the regime window and test_id never share a date."""

    built = _provider().build_all(seed=13)
    ranges = {
        split: (min(_anchor_dates(built[split])), max(_anchor_dates(built[split])))
        for split in ORDERED_SPLITS
    }
    for earlier, later in zip(ORDERED_SPLITS[:-1], ORDERED_SPLITS[1:]):
        assert ranges[earlier][1] < ranges[later][0], (earlier, later, ranges)


def test_the_style_split_is_a_ticker_hold_out_across_all_dates() -> None:
    """The held-out sector appears only in test_ood_style, and spans the window."""

    built = _provider().build_all(seed=13)
    held_out = {
        instance.structured_covariates["skus"][0]["sku_id"]
        for instance in built["test_ood_style"]
    }
    assert held_out
    assert {sector_of(ticker) for ticker in held_out} == {"healthcare"}
    for split in VALID_SPLITS:
        if split == "test_ood_style":
            continue
        tickers = {
            instance.structured_covariates["skus"][0]["sku_id"]
            for instance in built[split]
        }
        assert tickers.isdisjoint(held_out)
    style_dates = _anchor_dates(built["test_ood_style"])
    train_dates = _anchor_dates(built["train"])
    # Unlike the temporal splits, the ticker hold-out deliberately overlaps them
    # in time: it isolates unseen names, not a later period.
    assert min(style_dates) <= max(train_dates)


def test_the_regime_window_is_the_declared_contiguous_block() -> None:
    """test_ood_regime is exactly the chosen window, carved out of val and test."""

    provider = _provider()
    built = provider.build_all(seed=13)
    window = provider.build_metadata()["regime_window"]
    start = date.fromisoformat(window["start"])
    end = date.fromisoformat(window["end_exclusive"])
    targets = [
        date.fromisoformat(
            instance.uncertainty_targets["sku_targets"][0]["target_date"]
        )
        for instance in built["test_ood_regime"]
    ]
    assert targets and all(start <= day < end for day in targets)
    for split in ("val", "test_id"):
        other = [
            date.fromisoformat(
                instance.uncertainty_targets["sku_targets"][0]["target_date"]
            )
            for instance in built[split]
        ]
        assert all(not start <= day < end for day in other)


# ---------------------------------------------------------- seed replication


def test_the_seed_blocks_share_no_instance() -> None:
    """Five seeds partition each split's trading days rather than resampling it."""

    provider = _provider(sampling_blocks=5)
    by_seed = {
        seed: {
            split: {instance.instance_id for instance in instances}
            for split, instances in provider.build_all(seed=seed).items()
        }
        for seed in range(13, 18)
    }
    for split in VALID_SPLITS:
        sets = [by_seed[seed][split] for seed in by_seed]
        assert sum(len(one) for one in sets) == len(set().union(*sets))


def test_a_sixth_seed_repeats_the_first_block() -> None:
    """The block count bounds how many independent replications exist."""

    provider = _provider(sampling_blocks=5)
    first = {
        instance.instance_id for instance in provider.build_all(seed=13)["test_id"]
    }
    sixth = {
        instance.instance_id for instance in provider.build_all(seed=18)["test_id"]
    }
    assert first == sixth


def test_a_block_keeps_whole_trading_days() -> None:
    """A day is the coupling group, so sampling must not thin its cross-section."""

    provider = _provider(sampling_blocks=5)
    whole = provider.build_all(seed=0)
    provider_all = _provider(sampling_blocks=1)
    everything = provider_all.build_all(seed=0)
    per_day_all = Counter(
        instance.optimization_metadata["coupling_key"]
        for instance in everything["train"]
    )
    per_day_block = Counter(
        instance.optimization_metadata["coupling_key"] for instance in whole["train"]
    )
    assert per_day_block
    for day, count in per_day_block.items():
        assert count == per_day_all[day]


# ---------------------------------------------------------------- exclusions


def test_the_zero_tweet_exclusion_is_counted_per_split() -> None:
    """Every split reports what fraction of its candidates carried no text."""

    provider = _provider()
    provider.build_all(seed=13)
    metadata = provider.build_metadata()
    rates = metadata["zero_tweet_exclusion_rate_by_split"]
    assert set(rates) == set(VALID_SPLITS)
    assert all(0.0 < float(rate) < 1.0 for rate in rates.values())
    counts = metadata["candidate_counts_by_split"]
    for split in VALID_SPLITS:
        eligible = counts[split]["eligible_before_text"]
        dropped = counts[split]["dropped_no_tweets"]
        assert eligible - dropped == metadata["eligible_by_split"][split]


def test_every_instance_carries_text_stamped_before_its_anchor() -> None:
    """The anchor rule is a property of the built instances, not only the filter."""

    built = _provider().build_all(seed=13)
    for instances in built.values():
        for instance in instances:
            anchor = datetime.fromisoformat(
                instance.optimization_metadata["anchor_utc"]
            )
            anchor_day = date.fromisoformat(
                instance.optimization_metadata["anchor_date"]
            )
            assert anchor == market_close_utc(anchor_day)
            assert instance.text_docs
            for document in instance.text_docs:
                stamp = datetime.fromisoformat(document.metadata["created_at_utc"])
                assert anchor - timedelta(hours=24) < stamp <= anchor
                assert document.metadata["text_provenance"] == "as_of_anchor"


# ----------------------------------------------------------- instance shape


def test_an_instance_carries_one_asset_and_its_daily_coupling_key() -> None:
    """One instance is one ticker on one day, coupled to that day's budget."""

    instance = _provider().build_all(seed=13)["test_id"][0]
    assert instance.instance_id.startswith("stocknet::")
    assert len(instance.structured_covariates["skus"]) == 1
    sku = instance.structured_covariates["skus"][0]
    lookback = int(load_config(TINY_CONFIG)["lookback_days"])
    assert set(sku) == {
        "sku_id",
        "sector",
        "return_lag_1",
        "return_lag_5",
        f"return_lag_{lookback}",
        f"realized_volatility_{lookback}",
        f"volume_zscore_{lookback}",
    }
    target = instance.uncertainty_targets["sku_targets"][0]
    assert target["realized_risk_event"] == pytest.approx(
        0.5 + target["realized_return"]
    )
    assert instance.optimization_metadata["coupling_key"] == target["target_date"]
    params = instance.optimization_metadata["sku_params"][0]
    assert params["sku_id"] == sku["sku_id"]
    assert params["patch_cost"] == 1001.0


def test_no_calendar_date_reaches_the_covariates() -> None:
    """A per-date coefficient would leak the target day's market return.

    ``test_ood_style`` is a ticker hold-out that overlaps the training period in
    time, so a coefficient fitted on the in-sample names anchored on day d
    encodes the market's realized return on d+1. The anchor and target dates
    therefore live in ``optimization_metadata``, which is never featurized.
    """

    instance = _provider().build_all(seed=13)["test_id"][0]
    context = instance.structured_covariates["context"]
    assert "anchor_date" not in context
    assert "target_date" not in context
    metadata = instance.optimization_metadata
    assert metadata["anchor_date"] < metadata["target_date"]
    assert metadata["target_date"] == (
        instance.uncertainty_targets["sku_targets"][0]["target_date"]
    )


def test_an_unknown_hold_out_sector_is_refused() -> None:
    with pytest.raises(ValueError, match="holdout_sector"):
        _provider(holdout_sector="nonexistent").build_all(seed=13)
