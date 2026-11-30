"""Offline checks for the StockNet anchor, text window and cost arithmetic."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from textpredopt.adapters.stocknet_preprocess import (
    RETURN_CENTER,
    SECTOR_BY_TICKER,
    SECTORS,
    Tweet,
    add_months,
    cap_tweets,
    centered_return,
    highest_trailing_volatility_window,
    load_price_history,
    load_ticker_tweets,
    load_tweets_in_window,
    make_portfolio_costs,
    market_close_utc,
    normalize_tweet_text,
    parse_tweet_timestamp,
    realized_position_value,
    tweets_in_window,
)
from textpredopt.structures.budget_knapsack import BudgetKnapsackStructure
from textpredopt.structures.threshold_act_wait import (
    realized_cost_for_action,
)

FIXTURE_ROOT = Path("tests/fixtures/stocknet")


def _tweet(stamp: str, tweet_id: str = "1", text: str = "$AAPL up") -> Tweet:
    return Tweet(
        tweet_id=tweet_id, created_at=parse_tweet_timestamp(stamp), text=text
    )


# ------------------------------------------------------------ anchor timing


def test_the_anchor_follows_daylight_saving_rather_than_a_fixed_offset() -> None:
    """16:00 in New York is 21:00Z in winter and 20:00Z in summer."""

    assert market_close_utc(date(2015, 1, 5)) == datetime(
        2015, 1, 5, 21, 0, tzinfo=timezone.utc
    )
    assert market_close_utc(date(2015, 7, 6)) == datetime(
        2015, 7, 6, 20, 0, tzinfo=timezone.utc
    )


def test_the_window_admits_the_anchor_instant_and_excludes_the_next_second() -> None:
    """The window is half-open at its start and closed at the anchor close."""

    anchor = market_close_utc(date(2015, 1, 5))
    tweets = [
        _tweet("Sun Jan 04 20:59:59 +0000 2015", "before-window"),
        _tweet("Sun Jan 04 21:00:00 +0000 2015", "on-window-start"),
        _tweet("Mon Jan 05 12:00:00 +0000 2015", "inside"),
        _tweet("Mon Jan 05 21:00:00 +0000 2015", "on-anchor"),
        _tweet("Mon Jan 05 21:00:01 +0000 2015", "after-anchor"),
    ]
    kept = tweets_in_window(
        tweets, window_start=anchor - timedelta(hours=24), window_end=anchor
    )
    assert [tweet.tweet_id for tweet in kept] == ["inside", "on-anchor"]


def test_a_tweet_written_after_the_anchor_never_enters_the_window(
    tmp_path: Path,
) -> None:
    """The filter reads the tweet's own timestamp, not the day file's name."""

    directory = tmp_path / "AAPL"
    directory.mkdir(parents=True)
    # Both tweets live in the file named for the target day; only the one
    # stamped before the previous close may be read at that anchor.
    (directory / "2015-01-06").write_text(
        "\n".join(
            json.dumps(
                {
                    "id_str": name,
                    "created_at": stamp,
                    "text": f"$AAPL {name}",
                }
            )
            for name, stamp in (
                ("pre-anchor", "Mon Jan 05 19:30:00 +0000 2015"),
                ("post-anchor", "Mon Jan 05 23:30:00 +0000 2015"),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    anchor = market_close_utc(date(2015, 1, 5))
    kept = load_tweets_in_window(
        tmp_path, "AAPL", window_start=anchor - timedelta(hours=24), window_end=anchor
    )
    assert [tweet.tweet_id for tweet in kept] == ["pre-anchor"]


def test_day_files_either_side_of_the_window_are_opened_and_then_filtered(
    tmp_path: Path,
) -> None:
    """The upstream file boundary is not a clock, so neighbours are read too."""

    directory = tmp_path / "AAPL"
    directory.mkdir(parents=True)
    (directory / "2015-01-05").write_text(
        json.dumps(
            {
                "id_str": "late-on-the-fourth",
                # Stamped on the 4th but stored in the file named for the 5th.
                "created_at": "Sun Jan 04 23:40:00 +0000 2015",
                "text": "$AAPL evening note",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    anchor = market_close_utc(date(2015, 1, 5))
    kept = load_tweets_in_window(
        tmp_path, "AAPL", window_start=anchor - timedelta(hours=24), window_end=anchor
    )
    assert [tweet.tweet_id for tweet in kept] == ["late-on-the-fourth"]


def test_a_missing_ticker_directory_yields_no_tweets(tmp_path: Path) -> None:
    """A ticker the corpus never collected is empty, not an error."""

    assert load_ticker_tweets(tmp_path, "NOPE") == []


# -------------------------------------------------------------- text hygiene


def test_entities_are_resolved_and_whitespace_collapsed() -> None:
    """StockNet stores the API payload verbatim, entities and newlines included."""

    assert normalize_tweet_text("$AAPL up &gt;5%\n  today  &amp; tomorrow") == (
        "$AAPL up >5% today & tomorrow"
    )


def test_caps_drop_the_oldest_text_and_keep_chronological_order() -> None:
    """What survives a cap is the text closest to the anchor."""

    tweets = [
        _tweet(f"Mon Jan 05 1{index}:00:00 +0000 2015", str(index), "x" * 100)
        for index in range(5)
    ]
    by_count = cap_tweets(tweets, max_count=2, max_characters=10_000)
    assert [tweet.tweet_id for tweet in by_count] == ["3", "4"]
    by_characters = cap_tweets(tweets, max_count=10, max_characters=250)
    assert [tweet.tweet_id for tweet in by_characters] == ["3", "4"]


def test_a_cap_never_empties_a_window() -> None:
    """One over-long tweet is still text; the caps must not exclude the instance."""

    tweets = [_tweet("Mon Jan 05 12:00:00 +0000 2015", "only", "x" * 5_000)]
    assert cap_tweets(tweets, max_count=20, max_characters=100) == tweets


# ------------------------------------------------------------ cost arithmetic


@pytest.mark.parametrize("realized", [-0.08, -0.001, 0.0, 0.0004, 0.05])
def test_the_knapsack_pays_exactly_the_position_profit_after_fees(
    realized: float,
) -> None:
    """The structure's own arithmetic reproduces q * (r - k) on a held position."""

    costs = make_portfolio_costs(position_size=1000.0, transaction_cost_rate=0.001)
    structure = BudgetKnapsackStructure()
    value = structure.realized_objective(
        type(
            "Solution",
            (),
            {"actions": {"AAPL": 1.0}},
        )(),
        {"AAPL": centered_return(realized)},
        {"sku_params": {"AAPL": costs}},
    )
    expected = realized_position_value(
        position_size=1000.0, transaction_cost_rate=0.001, realized_return=realized
    )
    assert value == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("realized", [-0.03, 0.0009, 0.0011, 0.04])
def test_act_wait_prefers_holding_exactly_when_the_return_clears_the_fee(
    realized: float,
) -> None:
    """The same parameters make the threshold rule read 'return beats cost'."""

    costs = make_portfolio_costs(position_size=1000.0, transaction_cost_rate=0.001)
    outcome = centered_return(realized)
    act = realized_cost_for_action(
        action=1.0,
        realized_event=outcome,
        patch_cost=costs["patch_cost"],
        wait_cost=costs["wait_cost"],
        loss_if_exploited=costs["loss_if_exploited"],
        residual_loss_if_patched=costs["residual_loss_if_patched"],
    )
    wait = realized_cost_for_action(
        action=0.0,
        realized_event=outcome,
        patch_cost=costs["patch_cost"],
        wait_cost=costs["wait_cost"],
        loss_if_exploited=costs["loss_if_exploited"],
        residual_loss_if_patched=costs["residual_loss_if_patched"],
    )
    assert (act < wait) is (realized > 0.001)


def test_the_centering_is_the_midpoint_of_the_summary_domain() -> None:
    """A flat day sits at 0.5, so both signs of a return stay inside [0, 1]."""

    assert centered_return(0.0) == RETURN_CENTER
    assert 0.0 < centered_return(-0.4) < centered_return(0.4) < 1.0


def test_costs_are_representable_at_the_solver_cost_precision() -> None:
    """The knapsack scales costs to integers at 1/1000, so they must be exact."""

    costs = make_portfolio_costs(position_size=1000.0, transaction_cost_rate=0.001)
    assert costs == {
        "patch_cost": 1001.0,
        "wait_cost": 500.0,
        "loss_if_exploited": 1000.0,
        "residual_loss_if_patched": 0.0,
    }


def test_a_non_positive_position_is_rejected() -> None:
    with pytest.raises(ValueError, match="position_size"):
        make_portfolio_costs(position_size=0.0, transaction_cost_rate=0.001)


# ------------------------------------------------------ the sector reference


def test_the_sector_table_covers_the_published_universe() -> None:
    """All 88 target stocks carry the source table's own sector."""

    assert len(SECTOR_BY_TICKER) == 88
    assert len(SECTORS) == 9
    assert SECTOR_BY_TICKER["AAPL"] == "consumer_goods"
    assert sum(1 for value in SECTOR_BY_TICKER.values() if value == "conglomerates") == 8
    # Every other sector contributed its ten largest names.
    for sector in SECTORS:
        if sector == "conglomerates":
            continue
        assert sum(1 for value in SECTOR_BY_TICKER.values() if value == sector) == 10


# ------------------------------------------------------- the regime window


def test_the_regime_window_is_chosen_on_pre_window_volatility_only() -> None:
    """The start day maximizing trailing volatility wins, ties going earliest."""

    days = [date(2015, 8, day) for day in (3, 4, 5, 6)]
    start, end = highest_trailing_volatility_window(
        candidate_days=days,
        volatility_by_day={
            days[0]: 0.01,
            days[1]: 0.04,
            days[2]: 0.04,
            days[3]: 0.02,
        },
        window_months=2,
        window_end_limit=date(2016, 1, 1),
    )
    assert (start, end) == (date(2015, 8, 4), date(2015, 10, 4))


def test_a_window_that_would_run_past_the_period_is_not_a_candidate() -> None:
    """Only a window that fits inside the evaluation period may be chosen."""

    days = [date(2015, 11, 2), date(2015, 11, 3)]
    start, _ = highest_trailing_volatility_window(
        candidate_days=days,
        volatility_by_day={days[0]: 0.01, days[1]: 0.09},
        window_months=2,
        window_end_limit=date(2016, 1, 2),
    )
    assert start == days[0]
    with pytest.raises(ValueError, match="No candidate start day"):
        highest_trailing_volatility_window(
            candidate_days=days,
            volatility_by_day={days[0]: 0.01, days[1]: 0.09},
            window_months=2,
            window_end_limit=date(2015, 12, 31),
        )


def test_month_arithmetic_clamps_to_the_end_of_a_short_month() -> None:
    assert add_months(date(2015, 12, 31), 2) == date(2016, 2, 29)
    assert add_months(date(2015, 1, 31), 1) == date(2015, 2, 28)


# ------------------------------------------------------------------- prices


def test_prices_are_read_from_the_adjusted_close() -> None:
    """A split inside the window would read as a crash from the raw close."""

    history = load_price_history(
        FIXTURE_ROOT / "price" / "raw" / "AAPL.csv", ticker="AAPL"
    )
    assert history.ticker == "AAPL"
    assert history.days == sorted(history.days)
    index = history.index_of(history.days[30])
    assert index == 30
    # The fixture row for 2014-02-17 has Close 99.3564 and Adj Close 97.2000, so
    # the raw close would give +0.70% and the adjusted close gives -1.49%.
    assert history.days[index] == date(2014, 2, 17)
    assert history.adjusted_return(index, 1) == pytest.approx(97.2 / 98.6656 - 1.0)
    assert history.adjusted_return(0, 1) is None
    assert history.realized_volatility(index, 20) > 0.0
    assert history.volume_zscore(index, 20) is not None
