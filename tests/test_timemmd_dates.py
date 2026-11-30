"""Tests for Time-MMD Energy date parsing and the leakage anchoring rule."""

from __future__ import annotations

from datetime import date

from textpredopt.adapters.timemmd_energy_preprocess import (
    extract_mentioned_dates,
    latest_mentioned_date,
    load_facts,
    load_price_series,
    make_act_wait_costs,
    realized_risk_event,
    series_id_for_header,
)

# The fictitious report gives an observation made after its declared window.
POST_WINDOW_FACT = (
    "A fictional fuel depot posted a price of $4.73 per gallon on December 26, 2011."
)
POST_WINDOW_START = date(2011, 12, 19)
POST_WINDOW_END = date(2011, 12, 23)


def _latest(text: str, start: date, end: date) -> date | None:
    return latest_mentioned_date(text, window_start=start, window_end=end)


def test_post_window_report_fact_reveals_a_date_after_its_window() -> None:
    """The canonical leakage case is detected and dated exactly."""

    mentioned = extract_mentioned_dates(
        POST_WINDOW_FACT, window_start=POST_WINDOW_START, window_end=POST_WINDOW_END
    )
    assert mentioned == [date(2011, 12, 26)]
    latest = _latest(POST_WINDOW_FACT, POST_WINDOW_START, POST_WINDOW_END)
    assert latest is not None
    assert (latest - POST_WINDOW_END).days == 3


def test_month_name_forms_parse_with_abbreviations_and_ordinals() -> None:
    window_start, window_end = date(2012, 2, 6), date(2012, 2, 10)
    assert _latest("Prices rose on Feb. 13, 2012.", window_start, window_end) == date(
        2012, 2, 13
    )
    assert _latest("Prices rose on 13 February 2012.", window_start, window_end) == date(
        2012, 2, 13
    )
    assert _latest("Prices rose on February 13th, 2012.", window_start, window_end) == date(
        2012, 2, 13
    )


def test_iso_and_slash_forms_parse() -> None:
    window_start, window_end = date(2022, 6, 6), date(2022, 6, 12)
    assert _latest("Stocks were drawn on 2022-06-15.", window_start, window_end) == date(
        2022, 6, 15
    )
    assert _latest("Stocks were drawn on 6/13/22.", window_start, window_end) == date(
        2022, 6, 13
    )


def test_year_less_month_day_resolves_to_the_nearest_year() -> None:
    """A year-less mention takes the calendar year closest to the window."""

    assert _latest("Prices peaked on Dec. 26.", date(2011, 12, 19), date(2011, 12, 23)) == date(
        2011, 12, 26
    )
    # A late-December window naming January belongs to the following year.
    assert _latest("Prices peaked on Jan. 3.", date(2011, 12, 26), date(2012, 1, 1)) == date(
        2012, 1, 3
    )
    # An early-January window naming December belongs to the previous year.
    assert _latest("Prices peaked on Dec. 28.", date(2012, 1, 2), date(2012, 1, 8)) == date(
        2011, 12, 28
    )


def test_bare_day_of_month_resolves_only_inside_a_single_month_window() -> None:
    single_month = _latest(
        "Crude inventories were drawn down on the 14th.",
        date(2012, 2, 6),
        date(2012, 2, 12),
    )
    assert single_month == date(2012, 2, 14)

    straddling = _latest(
        "Crude inventories were drawn down on the 14th.",
        date(2012, 1, 30),
        date(2012, 2, 5),
    )
    assert straddling is None


def test_ordinal_rank_without_a_preposition_is_not_a_date() -> None:
    """A rank such as "the 40th President" must not be read as a date."""

    window_start, window_end = date(1982, 1, 25), date(1982, 1, 31)
    assert (
        _latest("The 40th consecutive week of stable imports.", window_start, window_end)
        is None
    )
    assert (
        _latest("Nigeria was the 5th largest oil supplier.", window_start, window_end)
        is None
    )


def test_bare_month_and_year_is_not_read_as_a_day() -> None:
    """A bare month and year names no day, so it yields no date."""

    window_start, window_end = date(1980, 2, 18), date(1980, 2, 24)
    assert (
        extract_mentioned_dates(
            "The oil situation changed in February 1980.",
            window_start=window_start,
            window_end=window_end,
        )
        == []
    )


def test_multiple_dates_are_all_returned_sorted() -> None:
    window_start, window_end = date(2012, 1, 2), date(2012, 1, 8)
    mentioned = extract_mentioned_dates(
        "Prices fell on January 3, 2012 and again on 2012-01-09.",
        window_start=window_start,
        window_end=window_end,
    )
    assert mentioned == [date(2012, 1, 3), date(2012, 1, 9)]


def test_fixture_price_series_maps_nine_named_series() -> None:
    prices = load_price_series("tests/fixtures/timemmd/numerical/Energy/Energy.csv")
    assert prices.series_ids[0] == "us_national"
    assert len(prices.series_ids) == 9
    assert prices.dates == sorted(prices.dates)
    assert prices.index_at_or_before(prices.dates[0]) == 0
    assert prices.index_at_or_before(date(1900, 1, 1)) is None


def test_series_id_mapping_rejects_an_unknown_column() -> None:
    assert series_id_for_header("OT") == "us_national"
    assert series_id_for_header("Weekly Gulf Coast All Grades") == "gulf_coast"
    assert series_id_for_header("Weekly Antarctic All Grades") is None


def test_load_facts_never_reads_the_generated_preds_column() -> None:
    facts = load_facts(
        "tests/fixtures/timemmd/textual/Energy/Energy_report.csv",
        source="timemmd_energy_report",
        source_file="textual/Energy/Energy_report.csv",
    )
    assert facts[0].text == POST_WINDOW_FACT
    for fact in facts:
        assert "SYNTHETIC_PREDS_TEXT_MUST_NOT_REACH_AN_INSTANCE" not in fact.text


def test_risk_event_fires_only_above_the_carry_cost() -> None:
    assert (
        realized_risk_event(
            price_at_anchor=3.00, price_at_target=3.02, holding_cost_per_unit=0.015
        )
        == 1
    )
    assert (
        realized_risk_event(
            price_at_anchor=3.00, price_at_target=3.01, holding_cost_per_unit=0.015
        )
        == 0
    )
    assert (
        realized_risk_event(
            price_at_anchor=3.00, price_at_target=2.80, holding_cost_per_unit=0.015
        )
        == 0
    )


def test_act_wait_costs_round_to_the_solver_cost_precision() -> None:
    costs = make_act_wait_costs(
        consumption_units=1000.0,
        holding_cost_per_unit=0.01629,
        expected_rise=0.0594,
        residual_loss_fraction=0.05,
    )
    assert costs["patch_cost"] == 16.29
    assert costs["wait_cost"] == 0.0
    assert costs["loss_if_exploited"] == 59.4
    assert costs["residual_loss_if_patched"] == 2.97
    assert round(costs["patch_cost"] * 1000) / 1000 == costs["patch_cost"]
