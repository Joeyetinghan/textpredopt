"""Offline checks for the Amazon Reviews quarterly assortment provider.

Everything here runs against the synthetic fixture under
``tests/fixtures/amazon_reviews/``, which is written by this project and
contains no upstream content.
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
from typing import Any

import pytest

from textpredopt.adapters.amazon_reviews import AmazonReviewsProvider
from textpredopt.adapters.amazon_reviews_preprocess import (
    Candidate,
    build_count_panel,
    clip_review_text,
    derived_seed,
    parse_quarter_label,
    quarter_label,
    quarter_of_timestamp,
    quarter_range,
    quarter_start,
    select_review_window,
    stratified_sample,
    subcategory_key,
    winsorized_price,
)
from textpredopt.harness.config import load_config
from textpredopt.harness.runner import build_provider

TINY_CONFIG = "configs/dataset/amazon_reviews_replenishment_tiny.yaml"
REVIEWS_PATH = "tests/fixtures/amazon_reviews/reviews.jsonl"
POST_ANCHOR_MARKER = "POSTANCHORMARKER"
HELD_OUT_FAMILY = (
    "Small Appliance Parts & Accessories > "
    "Coffee & Espresso Machine Parts & Accessories"
)
ORDERED_SPLITS = ("train", "val", "test_id", "test_ood_regime")


def _provider(**overrides: Any) -> AmazonReviewsProvider:
    """Build the tiny provider from its tracked config, with overrides."""

    config = copy.deepcopy(load_config(TINY_CONFIG))
    config.update(overrides)
    provider = build_provider(config)
    assert isinstance(provider, AmazonReviewsProvider)
    return provider


def _instances(seed: int = 13) -> dict[str, list[Any]]:
    return _provider().build_all(seed=seed)


# ------------------------------------------------------------ quarter algebra


@pytest.mark.parametrize("label", ["2016Q1", "2019Q3", "2020Q4", "2023Q2"])
def test_quarter_labels_round_trip(label: str) -> None:
    """A quarter index is an integer, so adjacency is integer arithmetic."""

    assert quarter_label(parse_quarter_label(label)) == label


def test_quarter_windows_and_starts_are_contiguous() -> None:
    """Consecutive quarters differ by one and start on the quarter boundary."""

    window = quarter_range("2019Q3", "2020Q2")
    assert [quarter_label(index) for index in window] == [
        "2019Q3",
        "2019Q4",
        "2020Q1",
        "2020Q2",
    ]
    assert quarter_start(window[0]).isoformat() == "2019-07-01"
    assert quarter_start(window[-1] + 1).isoformat() == "2020-07-01"


@pytest.mark.parametrize(
    ("moment", "expected"),
    [
        ("2019-07-01T00:00:00+00:00", "2019Q3"),
        ("2019-09-30T23:59:59+00:00", "2019Q3"),
        ("2019-10-01T00:00:00+00:00", "2019Q4"),
    ],
)
def test_timestamps_land_in_the_utc_quarter(moment: str, expected: str) -> None:
    """Timestamps are read as UTC; the datasheet says so and this pins it."""

    milliseconds = int(datetime.fromisoformat(moment).timestamp() * 1000)
    assert quarter_label(quarter_of_timestamp(milliseconds)) == expected


def test_subcategory_key_reads_two_levels_and_tolerates_none() -> None:
    """An item with no category is outside the held-out family, not inside it."""

    assert subcategory_key(["A", "B", "C"]) == "A > B"
    assert subcategory_key([]) == ""


# --------------------------------------------------------------- the panel


def test_the_panel_counts_verified_reviews_only() -> None:
    """The demand proxy is verified purchases; the fixture plants one that is not."""

    panel = build_count_panel(REVIEWS_PATH)
    assert panel.reviews_read == 382
    assert panel.reviews_verified == 381
    quarter = parse_quarter_label("2019Q3")
    # P01 carries three 2019Q3 reviews in the file, one of them unverified.
    raw = sum(
        1
        for review in _raw_rows()
        if review["parent_asin"] == "P01"
        and quarter_of_timestamp(review["timestamp"]) == quarter
    )
    assert raw == 3
    assert panel.demand("P01", quarter) == 2
    # P02 carries a verified review with no text: it is demand, not a document.
    assert panel.demand("P02", quarter) == panel.text_bearing("P02", quarter) + 1


def _raw_rows() -> list[dict]:
    """Return the fixture's review lines, before any verification filter."""

    from textpredopt.adapters.amazon_reviews_preprocess import open_jsonl

    return list(open_jsonl(REVIEWS_PATH))


# ------------------------------------------------------------ split structure


def test_split_sizes_and_semantics_match_the_config() -> None:
    """The provider writes exactly the configured blocks."""

    instances = _instances()
    config = load_config(TINY_CONFIG)
    assert {split: len(rows) for split, rows in instances.items()} == config[
        "split_sizes"
    ]
    for split, rows in instances.items():
        for instance in rows:
            assert instance.split == split
            assert (
                instance.structured_covariates["context"]["split_semantic"]
                == config["split_semantics"][split]
            )


def test_splits_are_disjoint_and_chronologically_ordered() -> None:
    """No instance is in two splits and the four dated blocks do not overlap."""

    instances = _instances()
    seen: dict[str, str] = {}
    for split, rows in instances.items():
        for instance in rows:
            assert instance.instance_id not in seen, instance.instance_id
            seen[instance.instance_id] = split
    ranges = {
        split: (
            min(
                row.structured_covariates["context"]["anchor_date"]
                for row in instances[split]
            ),
            max(
                row.structured_covariates["context"]["anchor_date"]
                for row in instances[split]
            ),
        )
        for split in ORDERED_SPLITS
    }
    for earlier, later in zip(ORDERED_SPLITS[:-1], ORDERED_SPLITS[1:]):
        assert ranges[earlier][1] < ranges[later][0], (earlier, later)


def test_the_held_out_family_appears_only_in_the_style_split() -> None:
    """An item is either in the style split or in every other split, never both."""

    provider = _provider()
    instances = provider.build_all(seed=13)
    for split, rows in instances.items():
        for instance in rows:
            item_id = instance.instance_id.split("::")[1]
            in_family = provider._subcategory(item_id) == HELD_OUT_FAMILY
            assert in_family == (split == "test_ood_style"), (split, item_id)


# ------------------------------------------------------------ anchor timing


def test_no_review_from_the_target_quarter_reaches_an_instance() -> None:
    """The fixture plants a marked review inside 2019Q4.

    It must be absent from the instance whose target quarter is 2019Q4, where it
    is post-anchor, and present in the instance whose target quarter is 2020Q1,
    where the same review is prior-quarter evidence. Asserting both directions
    is what distinguishes a working boundary from a filter that drops
    everything.
    """

    instances = _instances()
    by_id = {
        instance.instance_id: instance
        for rows in instances.values()
        for instance in rows
    }
    target_quarter = by_id["amazon_reviews::P03::2019Q4"]
    assert all(
        POST_ANCHOR_MARKER not in document.text
        for document in target_quarter.text_docs
    )
    prior_quarter = by_id["amazon_reviews::P03::2020Q1"]
    assert any(
        POST_ANCHOR_MARKER in document.text for document in prior_quarter.text_docs
    )
    for rows in instances.values():
        for instance in rows:
            context = instance.structured_covariates["context"]
            expected_quarter = quarter_label(
                parse_quarter_label(context["target_quarter"]) - 1
            )
            for document in instance.text_docs:
                assert document.metadata["anchor_date"] == context["anchor_date"]
                assert document.metadata["review_quarter"] == expected_quarter


def test_every_instance_carries_prior_quarter_text_within_the_caps() -> None:
    """Documents exist, are capped, and their count matches the context field."""

    config = load_config(TINY_CONFIG)
    for rows in _instances().values():
        for instance in rows:
            documents = instance.text_docs
            assert documents
            assert len(documents) <= config["max_reviews_per_instance"]
            assert (
                instance.structured_covariates["context"]["num_text_docs"]
                == len(documents)
            )
            assert all(
                len(document.text) <= config["max_review_chars"]
                for document in documents
            )
            assert (
                sum(len(document.text) for document in documents)
                <= config["max_total_text_chars"]
            )


def test_the_review_window_keeps_the_newest_reviews_in_order() -> None:
    """Over the cap, the oldest reviews are dropped and order is preserved."""

    panel_reviews = sorted(
        (
            review
            for review in _reviews_of("P01")
            if review.quarter == parse_quarter_label("2019Q3")
        ),
        key=lambda row: row.timestamp_ms,
    )
    kept, texts, capped = select_review_window(
        panel_reviews, max_reviews=2, max_review_chars=100, max_total_chars=1000
    )
    assert capped is (len(panel_reviews) > 2)
    assert len(kept) == 2
    assert kept == panel_reviews[-2:]
    assert [row.timestamp_ms for row in kept] == sorted(
        row.timestamp_ms for row in kept
    )
    assert all(len(text) <= 100 for text in texts)


def _reviews_of(item_id: str) -> list[Any]:
    """Return the fixture's reduced review rows for one item."""

    from textpredopt.adapters.amazon_reviews_preprocess import open_jsonl, read_review

    rows = []
    for payload in open_jsonl(REVIEWS_PATH):
        row = read_review(payload)
        if row is not None and row.item_id == item_id:
            rows.append(row)
    return rows


def test_clip_review_text_joins_title_and_body_then_trims() -> None:
    """A document is the review title followed by its body, clipped by length."""

    assert clip_review_text("Title", "Body", max_chars=100) == "Title\nBody"
    assert clip_review_text("Title", "Body", max_chars=5) == "Title"
    assert clip_review_text("", "Body", max_chars=100) == "Body"


# --------------------------------------------------------------- sampling


def test_stratified_sampling_preserves_the_nonzero_share() -> None:
    """A seed changes which instances appear, not how often demand is zero."""

    candidates = [
        Candidate(item_id=f"I{index:03d}", quarter=8076, demand_units=index % 4)
        for index in range(400)
    ]
    positives = sum(1 for row in candidates if row.demand_units > 0)
    selected = stratified_sample(candidates, size=100, seed=13, label="split")
    assert len(selected) == 100
    assert sum(1 for row in selected if row.demand_units > 0) == round(
        100 * positives / len(candidates)
    )
    other = stratified_sample(candidates, size=100, seed=14, label="split")
    assert {row.item_id for row in other} != {row.item_id for row in selected}
    assert stratified_sample(candidates, size=100, seed=13, label="split") == selected


def test_sampling_seeds_are_hashed_not_offset() -> None:
    """Adjacent seeds must not produce adjacent sampling streams (see R1)."""

    assert derived_seed(13, "a") != derived_seed(14, "a")
    assert derived_seed(13, "a") != derived_seed(13, "b")
    assert derived_seed(13, "a") == derived_seed(13, "a")
    assert abs(derived_seed(13, "a") - derived_seed(14, "a")) > 1


def test_a_split_larger_than_its_pool_fails_loudly() -> None:
    """Silently returning a short split would corrupt every downstream count."""

    with pytest.raises(ValueError, match="only"):
        stratified_sample(
            [Candidate(item_id="I", quarter=8076, demand_units=1)],
            size=5,
            seed=13,
            label="test_id",
        )


def test_seeds_change_the_instance_set(tmp_path: Any) -> None:
    """Replications must differ in content, not only in a recorded seed."""

    thirteen = {row.instance_id for row in _instances(13)["train"]}
    fourteen = {row.instance_id for row in _instances(14)["train"]}
    assert thirteen != fourteen


# --------------------------------------------------------- labels and costs


def test_targets_carry_scaled_demand_the_raw_count_and_a_clipped_event() -> None:
    """Both structures read one label: the newsvendor scaled, the knapsack clipped."""

    scale = load_config(TINY_CONFIG)["demand_scale"]
    for rows in _instances().values():
        for instance in rows:
            target = instance.uncertainty_targets["sku_targets"][0]
            assert target["realized_demand"] == pytest.approx(
                target["realized_verified_reviews"] / scale
            )
            assert target["realized_risk_event"] == pytest.approx(
                min(1.0, target["realized_demand"])
            )
            quantiles = target["oracle_quantiles"]
            assert set(quantiles) == {"q10", "q50", "q90"}
            assert all(value > 0.0 for value in quantiles.values())
            assert quantiles["q50"] == pytest.approx(
                max(target["realized_demand"], 1e-6)
            )


def test_cost_parameters_serve_both_structures_from_one_price() -> None:
    """Newsvendor prices and knapsack shelf costs are one declared price apart."""

    config = load_config(TINY_CONFIG)
    scale = config["demand_scale"]
    for rows in _instances().values():
        for instance in rows:
            parameters = instance.optimization_metadata["sku_params"][0]
            price = parameters["unit_price"]
            assert config["min_price"] <= price <= config["max_price"]
            assert parameters["sell_price"] == pytest.approx(price * scale)
            assert parameters["unit_cost"] == pytest.approx(
                price * (1.0 - config["margin_rate"]) * scale
            )
            assert parameters["salvage_value"] == pytest.approx(
                price * config["salvage_rate"] * scale
            )
            assert parameters["patch_cost"] == pytest.approx(
                price * config["shelf_cost_rate"]
            )
            assert parameters["loss_if_exploited"] == pytest.approx(
                price * config["margin_rate"] * scale
            )
            assert parameters["wait_cost"] == 0.0
            assert parameters["residual_loss_if_patched"] == 0.0
            assert instance.optimization_metadata["capacity"] > 0.0


def test_a_missing_price_is_imputed_and_an_extreme_price_is_winsorized() -> None:
    """Both branches are declared, counted, and exercised by the fixture."""

    value, imputed, clipped = winsorized_price(
        None, fallback=30.91, minimum=5.0, maximum=500.0
    )
    assert (value, imputed, clipped) == (30.91, True, False)
    assert winsorized_price(4200.0, fallback=30.91, minimum=5.0, maximum=500.0) == (
        500.0,
        False,
        True,
    )
    # Rounded to cents so the knapsack's integer cost scaling can represent it.
    assert winsorized_price(
        12.3456, fallback=30.91, minimum=5.0, maximum=500.0
    ) == (12.35, False, False)
    for rows in _instances().values():
        for instance in rows:
            cost = instance.optimization_metadata["sku_params"][0]["patch_cost"]
            assert abs(round(cost * 1000) / 1000 - cost) < 1e-9
    provider = _provider()
    provider.build_all(seed=13)
    metadata = provider.build_metadata()
    assert metadata["price_imputed"] > 0
    assert metadata["instances"] == sum(
        load_config(TINY_CONFIG)["split_sizes"].values()
    )
    assert metadata["category"] == "Appliances"
    assert metadata["held_out_subcategory"] == HELD_OUT_FAMILY


# ------------------------------------------------------------- provenance


def test_no_covariate_comes_from_the_metadata_snapshot() -> None:
    """The snapshot's rating fields are reconstructed, never copied."""

    instance = _instances()["test_id"][0]
    covariates = instance.structured_covariates["skus"][0]
    assert set(covariates) - {"sku_id"} == {
        "history_listing_age_quarters",
        "history_reviews_to_anchor",
        "history_mean_rating_to_anchor",
        "history_prior_quarter_reviews",
        "history_prior_year_reviews",
        "history_prior_quarter_mean_rating",
        "history_prior_quarter_share_five_star",
        "history_prior_quarter_share_low_star",
        "history_prior_quarter_mean_helpful_votes",
        "history_demand_lag_1",
        "history_demand_lag_2",
        "history_demand_lag_3",
        "history_demand_lag_4",
    }
    assert "price" not in covariates
    assert "categories" not in covariates


def test_the_stronger_provenance_claim_is_rejected() -> None:
    """A config cannot upgrade the declaration without changing the adapter."""

    provider = _provider(text_provenance="as_of_anchor")
    with pytest.raises(ValueError, match="text_provenance"):
        provider.build_all(seed=13)


def test_documents_and_metadata_declare_the_same_provenance() -> None:
    """The instance and its documents cannot disagree about timing."""

    for rows in _instances().values():
        for instance in rows:
            declared = instance.optimization_metadata["text_provenance"]
            assert declared == "as_of_declared_window"
            assert all(
                document.metadata["text_provenance"] == declared
                for document in instance.text_docs
            )


# ---------------------------------------------------------- MNL provider wiring


def test_build_provider_routes_the_mnl_rolling_config_to_the_assortment_cell() -> None:
    """``build_provider`` must build the coupled cell the config declares.

    ``configs/dataset/amazon_assortment_rolling_build.yaml`` sets
    ``assortment_formulation: "mnl"`` and the group-sizing fields the coupled
    mode needs. Before this test, ``providers.py::_amazon_reviews`` dropped
    every one of those fields and required ``split_windows`` and
    ``split_sizes``, which this build config does not carry -- a rolling
    origin's ``split_windows`` is computed per origin by
    ``scripts/materialize_amazon_rolling.py`` -- so ``build_provider`` raised a
    ``KeyError`` on it instead of building the assortment cell it declares.

    The paths and group thresholds are overridden to the tiny offline fixture
    under ``tests/fixtures/amazon_assortment/`` -- the same fixture
    ``tests/test_amazon_assortment_rolling.py`` uses -- and one origin's
    ``split_windows`` is supplied directly, the way the rolling materializer
    supplies it, rather than reading staged Amazon data.
    """

    config = copy.deepcopy(
        load_config("configs/dataset/amazon_assortment_rolling_build.yaml")
    )
    config.update(
        {
            "reviews_path": "tests/fixtures/amazon_assortment/reviews.jsonl",
            "meta_path": "tests/fixtures/amazon_assortment/meta.jsonl",
            "min_group_size": 4,
            "max_group_size": 5,
            "cardinality_fraction": 0.5,
            "cardinality_floor": 2,
            "lookback_quarters": 1,
            "max_reviews_per_instance": 3,
            "max_review_chars": 200,
            "max_total_text_chars": 500,
            "demand_scale": 10.0,
            "split_windows": {"test_id": ["2019Q2", "2019Q2"]},
            "split_sizes": {},
        }
    )

    provider = build_provider(config)

    assert isinstance(provider, AmazonReviewsProvider)
    assert provider.assortment_formulation == "mnl"
    instances = provider.build("test_id", seed=13)
    assert instances
    for instance in instances:
        metadata = instance.optimization_metadata
        assert metadata["optimizer_type"] == "mnl_assortment"
        assert isinstance(metadata["coupling_key"], str) and metadata["coupling_key"]
