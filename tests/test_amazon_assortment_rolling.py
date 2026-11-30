"""Offline checks for the Amazon MNL assortment cell on rolling origins.

Everything here runs against the synthetic fixture under
``tests/fixtures/amazon_assortment/``, which is written by this project and
contains no upstream content. The fixture is small enough to reason about: five
product families, one of them too small to be a decision and one item with no
family at all, and one product that sells nothing for a quarter so that a group
changes size between origins.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import pytest

from textpredopt.adapters.amazon_reviews import AmazonReviewsProvider
from textpredopt.adapters.amazon_reviews_preprocess import (
    mnl_cardinality,
    mnl_revenue,
    parse_quarter_label,
)

FIXTURE_ROOT = Path("tests/fixtures/amazon_assortment")
DRYER = "Appliances > Parts & Accessories > Dryer Parts"
WASHER = "Appliances > Parts & Accessories > Washer Parts"
ICE = "Appliances > Refrigerators, Freezers & Ice Makers > Ice Makers"
DISHWASHER = "Appliances > Dishwashers > Built-In Dishwashers"
ORIGIN_QUARTERS = ("2019Q1", "2019Q2", "2019Q3")

#: The build config the fixture is sized for. The production values are in
#: ``configs/dataset/amazon_assortment_rolling_build.yaml``; these are the same
#: rules with the thresholds scaled to a corpus a reader can hold in their head.
FIXTURE_CONFIG: dict[str, Any] = {
    "dataset_id": "amazon_assortment_rolling_test",
    "reviews_path": str(FIXTURE_ROOT / "reviews.jsonl"),
    "meta_path": str(FIXTURE_ROOT / "meta.jsonl"),
    "category": "Appliances",
    "assortment_formulation": "mnl",
    "held_out_subcategory": "",
    "group_subcategory_depth": 3,
    "min_group_size": 4,
    "max_group_size": 5,
    "cardinality_fraction": 0.5,
    "cardinality_floor": 2,
    "split_semantics": {
        "train": "train",
        "val": "validation",
        "test_id": "test_future",
        "test_ood_style": "test_future",
        "test_ood_regime": "test_future",
    },
    "label_type": "verified_review_count_next_quarter",
    "label_observation_date": "2019-10-01",
    "lookback_quarters": 1,
    "min_prior_reviews": 1,
    "max_reviews_per_instance": 3,
    "max_review_chars": 200,
    "max_total_text_chars": 500,
    "demand_scale": 10.0,
    "margin_rate": 0.30,
    "fallback_price": 30.91,
    "min_price": 5.0,
    "max_price": 500.0,
    "rolling_origins": 3,
    "rolling_first_origin_quarter": "2019Q1",
    "rolling_train_quarters": 2,
    "rolling_validation_quarters": 1,
    "text_provenance": "as_of_declared_window",
}


def _materializer_module() -> Any:
    """Load the rolling materializer as a module, the way the CLI runs it."""

    path = Path("scripts/materialize_amazon_rolling.py")
    spec = importlib.util.spec_from_file_location("amazon_rolling_materializer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the rolling Amazon materializer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(**overrides: Any) -> dict[str, Any]:
    config = copy.deepcopy(FIXTURE_CONFIG)
    config.update(overrides)
    return config


def _provider(**overrides: Any) -> AmazonReviewsProvider:
    """Build the fixture provider directly, without the rolling calendar."""

    config = _config(**overrides)
    names = {
        key: value
        for key, value in config.items()
        if key in AmazonReviewsProvider.__dataclass_fields__
    }
    return AmazonReviewsProvider(**names)


@pytest.fixture(scope="module")
def rolling_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Materialize the three fixture origins once for the whole module."""

    module = _materializer_module()
    root = tmp_path_factory.mktemp("amazon_rolling") / "rolling"
    module.materialize(_config(), output_dir=root, seed=13, origins=3)
    return root


def _rows(root: Path, seed: int, split: str) -> list[dict[str, Any]]:
    path = root / f"s{seed}" / "instances" / f"{split}.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _manifest(root: Path, *parts: str) -> dict[str, Any]:
    path = root.joinpath(*parts) / "manifest.json" if parts else root / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _groups(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["optimization_metadata"]["coupling_key"]), []).append(
            row
        )
    return grouped


# ------------------------------------------------------------ the decision


def test_a_group_is_one_product_family_in_one_target_quarter(
    rolling_root: Path,
) -> None:
    """The coupling key names the family and the quarter, and nothing else."""

    rows = _rows(rolling_root, 13, "test_id")
    grouped = _groups(rows)
    assert set(grouped) == {
        f"{DRYER}@2019Q1",
        f"{WASHER}@2019Q1",
        f"{ICE}@2019Q1",
    }
    for key, members in grouped.items():
        family, quarter = key.rsplit("@", 1)
        for member in members:
            metadata = member["optimization_metadata"]
            assert metadata["optimizer_type"] == "mnl_assortment"
            assert metadata["assortment_group"] == family
            assert metadata["target_quarter"] == quarter
            assert metadata["anchor_date"] == "2019-01-01"
            assert metadata["target_date"] == "2019-04-01"


def test_a_family_too_small_to_choose_from_is_dropped_and_counted(
    rolling_root: Path,
) -> None:
    """Two dishwashers are not an assortment decision, and the count says so."""

    for seed in (13, 14, 15):
        rows = _rows(rolling_root, seed, "test_id")
        assert all(
            DISHWASHER not in str(row["optimization_metadata"]["assortment_group"])
            for row in rows
        )
        manifest = _manifest(rolling_root, f"s{seed}")
        pools = manifest["provider_metadata"]["split_pools"]["test_id"]
        assert pools["groups_dropped_below_min_size"] == 1
        assert pools["candidates_dropped_with_small_group"] == 2
        # E01 carries no category at all, so it belongs to no family.
        assert pools["items_without_group_key"] == 1


def test_every_instance_of_a_group_repeats_the_group_verbatim(
    rolling_root: Path,
) -> None:
    """The structure can rebuild one decision from any of its instances."""

    module = _materializer_module()
    for seed in (13, 14, 15):
        for split in ("train", "val", "test_id"):
            for key, members in _groups(_rows(rolling_root, seed, split)).items():
                reference = members[0]["optimization_metadata"]
                for field in module.GROUP_INVARIANT_FIELDS:
                    values = {
                        json.dumps(member["optimization_metadata"][field])
                        for member in members
                    }
                    assert len(values) == 1, (key, field, values)
                assert len(members) == reference["group_size"]


def test_assets_are_the_group_sku_ids_in_one_ascending_order(
    rolling_root: Path,
) -> None:
    """A shared asset order is what lets a solver align its own vectors."""

    for key, members in _groups(_rows(rolling_root, 13, "test_id")).items():
        assets = list(members[0]["optimization_metadata"]["assets"])
        assert assets == sorted(assets)
        own = sorted(
            str(member["optimization_metadata"]["sku_id"]) for member in members
        )
        assert own == assets, key
        targets = sorted(
            str(member["uncertainty_targets"]["sku_targets"][0]["sku_id"])
            for member in members
        )
        assert targets == assets


def test_an_oversized_family_keeps_its_most_reviewed_candidates(
    rolling_root: Path,
) -> None:
    """The cap is resolved by pre-anchor popularity, never by the label.

    The fixture's dryer family has six candidates and the cap is five. A06 is
    the least reviewed in every quarter before every anchor, so it is the one
    the cap drops, in every origin.
    """

    for seed in (13, 14, 15):
        rows = _rows(rolling_root, seed, "test_id")
        dryer = [
            row
            for row in rows
            if row["optimization_metadata"]["assortment_group"] == DRYER
        ]
        items = sorted(row["instance_id"].split("::")[1] for row in dryer)
        assert items == ["A01", "A02", "A03", "A04", "A05"]
        manifest = _manifest(rolling_root, f"s{seed}")
        pools = manifest["provider_metadata"]["split_pools"]["test_id"]
        assert pools["groups_truncated_to_max_size"] == 1
        assert pools["candidates_dropped_by_cap"] == 1


def test_the_cardinality_rule_is_a_declared_fraction_with_a_floor() -> None:
    """K is a rule applied to the offer set, not a number chosen per group."""

    assert mnl_cardinality(4, fraction=0.5, floor=2) == 2
    assert mnl_cardinality(5, fraction=0.5, floor=2) == 3
    assert mnl_cardinality(2, fraction=0.5, floor=3) == 2
    for size in range(9, 2001):
        cardinality = mnl_cardinality(size, fraction=0.20, floor=3)
        assert cardinality == max(3, math.ceil(0.20 * size))
        # The production floor and fraction are chosen so that every admissible
        # group offers at most a third of its candidates, so no admissible
        # group may offer nearly all of them.
        assert 3 * cardinality <= size
    with pytest.raises(ValueError):
        mnl_cardinality(0, fraction=0.2, floor=3)
    with pytest.raises(ValueError):
        mnl_cardinality(10, fraction=0.0, floor=3)


def test_the_declared_cardinality_matches_the_declared_rule(
    rolling_root: Path,
) -> None:
    """The instances agree with the rule their own metadata declares."""

    for key, members in _groups(_rows(rolling_root, 13, "test_id")).items():
        metadata = members[0]["optimization_metadata"]
        expected = mnl_cardinality(
            int(metadata["group_size"]),
            fraction=float(metadata["cardinality_fraction"]),
            floor=int(metadata["cardinality_floor"]),
        )
        assert metadata["cardinality"] == expected, key
        assert 1 <= metadata["cardinality"] <= metadata["group_size"]


# --------------------------------------------------------- the two numbers


def test_revenue_is_the_listed_price_and_the_margin_is_applied_once(
    rolling_root: Path,
) -> None:
    """Both factors stay in the instance, so the product can be checked.

    `docs/INSTANCE_CONTRACT.md` makes the structure compute a product's
    coefficient as `revenue * margin_rate`, so `revenue` is the listed price.
    Writing the margin into `revenue` as well would take it twice. Scaling
    every coefficient by one constant leaves the arg-max assortment unchanged,
    so that mistake changes no decision and no gate verdict and shows up only
    as revenue and regret reported smaller than they are.
    """

    for row in _rows(rolling_root, 13, "test_id"):
        metadata = row["optimization_metadata"]
        assert metadata["revenue"] == pytest.approx(metadata["unit_price"])
        assert mnl_revenue(unit_price=metadata["unit_price"]) == pytest.approx(
            metadata["revenue"]
        )
        assert 0.0 < float(metadata["margin_rate"]) <= 1.0
        assert 5.0 <= metadata["unit_price"] <= 500.0
        assert "sku_params" not in metadata
        assert "capacity" not in metadata


def test_prior_attraction_is_the_pre_anchor_verified_review_count(
    rolling_root: Path,
) -> None:
    """The popularity floor reads reviews that existed before the anchor.

    A03 carries four verified reviews in 2018Q4 and one of them has no text.
    The attraction floor counts all four, because the label it floors counts
    all four; the text window can only carry the three that are documents.
    """

    rows = {
        row["instance_id"]: row for row in _rows(rolling_root, 13, "test_id")
    }
    instance = rows["amazon_reviews::A03::2019Q1"]
    metadata = instance["optimization_metadata"]
    covariates = instance["structured_covariates"]["skus"][0]
    assert metadata["prior_attraction_reviews"] == 4
    assert metadata["prior_attraction"] == pytest.approx(4 / 10.0)
    assert metadata["prior_attraction"] == pytest.approx(
        covariates["history_demand_lag_1"]
    )
    assert len(instance["text_docs"]) == 3


def test_the_label_is_the_target_quarter_count_over_the_declared_scale(
    rolling_root: Path,
) -> None:
    """The attraction target keeps its contract name and its declared scale."""

    for row in _rows(rolling_root, 13, "test_id"):
        target = row["uncertainty_targets"]["sku_targets"][0]
        scale = float(row["optimization_metadata"]["demand_scale"])
        assert target["realized_demand"] == pytest.approx(
            target["realized_verified_reviews"] / scale
        )
    # B05 sells nothing in 2019Q1: a zero label is a real outcome here.
    zero = next(
        row
        for row in _rows(rolling_root, 13, "test_id")
        if row["instance_id"] == "amazon_reviews::B05::2019Q1"
    )
    assert zero["uncertainty_targets"]["sku_targets"][0]["realized_demand"] == 0.0


def test_the_product_family_never_reaches_a_model_input(
    rolling_root: Path,
) -> None:
    """Categories come from the 2023 crawl, so they group and never predict."""

    for row in _rows(rolling_root, 13, "test_id"):
        covariates = row["structured_covariates"]
        rendered = json.dumps(covariates)
        assert DRYER not in rendered
        assert WASHER not in rendered
        assert ICE not in rendered
        assert "assortment_group" not in covariates["context"]
        assert "assortment_group" not in covariates["skus"][0]


# ------------------------------------------------------------- the origins


def test_origins_are_consecutive_quarters_declared_before_the_build() -> None:
    """The production run is ten quarters read off the calendar, not the data."""

    module = _materializer_module()
    quarters = module.rolling_origin_quarters("2018Q1", 10)
    first = parse_quarter_label("2018Q1")
    assert quarters == list(range(first, first + 10))
    assert [module.quarter_label(index) for index in quarters][-1] == "2020Q2"
    with pytest.raises(ValueError):
        module.rolling_origin_quarters("2018Q1", 0)


def test_each_origin_tests_one_quarter_and_gets_its_own_history(
    rolling_root: Path,
) -> None:
    """Ten origins are ten decisions, each with a history that ends at it."""

    manifest = _manifest(rolling_root)
    index = manifest["rolling_origins"]["seed_to_origin"]
    assert [row["seed"] for row in index] == [13, 14, 15]
    assert [row["target_quarter"] for row in index] == list(ORIGIN_QUARTERS)
    for row in index:
        seed = int(row["seed"])
        test_quarters = {
            r["optimization_metadata"]["target_quarter"]
            for r in _rows(rolling_root, seed, "test_id")
        }
        assert test_quarters == {row["target_quarter"]}
        anchors = {
            r["optimization_metadata"]["anchor_date"]
            for r in _rows(rolling_root, seed, "test_id")
        }
        assert anchors == {row["anchor_date"]}
        history_ends = [
            r["optimization_metadata"]["target_date"]
            for split in ("train", "val")
            for r in _rows(rolling_root, seed, split)
        ]
        assert history_ends
        assert max(history_ends) <= row["anchor_date"]
        train_quarters = {
            r["optimization_metadata"]["target_quarter"]
            for r in _rows(rolling_root, seed, "train")
        }
        val_quarters = {
            r["optimization_metadata"]["target_quarter"]
            for r in _rows(rolling_root, seed, "val")
        }
        assert max(train_quarters) < min(val_quarters) < row["target_quarter"]


def test_every_test_instance_belongs_to_exactly_one_origin(
    rolling_root: Path,
) -> None:
    """A pooled report must not count one decision twice."""

    seen: dict[str, int] = {}
    for seed in (13, 14, 15):
        for row in _rows(rolling_root, seed, "test_id"):
            assert row["instance_id"] not in seen, row["instance_id"]
            seen[row["instance_id"]] = seed
    assert len(seen) == _manifest(rolling_root)["distinct_test_instances"]
    assert len(set(seen.values())) == 3


def test_a_rolling_origin_writes_no_style_or_regime_split(
    rolling_root: Path,
) -> None:
    """One chronological block makes no style claim and no regime claim."""

    for seed in (13, 14, 15):
        for split in ("test_ood_style", "test_ood_regime"):
            assert _rows(rolling_root, seed, split) == []


# ------------------------------------------------------ censoring and paths


def test_an_origin_past_the_observation_date_is_refused() -> None:
    """A label the corpus has not finished recording is not an origin."""

    module = _materializer_module()
    with pytest.raises(ValueError, match="label_observation_date"):
        module.materialize(
            _config(label_observation_date="2019-07-01"),
            output_dir=Path("unused"),
            seed=13,
            origins=3,
        )


def test_a_target_quarter_that_closes_after_the_cutoff_is_dropped() -> None:
    """The provider censors the window the same way, one level down."""

    provider = _provider(
        label_observation_date="2019-07-01",
        split_windows={"test_id": ["2019Q3", "2019Q3"]},
    )
    with pytest.raises(ValueError, match="label_observation_date"):
        provider.build_all(seed=13)


def test_declared_split_sizes_are_refused_in_the_coupled_mode() -> None:
    """A sampled offer set is not the offer set anybody faces."""

    provider = _provider(
        split_windows={"test_id": ["2019Q1", "2019Q1"]},
        split_sizes={"test_id": 5},
    )
    with pytest.raises(ValueError, match="split_sizes"):
        provider.build_all(seed=13)


def test_the_integrity_validator_rejects_a_group_that_disagrees(
    rolling_root: Path,
) -> None:
    """The audit has to fail on a corrupted group, or it audits nothing."""

    module = _materializer_module()
    provider = _provider(
        split_windows={
            "train": ["2018Q2", "2018Q3"],
            "val": ["2018Q4", "2018Q4"],
            "test_id": ["2019Q1", "2019Q1"],
        },
        label_observation_date="2019-04-01",
    )
    built = provider.build_all(seed=13)
    instances = {split: list(rows) for split, rows in built.items()}
    assert module.validate_rolling_temporal_integrity(instances, "2019Q1")
    instances["test_id"][0].optimization_metadata["cardinality"] = 99
    with pytest.raises(ValueError, match="cardinality|disagrees"):
        module.validate_rolling_temporal_integrity(instances, "2019Q1")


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
    """A manifest other people read must not carry a contributor's layout.

    With ``TEXTPREDOPT_DATA`` pointed at ``tmp_path``, every path the manifests
    record must resolve underneath it and be written as
    ``${TEXTPREDOPT_DATA}/...`` rather than verbatim.
    """

    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    module = _materializer_module()
    manifest = module.materialize(
        _config(), output_dir=tmp_path / "rolling", seed=13, origins=3
    )
    _assert_no_leaked_path(manifest, tmp_root=str(tmp_path))
    assert manifest["output_dir"] == "${TEXTPREDOPT_DATA}/rolling"
    for row in manifest["rolling_origins"]["seed_to_origin"]:
        origin_manifest = json.loads(
            (tmp_path / "rolling" / row["path"] / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        _assert_no_leaked_path(origin_manifest, tmp_root=str(tmp_path))
        assert (
            origin_manifest["output_dir"]
            == f"${{TEXTPREDOPT_DATA}}/rolling/{row['path']}"
        )
        assert origin_manifest["rolling_origin"]["target_quarter"] in ORIGIN_QUARTERS
        assert origin_manifest["assortment_groups"]["cardinality_rule"]
