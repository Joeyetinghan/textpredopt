"""Subgroup membership rules, and the leakage they are built to avoid."""

from __future__ import annotations

import pytest

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.harness.subgroups import (
    SubgroupSpec,
    counts,
    instance_values,
    masked_by_seed,
    membership,
    parse_subgroups,
    train_threshold,
)

SPEC = SubgroupSpec(
    name="high_volatility",
    covariate="realized_volatility_20",
    rule="at_or_above_train_quantile",
    quantile=0.5,
)


#: Subgroups are covariate-defined, so the document only has to exist.
DOC = TextDocument(doc_id="d0", text="a post", doc_type="tweet")


def _instance(instance_id: str, *volatilities: float) -> Instance:
    return Instance(
        instance_id=instance_id,
        split="test_id",
        text_docs=[DOC],
        structured_covariates={
            "skus": [
                {"sku_id": f"s{index}", "realized_volatility_20": value}
                for index, value in enumerate(volatilities)
            ],
            "context": {},
        },
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )


def test_threshold_comes_from_training_instances_only() -> None:
    """An evaluation instance never helps decide which subgroup it lands in."""

    train = [_instance(f"t{i}", value) for i, value in enumerate([1.0, 2.0, 3.0, 4.0])]
    threshold = train_threshold(train, SPEC)
    assert threshold == pytest.approx(2.5)

    # An evaluation split whose values are all enormous does not move the
    # threshold; it simply lands entirely inside the subgroup.
    evaluation = [_instance(f"e{i}", value) for i, value in enumerate([50.0, 60.0])]
    assert train_threshold(train, SPEC) == pytest.approx(threshold)
    assert membership(evaluation, SPEC, threshold) == [True, True]


def test_membership_splits_at_the_threshold_and_the_complement_rule_inverts() -> None:
    threshold = 2.5
    evaluation = [_instance(f"e{i}", v) for i, v in enumerate([1.0, 2.5, 4.0])]
    assert membership(evaluation, SPEC, threshold) == [False, True, True]

    below = SubgroupSpec("calm", SPEC.covariate, "below_train_quantile", SPEC.quantile)
    assert membership(evaluation, below, threshold) == [True, False, False]


def test_a_multi_sku_instance_aggregates_across_its_skus() -> None:
    instance = _instance("multi", 1.0, 3.0)
    assert instance_values([instance], SPEC) == [pytest.approx(2.0)]
    maximum = SubgroupSpec("peak", SPEC.covariate, SPEC.rule, SPEC.quantile, "max")
    assert instance_values([instance], maximum) == [pytest.approx(3.0)]


def test_a_missing_covariate_raises_rather_than_emptying_the_subgroup() -> None:
    """A subgroup that quietly empties would report a contrast over no data."""

    instance = Instance(
        instance_id="no_covariate",
        split="test_id",
        text_docs=[DOC],
        structured_covariates={"skus": [{"sku_id": "s0"}], "context": {}},
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )
    with pytest.raises(ValueError, match="realized_volatility_20"):
        instance_values([instance], SPEC)


def test_masking_keeps_arms_aligned_and_rejects_a_mismatched_mask() -> None:
    values = [[1.0, 2.0, 3.0], [4.0, 5.0]]
    masks = [[True, False, True], [False, True]]
    assert masked_by_seed(values, masks) == [[1.0, 3.0], [5.0]]
    assert counts(masks) == {"instances": 3, "instances_available": 5}

    with pytest.raises(ValueError, match="align"):
        masked_by_seed(values, [[True, False], [False, True]])


@pytest.mark.parametrize(
    "entry, message",
    [
        ({"covariate": "x"}, "name and a covariate"),
        ({"name": "a", "covariate": "x", "rule": "whatever"}, "Unsupported subgroup rule"),
        ({"name": "a", "covariate": "x", "aggregate": "median"}, "Unsupported subgroup aggregate"),
        ({"name": "a", "covariate": "x", "quantile": 0.0}, "strictly between 0 and 1"),
        ({"name": "a", "covariate": "x", "quantile": 1.0}, "strictly between 0 and 1"),
    ],
)
def test_a_malformed_declaration_is_refused(entry: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_subgroups({"subgroups": [entry]})


def test_duplicate_subgroup_names_are_refused() -> None:
    entry = {"name": "a", "covariate": "x"}
    with pytest.raises(ValueError, match="Duplicate subgroup name"):
        parse_subgroups({"subgroups": [entry, dict(entry)]})


def test_no_declaration_means_no_subgroups() -> None:
    assert parse_subgroups({}) == []
