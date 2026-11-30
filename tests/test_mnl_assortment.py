"""The MNL assortment structure, its exact solver, and its runner path.

The solver claims to be exact, not heuristic, so the first test here is the one
that matters: on every fixture small enough to enumerate, Newton's iteration on
the revenue root must reproduce the best of all feasible subsets. The rest hold
the floors feasible, the regret signed the right way, and the coupled records
aligned with the instances that produced them.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from textpredopt.eval.decision_metrics import event_weighted_mean
from textpredopt.harness.config import load_config
from textpredopt.harness.runner import run_optimization
from textpredopt.harness.schemas import Instance, PredictionRecord, TextDocument
from textpredopt.prediction.selection import (
    coupled_mnl_assortment_decisions,
    decision_event_keys,
)
from textpredopt.structures.assortment_inputs import (
    AssortmentInputMismatch,
    assortment_group_parameters,
    assortment_realized_attractions,
)
from textpredopt.structures.mnl_assortment import (
    MnlAssortmentStructure,
    brute_force_mnl_assortment,
    expected_revenue,
    solve_mnl_assortment,
)

#: Fixture sizes. Twelve candidates is 4096 subsets, which brute force reaches.
SEEDS = 200
SMALLEST = 3
LARGEST = 12


def _fixture(seed: int) -> tuple[list[str], dict[str, Any], dict[str, float]]:
    """Return one random candidate set, its parameters and its weights."""

    generator = np.random.default_rng(seed)
    count = SMALLEST + seed % (LARGEST - SMALLEST + 1)
    products = [f"product_{index:02d}" for index in range(count)]
    parameters: dict[str, Any] = {
        "assets": products,
        "revenues": {
            product: float(generator.uniform(1.0, 40.0)) for product in products
        },
        "prior_attractions": {
            product: float(generator.gamma(2.0, 0.4)) for product in products
        },
        "margin_rate": 0.30,
        "cardinality": 1,
    }
    weights = {product: float(generator.gamma(2.0, 0.4)) for product in products}
    return products, parameters, weights


def test_solver_matches_brute_force_on_every_enumerable_fixture() -> None:
    """The solver must return the best feasible subset, not a good one."""

    worst = 0.0
    compared = 0
    for seed in range(SEEDS):
        products, parameters, weights = _fixture(seed)
        for cardinality in range(1, len(products) + 1):
            candidate = {**parameters, "cardinality": cardinality}
            solved = solve_mnl_assortment(weights, candidate)
            reference = brute_force_mnl_assortment(weights, candidate)
            worst = max(worst, abs(solved.objective_value - reference.objective_value))
            compared += 1
            assert len(solved.assortment) <= cardinality
    assert compared >= 1000
    assert worst <= 1e-12, worst


def test_the_solved_objective_is_the_assortment_it_reports() -> None:
    """The reported objective must be the revenue the returned shelf earns."""

    for seed in range(20):
        products, parameters, weights = _fixture(seed)
        candidate = {**parameters, "cardinality": max(1, len(products) // 3)}
        solution = solve_mnl_assortment(weights, candidate)
        assert solution.objective_value == pytest.approx(
            expected_revenue(solution, weights, candidate)
        )


def test_every_trivial_policy_is_feasible_and_full() -> None:
    """A floor that overfills the shelf would not be a feasible comparison."""

    structure = MnlAssortmentStructure()
    for seed in range(50):
        products, parameters, weights = _fixture(seed)
        cardinality = 1 + seed % len(products)
        candidate = {**parameters, "cardinality": cardinality, "random_seed": seed}
        policies = structure.trivial_policies(candidate)
        assert set(policies) == {"top_k_revenue", "top_k_popularity", "random_k"}
        for name, floor in policies.items():
            assert set(floor.actions) == set(products), name
            assert len(floor.assortment) == cardinality, name
            assert math.isfinite(
                structure.realized_objective(floor, weights, candidate)
            ), name


def test_random_floor_is_reproducible_and_seed_sensitive() -> None:
    """The random floor must be a seeded draw, not an unrecorded one."""

    structure = MnlAssortmentStructure()
    _, parameters, _ = _fixture(7)
    parameters = {**parameters, "cardinality": 3}
    first = structure.trivial_policy(
        {**parameters, "trivial_policy": "random_k", "random_seed": 11}
    )
    again = structure.trivial_policy(
        {**parameters, "trivial_policy": "random_k", "random_seed": 11}
    )
    other = structure.trivial_policy(
        {**parameters, "trivial_policy": "random_k", "random_seed": 12}
    )
    assert first.assortment == again.assortment
    assert first.assortment != other.assortment


def test_regret_against_the_oracle_is_never_negative() -> None:
    """The oracle solves the same problem on the realized weights, so it wins."""

    structure = MnlAssortmentStructure()
    for seed in range(SEEDS):
        products, parameters, realized = _fixture(seed)
        candidate = {**parameters, "cardinality": 1 + seed % len(products)}
        generator = np.random.default_rng(seed + 9_000)
        predicted = {
            product: float(realized[product] * generator.uniform(0.2, 3.0))
            for product in products
        }
        achieved = structure.solve(predicted, candidate)
        oracle = structure.oracle(realized, candidate)
        regret = structure.realized_objective(
            oracle, realized, candidate
        ) - structure.realized_objective(achieved, realized, candidate)
        assert regret >= -1e-12, (seed, regret)


def test_equal_revenues_make_popularity_the_oracle() -> None:
    """With one price, revenue is increasing in attraction and nothing else.

    Every product earns the same contribution, so expected revenue rises with
    the offered attraction mass alone and the optimal shelf is the ``K`` most
    attractive products. A prior that ranks them correctly therefore ties the
    oracle exactly, and the normalized metric is undefined because the anchors
    coincide.
    """

    products = [f"product_{index}" for index in range(5)]
    weights = {product: 0.5 + 0.4 * index for index, product in enumerate(products)}
    parameters: dict[str, Any] = {
        "assets": products,
        "revenues": {product: 20.0 for product in products},
        "prior_attractions": dict(weights),
        "margin_rate": 0.25,
        "cardinality": 2,
    }
    structure = MnlAssortmentStructure()
    oracle = structure.oracle(weights, parameters)
    floor = structure.trivial_policy(
        {**parameters, "trivial_policy": "top_k_popularity"}
    )
    assert oracle.assortment == ("product_3", "product_4")
    assert floor.assortment == oracle.assortment
    oracle_value = structure.realized_objective(oracle, weights, parameters)
    floor_value = structure.realized_objective(floor, weights, parameters)
    assert oracle_value == pytest.approx(floor_value)
    assert (
        structure.normalize_metric(
            achieved_value=floor_value,
            oracle_value=oracle_value,
            trivial_value=floor_value,
        )
        is None
    )


def test_revenue_ranking_alone_is_not_optimal() -> None:
    """The objective is not separable, so the dearest products are not the answer."""

    products = ["dear", "cheap", "popular"]
    parameters: dict[str, Any] = {
        "assets": products,
        "revenues": {"dear": 100.0, "cheap": 40.0, "popular": 38.0},
        "prior_attractions": {"dear": 0.01, "cheap": 2.0, "popular": 3.0},
        "margin_rate": 1.0,
        "cardinality": 2,
    }
    weights = {"dear": 0.01, "cheap": 2.0, "popular": 3.0}
    structure = MnlAssortmentStructure()
    oracle = structure.oracle(weights, parameters)
    floor = structure.trivial_policy({**parameters, "trivial_policy": "top_k_revenue"})
    assert floor.assortment == ("dear", "cheap")
    assert structure.realized_objective(
        oracle, weights, parameters
    ) > structure.realized_objective(floor, weights, parameters)


@pytest.mark.parametrize(
    "override, message",
    [
        ({"cardinality": 0}, "cardinality must be in"),
        ({"cardinality": 99}, "cardinality must be in"),
        ({"cardinality": 1.5}, "whole number"),
        ({"margin_rate": 0.0}, r"margin_rate must be in \(0, 1\]"),
        ({"margin_rate": 1.5}, r"margin_rate must be in \(0, 1\]"),
        ({"revenues": {"product_00": -1.0}}, "revenues must"),
    ],
)
def test_invalid_parameters_are_rejected(
    override: dict[str, Any], message: str
) -> None:
    """Every declared bound is checked at the structure's public boundary."""

    products = ["product_00", "product_01"]
    parameters: dict[str, Any] = {
        "assets": products,
        "revenues": {product: 10.0 for product in products},
        "prior_attractions": {product: 1.0 for product in products},
        "margin_rate": 0.5,
        "cardinality": 1,
    }
    if "revenues" in override:
        override = {"revenues": {product: 10.0 for product in products} | override["revenues"]}
    with pytest.raises(ValueError, match=message):
        solve_mnl_assortment(
            {product: 1.0 for product in products}, {**parameters, **override}
        )


def test_nonpositive_predicted_weights_are_clipped_not_rejected() -> None:
    """A quantile predictor can return zero or less; the shelf still solves."""

    products = ["product_00", "product_01"]
    parameters: dict[str, Any] = {
        "assets": products,
        "revenues": {product: 10.0 for product in products},
        "prior_attractions": {product: 1.0 for product in products},
        "margin_rate": 0.5,
        "cardinality": 1,
    }
    solution = solve_mnl_assortment({"product_00": -3.0, "product_01": 0.0}, parameters)
    assert len(solution.assortment) == 1
    assert solution.objective_value > 0.0


def test_one_extreme_attraction_weight_returns_its_own_revenue_not_infinity() -> None:
    """A single near-certain product must not blow the ratio up to infinity.

    ``r * v / (1 + v)`` computed as separate sums returns ``inf`` once ``v``
    is large enough that ``r * v`` alone overflows float64, even though the
    ratio itself tends to ``r``: as the weight dominates the outside option,
    a captive customer buys the one product on offer almost surely.
    """

    parameters: dict[str, Any] = {
        "assets": ["a"],
        "revenues": {"a": 2.0},
        "prior_attractions": {"a": 1.0},
        "margin_rate": 1.0,
        "cardinality": 1,
    }

    solution = solve_mnl_assortment({"a": 1e308}, parameters)

    assert solution.actions == {"a": 1.0}
    assert math.isfinite(solution.objective_value)
    assert solution.objective_value == pytest.approx(2.0)


def test_two_extreme_attraction_weights_return_the_finite_optimum_not_nan() -> None:
    """Two near-certain products must not divide infinity by infinity.

    Both attraction weights are large enough that ``sum(v_i)`` alone
    overflows float64, so the un-normalized ratio is ``inf / inf`` (``NaN``)
    even though the true expected revenue is well defined. The true optimum
    here offers only the higher-revenue product: once the outside option is
    negligible, a captive customer buys whichever product is on the shelf, so
    offering both dilutes the average revenue per sale from 2 down to 1.5
    instead of raising it.
    """

    parameters: dict[str, Any] = {
        "assets": ["a", "b"],
        "revenues": {"a": 2.0, "b": 1.0},
        "prior_attractions": {"a": 1.0, "b": 1.0},
        "margin_rate": 1.0,
        "cardinality": 2,
    }

    solution = solve_mnl_assortment({"a": 1e308, "b": 1e308}, parameters)

    assert math.isfinite(solution.objective_value)
    assert solution.actions == {"a": 1.0, "b": 0.0}
    assert solution.objective_value == pytest.approx(2.0)
    # Confirm offering both is the same, finite ratio's lower value, not the
    # NaN a naive sum(r_i v_i) / sum(v_i) would divide to.
    both = expected_revenue(["a", "b"], {"a": 1e308, "b": 1e308}, parameters)
    assert math.isfinite(both)
    assert both == pytest.approx(1.5)
    assert solution.objective_value > both


def _instance(
    group: str,
    product: str,
    products: list[str],
    *,
    revenue: float,
    prior: float,
    realized: float,
    cardinality: int = 2,
    margin_rate: float = 0.30,
) -> Instance:
    """Return one candidate product's row of a coupled assortment group."""

    return Instance(
        instance_id=f"{group}::{product}",
        split="test_id",
        text_docs=[
            TextDocument(doc_id=f"doc-{group}-{product}", text="review", doc_type="review")
        ],
        structured_covariates={
            "context": {"split_semantic": "test_id"},
            "skus": [{"sku_id": product, "prior_attraction": prior}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": product,
                    "realized_demand": realized,
                    "oracle_quantiles": {
                        "q10": realized,
                        "q50": realized,
                        "q90": realized,
                    },
                }
            ]
        },
        optimization_metadata={
            "optimizer_type": "mnl_assortment",
            "coupling_key": group,
            "assets": list(products),
            "cardinality": cardinality,
            "margin_rate": margin_rate,
            "revenue": revenue,
            "prior_attraction": prior,
        },
    )


def _two_groups() -> list[Instance]:
    """Return two decision events of different sizes, rows interleaved."""

    wide = ["w0", "w1", "w2", "w3"]
    narrow = ["n0", "n1"]
    instances = [
        _instance("wide", product, wide, revenue=30.0 - 5.0 * index,
                  prior=0.4 + 0.2 * index, realized=0.3 + 0.3 * index)
        for index, product in enumerate(wide)
    ]
    instances += [
        _instance("narrow", product, narrow, revenue=12.0 + 6.0 * index,
                  prior=1.0 - 0.3 * index, realized=0.9 - 0.4 * index)
        for index, product in enumerate(narrow)
    ]
    return [instances[4], instances[0], instances[5], instances[1], instances[2], instances[3]]


def _predictions(instances: list[Instance]) -> dict[str, list[PredictionRecord]]:
    """Return one deliberately imperfect q50 forecast per instance."""

    prediction_map: dict[str, list[PredictionRecord]] = {}
    for index, instance in enumerate(instances):
        target = instance.uncertainty_targets["sku_targets"][0]
        prediction_map[instance.instance_id] = [
            PredictionRecord(
                instance_id=instance.instance_id,
                sku_id=str(target["sku_id"]),
                predictor_id="fixture",
                quantiles={
                    "q10": 0.0,
                    "q50": float(target["realized_demand"]) * (1.5 if index % 2 else 0.5),
                    "q90": 2.0,
                },
                split="test_id",
                seed=1,
            )
        ]
    return prediction_map


def test_coupled_records_align_with_instances_and_repeat_the_group_result() -> None:
    """One solve per event, one record per row, in the split's own order."""

    instances = _two_groups()
    records = coupled_mnl_assortment_decisions(
        instances,
        _predictions(instances),
        {"optimizer": "mnl_assortment", "optimizer_id": "fixture"},
        coupling_key="coupling_key",
    )
    assert [record.instance_id for record in records] == [
        instance.instance_id for instance in instances
    ]
    by_group: dict[str, list[Any]] = {}
    for instance, record in zip(instances, records):
        key = str(instance.optimization_metadata["coupling_key"])
        by_group.setdefault(key, []).append(record)
    assert set(by_group) == {"wide", "narrow"}
    for group, group_records in by_group.items():
        first = group_records[0]
        for record in group_records[1:]:
            assert record.orders_by_sku == first.orders_by_sku, group
            assert record.objective_value == first.objective_value, group
            assert record.realized_profit == first.realized_profit, group
            assert record.regret == first.regret, group
        assert sum(first.orders_by_sku.values()) <= 2.0
        assert first.regret >= -1e-12


def test_summaries_weight_by_decision_event_not_by_row() -> None:
    """A four-product shelf must not outvote a two-product one four to two."""

    instances = _two_groups()
    config = {"optimizer": "mnl_assortment", "optimizer_id": "fixture"}
    records = coupled_mnl_assortment_decisions(
        instances, _predictions(instances), config, coupling_key="coupling_key"
    )
    keys = decision_event_keys(instances, config)
    assert keys == [
        str(instance.optimization_metadata["coupling_key"]) for instance in instances
    ]
    regrets = [record.regret for record in records]
    by_group = {key: regret for key, regret in zip(keys, regrets)}
    assert len(by_group) == 2
    assert event_weighted_mean(regrets, keys) == pytest.approx(
        float(np.mean(list(by_group.values())))
    )
    assert event_weighted_mean(regrets, keys) != pytest.approx(
        event_weighted_mean(regrets, None)
    )


def test_group_assembler_reads_the_declared_event() -> None:
    """The parameters the runner solves are the ones the instances declare."""

    instances = [
        instance
        for instance in _two_groups()
        if instance.optimization_metadata["coupling_key"] == "narrow"
    ]
    parameters = assortment_group_parameters(instances)
    assert parameters["assets"] == ["n0", "n1"]
    assert parameters["cardinality"] == 2.0
    assert parameters["margin_rate"] == pytest.approx(0.30)
    assert set(parameters["revenues"]) == {"n0", "n1"}
    assert assortment_realized_attractions(instances) == {"n0": 0.9, "n1": 0.5}


def test_group_assembler_rejects_disagreeing_rows() -> None:
    """Two rows that describe different shelves are not one decision event."""

    instances = [
        instance
        for instance in _two_groups()
        if instance.optimization_metadata["coupling_key"] == "narrow"
    ]
    instances[1].optimization_metadata["cardinality"] = 1
    with pytest.raises(AssortmentInputMismatch, match="cardinality"):
        assortment_group_parameters(instances)


def test_group_assembler_rejects_an_incomplete_group() -> None:
    """A group missing a declared candidate would solve a different problem."""

    instances = [
        instance
        for instance in _two_groups()
        if instance.optimization_metadata["coupling_key"] == "narrow"
    ]
    with pytest.raises(ValueError, match="exactly one instance per candidate"):
        assortment_group_parameters(instances[:1])


def test_optimizer_config_may_not_restate_instance_owned_fields() -> None:
    """Shelf size belongs to the data; a config that overrides it is rejected."""

    instances = [
        instance
        for instance in _two_groups()
        if instance.optimization_metadata["coupling_key"] == "narrow"
    ]
    with pytest.raises(ValueError, match="instance-owned"):
        assortment_group_parameters(instances, {"cardinality": 1})


def test_the_shipped_optimizer_config_runs_end_to_end_through_the_runner(
    tmp_path: Path,
) -> None:
    """``optimizer: mnl_assortment`` dispatches, writes artifacts and summarises.

    The optimizer config is the one the repository ships, not a fixture, so a
    config that names the wrong optimizer or restates an instance-owned field
    fails here rather than in a cell that adopts it.
    """

    instances = _two_groups()
    predictions = [
        record
        for instance in instances
        for record in _predictions(instances)[instance.instance_id]
    ]
    optimizer_config = load_config(
        Path(__file__).resolve().parents[1]
        / "configs"
        / "optimizer"
        / "mnl_assortment.yaml"
    )
    assert optimizer_config["optimizer"] == "mnl_assortment"
    bundle = {
        "experiment": {
            "artifact_dir": str(tmp_path / "artifacts"),
            "evaluation_splits": ["test_id"],
            "seed": 13,
        },
        "dataset": {"dataset_id": "assortment_fixture"},
        "extractor": {"extractor_id": "structured_only"},
        "predictor": {"predictor_id": "fixture"},
        "optimizer": optimizer_config,
    }
    decisions = run_optimization(
        bundle,
        {"test_id": instances},
        {"test_id": predictions},
        {"test_id": []},
    )
    records = decisions["test_id"]
    assert [record.instance_id for record in records] == [
        instance.instance_id for instance in instances
    ]
    assert all(record.optimizer_id == "mnl_assortment" for record in records)

    summaries = sorted((tmp_path / "artifacts" / "summaries").glob("*.json"))
    assert len(summaries) == 1
    payload = json.loads(summaries[0].read_text(encoding="utf-8"))
    keys = decision_event_keys(instances, optimizer_config)
    assert payload["decision"]["average_regret"] == pytest.approx(
        event_weighted_mean([record.regret for record in records], keys)
    )
    written = sorted((tmp_path / "artifacts" / "decisions").glob("*.jsonl"))
    assert len(written) == 1
    assert len(written[0].read_text(encoding="utf-8").splitlines()) == len(records)
