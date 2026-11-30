"""Offline checks that the StockNet knapsack spends one budget per trading day."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import pytest

from textpredopt.adapters.stocknet_preprocess import centered_return, make_portfolio_costs
from textpredopt.harness.config import load_config
from textpredopt.harness.runner import build_provider
from textpredopt.harness.schemas import Instance, PredictionRecord, TextDocument
from textpredopt.prediction.selection import coupled_knapsack_decisions
from textpredopt.structures.scenarios import coupled_instance_groups

TINY_CONFIG = Path("configs/dataset/stocknet_portfolio_tiny.yaml")
OPTIMIZER_CONFIG = Path("configs/optimizer/stocknet_budget_knapsack.yaml")


def _instance(ticker: str, day: str, realized: float) -> Instance:
    """Return a minimal instance carrying one asset on one trading day."""

    costs = make_portfolio_costs(position_size=1000.0, transaction_cost_rate=0.001)
    outcome = centered_return(realized)
    return Instance(
        instance_id=f"stocknet::{ticker}::{day}",
        split="test_id",
        text_docs=[
            TextDocument(doc_id=f"tweet-{ticker}-{day}", doc_type="tweet", text="post")
        ],
        structured_covariates={
            "context": {"task_type": "stocknet_portfolio"},
            "skus": [{"sku_id": ticker}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": ticker,
                    "realized_demand": outcome,
                    "realized_risk_event": outcome,
                    "realized_return": realized,
                    "oracle_quantiles": {"q10": outcome, "q50": outcome, "q90": outcome},
                }
            ]
        },
        optimization_metadata={
            "optimizer_type": "budget_knapsack",
            "coupling_key": day,
            "sku_params": [{"sku_id": ticker, **costs}],
        },
    )


def _prediction(instance: Instance, predicted: float) -> PredictionRecord:
    ticker = instance.structured_covariates["skus"][0]["sku_id"]
    value = centered_return(predicted)
    return PredictionRecord(
        instance_id=instance.instance_id,
        sku_id=ticker,
        predictor_id="fixture",
        quantiles={"q10": value, "q50": value, "q90": value},
        split=instance.split,
        seed=13,
    )


def _decide(instances, predicted, *, coupling_key, budget_fraction=0.25):
    prediction_map = defaultdict(list)
    for instance in instances:
        prediction_map[instance.instance_id].append(
            _prediction(instance, predicted[instance.instance_id])
        )
    return coupled_knapsack_decisions(
        instances,
        dict(prediction_map),
        {
            "optimizer_id": "fixture",
            "budget_fraction": budget_fraction,
            "cost_precision": 1000,
        },
        coupling_key=coupling_key,
    )


def _two_days() -> list[Instance]:
    """Four assets on a flat day, four on a day where everything rallied."""

    flat = [_instance(f"F{index}", "2015-10-01", -0.01 + 0.002 * index) for index in range(4)]
    rally = [_instance(f"R{index}", "2015-10-02", 0.02 + 0.002 * index) for index in range(4)]
    return flat + rally


# ---------------------------------------------------------------- grouping


def test_the_registered_optimizer_couples_on_the_trading_day() -> None:
    """The shipped default pools a split; this cell names the day instead."""

    assert load_config(OPTIMIZER_CONFIG)["coupling_key"] == "coupling_key"


def test_groups_follow_the_declared_key_and_preserve_order() -> None:
    instances = _two_days()
    groups = coupled_instance_groups(instances, "coupling_key")
    assert [len(group) for group in groups] == [4, 4]
    assert coupled_instance_groups(instances, None) == [instances]


def test_pooling_a_split_that_repeats_an_item_id_raises_the_documented_error() -> None:
    """Pooling two dates with the same ticker must raise a duplicate-item error."""

    instances = [
        _instance("AAA", "2015-10-01", 0.01),
        _instance("AAA", "2015-10-02", -0.01),
    ]
    predicted = {instance.instance_id: 0.0 for instance in instances}
    with pytest.raises(ValueError, match="Duplicate item in coupled group: AAA"):
        _decide(instances, predicted, coupling_key=None)


def test_a_missing_coupling_key_is_refused_rather_than_pooled() -> None:
    instance = _instance("AAA", "2015-10-01", 0.01)
    instance.optimization_metadata.pop("coupling_key")
    with pytest.raises(ValueError, match="coupling_key"):
        coupled_instance_groups([instance], "coupling_key")


# ------------------------------------------------------------- the budget


def test_each_day_spends_its_own_budget_but_only_when_it_is_worth_it() -> None:
    """A quarter of four candidates is at most one position, per day.

    Every flat-day return is well below the transaction cost rate, so the
    best of the four still loses money after fees; the budget-feasible
    knapsack leaves that day's capital uninvested rather than buying its
    least-bad losing candidate. Every rally-day return clears the fee, so its
    best candidate is bought.
    """

    instances = _two_days()
    predicted = {
        instance.instance_id: instance.uncertainty_targets["sku_targets"][0][
            "realized_return"
        ]
        for instance in instances
    }
    decisions = _decide(instances, predicted, coupling_key="coupling_key")
    held_by_day: Counter[str] = Counter()
    for instance, decision in zip(instances, decisions):
        if sum(decision.orders_by_sku.values()) > 0.5:
            held_by_day[instance.optimization_metadata["coupling_key"]] += 1
    assert dict(held_by_day) == {"2015-10-02": 1}


def test_pooling_the_split_lets_hindsight_move_capital_between_days() -> None:
    """Which is exactly the reading a daily capital budget must not allow."""

    instances = _two_days()
    predicted = {
        instance.instance_id: instance.uncertainty_targets["sku_targets"][0][
            "realized_return"
        ]
        for instance in instances
    }
    pooled = _decide(instances, predicted, coupling_key=None)
    days = [
        instance.optimization_metadata["coupling_key"]
        for instance, decision in zip(instances, pooled)
        if sum(decision.orders_by_sku.values()) > 0.5
    ]
    # Two positions for eight candidates, and the pooled solve puts both on the
    # rally day because nothing stops it.
    assert days == ["2015-10-02", "2015-10-02"]


def test_regret_is_the_money_the_days_own_best_book_would_have_made() -> None:
    """The oracle is the budget-feasible book chosen with hindsight."""

    instances = [
        _instance("WIN", "2015-10-01", 0.03),
        _instance("LOSE", "2015-10-01", -0.02),
        _instance("FLAT", "2015-10-01", 0.0),
        _instance("MID", "2015-10-01", 0.01),
    ]
    # The predictor ranks the loser first, so it buys the wrong name.
    predicted = {
        "stocknet::WIN::2015-10-01": -0.01,
        "stocknet::LOSE::2015-10-01": 0.05,
        "stocknet::FLAT::2015-10-01": -0.02,
        "stocknet::MID::2015-10-01": -0.03,
    }
    decisions = _decide(instances, predicted, coupling_key="coupling_key")
    by_id = {decision.instance_id: decision for decision in decisions}
    assert by_id["stocknet::LOSE::2015-10-01"].orders_by_sku == {"LOSE": 1.0}
    # Holding the loser costs 1000 * (-0.02 - 0.001); the oracle holds WIN for
    # 1000 * (0.03 - 0.001). The gap lands on the instance that was bought.
    assert by_id["stocknet::LOSE::2015-10-01"].realized_profit == pytest.approx(-21.0)
    assert by_id["stocknet::LOSE::2015-10-01"].regret == pytest.approx(21.0)
    assert by_id["stocknet::WIN::2015-10-01"].regret == pytest.approx(29.0)
    assert sum(decision.regret for decision in decisions) == pytest.approx(50.0)


def test_the_real_cell_holds_a_quarter_of_each_days_candidates() -> None:
    """End to end on the fixture corpus, with the registered budget fraction."""

    provider = build_provider(load_config(TINY_CONFIG))
    instances = provider.build_all(seed=13)["test_id"]
    predicted = {
        instance.instance_id: instance.uncertainty_targets["sku_targets"][0][
            "realized_return"
        ]
        for instance in instances
    }
    decisions = _decide(instances, predicted, coupling_key="coupling_key")
    candidates_by_day: Counter[str] = Counter()
    held_by_day: Counter[str] = Counter()
    for instance, decision in zip(instances, decisions):
        day = instance.optimization_metadata["coupling_key"]
        candidates_by_day[day] += 1
        if sum(decision.orders_by_sku.values()) > 0.5:
            held_by_day[day] += 1
    assert candidates_by_day
    for day, candidates in candidates_by_day.items():
        assert held_by_day[day] == int(candidates * 0.25)
