"""Structure-specific conformance checks for continuous portfolios."""

from __future__ import annotations

import numpy as np
import pytest

from textpredopt.benchmark.schemas import DecisionRecord
from textpredopt.conformance.cell import ConformanceCell
from textpredopt.conformance.checks import (
    _decision_evidence,
    _floor_evidence,
    _oracle_ceiling_evidence,
    _portfolio_group_inputs,
    check_evaluation_mass,
    check_oracle_ceiling,
    check_split_integrity,
)
from textpredopt.conformance.model import CheckStatus
from textpredopt.eval.decision_metrics import evaluate_decisions, event_weighted_mean
from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.prediction.selection import (
    _portfolio_group_parameters,
    decision_event_keys,
)
from textpredopt.structures.mean_variance_portfolio import (
    MeanVariancePortfolioSolution,
    MeanVariancePortfolioStructure,
    portfolio_objective,
)
from textpredopt.structures.portfolio_inputs import (
    PortfolioInputMismatch,
    portfolio_group_parameters,
)


def _asset_instance(day: int, asset: str, realized: float) -> Instance:
    assets = ["A", "B"]
    covariance = [[0.02, 0.0], [0.0, 0.02]]
    index = assets.index(asset)
    return Instance(
        instance_id=f"portfolio::{day}::{asset}",
        split="test_id",
        text_docs=[TextDocument(doc_id=f"doc-{day}-{asset}", doc_type="tweet", text=asset)],
        structured_covariates={
            "context": {"split_semantic": "test_future"},
            "skus": [{"sku_id": asset}],
        },
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": asset,
                    "realized_demand": realized,
                    "oracle_quantiles": {
                        "q10": realized,
                        "q50": realized,
                        "q90": realized,
                    },
                }
            ]
        },
        semantic_targets_optional=None,
        optimization_metadata={
            "coupling_key": f"2020-01-{day:02d}",
            "anchor_date": f"2020-01-{day - 1:02d}",
            "target_date": f"2020-01-{day:02d}",
            "covariance_assets": assets,
            "covariance_row": covariance[index],
            "covariance_observations": 20,
            "covariance_end_date": "2019-12-31",
            "risk_aversion": 0.1,
            "position_limit": 0.8,
            "turnover_cost": 0.0,
            "previous_weight": 0.5,
            "sku_params": [{"sku_id": asset}],
        },
    )


def _cell() -> ConformanceCell:
    instances = [
        _asset_instance(3, "A", 0.10),
        _asset_instance(3, "B", 0.00),
        _asset_instance(4, "A", 0.00),
        _asset_instance(4, "B", 0.10),
    ]
    datasheet = {
        "temporal": True,
        "evaluation_mass": {
            "kind": "rolling_origins",
            "minimum_decision_events_per_origin": 2,
            "decision_event_key": "optimization_metadata.coupling_key",
        },
        "non_degenerate_decision": {
            "evaluation_seeds": [13],
            "split": "test_id",
            "oracle_scenario_count": None,
            "trivial_policies": ["equal_weight", "minimum_variance"],
        },
        "evaluation": {
            "evaluated_arm": "real_text",
            "split": "test_id",
            "trivial_policies": ["equal_weight"],
            "source_baselines": [],
        },
        "split_integrity": {
            "ordered_splits": ["train", "test_id"],
            "anchor_date_feature": "optimization_metadata.anchor_date",
        },
        "oracle_ceiling": {
            "evaluation_seeds": [13],
            "split": "test_id",
            "feasibility_tolerance": 1e-7,
            "objective_tolerance": 1e-7,
            "negative_regret_diagnostic_arms": [],
        },
    }
    report = {
        "seeds": list(range(13, 23)),
        "results": {
            "real_text": {
                "test_id": {
                    "per_instance_regret": [[0.01] * 4 for _ in range(10)],
                }
            }
        },
    }
    return ConformanceCell(
        name="portfolio",
        structure="mean_variance_portfolio",
        adapter="in_memory",
        datasheet=datasheet,
        instances_by_split={"train": [_asset_instance(2, "A", 0.0)], "test_id": instances},
        multiseed_report=report,  # type: ignore[arg-type]
    )


def test_portfolio_evaluation_mass_counts_coupled_decisions_not_asset_rows() -> None:
    result = check_evaluation_mass(_cell())

    assert result.status is CheckStatus.PASS
    assert result.value["count"] == 10
    assert result.value["minimum_decision_events"] == 2


def test_portfolio_conformance_rebuilds_oracles_floors_and_exact_objective() -> None:
    cell = _cell()

    decision = _decision_evidence(cell)
    floors = _floor_evidence(cell)
    ceiling = _oracle_ceiling_evidence(cell)

    assert len(decision["oracle_actions"]) == 2
    assert len({tuple(action) for action in decision["oracle_actions"]}) == 2
    assert all(
        advantage > 0.0
        for advantage in floors["paired_advantages"]["trivial:equal_weight"][0]
    )
    assert ceiling["decision_events"] == 2
    assert ceiling["maximum_feasibility_violation"] <= 1e-7
    assert ceiling["maximum_objective_recomputation_error"] <= 1e-7


def test_b8_fails_on_shortfall_for_a_feasible_but_suboptimal_portfolio_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A feasible oracle that ignores the realized return is caught by the
    shortfall term.

    The declared oracle here always returns the equal-weight portfolio,
    regardless of which asset actually realized the higher return -- feasible,
    and it ties every trivial floor exactly, because this fixture's symmetric
    covariance and previous weights make ``equal_weight``, ``minimum_variance``
    and ``previous_portfolio`` coincide at 50/50. It is not, however, the
    argmax of the realized objective: each day names one asset with a 0.10
    realized return and one with 0.00, so the true oracle concentrates on the
    higher-return asset up to the position limit. Feasibility, objective
    recomputation, and floor dominance all pass unchanged; only the
    independent re-solve certificate catches that a better allocation exists.
    """

    cell = _cell()

    def _equal_weight_oracle(
        self: MeanVariancePortfolioStructure,
        oracle_summaries: dict[str, float],
        instance_parameters: dict,
    ) -> MeanVariancePortfolioSolution:
        equal_weight = self.trivial_policy(
            {**dict(instance_parameters), "trivial_policy": "equal_weight"}
        )
        value = portfolio_objective(
            equal_weight.weights, oracle_summaries, instance_parameters
        )
        return MeanVariancePortfolioSolution(
            weights=equal_weight.weights, objective_value=value
        )

    monkeypatch.setattr(
        MeanVariancePortfolioStructure, "oracle", _equal_weight_oracle
    )

    result = check_oracle_ceiling(cell)

    assert result.status is CheckStatus.FAIL
    assert result.value["maximum_feasibility_violation"] == pytest.approx(0.0)
    assert result.value["maximum_objective_recomputation_error"] == pytest.approx(0.0)
    assert result.value["minimum_oracle_advantage_over_trivial"] == pytest.approx(
        0.0, abs=1e-9
    )
    # Both days let the true oracle push the higher-return asset to the 0.8
    # position limit instead of staying at 0.5/0.5; the closed-form gap is
    # 0.10*0.8 - 0.1*0.02*(0.8**2+0.2**2) minus the 50/50 value
    # 0.10*0.5 - 0.1*0.02*(0.5**2+0.5**2), which is 0.02964.
    assert result.value["maximum_attainable_realized_shortfall"] == pytest.approx(
        0.02964, abs=1e-6
    )
    assert (
        result.value["certificate_diagnostics"]["portfolio_certificate_method"]
        == "independent_convex_resolve"
    )


def test_b8_catches_the_zero_risk_zero_covariance_reproduction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The exact reproduction that motivated this fix.

    Two assets, zero covariance, zero risk aversion, and zero turnover cost.
    Asset A realizes 1.0 and asset B realizes 0.0. The true optimum puts all
    weight on A and scores 1.0. A planted equal-weight oracle scores 0.5 --
    exactly what every trivial floor also scores here, since with zero
    covariance the ``minimum_variance`` floor's objective is flat and its
    solver returns the same 50/50 point, and ``previous_portfolio`` starts at
    50/50 too. The planted oracle is feasible, its objective recomputes
    exactly, and it ties every floor, so before this fix B8 passed a plan
    that left half of the attainable objective on the table.
    """

    assets = ["A", "B"]

    def instance(day: int, asset: str, realized: float) -> Instance:
        index = assets.index(asset)
        covariance = [[0.0, 0.0], [0.0, 0.0]]
        return Instance(
            instance_id=f"repro::{day}::{asset}",
            split="test_id",
            text_docs=[TextDocument(doc_id=f"doc-{day}-{asset}", doc_type="tweet", text=asset)],
            structured_covariates={
                "context": {"split_semantic": "test_future"},
                "skus": [{"sku_id": asset}],
            },
            uncertainty_targets={
                "sku_targets": [
                    {
                        "sku_id": asset,
                        "realized_demand": realized,
                        "oracle_quantiles": {"q10": realized, "q50": realized, "q90": realized},
                    }
                ]
            },
            semantic_targets_optional=None,
            optimization_metadata={
                "coupling_key": f"2020-02-{day:02d}",
                "anchor_date": f"2020-02-{day - 1:02d}",
                "target_date": f"2020-02-{day:02d}",
                "covariance_assets": assets,
                "covariance_row": covariance[index],
                "covariance_observations": 20,
                "covariance_end_date": "2020-01-31",
                "risk_aversion": 0.0,
                "position_limit": 1.0,
                "turnover_cost": 0.0,
                "previous_weight": 0.5,
                "sku_params": [{"sku_id": asset}],
            },
        )

    instances = [instance(3, "A", 1.0), instance(3, "B", 0.0)]
    datasheet = {
        "temporal": True,
        "evaluation_mass": {
            "kind": "rolling_origins",
            "minimum_decision_events_per_origin": 1,
            "decision_event_key": "optimization_metadata.coupling_key",
        },
        "oracle_ceiling": {
            "evaluation_seeds": [13],
            "split": "test_id",
            "feasibility_tolerance": 1e-7,
            "objective_tolerance": 1e-7,
            "negative_regret_diagnostic_arms": [],
        },
    }
    cell = ConformanceCell(
        name="zero_risk_reproduction",
        structure="mean_variance_portfolio",
        adapter="in_memory",
        datasheet=datasheet,
        instances_by_split={"test_id": instances},
    )
    true_oracle = check_oracle_ceiling(cell)
    assert true_oracle.status is CheckStatus.PASS
    assert true_oracle.value["maximum_attainable_realized_shortfall"] == pytest.approx(
        0.0, abs=1e-9
    )

    def _equal_weight_oracle(
        self: MeanVariancePortfolioStructure,
        oracle_summaries: dict[str, float],
        instance_parameters: dict,
    ) -> MeanVariancePortfolioSolution:
        equal_weight = {asset: 0.5 for asset in assets}
        value = portfolio_objective(equal_weight, oracle_summaries, instance_parameters)
        return MeanVariancePortfolioSolution(weights=equal_weight, objective_value=value)

    monkeypatch.setattr(MeanVariancePortfolioStructure, "oracle", _equal_weight_oracle)
    result = check_oracle_ceiling(cell)

    assert result.status is CheckStatus.FAIL
    assert result.value["maximum_feasibility_violation"] == pytest.approx(0.0)
    assert result.value["maximum_objective_recomputation_error"] == pytest.approx(0.0)
    assert result.value["minimum_oracle_advantage_over_trivial"] == pytest.approx(0.0)
    assert result.value["maximum_attainable_realized_shortfall"] == pytest.approx(0.5)


def test_portfolio_split_integrity_rejects_covariance_after_anchor() -> None:
    cell = _cell()
    # Supply a valid earlier training block for the generic temporal ordering.
    cell.instances_by_split["train"] = [
        _asset_instance(2, "A", 0.0),
        _asset_instance(2, "B", 0.0),
    ]
    assert check_split_integrity(cell).status is CheckStatus.PASS

    cell.instances_by_split["test_id"][0].optimization_metadata[
        "covariance_end_date"
    ] = "2020-01-03"
    result = check_split_integrity(cell)

    assert result.status is CheckStatus.FAIL
    assert result.value["portfolio_history_violations"]


def test_portfolio_split_integrity_requires_strictly_pre_anchor_covariance() -> None:
    cell = _cell()
    cell.instances_by_split["train"] = [
        _asset_instance(2, "A", 0.0),
        _asset_instance(2, "B", 0.0),
    ]
    cell.instances_by_split["test_id"][0].optimization_metadata[
        "covariance_end_date"
    ] = "2020-01-02"

    result = check_split_integrity(cell)

    assert result.status is CheckStatus.FAIL
    assert "strictly before" in result.value["portfolio_history_violations"][0][
        "reason"
    ]


def _portfolio_group(
    *,
    matrix: list[list[float]] | None = None,
    previous_weights: dict[str, float] | None = None,
) -> list[Instance]:
    """Return one two-asset portfolio day, optionally with a second reading."""

    group = [_asset_instance(3, "A", 0.10), _asset_instance(3, "B", 0.00)]
    for instance in group:
        if matrix is not None:
            instance.optimization_metadata["covariance"] = matrix
        if previous_weights is not None:
            instance.optimization_metadata["previous_weights"] = previous_weights
    return group


def test_agreeing_portfolio_representations_build_one_parameter_set() -> None:
    """The matrix and the rows describe the same day, so both paths agree."""

    group = _portfolio_group(
        matrix=[[0.02, 0.0], [0.0, 0.02]], previous_weights={"A": 0.5, "B": 0.5}
    )

    canonical = portfolio_group_parameters(group)
    runner = _portfolio_group_parameters(group, {"solver": "CLARABEL"})
    _, evaluator = _portfolio_group_inputs(group)

    assert canonical["assets"] == ["A", "B"]
    assert np.allclose(canonical["covariance"], [[0.02, 0.0], [0.0, 0.02]])
    assert canonical["previous_weights"] == {"A": 0.5, "B": 0.5}
    assert np.allclose(runner["covariance"], canonical["covariance"])
    assert np.allclose(evaluator["covariance"], canonical["covariance"])
    assert evaluator["previous_weights"] == runner["previous_weights"]


def test_a_stored_matrix_that_contradicts_its_rows_is_rejected_by_both_paths() -> None:
    """The runner read the matrix and the gate read the rows; now neither does."""

    group = _portfolio_group(matrix=[[0.02, 0.0], [0.0, 0.09]])

    with pytest.raises(PortfolioInputMismatch, match="covariance"):
        portfolio_group_parameters(group)
    with pytest.raises(PortfolioInputMismatch, match="covariance"):
        _portfolio_group_parameters(group, {})
    with pytest.raises(PortfolioInputMismatch, match="covariance"):
        _portfolio_group_inputs(group)


def test_a_previous_weight_map_that_contradicts_its_scalars_is_rejected() -> None:
    """The same rule covers the second representation the runner preferred."""

    group = _portfolio_group(previous_weights={"A": 0.9, "B": 0.1})

    with pytest.raises(PortfolioInputMismatch, match="previous_weights"):
        portfolio_group_parameters(group)
    with pytest.raises(PortfolioInputMismatch, match="previous_weights"):
        _portfolio_group_inputs(group)


def test_an_optimizer_scalar_that_contradicts_the_stored_one_is_rejected() -> None:
    """A configured risk aversion the data disagrees with is not resolved silently."""

    group = _portfolio_group()

    with pytest.raises(PortfolioInputMismatch, match="risk_aversion"):
        _portfolio_group_parameters(group, {"risk_aversion": 7.5})


def _two_origin_cell(second_covariance_end: str) -> ConformanceCell:
    """Return a cell whose two declared origins are separate realizations."""

    cell = _cell()
    cell.datasheet["non_degenerate_decision"]["evaluation_seeds"] = [13, 14]
    cell.datasheet["oracle_ceiling"]["evaluation_seeds"] = [13, 14]
    first = {
        "train": [_asset_instance(2, "A", 0.0), _asset_instance(2, "B", 0.0)],
        "test_id": [_asset_instance(3, "A", 0.10), _asset_instance(3, "B", 0.00)],
    }
    second = {
        "train": [_asset_instance(2, "A", 0.0), _asset_instance(2, "B", 0.0)],
        "test_id": [_asset_instance(5, "A", 0.10), _asset_instance(5, "B", 0.00)],
    }
    for instance in second["test_id"]:
        instance.optimization_metadata["covariance_end_date"] = second_covariance_end
    cell.instances_by_split = first
    cell._instances_by_seed = {13: first, 14: second}
    return cell


def test_b6_audits_every_declared_origin_not_only_the_first() -> None:
    """A second origin whose covariance runs past its anchor fails the cell."""

    clean = check_split_integrity(_two_origin_cell("2019-12-31"))
    assert clean.status is CheckStatus.PASS
    assert clean.value["origins_audited"] == 2
    assert clean.value["audited_origins"] == ["13", "14"]
    assert clean.value["covariance_cutoff_by_origin"]["14"]["strictly_pre_anchor"] is True
    assert (
        clean.value["covariance_cutoff_by_origin"]["14"][
            "minimum_anchor_minus_covariance_end_days"
        ]
        > 0
    )

    # Origin 13 is untouched and would pass on its own; origin 14 is not.
    broken = check_split_integrity(_two_origin_cell("2020-01-06"))
    assert broken.status is CheckStatus.FAIL
    assert broken.value["origins_audited"] == 2
    offending = {entry["instance_id"] for entry in broken.value["portfolio_history_violations"]}
    assert offending == {"portfolio::5::A", "portfolio::5::B"}
    assert (
        broken.value["covariance_cutoff_by_origin"]["14"]["strictly_pre_anchor"] is False
    )
    assert broken.value["covariance_cutoff_by_origin"]["13"]["strictly_pre_anchor"] is True


def test_event_weighted_mean_gives_each_decision_event_equal_weight() -> None:
    """A day with more assets must not outweigh a day with fewer."""

    regrets = [1.0, 1.0, 1.0, 5.0]
    events = ["day-1", "day-1", "day-1", "day-2"]

    assert event_weighted_mean(regrets) == pytest.approx(2.0)
    assert event_weighted_mean(regrets, events) == pytest.approx(3.0)
    assert event_weighted_mean(regrets, ["a", "b", "c", "d"]) == pytest.approx(2.0)


def test_decision_event_keys_are_the_coupled_day_only_for_portfolios() -> None:
    """Only the structure whose records repeat one result gets grouped."""

    group = _portfolio_group()

    assert decision_event_keys(group, {"optimizer": "mean_variance_portfolio"}) == [
        "2020-01-03",
        "2020-01-03",
    ]
    assert decision_event_keys(group, {"optimizer": "newsvendor_saa"}) is None


def test_evaluate_decisions_averages_decision_events_when_told_the_keys() -> None:
    """The run summary reports the same event weighting the selection uses."""

    records = [
        DecisionRecord(
            instance_id=f"i{index}",
            optimizer_id="mean_variance_portfolio",
            orders_by_sku={},
            objective_value=0.0,
            realized_profit=0.0,
            regret=regret,
        )
        for index, regret in enumerate([1.0, 1.0, 1.0, 5.0])
    ]
    events = ["day-1", "day-1", "day-1", "day-2"]

    assert evaluate_decisions(records)["average_regret"] == pytest.approx(2.0)
    assert evaluate_decisions(records, event_keys=events)[
        "average_regret"
    ] == pytest.approx(3.0)
