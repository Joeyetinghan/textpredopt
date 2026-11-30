"""Structure-specific conformance checks for the budget-coupled knapsack."""

from __future__ import annotations

from typing import Any

import pytest

from textpredopt.conformance.cell import ConformanceCell
from textpredopt.conformance.checks import (
    _floor_evidence,
    _knapsack_feasibility_violation,
    check_beats_floors,
    check_non_degenerate_decision,
    check_oracle_ceiling,
)
from textpredopt.conformance.model import CheckStatus
from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.structures.budget_knapsack import (
    BudgetKnapsackSolution,
    BudgetKnapsackStructure,
)
from textpredopt.structures.knapsack_inputs import (
    KnapsackInputMismatch,
    knapsack_group_inputs,
)

PATCH_COST = 4.0
"""Cost of patching one item, identical across the fixture's items."""

LOSS_IF_EXPLOITED = 10.0
"""Loss one exploited item causes when it was left unpatched."""

EVALUATION_SEED = 13
"""The single origin the fixture declarations audit."""

TRIVIAL_POLICIES = ["always_wait", "always_act", "random_under_budget"]
"""The floors the archived CyberActWait knapsack cell declares."""


def _cve_instance(
    item_id: str,
    coupling: str,
    event: int,
    *,
    metadata: dict[str, Any] | None = None,
) -> Instance:
    """Return one vulnerability instance owning exactly one knapsack item."""

    return Instance(
        instance_id=f"knapsack::{coupling}::{item_id}",
        split="test_id",
        text_docs=[
            TextDocument(
                doc_id=f"doc-{item_id}",
                doc_type="advisory",
                text=f"advisory text for {item_id}",
            )
        ],
        structured_covariates={
            "context": {"split_semantic": "test_future"},
            "skus": [{"sku_id": item_id}],
        },
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": item_id,
                    "realized_demand": float(event),
                    "realized_risk_event": int(event),
                    "oracle_quantiles": {
                        "q10": float(event),
                        "q50": float(event),
                        "q90": float(event),
                    },
                }
            ]
        },
        semantic_targets_optional=None,
        optimization_metadata={
            "coupling_key": coupling,
            "anchor_date": "2024-01-15",
            "sku_params": [
                {
                    "sku_id": item_id,
                    "patch_cost": PATCH_COST,
                    "wait_cost": 0.0,
                    "loss_if_exploited": LOSS_IF_EXPLOITED,
                    "residual_loss_if_patched": 0.0,
                }
            ],
            **(metadata or {}),
        },
    )


def _instances(layout: dict[str, list[int]]) -> list[Instance]:
    """Return one instance per item, numbered in the order the layout lists."""

    instances: list[Instance] = []
    index = 0
    for coupling, events in layout.items():
        for event in events:
            index += 1
            instances.append(_cve_instance(f"c{index}", coupling, event))
    return instances


MIXED_LAYOUT = {"2024-Q1": [1, 0, 1, 0], "2024-Q2": [1, 0, 1, 0]}
"""Two budgets, each buying two of four items and each with two exploited.

The exploited items are interleaved with the unexploited ones rather than
listed first, so a budget-feasible ``always_act`` (which fills the budget in
sorted item-id order with no knowledge of which items are exploited) does not
coincidentally land on the same two items the oracle would choose.
"""


def _cell(
    *,
    layout: dict[str, list[int]] | None = None,
    budget_fraction: float = 0.5,
    coupled: bool = True,
    instance_regret: float = 0.5,
    report_seeds: int = 10,
) -> ConformanceCell:
    """Return an in-memory knapsack cell with a report aligned to its splits."""

    instances = _instances(layout or MIXED_LAYOUT)
    optimizer_config: dict[str, Any] = {
        "optimizer": "budget_knapsack",
        "optimizer_id": "budget_knapsack",
        "budget_fraction": budget_fraction,
        "cost_precision": 1000,
    }
    evaluation_mass: dict[str, Any] = {
        "kind": "rolling_origins",
        "minimum_decision_events_per_origin": 1,
    }
    if coupled:
        optimizer_config["coupling_key"] = "coupling_key"
        evaluation_mass["decision_event_key"] = "optimization_metadata.coupling_key"
    datasheet = {
        "temporal": True,
        "evaluation_mass": evaluation_mass,
        "non_degenerate_decision": {
            "evaluation_seeds": [EVALUATION_SEED],
            "split": "test_id",
            "trivial_policies": list(TRIVIAL_POLICIES),
        },
        "evaluation": {
            "evaluated_arm": "real_text",
            "split": "test_id",
            "trivial_policies": list(TRIVIAL_POLICIES),
            "source_baselines": [],
        },
        "oracle_ceiling": {
            "evaluation_seeds": [EVALUATION_SEED],
            "split": "test_id",
            "feasibility_tolerance": 1e-9,
            "objective_tolerance": 1e-9,
            "negative_regret_diagnostic_arms": [],
        },
    }
    report = {
        "seeds": list(range(EVALUATION_SEED, EVALUATION_SEED + report_seeds)),
        "results": {
            "real_text": {
                "test_id": {
                    "per_instance_regret": [
                        [instance_regret] * len(instances)
                        for _ in range(report_seeds)
                    ]
                }
            }
        },
    }
    return ConformanceCell(
        name="knapsack",
        structure="budget_knapsack",
        adapter="in_memory",
        datasheet=datasheet,
        instances_by_split={"test_id": instances},
        multiseed_report=report,  # type: ignore[arg-type]
        optimizer_config=optimizer_config,
    )


def test_a3_measures_the_oracle_against_every_declared_knapsack_floor() -> None:
    """The budget buys two of four items, so the oracle has a real choice."""

    result = check_non_degenerate_decision(_cell())

    assert result.status is CheckStatus.PASS
    assert result.value["oracle_instances"] == 2
    assert result.value["distinct_action_signatures"] == 2
    advantages = result.value["trivial_policy_advantages"]
    # The oracle patches both exploited items, netting 2 * (10 - 4) = 12.
    # always_act and random_under_budget are budget-feasible but blind to the
    # events: each buys the first exploited item plus one unexploited item
    # (net 6 - 4 = 2 here), so the oracle beats each of them by 12 - 2 = 10.
    assert advantages["always_wait"]["mean"] == pytest.approx(12.0)
    assert advantages["always_act"]["mean"] == pytest.approx(10.0)
    assert advantages["random_under_budget"]["mean"] == pytest.approx(10.0)


def test_a3_fails_when_the_budget_binds_on_nothing_and_always_act_ties() -> None:
    """A budget that buys every item makes acting always the oracle plan."""

    degenerate = _cell(
        layout={"2024-Q1": [1, 1, 1, 1], "2024-Q2": [1, 1, 1, 1]},
        budget_fraction=1.0,
    )

    result = check_non_degenerate_decision(degenerate)

    assert result.status is CheckStatus.FAIL
    # The two groups still hold different items, so the failure is the tie and
    # not a shortage of action signatures.
    assert result.value["distinct_action_signatures"] == 2
    always_act = result.value["trivial_policy_advantages"]["always_act"]
    assert always_act["mean"] == pytest.approx(0.0)
    assert always_act["ci_95"] == [0.0, 0.0]


def test_b7_pairs_one_observation_per_coupled_group_not_per_item() -> None:
    """A group's arm regret is the sum of the regrets its items were given."""

    cell = _cell()

    evidence = _floor_evidence(cell)
    result = check_beats_floors(cell)

    advantages = evidence["paired_advantages"]["trivial:always_wait"]
    assert len(advantages) == 10
    assert all(len(group) == 2 for group in advantages)
    assert result.status is CheckStatus.PASS
    assert result.gating is False
    measured = result.value["paired_advantages"]
    # Eight instances per seed, two coupled solves: the gate resamples the
    # solves, so it reports twenty observations rather than eighty.
    assert measured["trivial:always_wait"]["groups"] == 10
    assert measured["trivial:always_wait"]["observations"] == 20
    # Each margin is (oracle value - floor value) minus the fixture's own
    # reported regret, summed over the group's four instances at 0.5 each:
    # always_wait is (12 - 0) - 2 = 10, always_act is (12 - 2) - 2 = 8.
    assert measured["trivial:always_wait"]["mean"] == pytest.approx(10.0)
    assert measured["trivial:always_act"]["mean"] == pytest.approx(8.0)


def test_b8_audits_feasibility_objective_and_dominance_per_group() -> None:
    """Each coupled oracle is checked against the budget it was given."""

    result = check_oracle_ceiling(_cell())

    assert result.status is CheckStatus.PASS
    assert "knapsack oracle" in result.value["independent_evaluator"]
    assert result.value["decision_events"] == 2
    assert result.value["maximum_feasibility_violation"] == pytest.approx(0.0)
    assert result.value["maximum_objective_recomputation_error"] == pytest.approx(0.0)
    # The best floor is a budget-feasible always_act, which patches the first
    # exploited item plus one unexploited item and nets 6 - 4 = 2, against the
    # oracle's 12.
    assert result.value["minimum_oracle_advantage_over_trivial"] == pytest.approx(10.0)
    # The oracle is optimal, so the independently recomputed ceiling attains
    # exactly what the oracle scored: no shortfall.
    assert result.value["maximum_attainable_realized_shortfall"] == pytest.approx(0.0)


def test_b8_now_reports_zero_shortfall_once_the_oracle_stops_overspending() -> None:
    """The fixed oracle no longer buys a patch it knows to be worthless.

    Before the D1 fix the declared oracle ranked items by gross avoided loss
    and broke ties towards spending more, so on this fixture (budget for two
    items, only one exploited) it bought a second, known-safe patch and its
    declared ceiling sat 4.0 below the true budget-feasible optimum. The
    fixed oracle leaves that second item unpatched, so the independently
    recomputed ceiling now matches it exactly.
    """

    sparse = _cell(layout={"2024-Q1": [1, 0, 0, 0], "2024-Q2": [1, 0, 0, 0]})

    result = check_oracle_ceiling(sparse)

    assert result.value["maximum_attainable_realized_shortfall"] == pytest.approx(0.0)
    assert result.status is CheckStatus.PASS


def _naive_budget_fill(
    item_ids: list[str], items: dict[str, dict[str, Any]], budget: float
) -> dict[str, float]:
    """Patch items in ``item_ids`` order until the next one exceeds budget.

    Used below to stand in for a hindsight oracle that is budget-feasible but
    blind to which items are worth patching -- the shape of the pre-fix D1
    bug -- so B8's shortfall condition can be exercised directly.
    """

    actions = {item_id: 0.0 for item_id in item_ids}
    spent = 0.0
    for item_id in item_ids:
        cost = float(items[item_id]["patch_cost"])
        if spent + cost <= budget + 1e-12:
            actions[item_id] = 1.0
            spent += cost
    return actions


def test_b8_fails_on_shortfall_for_a_feasible_but_suboptimal_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A feasible oracle that ignores value is caught by the shortfall term.

    The declared oracle here fills the budget in sorted item-id order with no
    regard for which items are actually worth patching -- feasible, and it
    ties every mandatory floor, but it is not the argmax of the realized
    objective. Feasibility and floor dominance both pass; only comparing it
    to the independently recomputed optimum catches that it left a more
    valuable item unpatched.
    """

    sparse = _cell(layout={"2024-Q1": [1, 0, 0, 0], "2024-Q2": [1, 0, 0, 0]})

    def _naive_oracle(
        self: BudgetKnapsackStructure,
        oracle_summaries: dict[str, float],
        instance_parameters: dict[str, Any],
    ) -> BudgetKnapsackSolution:
        items = dict(instance_parameters["sku_params"])
        item_ids = sorted(items)
        budget = float(instance_parameters["budget_fraction"]) * sum(
            float(item["patch_cost"]) for item in items.values()
        )
        actions = _naive_budget_fill(item_ids, items, budget)
        spent = sum(
            float(items[item_id]["patch_cost"]) * actions[item_id]
            for item_id in item_ids
        )
        return BudgetKnapsackSolution(
            actions=actions, objective_value=0.0, budget=budget, patch_cost=spent
        )

    monkeypatch.setattr(BudgetKnapsackStructure, "oracle", _naive_oracle)

    result = check_oracle_ceiling(sparse)

    assert result.status is CheckStatus.FAIL
    assert result.value["maximum_feasibility_violation"] == pytest.approx(0.0)
    # The naive oracle patches the same two items a budget-feasible always_act
    # would, so it ties that floor exactly rather than losing to it.
    assert result.value["minimum_oracle_advantage_over_trivial"] == pytest.approx(0.0)
    # The true optimum patches only the one exploited item, netting 6; the
    # naive oracle also buys a worthless second patch, netting 2.
    assert result.value["maximum_attainable_realized_shortfall"] == pytest.approx(4.0)


def test_b8_rejects_an_oracle_that_spends_more_than_its_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan outside the budget is measured as infeasible and fails B8.

    The independent evaluator always runs for budget_knapsack now (D4 closes
    the supplied-measurement bypass), so an infeasible oracle can only be
    exercised by making the real oracle produce one: ``oracle`` itself is
    monkeypatched to a fixed plan that patches every item regardless of
    budget.
    """

    cell = _cell()
    inputs = knapsack_group_inputs(
        cell.instances_by_split["test_id"][:4], cell.optimizer_config
    )
    overspending = BudgetKnapsackSolution(
        actions={item_id: 1.0 for item_id in inputs.item_ids},
        objective_value=0.0,
        budget=inputs.budget,
        patch_cost=inputs.total_patch_cost,
    )
    violation = _knapsack_feasibility_violation(
        overspending, inputs.structure_parameters()
    )
    assert inputs.budget == pytest.approx(8.0)
    assert violation == pytest.approx(8.0)

    def _overspending_oracle(
        self: BudgetKnapsackStructure,
        oracle_summaries: dict[str, float],
        instance_parameters: dict[str, Any],
    ) -> BudgetKnapsackSolution:
        items = dict(instance_parameters["sku_params"])
        total_cost = sum(float(item["patch_cost"]) for item in items.values())
        return BudgetKnapsackSolution(
            actions={item_id: 1.0 for item_id in items},
            objective_value=0.0,
            budget=float(instance_parameters["budget_fraction"]) * total_cost,
            patch_cost=total_cost,
        )

    monkeypatch.setattr(BudgetKnapsackStructure, "oracle", _overspending_oracle)
    result = check_oracle_ceiling(cell)

    assert result.status is CheckStatus.FAIL
    assert result.value["maximum_feasibility_violation"] == pytest.approx(8.0)


def test_a_zero_event_supplied_oracle_ceiling_measurement_does_not_pass() -> None:
    """A supplied measurement cannot substitute for the independent evaluator.

    Before D4, a report could inject ``measurements["oracle_ceiling"]`` with
    ``decision_events: 0`` and every error term at zero and pass B8 without
    the gate ever running its own audit. Injecting the same measurement here
    must not change the result: the real evaluator still runs, still reports
    the true (non-zero) decision-event count, and the gate still passes on
    its own evidence rather than the injected one.
    """

    cell = _cell()
    cell.measurements["oracle_ceiling"] = {
        "exact_structure_audit": True,
        "decision_events": 0,
        "maximum_feasibility_violation": 0.0,
        "maximum_objective_recomputation_error": 0.0,
        "minimum_oracle_advantage_over_trivial": 0.0,
        "maximum_attainable_realized_shortfall": 0.0,
        "feasibility_tolerance": 1e-9,
        "objective_tolerance": 1e-9,
        "negative_realized_regret_fraction": {},
    }

    result = check_oracle_ceiling(cell)

    assert result.status is CheckStatus.PASS
    assert result.value["decision_events"] == 2


def test_a_supplied_oracle_ceiling_measurement_needs_a_decision_event() -> None:
    """For a structure with no independent evaluator, the fallback still
    requires evidence of at least one decision event, so an empty audit
    cannot claim a clean ceiling by declaring nothing was checked.

    The fixture uses ``threshold_act_wait`` because it is, as of the D-series
    fix that made B8 always run a coded evaluator when one exists, the only
    declared structure left with no such evaluator in
    :func:`textpredopt.conformance.checks._oracle_ceiling_evidence`
    (``budget_knapsack``, ``mean_variance_portfolio``, ``mnl_assortment`` and
    ``newsvendor_capacitated`` all have one now). This test exercises the
    supplied-measurement fallback path itself, so it needs a structure that
    still takes that path; if ``threshold_act_wait`` ever gets a coded B8
    evaluator too, this fixture must move to whatever structure is left
    without one.

    The measurement also carries ``maximum_attainable_realized_shortfall``
    now, because a claimed ``exact_structure_audit`` is required to measure
    optimality unconditionally -- the "shortfall is None" escape this test
    predates was exactly how a suboptimal-but-floor-dominating oracle used to
    pass B8 for the portfolio and the MNL assortment, and a supplied
    measurement that omits the field fails for that reason rather than
    reaching the decision-event check this test targets.
    """

    unaudited = ConformanceCell(
        name="unaudited_structure",
        structure="threshold_act_wait",
        adapter="in_memory",
        datasheet={},
        measurements={
            "oracle_ceiling": {
                "exact_structure_audit": True,
                "decision_events": 0,
                "maximum_feasibility_violation": 0.0,
                "maximum_objective_recomputation_error": 0.0,
                "minimum_oracle_advantage_over_trivial": 0.0,
                "maximum_attainable_realized_shortfall": 0.0,
                "feasibility_tolerance": 1e-9,
                "objective_tolerance": 1e-9,
                "negative_realized_regret_fraction": {},
            }
        },
    )

    result = check_oracle_ceiling(unaudited)

    assert result.status is CheckStatus.FAIL
    assert "decision_events" in result.value["error"]

    audited = ConformanceCell(
        name="audited_structure",
        structure="threshold_act_wait",
        adapter="in_memory",
        datasheet={},
        measurements={
            "oracle_ceiling": {
                **unaudited.measurements["oracle_ceiling"],
                "decision_events": 3,
            }
        },
    )

    result = check_oracle_ceiling(audited)

    assert result.status is CheckStatus.PASS
    assert result.value["decision_events"] == 3


def test_b8_rejects_a_group_whose_instances_claim_the_same_item() -> None:
    """Two instances owning one CVE would double-count its cost and its loss."""

    cell = _cell()
    duplicated = cell.instances_by_split["test_id"][1]
    duplicated.optimization_metadata["sku_params"][0]["sku_id"] = "c1"

    result = check_oracle_ceiling(cell)

    assert result.status is CheckStatus.FAIL
    assert "Duplicate item" in result.value["error"]


def test_the_builder_rejects_two_stored_budget_fractions_that_disagree() -> None:
    """The optimizer config and the instances must describe one budget."""

    group = _instances({"2024-Q1": [1, 1, 0, 0]})
    group[2].optimization_metadata["budget_fraction"] = 0.9

    with pytest.raises(KnapsackInputMismatch, match="budget_fraction"):
        knapsack_group_inputs(group, {"budget_fraction": 0.5})


def test_the_builder_rejects_a_realized_label_that_is_not_an_indicator() -> None:
    """A fractional label is an expectation, not the outcome the objective wants."""

    group = _instances({"2024-Q1": [1, 1, 0, 0]})
    group[0].uncertainty_targets["sku_targets"][0]["realized_risk_event"] = 0.4

    with pytest.raises(ValueError, match="neither 0 nor 1"):
        knapsack_group_inputs(group, {"budget_fraction": 0.5})


def test_the_builder_rejects_an_item_with_no_patch_cost() -> None:
    """Without a cost the item is free, and a free item is always affordable."""

    group = _instances({"2024-Q1": [1, 1, 0, 0]})
    del group[0].optimization_metadata["sku_params"][0]["patch_cost"]

    with pytest.raises(ValueError, match="patch_cost"):
        knapsack_group_inputs(group, {"budget_fraction": 0.5})


def test_the_builder_rejects_a_budget_fraction_outside_the_unit_interval() -> None:
    """A fraction above one would name a budget larger than every item costs."""

    group = _instances({"2024-Q1": [1, 1, 0, 0]})

    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        knapsack_group_inputs(group, {"budget_fraction": 1.5})


def _archived_cyberactwait_cell() -> ConformanceCell:
    """Return the archived CyberActWait knapsack declaration over tiny data.

    The archived cell couples the whole evaluation split under one budget: its
    optimizer config sets no ``coupling_key``, so one split under one seed is
    one knapsack. Its ``oracle_ceiling`` was left empty because no evaluator
    existed to read it; a revived cell has to fill it in, and this fixture
    does.
    """

    cell = _cell(coupled=False, report_seeds=5)
    cell.name = "standalone_knapsack_fixture"
    cell.datasheet["evaluation_mass"] = {
        "kind": "seeds",
        "minimum_decision_events_per_origin": 1,
    }
    cell.datasheet["evaluation"]["evaluated_arm"] = "structured_only"
    results = cell.multiseed_report["results"]  # type: ignore[index]
    results["structured_only"] = results.pop("real_text")
    return cell


def test_the_archived_cyberactwait_declaration_now_routes_to_a_measurement() -> None:
    """A3, B7 and B8 report measured evidence where they used to report SKIP."""

    cell = _archived_cyberactwait_cell()

    decision = check_non_degenerate_decision(cell)
    floors = check_beats_floors(cell)
    ceiling = check_oracle_ceiling(cell)

    assert CheckStatus.SKIP not in {decision.status, floors.status, ceiling.status}
    # One budget over the whole split is one decision event per seed, so a
    # declaration naming one seed can only ever produce one action signature.
    assert decision.value["oracle_instances"] == 1
    assert decision.value["distinct_action_signatures"] == 1
    assert decision.status is CheckStatus.FAIL
    assert decision.value["trivial_policy_advantages"]["always_wait"]["mean"] > 0.0
    assert floors.value["paired_advantages"]["trivial:always_wait"]["groups"] == 5
    assert ceiling.value["decision_events"] == 1


def test_the_archived_empty_oracle_ceiling_now_fails_instead_of_skipping() -> None:
    """An empty declaration is a missing declaration, not a missing evaluator."""

    cell = _archived_cyberactwait_cell()
    cell.datasheet["oracle_ceiling"] = {}

    result = check_oracle_ceiling(cell)

    assert result.status is CheckStatus.FAIL
    assert "evaluation_seeds" in result.value["error"]
