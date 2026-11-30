"""Structure-specific conformance checks for the coupled MNL assortment."""

from __future__ import annotations

from typing import Any

import pytest

from textpredopt.conformance.cell import ConformanceCell
from textpredopt.conformance.checks import (
    MNL_EXHAUSTIVE_ENUMERATION_BUDGET,
    _floor_evidence,
    _mnl_bounded_optimum,
    _mnl_feasibility_violation,
    check_beats_floors,
    check_non_degenerate_decision,
    check_oracle_ceiling,
)
from textpredopt.conformance.model import CheckStatus
from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.structures.assortment_inputs import (
    AssortmentInputMismatch,
    assortment_group_parameters,
)
from textpredopt.structures.mnl_assortment import (
    MnlAssortmentSolution,
    MnlAssortmentStructure,
    attraction_vector,
    brute_force_mnl_assortment,
    expected_revenue,
)

MARGIN_RATE = 1.0
"""Margin rate applied to every product, so a contribution equals its revenue."""

CARDINALITY = 1
"""Shelf size shared by every group in this file's fixtures."""

EVALUATION_SEED = 13
"""The single origin the fixture declarations audit."""

TRIVIAL_POLICIES = ["top_k_revenue", "top_k_popularity", "random_k"]
"""The three no-information floors :mod:`mnl_assortment` declares."""

#: Revenue, prior popularity and realized attraction for the three fixture
#: roles. "rev" is the highest-revenue product, "pop" is the most popular
#: product, and "mid" is neither -- realized demand favours it, which is why
#: the oracle picks it and both floors miss.
ROLE_REVENUE = {"rev": 10.0, "mid": 5.0, "pop": 2.0}
ROLE_PRIOR = {"rev": 1.0, "mid": 1.0, "pop": 9.0}
ROLE_REALIZED = {"rev": 0.1, "mid": 5.0, "pop": 0.1}

# Hand-computed at MARGIN_RATE = 1.0, CARDINALITY = 1, from
# R({p}) = revenue[p] * realized[p] / (1 + realized[p]):
#   R(rev) = 10 * 0.1 / 1.1 = 0.909090909...
#   R(mid) =  5 * 5.0 / 6.0 = 4.166666667
#   R(pop) =  2 * 0.1 / 1.1 = 0.181818182
# The oracle offers "mid"; top_k_revenue offers "rev"; top_k_popularity (and,
# at EVALUATION_SEED, random_k too) offers "pop".
ORACLE_VALUE = 5.0 * 5.0 / 6.0  # 4.166666666666667
REVENUE_FLOOR_VALUE = 10.0 * 0.1 / 1.1
POPULARITY_FLOOR_VALUE = 2.0 * 0.1 / 1.1
MARGIN_OVER_REVENUE_FLOOR = ORACLE_VALUE - REVENUE_FLOOR_VALUE
MARGIN_OVER_POPULARITY_FLOOR = ORACLE_VALUE - POPULARITY_FLOOR_VALUE


def _asset_instance(
    product_id: str,
    coupling: str,
    *,
    assets: list[str],
    cardinality: float,
    margin_rate: float,
    revenue: float,
    prior_attraction: float,
    realized_attraction: float,
) -> Instance:
    """Return one candidate product's share of a coupled assortment group."""

    return Instance(
        instance_id=f"assortment::{coupling}::{product_id}",
        split="test_id",
        text_docs=[
            TextDocument(
                doc_id=f"doc-{product_id}",
                doc_type="review",
                text=f"review text for {product_id}",
            )
        ],
        structured_covariates={
            "context": {"split_semantic": "test_future"},
            "skus": [{"sku_id": product_id}],
        },
        uncertainty_targets={
            "sku_targets": [
                {"sku_id": product_id, "realized_demand": float(realized_attraction)}
            ]
        },
        semantic_targets_optional=None,
        optimization_metadata={
            "coupling_key": coupling,
            "assets": list(assets),
            "cardinality": float(cardinality),
            "margin_rate": float(margin_rate),
            "revenue": float(revenue),
            "prior_attraction": float(prior_attraction),
        },
    )


def _group(
    coupling: str,
    prefix: str,
    *,
    cardinality: float = CARDINALITY,
    margin_rate: float = MARGIN_RATE,
    revenue: dict[str, float] | None = None,
    prior: dict[str, float] | None = None,
    realized: dict[str, float] | None = None,
    roles: tuple[str, ...] = ("rev", "mid", "pop"),
) -> list[Instance]:
    """Return one coupled group of ``prefix``-named products, one per role."""

    revenue = ROLE_REVENUE if revenue is None else revenue
    prior = ROLE_PRIOR if prior is None else prior
    realized = ROLE_REALIZED if realized is None else realized
    assets = [f"{prefix}_{role}" for role in roles]
    return [
        _asset_instance(
            f"{prefix}_{role}",
            coupling,
            assets=assets,
            cardinality=cardinality,
            margin_rate=margin_rate,
            revenue=revenue[role],
            prior_attraction=prior[role],
            realized_attraction=realized[role],
        )
        for role in roles
    ]


def _two_groups() -> list[Instance]:
    """Return two structurally identical groups, so the oracle differs only
    in *which* products it names.

    Both groups share the same revenue, prior and realized numbers, so their
    margins are hand-verifiable from one computation; the product ids differ
    by group, so the oracle's action signature still differs between them.
    """

    return _group("2024-Q1", "g1") + _group("2024-Q2", "g2")


def _cell(
    *,
    instances: list[Instance] | None = None,
    trivial_policies: list[str] | None = None,
    instance_regret: float = 0.5,
    report_seeds: int = 10,
    coupling_key: str | None = "coupling_key",
) -> ConformanceCell:
    """Return an in-memory MNL assortment cell with an aligned report."""

    instances = _two_groups() if instances is None else instances
    policies = list(TRIVIAL_POLICIES) if trivial_policies is None else trivial_policies
    optimizer_config: dict[str, Any] = {
        "optimizer": "mnl_assortment",
        "optimizer_id": "mnl_assortment",
    }
    if coupling_key is not None:
        optimizer_config["coupling_key"] = coupling_key
    datasheet = {
        "temporal": True,
        "evaluation_mass": {
            "kind": "rolling_origins",
            "minimum_decision_events_per_origin": 1,
            "decision_event_key": f"optimization_metadata.{coupling_key or 'coupling_key'}",
        },
        "non_degenerate_decision": {
            "evaluation_seeds": [EVALUATION_SEED],
            "split": "test_id",
            "trivial_policies": policies,
        },
        "evaluation": {
            "evaluated_arm": "real_text",
            "split": "test_id",
            "trivial_policies": policies,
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
        name="mnl_assortment_fixture",
        structure="mnl_assortment",
        adapter="in_memory",
        datasheet=datasheet,
        instances_by_split={"test_id": instances},
        multiseed_report=report,  # type: ignore[arg-type]
        optimizer_config=optimizer_config,
    )


def test_a3_measures_the_oracle_against_every_declared_floor_on_a_real_decision() -> None:
    """Realized demand favours the mid-priced product, so the oracle disagrees
    with both floors."""

    result = check_non_degenerate_decision(_cell())

    assert result.status is CheckStatus.PASS
    assert result.value["oracle_instances"] == 2
    assert result.value["distinct_action_signatures"] == 2
    advantages = result.value["trivial_policy_advantages"]
    assert advantages["top_k_revenue"]["mean"] == pytest.approx(
        MARGIN_OVER_REVENUE_FLOOR
    )
    assert advantages["top_k_popularity"]["mean"] == pytest.approx(
        MARGIN_OVER_POPULARITY_FLOOR
    )
    # random_k is declared too; at this fixture and seed it happens to draw
    # the same product as top_k_popularity, but the point is that it is
    # scored at all, not which product a fixed seed happens to draw.
    assert advantages["random_k"]["mean"] == pytest.approx(
        MARGIN_OVER_POPULARITY_FLOOR
    )


def test_a3_fails_when_every_product_is_identical_and_top_k_revenue_ties_the_oracle() -> None:
    """Identical products give every policy the same assortment as the oracle."""

    tied = {"a": 5.0, "b": 5.0, "c": 5.0}
    degenerate = (
        _group(
            "2024-Q1",
            "g1",
            revenue=tied,
            prior=tied,
            realized=tied,
            roles=("a", "b", "c"),
        )
        + _group(
            "2024-Q2",
            "g2",
            revenue=tied,
            prior=tied,
            realized=tied,
            roles=("a", "b", "c"),
        )
    )

    result = check_non_degenerate_decision(
        _cell(instances=degenerate, trivial_policies=["top_k_revenue"])
    )

    assert result.status is CheckStatus.FAIL
    # The two groups still hold different products, so the failure is the tie
    # and not a shortage of action signatures.
    assert result.value["distinct_action_signatures"] == 2
    revenue_floor = result.value["trivial_policy_advantages"]["top_k_revenue"]
    assert revenue_floor["mean"] == pytest.approx(0.0)
    assert revenue_floor["ci_95"] == [0.0, 0.0]


def test_b7_pairs_one_observation_per_coupled_group_not_per_product() -> None:
    """A group's arm regret is the one value the runner repeats on every row."""

    cell = _cell()

    evidence = _floor_evidence(cell)
    result = check_beats_floors(cell)

    advantages = evidence["paired_advantages"]["trivial:top_k_revenue"]
    assert len(advantages) == 10
    assert all(len(group) == 2 for group in advantages)
    assert result.status is CheckStatus.PASS
    assert result.gating is False
    measured = result.value["paired_advantages"]
    # Two coupled groups per seed, ten seeds: twenty observations, not the
    # forty instance rows.
    assert measured["trivial:top_k_revenue"]["groups"] == 10
    assert measured["trivial:top_k_revenue"]["observations"] == 20
    # The oracle term cancels in the pairing: each margin is the arm's own
    # realized objective minus the floor's, i.e. trivial_regret - arm_regret.
    assert measured["trivial:top_k_revenue"]["mean"] == pytest.approx(
        MARGIN_OVER_REVENUE_FLOOR - 0.5
    )
    assert measured["trivial:top_k_popularity"]["mean"] == pytest.approx(
        MARGIN_OVER_POPULARITY_FLOOR - 0.5
    )


def test_b7_rejects_a_group_whose_rows_do_not_share_one_regret() -> None:
    """The runner repeats one regret per group; disagreeing rows are a defect."""

    cell = _cell()
    report = cell.multiseed_report
    assert report is not None
    per_instance_regret = report["results"]["real_text"]["test_id"][
        "per_instance_regret"
    ]
    per_instance_regret[0][0] = 999.0

    result = check_beats_floors(cell)

    assert result.status is CheckStatus.FAIL
    assert "one shared group regret" in result.value["error"]


def test_b8_audits_feasibility_objective_and_dominance_per_group() -> None:
    """Each coupled oracle is checked against its own cap and candidate set."""

    result = check_oracle_ceiling(_cell())

    assert result.status is CheckStatus.PASS
    assert "MNL" in result.value["independent_evaluator"]
    assert result.value["decision_events"] == 2
    assert result.value["maximum_feasibility_violation"] == pytest.approx(0.0)
    assert result.value["maximum_objective_recomputation_error"] == pytest.approx(0.0)
    assert result.value["minimum_oracle_advantage_over_trivial"] == pytest.approx(
        MARGIN_OVER_REVENUE_FLOOR
    )


def test_b8_rejects_an_oracle_that_offers_more_than_its_cardinality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plan naming more products than the cap is measured as infeasible.

    The independent evaluator always runs for mnl_assortment now (the fix
    that closed the supplied-measurement bypass for every structure with a
    coded B8 evaluator, added alongside this one), so a supplied
    ``measurements["oracle_ceiling"]`` carrying a feasibility violation is
    ignored rather than scored. The MNL solver itself cannot return an
    infeasible assortment, so the only way to exercise B8's feasibility
    check is to make the real oracle produce one: ``oracle`` is monkeypatched
    to offer every candidate product regardless of the declared cardinality,
    the same pattern
    ``test_b8_rejects_an_oracle_that_spends_more_than_its_budget`` in
    test_knapsack_conformance.py uses for the budget-knapsack structure.

    Unlike the knapsack's recomputation, which tolerates an infeasible plan
    and reports a numeric ``maximum_feasibility_violation``, MNL's
    ``expected_revenue`` raises outright once a plan names more products
    than ``cardinality`` allows -- it cannot even be scored. B8 catches that
    exception and fails with a cardinality error rather than a feasibility
    number, so this test checks the error message, not a value field.
    """

    cell = _cell()
    group = cell.instances_by_split["test_id"][:3]
    parameters = assortment_group_parameters(group, cell.optimizer_config)
    overbooked = MnlAssortmentSolution(
        actions={product: 1.0 for product in parameters["assets"]},
        objective_value=0.0,
        cardinality=int(parameters["cardinality"]),
    )

    violation = _mnl_feasibility_violation(overbooked, parameters)

    assert violation == pytest.approx(len(parameters["assets"]) - CARDINALITY)

    def _overbooked_oracle(
        self: MnlAssortmentStructure,
        oracle_summaries: dict[str, float],
        instance_parameters: dict[str, Any],
    ) -> MnlAssortmentSolution:
        assets = list(instance_parameters["assets"])
        return MnlAssortmentSolution(
            actions={product: 1.0 for product in assets},
            objective_value=0.0,
            cardinality=int(instance_parameters["cardinality"]),
        )

    monkeypatch.setattr(MnlAssortmentStructure, "oracle", _overbooked_oracle)

    result = check_oracle_ceiling(cell)

    assert result.status is CheckStatus.FAIL
    assert "cardinality" in result.value["error"]


def test_b8_rejects_a_group_whose_instances_disagree_on_cardinality() -> None:
    """One decision event cannot offer two different shelf sizes at once."""

    cell = _cell()
    disagreeing = cell.instances_by_split["test_id"][1]
    disagreeing.optimization_metadata["cardinality"] = 2.0

    result = check_oracle_ceiling(cell)

    assert result.status is CheckStatus.FAIL
    assert "cardinality" in result.value["error"]


def test_the_builder_rejects_two_stored_cardinalities_that_disagree() -> None:
    """The canonical builder used by the runner and the gate refuses the same
    input."""

    group = _group("2024-Q1", "g1")
    group[1].optimization_metadata["cardinality"] = 2.0

    with pytest.raises(AssortmentInputMismatch, match="cardinality"):
        assortment_group_parameters(group)


def test_the_declaration_now_routes_to_a_measurement_rather_than_unsupported() -> None:
    """Before this evaluator existed, A3, B7 and B8 returned SKIP for this
    structure."""

    cell = _cell()

    decision = check_non_degenerate_decision(cell)
    floors = check_beats_floors(cell)
    ceiling = check_oracle_ceiling(cell)

    assert CheckStatus.SKIP not in {decision.status, floors.status, ceiling.status}
    assert decision.status is CheckStatus.PASS
    assert ceiling.status is CheckStatus.PASS


def test_b8_fails_on_shortfall_for_a_feasible_but_suboptimal_mnl_oracle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A feasible oracle that ignores realized attraction is caught by the
    shortfall term.

    The declared oracle here offers the single highest-*listed-revenue*
    product, ignoring how likely anyone is to buy it -- feasible, and it ties
    the ``top_k_revenue`` floor exactly (which uses the identical rule), but
    it is not the argmax of expected revenue: realized demand favours the
    mid-priced product, so the true oracle offers that one instead (see
    ``ORACLE_VALUE`` above). Feasibility, objective recomputation, and floor
    dominance all pass unchanged; only the exhaustive-enumeration certificate
    catches that a better assortment exists.
    """

    cell = _cell()

    def _revenue_only_oracle(
        self: MnlAssortmentStructure,
        oracle_summaries: dict[str, float],
        instance_parameters: dict[str, Any],
    ) -> MnlAssortmentSolution:
        products = list(instance_parameters["assets"])
        cardinality = int(instance_parameters["cardinality"])
        revenues = dict(instance_parameters["revenues"])
        ranked = sorted(products, key=lambda product: -revenues[product])[:cardinality]
        actions = {
            product: (1.0 if product in ranked else 0.0) for product in products
        }
        value = expected_revenue(actions, oracle_summaries, instance_parameters)
        return MnlAssortmentSolution(
            actions=actions, objective_value=value, cardinality=cardinality
        )

    monkeypatch.setattr(MnlAssortmentStructure, "oracle", _revenue_only_oracle)

    result = check_oracle_ceiling(cell)

    assert result.status is CheckStatus.FAIL
    assert result.value["maximum_feasibility_violation"] == pytest.approx(0.0)
    assert result.value["maximum_objective_recomputation_error"] == pytest.approx(0.0)
    # The planted oracle offers the same product top_k_revenue does, so it
    # ties that floor exactly rather than losing to it.
    assert result.value["minimum_oracle_advantage_over_trivial"] == pytest.approx(0.0)
    # The true optimum offers the mid-priced product instead; the planted
    # oracle leaves that revenue on the table.
    assert result.value["maximum_attainable_realized_shortfall"] == pytest.approx(
        MARGIN_OVER_REVENUE_FLOOR
    )
    assert (
        result.value["certificate_diagnostics"]["mnl_certificate_method"]
        == "exhaustive_feasible_subset_enumeration"
    )


def test_b8_certifies_optimality_rather_than_merely_restating_the_solver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B8 must not simply call the exact solver again and compare.

    If :func:`textpredopt.conformance.checks._mnl_ceiling_evidence`
    established its ceiling by calling
    :func:`textpredopt.structures.mnl_assortment.solve_mnl_assortment`
    a second time (the same algorithm the declared oracle already runs), a
    monkeypatch that corrupts *that* solver would be invisible to B8, because
    ``MnlAssortmentStructure.oracle`` calls the identical, identically
    corrupted function and both sides of the "independent" comparison would
    agree. This test corrupts the module-level ``solve_mnl_assortment`` (the
    production Newton iteration ``oracle`` itself calls) to always return the
    empty assortment, and confirms B8 still catches the resulting shortfall
    -- proof the certificate does not call back into the solver it exists to
    check.
    """

    cell = _cell()

    import textpredopt.structures.mnl_assortment as mnl_assortment_module

    def _empty_assortment(
        attractions: dict[str, float], parameters: dict[str, Any]
    ) -> MnlAssortmentSolution:
        products = list(parameters["assets"])
        cardinality = int(parameters["cardinality"])
        actions = {product: 0.0 for product in products}
        return MnlAssortmentSolution(
            actions=actions, objective_value=0.0, cardinality=cardinality
        )

    monkeypatch.setattr(
        mnl_assortment_module, "solve_mnl_assortment", _empty_assortment
    )

    result = check_oracle_ceiling(cell)

    assert result.status is CheckStatus.FAIL
    assert result.value["maximum_attainable_realized_shortfall"] == pytest.approx(
        ORACLE_VALUE
    )


def test_mnl_bounded_optimum_matches_brute_force_on_random_small_instances() -> None:
    """The certificate's vectorized enumeration agrees with the reference
    ``2**N``-mask brute force on random small instances, so its own
    reimplementation of the ratio formula is not the source of any future
    disagreement with :func:`expected_revenue`.
    """

    import numpy as np

    rng = np.random.default_rng(2024)
    for _ in range(20):
        candidate_count = int(rng.integers(1, 8))
        cardinality = int(rng.integers(1, candidate_count + 1))
        products = [f"p{index}" for index in range(candidate_count)]
        revenues = {product: float(rng.uniform(1.0, 50.0)) for product in products}
        realized = {product: float(rng.uniform(-1.0, 10.0)) for product in products}
        margin_rate = float(rng.uniform(0.1, 1.0))
        parameters = {
            "assets": products,
            "revenues": revenues,
            "prior_attractions": {product: 1.0 for product in products},
            "cardinality": cardinality,
            "margin_rate": margin_rate,
        }
        weights = attraction_vector(realized, products, "attraction weights")
        contributions = np.asarray(
            [margin_rate * revenues[product] for product in products]
        )
        best, checked = _mnl_bounded_optimum(weights, contributions, cardinality)
        reference = brute_force_mnl_assortment(realized, parameters)

        assert best == pytest.approx(reference.objective_value, abs=1e-9)
        assert checked >= 1


def test_mnl_bounded_optimum_refuses_a_group_above_its_enumeration_budget() -> None:
    """A group too large to enumerate exhaustively fails loudly, not silently.

    36 candidates with a cardinality of 8 has
    ``sum_{k=0}^{8} C(36, k) = 26,932,004`` feasible subsets, comfortably
    above :data:`MNL_EXHAUSTIVE_ENUMERATION_BUDGET`. B8 must refuse to
    fabricate a certificate for it rather than silently pass.
    """

    import numpy as np

    candidate_count, cardinality = 36, 8
    weights = np.linspace(0.1, 5.0, candidate_count)
    contributions = np.linspace(1.0, 20.0, candidate_count)

    with pytest.raises(ValueError, match="feasible subsets"):
        _mnl_bounded_optimum(weights, contributions, cardinality)
