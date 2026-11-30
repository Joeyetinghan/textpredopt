"""Execute the minimal instance examples in docs/INSTANCE_CONTRACT.md.

The contract document is the one place a contributor is told what an adapter
must return. A document can be wrong; this test makes it expensive. Every
example is parsed out of the Markdown, built into an `Instance`, and pushed
through the structure it claims to satisfy.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import re
from typing import Any

import pytest

from textpredopt.harness.scaffold import STRUCTURE_TEMPLATES
from textpredopt.harness.schemas import Instance
from textpredopt.structures.budget_knapsack import BudgetKnapsackStructure
from textpredopt.structures.mean_variance_portfolio import (
    MeanVariancePortfolioStructure,
)
from textpredopt.structures.mnl_assortment import MnlAssortmentStructure
from textpredopt.structures.newsvendor_capacitated import (
    NewsvendorCapacitatedStructure,
)
from textpredopt.structures.scenarios import sku_params
from textpredopt.structures.threshold_act_wait import ThresholdActWaitStructure

CONTRACT_PATH = Path(__file__).resolve().parents[1] / "docs" / "INSTANCE_CONTRACT.md"

_EXAMPLE_PATTERN = re.compile(
    r"<!-- example: (?P<structure>[a-z_]+) -->\n```json\n(?P<payload>.*?)\n```",
    re.DOTALL,
)


def documented_examples() -> dict[str, dict[str, Any]]:
    """Return every labelled JSON example in the contract document."""

    text = CONTRACT_PATH.read_text(encoding="utf-8")
    examples: dict[str, dict[str, Any]] = {}
    for match in _EXAMPLE_PATTERN.finditer(text):
        structure = match.group("structure")
        assert structure not in examples, f"duplicate example for {structure}"
        examples[structure] = json.loads(match.group("payload"))
    return examples


EXAMPLES = documented_examples()


def _targets(instance: Instance) -> list[dict[str, Any]]:
    return list(instance.uncertainty_targets["sku_targets"])


def test_every_scaffoldable_structure_is_documented() -> None:
    """A structure the scaffold can generate must have a worked example."""

    assert set(EXAMPLES) == set(STRUCTURE_TEMPLATES)


@pytest.mark.parametrize("structure", sorted(EXAMPLES))
def test_example_satisfies_the_shared_instance_contract(structure: str) -> None:
    """The keys every cell needs, whatever its decision structure."""

    instance = Instance.from_dict(EXAMPLES[structure])
    assert instance.text_docs
    covariate_ids = {
        str(sku["sku_id"]) for sku in instance.structured_covariates["skus"]
    }
    target_ids = {str(target["sku_id"]) for target in _targets(instance)}
    assert covariate_ids == target_ids
    for target in _targets(instance):
        assert isinstance(target["realized_demand"], (int, float))
        assert set(target["oracle_quantiles"]) == {"q10", "q50", "q90"}
    context = instance.structured_covariates["context"]
    semantic = context["split_semantic"]
    assert isinstance(semantic, str) and semantic


def test_newsvendor_example_solves() -> None:
    """The documented newsvendor instance is feasible solver input."""

    instance = Instance.from_dict(EXAMPLES["newsvendor_capacitated"])
    structure = NewsvendorCapacitatedStructure()
    parameters = {
        "sku_params": sku_params(instance),
        "capacity": float(instance.optimization_metadata["capacity"]),
    }
    summaries = {
        str(target["sku_id"]): [
            (float(target["oracle_quantiles"]["q10"]), 0.25),
            (float(target["oracle_quantiles"]["q50"]), 0.50),
            (float(target["oracle_quantiles"]["q90"]), 0.25),
        ]
        for target in _targets(instance)
    }
    realized = {
        str(target["sku_id"]): float(target["realized_demand"])
        for target in _targets(instance)
    }
    solution = structure.oracle(summaries, parameters)
    trivial = structure.trivial_policy(parameters)
    achieved = structure.realized_objective(solution, realized, parameters)
    floor = structure.realized_objective(trivial, realized, parameters)
    assert achieved >= floor


def test_act_wait_example_solves() -> None:
    """The documented act-wait instance is feasible solver input."""

    instance = Instance.from_dict(EXAMPLES["threshold_act_wait"])
    structure = ThresholdActWaitStructure()
    parameters = {"sku_params": sku_params(instance)}
    realized = {
        str(target["sku_id"]): float(target["realized_risk_event"])
        for target in _targets(instance)
    }
    solution = structure.oracle(realized, parameters)
    trivial = structure.trivial_policy(parameters)
    achieved = structure.realized_objective(solution, realized, parameters)
    floor = structure.realized_objective(trivial, realized, parameters)
    assert achieved <= floor


def test_knapsack_example_solves() -> None:
    """The documented knapsack instance is feasible solver input.

    ``budget_fraction`` is supplied here rather than read from the instance,
    because the optimizer config owns it. The contract document says so.
    """

    instance = Instance.from_dict(EXAMPLES["budget_knapsack"])
    structure = BudgetKnapsackStructure()
    parameters: dict[str, Any] = {
        "sku_params": sku_params(instance),
        "budget_fraction": 1.0,
    }
    realized = {
        str(target["sku_id"]): float(target["realized_risk_event"])
        for target in _targets(instance)
    }
    solution = structure.oracle(realized, parameters)
    assert instance.optimization_metadata["coupling_key"]
    assert structure.realized_objective(solution, realized, parameters) >= 0.0


def test_portfolio_example_solves() -> None:
    """The documented portfolio instance carries a whole group's parameters.

    One instance is one asset, so the other assets in the group contribute no
    expected return here. That is enough to exercise every parameter key the
    structure reads.
    """

    instance = Instance.from_dict(EXAMPLES["mean_variance_portfolio"])
    metadata = instance.optimization_metadata
    structure = MeanVariancePortfolioStructure()
    parameters = {
        "assets": list(metadata["assets"]),
        "covariance": [list(row) for row in metadata["covariance"]],
        "previous_weights": dict(metadata["previous_weights"]),
        "position_limit": float(metadata["position_limit"]),
        "risk_aversion": float(metadata["risk_aversion"]),
        "turnover_cost": float(metadata["turnover_cost"]),
    }
    targets = _targets(instance)
    assert len(targets) == 1
    expected = {str(asset): 0.0 for asset in metadata["assets"]}
    expected[str(targets[0]["sku_id"])] = float(targets[0]["realized_demand"])
    solution = structure.solve(expected, parameters)
    assert set(solution.weights) == set(expected)
    assert structure.realized_objective(solution, expected, parameters) is not None
    assert metadata["coupling_key"]


def test_mnl_assortment_example_solves() -> None:
    """The documented assortment instance carries a whole event's parameters.

    One instance is one candidate product, so the group's other products carry
    no revenue here and the solver leaves them off the shelf. That is enough to
    exercise every parameter key the structure reads, and the group assembler
    itself is exercised on real groups by the generated provider tests and by
    ``tests/test_mnl_assortment.py``.
    """

    instance = Instance.from_dict(EXAMPLES["mnl_assortment"])
    metadata = instance.optimization_metadata
    structure = MnlAssortmentStructure()
    products = [str(product) for product in metadata["assets"]]
    targets = _targets(instance)
    assert len(targets) == 1
    own = str(targets[0]["sku_id"])
    assert own in products
    parameters: dict[str, Any] = {
        "assets": products,
        "revenues": {
            product: (float(metadata["revenue"]) if product == own else 0.0)
            for product in products
        },
        "prior_attractions": {
            product: (float(metadata["prior_attraction"]) if product == own else 0.0)
            for product in products
        },
        "cardinality": int(metadata["cardinality"]),
        "margin_rate": float(metadata["margin_rate"]),
    }
    realized = {
        product: (float(targets[0]["realized_demand"]) if product == own else 0.1)
        for product in products
    }
    solution = structure.oracle(realized, parameters)
    assert solution.assortment == (own,)
    achieved = structure.realized_objective(solution, realized, parameters)
    for policy, floor in structure.trivial_policies(parameters).items():
        assert len(floor.assortment) == int(metadata["cardinality"]), policy
        assert achieved >= structure.realized_objective(floor, realized, parameters)
    assert metadata["coupling_key"]


@pytest.mark.parametrize(
    "structure",
    [
        "newsvendor_capacitated",
        "threshold_act_wait",
        "budget_knapsack",
        "mnl_assortment",
    ],
)
def test_temporal_example_carries_a_parseable_anchor_date(structure: str) -> None:
    """B5 and B6 read the anchor date, so it has to be an ISO date string."""

    instance = Instance.from_dict(EXAMPLES[structure])
    anchor = instance.structured_covariates["context"]["anchor_date"]
    assert date.fromisoformat(str(anchor))


def test_portfolio_example_keeps_its_anchor_out_of_the_covariates() -> None:
    """The portfolio cell deliberately hides the anchor from the model."""

    instance = Instance.from_dict(EXAMPLES["mean_variance_portfolio"])
    assert "anchor_date" not in instance.structured_covariates["context"]
    anchor = instance.optimization_metadata["anchor_date"]
    assert date.fromisoformat(str(anchor))


def test_covariance_row_matches_the_full_matrix() -> None:
    """A row and a matrix must not disagree; the assembler accepts either."""

    metadata = EXAMPLES["mean_variance_portfolio"]["optimization_metadata"]
    assets = list(metadata["covariance_assets"])
    own_index = assets.index("asset_a")
    assert metadata["covariance_row"] == metadata["covariance"][own_index]
