"""Generate a complete, runnable task-cell skeleton.

``python -m textpredopt.harness scaffold`` writes every file a new cell
owns: the three declaration files under ``tasks/<cell>/``, a dataset config, an
experiment config, an adapter stub under ``src/textpredopt/adapters/`` and a provider test under
``tests/``. It then registers the cell with its content hash.

Two properties are deliberate.

*The generated cell runs before it is correct.* The adapter stub returns a tiny
deterministic dataset that is valid for the chosen decision structure, so the
generated provider test passes on a fresh scaffold and a contributor edits
working code instead of writing a provider from a blank file.

*The generated cell is not admissible.* Every conformance declaration is the
sentinel the gate rejects, and the placeholder numbers are invented. The gate's
failing report is the to-do list.

The stub's provider name is not yet a key of ``PROVIDERS`` in
:mod:`textpredopt.harness.providers`. Registering it is one line, and the
scaffold prints it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from textpredopt.compat import dataclass
from textpredopt.conformance.placeholders import SCAFFOLD_SENTINEL
from textpredopt.harness.providers import PROVIDER_REGISTRY_FILE

#: Split sizes the generated dataset config declares. Small enough that the
#: generated provider test runs in well under a second, even for the portfolio
#: structure, which pairs instances into coupled groups.
SCAFFOLD_SPLIT_SIZES: dict[str, int] = {
    "train": 8,
    "val": 4,
    "test_id": 4,
    "test_ood_style": 4,
    "test_ood_regime": 4,
}

#: What each split is, as the dataset config declares it and as every generated
#: instance stamps into ``structured_covariates.context.split_semantic``. B6
#: fails a cell whose two spellings disagree.
SCAFFOLD_SPLIT_SEMANTICS: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "test_id": "test_id",
    "test_ood_style": "test_future",
    "test_ood_regime": "test_future",
}


@dataclass(frozen=True, slots=True)
class StructureTemplate:
    """Everything the generator needs that varies by decision structure."""

    structure_id: str
    module: str
    optimizer_config: str
    predictor_config: str
    summary: str
    provider_body: str
    test_body: str
    #: Module-level constants the generated adapter needs before its class.
    module_constants: str = ""
    #: Imports the generated provider test needs beyond the shared ones.
    test_imports: str = ""


@dataclass(frozen=True, slots=True)
class ScaffoldResult:
    """The files one scaffold run wrote, and how to finish the registration."""

    cell_name: str
    task_directory: Path
    written: tuple[Path, ...]
    registration_hint: str


_TEXT_DOC = '''            text_docs=[
                TextDocument(
                    doc_id=f"{self.dataset_id}-{split}-{index:03d}-note",
                    doc_type="placeholder_note",
                    text=(
                        "Placeholder text. Replace it with the documents a "
                        "decision-maker could actually have read at the anchor."
                    ),
                    metadata={"source": "scaffold", "anchor_date": anchor},
                )
            ],'''


_NEWSVENDOR_PROVIDER = '''    def build(self, split: str, seed: int) -> list[Instance]:
        """Return one deterministic placeholder split."""

        self.validate_split(split)
        count = int(self.split_sizes.get(split, 0))
        return [self._instance(split, index, seed) for index in range(count)]

    def _instance(self, split: str, index: int, seed: int) -> Instance:
        """Return one placeholder capacitated-newsvendor instance."""

        anchor = anchor_date(split, index)
        sku_id = f"sku_{index:03d}"
        demand = 10.0 + float((index * 7 + seed) % 11)
        return Instance(
            instance_id=f"{self.dataset_id}::{split}::{index:03d}",
            split=split,
''' + _TEXT_DOC + '''
            structured_covariates={
                "context": {
                    "task_type": "PLACEHOLDER_task_type",
                    "anchor_date": anchor,
                    "split_semantic": self.split_semantics[split],
                    "horizon_days": 7,
                },
                "skus": [
                    {"sku_id": sku_id, "category": "cat_1", "base_demand": demand},
                ],
            },
            semantic_targets_optional=None,
            uncertainty_targets={
                "sku_targets": [
                    {
                        "sku_id": sku_id,
                        "realized_demand": demand,
                        "oracle_quantiles": {
                            "q10": demand - 2.0,
                            "q50": demand,
                            "q90": demand + 2.0,
                        },
                    }
                ]
            },
            optimization_metadata={
                "optimizer_type": "newsvendor_capacitated",
                "capacity": 12.0,
                "sku_params": [
                    {
                        "sku_id": sku_id,
                        "sell_price": 10.0,
                        "unit_cost": 6.0,
                        "salvage_value": 2.0,
                    }
                ],
            },
        )
'''


_ACT_WAIT_PROVIDER = '''    def build(self, split: str, seed: int) -> list[Instance]:
        """Return one deterministic placeholder split."""

        self.validate_split(split)
        count = int(self.split_sizes.get(split, 0))
        return [self._instance(split, index, seed) for index in range(count)]

    def _instance(self, split: str, index: int, seed: int) -> Instance:
        """Return one placeholder threshold act-wait instance."""

        anchor = anchor_date(split, index)
        item_id = f"item_{index:03d}"
        event = float((index * 3 + seed) % 2)
        return Instance(
            instance_id=f"{self.dataset_id}::{split}::{index:03d}",
            split=split,
''' + _TEXT_DOC + '''
            structured_covariates={
                "context": {
                    "task_type": "PLACEHOLDER_task_type",
                    "anchor_date": anchor,
                    "split_semantic": self.split_semantics[split],
                    "horizon_days": 30,
                },
                "skus": [
                    {"sku_id": item_id, "severity_score": 5.0 + float(index % 5)},
                ],
            },
            semantic_targets_optional=None,
            uncertainty_targets={
                "sku_targets": [
                    {
                        "sku_id": item_id,
                        "realized_demand": event,
                        "realized_risk_event": event,
                        "oracle_quantiles": {"q10": event, "q50": event, "q90": event},
                    }
                ]
            },
            optimization_metadata={
                "optimizer_type": "threshold_act_wait",
                "sku_params": [
                    {
                        "sku_id": item_id,
                        "patch_cost": 15.0,
                        "wait_cost": 0.0,
                        "loss_if_exploited": 100.0,
                        "residual_loss_if_patched": 5.0,
                    }
                ],
            },
        )
'''


_KNAPSACK_PROVIDER = '''    def build(self, split: str, seed: int) -> list[Instance]:
        """Return one deterministic placeholder split."""

        self.validate_split(split)
        count = int(self.split_sizes.get(split, 0))
        return [self._instance(split, index, seed) for index in range(count)]

    def _instance(self, split: str, index: int, seed: int) -> Instance:
        """Return one placeholder budget-knapsack instance.

        Every instance in a split carries the same ``coupling_key``, so the
        whole split competes for one budget. A cell whose budget is periodic
        should key on the period instead.
        """

        anchor = anchor_date(split, index)
        item_id = f"item_{index:03d}"
        event = float((index * 3 + seed) % 2)
        return Instance(
            instance_id=f"{self.dataset_id}::{split}::{index:03d}",
            split=split,
''' + _TEXT_DOC + '''
            structured_covariates={
                "context": {
                    "task_type": "PLACEHOLDER_task_type",
                    "anchor_date": anchor,
                    "split_semantic": self.split_semantics[split],
                    "horizon_days": 30,
                },
                "skus": [
                    {"sku_id": item_id, "severity_score": 5.0 + float(index % 5)},
                ],
            },
            semantic_targets_optional=None,
            uncertainty_targets={
                "sku_targets": [
                    {
                        "sku_id": item_id,
                        "realized_demand": event,
                        "realized_risk_event": event,
                        "oracle_quantiles": {"q10": event, "q50": event, "q90": event},
                    }
                ]
            },
            optimization_metadata={
                "optimizer_type": "budget_knapsack",
                "coupling_key": split,
                "sku_params": [
                    {
                        "sku_id": item_id,
                        "patch_cost": 10.0 + float(index % 4),
                        "wait_cost": 0.0,
                        "loss_if_exploited": 100.0,
                        "residual_loss_if_patched": 5.0,
                    }
                ],
            },
        )
'''


_PORTFOLIO_CONSTANTS = '''
#: The assets one coupled portfolio holds. Replace them with the
#: investable universe the decision-maker actually chooses among.
ASSETS: tuple[str, ...] = ("asset_a", "asset_b")

#: Instances per coupled portfolio group.
ASSETS_PER_GROUP = len(ASSETS)

#: A placeholder positive-definite covariance over ``ASSETS``.
COVARIANCE: tuple[tuple[float, ...], ...] = (
    (4.0e-4, 1.0e-4),
    (1.0e-4, 5.0e-4),
)
'''


_ASSORTMENT_CONSTANTS = '''
#: The candidate products one coupled assortment chooses among. Replace them
#: with the products the decision-maker actually has to choose between.
PRODUCTS: tuple[str, ...] = ("product_a", "product_b", "product_c", "product_d")

#: Instances per coupled assortment group.
PRODUCTS_PER_GROUP = len(PRODUCTS)

#: Shelf slots the assortment may fill. Keep it below the candidate count, or
#: there is nothing to decide.
SHELF_SLOTS = 2

#: Placeholder listed revenue per sale, aligned with ``PRODUCTS``.
LIST_REVENUES: tuple[float, ...] = (24.0, 18.0, 12.0, 9.0)

#: Placeholder share of listed revenue the seller keeps.
MARGIN_RATE = 0.30
'''


_PORTFOLIO_PROVIDER = '''    def build(self, split: str, seed: int) -> list[Instance]:
        """Return one deterministic placeholder split.

        One instance is one asset on one decision date. ``ASSETS_PER_GROUP``
        consecutive instances share a ``coupling_key`` and are solved as one
        portfolio, so the split size is rounded down to a whole number of
        groups.
        """

        self.validate_split(split)
        groups = max(1, int(self.split_sizes.get(split, 0)) // ASSETS_PER_GROUP)
        return [
            self._instance(split, group, position, seed)
            for group in range(groups)
            for position in range(ASSETS_PER_GROUP)
        ]

    def _instance(
        self, split: str, group: int, position: int, seed: int
    ) -> Instance:
        """Return one placeholder mean-variance portfolio instance."""

        anchor = anchor_date(split, group)
        asset = ASSETS[position]
        excess_return = 0.001 * float(((group + position * 3 + seed) % 7) - 3)
        return Instance(
            instance_id=f"{self.dataset_id}::{split}::{anchor}::{asset}",
            split=split,
            text_docs=[
                TextDocument(
                    doc_id=f"{self.dataset_id}-{split}-{anchor}-{asset}-note",
                    doc_type="placeholder_note",
                    text=(
                        "Placeholder text. Replace it with the documents a "
                        "decision-maker could actually have read at the anchor."
                    ),
                    metadata={"source": "scaffold", "anchor_date": anchor},
                )
            ],
            structured_covariates={
                "context": {
                    "task_type": "PLACEHOLDER_task_type",
                    "split_semantic": self.split_semantics[split],
                    "horizon_days": 1,
                },
                "skus": [
                    {"sku_id": asset, "trailing_return": excess_return},
                ],
            },
            semantic_targets_optional=None,
            uncertainty_targets={
                "sku_targets": [
                    {
                        "sku_id": asset,
                        "realized_demand": excess_return,
                        "realized_return": excess_return,
                        "oracle_quantiles": {
                            "q10": excess_return,
                            "q50": excess_return,
                            "q90": excess_return,
                        },
                    }
                ]
            },
            optimization_metadata={
                "optimizer_type": "mean_variance_portfolio",
                # The anchor date stays out of structured_covariates because a
                # per-date coefficient fitted on one asset would leak the day's
                # realized market move onto every other asset quoted that day.
                "anchor_date": anchor,
                "coupling_key": anchor,
                "assets": list(ASSETS),
                "covariance_assets": list(ASSETS),
                "covariance": [list(row) for row in COVARIANCE],
                "covariance_row": list(COVARIANCE[position]),
                "previous_weights": {
                    name: 1.0 / len(ASSETS) for name in ASSETS
                },
                "previous_weight": 1.0 / len(ASSETS),
                "position_limit": 0.80,
                "risk_aversion": 5.0,
                "turnover_cost": 0.0010,
            },
        )
'''


_ASSORTMENT_PROVIDER = '''    def build(self, split: str, seed: int) -> list[Instance]:
        """Return one deterministic placeholder split.

        One instance is one candidate product in one decision period.
        ``PRODUCTS_PER_GROUP`` consecutive instances share a ``coupling_key``
        and are solved as one assortment, so the split size is rounded down to
        a whole number of groups.
        """

        self.validate_split(split)
        groups = max(1, int(self.split_sizes.get(split, 0)) // PRODUCTS_PER_GROUP)
        return [
            self._instance(split, group, position, seed)
            for group in range(groups)
            for position in range(PRODUCTS_PER_GROUP)
        ]

    def _instance(
        self, split: str, group: int, position: int, seed: int
    ) -> Instance:
        """Return one placeholder MNL assortment instance."""

        anchor = anchor_date(split, group)
        product = PRODUCTS[position]
        attraction = 0.20 + 0.15 * float((group + position * 3 + seed) % 5)
        prior = 0.20 + 0.15 * float((group + position * 3 + seed + 4) % 5)
        return Instance(
            instance_id=f"{self.dataset_id}::{split}::{anchor}::{product}",
            split=split,
            text_docs=[
                TextDocument(
                    doc_id=f"{self.dataset_id}-{split}-{anchor}-{product}-note",
                    doc_type="placeholder_note",
                    text=(
                        "Placeholder text. Replace it with the documents a "
                        "decision-maker could actually have read at the anchor."
                    ),
                    metadata={"source": "scaffold", "anchor_date": anchor},
                )
            ],
            structured_covariates={
                "context": {
                    "task_type": "PLACEHOLDER_task_type",
                    "anchor_date": anchor,
                    "split_semantic": self.split_semantics[split],
                    "horizon_days": 30,
                },
                "skus": [
                    {"sku_id": product, "prior_attraction": prior},
                ],
            },
            semantic_targets_optional=None,
            uncertainty_targets={
                "sku_targets": [
                    {
                        "sku_id": product,
                        "realized_demand": attraction,
                        "oracle_quantiles": {
                            "q10": attraction,
                            "q50": attraction,
                            "q90": attraction,
                        },
                    }
                ]
            },
            optimization_metadata={
                "optimizer_type": "mnl_assortment",
                "coupling_key": anchor,
                "assets": list(PRODUCTS),
                "cardinality": SHELF_SLOTS,
                "margin_rate": MARGIN_RATE,
                "revenue": LIST_REVENUES[position],
                "prior_attraction": prior,
            },
        )
'''


_NEWSVENDOR_TEST = '''def test_instances_solve_under_the_declared_structure() -> None:
    """Every placeholder instance is feasible input for the shipped solver."""

    for instance in _instances("test_id"):
        parameters = {
            "sku_params": sku_params(instance),
            "capacity": float(instance.optimization_metadata["capacity"]),
        }
        summaries = {
            target["sku_id"]: [
                (float(target["oracle_quantiles"]["q10"]), 0.25),
                (float(target["oracle_quantiles"]["q50"]), 0.50),
                (float(target["oracle_quantiles"]["q90"]), 0.25),
            ]
            for target in instance.uncertainty_targets["sku_targets"]
        }
        realized = {
            target["sku_id"]: float(target["realized_demand"])
            for target in instance.uncertainty_targets["sku_targets"]
        }
        solution = STRUCTURE.oracle(summaries, parameters)
        assert STRUCTURE.realized_objective(solution, realized, parameters) is not None
'''


_ACT_WAIT_TEST = '''def test_instances_solve_under_the_declared_structure() -> None:
    """Every placeholder instance is feasible input for the shipped solver."""

    for instance in _instances("test_id"):
        parameters = {"sku_params": sku_params(instance)}
        realized = {
            target["sku_id"]: float(target["realized_risk_event"])
            for target in instance.uncertainty_targets["sku_targets"]
        }
        solution = STRUCTURE.oracle(realized, parameters)
        assert STRUCTURE.realized_objective(solution, realized, parameters) is not None
'''


_KNAPSACK_TEST = '''def test_instances_solve_under_the_declared_structure() -> None:
    """The whole coupled group is feasible input for the shipped solver."""

    instances = _instances("test_id")
    parameters: dict[str, object] = {
        "sku_params": {
            item_id: item
            for instance in instances
            for item_id, item in sku_params(instance).items()
        },
        # budget_fraction is read from the optimizer config, not from
        # optimization_metadata; configs/optimizer/ holds the declared value.
        "budget_fraction": 0.10,
    }
    realized = {
        str(target["sku_id"]): float(target["realized_risk_event"])
        for instance in instances
        for target in instance.uncertainty_targets["sku_targets"]
    }
    solution = STRUCTURE.oracle(realized, parameters)
    assert STRUCTURE.realized_objective(solution, realized, parameters) is not None


def test_every_instance_declares_its_coupling_key() -> None:
    """A knapsack cell must say which instances share one budget."""

    for instance in _instances("test_id"):
        assert instance.optimization_metadata["coupling_key"]
'''


_PORTFOLIO_TEST = '''def test_instances_solve_under_the_declared_structure() -> None:
    """Every coupled group is feasible input for the shipped solver."""

    groups: dict[str, list[Instance]] = {}
    for instance in _instances("test_id"):
        key = str(instance.optimization_metadata["coupling_key"])
        groups.setdefault(key, []).append(instance)
    assert groups
    for group in groups.values():
        first = group[0].optimization_metadata
        parameters = {
            "assets": list(first["assets"]),
            "covariance": [list(row) for row in first["covariance"]],
            "previous_weights": dict(first["previous_weights"]),
            "position_limit": float(first["position_limit"]),
            "risk_aversion": float(first["risk_aversion"]),
            "turnover_cost": float(first["turnover_cost"]),
        }
        realized = {
            str(target["sku_id"]): float(target["realized_demand"])
            for instance in group
            for target in instance.uncertainty_targets["sku_targets"]
        }
        solution = STRUCTURE.oracle(realized, parameters)
        assert STRUCTURE.realized_objective(solution, realized, parameters) is not None
'''


_ASSORTMENT_TEST = '''def test_instances_solve_under_the_declared_structure() -> None:
    """Every coupled group is feasible input for the shipped solver."""

    groups: dict[str, list[Instance]] = {}
    for instance in _instances("test_id"):
        key = str(instance.optimization_metadata["coupling_key"])
        groups.setdefault(key, []).append(instance)
    assert groups
    for group in groups.values():
        parameters = assortment_group_parameters(group)
        realized = assortment_realized_attractions(group)
        solution = STRUCTURE.oracle(realized, parameters)
        assert len(solution.assortment) <= int(parameters["cardinality"])
        assert STRUCTURE.realized_objective(solution, realized, parameters) is not None


def test_every_instance_declares_its_coupling_key() -> None:
    """An assortment cell must say which products compete for one shelf."""

    for instance in _instances("test_id"):
        assert instance.optimization_metadata["coupling_key"]
'''


#: Every decision structure the scaffold can generate a valid placeholder for.
STRUCTURE_TEMPLATES: dict[str, StructureTemplate] = {
    "newsvendor_capacitated": StructureTemplate(
        structure_id="newsvendor_capacitated",
        module="textpredopt.structures.newsvendor_capacitated",
        optimizer_config="newsvendor_saa",
        predictor_config="quantile_torch",
        summary="shared-capacity continuous newsvendor",
        provider_body=_NEWSVENDOR_PROVIDER,
        test_body=_NEWSVENDOR_TEST,
        test_imports=(
            "from textpredopt.structures.scenarios import sku_params\n"
        ),
    ),
    "threshold_act_wait": StructureTemplate(
        structure_id="threshold_act_wait",
        module="textpredopt.structures.threshold_act_wait",
        optimizer_config="threshold_act_wait",
        predictor_config="quantile_torch",
        summary="independent binary act-or-wait decisions",
        provider_body=_ACT_WAIT_PROVIDER,
        test_body=_ACT_WAIT_TEST,
        test_imports=(
            "from textpredopt.structures.scenarios import sku_params\n"
        ),
    ),
    "budget_knapsack": StructureTemplate(
        structure_id="budget_knapsack",
        module="textpredopt.structures.budget_knapsack",
        optimizer_config="budget_knapsack",
        predictor_config="quantile_torch",
        summary="budget-coupled binary prioritization",
        provider_body=_KNAPSACK_PROVIDER,
        test_body=_KNAPSACK_TEST,
        test_imports=(
            "from textpredopt.structures.scenarios import sku_params\n"
        ),
    ),
    "mean_variance_portfolio": StructureTemplate(
        structure_id="mean_variance_portfolio",
        module="textpredopt.structures.mean_variance_portfolio",
        optimizer_config="mean_variance_portfolio",
        predictor_config="quantile_signed",
        summary="long-only continuous mean-variance portfolio",
        provider_body=_PORTFOLIO_PROVIDER,
        test_body=_PORTFOLIO_TEST,
        module_constants=_PORTFOLIO_CONSTANTS,
    ),
    "mnl_assortment": StructureTemplate(
        structure_id="mnl_assortment",
        module="textpredopt.structures.mnl_assortment",
        optimizer_config="mnl_assortment",
        predictor_config="quantile_torch",
        summary="cardinality-constrained MNL assortment",
        provider_body=_ASSORTMENT_PROVIDER,
        test_body=_ASSORTMENT_TEST,
        module_constants=_ASSORTMENT_CONSTANTS,
        test_imports=(
            "from textpredopt.structures.assortment_inputs import (\n"
            "    assortment_group_parameters,\n"
            "    assortment_realized_attractions,\n"
            ")\n"
        ),
    ),
}


def structure_names() -> list[str]:
    """Return every structure the scaffold can generate, in sorted order."""

    return sorted(STRUCTURE_TEMPLATES)


def _class_name(cell_name: str) -> str:
    return "".join(part.capitalize() for part in cell_name.split("_")) + "Provider"


def _json_document(payload: dict[str, Any]) -> str:
    return json.dumps(payload, indent=2) + "\n"


def dataset_config(cell_name: str, adapter: str) -> dict[str, Any]:
    """Return the generated dataset config for one scaffolded cell."""

    return {
        "provider": adapter,
        "dataset_id": cell_name,
        "split_sizes": dict(SCAFFOLD_SPLIT_SIZES),
        "split_semantics": dict(SCAFFOLD_SPLIT_SEMANTICS),
    }


def experiment_config(cell_name: str, template: StructureTemplate) -> dict[str, Any]:
    """Return the generated experiment config for one scaffolded cell."""

    return {
        "name": cell_name,
        "dataset": f"../dataset/{cell_name}.yaml",
        "extractor": "../extractor/structured_only.yaml",
        "predictor": f"../predictor/{template.predictor_config}.yaml",
        "optimizer": f"../optimizer/{template.optimizer_config}.yaml",
        "artifact_dir": f"artifacts/{cell_name}",
        "evaluation_splits": ["test_id"],
        "seed": 13,
    }


def adapter_module(cell_name: str, adapter: str, template: StructureTemplate) -> str:
    """Return the source of the generated adapter stub."""

    class_name = _class_name(cell_name)
    constants = template.module_constants
    return f'''"""Placeholder provider for the {cell_name} task cell.

Generated by ``python -m textpredopt.harness scaffold``. The instances it
returns are the right *shape* for the {template.structure_id} structure and are
deterministic given a seed, but every number in them is invented. Replace the
body of ``_instance`` with a real read of your corpus, then delete this
paragraph.

Registering this provider is one line. Add

    "{adapter}": build_{adapter},

to the ``PROVIDERS`` mapping in {PROVIDER_REGISTRY_FILE}, importing
``build_{adapter}`` from this module. Until then the harness and the
conformance gate report the provider name as unregistered.

The keys every instance must carry are listed, per structure, in
``docs/INSTANCE_CONTRACT.md``.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from textpredopt.adapters.base import BaseProvider
from textpredopt.compat import dataclass
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.harness.schemas import Instance, TextDocument

#: The name a dataset config's ``provider`` field uses for this adapter. The
#: task registry's ``adapter`` field must carry the same name.
PROVIDER_NAME = "{adapter}"

#: The first placeholder anchor date. Splits are laid out after one another in
#: time so a later split is genuinely later.
FIRST_ANCHOR = date(2020, 1, 6)

#: Days between the first anchor of one split and the first anchor of the next.
SPLIT_STRIDE_DAYS = 120
{constants}

def anchor_date(split: str, index: int) -> str:
    """Return a placeholder anchor date that no two splits share."""

    offset = VALID_SPLITS.index(split) * SPLIT_STRIDE_DAYS + index
    return (FIRST_ANCHOR + timedelta(days=offset)).isoformat()


@dataclass(slots=True)
class {class_name}(BaseProvider):
    """Deterministic placeholder instances.

    The decision structure is the {template.summary}.
    """

    dataset_id: str
    split_sizes: dict[str, int]
    split_semantics: dict[str, str]

{template.provider_body}

def build_{adapter}(dataset_config: dict[str, Any]) -> BaseProvider:
    """Construct this provider from a dataset config.

    This is the factory ``PROVIDERS`` maps ``PROVIDER_NAME`` to. Read every
    field the provider needs from ``dataset_config`` here, so that the config
    stays the whole description of the dataset.
    """

    return {class_name}(
        dataset_id=str(dataset_config["dataset_id"]),
        split_sizes=dict(dataset_config["split_sizes"]),
        split_semantics=dict(dataset_config["split_semantics"]),
    )
'''


def provider_test_module(
    cell_name: str, adapter: str, template: StructureTemplate
) -> str:
    """Return the source of the generated provider test."""

    return f'''"""Provider tests for the {cell_name} task cell.

Generated by ``python -m textpredopt.harness scaffold``. These tests hold
the adapter to the parts of the instance contract the harness relies on: the
provider is a pure function of its seed, every split is populated, and the
instances are feasible input for the {template.structure_id} structure. Keep
them passing while you replace the placeholder data.
"""

from __future__ import annotations

from pathlib import Path

from textpredopt.adapters.{cell_name} import PROVIDER_NAME, build_{adapter}
from textpredopt.harness.config import load_config
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.harness.schemas import Instance
{template.test_imports}from {template.module} import STRUCTURE

DATASET_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "dataset" / "{cell_name}.yaml"
)


def _instances(split: str) -> list[Instance]:
    return build_{adapter}(load_config(DATASET_CONFIG_PATH)).build(split, seed=13)


def test_dataset_config_selects_this_provider() -> None:
    """The config's provider name and the adapter's own name must agree."""

    assert load_config(DATASET_CONFIG_PATH)["provider"] == PROVIDER_NAME


def test_every_split_is_populated() -> None:
    """A split the config sizes must not come back empty."""

    for split in VALID_SPLITS:
        assert _instances(split), split


def test_provider_is_a_pure_function_of_its_seed() -> None:
    """Two builds at one seed must be identical instance for instance."""

    first = [instance.to_dict() for instance in _instances("train")]
    second = [instance.to_dict() for instance in _instances("train")]
    assert first == second


def test_split_semantics_agree_with_the_dataset_config() -> None:
    """B6 fails a cell whose stamped semantic differs from its declaration."""

    declared = load_config(DATASET_CONFIG_PATH)["split_semantics"]
    for split in VALID_SPLITS:
        for instance in _instances(split):
            context = instance.structured_covariates["context"]
            assert context["split_semantic"] == declared[split]


{template.test_body}'''


def cell_readme(cell_name: str, adapter: str, template: StructureTemplate) -> str:
    """Return the generated task README, including the remaining work."""

    return f"""# {cell_name}

Scaffolded, not admissible. Every conformance declaration is
`{SCAFFOLD_SENTINEL}`, the placeholder the gate rejects, and the adapter returns
invented numbers. Work through the failing gate report:
`python -m textpredopt.conformance {cell_name}`.

## Remaining work

1. Register the provider: add `"{adapter}": build_{adapter},` to `PROVIDERS` in
   `{PROVIDER_REGISTRY_FILE}`.
2. Replace the placeholder instances in `src/textpredopt/adapters/{cell_name}.py` with a real
   read of your corpus. `docs/INSTANCE_CONTRACT.md` lists every key the
   {template.structure_id} structure requires.
3. Fill in `configs/dataset/{cell_name}.yaml` with the paths and parameters your
   provider needs, staged under `${{TEXTPREDOPT_DATA}}`.
4. Add the extractor, predictor and optimizer configs this cell reuses to the
   cell's `content` list in the registry, then refresh hashes with
   `python -m textpredopt.harness registry --update-hashes`.
5. Replace every declaration in `conformance.json` with measured evidence.

## Decision context

## Decision structure

## Data and adapter

## Evaluation

## Conformance evidence
"""


def cell_datasheet(cell_name: str) -> str:
    """Return the required datasheet headings for a new task cell."""

    return (
        f"# Datasheet: {cell_name}\n\n"
        "## Summary\n\n"
        "## Provenance and construction\n\n"
        "## Decision anchor and outcomes\n\n"
        "## Intended use\n\n"
        "## Known limitations\n\n"
        "## Maintenance\n"
    )


def conformance_payload() -> dict[str, object]:
    """Return every required conformance declaration with rejected sentinels."""

    required = SCAFFOLD_SENTINEL
    return {
        "schema_version": "textpredopt_conformance_v1",
        "temporal": required,
        "decision_maker": {"justification": required, "citation": required},
        "evaluation_mass": {
            "kind": required,
            "minimum_decision_events_per_origin": required,
        },
        "non_degenerate_decision": {
            "evaluation_seeds": required,
            "split": required,
            "oracle_scenario_count": required,
            "trivial_policies": required,
        },
        "evaluation": {
            "multiseed_report": required,
            "evaluated_arm": required,
            "split": required,
            "trivial_policies": required,
            "source_baselines": required,
        },
        "feature_provenance": {
            "evaluated_extractor": required,
            "interactions": required,
            "features": required,
        },
        "split_integrity": required,
        "oracle_ceiling": {
            "evaluation_seeds": required,
            "split": required,
            "scenario_counts": required,
            "target_scenario_count": required,
            "relative_convergence_tolerance": required,
            "negative_regret_diagnostic_arms": required,
        },
        "effective_text_sample_size": {
            "split": required,
            "tuned_regularization_path": {"parameter": required, "values": required},
        },
        "seed_independence": {
            "split": required,
            "minimum_distinct_instance_fraction": required,
        },
        "pretraining_leakage": {
            "probe_arm": required,
            "reference_arm": "structured_only",
            "corpus_period": required,
            "extractor_cutoffs": required,
        },
    }


def write_cell_files(
    repository_root: Path, cell_name: str, adapter: str, template: StructureTemplate
) -> list[str]:
    """Write every generated file and return their repository-relative paths."""

    task_directory = repository_root / "tasks" / cell_name
    task_directory.mkdir(parents=True)
    documents: dict[str, str] = {
        f"tasks/{cell_name}/conformance.json": _json_document(conformance_payload()),
        f"tasks/{cell_name}/README.md": cell_readme(cell_name, adapter, template),
        f"tasks/{cell_name}/datasheet.md": cell_datasheet(cell_name),
        f"configs/dataset/{cell_name}.yaml": _json_document(
            dataset_config(cell_name, adapter)
        ),
        f"configs/experiment/{cell_name}.yaml": _json_document(
            experiment_config(cell_name, template)
        ),
        f"src/textpredopt/adapters/{cell_name}.py": adapter_module(cell_name, adapter, template),
        f"tests/test_{cell_name}_provider.py": provider_test_module(
            cell_name, adapter, template
        ),
    }
    for relative_name, text in documents.items():
        path = repository_root / relative_name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return sorted(documents)
