"""Tests for the Time-MMD Energy provider contract and its anchoring rule."""

from __future__ import annotations

import math
from datetime import date

import pytest

from textpredopt.adapters.timemmd_energy import TimeMMDEnergyProvider
from textpredopt.adapters.timemmd_energy_preprocess import parse_date
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.harness.schemas import Instance
from textpredopt.structures.budget_knapsack import BudgetKnapsackStructure
from textpredopt.structures.scenarios import sku_params
from textpredopt.structures.threshold_act_wait import ThresholdActWaitStructure

FIXTURE_ROOT = "tests/fixtures/timemmd"
PREDS_SENTINEL = "SYNTHETIC_PREDS_TEXT_MUST_NOT_REACH_AN_INSTANCE"

#: The fixture reproduces the upstream 2011-12-19..2011-12-23 report row, whose
#: sentence states a price observed on 2011-12-26.
POST_WINDOW_INSTANCE_ID = "timemmd_energy::2011-12-26"


def _provider(**overrides: object) -> TimeMMDEnergyProvider:
    params: dict[str, object] = {
        "dataset_id": "timemmd_energy_tiny",
        "prices_path": f"{FIXTURE_ROOT}/numerical/Energy/Energy.csv",
        "report_path": f"{FIXTURE_ROOT}/textual/Energy/Energy_report.csv",
        "search_path": f"{FIXTURE_ROOT}/textual/Energy/Energy_search.csv",
        "split_sizes": {
            "train": 8,
            "val": 2,
            "test_id": 2,
            "test_ood_style": 2,
            "test_ood_regime": 2,
        },
        "label_observation_date": "2012-04-30",
        "lookback_weeks": 3,
    }
    params.update(overrides)
    return TimeMMDEnergyProvider(**params)  # type: ignore[arg-type]


def test_provider_emits_the_nine_series_instance_contract() -> None:
    instances = _provider().build("train", seed=13)

    assert len(instances) == 8
    for instance in instances:
        assert isinstance(instance, Instance)
        assert instance.semantic_targets_optional is None
        assert instance.text_docs
        skus = instance.structured_covariates["skus"]
        targets = instance.uncertainty_targets["sku_targets"]
        parameters = instance.optimization_metadata["sku_params"]
        assert len(skus) == len(targets) == len(parameters) == 9
        ids = [sku["sku_id"] for sku in skus]
        assert ids[0] == "us_national"
        assert len(set(ids)) == 9
        assert [target["sku_id"] for target in targets] == ids
        assert [item["sku_id"] for item in parameters] == ids
        for target, item in zip(targets, parameters):
            assert target["realized_demand"] in {0.0, 1.0}
            assert target["realized_risk_event"] in {0, 1}
            assert set(target["oracle_quantiles"].values()) == {
                target["realized_demand"]
            }
            assert item["patch_cost"] > 0.0
            assert item["wait_cost"] == 0.0
            assert item["loss_if_exploited"] > item["residual_loss_if_patched"] >= 0.0
        assert instance.optimization_metadata["optimizer_type"] == "threshold_act_wait"
        assert instance.optimization_metadata["text_provenance"] == "as_of_declared_window"
        assert 0.0 < instance.optimization_metadata["budget_fraction"] <= 1.0


def test_every_text_document_declares_window_provenance_and_omits_preds() -> None:
    for instances in _provider().build_all(seed=13).values():
        for instance in instances:
            for document in instance.text_docs:
                assert document.doc_type == "market_fact"
                assert document.metadata["text_provenance"] == "as_of_declared_window"
                assert document.metadata["window_start_date"]
                assert document.metadata["window_end_date"]
                assert document.metadata["source_file"].startswith("textual/Energy/")
                assert PREDS_SENTINEL not in document.text


def test_anchor_moves_to_the_latest_mentioned_date_and_target_follows_it() -> None:
    """The post-window fact is anchored on 2011-12-26, not on its window end."""

    by_id = {
        instance.instance_id: instance
        for instances in _provider().build_all(seed=13).values()
        for instance in instances
    }
    instance = by_id[POST_WINDOW_INSTANCE_ID]
    documents = {document.metadata["source"]: document for document in instance.text_docs}
    report = documents["timemmd_energy_report"]

    assert report.metadata["window_end_date"] == "2011-12-23"
    assert report.metadata["latest_mentioned_date"] == "2011-12-26"
    # The week the fact reveals is now the anchor week, so its price is an input.
    assert instance.structured_covariates["context"]["anchor_week_start"] == "2011-12-26"
    anchor = parse_date(instance.structured_covariates["context"]["anchor_date"])
    assert anchor is not None and anchor >= date(2011, 12, 26)
    # The target is the first observation strictly after the anchor.
    for target in instance.uncertainty_targets["sku_targets"]:
        target_end = parse_date(target["target_end"])
        assert target_end is not None and target_end > anchor


def test_no_covariate_or_target_precedes_or_follows_its_anchor_wrongly() -> None:
    for instances in _provider().build_all(seed=13).values():
        for instance in instances:
            context = instance.structured_covariates["context"]
            anchor = parse_date(context["anchor_date"])
            week_start = parse_date(context["anchor_week_start"])
            assert anchor is not None and week_start is not None
            assert week_start <= anchor
            for document in instance.text_docs:
                mentioned = parse_date(document.metadata["latest_mentioned_date"])
                if mentioned is not None:
                    assert mentioned <= anchor
            for target in instance.uncertainty_targets["sku_targets"]:
                assert parse_date(target["target_end"]) > anchor
                assert parse_date(target["target_end"]) <= date(2012, 4, 30)


def test_facts_beyond_the_lookahead_limit_are_dropped_and_counted() -> None:
    """A fact naming a date far past its window is discarded, not re-anchored."""

    provider = _provider()
    provider.build_all(seed=13)
    metadata = provider.build_metadata()

    assert metadata["facts_dropped_beyond_max_lookahead"] == 1
    assert metadata["facts_read"] == metadata["facts_assigned"] + 1
    assert metadata["max_lookahead_days"] == 7

    generous = _provider(max_lookahead_days=90)
    generous.build_all(seed=13)
    assert generous.build_metadata()["facts_dropped_beyond_max_lookahead"] == 0

    for instances in provider.build_all(seed=13).values():
        for instance in instances:
            for document in instance.text_docs:
                assert "February 20, 2012" not in document.text


def test_splits_are_disjoint_contiguous_and_chronologically_ordered() -> None:
    by_split = _provider().build_all(seed=13)

    seen: set[str] = set()
    previous_last: date | None = None
    for split in VALID_SPLITS:
        instances = by_split[split]
        assert instances, f"empty split: {split}"
        ids = [instance.instance_id for instance in instances]
        assert len(set(ids)) == len(ids)
        assert not seen & set(ids)
        seen.update(ids)
        anchors = [
            parse_date(instance.structured_covariates["context"]["anchor_date"])
            for instance in instances
        ]
        assert anchors == sorted(anchors)
        if previous_last is not None:
            assert anchors[0] > previous_last
        previous_last = anchors[-1]


def test_split_semantics_are_recorded_on_every_instance() -> None:
    expected = {
        "train": "train",
        "val": "validation",
        "test_id": "test_id",
        "test_ood_style": "test_id",
        "test_ood_regime": "test_future",
    }
    for split, instances in _provider().build_all(seed=13).items():
        for instance in instances:
            assert (
                instance.structured_covariates["context"]["split_semantic"]
                == expected[split]
            )


def test_rise_calibration_uses_only_the_training_window() -> None:
    """Costs come from a training-window statistic, so splits share them."""

    provider = _provider()
    by_split = provider.build_all(seed=13)
    metadata = provider.build_metadata()

    assert metadata["calibration_window"]["split"] == "train"
    train_anchors = [
        instance.structured_covariates["context"]["anchor_date"]
        for instance in by_split["train"]
    ]
    assert metadata["calibration_window"]["first_anchor_date"] == train_anchors[0]
    assert metadata["calibration_window"]["last_anchor_date"] == train_anchors[-1]

    losses = {
        instance.instance_id: {
            item["sku_id"]: item["loss_if_exploited"]
            for item in instance.optimization_metadata["sku_params"]
        }
        for instances in by_split.values()
        for instance in instances
    }
    reference = next(iter(losses.values()))
    assert all(value == reference for value in losses.values())


def test_sku_params_are_consumed_by_the_threshold_structure() -> None:
    instance = _provider().build("test_id", seed=13)[0]
    parameters = sku_params(instance)
    structure = ThresholdActWaitStructure()

    realized = {
        target["sku_id"]: float(target["realized_risk_event"])
        for target in instance.uncertainty_targets["sku_targets"]
    }
    predicted = {sku_id: 0.5 for sku_id in parameters}
    instance_parameters = {"sku_params": parameters}

    decision = structure.solve(predicted, instance_parameters)
    oracle = structure.oracle(realized, instance_parameters)
    trivial = structure.trivial_policy(instance_parameters)
    assert set(decision) == set(parameters)
    assert set(decision.values()) <= {0.0, 1.0}

    achieved_value = structure.realized_objective(decision, realized, instance_parameters)
    oracle_value = structure.realized_objective(oracle, realized, instance_parameters)
    trivial_value = structure.realized_objective(trivial, realized, instance_parameters)
    assert oracle_value <= achieved_value + 1e-9
    normalized = structure.normalize_metric(
        achieved_value=achieved_value,
        oracle_value=oracle_value,
        trivial_value=trivial_value,
    )
    assert normalized is None or -5.0 <= normalized <= 5.0


def test_sku_params_are_consumed_by_the_budget_knapsack_structure() -> None:
    """The nine series of one anchor week couple under a storage budget."""

    instance = _provider().build("test_id", seed=13)[0]
    parameters = sku_params(instance)
    instance_parameters = {
        "sku_params": parameters,
        "budget_fraction": float(instance.optimization_metadata["budget_fraction"]),
        "random_seed": 13,
    }
    structure = BudgetKnapsackStructure()
    realized = {
        target["sku_id"]: float(target["realized_risk_event"])
        for target in instance.uncertainty_targets["sku_targets"]
    }

    solution = structure.solve({sku_id: 0.5 for sku_id in parameters}, instance_parameters)
    assert set(solution.actions) == set(parameters)
    assert solution.patch_cost <= solution.budget + 1e-9

    oracle = structure.oracle(realized, instance_parameters)
    floors = structure.trivial_policies(instance_parameters)
    assert set(floors) == {"always_wait", "always_act", "random_selection_under_budget"}
    for plan in (solution, oracle, *floors.values()):
        assert set(plan.actions) == set(parameters)
        value = structure.realized_objective(plan, realized, instance_parameters)
        assert math.isfinite(value)
    assert structure.realized_objective(
        floors["always_wait"], realized, instance_parameters
    ) == 0.0
    normalized = structure.normalize_metric(
        achieved_value=structure.realized_objective(
            solution, realized, instance_parameters
        ),
        oracle_value=structure.realized_objective(oracle, realized, instance_parameters),
        trivial_value=structure.realized_objective(
            floors["always_wait"], realized, instance_parameters
        ),
    )
    assert normalized is None or math.isfinite(normalized)


def test_unknown_text_provenance_is_rejected() -> None:
    with pytest.raises(ValueError, match="text_provenance"):
        _provider(text_provenance="as_of_snapshot").build("train", seed=13)


def test_search_only_configuration_still_builds() -> None:
    """Report facts are optional; the search corpus alone covers every week."""

    instances = _provider(report_path=None).build("train", seed=13)
    assert len(instances) == 8
    for instance in instances:
        for document in instance.text_docs:
            assert document.metadata["source"] == "timemmd_energy_search"
