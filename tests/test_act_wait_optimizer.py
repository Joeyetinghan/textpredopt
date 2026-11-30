"""Tests for the act-or-wait optimizer."""

from __future__ import annotations

from textpredopt.benchmark.schemas import PredictionRecord
from textpredopt.optimization.act_wait import (
    choose_action,
    degenerate_policy_reason,
    expected_cost_for_action,
    oracle_action_for_realization,
    predicted_probability_from_record,
    realized_cost_for_action,
    solve_threshold_act_wait,
)


PARAMS = {
    "patch_cost": 20.0,
    "wait_cost": 0.0,
    "loss_if_exploited": 100.0,
    "residual_loss_if_patched": 0.0,
}


def test_predicted_probability_from_record_clips_q50() -> None:
    record = PredictionRecord(
        instance_id="i",
        sku_id="CVE-0000-20231234",
        predictor_id="p",
        quantiles={"q10": -1.0, "q50": 1.2, "q90": 2.0},
        split="test_id",
        seed=1,
    )
    assert predicted_probability_from_record(record) == 1.0


def test_act_wait_high_probability_acts() -> None:
    assert choose_action(probability=0.9, **PARAMS) == 1.0


def test_act_wait_low_probability_waits() -> None:
    assert choose_action(probability=0.1, **PARAMS) == 0.0


def test_act_wait_threshold_formula() -> None:
    assert choose_action(probability=0.21, **PARAMS) == 1.0
    assert choose_action(probability=0.19, **PARAMS) == 0.0


def test_realized_cost_for_positive_event() -> None:
    assert realized_cost_for_action(action=1.0, realized_event=1.0, **PARAMS) == 20.0
    assert realized_cost_for_action(action=0.0, realized_event=1.0, **PARAMS) == 100.0


def test_realized_cost_for_negative_event() -> None:
    assert realized_cost_for_action(action=1.0, realized_event=0.0, **PARAMS) == 20.0
    assert realized_cost_for_action(action=0.0, realized_event=0.0, **PARAMS) == 0.0


def test_oracle_action_for_realization() -> None:
    assert oracle_action_for_realization(realized_event=1.0, **PARAMS) == 1.0
    assert oracle_action_for_realization(realized_event=0.0, **PARAMS) == 0.0


def test_regret_is_nonnegative() -> None:
    action = choose_action(probability=0.19, **PARAMS)
    realized = realized_cost_for_action(action=action, realized_event=1.0, **PARAMS)
    oracle_action = oracle_action_for_realization(realized_event=1.0, **PARAMS)
    oracle = realized_cost_for_action(action=oracle_action, realized_event=1.0, **PARAMS)
    assert realized - oracle >= 0.0


def test_expected_cost_for_action() -> None:
    assert expected_cost_for_action(action=1.0, probability=0.5, **PARAMS) == 20.0
    assert expected_cost_for_action(action=0.0, probability=0.5, **PARAMS) == 50.0


def test_degenerate_policy_reason_flags_constant_policies() -> None:
    assert degenerate_policy_reason({"a": 0.0, "b": 0.0}) == "never_act"
    assert degenerate_policy_reason({"a": 1.0, "b": 1.0}) == "always_act"
    assert degenerate_policy_reason({"a": 1.0, "b": 0.0}) is None
    assert degenerate_policy_reason({}) is None


def test_never_acting_policy_is_flagged_for_a_compressed_risk_statistic() -> None:
    """A risk statistic pinned below every act threshold yields always-wait."""

    sku_params = {f"CVE-{index}": dict(PARAMS) for index in range(4)}
    compressed = {sku_id: 0.001 for sku_id in sku_params}
    actions = solve_threshold_act_wait(
        sku_params=sku_params, predicted_probabilities=compressed
    )
    assert degenerate_policy_reason(actions) == "never_act"
