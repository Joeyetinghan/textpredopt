"""Regression tests for B7's informational-only publication semantics."""

from __future__ import annotations

from textpredopt.conformance.cell import ConformanceCell
from textpredopt.conformance.checks import check_beats_floors, run_conformance_checks
from textpredopt.conformance.model import CheckStatus, ConformanceReport
from textpredopt.conformance.placeholders import SCAFFOLD_SENTINEL


def _cell(advantages: list[list[float]]) -> ConformanceCell:
    return ConformanceCell(
        name="b7_fixture",
        structure="mean_variance_portfolio",
        adapter="in_memory",
        datasheet={},
        measurements={
            "beats_floors": {
                "paired_advantages": {"trivial:equal_weight": advantages},
                "source_baseline_count": 0,
            }
        },
    )


def test_b7_failure_is_reported_but_never_blocks_publication() -> None:
    result = check_beats_floors(_cell([[0.0] * 10]))

    assert result.status is CheckStatus.FAIL
    assert result.gating is False
    assert result.to_dict()["gating"] is False
    report = ConformanceReport(
        cell_name="b7_fixture", scope="all", checks=(result,)
    )
    assert report.status is CheckStatus.PASS
    assert report.passed
    assert report.exit_code == 0


def test_b7_pass_also_records_informational_gating_flag() -> None:
    result = check_beats_floors(_cell([[1.0] * 10]))

    assert result.status is CheckStatus.PASS
    assert result.gating is False


def test_b7_scaffold_failure_is_informational_when_guarded() -> None:
    cell = ConformanceCell(
        name="b7_scaffold_fixture",
        structure="mean_variance_portfolio",
        adapter="in_memory",
        datasheet={
            "evaluation": {
                "trivial_policies": SCAFFOLD_SENTINEL,
                "source_baselines": [],
            }
        },
    )

    results = run_conformance_checks(cell)
    b7 = next(result for result in results if result.check_id == "B7")

    assert b7.status is CheckStatus.FAIL
    assert b7.gating is False
