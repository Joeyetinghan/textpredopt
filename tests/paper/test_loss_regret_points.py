"""Figure 1 points: Inventory and Fuel use the main results table precision, other tasks full precision."""
from __future__ import annotations

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("scipy")

import loss_regret_figure as lr  # noqa: E402


def _means(task: str, nt: tuple[float, float], tf: tuple[float, float]) -> dict:
    return {("boosted", task, "No-text"): nt, ("boosted", task, "TF-IDF"): tf}


def test_inventory_points_use_printed_precision() -> None:
    pts = lr.points(_means("inventory", (2.6912, 51.93), (2.7113, 54.21)))
    p = pts[0]
    assert p["loss_pct"] == pytest.approx(100 * (2.71 - 2.69) / 2.69)
    assert p["regret_pct"] == pytest.approx(100 * (54.2 - 51.9) / 51.9)


def test_full_precision_task_is_not_rounded() -> None:
    pts = lr.points(_means("assortment", (0.04694, 0.4551), (0.04796, 0.4011)))
    assert pts[0]["loss_pct"] == pytest.approx(100 * (0.04796 - 0.04694) / 0.04694)


def test_panel_order_matches_published_figure() -> None:
    assert lr.ORDER == ["inventory", "assortment", "patching", "portfolio", "fuel"]
