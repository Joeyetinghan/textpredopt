"""Forest plot percentages divide by No-text regret rounded as in the published figure."""
from __future__ import annotations

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("scipy")

import forest_plot as fp  # noqa: E402


def test_boosted_inventory_uses_table_precision() -> None:
    base = fp.base_regret("inventory", "boosted", 51.94221553010891)
    assert base == 51.9
    assert 2.246038802895434 * (100.0 / base) == pytest.approx(4.327628, abs=1e-6)


@pytest.mark.parametrize("task,raw,expected", [
    ("inventory", 52.8213, 52.82), ("assortment", 1.04518, 1.0452), ("patching", 713.0791, 713.08),
    ("portfolio", 0.0075312, 0.00753), ("fuel", 66.0587, 66.059)])
def test_linear_base_native_decimals(task: str, raw: float, expected: float) -> None:
    assert fp.base_regret(task, "linear", raw) == expected


@pytest.mark.parametrize("task,raw,expected", [
    ("inventory", 51.94, 51.9), ("assortment", 0.45512, 0.455), ("patching", 771.8, 772.0),
    ("portfolio", 0.0066412, 0.00664), ("fuel", 64.52, 64.5)])
def test_boosted_base_table_precision(task: str, raw: float, expected: float) -> None:
    assert fp.base_regret(task, "boosted", raw) == pytest.approx(expected, abs=1e-12)
