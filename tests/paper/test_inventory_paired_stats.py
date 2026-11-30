"""Printed Inventory results from archived per-seed evaluation values.

The fixture stores one regret value per seed for every Inventory row, using the validation-loss
selection. The boosted and linear No-text values, the TF-IDF values, the Gemma-E2B and larger
language-model values, the embedding values and the frontier-model values were copied from the
per-unit result files of the corresponding evaluation runs. Subtracting the No-text values from the
Gemma-E2B values reproduces both archived regret comparisons.
"""
from __future__ import annotations

import csv
from pathlib import Path

import paired_stats as pst
import per_unit as pu

FIXTURES = Path(__file__).parent / "fixtures"


def _inventory_rows() -> list[dict[str, str]]:
    rows = []
    with (FIXTURES / "inventory_paired_regret.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            unit = row.pop("unit")
            for column, regret in row.items():
                predictor, method = column.split("/", 1)
                rows.append(dict(task="inventory", predictor=predictor, method=method, unit=unit, regret=regret))
    return rows


def _comparator_rows() -> list[dict[str, str]]:
    with (FIXTURES / "inventory_paired_comparators.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_archived_inventory_paired_tables(tmp_path: Path) -> None:
    pu.write_rows(_inventory_rows() + _comparator_rows(), tmp_path / "per_unit.csv")
    pst.build(tmp_path / "per_unit.csv", tmp_path)

    appendix = (tmp_path / "appendix_stats.tex").read_text(encoding="utf-8")
    inventory = appendix.split(r"\midrule")[1]
    rows = [line.strip().removesuffix(r"\\").strip() for line in inventory.strip().splitlines()]
    assert rows == [
        r"Inventory & TF--IDF & 19.7 & [16.7, 22.7] & \textbf{$<$0.001} & 2.25 & [1.3, 3.19] & \textbf{$<$0.001}",
        r"& Granite-Emb & 15.9 & [13.8, 18.1] & \textbf{$<$0.001} & 3.27 & [2.32, 4.22] & \textbf{$<$0.001}",
        r"& EmbeddingGemma & 31.5 & [28.8, 34.5] & \textbf{$<$0.001} & 3.22 & [2.3, 4.15] & \textbf{$<$0.001}",
        r"& Gemma-E2B-Pred & 1.65 & [0.743, 2.51] & \textbf{0.003} & $-$4.51 & [$-$5.57, $-$3.48] & \textbf{$<$0.001}",
        r"& Gemma-E2B-Dec & 1.67 & [0.624, 2.68] & \textbf{0.004} & $-$4.22 & [$-$5.06, $-$3.36] & \textbf{$<$0.001}",
        r"& Gemma-E4B-Pred & 2.65 & [1.69, 3.57] & \textbf{$<$0.001} & $-$5.97 & [$-$7.1, $-$4.91] & \textbf{$<$0.001}",
        r"& Gemma-E4B-Dec & 2.48 & [1.48, 3.45] & \textbf{$<$0.001} & $-$5.69 & [$-$6.87, $-$4.6] & \textbf{$<$0.001}",
        r"& Gemma-31B-Pred & 2.99 & [2.1, 3.89] & \textbf{$<$0.001} & $-$11.8 & [$-$13.1, $-$10.7] & \textbf{$<$0.001}",
        r"& Gemma-31B-Dec & 3.34 & [2.36, 4.32] & \textbf{$<$0.001} & $-$12.3 & [$-$13.7, $-$11] & \textbf{$<$0.001}",
        r"& GPT-6-Luna-Pred & 2.99 & [1.9, 4.13] & \textbf{$<$0.001} & $-$11.8 & [$-$13.3, $-$10.5] & \textbf{$<$0.001}",
        r"& GPT-6-Luna-Dec & 2.98 & [1.96, 4.01] & \textbf{$<$0.001} & $-$12.1 & [$-$13.5, $-$10.8] & \textbf{$<$0.001}",
    ]
    dec_pred = (tmp_path / "dec_vs_pred.tex").read_text(encoding="utf-8")
    assert r"Inventory & 0.0256 & [$-$0.416, 0.475] & 0.286 & [$-$0.481, 1.07] \\" in dec_pred


def test_inventory_comparator_requires_all_seeds_when_supplied(tmp_path: Path) -> None:
    csv_path = tmp_path / "per_unit.csv"
    rows = _inventory_rows()
    pu.write_rows(rows, csv_path)
    data = pu.read_per_unit(csv_path)
    args = ("boosted", "inventory", "Granite-Emb", "No-text")
    shared = pst.contrast(data, *args)
    assert shared is not None
    assert [pst.num(shared[k]) for k in ("mean", "lo", "hi")] == ["3.23", "2.41", "4.05"]

    comparators = [r for r in _comparator_rows() if r["unit"] != "7"]
    pu.write_rows(rows + comparators, csv_path)
    assert pst.contrast(pu.read_per_unit(csv_path), *args) is None
