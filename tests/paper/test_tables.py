"""Tests for the per-unit collector, the paired-statistics tables and the other builders."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

import median_loss_table as mlt
import main_results_table as mrt
import paired_stats as pst
import per_unit as pu
from paper_fixtures import synthetic_rows
from textpredopt.pipeline.configuration import MODELS

PAPER_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "paper"


def test_collect_reads_driver_layout(tmp_path: Path) -> None:
    for model, arm in (("features", "notext"), ("gemma_e2b", "pred")):
        d = tmp_path / "results" / model / "inventory"
        d.mkdir(parents=True)
        rows = [{"family": "linear", "predictive": 1.0, "regret": 5.0},
                {"family": "hgb", "predictive": 2.0, "regret": 6.0}]
        (d / f"{arm}-s07.json").write_text(json.dumps({"rows": rows}))
    out = tmp_path / "per_unit.csv"
    assert pu.collect(tmp_path, out) == 4
    data = pu.read_per_unit(out)
    assert data[("inventory", "boosted", "Gemma-E2B-Pred")][7]["regret"] == 6.0
    assert ("inventory", "linear", "No-text") in data


def test_collect_uses_all_nine_patch_months(tmp_path: Path) -> None:
    source = tmp_path / "results" / "gemma_e2b" / "cyber"
    source.mkdir(parents=True)
    months = ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12", "2026-01", "2026-02"]
    for seed, month in enumerate(months, start=19):
        rows = [{"family": "linear", "predictive": 0.25, "regret": seed}]
        (source / f"pred-{seed}.json").write_text(json.dumps({"origin": month, "rows": rows}), encoding="utf-8")

    output = tmp_path / "per_unit.csv"
    assert pu.collect(tmp_path, output) == 9
    data = pu.read_per_unit(output)
    assert list(data[("patching", "linear", "Gemma-E2B-Pred")]) == months
    assert mrt.means(data)[("linear", "patching", "Gemma-E2B-Pred")] == (0.25, 23.0)


@pytest.mark.parametrize(("task", "canonical_task"), [("timemmd", "fuel"), ("stocknet", "portfolio")])
def test_collect_maps_driver_seeds_to_paper_periods(task: str, canonical_task: str, tmp_path: Path) -> None:
    source = tmp_path / "results" / "gemma_e2b" / task
    source.mkdir(parents=True)
    for seed in range(13, 23):
        rows = [{"family": "linear", "predictive": 0.25, "mae": 0.5, "regret": seed}]
        (source / f"pred-{seed}.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")

    output = tmp_path / "per_unit.csv"
    assert pu.collect(tmp_path, output) == 10
    periods = pu.read_per_unit(output)[(canonical_task, "linear", "Gemma-E2B-Pred")]
    assert [(unit, entry["regret"]) for unit, entry in periods.items()] == list(zip(range(1, 11), range(13, 23)))


@pytest.mark.parametrize(
    ("task", "filename_unit", "expected"),
    [("patching", "2025-06", "2025-06"), ("fuel", "o03", 3), ("portfolio", "10", 10), ("assortment", "s13", 13)],
)
def test_collect_keeps_canonical_periods(task: str, filename_unit: str, expected: int | str, tmp_path: Path) -> None:
    source = tmp_path / "results" / "features" / task
    source.mkdir(parents=True)
    rows = [{"family": "linear", "predictive": 0.25, "mae": 0.5, "regret": 1}]
    (source / f"notext-{filename_unit}.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")

    assert [row["unit"] for row in pu.collect_results(tmp_path)] == [expected]


@pytest.mark.parametrize(
    ("task", "filename_unit", "test_month"),
    [("patching", "19", None), ("patching", "2025-06", "2026-03"), ("fuel", "11", None),
     ("portfolio", "23", None), ("portfolio", "-1", None), ("assortment", "12", None), ("inventory", "39", None)],
)
def test_collect_rejects_out_of_range_periods(task: str, filename_unit: str, test_month: str | None,
                                             tmp_path: Path) -> None:
    source = tmp_path / "results" / "features" / task
    source.mkdir(parents=True)
    report = {"rows": [{"family": "linear", "predictive": 0.25, "mae": 0.5, "regret": 1}]}
    if test_month is not None:
        report["origin"] = test_month
    (source / f"notext-{filename_unit}.json").write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match=f"Unexpected test period .* for {task}"):
        pu.collect_results(tmp_path)


def test_collect_rejects_duplicates(tmp_path: Path) -> None:
    csv1 = tmp_path / "a.csv"
    pu.write_rows(synthetic_rows()[:1] * 2, csv1)
    try:
        pu.collect(tmp_path, tmp_path / "o.csv", [csv1])
    except ValueError as exc:
        assert "Duplicate" in str(exc)
    else:
        raise AssertionError("duplicate rows were accepted")


@pytest.mark.parametrize("field", ("selection_rule", "dataset_revision", "config_revision", "model_revision"))
def test_disjoint_periods_cannot_mix_provenance(field: str, tmp_path: Path) -> None:
    first = dict(task="inventory", predictor="linear", method="Gemma-E2B-Pred", unit=7,
                 loss=0.2, regret=3.0, selection_rule="validation_loss",
                 dataset_revision="fixture-v1", config_revision="config-v1", model_revision="model-v1")
    second = dict(first, unit=8)
    second[field] = "different"
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    pu.write_rows([first], a)
    pu.write_rows([second], b)
    with pytest.raises(ValueError, match=f"Mixed {field}"):
        pu.collect(tmp_path, tmp_path / "combined.csv", [a, b])
    pu.write_rows([first, second], a)
    with pytest.raises(ValueError, match=f"Mixed {field}"):
        pu.read_per_unit(a)


@pytest.mark.parametrize("second_sha", ["a" * 40, "b" * 40], ids=["same", "distinct"])
def test_collect_compares_bare_and_qualified_checkpoints(second_sha: str, tmp_path: Path) -> None:
    first, second, output = (tmp_path / name for name in ("first.csv", "second.csv", "per_unit.csv"))
    base = dict(task="inventory", predictor="linear", method="Gemma-E2B-Pred", loss=0.2, regret=3.0)
    first_sha = "a" * 40
    pu.write_rows([dict(base, unit=7, model_revision=first_sha)], first)
    pu.write_rows([dict(base, unit=8, model_revision=f"{MODELS['gemma_e2b']}@{second_sha}")], second)
    if second_sha != first_sha:
        with pytest.raises(ValueError, match="Mixed model_revision"):
            pu.collect(tmp_path, output, [first, second])
        assert not output.exists()
    else:
        assert pu.collect(tmp_path, output, [first, second]) == 2
        assert set(pu.read_per_unit(output)[("inventory", "linear", "Gemma-E2B-Pred")]) == {7, 8}


@pytest.mark.parametrize("unit", ["-7", "999-7"])
def test_csv_routes_reject_malformed_inventory_units(unit: str, tmp_path: Path) -> None:
    source = tmp_path / "supplemental.csv"
    pu.write_rows([dict(task="inventory", predictor="linear", method="No-text", unit=unit, loss=1, regret=1)], source)
    with pytest.raises(ValueError, match="Unrecognised unit"):
        pu.read_per_unit(source)
    result = subprocess.run([sys.executable, str(PAPER_SCRIPTS / "per_unit.py"), "collect", str(tmp_path),
                             str(tmp_path / "collected.csv"), "--extra-csv", str(source)],
                            capture_output=True, text=True)
    assert result.returncode != 0 and "Unrecognised unit" in result.stderr
    assert not (tmp_path / "collected.csv").exists()


def test_csv_routes_preserve_published_unit_formats(tmp_path: Path) -> None:
    units = [("inventory", "7", 7), ("assortment", "s13", 13), ("fuel", "o03", 3),
             ("patching", "2025-06", "2025-06")]
    source, output = tmp_path / "supplemental.csv", tmp_path / "collected.csv"
    pu.write_rows([dict(task=task, predictor="linear", method="No-text", unit=unit, loss=1, mae=2, regret=1)
                   for task, unit, _ in units], source)
    assert pu.collect(tmp_path, output, [source]) == len(units)
    direct = pu.read_per_unit(source)
    assert direct == pu.read_per_unit(output)
    for task, _, expected in units:
        assert list(direct[(task, "linear", "No-text")]) == [expected]


def test_missing_method_is_pending_and_enters_holm_at_one(per_unit_csv: Path, tmp_path: Path) -> None:
    res = pst.build(per_unit_csv, tmp_path)
    miss = res[("linear", "assortment", "GPT-6-Luna-Dec - No-text")]
    assert miss["status"] == "pending" and miss["p"] == 1.0
    ok = res[("linear", "assortment", "TF-IDF - No-text")]
    assert ok["status"] == "tested" and ok["n"] == 10 and ok["mean"] < 0
    assert ok["holm"] >= ok["p"]
    assert "pending" in (tmp_path / "appendix_stats.tex").read_text()
    assert (tmp_path / "dec_vs_pred.tex").exists() and (tmp_path / "single_family_m11.csv").exists()


def test_paired_means_match_construction(per_unit_csv: Path, tmp_path: Path) -> None:
    res = pst.build(per_unit_csv, tmp_path)
    mean_effect = sum(0.1 + 0.002 * (u % 4) for u in pu.UNITS["assortment"]) / 10
    assert abs(res[("boosted", "assortment", "TF-IDF - No-text")]["mean"] + mean_effect) < 1e-12


def test_main_results_table_marks_best_and_missing(per_unit_csv: Path, tmp_path: Path) -> None:
    mrt.build(per_unit_csv, tmp_path)
    text = (tmp_path / "main_results.tex").read_text()
    assert r"\textbf{" in text and "--" in text
    line = next(ln for ln in text.splitlines() if ln.startswith("No-text"))
    assert "0.0600" in line


def test_median_loss_table_has_rho_row(per_unit_csv: Path, tmp_path: Path) -> None:
    res = mlt.build(per_unit_csv, tmp_path)
    assert ("assortment", "linear", "TF-IDF") in res and ("assortment", "linear", "GPT-6-Luna-Dec") not in res
    text = (tmp_path / "appendix_median_loss.tex").read_text()
    assert "Spearman" in text and "n/a" in text


def test_collect_uses_same_median_loss_for_json_and_csv(tmp_path: Path) -> None:
    source = tmp_path / "results" / "features" / "amazon"
    source.mkdir(parents=True)
    report = source / "notext-s13.json"
    report.write_text(json.dumps({"rows": [{"family": "linear", "predictive": 9, "mae": 4, "regret": 1}]}))
    csv_path = tmp_path / "signals.csv"
    pu.write_rows([dict(task="stocknet", predictor="linear", method="No-text", unit=1,
                        loss=2, mae=4, regret=1)], csv_path)
    output = tmp_path / "per_unit.csv"
    assert pu.collect(tmp_path, output, [csv_path]) == 2
    data = pu.read_per_unit(output)
    assert data[("assortment", "linear", "No-text")][13]["loss"] == 2
    assert data[("portfolio", "linear", "No-text")][1]["loss"] == 2


@pytest.mark.parametrize(("task", "unit"), [("assortment", 13), ("portfolio", 1)])
@pytest.mark.parametrize(("loss", "accept"), [(9, False), (1 + 2e-9, False), (1, True), (1 + 5e-10, True)])
def test_csv_routes_enforce_median_pinball_loss(task: str, unit: int, loss: float, accept: bool, tmp_path: Path) -> None:
    source, output = tmp_path / "supplemental.csv", tmp_path / "collected.csv"
    key = (task, "linear", "No-text")
    pu.write_rows([dict(task=task, predictor="linear", method="No-text", unit=unit, mae=2, loss=loss, regret=1)], source)
    if accept:
        assert pu.collect(tmp_path, output, [source]) == 1
        assert pu.read_per_unit(source)[key][unit]["loss"] == pu.read_per_unit(output)[key][unit]["loss"] == 1
    else:
        with pytest.raises(ValueError, match="disagrees with median pinball loss"):
            pu.read_per_unit(source)
        with pytest.raises(ValueError, match="disagrees with median pinball loss"):
            pu.collect(tmp_path, output, [source])
        assert not output.exists()


def test_collect_requires_median_statistic(tmp_path: Path) -> None:
    import pytest

    source = tmp_path / "results" / "features" / "stocknet"
    source.mkdir(parents=True)
    report = source / "notext-01.json"
    report.write_text(json.dumps({"rows": [{"family": "linear", "predictive": 9, "regret": 1}]}))
    with pytest.raises(ValueError, match="median MAE"):
        pu.collect(tmp_path, tmp_path / "per_unit.csv")


@pytest.mark.parametrize("bad", ("nan", "inf"))
def test_nonfinite_metric_is_rejected_with_method_and_period(bad: str, tmp_path: Path) -> None:
    rows = [dict(task="patching", predictor="linear", method="No-text", unit=unit, loss=0.2, regret=1.0 + unit)
            for unit in range(1, 11)]
    rows[3]["regret"] = float(bad)
    path = tmp_path / "per_unit.csv"
    pu.write_rows(rows, path)
    with pytest.raises(ValueError, match=r"Nonfinite regret.*patching, linear, No-text.*unit 4"):
        pu.read_per_unit(path)


def test_paired_summary_rejects_nonfinite_differences() -> None:
    import numpy as np
    import paper_stats as ps

    d = np.arange(10, dtype=float)
    d[2] = np.nan
    with pytest.raises(ValueError, match="Nonfinite paired difference"):
        ps.paired_summary(d, ps.BLOCK_BOOTSTRAP)


def test_collect_rejects_duplicate_family_rows_in_one_file(tmp_path: Path) -> None:
    directory = tmp_path / "results" / "features" / "inventory"
    directory.mkdir(parents=True)
    rows = [{"family": "linear", "predictive": 1.0, "regret": 5.0},
            {"family": "linear", "predictive": 2.0, "regret": 6.0}]
    (directory / "notext-s07.json").write_text(json.dumps({"rows": rows}))
    with pytest.raises(ValueError, match="duplicate rows for family 'linear'"):
        pu.collect(tmp_path, tmp_path / "per_unit.csv")


def test_regret_selected_data_needs_an_ablation_label(tmp_path: Path) -> None:
    rows = [dict(task="fuel", predictor="linear", method="No-text", unit=unit, loss=0.2, regret=1.0,
                 selection_rule="validation_regret") for unit in range(1, 11)]
    path = tmp_path / "per_unit.csv"
    pu.write_rows(rows, path)
    with pytest.raises(ValueError, match="explicit ablation label"):
        pu.read_per_unit(path)
    with pytest.raises(ValueError, match="explicit ablation label"):
        mrt.build(path, tmp_path / "out")
    mrt.build(path, tmp_path / "out", ablation="regret-selected validation")
    assert "Ablation: regret-selected validation." in (tmp_path / "out" / "main_results.tex").read_text()


def test_inventory_direct_published_seed_coverage() -> None:
    key = ("inventory", "direct", "Gemma-31B-Direct")
    output_key = ("direct", "inventory", "Gemma-31B-Direct")
    rows = {i: {"loss": 2, "regret": 3} for i in range(7, 39) if i != 12}
    assert mrt.means({key: rows})[output_key] == (2, 3)
    assert "31/32" in mrt.render(mrt.means({key: rows}))
    rows[12] = {"loss": 34, "regret": 67}
    assert mrt.means({key: rows})[output_key] == (2, 3)
    assert mrt.means({key: rows}, published=False)[output_key] == (3, 5)
    del rows[7]
    assert mrt.means({key: rows})[output_key] == (None, None)
