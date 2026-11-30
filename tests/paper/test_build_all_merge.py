"""build_all merges a primary per-unit CSV with --extra-csv files through the collector checks."""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

import build_all as ba
import per_unit as pu
from paper_fixtures import synthetic_rows

PAPER_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "paper"


def test_merge_csv_combines_primary_and_extra(tmp_path: Path) -> None:
    rows = synthetic_rows()
    primary, extra, out = tmp_path / "base.csv", tmp_path / "extra.csv", tmp_path / "merged.csv"
    pu.write_rows(rows[:-1], primary)
    pu.write_rows(rows[-1:], extra)
    assert pu.merge_csv(primary, out, [extra]) == len(rows)
    data = pu.read_per_unit(out)
    last = rows[-1]
    assert last["unit"] in data[(last["task"], last["predictor"], last["method"])]


def test_merge_csv_rejects_duplicate_observation(tmp_path: Path) -> None:
    rows = synthetic_rows()
    primary, extra = tmp_path / "base.csv", tmp_path / "extra.csv"
    pu.write_rows(rows, primary)
    pu.write_rows(rows[:1], extra)
    with pytest.raises(ValueError, match="Duplicate"):
        pu.merge_csv(primary, tmp_path / "merged.csv", [extra])


def test_build_all_uses_extra_csv_with_csv_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = synthetic_rows()
    primary, extra, out = tmp_path / "base.csv", tmp_path / "extra.csv", tmp_path / "out"
    pu.write_rows(rows[:-1], primary)
    pu.write_rows(rows[-1:], extra)
    seen: list[Path] = []
    for mod in (ba.paired_stats, ba.median_loss_table, ba.main_results_table):
        monkeypatch.setattr(mod, "build", lambda path, _out, seen=seen: seen.append(Path(path)))
    monkeypatch.setitem(__import__("sys").modules, "forest_plot", None)
    ba.build_all(primary, out, [extra])
    assert seen == [out / "per_unit.csv"] * 3
    assert len(pu.read_per_unit(out / "per_unit.csv")[(rows[-1]["task"], rows[-1]["predictor"], rows[-1]["method"])]) == 10


@pytest.mark.parametrize("in_output", [False, True])
def test_build_all_csv_without_extra_is_used_directly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      in_output: bool) -> None:
    out = tmp_path / "out"
    out.mkdir()
    primary = out / "per_unit.csv" if in_output else tmp_path / "base.csv"
    pu.write_rows(synthetic_rows(), primary)
    before = primary.read_bytes()
    seen: list[Path] = []
    for mod in (ba.paired_stats, ba.median_loss_table, ba.main_results_table):
        monkeypatch.setattr(mod, "build", lambda path, _out, seen=seen: seen.append(Path(path)))
    monkeypatch.setitem(__import__("sys").modules, "forest_plot", None)
    ba.build_all(primary, out, [])
    assert seen == [primary] * 3
    assert primary.read_bytes() == before


@pytest.mark.parametrize("collision", ["primary", "merge-extra", "collect-extra"])
@pytest.mark.parametrize("symlink", [False, True])
def test_build_all_rejects_csv_inputs_at_output_path(tmp_path: Path, collision: str, symlink: bool) -> None:
    out = tmp_path / "out"
    out.mkdir()
    destination = out / "per_unit.csv"
    rows = synthetic_rows()
    pu.write_rows(rows[:1], destination)
    before = destination.read_bytes()
    conflicting_input = destination
    if symlink:
        conflicting_input = tmp_path / "alias.csv"
        conflicting_input.symlink_to(destination)
    primary, extra = tmp_path / "base.csv", tmp_path / "extra.csv"
    pu.write_rows(rows[1:2], primary)
    pu.write_rows(rows[2:3], extra)
    eval_dir = tmp_path / "evaluation"
    eval_dir.mkdir()
    source = {"primary": conflicting_input, "merge-extra": primary, "collect-extra": eval_dir}[collision]
    extras = [extra] if collision == "primary" else [extra, conflicting_input]

    with pytest.raises(ValueError, match="Input CSV .* resolves to the output per_unit.csv"):
        ba.build_all(source, out, extras)
    assert destination.read_bytes() == before


@pytest.mark.parametrize("builder", ["collect", "build_all"])
def test_missing_evaluation_directory_preserves_outputs(builder: str, tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    out = tmp_path / "output"
    out.mkdir()
    csv_path = out / "per_unit.csv"
    pu.write_rows(synthetic_rows()[:1], csv_path)
    (out / "main_results.tex").write_bytes(b"existing table\n")
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    if builder == "collect":
        args = [str(PAPER_SCRIPTS / "per_unit.py"), "collect", str(missing), str(csv_path)]
    else:
        args = [str(PAPER_SCRIPTS / "build_all.py"), str(missing), str(out)]
    result = subprocess.run([sys.executable, *args], capture_output=True, text=True)
    assert result.returncode != 0 and str(missing) in result.stderr
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_documented_quickstart_collects_supplement_from_existing_directory(tmp_path: Path) -> None:
    work = tmp_path / "quickstart"
    work.mkdir()
    source = work / "per_unit.csv"
    pu.write_rows([dict(task="inventory", predictor="linear", method="No-text", unit=7, loss=1, regret=2)], source)
    readme = (PAPER_SCRIPTS / "README.md").read_text(encoding="utf-8")
    blocks = [block.split("```")[0] for block in readme.split("```bash\n")[1:]]
    command, = (block for block in blocks if 'collect "$work" "$work/collected.csv"' in block)
    python = tmp_path / "python"
    python.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} \"$@\"\n", encoding="utf-8")
    python.chmod(0o755)
    env = dict(os.environ, TEXTPREDOPT_DATA=str(tmp_path), PATH=os.pathsep.join((str(tmp_path), os.environ["PATH"])))
    result = subprocess.run(["bash", "-ec", command], cwd=PAPER_SCRIPTS.parents[1], env=env, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert pu.read_per_unit(work / "collected.csv") == pu.read_per_unit(source)
