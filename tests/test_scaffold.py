"""The scaffold must produce a cell that runs and a gate that reports.

A newcomer's first command is ``harness scaffold``. Two things have to be true
of what it writes: the generated provider test passes without edits, so there is
working code to modify rather than a blank file, and the conformance gate
reaches a verdict on the generated cell instead of raising, so the failing
report is a to-do list.

The whole exercise happens in a copy of the repository skeleton under
``tmp_path``. Nothing is scaffolded into the real tree.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from textpredopt.conformance.cli import main as conformance_main
from textpredopt.harness.cli import main as harness_main, scaffold_cell
from textpredopt.harness.providers import PROVIDER_REGISTRY_FILE, PROVIDERS
from textpredopt.harness.registry import load_task_registry
from textpredopt.harness.scaffold import STRUCTURE_TEMPLATES, structure_names

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_NAME = "textpredopt-core-0.1.0.yaml"

#: One scaffolded cell per supported structure, named after that structure.
SCAFFOLDED_CELLS = {
    structure: (f"scaffold_probe_{structure}", f"scaffold_probe_{structure}_provider")
    for structure in structure_names()
}


def _skeleton(root: Path) -> Path:
    """Copy the parts of the repository a scaffolded cell needs."""

    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(REPOSITORY_ROOT / "configs", root / "configs", ignore=ignore)
    shutil.copytree(REPOSITORY_ROOT / "src", root / "src", ignore=ignore)
    for directory in ("tasks", "tests", "registry"):
        (root / directory).mkdir()
    registry_path = root / "registry" / REGISTRY_NAME
    registry_path.write_text(
        json.dumps({"registry_version": registry_path.stem, "tasks": []}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    return registry_path


@pytest.fixture(scope="module")
def scaffolded_tree(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Scaffold one cell per structure into a throwaway repository skeleton."""

    root = tmp_path_factory.mktemp("scaffold_tree")
    registry_path = _skeleton(root)
    for structure, (cell, adapter) in SCAFFOLDED_CELLS.items():
        assert (
            harness_main(
                [
                    "--registry",
                    str(registry_path),
                    "scaffold",
                    cell,
                    "--structure",
                    structure,
                    "--adapter",
                    adapter,
                ]
            )
            == 0
        )
    return root, registry_path


def test_scaffold_supports_every_shipped_structure() -> None:
    """A structure with no template cannot be scaffolded, so name them all."""

    shipped = {
        "budget_knapsack",
        "mean_variance_portfolio",
        "mnl_assortment",
        "newsvendor_capacitated",
        "threshold_act_wait",
    }
    assert set(STRUCTURE_TEMPLATES) == shipped


@pytest.mark.parametrize("structure", sorted(SCAFFOLDED_CELLS))
def test_registered_content_names_exactly_the_files_that_exist(
    structure: str, scaffolded_tree: tuple[Path, Path]
) -> None:
    """Every path the registry declares was written, and nothing was missed."""

    root, registry_path = scaffolded_tree
    cell_name, adapter = SCAFFOLDED_CELLS[structure]
    cell = load_task_registry(registry_path).cell(cell_name)
    assert cell.structure == structure
    assert cell.adapter == adapter
    assert set(cell.content) == {
        f"src/textpredopt/adapters/{cell_name}.py",
        f"configs/dataset/{cell_name}.yaml",
        f"configs/experiment/{cell_name}.yaml",
        f"tasks/{cell_name}/README.md",
        f"tasks/{cell_name}/conformance.json",
        f"tasks/{cell_name}/datasheet.md",
        f"tests/test_{cell_name}_provider.py",
    }
    for relative_name in cell.content:
        assert (root / relative_name).is_file(), relative_name
    assert (root / cell.experiment).is_file()


@pytest.mark.parametrize("structure", sorted(SCAFFOLDED_CELLS))
def test_dataset_config_provider_matches_the_registered_adapter(
    structure: str, scaffolded_tree: tuple[Path, Path]
) -> None:
    """The registry's adapter and the dataset's provider are one fact."""

    root, _ = scaffolded_tree
    cell_name, adapter = SCAFFOLDED_CELLS[structure]
    config = json.loads(
        (root / "configs" / "dataset" / f"{cell_name}.yaml").read_text(encoding="utf-8")
    )
    assert config["provider"] == adapter
    assert adapter not in PROVIDERS


@pytest.mark.parametrize("structure", sorted(SCAFFOLDED_CELLS))
def test_gate_reaches_a_verdict_on_a_fresh_scaffold(
    structure: str,
    scaffolded_tree: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """FAIL with named placeholder fields, not an exception and not exit 2."""

    _, registry_path = scaffolded_tree
    cell_name, _ = SCAFFOLDED_CELLS[structure]
    exit_code = conformance_main(
        [cell_name, "--registry", str(registry_path), "--no-json"]
    )
    output = capsys.readouterr().out
    assert exit_code == 1, output
    assert f"Cell: {cell_name}    Gate: FAIL" in output
    assert f"tasks/{cell_name}/conformance.json" in output
    assert "__TEXTPREDOPT_REQUIRED__" in output
    for check_id in ("A1", "A2", "A3", "B5", "B6", "B7", "B8", "B9", "B10", "B11"):
        assert check_id in output
    assert "A4" not in output


def test_generated_provider_tests_pass(scaffolded_tree: tuple[Path, Path]) -> None:
    """Every generated test runs green in the scaffolded tree, unedited."""

    root, _ = scaffolded_tree
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src")]
    )
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "passed" in completed.stdout


def test_scaffold_refuses_an_already_registered_provider(tmp_path: Path) -> None:
    """Reusing a provider name would shadow the adapter the scaffold writes."""

    registry_path = _skeleton(tmp_path)
    with pytest.raises(ValueError) as raised:
        scaffold_cell(
            "reuse_probe",
            structure="newsvendor_capacitated",
            adapter="synthetic_latent",
            registry_path=registry_path,
        )
    assert PROVIDER_REGISTRY_FILE in str(raised.value)
    assert not (tmp_path / "tasks" / "reuse_probe").exists()


def test_scaffold_refuses_an_unknown_structure(tmp_path: Path) -> None:
    """A structure with no template cannot produce valid placeholder data."""

    registry_path = _skeleton(tmp_path)
    with pytest.raises(ValueError) as raised:
        scaffold_cell(
            "unknown_structure_probe",
            structure="not_a_structure",
            adapter="unknown_structure_probe_provider",
            registry_path=registry_path,
        )
    assert "newsvendor_capacitated" in str(raised.value)


def test_no_scaffolded_cell_was_left_in_the_real_tree() -> None:
    """The exercise above must not have touched the repository itself."""

    for cell_name, _ in SCAFFOLDED_CELLS.values():
        assert not (REPOSITORY_ROOT / "tasks" / cell_name).exists()
        assert not (REPOSITORY_ROOT / "src" / "textpredopt" / "adapters" / f"{cell_name}.py").exists()
        assert not (
            REPOSITORY_ROOT / "configs" / "dataset" / f"{cell_name}.yaml"
        ).exists()
    registered = {cell.name for cell in load_task_registry().cells}
    assert not registered & {cell for cell, _ in SCAFFOLDED_CELLS.values()}
