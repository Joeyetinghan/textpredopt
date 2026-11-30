"""Tests for task registration and shared decision-structure contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from textpredopt.harness.cli import list_registry, main, run_registered_cell
from textpredopt.harness.registry import compute_cell_hash, load_task_registry
from textpredopt.harness.reporting import (
    kendall_attainable_granularity,
    pairwise_ordering_flips,
    ranking_ci_status,
)
from textpredopt.structures.base import DecisionStructure
from textpredopt.structures.budget_knapsack import BudgetKnapsackStructure
from textpredopt.structures.newsvendor_capacitated import (
    NewsvendorCapacitatedStructure,
)
from textpredopt.structures.threshold_act_wait import ThresholdActWaitStructure


def test_versioned_registry_hashes_and_lists_registered_cells() -> None:
    registry = load_task_registry()
    assert registry.registry_version == "textpredopt-core-0.1.0"
    # The published cells keep their order; a new domain appends its cell after them.
    names = [cell.name for cell in registry.cells]
    assert names[:5] == [
        "demandshift_inventory_v2",
        "stocknet_portfolio",
        "amazon_assortment",
        "cyberpatch_knapsack",
        "timemmd_energy",
    ]
    assert len(names) == len(set(names))
    assert all(cell.content_hash.startswith("sha256:") for cell in registry.cells)
    listing = list_registry()
    assert "newsvendor_capacitated\tsynthetic_latent" in listing
    assert "mean_variance_portfolio\tmaterialized_instances" in listing
    assert "mnl_assortment\tmaterialized_instances" in listing
    assert "amazon_reviews" not in listing
    assert "cyberactwait" not in listing
    assert "timemmd_energy\tthreshold_act_wait\tmaterialized_instances" in listing
    assert "stocknet_act_wait" not in listing
    assert "stocknet_portfolio_knapsack" not in listing


def test_every_registered_cell_pins_its_conformance_evidence() -> None:
    """A cell's content hash must cover its own conformance evidence.

    docs/CONFORMANCE.md and .github/CONTRIBUTING.md both require that a cell's
    ``tasks/<cell>/conformance.json`` sit inside its registry content hash.
    The same holds for its README and datasheet: they are the authoritative,
    hand-written record a reader checks the declaration against. Leaving one
    out of ``content`` lets the file change without moving the hash that is
    supposed to catch it.
    """

    registry = load_task_registry()
    missing: dict[str, list[str]] = {}
    for cell in registry.cells:
        required = [
            f"tasks/{cell.name}/conformance.json",
            f"tasks/{cell.name}/README.md",
            f"tasks/{cell.name}/datasheet.md",
        ]
        absent = [path for path in required if path not in cell.content]
        if absent:
            missing[cell.name] = absent
    assert not missing, missing


def test_registry_rejects_unknown_cell() -> None:
    with pytest.raises(KeyError, match="Unknown task cell"):
        load_task_registry().cell("missing")


def test_registry_hash_update_ignores_content_list_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keep content ordering cosmetic while retaining byte-level sensitivity."""

    registry_directory = tmp_path / "registry"
    registry_directory.mkdir()
    (tmp_path / "first.txt").write_text("first", encoding="utf-8")
    (tmp_path / "second.txt").write_text("second", encoding="utf-8")
    registry_path = registry_directory / "textpredopt-core-0.1.0.yaml"
    cell = {
        "name": "ordered_cell",
        "structure": "structure",
        "adapter": "adapter",
        "experiment": "configs/experiment/ordered_cell.yaml",
        "content": ["second.txt", "first.txt"],
        "content_hash": "stale",
    }
    registry_path.write_text(
        json.dumps({"registry_version": registry_path.stem, "tasks": [cell]}),
        encoding="utf-8",
    )

    assert main(["--registry", str(registry_path), "registry", "--update-hashes"]) == 0
    assert "Updated hashes: ordered_cell" in capsys.readouterr().out
    updated = json.loads(registry_path.read_text(encoding="utf-8"))
    expected = updated["tasks"][0]["content_hash"]
    reordered = dict(updated["tasks"][0], content=["first.txt", "second.txt"])
    assert compute_cell_hash(reordered, registry_path) == expected

    (tmp_path / "first.txt").write_text("changed", encoding="utf-8")
    assert main(["--registry", str(registry_path), "registry", "--update-hashes"]) == 0
    assert "Updated hashes: ordered_cell" in capsys.readouterr().out
    assert load_task_registry(registry_path).cell("ordered_cell").content_hash != expected


def test_named_cell_runner_passes_versioned_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, object] = {}
    registry_path = tmp_path / "registry" / "textpredopt-core-0.1.0.yaml"
    registry_path.parent.mkdir()
    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(json.dumps({"provider": "synthetic_latent"}), encoding="utf-8")
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(json.dumps({"dataset": dataset.name}), encoding="utf-8")
    cell = {
        "name": "standalone_inventory",
        "structure": "newsvendor_capacitated",
        "adapter": "synthetic_latent",
        "experiment": experiment.name,
        "content": [experiment.name, dataset.name],
    }
    cell["content_hash"] = compute_cell_hash(cell, registry_path)
    registry_path.write_text(
        json.dumps({"registry_version": registry_path.stem, "tasks": [cell]}),
        encoding="utf-8",
    )

    def fake_run_pipeline(
        config_path: Path, *, task_identity: dict[str, str]
    ) -> str:
        captured["config_path"] = config_path
        captured["task_identity"] = task_identity
        return "ran"

    monkeypatch.setattr(
        "textpredopt.harness.cli.run_pipeline", fake_run_pipeline
    )
    assert run_registered_cell("standalone_inventory", registry_path) == "ran"
    assert captured["config_path"] == experiment
    assert captured["task_identity"]["registry_version"] == (
        "textpredopt-core-0.1.0"
    )
    assert captured["task_identity"]["content_hash"].startswith("sha256:")


@pytest.mark.parametrize("options", [
    ["--selection", "validation_regret"],
    ["--selection=validation_regret", "--selection", "validation_loss"],
])
def test_registered_run_rejects_conflicting_selection(options: list[str]) -> None:
    with pytest.raises(ValueError, match="require --selection validation_loss"):
        run_registered_cell("demandshift_inventory_v2", evaluate_args=options)


def test_structure_contract_handles_both_objective_orientations() -> None:
    newsvendor = NewsvendorCapacitatedStructure()
    act_wait = ThresholdActWaitStructure()
    budget = BudgetKnapsackStructure()
    assert isinstance(newsvendor, DecisionStructure)
    assert isinstance(act_wait, DecisionStructure)
    assert isinstance(budget, DecisionStructure)

    newsvendor_parameters = {
        "capacity": 10.0,
        "sku_params": {
            "sku": {"sell_price": 10.0, "unit_cost": 5.0, "salvage_value": 0.0}
        },
    }
    newsvendor_oracle = newsvendor.oracle(
        {"sku": [(5.0, 1.0)]}, newsvendor_parameters
    )
    newsvendor_trivial = newsvendor.trivial_policy(newsvendor_parameters)
    oracle_profit = newsvendor.realized_objective(
        newsvendor_oracle, {"sku": 5.0}, newsvendor_parameters
    )
    trivial_profit = newsvendor.realized_objective(
        newsvendor_trivial, {"sku": 5.0}, newsvendor_parameters
    )
    assert newsvendor.normalize_metric(
        achieved_value=oracle_profit,
        oracle_value=oracle_profit,
        trivial_value=trivial_profit,
    ) == 1.0

    act_wait_parameters = {
        "threshold_override": 1.1,
        "sku_params": {
            "item": {
                "patch_cost": 2.0,
                "wait_cost": 0.0,
                "loss_if_exploited": 10.0,
                "residual_loss_if_patched": 0.0,
            }
        }
    }
    act_wait_oracle = act_wait.oracle({"item": 1.0}, act_wait_parameters)
    assert act_wait.solve({"item": 1.0}, act_wait_parameters) == {"item": 0.0}
    assert act_wait_oracle == {"item": 1.0}
    act_wait_trivial = act_wait.trivial_policy(act_wait_parameters)
    oracle_cost = act_wait.realized_objective(
        act_wait_oracle, {"item": 1.0}, act_wait_parameters
    )
    trivial_cost = act_wait.realized_objective(
        act_wait_trivial, {"item": 1.0}, act_wait_parameters
    )
    assert act_wait.normalize_metric(
        achieved_value=oracle_cost,
        oracle_value=oracle_cost,
        trivial_value=trivial_cost,
    ) == 1.0


def test_ranking_resolution_is_explicit_below_eight_arms() -> None:
    assert kendall_attainable_granularity(5) == pytest.approx(0.2)
    assert ranking_ci_status(5) == (
        "insufficient arms to resolve (5 items; minimum 8)"
    )
    assert ranking_ci_status(8) == "computed"


def test_pairwise_ordering_flips_name_each_flipped_pair() -> None:
    flips = pairwise_ordering_flips(
        {
            "objective_a": {"alpha": 1.0, "beta": 2.0, "gamma": 3.0},
            "objective_b": {"alpha": 3.0, "beta": 2.0, "gamma": 1.0},
        }
    )
    assert flips["flip_count"] == 3
    assert [item["pair"] for item in flips["flipped_pairs"]] == [
        ["alpha", "beta"],
        ["alpha", "gamma"],
        ["beta", "gamma"],
    ]
    one = pairwise_ordering_flips({"objective": {"alpha": 1.0, "beta": 2.0}})
    assert one["status"] == "1 configuration, no flips measurable"


def test_legacy_hosted_module_alias_preserves_monkeypatch_boundary() -> None:
    import textpredopt.extraction.hosted as legacy
    import textpredopt.representations.hosted as canonical

    assert legacy is canonical


def test_registry_content_uses_only_source_and_input_files() -> None:
    for path in Path("registry").glob("*.yaml"):
        registry = load_task_registry(path)
        assert not registry.evidence
        assert all(not name.startswith(("artifacts/", "results/"))
                   for cell in registry.cells for name in cell.content)


def test_all_paper_cells_use_validation_prediction_loss() -> None:
    from textpredopt.pipeline.configuration import (
        DEFAULT_SELECTION,
        SCHEMAS,
        selection_criterion,
    )

    published_tasks = {"amazon", "cyberpatch", "demandshift", "stocknet", "timemmd"}
    cells = [cell for cell in load_task_registry().cells if cell.pipeline_task]
    assert {cell.pipeline_task for cell in cells} == set(SCHEMAS)
    for cell in cells:
        settings = cell.paper_config()
        key = "monthly_predictor" if cell.pipeline_task == "cyberpatch" else "predictor"
        assert settings[key]["selection"]["criterion"] == selection_criterion(DEFAULT_SELECTION) == "predictive"
        families = settings["predictor_families"]
        if cell.pipeline_task in published_tasks:
            assert families == ["linear", "boosted"]
        else:
            assert families and set(families) <= {"linear", "boosted"}


def test_every_relative_markdown_link_resolves() -> None:
    """A renamed file must not leave a dangling link behind.

    Renaming a document or a script is a routine change, and the reference to
    it usually sits in a file the rename never touched. Nothing else in the
    suite reads Markdown, so a broken link survived until a person happened to
    click it. This walks every tracked Markdown file and resolves every
    relative link and every in-document anchor.
    """

    import re
    import subprocess

    tracked = subprocess.run(
        ["git", "ls-files", "*.md"], capture_output=True, text=True, check=True
    ).stdout.split()
    broken: list[str] = []
    for name in tracked:
        path = Path(name)
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        slugs = {
            re.sub(r"[^a-z0-9\s-]", "", heading.lower()).strip().replace(" ", "-")
            for heading in re.findall(r"^#+\s+(.*)$", text, flags=re.MULTILINE)
        }
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if target.startswith(("http", "mailto:")):
                continue
            if target.startswith("#"):
                if target[1:] not in slugs:
                    broken.append(f"{name} -> {target}")
                continue
            if not (path.parent / target.split("#")[0]).exists():
                broken.append(f"{name} -> {target}")
    assert not broken, "dangling Markdown references: " + ", ".join(broken)
