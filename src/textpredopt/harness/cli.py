"""Command-line entry point for listing and running registered task cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any, Sequence

from textpredopt.harness.providers import PROVIDER_REGISTRY_FILE, PROVIDERS
from textpredopt.harness.registry import (
    compute_cell_hash,
    default_registry_path,
    load_task_registry,
    update_registry_hashes,
)
from textpredopt.harness.runner import run_pipeline
from textpredopt.harness.scaffold import (
    STRUCTURE_TEMPLATES,
    ScaffoldResult,
    structure_names,
    write_cell_files,
)

_CELL_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")


def list_registry(registry_path: str | Path | None = None) -> str:
    """Return a stable human-readable listing of the selected registry."""

    registry = load_task_registry(registry_path)
    lines = [
        registry.registry_version,
        "cell\tstructure\tadapter\tcontent_hash",
    ]
    lines.extend(
        f"{cell.name}\t{cell.structure}\t{cell.adapter}\t{cell.content_hash}"
        for cell in registry.cells
    )
    return "\n".join(lines)


def run_registered_cell(
    cell_name: str, registry_path: str | Path | None = None, *, evaluate_args: Sequence[str] = (),
) -> Any:
    """Evaluate a paper cell, or run a standalone experiment through its runner."""

    registry = load_task_registry(registry_path)
    cell = registry.cell(cell_name)
    if cell.pipeline_task is not None:
        from textpredopt.pipeline.__main__ import main as pipeline_main
        from textpredopt.pipeline.configuration import DEFAULT_SELECTION

        settings = cell.paper_config()
        options = list(evaluate_args)
        if options[:1] == ["--"]:
            options.pop(0)
        for index, option in enumerate(options):
            if option == "--selection" and options[index + 1:index + 2] != [DEFAULT_SELECTION]:
                raise ValueError(f"Registered paper runs require --selection {DEFAULT_SELECTION}")
            if option.startswith("--selection=") and option.split("=", 1)[1] != DEFAULT_SELECTION:
                raise ValueError(f"Registered paper runs require --selection {DEFAULT_SELECTION}")
        return pipeline_main([
            "evaluate", "--seeds", *map(str, cell.seeds), "--predictors", *settings["predictor_families"],
            "--output", f"output/{cell.name}.csv", *options,
            "--task", cell.pipeline_task,
        ])
    if evaluate_args:
        raise ValueError("Evaluation options require a registered pipeline task")
    repository_root = registry.path.parent.parent
    experiment_path = repository_root / cell.experiment
    task_identity = {
        "registry_version": registry.registry_version,
        "cell": cell.name,
        "structure": cell.structure,
        "adapter": cell.adapter,
        "content_hash": cell.content_hash,
    }
    return run_pipeline(experiment_path, task_identity=task_identity)


def scaffold_cell(
    cell_name: str,
    *,
    structure: str,
    adapter: str,
    registry_path: str | Path | None = None,
) -> ScaffoldResult:
    """Create an explicitly incomplete task cell and register its content hash.

    Writes the three declaration files the cell owns, a dataset config, an
    experiment config, an adapter stub and a provider test, then adds the cell
    to the registry with a content hash over exactly those files. The generated
    provider is not yet a key of ``PROVIDERS``; registering it is the first item
    on the generated README's list.
    """

    if not _CELL_NAME_PATTERN.fullmatch(cell_name):
        raise ValueError("Cell name must be lowercase underscore-separated text")
    if not _CELL_NAME_PATTERN.fullmatch(adapter):
        raise ValueError("Adapter name must be lowercase underscore-separated text")
    template = STRUCTURE_TEMPLATES.get(structure)
    if template is None:
        raise ValueError(
            f"Unknown decision structure {structure!r}. The scaffold can generate "
            f"a valid placeholder dataset for: {', '.join(structure_names())}. "
            "To add a structure and its scaffold template, follow docs/ADD_TASK.md."
        )
    if adapter in PROVIDERS:
        raise ValueError(
            f"Provider {adapter!r} is already registered in "
            f"{PROVIDER_REGISTRY_FILE}. The scaffold writes a new adapter, so "
            f"--adapter must name a provider that does not exist yet. A cell "
            f"reusing an existing provider writes configs/dataset/{cell_name}.yaml "
            f"by hand against that provider's fields."
        )
    selected_registry = (
        Path(registry_path) if registry_path is not None else default_registry_path()
    )
    payload = json.loads(selected_registry.read_text(encoding="utf-8"))
    raw_cells = payload.get("tasks")
    if not isinstance(raw_cells, list):
        raise ValueError("Registry must contain a tasks list")
    if any(
        str(cell.get("name")) == cell_name
        for cell in raw_cells
        if isinstance(cell, dict)
    ):
        raise ValueError(f"Task cell {cell_name!r} is already registered")
    repository_root = selected_registry.resolve().parent.parent
    task_directory = repository_root / "tasks" / cell_name
    if task_directory.exists():
        raise FileExistsError(f"Task directory already exists: tasks/{cell_name}")
    for occupied in (
        f"configs/dataset/{cell_name}.yaml",
        f"configs/experiment/{cell_name}.yaml",
        f"src/textpredopt/adapters/{cell_name}.py",
        f"tests/test_{cell_name}_provider.py",
    ):
        if (repository_root / occupied).exists():
            raise FileExistsError(f"Scaffold would overwrite {occupied}")
    content = write_cell_files(repository_root, cell_name, adapter, template)
    raw_cell: dict[str, object] = {
        "name": cell_name,
        "structure": structure,
        "adapter": adapter,
        "experiment": f"configs/experiment/{cell_name}.yaml",
        "content": content,
    }
    raw_cell["content_hash"] = compute_cell_hash(raw_cell, selected_registry)
    raw_cells.append(raw_cell)
    selected_registry.write_text(
        json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return ScaffoldResult(
        cell_name=cell_name,
        task_directory=task_directory,
        written=tuple(repository_root / name for name in content),
        registration_hint=(
            f'Register the provider: add \'"{adapter}": build_{adapter},\' to '
            f"PROVIDERS in {PROVIDER_REGISTRY_FILE}, importing build_{adapter} "
            f"from textpredopt.adapters.{cell_name}."
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the registry and registered-cell command line."""
    parser = argparse.ArgumentParser(prog="textpredopt-harness")
    parser.add_argument("--registry", help="Path to a versioned task registry")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="List registered task cells")
    run_parser = subparsers.add_parser("run", help="Run one registered task cell")
    run_parser.add_argument("cell")
    run_parser.add_argument("evaluate_args", nargs=argparse.REMAINDER, help="Options for paper evaluation")
    scaffold_parser = subparsers.add_parser(
        "scaffold", help="Create an incomplete, rejected task-cell scaffold"
    )
    scaffold_parser.add_argument("cell_name")
    scaffold_parser.add_argument(
        "--structure",
        required=True,
        choices=structure_names(),
        help="Decision structure the generated placeholder data satisfies",
    )
    scaffold_parser.add_argument(
        "--adapter",
        required=True,
        help="New provider name, used by the dataset config and the registry",
    )
    registry_parser = subparsers.add_parser(
        "registry", help="Maintain registry hashes"
    )
    registry_parser.add_argument("--update-hashes", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list":
        print(list_registry(args.registry))
        return 0
    if args.command == "scaffold":
        result = scaffold_cell(
            args.cell_name,
            structure=args.structure,
            adapter=args.adapter,
            registry_path=args.registry,
        )
        for path in result.written:
            print(path)
        print(result.registration_hint)
        print(
            "Then read the gate's to-do list: "
            f"python -m textpredopt.conformance {result.cell_name}"
        )
        return 0
    if args.command == "registry":
        if not args.update_hashes:
            raise ValueError("registry requires --update-hashes")
        changed = update_registry_hashes(args.registry)
        if changed:
            print("Updated hashes: " + ", ".join(changed))
        else:
            print("Registry hashes already current")
        return 0
    status = run_registered_cell(args.cell, args.registry, evaluate_args=args.evaluate_args)
    return status if isinstance(status, int) else 0
