"""Cell resolution and evidence loading for conformance checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from textpredopt.compat import dataclass, field
from textpredopt.harness.config import load_config, resolve_relative_path
from textpredopt.harness.multiseed_schema import MultiSeedReport
from textpredopt.harness.registry import TaskCell, load_task_registry
from textpredopt.harness.runner import build_provider
from textpredopt.harness.schemas import Instance


@dataclass(slots=True)
class ConformanceCell:
    """Resolved declarations, data, and measurements for one task cell."""

    name: str
    structure: str
    adapter: str
    datasheet: dict[str, Any]
    instances_by_split: dict[str, list[Instance]] = field(default_factory=dict)
    multiseed_report: MultiSeedReport | None = None
    dataset_config: dict[str, Any] | None = None
    optimizer_config: dict[str, Any] | None = None
    evaluated_extractor_config: dict[str, Any] | None = None
    measurements: dict[str, Any] = field(default_factory=dict)
    repository_root: Path | None = None
    load_issues: list[str] = field(default_factory=list)
    _instances_by_seed: dict[int, dict[str, list[Instance]]] = field(
        default_factory=dict, repr=False
    )
    _solution_cache: dict[tuple[int, str, int], Any] = field(
        default_factory=dict, repr=False
    )

    def instances_for_seed(self, seed: int) -> dict[str, list[Instance]]:
        """Build a deterministic data realization without writing artifacts."""

        if seed in self._instances_by_seed:
            return self._instances_by_seed[seed]
        if self.dataset_config is None:
            if self.instances_by_split:
                return self.instances_by_split
            raise RuntimeError("No dataset config or in-memory instances are available")
        provider = build_provider(self.dataset_config)
        built = provider.build_all(seed=int(seed))
        self._instances_by_seed[seed] = built
        return built


CellLike = str | TaskCell | ConformanceCell


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def resolve_cell(
    cell: CellLike, *, registry_path: str | Path | None = None
) -> ConformanceCell:
    """Resolve a public cell argument through the versioned task registry."""

    if isinstance(cell, ConformanceCell):
        return cell
    registry = load_task_registry(registry_path)
    task = registry.cell(cell if isinstance(cell, str) else cell.name)
    root = registry.path.parent.parent
    datasheet_path = root / "tasks" / task.name / "conformance.json"
    issues: list[str] = []
    if datasheet_path.is_file():
        try:
            datasheet = _read_json(datasheet_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            datasheet = {}
            issues.append(f"Could not load datasheet {datasheet_path}: {exc}")
    else:
        datasheet = {}
        issues.append(f"Missing required datasheet: {datasheet_path}")

    experiment_path = root / task.experiment
    dataset_config: dict[str, Any] | None = None
    optimizer_config: dict[str, Any] | None = None
    extractor_config: dict[str, Any] | None = None
    instances: dict[str, list[Instance]] = {}
    try:
        experiment = load_config(experiment_path)
        dataset_config = load_config(
            resolve_relative_path(experiment_path, experiment["dataset"])
        )
        optimizer_config = load_config(
            resolve_relative_path(experiment_path, experiment["optimizer"])
        )
        base_seed = int(experiment["seed"])
        instances = build_provider(dataset_config).build_all(seed=base_seed)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        issues.append(f"Could not materialize registered instances: {exc}")

    feature_section = datasheet.get("feature_provenance", {})
    extractor_name = (
        feature_section.get("evaluated_extractor")
        if isinstance(feature_section, Mapping)
        else None
    )
    if isinstance(extractor_name, str) and extractor_name.strip():
        try:
            extractor_config = load_config(root / extractor_name)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            issues.append(f"Could not load evaluated extractor {extractor_name}: {exc}")

    report: MultiSeedReport | None = None
    evaluation = datasheet.get("evaluation", {})
    report_name = (
        evaluation.get("multiseed_report")
        if isinstance(evaluation, Mapping)
        else None
    )
    if isinstance(report_name, str) and report_name.strip():
        try:
            report = MultiSeedReport.from_dict(_read_json(root / report_name))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            issues.append(f"Could not load multiseed report {report_name}: {exc}")

    resolved = ConformanceCell(
        name=task.name,
        structure=task.structure,
        adapter=task.adapter,
        datasheet=datasheet,
        instances_by_split=instances,
        multiseed_report=report,
        dataset_config=dataset_config,
        optimizer_config=optimizer_config,
        evaluated_extractor_config=extractor_config,
        repository_root=root,
        load_issues=issues,
    )
    if instances:
        try:
            experiment = load_config(experiment_path)
            resolved._instances_by_seed[int(experiment["seed"])] = instances
        except (OSError, KeyError, TypeError, ValueError):
            pass
    return resolved
