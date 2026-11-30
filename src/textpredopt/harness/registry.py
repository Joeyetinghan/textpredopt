"""Versioned task-cell registry loading and content verification.

A cell's ``adapter`` field names the provider it runs through. It is the
same name as the ``provider`` field of the dataset config the cell's
experiment points at, and :func:`load_task_registry` refuses a registry
whose two spellings disagree. The mapping from that name to an adapter
lives in :mod:`textpredopt.harness.providers`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from textpredopt.compat import dataclass
from textpredopt.harness.providers import check_cell_adapter
from textpredopt.pipeline.configuration import SCHEMAS, config

PIPELINE_CONFIGS = Path("src/textpredopt/pipeline/configs")


@dataclass(frozen=True, slots=True)
class TaskCell:
    """One registered structure-by-domain benchmark cell."""

    name: str
    structure: str
    adapter: str
    experiment: str
    content: tuple[str, ...]
    content_hash: str
    pipeline_task: str | None = None
    seeds: tuple[int, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the registry fields used by callers."""
        payload: dict[str, Any] = {
            "name": self.name,
            "structure": self.structure,
            "adapter": self.adapter,
            "experiment": self.experiment,
            "content": list(self.content),
            "content_hash": self.content_hash,
        }
        if self.pipeline_task is not None:
            payload.update(pipeline_task=self.pipeline_task, seeds=list(self.seeds))
        return payload

    def paper_config(self) -> dict[str, Any]:
        """Return the same packaged task config the paper evaluator loads."""
        if self.pipeline_task is None:
            raise ValueError(f"{self.name} is a historical or standalone experiment")
        return config(self.pipeline_task)


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    """A cross-cell result the documentation cites, pinned by content hash.

    A sweep spans several cells or several objectives, so it belongs to no
    single cell's content list and cell hashing never reached it.  Recording it
    here puts the artifacts behind the shift, objective and structure findings
    under the same integrity rule as everything else.
    """

    name: str
    description: str
    content: tuple[str, ...]
    content_hash: str


@dataclass(frozen=True, slots=True)
class TaskRegistry:
    """An immutable, named set of task cells and the evidence they support."""

    registry_version: str
    cells: tuple[TaskCell, ...]
    path: Path
    evidence: tuple[EvidenceRecord, ...] = ()

    def cell(self, name: str) -> TaskCell:
        matches = [cell for cell in self.cells if cell.name == name]
        if not matches:
            available = ", ".join(cell.name for cell in self.cells)
            raise KeyError(f"Unknown task cell {name!r}; available: {available}")
        return matches[0]


def default_registry_path() -> Path:
    """Return the source-tree default, preferring the current checkout."""

    registry_file = Path("configs/textpredopt-core-0.1.0.yaml")
    checkout_candidate = Path.cwd() / registry_file
    if checkout_candidate.exists():
        return checkout_candidate
    return Path(__file__).resolve().parents[3] / registry_file


def _hash_declared_content(
    descriptor: dict[str, Any], content: list[str], repository_root: Path
) -> str:
    """Hash a descriptor and the bytes of every file it declares."""

    hasher = hashlib.sha256(
        json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    for relative_name in content:
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Registry content path must stay in the repository: {relative_name}")
        content_path = repository_root / relative_path
        if not content_path.is_file():
            raise FileNotFoundError(f"Registry content file does not exist: {content_path}")
        hasher.update(b"\0")
        hasher.update(relative_path.as_posix().encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(content_path.read_bytes())
    return f"sha256:{hasher.hexdigest()}"


def _sorted_unique_content(payload: dict[str, Any], subject: str) -> list[str]:
    """Return a payload's content paths, sorted, rejecting repeats."""

    content = sorted(str(value) for value in payload["content"])
    if len(content) != len(set(content)):
        raise ValueError(f"Registry content paths must be unique within a {subject}")
    return content


def compute_cell_hash(cell_payload: dict[str, Any], registry_path: str | Path) -> str:
    """Hash a cell descriptor and declared file bytes, ignoring list order."""

    repository_root = Path(registry_path).resolve().parent.parent
    content = _sorted_unique_content(cell_payload, "cell")
    descriptor = {
        key: cell_payload[key]
        for key in ("name", "structure", "adapter", "experiment")
    }
    descriptor["content"] = content
    if "pipeline_task" in cell_payload:
        descriptor.update(pipeline_task=cell_payload["pipeline_task"], seeds=cell_payload["seeds"])
    return _hash_declared_content(descriptor, content, repository_root)


def compute_evidence_hash(payload: dict[str, Any], registry_path: str | Path) -> str:
    """Hash one evidence record and the artifacts it declares.

    Cross-cell sweeps -- the distribution-shift, objective-sensitivity and
    structure-sensitivity results -- are cited by the documentation but belong
    to no single cell, so cell hashing never covered them and nothing detected
    if one drifted.  An evidence record pins them by the same rule.
    """

    repository_root = Path(registry_path).resolve().parent.parent
    content = _sorted_unique_content(payload, "evidence record")
    descriptor = {"name": str(payload["name"]), "content": content}
    return _hash_declared_content(descriptor, content, repository_root)


def update_registry_hashes(path: str | Path | None = None) -> list[str]:
    """Recompute every registry hash, writing the registry and returning changes."""

    registry_path = Path(path) if path is not None else default_registry_path()
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    raw_cells = payload.get("tasks")
    if not isinstance(raw_cells, list):
        raise ValueError("Registry must contain a tasks list")
    changed: list[str] = []
    for cell in raw_cells:
        if not isinstance(cell, dict):
            raise ValueError("Registry tasks must be objects")
        computed = compute_cell_hash(cell, registry_path)
        if cell.get("content_hash") != computed:
            cell["content_hash"] = computed
            changed.append(str(cell.get("name", "<unnamed>")))
    for record in payload.get("evidence", []):
        if not isinstance(record, dict):
            raise ValueError("Registry evidence records must be objects")
        computed = compute_evidence_hash(record, registry_path)
        if record.get("content_hash") != computed:
            record["content_hash"] = computed
            changed.append(f"evidence:{record.get('name', '<unnamed>')}")
    if changed:
        registry_path.write_text(
            json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8"
        )
    return changed


def load_task_registry(
    path: str | Path | None = None, *, verify_hashes: bool = True
) -> TaskRegistry:
    """Load a JSON-form YAML registry and optionally verify every cell hash."""

    registry_path = Path(path) if path is not None else default_registry_path()
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    registry_version = str(payload["registry_version"])
    if registry_version != registry_path.stem:
        raise ValueError(
            "Registry version must match its filename: "
            f"{registry_version!r} != {registry_path.stem!r}"
        )
    raw_cells = payload.get("tasks")
    if not isinstance(raw_cells, list) or not raw_cells:
        raise ValueError("Registry must contain a non-empty tasks list")
    names = [str(item["name"]) for item in raw_cells]
    if len(names) != len(set(names)):
        raise ValueError("Registry task cell names must be unique")
    repository_root = registry_path.resolve().parent.parent
    cells: list[TaskCell] = []
    for item in raw_cells:
        task = item.get("pipeline_task")
        seeds = tuple(item.get("seeds", ()))
        if task is not None:
            if task not in SCHEMAS or not seeds or any(type(seed) is not int for seed in seeds):
                raise ValueError(f"{item['name']}: invalid pipeline task or seeds")
            if (PIPELINE_CONFIGS / f"{task}.json").as_posix() not in item["content"]:
                raise ValueError(f"{item['name']}: the pipeline config must be pinned")
        check_cell_adapter(
            cell_name=str(item["name"]),
            adapter=str(item["adapter"]),
            experiment_path=repository_root / str(item["experiment"]),
        )
        expected_hash = compute_cell_hash(item, registry_path)
        recorded_hash = str(item["content_hash"])
        if verify_hashes and recorded_hash != expected_hash:
            raise ValueError(
                f"Content hash mismatch for {item['name']}: "
                f"recorded {recorded_hash}, computed {expected_hash}"
            )
        cells.append(
            TaskCell(
                name=str(item["name"]),
                structure=str(item["structure"]),
                adapter=str(item["adapter"]),
                experiment=str(item["experiment"]),
                content=tuple(str(value) for value in item["content"]),
                content_hash=recorded_hash,
                pipeline_task=task,
                seeds=seeds,
            )
        )
    records = payload.get("evidence", [])
    if not isinstance(records, list):
        raise ValueError("Registry evidence must be a list when present")
    record_names = [str(record["name"]) for record in records]
    if len(record_names) != len(set(record_names)):
        raise ValueError("Registry evidence names must be unique")
    for record in records:
        expected_hash = compute_evidence_hash(record, registry_path)
        recorded_hash = str(record["content_hash"])
        if verify_hashes and recorded_hash != expected_hash:
            raise ValueError(
                f"Content hash mismatch for evidence {record['name']}: "
                f"recorded {recorded_hash}, computed {expected_hash}"
            )
    return TaskRegistry(
        registry_version=registry_version,
        cells=tuple(cells),
        path=registry_path.resolve(),
        evidence=tuple(
            EvidenceRecord(
                name=str(record["name"]),
                description=str(record.get("description", "")),
                content=tuple(str(value) for value in record["content"]),
                content_hash=str(record["content_hash"]),
            )
            for record in records
        ),
    )
