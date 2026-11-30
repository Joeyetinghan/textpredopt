"""Provider for materialized benchmark instance JSONL splits."""

from __future__ import annotations

from pathlib import Path

from textpredopt.benchmark.io import read_jsonl
from textpredopt.benchmark.registry import VALID_SPLITS
from textpredopt.benchmark.schemas import Instance
from textpredopt.compat import dataclass
from textpredopt.data.base_provider import BaseProvider


@dataclass(slots=True)
class MaterializedInstanceProvider(BaseProvider):
    dataset_id: str
    instances_dir: str
    text_provenance: str | None = None
    source_manifest: str | None = None

    @staticmethod
    def _path_for_seed(path: str, seed: int) -> Path:
        """Resolve a literal ``{seed}`` placeholder for one dataset build."""

        return Path(path.replace("{seed}", str(seed)))

    def _validate_source_manifest(self, seed: int) -> None:
        if self.source_manifest is None or "{seed}" not in self.source_manifest:
            return
        manifest_path = self._path_for_seed(self.source_manifest, seed)
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Materialized source manifest not found: {manifest_path}"
            )

    def _prepare_instance(self, instance: Instance) -> Instance:
        if self.text_provenance is None:
            return instance
        if self.text_provenance not in {
            "snapshot_approximation",
            "anchor_reconstructed",
        }:
            raise ValueError(
                "text_provenance must be 'snapshot_approximation' or "
                "'anchor_reconstructed'"
            )
        instance.optimization_metadata["text_provenance"] = self.text_provenance
        for sku in instance.structured_covariates.get("skus", []):
            sku.pop("num_references", None)
            sku.pop("has_public_exploit_ref_at_anchor", None)
        for document in instance.text_docs:
            if document.doc_type == "cve_description":
                document.metadata["text_provenance"] = self.text_provenance
        return instance

    def build(self, split: str, seed: int) -> list[Instance]:
        self.validate_split(split)
        self._validate_source_manifest(seed)
        path = self._path_for_seed(self.instances_dir, seed) / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Materialized split file not found: {path}")
        instances = read_jsonl(path, loader=Instance.from_dict)
        return [
            self._prepare_instance(instance)
            for instance in instances
            if isinstance(instance, Instance)
        ]

    def build_all(self, seed: int) -> dict[str, list[Instance]]:
        return {split: self.build(split, seed=seed) for split in VALID_SPLITS}
