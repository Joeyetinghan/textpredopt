"""Oracle semantic feature baseline."""

from __future__ import annotations

from textpredopt.harness.schemas import ExtractionRecord, Instance
from textpredopt.representations.interface import BaseExtractor


class OracleSemanticExtractor(BaseExtractor):
    representation_kind = "semantic_oracle"

    def __init__(self, *, extractor_id: str, schema_version: str) -> None:
        self.extractor_id = extractor_id
        self.schema_version = schema_version

    def extract(self, instance: Instance) -> ExtractionRecord:
        if instance.semantic_targets_optional is None:
            raise ValueError("Oracle extractor requires semantic_targets_optional")
        return ExtractionRecord(
            instance_id=instance.instance_id,
            extractor_id=self.extractor_id,
            representation_kind=self.representation_kind,
            schema_version=self.schema_version,
            features=instance.semantic_targets_optional,
            raw_output_optional=None,
            parse_ok=True,
            cache_key=f"{self.extractor_id}:{instance.instance_id}",
        )
