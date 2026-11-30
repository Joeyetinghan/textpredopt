"""Structured-only baseline."""

from __future__ import annotations

from textpredopt.harness.schemas import ExtractionRecord, Instance
from textpredopt.representations.interface import BaseExtractor


class StructuredOnlyExtractor(BaseExtractor):
    representation_kind = "structured_only"

    def __init__(self, *, extractor_id: str, schema_version: str) -> None:
        self.extractor_id = extractor_id
        self.schema_version = schema_version

    def extract(self, instance: Instance) -> ExtractionRecord:
        return ExtractionRecord(
            instance_id=instance.instance_id,
            extractor_id=self.extractor_id,
            representation_kind=self.representation_kind,
            schema_version=self.schema_version,
            features={},
            raw_output_optional=None,
            parse_ok=True,
            cache_key=f"{self.extractor_id}:{instance.instance_id}",
        )
