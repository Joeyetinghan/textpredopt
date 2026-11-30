"""Deterministic shuffled-text negative control."""

from __future__ import annotations

import hashlib

import numpy as np

from textpredopt.harness.schemas import ExtractionRecord, Instance
from textpredopt.representations.interface import BaseExtractor


#: Prefix an arm's shuffled control carries.  The convention is what lets the
#: gate and the sweeps find a control without a per-cell declaration, so it is
#: defined beside the wrapper that implements the control rather than in either
#: consumer.
SHUFFLED_ARM_PREFIX = "shuffled_"


def shuffled_counterpart(arm: str) -> str:
    """Return the shuffled control arm paired with ``arm`` by convention."""

    return f"{SHUFFLED_ARM_PREFIX}{arm}"


def split_permutation_seed(seed: int, split: str) -> int:
    """Return the permutation seed this wrapper uses inside one split.

    The seed binds the configured shuffle seed to the split name, so a
    permutation drawn for one split cannot be replayed inside another. The
    conformance gate recomputes it to confirm that a recorded shuffled arm was
    permuted within the split it claims.
    """

    digest = hashlib.sha256(f"{seed}:{split}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


class ShuffledTextExtractor(BaseExtractor):
    """Wrap an extractor using a no-self document permutation within each split."""

    representation_kind = "shuffled_text"

    def __init__(
        self,
        *,
        extractor_id: str,
        schema_version: str,
        wrapped_extractor: BaseExtractor,
        seed: int,
    ) -> None:
        self.extractor_id = extractor_id
        self.schema_version = schema_version
        self.wrapped_extractor = wrapped_extractor
        self.seed = seed

    def _shuffle(self, instances: list[Instance]) -> list[Instance]:
        if not instances:
            return []
        if len(instances) == 1:
            raise ValueError("shuffled_text requires at least two instances per split")
        splits = {instance.split for instance in instances}
        if len(splits) != 1:
            raise ValueError("shuffled_text instances must all belong to the same split")
        order = np.random.default_rng(split_permutation_seed(self.seed, instances[0].split)).permutation(
            len(instances)
        )
        donor_by_index: dict[int, int] = {}
        for position, target_index in enumerate(order):
            donor_by_index[int(target_index)] = int(order[(position + 1) % len(order)])
        return [
            Instance(
                instance_id=instance.instance_id,
                split=instance.split,
                text_docs=list(instances[donor_by_index[index]].text_docs),
                structured_covariates=instance.structured_covariates,
                semantic_targets_optional=instance.semantic_targets_optional,
                uncertainty_targets=instance.uncertainty_targets,
                optimization_metadata=instance.optimization_metadata,
            )
            for index, instance in enumerate(instances)
        ]

    def fit(self, instances: list[Instance]) -> None:
        self.wrapped_extractor.fit(self._shuffle(instances))

    def _wrap_record(self, record: ExtractionRecord) -> ExtractionRecord:
        return ExtractionRecord(
            instance_id=record.instance_id,
            extractor_id=self.extractor_id,
            representation_kind=self.representation_kind,
            schema_version=self.schema_version,
            features=record.features,
            raw_output_optional=record.raw_output_optional,
            parse_ok=record.parse_ok,
            cache_key=f"{self.extractor_id}:{record.instance_id}:{self.seed}",
        )

    def extract(self, instance: Instance) -> ExtractionRecord:
        del instance
        raise RuntimeError(
            "ShuffledTextExtractor requires extract_all so donors can be permuted within split"
        )

    def extract_all(self, instances: list[Instance]) -> list[ExtractionRecord]:
        return [
            self._wrap_record(self.wrapped_extractor.extract(instance))
            for instance in self._shuffle(instances)
        ]
