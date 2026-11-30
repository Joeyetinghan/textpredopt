"""Provider abstraction."""

from __future__ import annotations

from abc import ABC, abstractmethod

from textpredopt.harness.dataset_versioning import VALID_SPLITS, ensure_split
from textpredopt.harness.schemas import Instance


class BaseProvider(ABC):
    """Abstract provider for benchmark instances."""

    dataset_id: str

    @abstractmethod
    def build(self, split: str, seed: int) -> list[Instance]:
        """Return the requested split as benchmark instances."""

    def build_all(self, seed: int) -> dict[str, list[Instance]]:
        return {split: self.build(split, seed) for split in VALID_SPLITS}

    def validate_split(self, split: str) -> str:
        return ensure_split(split)
