"""Synthetic latent-world provider.

Every instance draws from its own :class:`numpy.random.SeedSequence`, keyed on
the tuple ``(run seed, split identity, instance index)``. The run seed and the
instance index are therefore separate entropy words rather than terms of one
sum, so two runs that differ only in their seed share no instance and a
multi-seed sweep measures independent replications. The sequence spawns one
child stream per generator concern -- the latent world and the text surface --
so a change in how many draws one of them takes cannot shift the other.
"""

from __future__ import annotations

import hashlib

import numpy as np

from textpredopt.harness.schemas import Instance
from textpredopt.compat import dataclass
from textpredopt.adapters.base import BaseProvider
from textpredopt.generation.text import render_market_documents
from textpredopt.generation.text_v2 import render_market_documents_v2
from textpredopt.generation.world import (
    generate_structured_covariates,
    generate_targets_and_metadata,
    sample_latent_state_with_config,
    semantic_targets_from_latent,
)


def split_stream_identity(dataset_id: str, split: str) -> int:
    """Return a stable 64-bit identity word for one dataset split.

    The identity enters the per-instance seed sequence as its own entropy word.
    A digest is used rather than a character-code sum so that two split names
    of the same dataset cannot collide onto one stream.
    """

    digest = hashlib.sha256(f"{dataset_id}:{split}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def instance_streams(
    seed: int, split_identity: int, index: int
) -> tuple[np.random.Generator, np.random.Generator]:
    """Return the decorrelated (world, text) generators for one instance.

    ``SeedSequence`` mixes the three entropy words, so incrementing ``seed``
    and incrementing ``index`` lead to unrelated streams rather than to the
    same one.
    """

    if int(seed) < 0:
        raise ValueError("seed must be non-negative")
    if int(index) < 0:
        raise ValueError("index must be non-negative")
    world_seed, text_seed = np.random.SeedSequence(
        [int(seed), int(split_identity), int(index)]
    ).spawn(2)
    return np.random.default_rng(world_seed), np.random.default_rng(text_seed)


@dataclass(slots=True)
class SyntheticLatentProvider(BaseProvider):
    dataset_id: str
    split_sizes: dict[str, int]
    season_week: int = 12
    region: str = "metro"
    num_skus_per_category: int = 2
    text_reliability_range: tuple[float, float] = (0.60, 0.98)
    capacity_multiplier: float = 0.58
    generation_version: str = "v1"
    p_drop: float = 0.0
    p_contradict: float = 0.0

    def build(self, split: str, seed: int) -> list[Instance]:
        """Build one deterministic split under the configured generation version."""

        self.validate_split(split)
        if self.generation_version not in {"v1", "v2"}:
            raise ValueError(
                f"Unsupported generation_version: {self.generation_version}"
            )
        for name, probability in (
            ("p_drop", self.p_drop),
            ("p_contradict", self.p_contradict),
        ):
            if not 0.0 <= probability <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        split_identity = split_stream_identity(self.dataset_id, split)
        instances: list[Instance] = []
        for index in range(self.split_sizes[split]):
            world_rng, text_rng = instance_streams(seed, split_identity, index)
            instance_id = f"{self.dataset_id}-{split}-{index:04d}"
            latent = sample_latent_state_with_config(
                split,
                world_rng,
                text_reliability_range=self.text_reliability_range,
                generation_version=self.generation_version,
            )
            structured_covariates = generate_structured_covariates(
                latent=latent,
                rng=world_rng,
                season_week=self.season_week,
                region=self.region,
                num_skus_per_category=self.num_skus_per_category,
            )
            uncertainty_targets, optimization_metadata = generate_targets_and_metadata(
                latent=latent,
                structured_covariates=structured_covariates,
                rng=world_rng,
                capacity_multiplier=self.capacity_multiplier,
                generation_version=self.generation_version,
            )
            render = (
                render_market_documents_v2
                if self.generation_version == "v2"
                else render_market_documents
            )
            render_kwargs = {
                "instance_id": instance_id,
                "split": split,
                "latent": latent,
                "rng": text_rng,
                "categories": [
                    sku["category"]
                    for sku in structured_covariates["skus"][
                        :: self.num_skus_per_category
                    ]
                ],
                "season_week": self.season_week,
                "region": self.region,
            }
            if self.generation_version == "v2":
                render_kwargs.update(
                    {"p_drop": self.p_drop, "p_contradict": self.p_contradict}
                )
            text_docs = render(**render_kwargs)
            instances.append(
                Instance(
                    instance_id=instance_id,
                    split=split,
                    text_docs=text_docs,
                    structured_covariates=structured_covariates,
                    semantic_targets_optional=semantic_targets_from_latent(latent),
                    uncertainty_targets=uncertainty_targets,
                    optimization_metadata=optimization_metadata,
                )
            )
        return instances
