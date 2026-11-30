"""Multi-seed replications of the synthetic cells must be independent.

A run seed and an instance index once entered the per-instance generator as one
sum, so instance ``i`` under seed ``s + 1`` replayed the stream of instance
``i + 1`` under seed ``s``. Ten seeds then contributed barely more content than
one, and every paired bootstrap taken "over ten seeds" was really taken over a
single realization. These tests pin the properties that failure violated: no
two seeds share an instance, ten seeds contribute nearly ten splits' worth of
distinct text, no seed is another seed shifted by one index, and one seed still
rebuilds byte-for-byte.

Rendered text alone is not an instance identity. The v2 surface banks are
finite and a dropped level document can leave a single short risk note, so two
independently drawn instances collide in text at a chance rate that no seeding
scheme removes. Identity is therefore the whole generator output -- documents,
covariates, and targets -- while the text dimension is held to a distinctness
floor far above chance and far below the pre-fix reuse.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pytest

from textpredopt.harness.config import load_config
from textpredopt.harness.runner import build_provider
from textpredopt.harness.schemas import Instance

REPLICATION_SEEDS = tuple(range(7, 17))
"""The seed band the committed multi-seed sweeps replicate over."""

CELL_CONFIGS = ("demandshift_inventory_v1", "demandshift_inventory_v2")

MINIMUM_DISTINCT_TEXT_FRACTION = 0.99
"""Distinct document tuples the pooled seeds must contribute, as a fraction.

Ten independent seeds pool to 99.96% distinct text on the v2 cell; the pre-fix
generator pooled to 10.2%. Anything in between is systematic reuse.
"""

MAXIMUM_PAIRWISE_TEXT_REUSE = 0.01
"""Document tuples any two seeds may share, as a fraction of one split."""


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _dataset_config(name: str) -> dict[str, Any]:
    return load_config(_repository_root() / "configs" / "dataset" / f"{name}.yaml")


def _document_tuple(instance: Instance) -> tuple[tuple[str, str], ...]:
    """Return the rendered text of one instance, free of its instance id.

    Document ids embed the instance id, which is deliberately identical across
    seeds, so comparing raw documents would find every seed distinct for a
    reason that says nothing about the generator.
    """

    return tuple(
        (str(document.doc_type), str(document.text)) for document in instance.text_docs
    )


def _content_key(instance: Instance) -> tuple[Any, ...]:
    """Return every seed-dependent part of one instance as a comparable key."""

    return (
        _document_tuple(instance),
        json.dumps(instance.structured_covariates, sort_keys=True),
        json.dumps(instance.uncertainty_targets, sort_keys=True),
        json.dumps(instance.semantic_targets_optional, sort_keys=True),
        json.dumps(instance.optimization_metadata, sort_keys=True),
    )


_BUILD_CACHE: dict[tuple[str, str], dict[int, list[Instance]]] = {}


def _instances_by_seed(
    config_name: str, split: str, seeds: Iterable[int]
) -> dict[int, list[Instance]]:
    """Build one split under every seed, memoized so each test is cheap.

    The determinism test deliberately bypasses this cache: it must observe a
    genuine second build rather than the first build handed back.
    """

    key = (config_name, split)
    if key not in _BUILD_CACHE:
        provider = build_provider(_dataset_config(config_name))
        _BUILD_CACHE[key] = {
            seed: provider.build(split, seed=seed) for seed in seeds
        }
    return _BUILD_CACHE[key]


def _splits(config_name: str) -> list[str]:
    return list(_dataset_config(config_name)["split_sizes"])


@pytest.mark.parametrize("config_name", CELL_CONFIGS)
def test_distinct_seeds_share_no_instance(config_name: str) -> None:
    """Two runs that differ only in their seed must share no instance."""

    for split in _splits(config_name):
        by_seed = {
            seed: [_content_key(instance) for instance in instances]
            for seed, instances in _instances_by_seed(
                config_name, split, REPLICATION_SEEDS
            ).items()
        }
        as_sets = {seed: set(keys) for seed, keys in by_seed.items()}
        for first in REPLICATION_SEEDS:
            for second in REPLICATION_SEEDS:
                if first >= second:
                    continue
                shared = as_sets[first] & as_sets[second]
                assert not shared, (
                    f"{config_name}/{split}: seeds {first} and {second} share "
                    f"{len(shared)} of {len(by_seed[first])} instances"
                )
        total = sum(len(keys) for keys in by_seed.values())
        distinct = len({key for keys in by_seed.values() for key in keys})
        assert distinct == total, (
            f"{config_name}/{split}: {len(REPLICATION_SEEDS)} seeds contribute "
            f"{distinct} distinct instances, not {total}"
        )


@pytest.mark.parametrize("config_name", CELL_CONFIGS)
def test_seeds_contribute_nearly_disjoint_text(config_name: str) -> None:
    """Pooled seeds must contribute distinct text, not one split repeated."""

    for split in _splits(config_name):
        by_seed = {
            seed: [_document_tuple(instance) for instance in instances]
            for seed, instances in _instances_by_seed(
                config_name, split, REPLICATION_SEEDS
            ).items()
        }
        split_size = len(by_seed[REPLICATION_SEEDS[0]])
        total = sum(len(documents) for documents in by_seed.values())
        distinct = len({key for documents in by_seed.values() for key in documents})
        assert distinct >= MINIMUM_DISTINCT_TEXT_FRACTION * total, (
            f"{config_name}/{split}: {len(REPLICATION_SEEDS)} seeds contribute "
            f"{distinct} distinct document tuples of {total}, below the "
            f"{MINIMUM_DISTINCT_TEXT_FRACTION:.0%} floor"
        )
        allowed = MAXIMUM_PAIRWISE_TEXT_REUSE * split_size
        as_sets = {seed: set(documents) for seed, documents in by_seed.items()}
        for first in REPLICATION_SEEDS:
            for second in REPLICATION_SEEDS:
                if first >= second:
                    continue
                shared = len(as_sets[first] & as_sets[second])
                assert shared <= allowed, (
                    f"{config_name}/{split}: seeds {first} and {second} share "
                    f"{shared} of {split_size} document tuples, above the "
                    f"chance allowance of {allowed:.2f}"
                )


@pytest.mark.parametrize("config_name", CELL_CONFIGS)
def test_no_seed_is_another_seed_shifted_by_one_index(config_name: str) -> None:
    """A seed must not replay its neighbour's stream offset by one instance."""

    for split in _splits(config_name):
        by_seed = {
            seed: [_content_key(instance) for instance in instances]
            for seed, instances in _instances_by_seed(
                config_name, split, REPLICATION_SEEDS
            ).items()
        }
        for earlier, later in zip(REPLICATION_SEEDS, REPLICATION_SEEDS[1:]):
            previous = by_seed[earlier]
            following = by_seed[later]
            if len(previous) < 2:
                continue
            matches = sum(
                1
                for index in range(len(previous) - 1)
                if following[index] == previous[index + 1]
            )
            assert matches == 0, (
                f"{config_name}/{split}: seed {later} repeats seed {earlier} "
                f"shifted by one index at {matches} of {len(previous) - 1} "
                "positions"
            )


@pytest.mark.parametrize("config_name", CELL_CONFIGS)
def test_one_seed_rebuilds_identically(config_name: str) -> None:
    """Decorrelating the seeds must not cost determinism."""

    seed = REPLICATION_SEEDS[0]
    for split in _splits(config_name):
        first = build_provider(_dataset_config(config_name)).build(split, seed=seed)
        second = build_provider(_dataset_config(config_name)).build(split, seed=seed)
        assert [instance.instance_id for instance in first] == [
            instance.instance_id for instance in second
        ]
        assert [_document_tuple(instance) for instance in first] == [
            _document_tuple(instance) for instance in second
        ]
        assert [instance.uncertainty_targets for instance in first] == [
            instance.uncertainty_targets for instance in second
        ]


@pytest.mark.parametrize("config_name", CELL_CONFIGS)
def test_instance_ids_and_split_sizes_are_seed_invariant(config_name: str) -> None:
    """Decorrelation must change content only, never the shape of a split."""

    config = _dataset_config(config_name)
    provider = build_provider(config)
    for split, size in config["split_sizes"].items():
        expected = [
            f"{config['dataset_id']}-{split}-{index:04d}" for index in range(int(size))
        ]
        for seed in REPLICATION_SEEDS:
            instances = provider.build(split, seed=seed)
            assert [instance.instance_id for instance in instances] == expected
