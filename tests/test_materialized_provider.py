"""Tests for loading and sanitizing materialized benchmark splits."""

from pathlib import Path

import pytest

from textpredopt.benchmark.io import write_jsonl
from textpredopt.benchmark.schemas import Instance, TextDocument
from textpredopt.data.materialized_provider import MaterializedInstanceProvider
from textpredopt.harness.config import expand_config_values
from textpredopt.harness.runner import build_provider


def _instance(split: str) -> Instance:
    return Instance(
        instance_id=f"demo-{split}",
        split=split,
        text_docs=[
            TextDocument(
                doc_id=f"demo-{split}-doc",
                text="Example vulnerability description.",
                doc_type="cve_description",
            )
        ],
        structured_covariates={"context": {}, "skus": []},
        semantic_targets_optional=None,
        uncertainty_targets={"sku_targets": []},
        optimization_metadata={"optimizer_type": "threshold_act_wait", "sku_params": []},
    )


def test_materialized_provider_loads_jsonl_splits(tmp_path: Path) -> None:
    for split in ("train", "val", "test_id", "test_ood_style", "test_ood_regime"):
        write_jsonl([_instance(split)], tmp_path / f"{split}.jsonl")

    provider = MaterializedInstanceProvider(dataset_id="demo", instances_dir=str(tmp_path))

    instances_by_split = provider.build_all(seed=13)

    assert set(instances_by_split) == {"train", "val", "test_id", "test_ood_style", "test_ood_regime"}
    assert instances_by_split["train"][0].instance_id == "demo-train"
    assert instances_by_split["test_ood_regime"][0].split == "test_ood_regime"


def test_materialized_provider_formats_seed_placeholders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "data"
    cell_root = data_root / "cells" / "cyber_s13"
    instances_dir = cell_root / "instances"
    write_jsonl([_instance("train")], instances_dir / "train.jsonl")
    (cell_root / "manifest.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(data_root))
    config = expand_config_values(
        {
            "provider": "materialized_instances",
            "dataset_id": "demo",
            "instances_dir": "${TEXTPREDOPT_DATA}/cells/cyber_s{seed}/instances",
            "source_manifest": "${TEXTPREDOPT_DATA}/cells/cyber_s{seed}/manifest.json",
        }
    )

    loaded = build_provider(config).build("train", seed=13)

    assert loaded[0].instance_id == "demo-train"


def test_materialized_provider_missing_seed_path_names_formatted_path(
    tmp_path: Path,
) -> None:
    provider = MaterializedInstanceProvider(
        dataset_id="demo",
        instances_dir=str(tmp_path / "cyber_s{seed}" / "instances"),
    )

    expected = tmp_path / "cyber_s17" / "instances" / "train.jsonl"
    try:
        provider.build("train", seed=17)
    except FileNotFoundError as error:
        assert str(error) == f"Materialized split file not found: {expected}"
    else:
        raise AssertionError("missing materialized split did not raise")


def test_materialized_provider_missing_manifest_names_formatted_path(
    tmp_path: Path,
) -> None:
    instances_dir = tmp_path / "cyber_s13" / "instances"
    write_jsonl([_instance("train")], instances_dir / "train.jsonl")
    provider = MaterializedInstanceProvider(
        dataset_id="demo",
        instances_dir=str(tmp_path / "cyber_s{seed}" / "instances"),
        source_manifest=str(tmp_path / "cyber_s{seed}" / "manifest.json"),
    )

    expected = tmp_path / "cyber_s13" / "manifest.json"
    try:
        provider.build("train", seed=13)
    except FileNotFoundError as error:
        assert str(error) == f"Materialized source manifest not found: {expected}"
    else:
        raise AssertionError("missing materialized manifest did not raise")


def test_materialized_provider_without_placeholder_is_unchanged(tmp_path: Path) -> None:
    write_jsonl([_instance("train")], tmp_path / "train.jsonl")
    provider = MaterializedInstanceProvider(
        dataset_id="demo",
        instances_dir=str(tmp_path),
        source_manifest=str(tmp_path / "legacy-manifest-is-not-read.json"),
    )

    first = provider.build("train", seed=13)
    second = provider.build("train", seed=99)

    assert first[0].to_dict() == second[0].to_dict()


def test_materialized_cyber_metadata_is_sanitized(tmp_path: Path) -> None:
    instance = _instance("train")
    instance.structured_covariates["skus"] = [
        {
            "sku_id": "demo",
            "num_references": 3.0,
            "has_public_exploit_ref_at_anchor": True,
        }
    ]
    write_jsonl([instance], tmp_path / "train.jsonl")
    provider = MaterializedInstanceProvider(
        dataset_id="demo",
        instances_dir=str(tmp_path),
        text_provenance="snapshot_approximation",
    )

    loaded = provider.build("train", seed=13)[0]

    assert loaded.structured_covariates["skus"] == [{"sku_id": "demo"}]
    assert loaded.optimization_metadata["text_provenance"] == "snapshot_approximation"
    assert loaded.text_docs[0].metadata["text_provenance"] == "snapshot_approximation"
