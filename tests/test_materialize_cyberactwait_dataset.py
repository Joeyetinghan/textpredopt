"""Tests for temporal CyberActWait dataset materialization."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

from pytest import MonkeyPatch


def _materializer_module() -> ModuleType:
    """Load the materializer script without requiring scripts to be a package."""

    script_path = Path("scripts/materialize_cyberactwait_dataset.py")
    spec = importlib.util.spec_from_file_location("cyberactwait_materializer", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _candidate(anchor_date: str, index: int, is_positive: bool) -> SimpleNamespace:
    """Create the minimal candidate shape used by the temporal allocator."""

    return SimpleNamespace(
        structured_covariates={
            "context": {"anchor_date": anchor_date},
            "skus": [{"sku_id": f"CVE-test-{index:05d}"}],
        },
        uncertainty_targets={
            "sku_targets": [{"realized_risk_event": int(is_positive)}],
        },
    )


def _dense_early_positive_candidates() -> list[SimpleNamespace]:
    """Create date groups with positives concentrated at the beginning."""

    start = date(2021, 1, 1)
    return [
        _candidate(
            (start + timedelta(days=date_index)).isoformat(),
            date_index * 10 + candidate_index,
            date_index < 20 and candidate_index < 5,
        )
        for date_index in range(100)
        for candidate_index in range(10)
    ]


def _positive_count(materializer: ModuleType, candidates: list[SimpleNamespace]) -> int:
    """Count positive labels in a candidate list."""

    return sum(materializer._label(candidate) for candidate in candidates)


def test_temporal_candidate_blocks_follow_positive_shares_and_date_order() -> None:
    """Allocate dense early positives without starving later temporal blocks."""

    materializer = _materializer_module()
    split_sizes = {
        "train": 40,
        "val": 10,
        "test_id": 10,
        "test_ood_style": 10,
        "test_ood_regime": 10,
    }
    blocks = materializer._temporal_candidate_blocks(
        _dense_early_positive_candidates(), split_sizes
    )
    ordered_splits = list(split_sizes)
    total_positives = sum(
        _positive_count(materializer, block) for block in blocks.values()
    )
    maximum_date_group_positives = 5

    for split in ordered_splits[:-1]:
        proportional_target = total_positives * split_sizes[split] / sum(split_sizes.values())
        assert abs(_positive_count(materializer, blocks[split]) - proportional_target) <= (
            maximum_date_group_positives
        )
    final_split = ordered_splits[-1]
    final_target = total_positives * split_sizes[final_split] / sum(split_sizes.values())
    assert _positive_count(materializer, blocks[final_split]) >= (
        final_target - maximum_date_group_positives
    )
    for earlier, later in zip(ordered_splits, ordered_splits[1:]):
        earlier_dates = [
            candidate.structured_covariates["context"]["anchor_date"]
            for candidate in blocks[earlier]
        ]
        later_dates = [
            candidate.structured_covariates["context"]["anchor_date"]
            for candidate in blocks[later]
        ]
        assert max(earlier_dates) < min(later_dates)


def test_temporal_candidate_blocks_enforce_the_candidate_floor() -> None:
    """Keep enough candidates in each block to fill its requested split size."""

    materializer = _materializer_module()
    split_sizes = {
        "train": 3,
        "val": 3,
        "test_id": 3,
        "test_ood_style": 3,
        "test_ood_regime": 3,
    }
    start = date(2021, 1, 1)
    candidates = [
        _candidate((start + timedelta(days=index)).isoformat(), index, False)
        for index in range(20)
    ]

    blocks = materializer._temporal_candidate_blocks(candidates, split_sizes)

    assert all(len(blocks[split]) >= split_sizes[split] for split in split_sizes)


def test_temporal_candidate_blocks_do_not_starve_eval_positives() -> None:
    """Prevent candidate-share sizing from consuming all dense early positives."""

    materializer = _materializer_module()
    split_sizes = {
        "train": 40,
        "val": 10,
        "test_id": 10,
        "test_ood_style": 10,
        "test_ood_regime": 10,
    }

    blocks = materializer._temporal_candidate_blocks(
        _dense_early_positive_candidates(), split_sizes
    )

    assert [
        _positive_count(materializer, blocks[split])
        for split in ("val", "test_id", "test_ood_style", "test_ood_regime")
    ] == [15, 10, 15, 10]


def test_temporal_materialization_has_disjoint_ordered_splits(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Materialize the tiny fixture and assert temporal split integrity."""

    build_config = {
        "provider": "cyber_act_wait",
        "dataset_id": "cyber_temporal_fixture",
        "nvd_path": "tests/fixtures/cyber/nvd_tiny.json",
        "kev_path": "tests/fixtures/cyber/kev_tiny.json",
        "epss_path": "tests/fixtures/cyber/epss_tiny.csv",
        "split_sizes": {
            "train": 12,
            "val": 3,
            "test_id": 3,
            "test_ood_style": 3,
            "test_ood_regime": 3,
        },
        "selection_strategy": "all_positives_temporal_stratified",
        "label_observation_date": "2021-12-31",
        "max_records": 100,
    }
    config_path = tmp_path / "cyber_temporal_fixture_build.json"
    config_path.write_text(json.dumps(build_config), encoding="utf-8")
    output_dir = tmp_path / "materialized"
    materializer = _materializer_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "materialize_cyberactwait_dataset.py",
            "--dataset-config",
            str(config_path),
            "--output-dir",
            str(output_dir),
            "--seed",
            "13",
        ],
    )

    materializer.main()

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    split_ranges = manifest["split_ranges"]
    ordered_splits = ["train", "val", "test_id", "test_ood_style", "test_ood_regime"]
    for earlier, later in zip(ordered_splits, ordered_splits[1:]):
        assert split_ranges[earlier]["max_anchor_date"] < split_ranges[later]["min_anchor_date"]
    # Every split here is a consecutive time block, so `test_ood_style` holds
    # out no style and is a further future window rather than an
    # in-distribution one. Declaring it `test_id` while listing it after
    # `test_id` in the split ordering is the contradiction check B6 now fails a
    # cell for, so the materializer must not reintroduce it.
    assert manifest["selection_metadata"]["split_semantics"] == {
        "train": "train",
        "val": "validation",
        "test_id": "test_id",
        "test_ood_style": "test_future",
        "test_ood_regime": "test_future",
    }
    assert "sized by proportional positive share" in manifest["selection"]
    assert "includes all positives within each block" in manifest["selection"]
    assert "sized by proportional positive share" in manifest["selection_metadata"][
        "temporal_block_rule"
    ]

    instance_ids = [
        row["instance_id"]
        for split in ordered_splits
        for row in (
            json.loads(line)
            for line in (output_dir / "instances" / f"{split}.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        )
    ]
    assert len(instance_ids) == len(set(instance_ids))


def _assert_no_leaked_path(value: object, *, tmp_root: str) -> None:
    """Recursively assert no manifest string is absolute or names ``tmp_root``."""

    if isinstance(value, str):
        assert not value.startswith("/"), value
        assert tmp_root not in value, value
    elif isinstance(value, dict):
        for item in value.values():
            _assert_no_leaked_path(item, tmp_root=tmp_root)
    elif isinstance(value, list):
        for item in value:
            _assert_no_leaked_path(item, tmp_root=tmp_root)


def test_manifest_records_no_absolute_path(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Every manifest this materializer writes must be path-free.

    With ``TEXTPREDOPT_DATA`` pointed at ``tmp_path``, staged source files, the
    dataset config, and the output directory all live underneath it. The
    manifest must record all of them relative to ``${TEXTPREDOPT_DATA}``
    instead of writing the staging machine's absolute layout.
    """

    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    staged = tmp_path / "cyber"
    staged.mkdir()
    for name in ("nvd_tiny.json", "kev_tiny.json", "epss_tiny.csv"):
        staged.joinpath(name).write_text(
            Path(f"tests/fixtures/cyber/{name}").read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    build_config = {
        "provider": "cyber_act_wait",
        "dataset_id": "cyber_temporal_fixture",
        "nvd_path": "${TEXTPREDOPT_DATA}/cyber/nvd_tiny.json",
        "kev_path": "${TEXTPREDOPT_DATA}/cyber/kev_tiny.json",
        "epss_path": "${TEXTPREDOPT_DATA}/cyber/epss_tiny.csv",
        "split_sizes": {
            "train": 12,
            "val": 3,
            "test_id": 3,
            "test_ood_style": 3,
            "test_ood_regime": 3,
        },
        "selection_strategy": "all_positives_temporal_stratified",
        "label_observation_date": "2021-12-31",
        "max_records": 100,
    }
    config_path = tmp_path / "cyber_temporal_fixture_build.json"
    config_path.write_text(json.dumps(build_config), encoding="utf-8")
    materializer = _materializer_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "materialize_cyberactwait_dataset.py",
            "--dataset-config",
            str(config_path),
            "--output-dir",
            "${TEXTPREDOPT_DATA}/materialized",
            "--seed",
            "13",
        ],
    )

    materializer.main()

    output_dir = tmp_path / "materialized"
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))

    _assert_no_leaked_path(manifest, tmp_root=str(tmp_path))
    assert manifest["output_dir"] == "${TEXTPREDOPT_DATA}/materialized"
    assert manifest["source_paths"]["nvd_path"] == "${TEXTPREDOPT_DATA}/cyber/nvd_tiny.json"
    assert manifest["source_paths"]["kev_path"] == "${TEXTPREDOPT_DATA}/cyber/kev_tiny.json"
    assert manifest["source_paths"]["epss_path"] == "${TEXTPREDOPT_DATA}/cyber/epss_tiny.csv"
    assert (
        manifest["dataset_config_path"]
        == "${TEXTPREDOPT_DATA}/cyber_temporal_fixture_build.json"
    )
