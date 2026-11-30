"""Offline checks for the Time-MMD Energy rolling materializer."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest


FIXTURE_ROOT = Path("tests/fixtures/timemmd")
RollingFixture = tuple[ModuleType, dict[str, object], Path]


def _materializer_module() -> ModuleType:
    path = Path("scripts/materialize_timemmd_rolling.py")
    spec = importlib.util.spec_from_file_location("timemmd_rolling", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config() -> dict[str, object]:
    # Rolling fixtures preserve weekly coverage; the shared anchoring fixtures
    # deliberately move all February 6 facts into the following week.
    return {
        "provider": "timemmd_energy",
        "dataset_id": "timemmd_energy_rolling_tiny",
        "prices_path": str(FIXTURE_ROOT / "numerical/Energy/Energy.csv"),
        "report_path": str(FIXTURE_ROOT / "textual/Energy/Energy_rolling_report.csv"),
        "search_path": str(FIXTURE_ROOT / "textual/Energy/Energy_rolling_search.csv"),
        "split_sizes": {
            "train": 4,
            "val": 2,
            "test_id": 2,
            "test_ood_style": 0,
            "test_ood_regime": 0,
        },
        "split_semantics": {
            "train": "train",
            "val": "validation",
            "test_id": "test_future",
            "test_ood_style": "test_future",
            "test_ood_regime": "test_future",
        },
        "label_observation_date": "2012-04-30",
        "lookback_weeks": 3,
        "max_lookahead_days": 7,
        "text_provenance": "as_of_declared_window",
        "rolling_train_weeks": 4,
        "rolling_validation_weeks": 2,
        "rolling_test_weeks": 2,
    }


@pytest.fixture(name="rolling")
def _rolling(tmp_path: Path) -> RollingFixture:
    module = _materializer_module()
    output_dir = tmp_path / "timemmd_energy_rolling"
    manifest = module.materialize(
        _config(), output_dir=output_dir, seed_start=13, origins=2
    )
    return module, manifest, output_dir


def _manifest(output_dir: Path, seed: int) -> dict[str, object]:
    return json.loads(
        (output_dir / f"s{seed}" / "manifest.json").read_text(encoding="utf-8")
    )


def _rows(output_dir: Path, seed: int, split: str) -> list[dict[str, object]]:
    path = output_dir / f"s{seed}" / "instances" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_uses_the_most_recent_disjoint_test_blocks(rolling: RollingFixture) -> None:
    module, manifest, output_dir = rolling
    eligible = module._enumerate_eligible(_config(), 13)
    expected = [module._anchor_date(row) for row in eligible[-4:]]
    index = manifest["rolling_origins"]["seed_to_origin"]

    assert [row["seed"] for row in index] == [13, 14]
    assert [index[0]["first_test_anchor"], index[0]["last_test_anchor"]] == [
        expected[0],
        expected[1],
    ]
    assert [index[1]["first_test_anchor"], index[1]["last_test_anchor"]] == [
        expected[2],
        expected[3],
    ]
    ids = [
        row["instance_id"]
        for seed in (13, 14)
        for row in _rows(output_dir, seed, "test_id")
    ]
    assert len(ids) == len(set(ids)) == 4
    assert manifest["rolling_origins"]["distinct_test_instances"] == 4


def test_every_origin_has_exact_counts_and_strict_temporal_order(rolling: RollingFixture) -> None:
    _, _, output_dir = rolling
    for seed in (13, 14):
        manifest = _manifest(output_dir, seed)
        assert manifest["split_counts"] == {
            "train": 4,
            "val": 2,
            "test_id": 2,
            "test_ood_style": 0,
            "test_ood_regime": 0,
        }
        ranges = manifest["split_ranges"]
        assert ranges["train"]["max_anchor_date"] < ranges["val"]["min_anchor_date"]
        assert ranges["val"]["max_anchor_date"] < ranges["test_id"]["min_anchor_date"]
        assert ranges["train"]["max_target_date"] <= ranges["val"]["min_anchor_date"]
        assert ranges["val"]["max_target_date"] <= ranges["test_id"]["min_anchor_date"]
        assert manifest["rolling_integrity"]["train_val_before_test"] is True
        assert manifest["rolling_integrity"]["labels_observed_before_next_split"] is True


def test_origin_cutoff_matches_last_test_target_and_is_not_a_model_feature(
    rolling: RollingFixture,
) -> None:
    _, _, output_dir = rolling
    from textpredopt.prediction.features import _model_context_features
    from textpredopt.benchmark.schemas import Instance

    for seed in (13, 14):
        manifest = _manifest(output_dir, seed)
        cutoff = manifest["rolling_origin"]["label_observation_date"]
        rows = [
            row
            for split in ("train", "val", "test_id")
            for row in _rows(output_dir, seed, split)
        ]
        test_rows = _rows(output_dir, seed, "test_id")
        assert cutoff == max(
            target["target_end"]
            for row in test_rows
            for target in row["uncertainty_targets"]["sku_targets"]
        )
        for payload in rows:
            context = payload["structured_covariates"]["context"]
            assert context["label_observation_date"] == cutoff
            instance = Instance.from_dict(payload)
            assert not any(
                "label_observation_date" in name
                for name in _model_context_features(instance)
            )
            assert all(
                target["target_end"] <= cutoff
                for target in payload["uncertainty_targets"]["sku_targets"]
            )



def test_rolling_dates_are_audit_only_and_cache_keys_are_unchanged(rolling: RollingFixture) -> None:
    from datetime import date
    from textpredopt.benchmark.schemas import Instance
    from textpredopt.harness.config import load_config
    from textpredopt.prediction.features import build_feature_table
    from textpredopt.representations import build_extractor

    _, _, output_dir = rolling
    extractors = [
        build_extractor(load_config(path))
        for path in (
            "configs/extractor/timemmd_llm_json_ollama_qwen25_3b.yaml",
            "configs/extractor/entity_date_probe_timemmd_llm_json_ollama_qwen25_3b.yaml",
        )
    ]
    for seed in (13, 14):
        for split in ("train", "val", "test_id"):
            for payload in _rows(output_dir, seed, split):
                instance = Instance.from_dict(payload)
                context = instance.structured_covariates["context"]
                assert "anchor_week_start" not in context
                assert "anchor_date" in context
                for feature in build_feature_table([instance], None)[0].feature_names:
                    value = feature.partition("=")[2]
                    try:
                        date.fromisoformat(value)
                    except ValueError:
                        continue
                    pytest.fail(f"ISO calendar date is a model feature: {feature}")
                keys = [extractor.cache_key(instance) for extractor in extractors]
                context["anchor_week_start"] = instance.optimization_metadata.pop(
                    "anchor_week_start"
                )
                assert keys == [extractor.cache_key(instance) for extractor in extractors]


def _assert_path_free(value: object, forbidden: str) -> None:
    if isinstance(value, str):
        assert not value.startswith("/"), value
        assert forbidden not in value, value
    elif isinstance(value, dict):
        for child in value.values():
            _assert_path_free(child, forbidden)
    elif isinstance(value, list):
        for child in value:
            _assert_path_free(child, forbidden)


def test_manifests_do_not_record_absolute_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    module = _materializer_module()
    output_dir = tmp_path / "timemmd" / "timemmd_energy_rolling"
    manifest = module.materialize(
        _config(), output_dir=output_dir, seed_start=13, origins=2
    )
    _assert_path_free(manifest, str(tmp_path))
    assert manifest["output_dir"] == "${TEXTPREDOPT_DATA}/timemmd/timemmd_energy_rolling"
    for seed in (13, 14):
        origin = _manifest(output_dir, seed)
        _assert_path_free(origin, str(tmp_path))


def test_runtime_config_uses_seed_templates_and_omits_text_provenance() -> None:
    runtime = json.loads(
        Path("configs/dataset/timemmd_energy_rolling.yaml").read_text(encoding="utf-8")
    )
    experiment = json.loads(
        Path("configs/experiment/timemmd_energy_rolling_multiseed.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert runtime["provider"] == "materialized_instances"
    assert "{seed}" in runtime["instances_dir"]
    assert "{seed}" in runtime["source_manifest"]
    assert "text_provenance" not in runtime
    assert experiment["evaluation_splits"] == ["test_id"]
    assert len(experiment["extractors"]) == 4


def test_gate_contract_uses_rolling_events_and_declares_text_count_timing() -> None:
    declaration = json.loads(
        Path("tasks/timemmd_energy/conformance.json").read_text(encoding="utf-8")
    )
    assert declaration["evaluation_mass"] == {
        "kind": "rolling_origins",
        "minimum_decision_events_per_origin": 13,
    }
    assert declaration["evaluation"]["evaluated_arm"] == (
        "timemmd_llm_json_ollama_qwen25_3b"
    )
    rules = declaration["feature_provenance"]["features"]
    num_docs = next(
        rule for rule in rules if rule.get("feature") == "context.num_text_docs"
    )
    extracted = next(rule for rule in rules if rule.get("prefix") == "extract::")
    assert num_docs["timing"] == "as_of_declared_window"
    assert extracted["timing"] == "as_of_declared_window"
    assert num_docs["declaration"]
    assert extracted["declaration"]


def test_calibration_and_document_timing_follow_each_training_window(rolling: RollingFixture) -> None:
    _, _, output_dir = rolling
    for seed in (13, 14):
        manifest = _manifest(output_dir, seed)
        training = manifest["split_ranges"]["train"]
        assert manifest["provider_metadata"]["calibration_window"] == {
            "split": "train", "first_anchor_date": training["min_anchor_date"],
            "last_anchor_date": training["max_anchor_date"],
        }
        for split, semantic in (("train", "train"), ("val", "validation"), ("test_id", "test_future")):
            for row in _rows(output_dir, seed, split):
                context = row["structured_covariates"]["context"]
                assert context["split_semantic"] == semantic
                for doc in row["text_docs"]:
                    latest = doc["metadata"].get("latest_mentioned_date")
                    assert latest is None or latest <= context["anchor_date"]


def test_selection_rejects_missing_source_week_and_bad_sizes() -> None:
    module = _materializer_module()
    eligible = module._enumerate_eligible(_config(), 13)
    missing_week = eligible[:-3] + eligible[-2:]
    with pytest.raises(ValueError, match="consecutive source calendar weeks"):
        module.select_origin_blocks(missing_week, origins=1, history_weeks=2, test_weeks=2)
    with pytest.raises(ValueError, match="must be positive"):
        module.select_origin_blocks(eligible, origins=0, history_weeks=2, test_weeks=2)
    with pytest.raises(RuntimeError, match="Need"):
        module.select_origin_blocks(eligible, origins=1000, history_weeks=2, test_weeks=2)


def test_validation_rejects_unordered_anchors_and_unobserved_labels(rolling: RollingFixture) -> None:
    from textpredopt.benchmark.schemas import Instance

    module, _, output_dir = rolling
    label_date = _manifest(output_dir, 13)["rolling_origin"]["label_observation_date"]

    def splits() -> dict[str, list[Instance]]:
        return {
            split: [Instance.from_dict(row) for row in _rows(output_dir, 13, split)]
            for split in ("train", "val", "test_id", "test_ood_style", "test_ood_regime")
        }

    unordered = splits()
    unordered["test_id"][0].structured_covariates["context"]["anchor_date"] = (
        unordered["val"][-1].structured_covariates["context"]["anchor_date"]
    )
    with pytest.raises(ValueError, match="strictly ordered"):
        module.validate_origin(
            unordered,
            train_weeks=4,
            validation_weeks=2,
            test_weeks=2,
            label_observation_date=label_date,
        )

    unobserved = splits()
    for target in unobserved["val"][0].uncertainty_targets["sku_targets"]:
        target["target_end"] = "2099-01-01"
    with pytest.raises(ValueError, match="labels are not observed"):
        module.validate_origin(
            unobserved,
            train_weeks=4,
            validation_weeks=2,
            test_weeks=2,
            label_observation_date=label_date,
        )


def test_national_count_uses_identity_and_requires_a_unique_target(rolling: RollingFixture) -> None:
    from textpredopt.benchmark.schemas import Instance
    module, _, output_dir = rolling
    rows = [Instance.from_dict(row) for row in _rows(output_dir, 13, "test_id")]
    expected = module._national_positive_count(rows)
    for row in rows:
        row.uncertainty_targets["sku_targets"].reverse()
    assert module._national_positive_count(rows) == expected
    rows[0].uncertainty_targets["sku_targets"] = [
        target for target in rows[0].uncertainty_targets["sku_targets"]
        if target["sku_id"] != "us_national"
    ]
    with pytest.raises(ValueError, match="exactly one us_national"):
        module._national_positive_count(rows)


@pytest.mark.parametrize("corruption, message", [
    ("count", "split counts"), ("duplicate", "duplicate instance"),
    ("gap", "consecutive source calendar weeks"),
    ("semantic", "Split semantics"), ("document", "Documents mention dates"),
    ("target", "Targets fall outside"),
])
def test_validation_rejects_invalid_origin_evidence(
    rolling: RollingFixture, corruption: str, message: str,
) -> None:
    from textpredopt.benchmark.schemas import Instance
    module, _, output_dir = rolling
    splits = {split: [Instance.from_dict(row) for row in _rows(output_dir, 13, split)]
              for split in ("train", "val", "test_id", "test_ood_style", "test_ood_regime")}
    first = splits["test_id"][0]
    if corruption == "count":
        splits["train"].pop()
    elif corruption == "duplicate":
        first.instance_id = splits["train"][0].instance_id
    elif corruption == "gap":
        first.optimization_metadata["anchor_week_start"] = "2099-01-05"
    elif corruption == "semantic":
        first.structured_covariates["context"]["split_semantic"] = "train"
    elif corruption == "document":
        first.text_docs[0].metadata["latest_mentioned_date"] = "2099-01-01"
    elif corruption == "target":
        for target in first.uncertainty_targets["sku_targets"]:
            target["target_end"] = "2099-01-01"
    with pytest.raises(ValueError, match=message):
        module.validate_origin(splits, train_weeks=4, validation_weeks=2,
                               test_weeks=2, label_observation_date=_manifest(output_dir, 13)["rolling_origin"]["label_observation_date"])
