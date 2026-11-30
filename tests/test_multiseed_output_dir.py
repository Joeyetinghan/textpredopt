"""Keep an output override from overwriting another run's selection evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from textpredopt.harness.multiseed import run_multiseed


@pytest.mark.parametrize("override", [True, False], ids=["override", "default"])
def test_multiseed_routes_reports_and_selections_together(
    tmp_path: Path, override: bool
) -> None:
    """Exercise real tiny runs, including filenames that collide with reference evidence."""

    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    configs = {
        "dataset": {
            "provider": "synthetic_latent",
            "dataset_id": "routing",
            "split_sizes": {
                "train": 4, "val": 2, "test_id": 2,
                "test_ood_style": 1, "test_ood_regime": 1,
            },
            "season_week": 12,
            "region": "metro",
            "num_skus_per_category": 1,
        },
        "predictor": {
            "predictor_id": "q",
            "backend": "numpy",
            "quantiles": [0.1, 0.5, 0.9],
            "learning_rate": 0.05,
            "epochs": 2,
        },
        "optimizer": {
            "optimizer": "newsvendor_saa",
            "optimizer_id": "newsvendor_saa",
            "scenario_probabilities": [0.25, 0.5, 0.25],
            "oracle_n_scenarios": 4,
        },
    }
    for name, payload in configs.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(payload))
    arms = ("structured_only", "regex_lexicon")
    experiment = {
        "name": "output_routing",
        "dataset": "dataset.json",
        "predictor": "predictor.json",
        "optimizer": "optimizer.json",
        "extractors": [
            {"extractor": arm, "extractor_id": arm,
             "schema_version": "demandshift_inventory_v1"}
            for arm in arms
        ],
        "selection": {"search_space": {"l2_penalty": [0.0], "log_target": [False]}},
        "artifact_dir": str(reference),
        "evaluation_splits": ["test_id"],
        "seed": 13,
    }
    config_path = tmp_path / "experiment.json"
    config_path.write_text(json.dumps(experiment))
    filenames = {
        f"routing.{arm}.q.{seed}.selection.json": (arm, seed)
        for arm in arms for seed in (13, 14)
    }
    (reference / "runs").mkdir(parents=True)
    for filename in filenames:
        (reference / "runs" / filename).write_bytes(b'{"reference": "do not overwrite"}\n')
    (reference / "multiseed_report.json").write_bytes(b'{"reference_report": true}\n')
    (reference / "multiseed_report.md").write_bytes(b"Reference report\n")
    (reference / "unrelated.txt").write_bytes(b"Preserve unrelated content\n")
    before = {
        path.relative_to(reference): path.read_bytes()
        for path in reference.rglob("*") if path.is_file()
    }

    json_path, markdown_path = run_multiseed(
        config_path, seeds=2, bootstrap_samples=5,
        output_dir=candidate if override else None,
    )

    target = candidate if override else reference
    assert json_path == target / "multiseed_report.json"
    assert markdown_path == target / "multiseed_report.md"
    assert markdown_path.is_file()
    report = json.loads(json_path.read_text())
    assert report["seeds"] == [13, 14]
    assert set(report["results"]) == set(arms)
    selections = {path.name: json.loads(path.read_text())
                  for path in (target / "runs").glob("*.selection.json")}
    assert selections.keys() == filenames.keys()
    for filename, (arm, seed) in filenames.items():
        assert selections[filename]["arm_id"] == arm
        assert selections[filename]["seed"] == seed
        assert selections[filename]["selection_splits"] == ["train", "val"]
        assert selections[filename]["candidates"]
    if override:
        after = {
            path.relative_to(reference): path.read_bytes()
            for path in reference.rglob("*") if path.is_file()
        }
        assert after == before
    else:
        assert not candidate.exists()
        assert (reference / "unrelated.txt").read_bytes() == before[Path("unrelated.txt")]
