"""Tests for evaluation evidence and reporting."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

from textpredopt.harness.evaluation_evidence import EvaluationEvidenceWriter
from textpredopt.harness.schemas import (
    DecisionRecord,
    Instance,
    PredictionRecord,
    TextDocument,
)


def _records() -> tuple[list[Instance], list[PredictionRecord], list[DecisionRecord]]:
    instance = Instance(
        instance_id="i/unsafe id",
        split="test_id",
        text_docs=[TextDocument("doc-1", "market text", "brief")],
        structured_covariates={"x": 1},
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {"sku_id": "sku-1", "realized_demand": 2.0},
                {"sku_id": "sku-2", "realized_demand": 3.0},
            ]
        },
        optimization_metadata={"coupling_key": "event-1"},
    )
    prediction = PredictionRecord(
        instance_id=instance.instance_id,
        sku_id="sku-1",
        predictor_id="p",
        quantiles={"q10": 1.0, "q50": 2.0, "q90": 3.0},
        split="test_id",
        seed=3,
    )
    prediction2 = PredictionRecord(
        instance_id=instance.instance_id,
        sku_id="sku-2",
        predictor_id="p",
        quantiles={"q10": 1.0, "q50": 3.0, "q90": 4.0},
        split="test_id",
        seed=3,
    )
    decision = DecisionRecord(
        instance_id=instance.instance_id,
        optimizer_id="o",
        orders_by_sku={"sku-1": 2.0, "sku-2": 3.0},
        objective_value=1.0,
        realized_profit=0.5,
        regret=0.2,
    )
    return [instance], [prediction, prediction2], [decision]


def _binary_records() -> tuple[list[Instance], list[PredictionRecord], list[DecisionRecord]]:
    instance = Instance(
        instance_id="binary-1",
        split="val",
        text_docs=[TextDocument("doc-1", "market text", "brief")],
        structured_covariates={"x": 1},
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {"sku_id": "sku-1", "realized_risk_event": 1.0},
                {"sku_id": "sku-2", "realized_risk_event": 0.0},
            ]
        },
        optimization_metadata={"coupling_key": "event-1"},
    )
    policy = {
        "policy_id": "shared_target_domain_v1",
        "target_contract": "binary_event",
        "lower": 0.0,
        "upper": 1.0,
    }
    predictions = [
        PredictionRecord(
            instance_id=instance.instance_id,
            sku_id="sku-1",
            predictor_id="p",
            split="val",
            seed=3,
            prediction_kind="binary_probability",
            probability=0.75,
            raw_probability=0.75,
            output_policy=policy,
        ),
        PredictionRecord(
            instance_id=instance.instance_id,
            sku_id="sku-2",
            predictor_id="p",
            split="val",
            seed=3,
            prediction_kind="binary_probability",
            probability=0.25,
            raw_probability=0.25,
            output_policy=policy,
        ),
    ]
    decision = DecisionRecord(
        instance_id=instance.instance_id,
        optimizer_id="o",
        orders_by_sku={"sku-1": 1.0, "sku-2": 0.0},
        objective_value=1.0,
        realized_profit=0.5,
        regret=0.2,
    )
    return [instance], predictions, [decision]


def test_evidence_round_trip_and_hash_manifest(tmp_path: Path) -> None:
    instances, predictions, decisions = _records()
    root = tmp_path / "evidence"
    writer = EvaluationEvidenceWriter(root, source_paths=(__file__,), run_binding={})
    writer.write_candidate(
        seed=3,
        extractor_id="extractor/with spaces",
        candidate_key='{"l2_penalty":0.0005}',
        split="test_id",
        instances=instances,
        predictions=predictions,
        decisions=decisions,
        losses=[0.25],
        grouping={"document_group": ["doc-1"], "decision_event": ["event-1"]},
        hyperparameters={"l2_penalty": 0.0005},
        selection={"selected": False},
        provenance={"dataset": "synthetic"},
    )
    manifest_path = writer.finalize(
        config={"name": "tiny"}, provenance={"seed": 3},
        report_paths=(), selection_index=[]
    )
    manifest = json.loads(manifest_path.read_text())
    assert manifest["purpose"] == "future_run_replay_only"
    record_path = root / manifest["records"][0]["path"]
    payload = json.loads(record_path.read_text())
    assert payload["instances"][0]["text_docs"][0]["text"] == "market text"
    assert payload["predictions"][0]["quantiles"]["q50"] == 2.0
    assert payload["decisions"][0]["orders_by_sku"] == {"sku-1": 2.0, "sku-2": 3.0}
    actual_hash = hashlib.sha256(record_path.read_bytes()).hexdigest()
    assert manifest["records"][0]["sha256"] == actual_hash
    assert manifest["sha256"][manifest["records"][0]["path"]] == actual_hash
    assert "/" not in record_path.parent.name


def test_evidence_refuses_existing_root_and_duplicate_key(tmp_path: Path) -> None:
    root = tmp_path / "evidence"
    root.mkdir()
    with pytest.raises(FileExistsError):
        EvaluationEvidenceWriter(root, source_paths=(__file__,), run_binding={})

    instances, predictions, decisions = _records()
    writer = EvaluationEvidenceWriter(tmp_path / "fresh", source_paths=(__file__,), run_binding={})
    args = dict(
        seed=3,
        extractor_id="e",
        candidate_key="c",
        split="test_id",
        instances=instances,
        predictions=predictions,
        decisions=decisions,
        losses=[0.25],
        grouping={"document_group": ["doc-1"], "decision_event": ["event-1"]},
        hyperparameters={},
        selection={},
        provenance={},
    )
    writer.write_candidate(**args)
    with pytest.raises(FileExistsError):
        writer.write_candidate(**args)


def test_evidence_allows_harness_equivalent_shuffled_multisku_predictions(
    tmp_path: Path,
) -> None:
    instances, predictions, decisions = _records()
    writer = EvaluationEvidenceWriter(
        tmp_path / "evidence", source_paths=(__file__,), run_binding={}
    )
    writer.write_candidate(
        seed=3,
        extractor_id="e",
        candidate_key="c",
        split="test_id",
        instances=instances,
        predictions=list(reversed(predictions)),
        decisions=decisions,
        losses=[0.25],
        grouping={"document_group": ["doc-1"], "decision_event": ["event-1"]},
        hyperparameters={},
        selection={},
        provenance={},
    )
    writer.finalize(config={}, provenance={}, report_paths=(), selection_index=[])


def test_evidence_rejects_nan(tmp_path: Path) -> None:
    instances, predictions, decisions = _records()
    writer = EvaluationEvidenceWriter(tmp_path / "evidence", source_paths=(__file__,), run_binding={})
    with pytest.raises(ValueError, match="finite numeric"):
        writer.write_candidate(
            seed=3,
            extractor_id="e",
            candidate_key="c",
            split="test_id",
            instances=instances,
            predictions=predictions,
            decisions=decisions,
            losses=[float("nan")],
            grouping={"document_group": ["doc-1"], "decision_event": ["event-1"]},
            hyperparameters={},
            selection={},
            provenance={},
        )


def test_evidence_rejects_traversal_tamper_and_late_writes(tmp_path: Path) -> None:
    instances, predictions, decisions = _records()
    writer = EvaluationEvidenceWriter(tmp_path / "evidence", source_paths=(__file__,), run_binding={})
    args = dict(
        seed=3,
        extractor_id="e",
        candidate_key="c",
        split="../escape",
        instances=instances,
        predictions=predictions,
        decisions=decisions,
        losses=[0.25],
        grouping={"document_group": ["doc-1"], "decision_event": ["event-1"]},
        hyperparameters={},
        selection={},
        provenance={},
    )
    with pytest.raises(ValueError, match="Unsafe"):
        writer.write_candidate(**args)

    args["split"] = "test_id"
    writer.write_candidate(**args)
    record = next((tmp_path / "evidence").rglob("test_id.json"))
    record.write_bytes(record.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        writer.finalize(config={}, provenance={}, report_paths=(), selection_index=[])

    # A clean writer cannot be written or finalized twice.
    clean = EvaluationEvidenceWriter(tmp_path / "clean", source_paths=(__file__,), run_binding={})
    clean.write_candidate(**{**args, "candidate_key": "clean"})
    clean.finalize(config={}, provenance={}, report_paths=(), selection_index=[])
    with pytest.raises(RuntimeError, match="finalized"):
        clean.write_candidate(**{**args, "candidate_key": "late"})
    with pytest.raises(RuntimeError, match="finalized"):
        clean.finalize(config={}, provenance={}, report_paths=(), selection_index=[])


def test_evidence_rejects_misaligned_records(tmp_path: Path) -> None:
    instances, predictions, decisions = _records()
    writer = EvaluationEvidenceWriter(tmp_path / "evidence", source_paths=(__file__,), run_binding={})
    with pytest.raises(ValueError, match="predictions"):
        writer.write_candidate(
            seed=3,
            extractor_id="e",
            candidate_key="c",
            split="test_id",
            instances=instances,
            predictions=[],
            decisions=decisions,
            losses=[0.25],
            grouping={"document_group": ["doc-1"], "decision_event": ["event-1"]},
            hyperparameters={},
            selection={},
            provenance={},
        )


def test_binary_evidence_derives_brier_contract_without_quantiles(tmp_path: Path) -> None:
    instances, predictions, decisions = _binary_records()
    writer = EvaluationEvidenceWriter(
        tmp_path / "binary-evidence", source_paths=(__file__,), run_binding={}
    )
    writer.write_candidate(
        seed=3,
        extractor_id="e",
        # The candidate name is intentionally pinball-looking: records decide
        # the retained metric, never a filename or caller label.
        candidate_key="mean_pinball_loss_candidate",
        split="val",
        instances=instances,
        predictions=predictions,
        decisions=decisions,
        losses=[0.0625],
        grouping={"document_group": ["doc-1"], "decision_event": ["event-1"]},
        hyperparameters={"l2_penalty": 0.0005},
        selection={"metric_name": "mean_pinball_loss"},
        provenance={"prediction_kind": "quantile"},
    )
    manifest_path = writer.finalize(
        config={}, provenance={}, report_paths=(), selection_index=[]
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = json.loads(
        (tmp_path / "binary-evidence" / manifest["records"][0]["path"]).read_text(
            encoding="utf-8"
        )
    )
    assert payload["prediction_kind"] == "binary_probability"
    assert payload["prediction_metric"] == "brier_loss"
    assert payload["loss"]["metric_name"] == "brier_loss"
    assert payload["loss"]["target_field"].endswith("realized_risk_event")
    assert "quantiles" not in payload["loss"]
    assert all("quantiles" not in prediction for prediction in payload["predictions"])


def test_multiseed_evidence_is_opt_in_and_does_not_change_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tiny CPU run has identical reports and call counts with evidence on."""

    import textpredopt.harness.multiseed as multiseed

    configs = {
        "dataset": {
            "provider": "synthetic_latent",
            "dataset_id": "evidence_tiny",
            "split_sizes": {
                "train": 4, "val": 2, "test_id": 2,
                "test_ood_style": 1, "test_ood_regime": 1,
            },
            "season_week": 12,
            "region": "metro",
            "num_skus_per_category": 1,
        },
        "predictor": {
            "predictor_id": "tiny_numpy",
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
    experiment_path = tmp_path / "experiment.json"
    experiment_path.write_text(json.dumps({
        "name": "evidence_tiny",
        "dataset": "dataset.json",
        "predictor": "predictor.json",
        "optimizer": "optimizer.json",
        "extractors": [
            {"extractor": "structured_only", "extractor_id": "structured_only", "schema_version": "demandshift_inventory_v1"},
            {"extractor": "regex_lexicon", "extractor_id": "regex_lexicon", "schema_version": "demandshift_inventory_v1"},
        ],
        "selection": {"search_space": {"l2_penalty": [0.0, 0.1], "log_target": [False]}},
        "artifact_dir": str(tmp_path / "unused"),
        "evaluation_splits": ["test_id", "test_ood_style"],
        "seed": 13,
    }))

    originals = {
        name: getattr(multiseed, name)
        for name in ("generate_instances", "fit_arm", "predict_arm", "decision_records")
    }
    calls = {name: 0 for name in originals}

    def counted(name):
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return originals[name](*args, **kwargs)
        return wrapper

    for name in originals:
        monkeypatch.setattr(multiseed, name, counted(name))

    plain_json, plain_md = multiseed.run_multiseed(
        experiment_path, seeds=2, bootstrap_samples=3, output_dir=tmp_path / "plain"
    )
    plain_bytes = (plain_json.read_bytes(), plain_md.read_bytes())
    plain_calls = calls.copy()
    evidence_json, evidence_md = multiseed.run_multiseed(
        experiment_path,
        seeds=2,
        bootstrap_samples=3,
        output_dir=tmp_path / "with-evidence",
        evaluation_evidence_dir=tmp_path / "evidence",
    )
    assert (evidence_json.read_bytes(), evidence_md.read_bytes()) == plain_bytes
    assert calls == {name: plain_calls[name] * 2 for name in calls}
    assert (tmp_path / "evidence" / "MANIFEST.json").is_file()
    manifest = json.loads((tmp_path / "evidence" / "MANIFEST.json").read_text())
    assert len(manifest["records"]) == 16
    assert len(manifest["selection_index"]) == 8
    binding = manifest["run_binding"]
    assert binding["extraction_cache_mode"] == "off"
    assert binding["extraction_cache_dir"] is None
    assert binding["bootstrap_samples"] == 3
    assert binding["seed_start"] == 13
    assert binding["report_sha256"] == {
        str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (evidence_json, evidence_md)
    }

    monkeypatch.setattr(
        multiseed,
        "generate_instances",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must refuse before generation")),
    )
    with pytest.raises(FileExistsError):
        multiseed.run_multiseed(
            experiment_path,
            seeds=2,
            output_dir=tmp_path / "reject",
            evaluation_evidence_dir=tmp_path / "evidence",
        )
