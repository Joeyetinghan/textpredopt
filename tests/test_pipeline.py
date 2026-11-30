"""Exercise the paper pipeline locally with synthetic inputs and fake replies."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from textpredopt.harness.io import write_jsonl as write_instances
from textpredopt.harness.providers import build_provider
from textpredopt.harness.schemas import Instance, PredictionRecord, TextDocument
from textpredopt.pipeline import __main__ as pipeline_cli
from textpredopt.pipeline import evaluate as evaluation
from textpredopt.pipeline._io import digest, json_rows, write_jsonl
from textpredopt.pipeline.batch import OpenAIBatchBackend, _batch_input, submit_batch
from textpredopt.pipeline.build import build_requests
from textpredopt.pipeline.configuration import MODELS, SCHEMAS, config
from textpredopt.pipeline.evaluate import evaluate
from textpredopt.pipeline.forecast import FitData, forecast, registered, selection
from textpredopt.pipeline.periods import MaterializedPeriod, open_period
from textpredopt.pipeline.portfolio import open_portfolio_period
from textpredopt.pipeline.replies import Replies
from textpredopt.pipeline.run import VLLMBackend, run_requests
from textpredopt.prediction import boosted, capacity_protocol as capacity


@pytest.mark.parametrize("task", SCHEMAS)
def test_default_selects_validation_loss(task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Require both forecasting paths to choose loss when the two metrics disagree."""
    settings = config(task)
    assert settings["task_version"] >= 1
    assert settings["selection"]["criterion"] == settings["predictor"]["selection"]["criterion"] == "predictive"

    def linear_selection(**options: Any) -> SimpleNamespace:
        criterion = options["selection_config"]["criterion"]
        return SimpleNamespace(selected_hyperparameters={"candidate": "loss" if criterion == "predictive" else "regret"})

    candidates = [{"predictive": index, "decision": 5 - index, "hyperparameters": {"candidate_id": str(index)}}
                  for index in range(6)]
    monkeypatch.setattr(selection, "select_from_splits", linear_selection)
    monkeypatch.setattr(selection, "fit_arm", lambda *_args, **_options: None)
    monkeypatch.setattr(selection, "predict_arm", lambda *_args, **_options: ([], None))
    monkeypatch.setattr(registered, "hgb_candidates", lambda *_args, **_options: candidates)
    monkeypatch.setattr(registered, "hgb_test_records", lambda *_args, **_options: [])
    data = FitData(task, 13, (), (), ())
    assert forecast(data, "linear", "notext", tmp_path)[1]["candidate"] == "loss"
    assert forecast(data, "boosted", "notext", tmp_path)[1]["candidate_id"] == "0"
    assert forecast(data, "linear", "notext", tmp_path, selection_mode="validation_regret")[1]["candidate"] == "regret"
    assert forecast(data, "boosted", "notext", tmp_path, selection_mode="validation_regret")[1]["candidate_id"] == "5"


@pytest.mark.parametrize("method", ("notext", "tfidf", "granite", "embgemma", "pred", "dec"))
def test_retail_forecast_config(method: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the paper's linear settings and the method-specific boosted cap."""
    linear_select = Mock(return_value=SimpleNamespace(selected_hyperparameters={"l2_penalty": 0.05}))
    linear_refit = Mock()
    candidates = [{"predictive": index, "hyperparameters": candidate}
                  for index, candidate in enumerate(boosted.GRID)]
    boosted_select = Mock(return_value=candidates)
    boosted_refit = Mock(return_value=[])
    monkeypatch.setattr(selection, "select_from_splits", linear_select)
    monkeypatch.setattr(selection, "fit_arm", linear_refit)
    monkeypatch.setattr(selection, "predict_arm", Mock(return_value=([], None)))
    monkeypatch.setattr(registered, "hgb_candidates", boosted_select)
    monkeypatch.setattr(registered, "hgb_test_records", boosted_refit)
    data = FitData("amazon", 13, (), (), ())
    extractor = None if method in {"notext", "tfidf"} else Mock(extract_all=Mock(return_value=[]))

    forecast(data, "linear", method, tmp_path, extractor=extractor)
    options = linear_select.call_args.kwargs
    predictor = options["predictor_config"]
    assert linear_refit.call_args.args[2] == predictor
    assert predictor["predictor_id"] == "group1_quantile_linear_amazon_v2"
    assert predictor["epochs"] == 400
    assert predictor["learning_rate"] == 0.05
    assert predictor["output_cap"] == "train_max"
    assert "feature_policy_id" not in predictor
    assert predictor["context_fields"] == ["quarter_of_year", "horizon_quarters", "demand_scale", "num_text_docs"]
    assert predictor["candidate_grid"]["l2_penalty"] == [5e-6, 5e-5, 0.0005, 0.005, 0.05, 0.5]
    assert options["selection_config"]["criterion"] == "predictive"
    assert options["selection_config"]["refit_on_train_val"] is False

    forecast(data, "boosted", method, tmp_path, extractor=extractor)
    predictor = boosted_select.call_args.kwargs["predictor_cfg"]
    assert boosted_refit.call_args.kwargs["predictor_cfg"] == predictor
    assert predictor["output_cap"] == ("train_max" if method == "notext" else None)
    assert "context_fields" not in predictor
    assert predictor["feature_policy_task"] == "amazon_assortment"
    assert predictor["feature_policy_target_field"] == "realized_demand"


def test_retail_linear_projects_native_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context = {
        "quarter_of_year": 1, "horizon_quarters": 1, "demand_scale": 100, "num_text_docs": 1,
        "task_type": "assortment", "target_quarter": "2018Q1", "label_type": "review_count",
        "split_semantic": "train", "anchor_date": "2018-01-01", "extra_numeric_field": 5,
    }
    fit_row = Instance(
        "train-item", "train", [TextDocument("review", "Synthetic review", "fixture")],
        {"context": context, "skus": [{"sku_id": "item", "history_demand_lag_1": 0.1}]},
        None, {"sku_targets": [{"sku_id": "item", "realized_demand": 0.1,
                                "oracle_quantiles": {"q10": 0.0, "q50": 0.1, "q90": 0.2}}]}, {},
    )
    test_row = replace(fit_row, instance_id="test-item", split="test_id", uncertainty_targets={})
    build_table = selection.build_feature_table
    tables = []

    def record_table(*args: Any, **kwargs: Any) -> Any:
        table, vectorizer = build_table(*args, **kwargs)
        tables.append(table)
        return table, vectorizer

    monkeypatch.setattr(selection, "build_feature_table", record_table)
    monkeypatch.setattr(selection, "select_from_splits",
                        Mock(return_value=SimpleNamespace(selected_hyperparameters={"l2_penalty": 0.05})))
    records, _ = forecast(FitData("amazon", 13, [fit_row], [], [test_row]), "linear", "notext", tmp_path)
    assert [record.instance_id for record in records] == ["test-item"]
    assert len(tables) == 2
    expected = {"context.quarter_of_year", "context.horizon_quarters", "context.demand_scale", "context.num_text_docs"}
    for table in tables:
        assert {name for name in table.feature_dicts[0] if name.startswith("context.")} == expected
        assert "sku.history_demand_lag_1" in table.feature_names


def test_monthly_patch_default_selects_pooled_brier(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Require the public monthly path to select pooled Brier before refitting."""
    from textpredopt.pipeline import patching
    from textpredopt.pipeline.evaluate import evaluate_period
    from textpredopt.pipeline.patch_inputs import PatchMonth

    month = "2025-06"
    plan = capacity.origin_schedule(month)
    settings = config("cyberpatch")
    assert settings["monthly_predictor"]["selection"]["criterion"] == "predictive"
    linear_grid = settings["monthly_predictor"]["candidate_grid"]
    winners = (linear_grid["candidate_ids"][0], boosted.GRID[0]["candidate_id"])
    item = SimpleNamespace(structured_covariates={"skus": [{"sku_id": "item"}]})
    cohort = SimpleNamespace(split="train", features=lambda _split: [item], costs={}, events={"item": 1.0})
    source = SimpleNamespace(settings=settings, months={fold["fold_month"]: cohort for fold in plan["forward_folds"]},
                             fold=lambda *_args: None)
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    origin = open_period("cyberpatch", seed=13)
    assert isinstance(origin, PatchMonth)
    assert origin.unit == month
    monkeypatch.setattr(PatchMonth, "features", lambda *_args: [item])
    monkeypatch.setattr(patching, "_MonthlyFeatures", lambda *_args: source)
    monkeypatch.setattr(patching, "_fit",
                        lambda _features, _family, candidate, *_args: np.asarray([float(candidate in winners)]))
    monkeypatch.setattr(capacity, "calibrate_winner", lambda **_options: None)
    monkeypatch.setattr(capacity, "apply_calibration", lambda _calibration, raw: raw)
    monkeypatch.setattr(capacity, "select_candidate", lambda **_options: pytest.fail("default selected by regret"))
    monkeypatch.setattr(patching, "_score", lambda _origin, token: registered.verify_commit(token)["selection"])
    results = evaluate_period(origin, methods=("notext",), families=("linear", "boosted"), work=tmp_path)
    assert results == [{"winner": winner} for winner in winners]


@pytest.fixture
def inventory(tmp_path: Path) -> MaterializedPeriod:
    """Stage a small Inventory Planning period with recognizable test outcomes."""
    config_path = Path(__file__).resolve().parents[1] / "configs/dataset/demandshift_inventory_v2.yaml"
    settings = json.loads(config_path.read_text(encoding="utf-8"))
    settings["split_sizes"] = {"train": 12, "val": 4, "test_id": 3}
    provider = build_provider(settings)
    for split in settings["split_sizes"]:
        items = provider.build(split, seed=7)
        if split == "test_id":
            for item in items:
                item.semantic_targets_optional["private_note"] = "example-private-outcome"
                for target in item.uncertainty_targets["sku_targets"]:
                    target["realized_demand"] = 376512.125
        write_instances(items, tmp_path / f"{split}.jsonl")
    return MaterializedPeriod("demandshift", "7", 7, tmp_path)


def _schema_example(schema: dict[str, Any]) -> Any:
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    if schema["type"] == "array":
        item = schema["items"]
        id_field, identifiers = next(((key, value["enum"]) for key, value in item["properties"].items()
                                      if "enum" in value and len(value["enum"]) == schema["minItems"]),
                                     ("sku_id", None))
        if identifiers is None:
            # The narrowed Gemma-E2B Direct schema lists no identifiers, so the reply must name them.
            return [{**_schema_example(item), id_field: "a"}]
        return [{**_schema_example(item), id_field: identifier} for identifier in identifiers]
    if schema["type"] == "object":
        return {key: _schema_example(value) for key, value in schema["properties"].items()}
    return False if schema["type"] == "boolean" else 0.0


def test_build_requests_are_target_free(inventory: MaterializedPeriod, tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """Check split counts, frozen schemas, decision framing, and outcome scrubbing."""
    evidence = inventory.features("test_id")[0].text_docs[0].text

    def unexpected_labels(self: MaterializedPeriod, split: str) -> list[Instance]:
        """Fail if the build tries to use a labeled split."""
        raise AssertionError(f"Build opened {split} labels")

    monkeypatch.setattr(MaterializedPeriod, "labeled", unexpected_labels)
    bundle = tmp_path / "requests.jsonl"
    count = build_requests([inventory], methods=("pred", "dec", "direct"), model="gemma_e2b", output=bundle)
    rows = list(json_rows(bundle))
    assert count == len(rows) == 45
    assert Counter(row["method"] for row in rows) == {"pred": 19, "dec": 19, "direct": 7}
    assert len({row["id"] for row in rows}) == count
    assert "376512.125" not in bundle.read_text() and "example-private-outcome" not in bundle.read_text()
    test = {row["method"]: row for row in rows if row["members"][0][1] == "test_id"
            and evidence in row["body"]["messages"][0]["content"]}
    assert test.keys() == {"pred", "dec", "direct"}
    assert test["pred"]["schema"] == test["dec"]["schema"]
    assert test["pred"]["body"]["messages"] != test["dec"]["body"]["messages"]
    assert "Prompt mode: decision_aware" in test["direct"]["body"]["messages"][0]["content"]
    assert "newsvendor" in test["direct"]["body"]["messages"][0]["content"]
    assert "predictions" in test["direct"]["schema"]["properties"]


@pytest.mark.parametrize("alias_only", [False, True])
def test_vllm_and_extraction_replay(inventory: MaterializedPeriod, tmp_path: Path,
                                   monkeypatch: pytest.MonkeyPatch, alias_only: bool) -> None:
    """Run fake Gemma replies through the extraction and direct forecast interfaces."""
    bundle, output = tmp_path / "requests.jsonl", tmp_path / "replies.jsonl"
    count = build_requests([inventory], methods=("pred", "direct"), model="gemma_e2b", output=bundle)
    revision = "0" * 40
    monkeypatch.setenv("TEXTPREDOPT_VLLM_MODEL_REVISION", revision)

    def transport(url: str, body: dict[str, Any]) -> dict[str, Any]:
        """Return a valid example response for either request schema."""
        assert url == "http://localhost:8000/v1/chat/completions"
        schema = body["response_format"]["json_schema"]["schema"]
        served = revision if not alias_only and "predictions" in schema["properties"] else body["model"]
        return {"model": served,
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(_schema_example(schema))}}]}

    assert run_requests(bundle, output, VLLMBackend("http://localhost:8000/v1", transport=transport)) == count
    results = list(json_rows(output))
    assert {reply["status"] for reply in results} == {"ok"}
    alias = MODELS["gemma_e2b"]
    qualified = f"{alias}@{revision}"
    assert {reply["served_model"] for reply in results} == ({qualified} if alias_only else {revision, qualified})
    assert all(reply.get("served_model_source") == ("configured" if reply["served_model"] == qualified else None)
               for reply in results)
    scores = tmp_path / "model.csv"
    assert evaluate([inventory], methods=("pred", "direct"), families=("linear",), model="gemma_e2b",
                    replies=Replies(bundle, output), work=tmp_path / "work", output=scores) == 2
    with scores.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {row["method"] for row in rows} == {"Gemma-E2B-Pred", "Gemma-E2B-Direct"}
    assert {row["selection_rule"] for row in rows} == {"validation_loss"}
    assert {row["model_revision"] for row in rows} == ({f"{alias}@expected:{revision}"} if alias_only else {qualified})
    for field in ("dataset_revision", "config_revision"):
        a, b = (row[field] for row in rows)
        assert a == b and a.startswith("sha256:")


@pytest.mark.parametrize(
    "task,family,model,training_rows,expected_fallback,expected_neutral",
    [
        ("amazon", "linear", "gemma_e2b", 1, 2, 0),
        ("amazon", "boosted", "gemma_e2b", 1, 2, 0),
        ("stocknet", "linear", "gemma_e4b", 2, 0, 1),
        ("stocknet", "linear", "gemma_31b", 2, 0, 1),
        ("timemmd", "linear", "gemma_e2b", 1, 1, 0),
        ("timemmd", "boosted", "gemma_e2b", 1, 0, 1),
        ("cyberpatch", "linear", "gemma_e2b", 1, 0, 1),
        ("cyberpatch", "boosted", "gemma_e2b", 1, 0, 1),
    ],
)
def test_pred_dec_match_archived_invalid_reply_policies(
    task: str, family: str, model: str, training_rows: int, expected_fallback: int, expected_neutral: int,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selection sees full validation cohorts and test scoring keeps all rows."""
    from textpredopt.pipeline import evaluate as evaluation

    def rows(split: str) -> list[Instance]:
        return [Instance(f"{split}-{index}", split, [TextDocument(f"doc-{index}", "Synthetic text", "fixture")], {}, None, {},
                         {"coupling_key": str(index == 2)}) for index in range(3)]

    period = MaterializedPeriod(task, "1", 13, tmp_path)
    data = FitData(task, period.seed, rows("train"), rows("val"), rows("test_id"))
    invalid = {split: {f"{split}-0"} for split in ("train", "val", "test_id")}
    monkeypatch.setattr(evaluation, "ReplyFeatures", Mock(return_value=SimpleNamespace(invalid=invalid)))
    monkeypatch.setattr(evaluation, "RequestBuilder", Mock())

    def fake_forecast(fit: FitData, _family: str, method: str, _work: Path, **_options: Any) -> tuple[list[PredictionRecord], dict]:
        assert fit.validation == data.validation
        assert len(fit.train) == (3 if method == "notext" else training_rows)
        values: dict[str, Any] = {"quantiles": {"q10": 0.0, "q50": 0.5, "q90": 1.0}}
        if task == "timemmd":
            values = {"prediction_kind": "binary_probability", "probability": 0.5, "raw_probability": 0.5,
                      "output_policy": {"policy_id": "shared_target_domain_v1", "target_contract": "binary_event",
                                        "lower": 0.0, "upper": 1.0}}
        return [PredictionRecord(item.instance_id, "sku", method, split=item.split, **values) for item in fit.test], {}

    monkeypatch.setattr(evaluation, "forecast", fake_forecast)
    replies = Mock(spec=Replies)
    results = evaluation._predict(period, data, ("pred", "dec"), (family,), tmp_path, model, replies, None, "validation_loss")
    for result in results:
        assert len(result.records) == 3
        assert result.selected["validation_invalid_reply_count"] == 1
        assert result.selected["fallback_count"] == expected_fallback
        assert result.selected["neutral_feature_count"] == expected_neutral
        assert sum(record.predictor_id == "notext" for record in result.records) == expected_fallback


def test_failed_boosted_retail_rows_reuse_capped_no_text_forecast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed extraction receives the published capped No-text forecast, not a separate uncapped fit."""
    from textpredopt.pipeline import evaluate as evaluation

    def rows(split: str) -> list[Instance]:
        return [Instance(f"{split}-{index}", split, [TextDocument(f"doc-{index}", "Synthetic text", "fixture")], {}, None, {},
                         {"coupling_key": str(index)}) for index in range(3)]

    def fake_records(_train: Any, _validation: Any, test: Any, **options: Any) -> list[PredictionRecord]:
        capped = options["predictor_cfg"]["output_cap"] == "train_max"
        value = 9.0 if capped else 1.0
        return [PredictionRecord(item.instance_id, "sku", options["tag"], split=item.split,
                                 quantiles={"q10": value - 1, "q50": value, "q90": value + 1}) for item in test]

    candidates = [{"predictive": index, "hyperparameters": candidate} for index, candidate in enumerate(boosted.GRID)]
    monkeypatch.setattr(registered, "hgb_candidates", lambda *_args, **_options: candidates)
    monkeypatch.setattr(registered, "hgb_test_records", fake_records)
    data = FitData("amazon", 13, rows("train"), rows("val"), rows("test_id"))
    period = MaterializedPeriod("amazon", "1", 13, tmp_path)
    invalid = {split: {f"{split}-0"} for split in ("train", "val", "test_id")}
    extractor = Mock(invalid=invalid, fit=Mock(), extract_all=Mock(return_value=[]))
    monkeypatch.setattr(evaluation, "ReplyFeatures", Mock(return_value=extractor))
    monkeypatch.setattr(evaluation, "RequestBuilder", Mock())
    baseline = evaluation._predict(period, data, ("notext",), ("boosted",), tmp_path, None, None, None, "validation_loss")[0]
    result = evaluation._predict(period, data, ("pred",), ("boosted",), tmp_path, "gemma_e2b", Mock(spec=Replies), None,
                                 "validation_loss")[0]
    expected = {item.instance_id: item.quantiles for item in baseline.records}
    actual = {item.instance_id: item.quantiles for item in result.records}
    assert actual["test_id-0"] == expected["test_id-0"]
    assert actual["test_id-0"]["q50"] == 9.0
    assert actual["test_id-1"]["q50"] == 1.0
    assert result.selected["fallback_count"] == 1


def _write_build(root: Path, stamp: str, *, seed: int = 13, edit: bool = False) -> MaterializedPeriod:
    """Write a small Retail-style build whose manifest carries a timestamp and local path."""
    directory = root / f"s{seed}" / "instances"
    directory.mkdir(parents=True)
    for split in ("train", "val", "test_id"):
        value = "edited" if edit and split == "val" else "same"
        (directory / f"{split}.jsonl").write_text(json.dumps({"split": split, "value": value}) + "\n")
    (root / "manifest.json").write_text(json.dumps({"generated_at_utc": stamp, "output_dir": str(root)}))
    return MaterializedPeriod("amazon", str(seed), seed, directory)


def test_dataset_revision_ignores_build_time_and_tracks_content(tmp_path: Path) -> None:
    """Identical builds share a revision; an edited split changes it."""
    from textpredopt.pipeline.evaluate import _dataset_revision

    first = _dataset_revision(_write_build(tmp_path / "a", "2026-01-01T00:00:00+00:00"))
    second = _dataset_revision(_write_build(tmp_path / "b", "2026-06-30T12:34:56+00:00"))
    edited = _dataset_revision(_write_build(tmp_path / "c", "2026-01-01T00:00:00+00:00", edit=True))
    assert first == second and first.startswith("sha256:")
    assert edited != first


def test_standalone_instances_revision_ignores_parent_and_sibling_build(tmp_path: Path) -> None:
    """The same three split files identify a standalone directory after a move."""
    from textpredopt.pipeline.evaluate import _dataset_revision

    standalone = tmp_path / "trial-a" / "instances"
    standalone.mkdir(parents=True)
    for split in ("train", "val", "test_id"):
        (standalone / f"{split}.jsonl").write_text(f'{{"split": "{split}"}}\n')
    period = MaterializedPeriod("amazon", "13", 13, standalone)
    revision = _dataset_revision(period)
    sibling = _write_build(tmp_path, "2026-01-01")
    assert _dataset_revision(period) == revision

    renamed = standalone.parent.rename(tmp_path / "trial-b") / "instances"
    period = replace(period, directory=renamed)
    assert _dataset_revision(period) == revision

    rolling_revision = _dataset_revision(sibling)
    second_period = _write_build(tmp_path, "2026-01-01", seed=14)
    assert _dataset_revision(sibling) == _dataset_revision(second_period) != rolling_revision
    assert _dataset_revision(period) == revision

    (renamed / "val.jsonl").write_text('{"split": "val", "updated": true}\n')
    assert _dataset_revision(period) != revision


def test_stock_revision_uses_input_and_label_digests(tmp_path: Path) -> None:
    """Stock identity excludes the manifest timestamp, and labels are checked against a manifest digest."""
    from textpredopt.pipeline.evaluate import _dataset_revision
    from textpredopt.pipeline.portfolio import PortfolioPeriod

    def build(root: Path, stamp: str, label: str) -> PortfolioPeriod:
        (root / "target-free-origins").mkdir(parents=True)
        (root / "private-labels").mkdir()
        (root / "target-free-origins" / "origin-01.json").write_text('{"origin_id": "o1"}')
        (root / "private-labels" / "train.jsonl").write_text(label)
        (root / "target-free-manifest.json").write_text(json.dumps({"generated_at_utc": stamp, "target_free_files": []}))
        return PortfolioPeriod(1, root)

    first = _dataset_revision(build(tmp_path / "a", "2026-01-01", '{"row_id": "o1:0", "label": 1.0}\n'))
    second = _dataset_revision(build(tmp_path / "b", "2026-02-02", '{"row_id": "o1:0", "label": 1.0}\n'))
    edited = _dataset_revision(build(tmp_path / "c", "2026-01-01", '{"row_id": "o1:0", "label": 2.0}\n'))
    assert first == second != edited
    period = PortfolioPeriod(1, tmp_path / "a")
    manifest = tmp_path / "a" / "target-free-manifest.json"
    manifest.write_text(json.dumps({"target_free_files": [], "label_files": [{"path": "train.jsonl", "sha256": "0" * 64}]}))
    with pytest.raises(ValueError, match="labels differ from the manifest"):
        period._check_label_pin("train.jsonl", b"changed")


def test_openai_batch_round_trip(tmp_path: Path) -> None:
    """Submit and collect a Responses Batch with a fake client and per-request failures."""
    bundle, output = tmp_path / "requests.jsonl", tmp_path / "replies.jsonl"
    schema = {"type": "object", "properties": {"value": {"type": "number"}}, "required": ["value"]}
    write_jsonl(bundle, ({"id": key, "body": {"model": "gpt-6-luna"}, "schema": schema}
                         for key in ("missing", "valid", "missing-body", "limited", "unavailable", "expired")))
    batch = SimpleNamespace(id="batch-example", status="expired", output_file_id="replies", error_file_id="errors")

    def create_file(*, file: tuple[str, Any], purpose: str) -> SimpleNamespace:
        """Check the upload contains Responses API requests."""
        assert purpose == "batch"
        assert {json.loads(line)["url"] for line in file[1]} == {"/v1/responses"}
        return SimpleNamespace(id="requests")

    def create_batch(**values: Any) -> SimpleNamespace:
        """Record the uploaded file identity and bundle hash."""
        assert values["input_file_id"] == "requests"
        batch.metadata = values["metadata"]
        return batch

    def download(file_id: str) -> SimpleNamespace:
        """Return successful, failed, and incomplete responses across the two files."""
        reply = {"status": "completed", "output": [{"type": "message", "content": [
            {"type": "output_text", "text": '{"value": 0.5}'}]}]}
        entries = {
            "replies": [{"custom_id": "valid", "response": {"status_code": 200, "body": reply}},
                        {"custom_id": "missing-body", "response": {"status_code": 200}}],
            "errors": [{"custom_id": "limited", "response": {"status_code": 429}},
                       {"custom_id": "unavailable", "response": {"status_code": 503}},
                       {"custom_id": "expired", "error": {"code": "batch_expired"}}],
        }
        return SimpleNamespace(text="\n".join(map(json.dumps, entries[file_id])))

    client = SimpleNamespace(files=SimpleNamespace(create=create_file, content=download),
                             batches=SimpleNamespace(create=create_batch, retrieve=lambda _: batch))
    assert submit_batch(bundle, client=client) == batch.id
    assert run_requests(bundle, output, OpenAIBatchBackend(batch.id, client=client)) == 6
    assert list(json_rows(output)) == [
        {"id": "valid", "status": "ok", "raw_output": {"value": 0.5}},
        {"id": "missing-body", "status": "missing_status", "raw_output": None},
        {"id": "limited", "status": "http_429", "raw_output": None},
        {"id": "unavailable", "status": "http_503", "raw_output": None},
        {"id": "expired", "status": "batch_expired", "raw_output": None},
        {"id": "missing", "status": "missing_execution", "raw_output": None},
    ]


@pytest.mark.parametrize("separator", ["\u2028", "\u2029"], ids=["line-separator", "paragraph-separator"])
def test_openai_batch_preserves_unicode_separators(separator: str, tmp_path: Path) -> None:
    bundle, output = tmp_path / "requests.jsonl", tmp_path / "replies.jsonl"
    schema = {"type": "object", "properties": {"value": {"type": "string"}}, "required": ["value"]}
    ids = ("first", "second")
    requests = [{"id": key, "body": {"model": MODELS["gpt6_luna"]}, "schema": schema} for key in ids]
    write_jsonl(bundle, requests)
    values = (f"before{separator}after", "plain")
    lines = []
    for key, value in zip(ids, values, strict=True):
        content = {"type": "output_text", "text": json.dumps({"value": value}, ensure_ascii=False)}
        body = {"status": "completed", "output": [{"type": "message", "content": [content]}]}
        lines.append(json.dumps({"custom_id": key, "response": {"status_code": 200, "body": body}}, ensure_ascii=False))
    batch = SimpleNamespace(status="completed", output_file_id="output", error_file_id=None,
                            metadata={"bundle_sha256": digest(_batch_input(requests))})
    client = SimpleNamespace(batches=SimpleNamespace(retrieve=Mock(return_value=batch)),
                             files=SimpleNamespace(content=Mock(return_value=SimpleNamespace(text="\n".join(lines)))))
    assert run_requests(bundle, output, OpenAIBatchBackend("batch-example", client=client)) == 2
    assert [(row["id"], row["status"], row["raw_output"]["value"]) for row in json_rows(output)] == [
        ("first", "ok", values[0]), ("second", "ok", values[1]),
    ]


@pytest.mark.parametrize("collision", ["run-requests", "evaluate-requests", "evaluate-replies"])
@pytest.mark.parametrize("symlink", [False, True], ids=["same-path", "symlink"])
def test_pipeline_rejects_output_aliases_before_work(
    collision: str, symlink: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    bundle, replies = tmp_path / "requests.jsonl", tmp_path / "replies.jsonl"
    write_jsonl(bundle, [{"id": "request", "model": "gemma_e2b", "body": {"model": MODELS["gemma_e2b"]}, "members": []}])
    write_jsonl(replies, [{"id": "request", "status": "ok", "raw_output": {}}])
    before = {path: path.read_bytes() for path in (bundle, replies)}
    source = replies if collision == "evaluate-replies" else bundle
    output = source
    if symlink:
        output = tmp_path / "alias"
        output.symlink_to(source.name)
    inference, training = Mock(side_effect=AssertionError("started inference")), Mock(side_effect=AssertionError("started training"))
    monkeypatch.setattr(VLLMBackend, "replies", inference)
    monkeypatch.setattr(evaluation, "evaluate", training)
    monkeypatch.setattr(pipeline_cli, "_periods", lambda _: [])
    if collision == "run-requests":
        args = ["run", str(bundle), "--output", str(output)]
    else:
        args = ["evaluate", "--task", "demandshift", "--seeds", "7", "--methods", "pred", "--model", "gemma_e2b",
                "--requests", str(bundle), "--replies", str(replies), "--output", str(output)]
    with pytest.raises(SystemExit) as exc:
        pipeline_cli.main(args)
    assert exc.value.code != 0
    assert "Output path resolves to input file" in capsys.readouterr().err
    inference.assert_not_called()
    training.assert_not_called()
    assert {path: path.read_bytes() for path in before} == before
    assert not symlink or output.is_symlink()


def test_documented_batch_loop_stops_and_resumes_from_receipts(tmp_path: Path) -> None:
    guide = Path(__file__).resolve().parents[1] / "docs" / "PIPELINE.md"
    text = guide.read_text(encoding="utf-8")
    assert ("If submission may have succeeded before the receipt was saved, check the provider’s batch list "
            "for the matching `bundle_sha256` and save its batch ID before resuming.") in text
    loop, = (block for block in text.split("```bash\n")[1:] if "batch_id=$(python" in block.split("```")[0])
    loop = loop.split("```")[0]
    parts = tmp_path / "parts"
    parts.mkdir()
    for number in (1, 2, 3):
        (parts / f"part-{number:05d}.jsonl").touch()
    first, second, third = (parts / f"part-{number:05d}.id" for number in (1, 2, 3))
    initial_receipt = b"existing-batch-id\n"
    first.write_bytes(initial_receipt)
    stub = tmp_path / "python"
    stub.write_text('part=${4##*/}\nprintf "%s\\n" "$part" >> "$work/submitted"\n'
                    'if [ "$part" = part-00002.jsonl ] && [ "$REJECT_PART_TWO" = 1 ]; then exit 17; fi\n'
                    'printf "batch-%s\\n" "${part%.jsonl}"\n', encoding="utf-8")
    stub.chmod(0o755)
    env = dict(os.environ, work=str(tmp_path), PATH=os.pathsep.join((str(tmp_path), os.environ["PATH"])))

    rejected = subprocess.run(["bash", "-c", loop], env=dict(env, REJECT_PART_TWO="1"), capture_output=True)
    assert rejected.returncode == 17
    assert first.read_bytes() == initial_receipt and not second.exists() and not third.exists()
    log = tmp_path / "submitted"
    assert log.read_text().splitlines() == ["part-00002.jsonl"]

    resumed = subprocess.run(["bash", "-c", loop], env=dict(env, REJECT_PART_TWO="0"), capture_output=True)
    assert resumed.returncode == 0, resumed.stderr
    assert first.read_bytes() == initial_receipt
    assert second.read_bytes() == b"batch-part-00002\n" and third.read_bytes() == b"batch-part-00003\n"
    assert log.read_text().splitlines() == ["part-00002.jsonl", "part-00002.jsonl", "part-00003.jsonl"]


def test_evaluate_commits_before_scoring(inventory: MaterializedPeriod, tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    """Refit two predictors and verify the paper CSV and pre-label commits."""
    work, output = tmp_path / "work", tmp_path / "per_unit.csv"
    load_labels: Callable[[MaterializedPeriod, str], list[Instance]] = MaterializedPeriod.labeled
    label_reads = []

    def checked_labels(self: MaterializedPeriod, split: str) -> list[Instance]:
        """Require both predictions to be committed before opening test outcomes."""
        label_reads.append(split)
        if split == "test_id":
            commits = [json.loads(path.read_text()) for path in work.rglob("*.commit.json")]
            assert len(commits) == 3
            assert all(commit["test_labels_read"] is False for commit in commits)
        return load_labels(self, split)

    monkeypatch.setattr(MaterializedPeriod, "labeled", checked_labels)
    assert evaluate([inventory], methods=("notext", "tfidf"), families=("linear",), output=output, work=work) == 2
    assert label_reads == ["train", "val", "test_id"]
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["task"], row["unit"], row["predictor"], row["method"]) for row in rows] == [
        ("demandshift", "7", "linear", "No-text"), ("demandshift", "7", "linear", "TF-IDF"),
    ]
    assert all(math.isfinite(float(row[metric])) for row in rows for metric in ("loss", "regret", "mae", "pinball3"))
    assert math.isfinite(float(rows[0]["regret_hashed"]))
    assert rows[1]["regret_hashed"] == ""


@pytest.mark.parametrize("task", ("amazon", "stocknet"))
def test_median_decision_reports_median_loss(
    task: str, inventory: MaterializedPeriod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Report median pinball while retaining three-level pinball for the appendix."""
    from textpredopt.pipeline import evaluate as evaluator

    period = replace(inventory, task=task)
    forecasts = [
        PredictionRecord(item.instance_id, sku["sku_id"], "fixture",
                         {"q10": 0.0, "q50": 376508.125, "q90": 400000.0}, split="test_id")
        for item in period.features("test_id")
        for sku in item.structured_covariates["skus"]
    ]
    predicted = evaluator.Forecast("linear", "No-text", forecasts, {})
    monkeypatch.setattr(evaluator, "_predict", lambda *_args: [predicted])
    monkeypatch.setattr(registered, "score_committed", lambda *_args, **_options: {"predictive": 9.0, "regret": 1.0})
    row, = evaluator.evaluate_period(period, methods=("notext",), families=("linear",), work=tmp_path)
    assert (row["loss"], row["mae"], row["pinball3"], row["regret"]) == (2.0, 4.0, 9.0, 1.0)


def test_add_task_guide_fuel_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stage a copied Fuel config and evaluate its registered pairs through the harness."""
    import shutil

    from test_timemmd_rolling import _config as fuel_input_config, _materializer_module
    from textpredopt.harness.cli import main as harness
    from textpredopt.harness.registry import PIPELINE_CONFIGS, load_task_registry
    from textpredopt.pipeline import configuration, periods

    root = Path(__file__).resolve().parents[1]
    inputs = tmp_path / "data"
    _materializer_module().materialize(
        fuel_input_config(), output_dir=inputs / "fuel_demo_rolling", seed_start=13, origins=1,
    )
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(inputs))
    monkeypatch.setitem(configuration.SCHEMAS, "fuel_demo", "fuel_purchase_timing")
    monkeypatch.setitem(periods.ROLLING_INPUTS, "fuel_demo", ("fuel_demo_rolling", "fuel_demo"))
    settings = config("timemmd")
    settings.update(predictor_families=["linear"], methods={"notext": "structured_only", "tfidf": "tfidf"})
    package = tmp_path / PIPELINE_CONFIGS.parent
    (package / "configs").mkdir(parents=True)
    monkeypatch.setattr(configuration, "files", lambda _package: package)
    configuration_path = PIPELINE_CONFIGS / "fuel_demo.json"
    (tmp_path / configuration_path).write_text(json.dumps(settings), encoding="utf-8")
    registry_path = tmp_path / "registry" / "guide.json"
    registry_path.parent.mkdir()
    base = load_task_registry(root / "configs/textpredopt-core-0.1.0.yaml", verify_hashes=False).cell("timemmd_energy")
    for name in (base.experiment, "configs/dataset/timemmd_energy_rolling.yaml"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, tmp_path / name)
    cell = {**base.to_dict(), "name": "fuel_demo", "pipeline_task": "fuel_demo", "seeds": [13],
            "content": [str(configuration_path)]}
    registry_path.write_text(json.dumps({"registry_version": registry_path.stem, "tasks": [cell]}), encoding="utf-8")
    assert harness(["--registry", str(registry_path), "registry", "--update-hashes"]) == 0
    output = tmp_path / "output/fuel_demo.csv"
    assert harness(["--registry", str(registry_path), "run", "fuel_demo", "--output", str(output)]) == 0
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert {(row["predictor"], row["method"]) for row in rows} == {("linear", "No-text"), ("linear", "TF-IDF")}
    assert all(math.isfinite(float(row["regret"])) for row in rows)
    from textpredopt.pipeline.periods import prompt_view

    period = open_period("fuel_demo", 13)
    assert all(not prompt_view("fuel_demo", item).uncertainty_targets for item in period.features("test_id"))


def test_add_method_guide_requires_an_explicit_pair(
    inventory: MaterializedPeriod, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Run the unigram comparison and reject the same method on Patch."""
    import shutil

    from textpredopt.pipeline import configuration, periods
    from textpredopt.pipeline.__main__ import main as pipeline

    inventory_settings = config("demandshift")
    patch_settings = config("cyberpatch")
    inventory_settings["tfidf_unigrams"] = {
        **inventory_settings["tfidf"], "extractor_id": "tfidf_unigrams", "ngram_range": [1, 1],
    }
    inventory_settings["methods"]["tfidf_unigrams"] = "tfidf"
    monkeypatch.setitem(configuration.FEATURE_METHODS, "tfidf_unigrams", "TF-IDF unigrams")
    package = tmp_path / "package"
    (package / "configs").mkdir(parents=True)
    for task, settings in (("demandshift", inventory_settings), ("cyberpatch", patch_settings)):
        (package / "configs" / f"{task}.json").write_text(json.dumps(settings), encoding="utf-8")
    monkeypatch.setattr(configuration, "files", lambda _package: package)
    inputs = tmp_path / "data"
    staging = inputs / periods.INVENTORY_INPUTS / "seed-07"
    staging.mkdir(parents=True)
    for split in ("train", "val", "test_id"):
        shutil.copyfile(inventory.directory / f"{split}.jsonl", staging / f"{split}.jsonl")
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(inputs))
    output = tmp_path / "output/inventory_unigrams.csv"
    assert pipeline(["evaluate", "--task", "demandshift", "--seeds", "7",
                     "--methods", "notext", "tfidf_unigrams", "--output", str(output)]) == 0
    with output.open(newline="") as stream:
        assert {row["method"] for row in csv.DictReader(stream)} == {"No-text", "TF-IDF unigrams"}
    commits = {}
    for path in (output.with_suffix(".work") / "predictions").glob("*.commit.json"):
        commit = json.loads(path.read_text())
        commits[commit["arm"]] = [row["instance_id"] for row in commit["predictions"]]
    assert commits["TF-IDF unigrams"] == commits["No-text"]
    with pytest.raises(SystemExit, match="2"):
        pipeline(["evaluate", "--task", "cyberpatch", "--seeds", "13", "--instances", str(inventory.directory),
                  "--methods", "tfidf_unigrams", "--output", str(tmp_path / "unsupported.csv")])
    assert "Unsupported task–method pair: cyberpatch/tfidf_unigrams" in capsys.readouterr().err


@pytest.mark.parametrize("limit", ["count", "upload_bytes", "bundle_bytes"])
def test_split_batch_preserves_records_and_both_limits(limit: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from textpredopt.pipeline import batch
    from textpredopt.pipeline.__main__ import main as pipeline

    records = [{"id": str(i), "body": {"model": "gpt-6-luna", "input": "é"},
                "members": [[str(i), "val", "a"]] if limit == "bundle_bytes" else []} for i in range(5)]
    if limit == "bundle_bytes":
        for row in records:
            row["members"].append(["overlapping-period", "train", "é" * 90])
    bundle = tmp_path / "requests.jsonl"
    write_jsonl(bundle, records)
    stored_size = len(bundle.read_bytes().splitlines(keepends=True)[0])
    upload_size = len(batch._upload_line(records[0]))
    monkeypatch.setattr(batch, "_MAX_REQUESTS", 2 if limit == "count" else 50_000)
    monkeypatch.setattr(batch, "_MAX_BYTES", 2 * max(stored_size, upload_size) if limit != "count" else 200_000_000)
    out = tmp_path / "parts"
    assert pipeline(["split-batch", str(bundle), "--output-dir", str(out)]) == 0
    parts = sorted(out.glob("*.jsonl"))
    assert [len(list(json_rows(part))) for part in parts] == [2, 2, 1]
    assert b"".join(part.read_bytes() for part in parts) == bundle.read_bytes()
    for part in parts:
        uploaded = batch._batch_input(list(json_rows(part)))
        assert max(part.stat().st_size, len(uploaded)) <= batch._MAX_BYTES
    monkeypatch.setattr(batch, "_MAX_BYTES", 1)
    with pytest.raises(ValueError, match="by itself"):
        batch.split_batch(bundle, tmp_path / "oversized")
    assert not (tmp_path / "oversized").exists()


@pytest.mark.parametrize("model", ["gemma_e2b", "gemma_e4b", "gemma_31b", "gpt6_luna"])
def test_monthly_patch_direct_schema_and_score(model: str, tmp_path: Path) -> None:
    from textpredopt.pipeline.build import RequestBuilder
    from textpredopt.pipeline.patching import _direct

    item = Instance("v", "test_id", [TextDocument("doc", "Public description", "description")],
                    {"context": {"task_type": "cyberpatch"}, "skus": [{"sku_id": "v"}]}, None, {}, {})
    period = SimpleNamespace(task="cyberpatch", unit="2025-06", costs={"v": {}}, features=lambda split: [item])
    builder = RequestBuilder(model, "direct", "cyberpatch", config("cyberpatch")["monthly_optimizer"])
    row_schema = builder.request(item)["schema"]["properties"]["predictions"]["items"]
    fields = {"probability": 0.4} if model == "gemma_e2b" else {"q10": 0.1, "q50": 0.4, "q90": 0.8}
    assert set(row_schema["required"]) == {"sku_id", *fields}
    for key in fields:
        assert row_schema["properties"][key]["minimum"] == 0
        assert row_schema["properties"][key]["maximum"] == 1
    replies = Mock(spec=Replies)
    replies.get.return_value = {"predictions": [{"sku_id": "v", **fields}]}
    probabilities, counts = _direct(period, {}, builder, replies, tmp_path)
    assert probabilities == {"v": 0.4} and counts["fallback_count"] == 0


def test_retail_direct_replaces_whole_family(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from textpredopt.pipeline import evaluate as evaluation

    test = [Instance(str(i), "test_id", [TextDocument("review", "Synthetic review", "review")],
                     {}, None, {}, {"coupling_key": family})
            for i, family in enumerate(("A", "A", "B"))]
    def records(name: str) -> list[PredictionRecord]:
        return [PredictionRecord(i.instance_id, "sku", name, {"q10": 1, "q50": 2, "q90": 3}, i.split) for i in test]

    monkeypatch.setattr(evaluation, "direct_records", Mock(return_value=(records("direct")[1:], {"0"})))
    monkeypatch.setattr(evaluation, "forecast", Mock(return_value=(records("notext"), {})))
    period = MaterializedPeriod("amazon", "13", 13, tmp_path)
    result, = evaluation._predict(period, FitData("amazon", 13, [], [], test), ["direct"], ["linear"],
                                  tmp_path, "gemma_31b", Mock(spec=Replies), None, "validation_loss")
    assert result.selected["invalid_reply_count"] == 1
    assert result.selected["fallback_count"] == 2
    assert {r.instance_id: r.predictor_id for r in result.records} == {"0": "notext", "1": "notext", "2": "direct"}
def test_stock_readers_share_the_archived_fit_seed_and_predictor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Requesting origin ten uses selector 22 for paths and seed 13 for every Stock fit."""
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    directory = tmp_path / "stocknet_portfolio_rolling" / "s22" / "instances"
    directory.mkdir(parents=True)
    staged = open_period("stocknet", 22)
    explicit = open_period("stocknet", 22, directory=directory)
    archive = open_portfolio_period(tmp_path, 22)
    assert staged == explicit
    assert staged.directory == directory
    assert [(period.unit, period.seed) for period in (staged, explicit, archive)] == [("10", 13)] * 3
    settings = config("stocknet")["predictor"]
    assert settings["predictor_id"] == "group1_quantile_linear_stocknet_v1"
    assert settings.get("feature_policy_id") is None
