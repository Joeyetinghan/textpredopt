"""Match inference replies to exact prompts and replay them during evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from textpredopt.harness.schemas import ExtractionRecord, Instance, PredictionRecord
from textpredopt.prediction.direct import DirectLLMPredictor, direct_row_ids, validate_direct_output
from textpredopt.representations.cache import CacheStore
from textpredopt.representations.interface import BaseExtractor

from ._io import json_rows
from .build import OfflineClient, RequestBuilder, direct_settings
from .periods import Period, prompt_view
from .run import load_requests, same_served_model


class Replies:
    """Index normalized model replies by model, task, period, split, and instance."""

    def __init__(self, bundle: Path, output: Path) -> None:
        """Load the two JSONL files and check reply and membership identities."""
        requests = {row["id"]: row for row in load_requests(bundle)}
        results: dict[str, dict[str, Any]] = {}
        for row in json_rows(output):
            request_id = row["id"]
            if request_id not in requests or request_id in results:
                raise ValueError(f"Unexpected or duplicate reply ID: {request_id}")
            results[request_id] = row
        self.index: dict[tuple[str, ...], tuple[dict[str, Any], dict[str, Any] | None]] = {}
        self._served_models: dict[str, set[str]] = {}
        self._reported_models: set[str] = set()
        for request_id, request in requests.items():
            result = results.get(request_id)
            if result and result.get("served_model"):
                self._served_models.setdefault(request["model"], set()).add(result["served_model"])
                if result.get("served_model_source") != "configured":
                    self._reported_models.add(request["model"])
            for member in request["members"]:
                key = (request["model"], request["task"], request["method"], *member)
                if key in self.index:
                    raise ValueError(f"Duplicate request membership: {key}")
                self.index[key] = request, result

    def served_model(self, model: str) -> str | None:
        """Return the specific serving identity recorded for a model, if available."""
        values = self._served_models.get(model, set())
        if not values:
            return None
        preferred = min(values, key=lambda value: ("@" not in value, value))
        if any(not same_served_model(preferred, value) for value in values):
            raise ValueError(f"Mixed served model revisions for {model}")
        return preferred

    def model_revision(self, model: str) -> str | None:
        """Label a serving identity inferred entirely from configuration as expected."""
        served = self.served_model(model)
        if served is not None and model not in self._reported_models:
            alias, sha = served.rsplit("@", 1)
            return f"{alias}@expected:{sha}"
        return served

    def get(self, builder: RequestBuilder, period: Period, split: str, instance: Instance) -> dict[str, Any] | None:
        """Check the exact request before returning its parsed reply or failure."""
        key = (builder.model, builder.task, builder.method, period.unit, split, instance.instance_id)
        try:
            request, result = self.index[key]
        except KeyError as exc:
            raise ValueError(f"No inference reply for {key}") from exc
        if builder.request(instance)["body"] != request["body"]:
            raise ValueError(f"Inference prompt changed for {key}")
        if result is None:
            raise ValueError(f"No inference reply for {key}")
        return result["raw_output"] if result["status"] == "ok" else None


class ReplyFeatures(BaseExtractor):
    """Present decoded Pred or Dec replies to the existing predictor selector."""

    representation_kind = "semantic_json"
    schema_version = "frozen"

    def __init__(self, builder: RequestBuilder, period: Period, replies: Replies,
                 splits: dict[str, Sequence[Instance]]) -> None:
        """Decode once and record invalid instances in every split."""
        assert builder.extractor is not None
        self.extractor_id = f"{builder.model}-{builder.task}-{builder.method}"
        self.features: dict[tuple[str, str], dict[str, Any]] = {}
        self.invalid: dict[str, set[str]] = {}
        for split, instances in splits.items():
            self.invalid[split] = set()
            for instance in instances:
                raw = replies.get(builder, period, split, instance)
                features, valid = builder.extractor.parse_output(raw)
                self.features[split, instance.instance_id] = features
                if not valid:
                    self.invalid[split].add(instance.instance_id)

    def extract(self, instance: Instance) -> ExtractionRecord:
        """Return features, including the neutral template for failed replies."""
        features = self.features[instance.split, instance.instance_id]
        return ExtractionRecord(instance.instance_id, self.extractor_id, self.representation_kind,
                                self.schema_version, dict(features), None, True,
                                f"{self.extractor_id}:{instance.instance_id}")


class _ReplayDirect(DirectLLMPredictor):
    def __init__(self, builder: RequestBuilder, raw: dict[str, Any | None], work: Path) -> None:
        """Use recorded replies in place of model calls."""
        super().__init__(direct_settings(builder.model, builder.task), cache_store=CacheStore(mode="off"),
                         client=OfflineClient(), trace_dir=work, optimizer_config=builder.direct_optimizer)
        self.raw = raw

    def _call_transport(self, instance: Instance, prompt: str, *, phase: str,
                        candidate: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        result = self.raw[instance.instance_id]
        if result is None:
            raise ValueError("No usable Direct reply")
        return result, {}


def _fuel_direct_records(builder: RequestBuilder, period: Period, test: Sequence[Instance],
                         replies: Replies) -> tuple[list[PredictionRecord], set[str]]:
    """Parse Fuel Direct replies as one probability per series, in the listed order."""
    assert builder.direct is not None and builder.direct.output_policy is not None
    weeks = list(period.direct_features()) if hasattr(period, "direct_features") else list(test)
    if [item.instance_id for item in weeks] != [item.instance_id for item in test]:
        raise ValueError("Fuel Direct inputs do not match the test weeks")
    records: list[PredictionRecord] = []
    failed: set[str] = set()
    for week in weeks:
        reply = replies.get(builder, period, "test_id", week)
        try:
            output = validate_direct_output(
                "timemmd_energy", reply, expected_ids=direct_row_ids(week),
                prediction_kind="binary_probability", strict_target_order=True)
        except ValueError:
            failed.add(week.instance_id)
            continue
        records.extend(
            PredictionRecord(week.instance_id, row["sku_id"], builder.direct.predictor_id, split="test_id",
                             seed=builder.direct.seed, prediction_kind="binary_probability",
                             probability=row["probability"], raw_probability=row["probability"],
                             output_policy=builder.direct.output_policy.identity())
            for row in output["predictions"])
    return records, failed


def direct_records(builder: RequestBuilder, period: Period, test: Sequence[Instance], replies: Replies,
                   work: Path) -> tuple[list[PredictionRecord], set[str]]:
    """Parse Direct forecasts with the existing output-policy and row checks."""
    if period.task == "timemmd":
        return _fuel_direct_records(builder, period, test, replies)
    raw = {instance.instance_id: replies.get(builder, period, "test_id", instance) for instance in test}
    predictor = _ReplayDirect(builder, raw, work)
    records = []
    failed = set()
    for instance in test:
        result = predictor.predict_instance(prompt_view(period.task, instance), allow_unselected_test=True,
                                            candidate={"prompt_version": predictor.prompt_version,
                                                       "prompt_mode": builder.prompt_mode})
        if result.parse_ok and result.prediction_records:
            records.extend(result.prediction_records)
        else:
            failed.add(instance.instance_id)
    return records, failed
