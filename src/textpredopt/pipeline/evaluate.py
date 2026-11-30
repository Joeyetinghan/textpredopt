"""Fit or replay forecasts, optimize decisions, and write test-period loss and regret.

No-text and TF-IDF use staged inputs directly. Pred, Dec, and Direct also consume
the requests and replies from build and run.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import mean
from typing import Any

from textpredopt.harness.schemas import Instance, PredictionRecord
from textpredopt.prediction import predictor_check_v1 as registered
from textpredopt.prediction.output_domains import resolve_target_domain_policy
from textpredopt.prediction.direct import _realized_target_value
from textpredopt.prediction.reporting import headline_prediction_loss
from textpredopt.representations.interface import BaseExtractor

from ._io import atomic_text, digest, json_text
from .build import RequestBuilder
from .configuration import (
    COUNT_FIELDS, DEFAULT_SELECTION, FEATURE_METHODS, GEMMA_REVISIONS, MODEL_LABELS, MODELS,
    PROVENANCE_FIELDS, SelectionMode, config, method_kind,
)
from .forecast import FitData, forecast
from .fuel import EmbargoedFuelPeriod
from .patch_inputs import PatchMonth
from .periods import (
    INVENTORY_INPUTS, InventoryIdConvention, MaterializedPeriod, Period, public_decision_inputs,
)
from .portfolio import PortfolioPeriod
from .replies import Replies, ReplyFeatures, direct_records

# Retail Direct uses the corrected linear No-text forecasts from the paper's main table.
DIRECT_FALLBACK = {"demandshift": "linear", "amazon": "linear", "timemmd": "linear",
                   "stocknet": "linear", "cyberpatch": "linear"}

_INVENTORY_EVALUATION_IDS: dict[tuple[str, str], dict[str, InventoryIdConvention]] = {
    ("demandshift", "linear"): {
        "No-text": "registered-no-text", "TF-IDF": "hashed", "Granite-Emb": "hashed", "EmbeddingGemma": "hashed",
        "Gemma-E2B-Pred": "hashed", "Gemma-E2B-Dec": "hashed",
        "Gemma-E4B-Pred": "hashed", "Gemma-E4B-Dec": "hashed",
        "Gemma-31B-Pred": "hashed", "Gemma-31B-Dec": "hashed",
        "GPT-6-Luna-Pred": "hashed", "GPT-6-Luna-Dec": "hashed",
    },
    ("demandshift", "boosted"): {
        "No-text": "long", "TF-IDF": "long", "Granite-Emb": "long", "EmbeddingGemma": "long",
        "Gemma-E2B-Pred": "hashed", "Gemma-E2B-Dec": "hashed",
        "Gemma-E4B-Pred": "hashed", "Gemma-E4B-Dec": "hashed",
        "Gemma-31B-Pred": "hashed", "Gemma-31B-Dec": "hashed",
        "GPT-6-Luna-Pred": "hashed", "GPT-6-Luna-Dec": "hashed",
    },
    ("demandshift", "direct"): {
        "Gemma-E2B-Direct": "materialized", "Gemma-E4B-Direct": "hashed",
        "Gemma-31B-Direct": "hashed", "GPT-6-Luna-Direct": "hashed",
    },
}
"""Inventory Table 2 identifier conventions by task, predictor family, and published method.

These identifiers seed the 200-scenario regret reference. The conventions come from the archived
forecast commits, per-seed evaluation records, and the registered feature baseline runs.
"""

_EvaluationRoute = tuple[str, InventoryIdConvention | None]


def direct_counts(total: int, failures: int) -> dict[str, int]:
    """Count usable forecasts and instances that need a No-text forecast."""
    if total <= 0 or not 0 <= failures <= total:
        raise ValueError("Invalid Direct forecast counts")
    return {"usable_count": total - failures, "fallback_count": failures}


@dataclass(frozen=True)
class Forecast:
    """Predictions and selection information to commit before reading test labels."""

    family: str
    method: str
    records: Sequence[PredictionRecord]
    selected: dict[str, Any]


def _replace_failed(records: Sequence[PredictionRecord], fallback: Sequence[PredictionRecord],
                    failed: set[str]) -> list[PredictionRecord]:
    replacements: dict[str, list[PredictionRecord]] = {instance_id: [] for instance_id in failed}
    for record in fallback:
        if record.instance_id in replacements:
            replacements[record.instance_id].append(record)
    combined = [record for record in records if record.instance_id not in failed]
    for instance_id in sorted(failed):
        if not replacements[instance_id]:
            raise ValueError(f"No No-text forecast for {instance_id}")
        combined.extend(replacements[instance_id])
    return combined


ITEM_FALLBACK_MODELS = frozenset({"gemma_e2b", "gemma_e4b"})
"""Models whose Retail Direct evaluation replaces only the products with invalid replies, not their whole family."""


def _failed_groups(instances: Sequence[Instance], invalid: set[str]) -> set[str]:
    bad_groups = {item.optimization_metadata["coupling_key"] for item in instances
                  if item.instance_id in invalid and "coupling_key" in item.optimization_metadata}
    return invalid | {item.instance_id for item in instances
                      if item.optimization_metadata.get("coupling_key") in bad_groups}


def _label(method: str, model: str | None) -> str:
    if method in FEATURE_METHODS:
        return FEATURE_METHODS[method]
    assert model is not None
    return f"{MODEL_LABELS[model]}-{method.title()}"


class _AliasedExtractor(BaseExtractor):
    """Present an extractor that knows period identifiers under the identifiers of a transformed input view."""

    def __init__(self, inner: BaseExtractor, to_period: dict[str, str]) -> None:
        self.inner = inner
        self.to_period = to_period

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def fit(self, instances: list[Instance]) -> None:
        """Fit the wrapped extractor on the period instances behind the view."""
        self.inner.fit([replace(item, instance_id=self.to_period[item.instance_id]) for item in instances])

    def extract(self, instance: Instance) -> Any:
        """Extract with the period identifier and return the record under the view identifier."""
        record = self.inner.extract(replace(instance, instance_id=self.to_period[instance.instance_id]))
        return replace(record, instance_id=instance.instance_id)

    def extract_all(self, instances: list[Instance]) -> list[Any]:
        """Extract every instance in order."""
        return [self.extract(item) for item in instances]


def _inventory_fit(
    period: Period, data: FitData, family: str, method: str, work: Path, *,
    extractor: BaseExtractor | None = None, selection_mode: SelectionMode = DEFAULT_SELECTION,
) -> tuple[list[PredictionRecord], dict[str, Any]]:
    """Forecast Inventory Planning with the public decision inputs and return records under period identifiers."""
    seed = data.seed
    train, validation, test = (public_decision_inputs(rows, family, seed)
                               for rows in (data.train, data.validation, data.test))
    view = replace(data, train=train, validation=validation, test=test)
    to_period = {new.instance_id: old.instance_id
                 for new, old in zip([*train, *validation, *test], [*data.train, *data.validation, *data.test],
                                     strict=True)}
    if extractor is not None:
        extractor = _AliasedExtractor(extractor, to_period)
    records, selected = forecast(view, family, method, work, extractor=extractor, selection_mode=selection_mode)
    return [replace(record, instance_id=to_period[record.instance_id]) for record in records], selected


def _inventory_period(period: Period) -> bool:
    return period.task == "demandshift" and isinstance(period, MaterializedPeriod)


def _predict(
    period: Period, data: FitData, methods: Iterable[str], families: Sequence[str], work: Path,
    model: str | None, replies: Replies | None, vectors: Path | None, selection_mode: SelectionMode,
) -> list[Forecast]:
    output = []
    baseline: dict[tuple[str, SelectionMode], Forecast] = {}
    settings = config(period.task)
    optimizer = settings["optimizer"]
    inventory = _inventory_period(period)

    def fit(inputs: FitData, family: str, method: str, work: Path, **options: Any) -> tuple[list[PredictionRecord], dict[str, Any]]:
        if inventory:
            return _inventory_fit(period, inputs, family, method, work, **options)
        return forecast(inputs, family, method, work, **options)

    def _no_text(family: str, mode: SelectionMode = selection_mode) -> Forecast:
        # Failed rows reuse the published No-text baseline, including its registered output cap.
        key = (family, mode)
        if key not in baseline:
            records, selected = fit(data, family, "notext", work, selection_mode=mode)
            baseline[key] = Forecast(family, "No-text", records, selected)
        return baseline[key]

    for method in methods:
        kind = method_kind(period.task, method)
        if method == "notext":
            output.extend(_no_text(family) for family in families)
            continue
        if kind in {"tfidf", "structured_only"}:
            output.extend(Forecast(family, _label(method, model), *fit(data, family, method, work, selection_mode=selection_mode))
                          for family in families)
            continue
        if kind == "embedding":
            from .embeddings import EmbeddingFeatures

            extractor = EmbeddingFeatures(method, vectors)
            for family in families:
                records, selected = fit(data, family, method, work, extractor=extractor, selection_mode=selection_mode)
                output.append(Forecast(family, _label(method, model), records,
                                       {**selected, "model_revision": extractor.model_revision,
                                        "vector_revision": extractor.vector_revision}))
            continue
        if model is None or replies is None:
            raise ValueError(f"{method} requires a model, request bundle, and reply file")
        builder = RequestBuilder(model, method, period.task, optimizer)
        if kind == "direct":
            records, failed = direct_records(builder, period, data.test, replies, work / "direct")
            counts = direct_counts(len(data.test), len(failed))
            counts["invalid_reply_count"] = len(failed)
            if period.task == "amazon" and model not in ITEM_FALLBACK_MODELS:
                # The archived Gemma-E2B and Gemma-E4B evaluation replaced only products with invalid replies.
                failed = _failed_groups(data.test, failed)
                counts["fallback_count"] = len(failed)
            elif period.task == "cyberpatch" and model != "gemma_e2b":
                # Custom Patch splits use the binary scorer as well.
                policy = resolve_target_domain_policy(settings["predictor"], task=period.task)
                assert policy is not None
                converted = []
                for record in records:
                    assert record.quantiles is not None
                    median = record.quantiles["q50"]
                    converted.append(PredictionRecord(
                        record.instance_id, record.sku_id, record.predictor_id, split=record.split, seed=record.seed,
                        prediction_kind="binary_probability", probability=median, raw_probability=median,
                        output_policy=policy.identity(),
                    ))
                records = converted
            family = DIRECT_FALLBACK[period.task]
            if failed:
                records = _replace_failed(records, _no_text(family, DEFAULT_SELECTION).records, failed)
            output.append(Forecast("direct", _label(method, model), records, {**counts, "fallback_family": family}))
            continue
        extractor = ReplyFeatures(builder, period, replies, {"train": data.train, "val": data.validation, "test_id": data.test})
        invalid = extractor.invalid["test_id"]
        for family in families:
            excluded = extractor.invalid["train"]
            if period.task != "stocknet":
                excluded = _failed_groups(data.train, excluded)
            fitting = replace(data, train=[item for item in data.train if item.instance_id not in excluded])
            # Candidate selection always uses neutral validation features.
            records, selected = fit(fitting, family, method, work, extractor=extractor, selection_mode=selection_mode)
            # Patch uses neutral default features, as the monthly path does.
            neutral = period.task in {"stocknet", "cyberpatch"} or (period.task == "timemmd" and family == "boosted")
            if neutral:
                failed = set()
            elif period.task == "amazon":
                failed = _failed_groups(data.test, invalid)
            else:
                failed = invalid
            if failed:
                fallback = _no_text(family)
                records = _replace_failed(records, fallback.records, failed)
            counts = {"usable_count": len(data.test) - len(invalid), "fallback_count": len(failed),
                      "invalid_reply_count": len(invalid),
                      "validation_invalid_reply_count": len(extractor.invalid["val"]),
                      "neutral_feature_count": len(invalid) if neutral else 0}
            output.append(Forecast(family, _label(method, model), records, {**selected, **counts}))
    return output


def evaluate_period(
    period: Period, *, methods: Sequence[str], families: Sequence[str], work: Path,
    model: str | None = None, replies: Replies | None = None, vectors: Path | None = None,
    selection_mode: SelectionMode = DEFAULT_SELECTION,
) -> list[dict[str, Any]]:
    """Commit each test forecast before opening labels, then score the committed records."""
    for method in methods:
        method_kind(period.task, method)
    if isinstance(period, PatchMonth):
        from .patching import evaluate_month

        return evaluate_month(period, methods=methods, families=families, work=work, model=model, replies=replies,
                              vectors=vectors, selection_mode=selection_mode)
    data = FitData(period.task, period.seed, period.labeled("train"), period.labeled("val"), period.features("test_id"),
                   paper_inputs=isinstance(period, EmbargoedFuelPeriod))
    if not all((data.train, data.validation, data.test)):
        raise ValueError("Training, validation, and test splits must all be nonempty")
    predictions = _predict(period, data, methods, families, work, model, replies, vectors, selection_mode)
    if not predictions:
        return []
    settings = config(period.task)
    kind = registered.TASK_KIND[settings["predictor"]["output_task"]]
    inventory = _inventory_period(period)
    routes: list[_EvaluationRoute] = []
    hashed_routes: dict[int, _EvaluationRoute] = {}
    for index, item in enumerate(predictions):
        conventions = _INVENTORY_EVALUATION_IDS.get((period.task, item.family), {}) if inventory else {}
        convention = conventions.get(item.method, conventions.get("No-text"))
        routes.append((item.family, convention))
        if inventory and item.method == "No-text":
            hashed_routes[index] = (item.family, "hashed")
    evaluation_ids: dict[_EvaluationRoute, dict[str, str]] = {}
    if inventory:
        for family, convention in dict.fromkeys([*routes, *hashed_routes.values()]):
            view = public_decision_inputs(data.test, family, period.seed, id_convention=convention)
            evaluation_ids[family, convention] = {
                old.instance_id: new.instance_id for old, new in zip(data.test, view, strict=True)
            }
    tokens = [_commit(work, period, item, evaluation_ids.get(route))
              for item, route in zip(predictions, routes, strict=True)]
    hashed_tokens = {index: _commit(work / "hashed-ids", period, predictions[index], evaluation_ids[route])
                     for index, route in hashed_routes.items()
                     if evaluation_ids[route] != evaluation_ids[routes[index]]}
    inventory_labels = registered.open_test_labels(tokens[0], lambda: period.labeled("test_id")) if inventory else None
    label_sets: dict[_EvaluationRoute, Sequence[Instance]] = {}

    def labels_for(route: _EvaluationRoute, token: registered.CommitToken) -> Sequence[Instance]:
        if route not in label_sets:
            family, convention = route
            if inventory_labels is not None:
                label_sets[route] = public_decision_inputs(inventory_labels, family, period.seed, id_convention=convention)
                expected = [evaluation_ids[route][old.instance_id] for old in data.test]
            else:
                label_sets[route] = registered.open_test_labels(token, lambda: period.labeled("test_id"))
                expected = [old.instance_id for old in data.test]
            if [label.instance_id for label in label_sets[route]] != expected:
                raise ValueError("Test labels and predictions use different input identities")
        return label_sets[route]

    rows = []
    score_seed = settings["paper_forecasts"]["seed"] if data.paper_inputs else period.seed
    for index, (item, token, route) in enumerate(zip(predictions, tokens, routes, strict=True)):
        labels = labels_for(route, token)
        scores = registered.score_committed(token, labels, settings["optimizer"], kind=kind, seed=score_seed)
        median_error = _median_error(token, labels) if kind == "quantile" else None
        row = {"task": period.task, "unit": period.unit, "predictor": item.family,
               "method": item.method, "regret": scores["regret"],
               "loss": headline_prediction_loss(period.task, predictive=scores["predictive"], mae=median_error)}
        if index in hashed_routes:
            hashed_token = hashed_tokens.get(index)
            hashed_scores = scores if hashed_token is None else registered.score_committed(
                hashed_token, labels_for(hashed_routes[index], hashed_token), settings["optimizer"],
                kind=kind, seed=score_seed,
            )
            row["regret_hashed"] = hashed_scores["regret"]
        if kind == "quantile":
            row.update(mae=median_error, pinball3=scores["predictive"])
        row.update({key: item.selected[key] for key in (*COUNT_FIELDS, *PROVENANCE_FIELDS) if key in item.selected})
        rows.append(row)
    return rows


def _median_error(token: registered.CommitToken, labels: Sequence[Instance]) -> float:
    targets = {(item.instance_id, str(target["sku_id"])): _realized_target_value(target, "test target")
               for item in labels for target in item.uncertainty_targets["sku_targets"]}
    records = registered.verify_commit(token)["predictions"]
    return mean(abs(targets[row["instance_id"], row["sku_id"]] - row["quantiles"]["q50"])
                for row in records)


def _commit(work: Path, period: Period, item: Forecast, evaluation_ids: dict[str, str] | None = None) -> registered.CommitToken:
    # Bind retries to the exact predictions and selection, including changed settings or replies.
    if evaluation_ids is not None:
        item = replace(item, records=[replace(record, instance_id=evaluation_ids[record.instance_id])
                                      for record in item.records])
    signature = digest(json_text([item.selected, [asdict(record) for record in item.records]]).encode("utf-8"))
    return registered.commit_predictions(
        work / "predictions", task=period.task, unit=period.unit, family=item.family, arm=item.method,
        records=item.records, selection=item.selected, inputs={}, pins={"forecast_sha256": signature},
    )


_SPLIT_FILES = tuple(f"{split}.jsonl" for split in ("train", "val", "test_id"))


def _revision_files(period: Period) -> tuple[Path, list[Path]]:
    """Return the root and input and label files that define the period's dataset."""
    directory = period.directory
    if isinstance(period, PortfolioPeriod):
        files = [*sorted((directory / "target-free-origins").glob("*.json")),
                 *sorted((directory / "private-labels").glob("*.jsonl"))]
        return directory, files
    if directory.name == "instances" and re.fullmatch(r"s[0-9]+", directory.parent.name):
        root = directory.parent.parent
        pattern = "s*/instances/"
    elif directory.parent.name == Path(INVENTORY_INPUTS).name and directory.name.startswith("seed-"):
        root = directory.parent
        pattern = "seed-*/"
    else:
        return directory, [directory / name for name in _SPLIT_FILES]
    files = {directory / name for name in _SPLIT_FILES}
    files.update(path for name in _SPLIT_FILES for path in root.glob(pattern + name))
    return root, sorted(files)


def _dataset_revision(period: Period, cache: dict[Path, str] | None = None) -> str:
    """Derive a stable revision from verified input and label file digests.

    Build timestamps and locations do not enter it. Rolling builds include the split paths relative
    to the build root, and standalone split directories include only the split filenames.
    """
    if isinstance(period, PatchMonth):
        manifest = json.loads((period.directory / "execution-manifest-v5.json").read_bytes())
        pins = manifest["pins"]
        content = {
            kind: {month: pin["sha256"] for month, pin in pins[kind].items()}
            for kind in ("decision_inputs", "labels")
        }
        return "sha256:" + digest(json_text(content).encode("utf-8"))
    if isinstance(period, EmbargoedFuelPeriod):
        pins = {}
        for path in sorted(period.directory.parent.glob("*/manifest.json")):
            manifest = json.loads(path.read_bytes())
            if manifest.get("embargo_days") == 7 and not manifest.get("informational_only"):
                labels = manifest.get("label_file_sha256") or manifest["label_source"]["v4_label_file_sha256"]
                pins[manifest["origin_id"]] = [manifest["input_file_sha256"], labels]
        return "sha256:" + digest(json_text(pins).encode("utf-8"))
    if not isinstance(period, (MaterializedPeriod, PortfolioPeriod)):
        raise ValueError(f"Supply a dataset revision for {period.task}")
    root, files = _revision_files(period)
    if cache is not None and root in cache:
        return cache[root]
    entries = sorted((path.relative_to(root).as_posix(), digest(path.read_bytes())) for path in files)
    revision = "sha256:" + digest(json_text(entries).encode("utf-8"))
    if cache is not None:
        cache[root] = revision
    return revision


# The public vLLM and OpenAI Batch backends share one serving profile; the paper collector scopes
# model revisions by this value and infers historical profiles only when the column is absent.
SERVING_PROFILE = "default"


def evaluate(
    periods: Iterable[Period], *, methods: Sequence[str], families: Sequence[str], output: Path, work: Path,
    model: str | None = None, replies: Replies | None = None, vectors: Path | None = None,
    selection_mode: SelectionMode = DEFAULT_SELECTION, dataset_revision: str | None = None,
) -> int:
    """Evaluate the requested periods and write the paper scripts' long-format CSV."""
    rows = []
    revisions: dict[Path, str] = {}
    for period in periods:
        scores = evaluate_period(period, methods=methods, families=families, work=work, model=model,
                                 replies=replies, vectors=vectors, selection_mode=selection_mode)
        if not scores:
            continue
        revision = dataset_revision or _dataset_revision(period, revisions)
        config_revision = "sha256:" + digest(json_text(config(period.task)).encode("utf-8"))
        for row in scores:
            model_revision = row.pop("model_revision", "none")
            if model is not None and row["method"].startswith(f"{MODEL_LABELS[model]}-"):
                served = replies.model_revision(model) if replies is not None else None
                expected = GEMMA_REVISIONS.get(model)
                revision_label = f"expected:{expected}" if expected else "unresolved"
                model_revision = served or f"{MODELS[model]}@{revision_label}"
            row.update(selection_rule=DEFAULT_SELECTION if row["predictor"] == "direct" else selection_mode,
                       dataset_revision=revision, config_revision=config_revision, model_revision=model_revision,
                       serving_profile=SERVING_PROFILE)
        rows.extend(scores)
    with atomic_text(output) as stream:
        writer = csv.DictWriter(stream, ("task", "predictor", "method", "unit", "loss", "regret", "regret_hashed", "mae",
                                         "pinball3", *COUNT_FIELDS, *PROVENANCE_FIELDS, "serving_profile"))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
