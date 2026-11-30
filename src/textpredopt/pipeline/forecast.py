"""Fit the registered linear and boosted forecasters during evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from textpredopt.harness.schemas import Instance, PredictionRecord
from textpredopt.prediction import predictor_check_v1 as registered
from textpredopt.prediction import selection
from textpredopt.prediction.task_eligible_feature_policy import FEATURE_POLICY_ID
from textpredopt.representations.interface import BaseExtractor

from .configuration import DEFAULT_SELECTION, SelectionMode, config, method_kind, selection_criterion


@dataclass(frozen=True)
class FitData:
    """Instances for one train-only refit and its validation and test forecasts."""

    task: str
    seed: int
    train: Sequence[Instance]
    validation: Sequence[Instance]
    test: Sequence[Instance]
    paper_inputs: bool = False


def forecast(
    data: FitData, family: str, method: str, work: Path, *, extractor: BaseExtractor | None = None,
    selection_mode: SelectionMode = DEFAULT_SELECTION,
) -> tuple[list[PredictionRecord], dict[str, Any]]:
    """Select on validation and refit on training."""
    settings = config(data.task)
    kind = method_kind(data.task, method)
    if kind in {"structured_only", "tfidf"}:
        extractor_config = settings[method]
    elif kind in {"embedding", "extraction"} and extractor is not None:
        extractor_config = {**settings["notext"], "extractor_id": method}
    else:
        raise ValueError(f"{data.task}/{method} requires its own forecast source")
    predictor = settings["predictor"]
    if family == "linear":
        predictor.update(settings.get("linear_predictor", {}))
    elif family == "boosted":
        predictor.update(settings.get("boosted_predictor", {}))
        if method == "notext":
            predictor.update(settings.get("boosted_notext_predictor", {}))
    paper = settings.get("paper_forecasts", {})
    if data.paper_inputs and method in paper.get("methods", {}).get(family, ()):
        # Every Fuel method uses the Table 2 predictor settings (binary_probability_timemmd_v2, seed 0)
        # on the frozen input projection; Pred, Dec and embeddings keep their own extractors.
        predictor.update(paper["predictor"])
        extractor_config.update(paper["extractors"].get(method, {}))
        data = replace(data, seed=paper["seed"])
    optimizer = settings["optimizer"]
    criterion = selection_criterion(selection_mode)
    selection_config = {**settings["selection"], "criterion": criterion}
    task = predictor["output_task"]
    registered.refuse_val_refit(selection_config, predictor)
    if family == "linear":
        selected = selection.select_from_splits(
            train_instances=list(data.train), val_instances=list(data.validation), seed=data.seed,
            predictor_config=predictor, optimizer_config=optimizer, extractor_config=extractor_config,
            selection_config=selection_config, extractor_override=extractor,
        )
        chosen = selected.selected_hyperparameters
        fitted = selection.fit_arm(list(data.train), extractor_config, predictor, chosen,
                                   seed=data.seed, extractor_override=extractor, optimizer_config=optimizer)
        records, _ = selection.predict_arm(fitted, list(data.test), seed=data.seed)
        return records, chosen
    if family != "boosted":
        raise ValueError(f"Unknown predictor family: {family}")
    return _boosted(data, settings, extractor_config, task, criterion, work, extractor)


def _boosted(
    data: FitData, settings: dict[str, Any], extractor_config: dict[str, Any], task: str,
    criterion: str, work: Path, extractor: BaseExtractor | None,
) -> tuple[list[PredictionRecord], dict[str, Any]]:
    predictor = settings["predictor"]
    if data.task == "demandshift":
        predictor.update(feature_policy_id=FEATURE_POLICY_ID, feature_policy_task=task)
    optimizer = settings["optimizer"]
    candidates_input = refit_input = None
    if extractor is not None:
        extractor.fit(list(data.train))
        train = list(extractor.extract_all(list(data.train)))
        candidates_input = train, list(extractor.extract_all(list(data.validation)))
        refit_input = train, list(extractor.extract_all(list(data.test)))
    options = dict(task=task, predictor_cfg=predictor, optimizer_cfg=optimizer, extractor_cfg=extractor_config,
                   seed=data.seed, workdir=work, tag=extractor_config["extractor_id"])
    candidates = registered.hgb_candidates(data.train, data.validation, extractions=candidates_input, **options)
    index = registered.pick_index(candidates, "P" if criterion == "predictive" else "D")
    chosen = candidates[index]["hyperparameters"]
    records = registered.hgb_test_records(data.train, data.validation, data.test, extractions=refit_input,
                                          candidate_id=chosen["candidate_id"], **options)
    return records, chosen
