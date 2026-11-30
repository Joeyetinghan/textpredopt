"""Inventory Planning ground-truth extraction control and its shuffled-text version.

For each seed this evaluates the No-text baseline, the ten-field and 23-field ground-truth
extractions, and five shuffled copies of the 23-field extraction, for the linear and boosted
predictors. Inputs are generated from the seed, so nothing is downloaded. Every forecast is
committed before the test outcomes are read.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import Any

from textpredopt.harness.io import write_jsonl
from textpredopt.harness.providers import build_provider
from textpredopt.pipeline._io import digest, json_text
from textpredopt.pipeline.configuration import config
from textpredopt.pipeline.forecast import FitData, forecast
from textpredopt.pipeline.periods import MaterializedPeriod, public_decision_inputs
from textpredopt.prediction import predictor_check_v1 as registered
from textpredopt.representations.inventory_parsed import ParsedInventory

PRIMARY_SEEDS = tuple(range(7, 39))
CONFIRMATION_SEEDS = (
    997093, 291891, 587356, 562713, 953972, 398936, 622051, 321751,
    667044, 803971, 900450, 930968, 368375, 388831, 514724, 717675,
    737740, 237160, 725276, 711714, 649562, 487967, 719174, 579060,
    806708, 644342, 840548, 582549, 796158, 829053, 960178, 403577,
)
SHUFFLES = 5
FIELDS = ("seed", "predictor", "method", "loss", "regret")
_DATASET_CONFIG = Path(__file__).resolve().parents[3] / "configs/dataset/demandshift_inventory_v2.yaml"


def evaluate_seed(period: MaterializedPeriod, family: str, work: Path, shuffle: bool) -> list[dict[str, Any]]:
    """Evaluate every method of one seed and one predictor family on the test_id split."""
    seed = period.seed
    train = public_decision_inputs(period.labeled("train"), family, seed)
    validation = public_decision_inputs(period.labeled("val"), family, seed)
    test = public_decision_inputs(period.features("test_id"), family, seed)
    data = FitData(period.task, seed, train, validation, test)
    methods: list[tuple[str, int, int | None]] = [("No-text", 0, None), ("Parsed-10", 10, None), ("Parsed-23", 23, None)]
    if shuffle:
        methods += [(f"Shuffle-{i}", 23, i) for i in range(SHUFFLES)]
    optimizer = config("demandshift")["optimizer"]
    rows = []
    for name, fields, permutation in methods:
        extractor = None
        if fields:
            extractor = ParsedInventory((train, validation, test), seed=seed, indicators=fields == 23,
                                        permutation=permutation)
        directory = work / f"seed-{seed}" / family / name
        records, selected = forecast(data, family, "pred" if fields else "notext", directory, extractor=extractor)
        signature = digest(json_text([selected, [asdict(record) for record in records]]).encode("utf-8"))
        token = registered.commit_predictions(
            directory / "predictions", task=period.task, unit=period.unit, family=family, arm=name,
            records=records, selection=selected, inputs={}, pins={"forecast_sha256": signature})
        labels = registered.open_test_labels(
            token, lambda: public_decision_inputs(period.labeled("test_id"), family, seed))
        scores = registered.score_committed(token, labels, optimizer, kind="quantile", seed=seed)
        rows.append(dict(seed=seed, predictor=family, method=name, loss=scores["predictive"], regret=scores["regret"]))
    if shuffle:
        shuffled = rows[-SHUFFLES:]
        rows.append(dict(seed=seed, predictor=family, method="Shuffle-mean",
                         loss=mean(r["loss"] for r in shuffled), regret=mean(r["regret"] for r in shuffled)))
    return rows


def run_seed(seed: int, families: Sequence[str], work: Path, shuffle: bool) -> list[dict[str, Any]]:
    """Generate the inputs of one seed and evaluate each requested predictor family."""
    provider = build_provider(json.loads(_DATASET_CONFIG.read_text(encoding="utf-8")))
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as staging:
        period = MaterializedPeriod("demandshift", str(seed), seed, Path(staging))
        for split in ("train", "val", "test_id"):
            write_jsonl(provider.build(split, seed=seed), period.directory / f"{split}.jsonl")
        return [row for family in families for row in evaluate_seed(period, family, work, shuffle)]
