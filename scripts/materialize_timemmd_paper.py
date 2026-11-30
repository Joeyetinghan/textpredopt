"""Build the paper's embargoed Fuel inputs and separate weekly labels from Time-MMD."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from textpredopt.adapters.timemmd_energy import TimeMMDEnergyProvider, _AnchorWeek
from textpredopt.adapters.timemmd_energy_preprocess import (
    FactRow, PriceSeries, calendar_features, holding_cost, latest_mentioned_date,
    load_price_series, make_act_wait_costs, realized_risk_event,
)
from textpredopt.harness.config import data_root
from textpredopt.pipeline._io import atomic_text, json_text, write_jsonl
from textpredopt.pipeline.fuel import FUEL_FIRST_SEED, FUEL_INPUTS, FUEL_LAST_SEED, fuel_origin_id

from scripts.verify_input_hashes import sha256_file

FIRST_TEST_WEEK = date(2012, 4, 2)
LAST_TEST_WEEK = date(2024, 4, 22)
WEEK = timedelta(days=7)
TRAIN_WEEKS, VALIDATION_WEEKS, TEST_WEEKS = 156, 26, 63
STYLE_WEEKS = 13
STYLE_SALT = "timemmd_energy_ood_style_v1"
TEXT_RULE = "max_window_end_latest_mention_le_key_minus_L_v1"
SPLITS = ("train", "validation", "test_id", "test_ood_style", "test_ood_regime")
EXPECTED_TEST_COUNTS = (36, 37, 21, 16, 25, 35, 27, 29, 22, 15)
RAW_FILES = (
    "numerical/Energy/Energy.csv",
    "textual/Energy/Energy_report.csv",
    "textual/Energy/Energy_search.csv",
)


def _volatility(panel: PriceSeries, row: int) -> float:
    """Take the median of the nine sample standard deviations of three returns."""
    deviations = []
    for prices in panel.prices.values():
        returns = [(prices[i] - prices[i - 1]) / prices[i - 1] if prices[i - 1] else 0.0
                   for i in range(row - 2, row + 1)]
        deviations.append(statistics.stdev(returns))
    return statistics.median(deviations)


def _partitions(
    seed: int, panel: PriceSeries, anchors: dict[int, _AnchorWeek], train: range, test: range,
) -> dict[str, list[int]]:
    train_volatility = sorted(_volatility(panel, row) for row in train)
    index, fraction = divmod((len(train_volatility) - 1) * 0.55, 1)
    low = int(index)
    threshold = train_volatility[low] + fraction * (train_volatility[low + 1] - train_volatility[low])
    high = {row: _volatility(panel, row) > threshold for row in test}
    channels = {row: {fact.source for fact, _ in anchors[row].facts} for row in test}
    search = [row for row in test if "timemmd_energy_search" in channels[row]]
    paired = [row for row in search if "timemmd_energy_report" in channels[row]]
    search_counts = Counter(high[row] for row in search)
    paired_counts = Counter(high[row] for row in paired)
    # Reserve at least 13 search weeks in each volatility class before drawing
    # the 13 paired-text weeks assigned to the style-shift split.
    caps = {regime: max(0, min(paired_counts[regime], search_counts[regime] - STYLE_WEEKS))
            for regime in (False, True)}
    ranked = sorted(paired, key=lambda row: (
        sha256(f"{STYLE_SALT}|s{seed}|{panel.dates[row].isoformat()}".encode()).hexdigest(),
        panel.dates[row],
    ))
    style = set()
    used: Counter[bool] = Counter()
    for row in ranked:
        regime = high[row]
        if used[regime] < caps[regime]:
            style.add(row)
            used[regime] += 1
            if len(style) == STYLE_WEEKS:
                break
    partitions = {
        "test_id": [row for row in search if row not in style and not high[row]],
        "test_ood_style": sorted(style),
        "test_ood_regime": [row for row in search if row not in style and high[row]],
    }
    if (len(partitions["test_id"]) != EXPECTED_TEST_COUNTS[seed - FUEL_FIRST_SEED]
            or len(style) != STYLE_WEEKS or len(partitions["test_ood_regime"]) < STYLE_WEEKS):
        raise ValueError(f"Unexpected paper Fuel split counts for seed {seed}")
    return partitions


def _index_text(facts: list[FactRow]) -> dict[date, list[tuple[FactRow, date | None]]]:
    by_end: dict[date, list[tuple[FactRow, date | None]]] = defaultdict(list)
    for fact in facts:
        latest = latest_mentioned_date(fact.text, window_start=fact.window_start, window_end=fact.window_end)
        by_end[fact.window_end].append((fact, latest))
    return by_end


def _documents(
    provider: TimeMMDEnergyProvider, key: date, split: str,
    by_end: dict[date, list[tuple[FactRow, date | None]]],
) -> list[dict[str, Any]]:
    cutoff = key - WEEK
    source = {"test_id": "timemmd_energy_search", "test_ood_regime": "timemmd_energy_search",
              "test_ood_style": "timemmd_energy_report"}.get(split)
    admitted = [(fact, latest) for days in range(WEEK.days)
                for fact, latest in by_end.get(cutoff - timedelta(days=days), [])
                if (source is None or fact.source == source) and (latest is None or latest <= cutoff)]
    admitted.sort(key=lambda entry: (entry[0].window_start, entry[0].source, entry[0].row_index))
    docs = provider._text_documents(_AnchorWeek(0, key, admitted))
    for doc, (fact, latest) in zip(docs, admitted, strict=True):
        doc.metadata.update(
            effective_date=max(fact.window_end, latest or fact.window_end).isoformat(),
            decision_key=key.isoformat(), embargo_days=WEEK.days,
            availability_cutoff_date=cutoff.isoformat(), text_availability_rule=TEXT_RULE,
        )
    return [doc.to_dict() for doc in docs]


def _input_row(
    provider: TimeMMDEnergyProvider, panel: PriceSeries, week: _AnchorWeek, split: str,
    origin: str, calibration: dict[str, float], documents: list[dict[str, Any]],
) -> dict[str, Any]:
    row = week.row_index
    key = panel.dates[row].isoformat()
    covariates = [provider._sku_covariates(panel, series, row) for series in panel.series_ids]
    costs = [{"sku_id": sku["sku_id"], **make_act_wait_costs(
        consumption_units=provider.consumption_units, holding_cost_per_unit=sku["holding_cost"],
        expected_rise=calibration[sku["sku_id"]], residual_loss_fraction=provider.residual_loss_fraction,
    )} for sku in covariates]
    context = {
        "task_type": "timemmd_energy_act_wait", "anchor_date": week.anchor_date.isoformat(),
        "horizon_weeks": 1, "label_type": provider.label_type, "label_observation_date": panel.dates[-1].isoformat(),
        "holding_cost_rate": provider.holding_cost_rate, "num_text_docs": len(documents),
        "split_semantic": split if split in ("train", "validation") else "test_future",
        **calendar_features(week.anchor_date),
    }
    return {
        "instance_id": f"timemmd_energy::{key}", "split": split, "text_docs": documents,
        "structured_covariates": {"context": context, "skus": covariates}, "semantic_targets_optional": None,
        "optimization_metadata": {
            "optimizer_type": "threshold_act_wait", "text_provenance": provider.text_provenance,
            "budget_fraction": provider.storage_budget_fraction, "sku_params": costs, "anchor_week_start": key,
            "successor_origin_id": origin, "train_calibration_split": "this origin's train weeks only",
        },
    }


def _label_row(
    provider: TimeMMDEnergyProvider, panel: PriceSeries, week: _AnchorWeek, split: str,
) -> dict[str, Any]:
    row = week.row_index
    key, target_week = panel.dates[row].isoformat(), panel.dates[row + 1].isoformat()
    targets = []
    for series in panel.series_ids:
        current, future = panel.prices[series][row:row + 2]
        carry = holding_cost(current, provider.holding_cost_rate)
        event = realized_risk_event(price_at_anchor=current, price_at_target=future, holding_cost_per_unit=carry)
        targets.append({
            "sku_id": series, "realized_demand": float(event), "realized_risk_event": int(event),
            "label_type": provider.label_type, "target_start": week.anchor_date.isoformat(),
            "target_end": target_week, "price_at_anchor": current, "price_at_target": future,
            "price_change": future - current, "holding_cost": carry,
            "oracle_quantiles": {q: float(event) for q in ("q10", "q50", "q90")},
        })
    return {
        "instance_id": f"timemmd_energy::{key}", "split": split, "decision_week": key,
        "label_observation_week": target_week, "horizon_weeks": 1,
        "uncertainty_targets": {"sku_targets": targets},
    }


def materialize(source: Path, output: Path) -> tuple[int, ...]:
    """Write the ten paper origins and return their main test split counts."""
    prices, reports, search = (source / relative for relative in RAW_FILES)
    provider = TimeMMDEnergyProvider(FUEL_INPUTS, str(prices), str(reports), str(search))
    panel = load_price_series(prices)
    if (len(panel.series_ids) != 9 or panel.dates[-1] != LAST_TEST_WEEK + WEEK
            or any(right - left != WEEK for left, right in zip(panel.dates, panel.dates[1:]))):
        raise ValueError("Expected a consecutive nine-series weekly Time-MMD panel through 2024-04-29")
    start = panel.dates.index(FIRST_TEST_WEEK)
    seeds = range(FUEL_FIRST_SEED, FUEL_LAST_SEED + 1)
    if start < TRAIN_WEEKS + VALIDATION_WEEKS + 3 or start + len(seeds) * TEST_WEEKS != len(panel.dates) - 1:
        raise ValueError("Time-MMD history and test dates do not cover the paper schedule")
    facts = [fact for fact in provider._load_facts() if fact.window_start <= LAST_TEST_WEEK]
    anchored, _ = provider._anchor_weeks(panel, facts)
    anchors = {week.row_index: week for week in anchored}
    by_end = _index_text(facts)
    counts = []
    for seed in seeds:
        first = start + (seed - FUEL_FIRST_SEED) * TEST_WEEKS
        validation_start = first - VALIDATION_WEEKS
        train = range(validation_start - TRAIN_WEEKS, validation_start)
        validation = range(validation_start, first)
        test = range(first, first + TEST_WEEKS)
        splits = {"train": train, "validation": validation, **_partitions(seed, panel, anchors, train, test)}
        calibration = provider._calibrate(panel, [anchors[row] for row in train])
        origin = fuel_origin_id(seed)
        directory = output / origin
        manifest: dict[str, Any] = {
            "origin_id": origin, "embargo_days": WEEK.days, "informational_only": False,
            "split_counts": {}, "input_file_sha256": {}, "label_file_sha256": {},
        }
        for split in SPLITS:
            rows = splits[split]
            inputs = directory / "inputs" / f"{split}.jsonl"
            labels = directory / "labels" / f"{split}.jsonl"
            write_jsonl(inputs, (_input_row(provider, panel, anchors[row], split, origin, calibration,
                                            _documents(provider, panel.dates[row], split, by_end)) for row in rows))
            write_jsonl(labels, (_label_row(provider, panel, anchors[row], split) for row in rows))
            manifest["split_counts"][split] = len(rows)
            manifest["input_file_sha256"][split] = sha256_file(inputs)
            manifest["label_file_sha256"][split] = sha256_file(labels)
        with atomic_text(directory / "manifest.json") as stream:
            stream.write(json_text(manifest) + "\n")
        counts.append(len(splits["test_id"]))
    return tuple(counts)


def main(argv: list[str] | None = None) -> int:
    """Build from staged sources under TEXTPREDOPT_DATA, which defaults to ./data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=data_root() / FUEL_INPUTS)
    args = parser.parse_args(argv)
    source = data_root() / "timemmd"
    pins = json.loads((ROOT / "tasks/timemmd_energy/inputs.sha256.json").read_text())
    for entry in pins["raw_sources"]:
        relative = Path(entry["path"])
        if sha256_file(data_root() / relative) != entry["sha256"]:
            raise ValueError(f"Time-MMD source differs from its pin: {relative}")
    counts = materialize(source, args.output_dir)
    print(f"Built {sum(counts)} Fuel test weeks across {len(counts)} origins: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
