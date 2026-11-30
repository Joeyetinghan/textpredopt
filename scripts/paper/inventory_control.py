"""Evaluate the Inventory Planning ground-truth extraction and its shuffled-text control.

    PYTHONPATH=src python scripts/paper/inventory_control.py --cohort primary --shuffle --output OUT.csv
    PYTHONPATH=src python scripts/paper/inventory_control.py --cohort confirmation --output OUT.csv

The primary cohort is seeds 7 to 38 and the confirmation cohort is the 32 seeds of docs/DATA.md. Each
seed is generated from its number. The CSV has one row per seed, predictor, and method with the test
pinball loss and event-weighted regret.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from textpredopt.experiments.inventory_control import CONFIRMATION_SEEDS, FIELDS, PRIMARY_SEEDS, run_seed
from textpredopt.pipeline._io import atomic_text


def main() -> None:
    """Write one result row per seed, predictor, and method."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cohort", choices=("primary", "confirmation"), default="primary")
    group.add_argument("--seeds", nargs="+", type=int, help="explicit seed list instead of a cohort")
    parser.add_argument("--shuffle", action="store_true", help="add five shuffled copies of the 23-field extraction")
    parser.add_argument("--predictors", nargs="+", choices=("linear", "boosted"), default=("linear", "boosted"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = args.seeds or (CONFIRMATION_SEEDS if args.cohort == "confirmation" else PRIMARY_SEEDS)
    work = args.output.with_suffix(".work")
    with atomic_text(args.output) as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        for seed in seeds:
            writer.writerows(run_seed(seed, args.predictors, work, args.shuffle))
            stream.flush()


if __name__ == "__main__":
    main()
