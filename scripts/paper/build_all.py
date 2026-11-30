"""Build the tables and figures derived from per-unit evaluation scores.

    python scripts/paper/build_all.py EVAL_DIR_OR_PER_UNIT_CSV OUT_DIR [--extra-csv FILE]

Steps: collect per_unit.csv from EVAL_DIR (when a CSV is passed instead, it is used directly, or merged with each --extra-csv file into
OUT_DIR/per_unit.csv under the same duplicate and provenance checks),
then write the paired-statistics tables (appendix_stats.tex, dec_vs_pred.tex, single_family_m11.csv), the
median-loss table, the main results table and the figures (forest_regret, loss_regret_structure,
predictor_pair). Figures are skipped with a message when matplotlib is not installed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import main_results_table
import median_loss_table
import paired_stats
import per_unit


def build_all(eval_dir: Path, out_dir: Path, extra_csv: list[Path] | None = None) -> list[str]:
    """Run all builders and return the names of the outputs written."""
    source = Path(eval_dir)
    if not source.exists():
        raise FileNotFoundError(f"Evaluation input does not exist: {source}")
    out_dir.mkdir(parents=True, exist_ok=True)
    source_is_csv = source.is_file()
    extra_csv = extra_csv or []
    csv_path = out_dir / "per_unit.csv"
    if source_is_csv and not extra_csv:
        csv_path = source
    else:
        inputs = [source, *extra_csv] if source_is_csv else extra_csv
        destination = csv_path.resolve()
        for path in inputs:
            if Path(path).resolve() == destination:
                raise ValueError(f"Input CSV {Path(path).name!r} resolves to the output per_unit.csv")
        if source_is_csv:
            per_unit.merge_csv(source, csv_path, extra_csv)
        else:
            per_unit.collect(source, csv_path, extra_csv)
    paired_stats.build(csv_path, out_dir)
    median_loss_table.build(csv_path, out_dir)
    main_results_table.build(csv_path, out_dir)
    try:
        import forest_plot
        import loss_regret_figure
        import predictor_pair_figure
    except ImportError as exc:
        print(f"figures skipped: {exc}")
    else:
        forest_plot.build(csv_path, out_dir)
        loss_regret_figure.build(csv_path, out_dir)
        predictor_pair_figure.build(csv_path, out_dir)
    return sorted(p.name for p in out_dir.iterdir())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("eval_dir", type=Path, help="evaluation-output directory, or a per_unit.csv file")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--extra-csv", type=Path, action="append", default=[])
    a = ap.parse_args(argv)
    for name in build_all(a.eval_dir, a.out_dir, a.extra_csv):
        print(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
