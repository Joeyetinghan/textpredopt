"""Regret significance tables of the paper (Table 4 and Table 5) from per-unit evaluation values.

Each task and predictor has one Holm family of eleven method-minus-No-text comparisons.
Raw p-values are two-sided sign-flip p-values (exact for n <= 20, 100,000 random flips for
Inventory). Methods with incomplete coverage enter Holm at p = 1 and are labelled pending.
The Gemma-E2B Dec minus Pred comparison is descriptive and outside the family.

For Inventory, use No-text regret_hashed for every boosted method except TF-IDF and for
linear Gemma-E4B, Gemma-31B and GPT-6-Luna Pred and Dec. The other comparisons use regret.
An archived CSV can supply the hashed values as "No-text (hashed IDs)". In the release
fixtures, linear "No-text" carries hashed values and "No-text (run-prefixed IDs)" carries
the registered comparator. Each complete method series requires all 32 comparator values.

    python scripts/paper/paired_stats.py PER_UNIT.csv OUT_DIR

Writes OUT_DIR/appendix_stats.tex, OUT_DIR/dec_vs_pred.tex and OUT_DIR/single_family_m11.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np

import paper_stats as ps
import per_unit as pu

TASKS = [("inventory", "Inventory", 1), ("assortment", "Assortment", 1), ("patching", "Patching", 1),
         ("portfolio", "Portfolio ($\\times10^{3}$)", 1e3), ("fuel", "Fuel", 1)]
METHODS = ["TF-IDF", "Granite-Emb", "EmbeddingGemma", "Gemma-E2B-Pred", "Gemma-E2B-Dec", "Gemma-E4B-Pred",
           "Gemma-E4B-Dec", "Gemma-31B-Pred", "Gemma-31B-Dec", "GPT-6-Luna-Pred", "GPT-6-Luna-Dec"]
BASELINE = "No-text"
PREDICTORS = ("linear", "boosted")
DEC_PRED = ("Gemma-E2B-Dec", "Gemma-E2B-Pred")
LINEAR_REGISTERED_METHODS = {"TF-IDF", "Granite-Emb", "EmbeddingGemma", *DEC_PRED}
HASHED_BASELINE = "No-text (hashed IDs)"
RUN_PREFIXED_BASELINE = "No-text (run-prefixed IDs)"
# The published interval and p-value of this one contrast came from a Python random.Random stream.
LEGACY_RNG_CONTRAST = ("boosted", "inventory", "TF-IDF", BASELINE)


def design(task: str) -> str:
    """Seeds are independent (iid bootstrap); real tasks use the circular block bootstrap over periods."""
    return ps.SEED_BOOTSTRAP if task == "inventory" else ps.BLOCK_BOOTSTRAP


def contrast(
    data: dict, pred: str, task: str, a: str, b: str, *, require_comparator: bool = False,
) -> dict[str, Any] | None:
    """Summarize a paired regret difference, with strict comparator checks for paper output."""
    units = pu.UNITS[task]
    xa = pu.series(data, (task, pred, a), "regret", units)
    if xa is None:
        return None
    comparator_key = (task, pred, b)
    column = "regret"
    if task == "inventory" and b == BASELINE:
        run_prefixed = (task, pred, RUN_PREFIXED_BASELINE)
        if ((pred == "boosted" and a != "TF-IDF")
                or (pred == "linear" and a not in LINEAR_REGISTERED_METHODS)):
            column = "regret_hashed"
            xb = pu.series(data, comparator_key, column, units)
            if xb is None:
                archived_key = (task, pred, HASHED_BASELINE)
                if archived_key in data:
                    xb = pu.series(data, archived_key, "regret", units)
                elif pred == "linear" and pu.series(data, run_prefixed, "regret", units) is not None:
                    # The complete run-prefixed series identifies the archived linear layout.
                    xb = pu.series(data, comparator_key, "regret", units)
                elif not require_comparator:
                    xb = pu.series(data, comparator_key, "regret", units)
        else:
            if pred == "linear" and run_prefixed in data:
                comparator_key = run_prefixed
            xb = pu.series(data, comparator_key, column, units)
        if xb is None and require_comparator:
            raise ValueError(f"Inventory {pred} {a} requires {comparator_key[2]} {column} "
                             "or its archived equivalent for seeds 7 through 38.")
    else:
        xb = pu.series(data, comparator_key, column, units)
    if xb is None:
        return None
    d = np.array(xa) - np.array(xb)
    if (pred, task, a, b) == LEGACY_RNG_CONTRAST and len(d) == len(pu.UNITS[task]) > ps.EXACT_MAX_N:
        return ps.legacy_seed_summary(d)
    return ps.paired_summary(d, design(task))


def compute(data: dict) -> dict[tuple[str, str, str], dict[str, Any]]:
    """All family results keyed by (predictor, task, contrast label)."""
    res: dict[tuple[str, str, str], dict[str, Any]] = {}
    for pred in PREDICTORS:
        for task, *_ in TASKS:
            keys = [(pred, task, f"{m} - {BASELINE}") for m in METHODS]
            rows = [contrast(data, pred, task, m, BASELINE, require_comparator=True) for m in METHODS]
            raw = [r["p"] if r else 1.0 for r in rows]
            for k, r, h in zip(keys, rows, ps.holm(raw)):
                res[k] = ({**r, "status": "tested", "holm": h} if r else
                          {"n": 0, "mean": None, "lo": None, "hi": None, "p": 1.0, "status": "pending", "holm": h})
            dp = contrast(data, pred, task, *DEC_PRED)
            res[(pred, task, f"{DEC_PRED[0]} - {DEC_PRED[1]}")] = dp or {"mean": None, "lo": None, "hi": None}
    return res


def num(x: float, scale: float = 1.0) -> str:
    """Three significant digits, minus sign as a math minus."""
    x *= scale
    if x == 0:
        return "0"
    s = f"{x:.3g}"
    if "e" in s:
        s = f"{x:.2f}"
    return s.replace("-", "$-$")


def pfmt(p: float) -> str:
    """Format a corrected p-value."""
    if p < 0.001:
        return "$<$0.001"
    if p >= 0.995:
        return "1.00"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def cell(v: dict[str, Any], scale: float) -> list[str]:
    """Mean, interval and corrected p cells for one contrast."""
    if v["status"] == "pending":
        return ["--", "--", "pending"]
    p = pfmt(v["holm"])
    return [num(v["mean"], scale), f"[{num(v['lo'], scale)}, {num(v['hi'], scale)}]",
            f"\\textbf{{{p}}}" if v["holm"] < 0.05 else p]


def render_stats(res: dict) -> str:
    """LaTeX source of the paired-differences table (tab:app_paired_d)."""
    lines = [
        "% Built by scripts/paper/paired_stats.py (one Holm family of eleven per task and predictor, sign-flip test).",
        "\\begin{table}[!ht]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{2pt}",
        "\\begin{adjustbox}{max width=\\linewidth, max totalheight=0.84\\textheight}", "\\begin{tabular}{llrcrrcr}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{Linear predictor} & \\multicolumn{3}{c}{Boosted predictor} \\\\",
        "\\cmidrule(lr){3-5} \\cmidrule(lr){6-8}",
        "Task & Method$-$No-text & Mean & 95\\% CI & Holm $p$ & Mean & 95\\% CI & Holm $p$ \\\\", "\\midrule"]
    for ti, (task, label, scale) in enumerate(TASKS):
        for mi, m in enumerate(METHODS):
            lab = label if mi == 0 else ""
            cells = (cell(res[("linear", task, f"{m} - {BASELINE}")], scale)
                     + cell(res[("boosted", task, f"{m} - {BASELINE}")], scale))
            lines.append(f"{lab} & {m.replace('TF-IDF', 'TF--IDF')} & " + " & ".join(cells) + " \\\\")
        if ti < len(TASKS) - 1:
            lines.append("\\midrule")
    lines += [
        "\\bottomrule", "\\end{tabular}", "\\end{adjustbox}",
        "\\caption{Paired regret differences from the no-text baseline of the same predictor (method minus No-text, "
        "lower is better), with 95\\% bootstrap intervals and two-sided sign-flip $p$-values corrected by Holm's "
        "method within each task and predictor. Bold marks corrected $p<0.05$. Appendix~\\ref{app:inference_mechanics} "
        "gives the test, the correction, and the resampling settings.}",
        "\\label{tab:app_paired_d}", "\\end{table}", ""]
    return "\n".join(lines)


def render_dec_pred(res: dict) -> str:
    """LaTeX source of the descriptive Dec - Pred table (tab:dec_pred)."""
    dl = [
        "% Gemma-E2B-Dec minus Gemma-E2B-Pred regret (descriptive, no p-value). Built by scripts/paper/paired_stats.py.",
        "\\begin{table}[!ht]", "\\centering",
        "\\caption{Regret with the decision-aware extraction prompt (Dec) minus regret with the prediction-only "
        "prompt (Pred), both from Gemma-E2B, with 95\\% paired intervals (Inventory: 32 seeds, other tasks: 9 to "
        "10 test periods). Positive values mean Dec has the higher regret. Differences are in task regret units, "
        "with Portfolio multiplied by $10^{3}$.}",
        "\\label{tab:dec_pred}", "\\footnotesize", "\\begin{tabular}{@{}lrcrc@{}}", "\\toprule",
        " & \\multicolumn{2}{c}{Linear predictor} & \\multicolumn{2}{c}{Boosted predictor} \\\\",
        "\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}",
        "Task & Difference & 95\\% interval & Difference & 95\\% interval \\\\", "\\midrule"]
    for task, label, scale in TASKS:
        cs: list[str] = []
        for pred in PREDICTORS:
            v = res[(pred, task, f"{DEC_PRED[0]} - {DEC_PRED[1]}")]
            if v["mean"] is None:
                cs += ["--", "--"]
            else:
                cs += [num(v["mean"], scale), f"[{num(v['lo'], scale)}, {num(v['hi'], scale)}]"]
        dl.append(f"{label} & " + " & ".join(cs) + " \\\\")
    dl += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(dl)


def write_family_csv(res: dict, path: Path) -> None:
    """The eleven-method family as CSV (read by the forest plot)."""
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["predictor", "task", "contrast", "n", "mean", "ci_lo", "ci_hi", "raw_p", "holm_m11", "status"])
        for pred in PREDICTORS:
            for task, *_ in TASKS:
                for m in METHODS:
                    k = (pred, task, f"{m} - {BASELINE}")
                    v = res[k]
                    if v["status"] == "pending":
                        w.writerow([pred, task, k[2], "", "", "", "", "", v["holm"], "pending"])
                    else:
                        w.writerow([pred, task, k[2], v["n"], v["mean"], v["lo"], v["hi"], v["p"], v["holm"], "tested"])


def build(per_unit_csv: Path, out_dir: Path) -> dict:
    """Compute the family, write the tables and the CSV, return the results."""
    data = pu.read_per_unit(per_unit_csv)
    res = compute(data)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "appendix_stats.tex").write_text(render_stats(res))
    (out_dir / "dec_vs_pred.tex").write_text(render_dec_pred(res))
    write_family_csv(res, out_dir / "single_family_m11.csv")
    return res


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("per_unit", type=Path)
    ap.add_argument("out_dir", type=Path)
    args = ap.parse_args(argv)
    res = build(args.per_unit, args.out_dir)
    for pred in PREDICTORS:
        for task, *_ in TASKS:
            sig = [m for m in METHODS if res[(pred, task, f"{m} - {BASELINE}")]["holm"] < 0.05]
            pend = [m for m in METHODS if res[(pred, task, f"{m} - {BASELINE}")]["status"] == "pending"]
            print(f"{pred:8s} {task:11s} SIG: {sig}  PENDING: {pend}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
