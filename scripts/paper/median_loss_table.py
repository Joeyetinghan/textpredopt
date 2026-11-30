"""Appendix median-loss table: percent change in full pinball loss, median-only loss and regret.

Reads per_unit.csv (columns mae and pinball3 are required) for Assortment and Portfolio, the two tasks whose
optimizers use only the median forecast. Each method is paired with No-text of the same predictor over the
test periods. The percent change is 100 * (method - No-text) / mean(No-text), with 95% circular block
bootstrap intervals (block length 3, 10,000 resamples). The last row of each panel is the Spearman
correlation between the loss change and the regret change across the eleven methods.

    python scripts/paper/median_loss_table.py PER_UNIT.csv OUT_DIR
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import paper_stats as ps
import per_unit as pu

PANELS = (("assortment", "Panel (a) Retail Assortment"), ("portfolio", "Panel (b) Stock Portfolio"))
PREDICTORS = ("linear", "boosted")
METHODS = ("TF-IDF", "Granite-Emb", "EmbeddingGemma", "Gemma-E2B-Pred", "Gemma-E2B-Dec", "Gemma-E4B-Pred",
           "Gemma-E4B-Dec", "Gemma-31B-Pred", "Gemma-31B-Dec", "GPT-6-Luna-Pred", "GPT-6-Luna-Dec")
COLUMNS = ("pinball3", "mae", "regret")
BASELINE = "No-text"
Interval = tuple[float, float, float]


def compute(data: dict) -> dict[tuple[str, str, str], list[Interval]]:
    """Percent-change intervals per (task, predictor, method); methods without full data are omitted."""
    out: dict[tuple[str, str, str], list[Interval]] = {}
    for task, _ in PANELS:
        units = pu.UNITS[task]
        for pred in PREDICTORS:
            base = [pu.series(data, (task, pred, BASELINE), c, units) for c in COLUMNS]
            if any(b is None for b in base):
                continue
            base_a = np.array(base, dtype=float).T
            base_mean = base_a.mean(axis=0)
            for m in METHODS:
                cols = [pu.series(data, (task, pred, m), c, units) for c in COLUMNS]
                if any(c is None for c in cols):
                    continue
                diff = 100 * (np.array(cols, dtype=float).T - base_a) / base_mean
                res = []
                for j in range(len(COLUMNS)):
                    s = ps.paired_summary(diff[:, j], ps.BLOCK_BOOTSTRAP)
                    res.append((s["mean"], s["lo"], s["hi"]))
                out[(task, pred, m)] = res
    return out


def fmt(iv: Interval) -> str:
    c, lo, hi = iv
    return rf"${c:.1f}$ {{\tiny[${lo:.1f}$, ${hi:.1f}$]}}"


def render(res: dict) -> str:
    """LaTeX text of the table."""
    lines = [r"\begin{table}[!ht]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule"]
    incomplete = False
    for ti, (task, title) in enumerate(PANELS):
        lines += [rf"\multicolumn{{7}}{{@{{}}l}}{{\textbf{{{title}}}}} \\",
                  r"& \multicolumn{3}{c}{Linear} & \multicolumn{3}{c}{Boosted} \\",
                  r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
                  r"Method & Full & Median & Regret & Full & Median & Regret \\", r"\midrule"]
        for m in METHODS:
            cells = [m.replace("TF-IDF", "TF--IDF")]
            for pred in PREDICTORS:
                iv = res.get((task, pred, m))
                incomplete |= iv is None
                cells += [fmt(i) for i in iv] if iv else ["n/a"] * 3
            lines.append(" & ".join(cells) + r" \\")
        rho = [r"Spearman $\rho$"]
        for pred in PREDICTORS:
            pts = np.array([[i[0] for i in res[(task, pred, m)]] for m in METHODS if (task, pred, m) in res])
            for j in (0, 1):
                r = spearmanr(pts[:, j], pts[:, 2]).statistic if len(pts) >= 2 else math.nan
                rho.append(rf"${r:.2f}$" if math.isfinite(r) else "n/a")
            rho.append("")
        lines += [r"\midrule", " & ".join(rho) + r" \\",
                  r"\midrule\addlinespace" if ti == 0 else r"\bottomrule"]
    which = "methods with available values" if incomplete else "11 methods"
    lines += [r"\end{tabular}",
              r"\caption{Percent change from the no-text baseline of the same predictor in pinball loss over the "
              "0.1, 0.5, and 0.9 quantiles (Full), in pinball loss on the median alone (Median), and in regret, "
              "on the two tasks whose optimizers use only the median forecast. "
              r"Brackets give paired 95\% intervals over test periods (10 per task). "
              "The last row of each panel gives the Spearman correlation between the loss change and the "
              f"regret change across the {which} for that task and predictor." + "}",
              r"\label{tab:app_median_loss}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def build(per_unit_csv: Path, out_dir: Path) -> dict:
    """Write appendix_median_loss.tex to out_dir and return the intervals."""
    res = compute(pu.read_per_unit(per_unit_csv))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "appendix_median_loss.tex").write_text(render(res), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("per_unit_csv", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args(argv)
    print(f"Wrote {a.out_dir / 'appendix_median_loss.tex'} ({len(build(a.per_unit_csv, a.out_dir))} comparisons)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
