"""Main results table: mean test loss and mean regret per task, method and predictor panel.

Panel (a) is the linear predictor, panel (b) the boosted predictor, panel (c) the direct LLM forecast. Values
are means over the test periods of per_unit.csv. A method missing any required test period is shown as
``--``. The bold entry in each column is the minimum within the panel (compared at full precision).
Patching loss and both Portfolio columns are multiplied by 1000. ``means`` is also used by the figures.

    python scripts/paper/main_results_table.py PER_UNIT.csv OUT_DIR
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import per_unit as pu

TASKS = pu.TASKS
SCALE_LOSS = {"patching": 1e3, "portfolio": 1e3}
SCALE_REGRET = {"portfolio": 1e3}
LOSS_DEC = {"inventory": 2, "assortment": 4, "patching": 2, "portfolio": 2, "fuel": 3}
REGRET_DEC = {"inventory": 1, "assortment": 3, "patching": 0, "portfolio": 2, "fuel": 1}
FEATURE = ("TF-IDF", "Granite-Emb", "EmbeddingGemma")
LLM = tuple(f"{m}-{a}" for m in ("Gemma-E2B", "Gemma-E4B", "Gemma-31B", "GPT-6-Luna") for a in ("Pred", "Dec"))
DIRECT = tuple(f"{m}-Direct" for m in ("Gemma-E2B", "Gemma-E4B", "Gemma-31B", "GPT-6-Luna"))
PANELS = (
    ("linear", r"\textbf{Panel (a): linear predictor} \emph{(linear quantile model; logistic regression on Patching and Fuel)}",
     ("No-text", *FEATURE, *LLM)),
    ("boosted", r"\textbf{Panel (b): boosted-tree predictor} \emph{(histogram gradient boosting)}",
     ("No-text", *FEATURE, *LLM)),
    ("direct", r"\textbf{Panel (c): direct forecast}", DIRECT),
)
Means = dict[tuple[str, str, str], tuple[float | None, float | None]]


def published_units(task: str, predictor: str, method: str) -> list[Any]:
    """Return the test periods used in the published comparison."""
    if (task, predictor, method) == ("inventory", "direct", "Gemma-31B-Direct"):
        return [seed for seed in pu.UNITS[task] if seed != 12]
    return pu.UNITS[task]


def means(data: dict, *, published: bool = True) -> Means:
    """Mean (loss, regret) over the expected test periods per (predictor, task, method); None if incomplete."""
    out: Means = {}
    for (task, pred, method) in data:
        units = published_units(task, pred, method) if published else pu.UNITS[task]
        vals = []
        for col in ("loss", "regret"):
            s = pu.series(data, (task, pred, method), col, units)
            vals.append(sum(s) / len(s) if s else None)
        out[(pred, task, method)] = (vals[0], vals[1])
    return out


def _fmt(x: float | None, dec: int, scale: float) -> str:
    return "--" if x is None else f"{x * scale:.{dec}f}"


def render(mu: Means, ablation: str | None = None) -> str:
    """LaTeX text of the table."""
    coverage = ""
    if ablation is None and mu.get(("direct", "inventory", "Gemma-31B-Direct"), (None, None)) != (None, None):
        coverage = " Gemma-31B-Direct Inventory coverage is 31/32 seeds (seed 12 excluded)."
    head = [r"\begin{table}[!ht]", r"\centering",
            r"\caption{Test-split prediction loss (pinball loss for quantile forecasts, Brier loss for probabilities) "
            r"and regret (task units). Retail Assortment and Stock Portfolio report pinball loss at the median. "
            r"Lower is better. Patching prediction loss and both Stock Portfolio columns are "
            r"multiplied by $10^{3}$. Panel (a) uses the linear predictor, panel (b) the gradient-boosted predictor, and "
            r"panel (c) the LLM's own forecast. Each text row in panels (a) and (b) is compared with the No-text row of "
            r"its own panel. \textbf{Bold}: best in the column within the panel. Pred: fields extracted with the "
            r"prediction-only prompt; Dec: with the decision-aware prompt; Direct: the LLM forecasts the outcome itself. "
            r"No-text uses structured features only." + coverage + (f" Ablation: {ablation}." if ablation else "") + r"}",
            r"\label{tab:main_results}", r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}",
            r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
            r"& \multicolumn{2}{c}{Inventory} & \multicolumn{2}{c}{Assortment} & \multicolumn{2}{c}{Patching} & "
            r"\multicolumn{2}{c}{Portfolio ($\times10^{3}$)} & \multicolumn{2}{c}{Fuel} \\",
            r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7} \cmidrule(lr){8-9} \cmidrule(lr){10-11}",
            r" & Pred. loss & Regret & Pred. loss & Regret & Pred. loss & Regret & Pred. loss & Regret & Pred. loss & Regret \\",
            r" & & & & & ($\times10^{3}$) & & & & & \\"]
    body: list[str] = []
    for pi, (pred, title, methods) in enumerate(PANELS):
        body += [r"\midrule" if pi == 0 else r"\midrule", r"\addlinespace[4pt]" if pi else "",
                 rf"\multicolumn{{11}}{{@{{}}l}}{{{title}}} \\", r"\midrule"]
        body = [b for b in body if b]
        best: dict[tuple[str, int], float] = {}
        for t in TASKS:
            for j in (0, 1):
                v = [mu[(pred, t, m)][j] for m in methods if mu.get((pred, t, m), (None, None))[j] is not None]
                if v:
                    best[(t, j)] = min(v)
        for m in methods:
            cells = [m.replace("TF-IDF", "TF--IDF")]
            for t in TASKS:
                got = mu.get((pred, t, m), (None, None))
                for j, (dec, sc) in enumerate(((LOSS_DEC[t], SCALE_LOSS.get(t, 1.0)),
                                                (REGRET_DEC[t], SCALE_REGRET.get(t, 1.0)))):
                    txt = _fmt(got[j], dec, sc)
                    cells.append(rf"\textbf{{{txt}}}" if got[j] is not None and got[j] == best.get((t, j)) else txt)
            body.append(" & ".join(cells) + r" \\")
    return "\n".join(head + body + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def build(per_unit_csv: Path, out_dir: Path, ablation: str | None = None) -> Means:
    """Write main_results.tex to out_dir and return the means.

    Paper mode requires selection by validation loss. Another selection rule needs an ablation label,
    which is printed in the caption.
    """
    mu = means(pu.read_per_unit(per_unit_csv, ablation=ablation), published=ablation is None)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "main_results.tex").write_text(render(mu, ablation), encoding="utf-8")
    return mu


def main(argv: list[str] | None = None) -> int:
    """Read the per-period CSV and write the main table."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("per_unit_csv", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ablation", help="label required when the file was not selected by validation loss")
    a = ap.parse_args(argv)
    build(a.per_unit_csv, a.out_dir, a.ablation)
    print(f"Wrote {a.out_dir / 'main_results.tex'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
