"""Forest plot of paired regret differences from No-text, by task (Figure 3).

Linear circles and boosted squares show the eleven text methods relative to the No-text row of their own
predictor, with 95% bootstrap intervals. Orange diamonds show the direct LLM forecasts relative to linear
No-text, with intervals when all required test periods are present and the mean alone otherwise. Inventory
direct intervals use the hashed-ID No-text series. Differences are a percentage of the baseline regret.
Intervals beyond the axis are truncated and marked with arrows. Methods
with a missing test period are drawn at the mean when it can be computed and are never given an interval.

    python scripts/paper/forest_plot.py PER_UNIT.csv OUT_DIR

Writes forest_regret.pdf, forest_regret.png and forest_regret_values.json. Needs matplotlib.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

import main_results_table as mr  # noqa: E402
import paired_stats as pst  # noqa: E402
import paper_stats as ps  # noqa: E402
import per_unit as pu  # noqa: E402

TASKS = list(pu.TASKS)
TITLE = pu.TASK_LABEL
METHODS = pst.METHODS
GROUP = ["emb"] * 3 + ["llm"] * 8
DIRECT = list(mr.DIRECT)
ALPHA = 0.05
XMIN, XMAX = -40, 100
DY = 0.2


# Decimals of the linear No-text regret in native units (Inventory, Assortment, Patching, Portfolio, Fuel).
LINEAR_BASE_DEC = {"inventory": 2, "assortment": 4, "patching": 2, "portfolio": 5, "fuel": 3}


def base_regret(task: str, predictor: str, x: float) -> float:
    """No-text regret used as the percentage denominator.

    Boosted values are rounded at the precision printed in the main results table (displayed scale and
    decimals) and converted back to native units. Linear values, also the baseline of the direct forecasts,
    are rounded to LINEAR_BASE_DEC decimals in native units.
    """
    if predictor == "boosted":
        scale = mr.SCALE_REGRET.get(task, 1.0)
        return float(f"{x * scale:.{mr.REGRET_DEC[task]}f}") / scale
    return round(x, LINEAR_BASE_DEC[task])


def baseline_label(task: str, x: float) -> str:
    """Printed No-text regret, in the units of the main table."""
    if task == "portfolio":
        return f"{x * 1e3:.2f}×10⁻³"
    return f"{x:.{mr.REGRET_DEC[task]}f}"


def _plot_interval(ax: Axes, interval: list[float], y: float, color: str, mean: float) -> None:
    lo, hi = interval
    clo, chi = min(max(lo, XMIN), XMAX), min(max(hi, XMIN), XMAX)
    ax.plot([clo, chi], [y, y], color=color, lw=1.0, solid_capstyle="butt", zorder=3)
    for x, inside in ((clo, lo >= XMIN), (chi, hi <= XMAX)):
        if inside:
            ax.plot([x, x], [y - 0.17, y + 0.17], color=color, lw=0.8, zorder=3)
    if mean > XMAX:
        ax.text(XMAX - 2, y - 0.32, f"{mean:.0f} [{lo:.0f}, {hi:.0f}]", ha="right", va="center", fontsize=5.6, color=color)
    if hi > XMAX:
        ax.plot([XMAX + (3.5 if mean >= XMAX else 0)], [y], ">", ms=3.0, color=color, clip_on=False)
    if lo < XMIN:
        ax.plot([XMIN - (3.5 if mean <= XMIN else 0)], [y], "<", ms=3.0, color=color, clip_on=False)


def collect_values(data: dict) -> dict[str, Any]:
    """Plotted quantities per task and method (also written as the JSON sidecar)."""
    fam = pst.compute(data)
    mu = mr.means(data)
    values: dict[str, Any] = {}
    for t in TASKS:
        lin_base = mu.get(("linear", t, "No-text"), (None, None))[1]
        boost_base = mu.get(("boosted", t, "No-text"), (None, None))[1]
        if lin_base is None:
            raise SystemExit(f"No-text linear regret is incomplete for {t}")
        lin_base = base_regret(t, "linear", lin_base)
        boost_base = None if boost_base is None else base_regret(t, "boosted", boost_base)
        base = {"linear": lin_base, "boosted": boost_base}
        values[t] = {"no_text_regret": base, "rows": {}}
        for m in METHODS:
            rec = {}
            for pred in pst.PREDICTORS:
                r = fam[(pred, t, f"{m} - {pst.BASELINE}")]
                b = base[pred]
                e: dict[str, Any] = {"holm_p": r["holm"], "status": r["status"], "significant": r["holm"] < ALPHA}
                if r["status"] == "tested":
                    k = 100.0 / b
                    e.update(mean_diff=r["mean"], ci95=[r["lo"], r["hi"]], pct_mean=r["mean"] * k,
                             pct_ci95=[r["lo"] * k, r["hi"] * k], raw_p=r["p"])
                else:
                    got = mu.get((pred, t, m), (None, None))[1]
                    e["pct_mean"] = None if got is None or b is None else 100 * (got - b) / b
                rec[pred] = e
            values[t]["rows"][m] = rec
        for m in DIRECT:
            units = mr.published_units(t, "direct", m)
            xa = pu.series(data, (t, "direct", m), "regret", units)
            baseline_key = (t, "linear", pst.BASELINE)
            if t == "inventory" and xa is not None:
                xb = pu.series(data, baseline_key, "regret_hashed", units)
                if xb is None:
                    archived_key = (t, "linear", pst.HASHED_BASELINE)
                    run_prefixed_key = (t, "linear", pst.RUN_PREFIXED_BASELINE)
                    if archived_key in data:
                        xb = pu.series(data, archived_key, "regret", units)
                    elif pu.series(data, run_prefixed_key, "regret", pu.UNITS[t]) is not None:
                        xb = pu.series(data, baseline_key, "regret", units)
                if xb is None:
                    raise ValueError(f"Inventory {m} requires linear No-text regret_hashed "
                                     "or its archived equivalent for every required seed.")
            else:
                xb = pu.series(data, baseline_key, "regret", units)
            k = 100.0 / lin_base
            if xa is not None and xb is not None:
                s = ps.paired_summary(np.array(xa) - np.array(xb), pst.design(t))
                e = {"status": "tested", "mean_diff": s["mean"], "ci95": [s["lo"], s["hi"]], "pct_mean": s["mean"] * k,
                     "pct_ci95": [s["lo"] * k, s["hi"] * k]}
            else:
                got = mu.get(("direct", t, m), (None, None))[1]
                e = {"status": "mean_only" if got is not None else "missing",
                     "pct_mean": None if got is None else (got - lin_base) * k}
                print(f"warning: {TITLE[t]} / {m} has no paired interval", file=sys.stderr)
            values[t]["rows"][m] = {"direct": e}
    return values


def draw(values: dict[str, Any], out_dir: Path) -> None:
    """Draw the figure and save PDF and PNG."""
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.titlesize": 7, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 5.2), sharey=True, sharex=True)
    BLUE, GREEN, VERM = "#0072B2", "#009E73", "#D55E00"
    COL = {"linear": BLUE, "boosted": GREEN}
    MK = {"linear": "o", "boosted": "s"}
    OFF = {"linear": -DY, "boosted": DY}
    ypos: dict[str, float] = {}
    y, prev = 0.0, None
    for m, g in zip(METHODS + DIRECT, GROUP + ["direct"] * len(DIRECT)):
        if prev is not None and g != prev:
            y += 0.5
        ypos[m] = y
        y += 1.0
        prev = g
    seps = [ypos[m] - 0.75 for i, m in enumerate(METHODS) if i and GROUP[i] != GROUP[i - 1]] + [ypos[DIRECT[0]] - 0.75]
    for ax, t in zip(axes, TASKS):
        for m in METHODS:
            for pred in pst.PREDICTORS:
                e = values[t]["rows"][m][pred]
                pm = e["pct_mean"]
                yy, c = ypos[m] + OFF[pred], COL[pred]
                if pm is None:
                    continue
                if e["status"] == "tested":
                    _plot_interval(ax, e["pct_ci95"], yy, c, pm)
                ax.plot([min(max(pm, XMIN), XMAX)], [yy], MK[pred], ms=2.6 if pred == "boosted" else 3.0,
                        mfc=c, mec=c, zorder=2)
        for m in DIRECT:
            e = values[t]["rows"][m]["direct"]
            pm = e["pct_mean"]
            if pm is None:
                continue
            if e["status"] == "tested":
                _plot_interval(ax, e["pct_ci95"], ypos[m], VERM, pm)
            ax.plot([min(max(pm, XMIN), XMAX)], [ypos[m]], "D", ms=2.6, mfc=VERM, mec=VERM, zorder=2)
            if e["status"] == "mean_only" and pm > XMAX:
                ax.plot([XMAX + 3.5], [ypos[m]], ">", ms=3.0, color=VERM, clip_on=False)
        for s_ in seps:
            ax.axhline(s_, color="0.85", lw=0.5, zorder=0)
        ax.axvline(0, color="black", lw=0.6, ls="--")
        ax.set_title("%s\nNo-text regret %s" % (TITLE[t], baseline_label(t, values[t]["no_text_regret"]["linear"])),
                     fontsize=7, pad=3)
        ax.set_xlim(XMIN - 5, XMAX + 5)
        ax.set_xticks([-40, 0, 40, 80])
        ax.set_ylim(y - 0.4, -0.6)
        ax.tick_params(length=2, pad=1.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yticks([ypos[m] for m in METHODS + DIRECT])
    axes[0].set_yticklabels(METHODS + DIRECT)
    fig.supxlabel("change in regret from No-text (%)", fontsize=7, y=0.0)
    handles = [Line2D([], [], marker="o", color=BLUE, lw=1.0, ms=3.4, label="Linear"),
               Line2D([], [], marker="s", color=GREEN, lw=1.0, ms=3.0, label="Boosted"),
               Line2D([], [], marker="D", color=VERM, lw=1.0, ms=3.0, label="Direct forecast")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=6.5, frameon=False,
               bbox_to_anchor=(0.55, 1.0), handletextpad=0.3, columnspacing=1.0)
    fig.subplots_adjust(left=0.15, right=0.985, bottom=0.06, top=0.9, wspace=0.16)
    fig.savefig(out_dir / "forest_regret.pdf")
    fig.savefig(out_dir / "forest_regret.png", dpi=200)
    plt.close(fig)


def build(per_unit_csv: Path, out_dir: Path) -> dict[str, Any]:
    """Write the figure and its JSON sidecar to out_dir."""
    values = collect_values(pu.read_per_unit(per_unit_csv))
    out_dir.mkdir(parents=True, exist_ok=True)
    draw(values, out_dir)
    (out_dir / "forest_regret_values.json").write_text(json.dumps(values, indent=1))
    return values


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("per_unit_csv", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args(argv)
    build(a.per_unit_csv, a.out_dir)
    print(f"Wrote {a.out_dir / 'forest_regret.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
