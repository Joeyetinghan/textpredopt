"""Figure 1: change in prediction loss against change in regret, one panel per task.

Each point is one text method under one predictor (open circles linear, filled circles boosted), measured
against the No-text row of the same predictor. Coordinates are percent changes in the mean test loss and mean
regret. Inventory and Fuel use the means at the printed precision of the main results table (including the
No-text denominator), as published; the other tasks use full-precision means. The panel title gives the
Spearman correlation across the linear points (undefined when the losses tie).

    python scripts/paper/loss_regret_figure.py PER_UNIT.csv OUT_DIR

Writes loss_regret_structure.pdf and loss_regret_structure_values.json. Needs matplotlib and scipy.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import main_results_table as mr  # noqa: E402
import per_unit as pu  # noqa: E402

ORDER = ["inventory", "assortment", "patching", "portfolio", "fuel"]  # panel order of the main results table
TABLE_PRECISION = ("inventory", "fuel")  # tasks whose published points use the rounded table entries
COLORS = {"inventory": "#0072B2", "assortment": "#E69F00", "patching": "#009E73", "portfolio": "#CC79A7", "fuel": "#D55E00"}
METHODS = tuple(m for m in mr.PANELS[0][2] if m != "No-text")


def table_value(task: str, column: int, x: float | None) -> float | None:
    """Mean rounded to the precision printed in the main results table (same scale and decimals)."""
    if x is None or task not in TABLE_PRECISION:
        return x
    scale = (mr.SCALE_LOSS, mr.SCALE_REGRET)[column].get(task, 1.0)
    dec = (mr.LOSS_DEC, mr.REGRET_DEC)[column][task]
    return float(f"{x * scale:.{dec}f}")


def points(mu: mr.Means) -> list[dict[str, Any]]:
    """Percent changes in loss and regret for every method with complete data."""
    pts = []
    for pred in ("linear", "boosted"):
        for t in ORDER:
            l0, r0 = (table_value(t, j, v) for j, v in enumerate(mu.get((pred, t, "No-text"), (None, None))))
            for m in METHODS:
                l, r = (table_value(t, j, v) for j, v in enumerate(mu.get((pred, t, m), (None, None))))
                if None in (l, r, l0, r0) or l0 == 0 or r0 == 0:
                    continue
                pts.append({"method": m, "task": t, "predictor": pred,
                            "loss_pct": 100 * (l - l0) / l0, "regret_pct": 100 * (r - r0) / r0})
    return pts


def rho_by_task(pts: list[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    """Spearman correlation of loss change and regret change per task and predictor."""
    out: dict[str, dict[str, float | None]] = {}
    for t in ORDER:
        out[t] = {}
        for pred in ("linear", "boosted"):
            xs = [q["loss_pct"] for q in pts if q["task"] == t and q["predictor"] == pred]
            ys = [q["regret_pct"] for q in pts if q["task"] == t and q["predictor"] == pred]
            out[t][pred] = None if len(set(round(v, 9) for v in xs)) < 2 else float(spearmanr(xs, ys).statistic)
    return out


def draw(pts: list[dict[str, Any]], rho: dict, out_dir: Path) -> None:
    """Draw the five panels."""
    plt.rcParams.update({"font.size": 7})
    fig, axs = plt.subplots(1, 5, figsize=(7.0, 2.1))
    for k, (ax, t) in enumerate(zip(axs, ORDER)):
        sub = [q for q in pts if q["task"] == t]
        if not sub:
            continue
        x = [q["loss_pct"] for q in sub]
        y = [q["regret_pct"] for q in sub]
        px, py = 0.1 * (max(x) - min(x) + 1e-9), 0.1 * (max(y) - min(y) + 1e-9)
        xl = (min(min(x), 0) - px, max(max(x), 0) + px) if t != "portfolio" else (min(min(x), -0.1) * 1.5, max(x) * 4)
        yl = (min(min(y), 0) - py - 0.22 * (max(y) - min(y)), max(max(y), 0) + py)
        if t == "portfolio":
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xticks([0, 100])
            ax.set_xticklabels(["0", "100"])
            ax.set_xticks([1, 10, 1000], minor=True)
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.fill_between([xl[0], 0], 0, yl[1], color="0.9", zorder=0)
        ax.axhline(0, color="0.3", lw=0.6)
        ax.axvline(0, color="0.3", lw=0.6)
        for q in sub:
            c = COLORS[t]
            if q["predictor"] == "linear":
                ax.scatter(q["loss_pct"], q["regret_pct"], s=12, facecolor="white", edgecolor=c, lw=0.9, zorder=3)
            else:
                ax.scatter(q["loss_pct"], q["regret_pct"], s=12, color=c, zorder=3)
        rl = rho[t]["linear"]
        ax.set_title(f"{pu.TASK_LABEL[t]}\n" + ("$\\rho$ undefined" if rl is None else f"$\\rho$ = {rl:+.2f}"),
                     fontsize=7.5, linespacing=1.15)
        ax.set_xlabel("Change in prediction\nloss (%)", fontsize=7)
        if k == 0:
            ax.set_ylabel("Change in regret (%)", fontsize=7)
        ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.subplots_adjust(wspace=0.5)
    fig.savefig(out_dir / "loss_regret_structure.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def build(per_unit_csv: Path, out_dir: Path) -> dict[str, Any]:
    """Write the figure and its JSON sidecar to out_dir."""
    pts = points(mr.means(pu.read_per_unit(per_unit_csv)))
    rho = rho_by_task(pts)
    out_dir.mkdir(parents=True, exist_ok=True)
    draw(pts, rho, out_dir)
    side = {"scatter": pts, "rho_linear_boosted": rho}
    (out_dir / "loss_regret_structure_values.json").write_text(json.dumps(side, indent=1))
    return side


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("per_unit_csv", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args(argv)
    build(a.per_unit_csv, a.out_dir)
    print(f"Wrote {a.out_dir / 'loss_regret_structure.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
