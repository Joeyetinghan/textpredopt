"""Paired figure: percent change in regret of each text method under the linear and boosted predictors.

Each change is measured against the No-text row of the same predictor. A grey segment joins the two values
of one method. Coordinates come from the mean regret over the test periods of per_unit.csv.

    python scripts/paper/predictor_pair_figure.py PER_UNIT.csv OUT_DIR

Writes predictor_pair.pdf and predictor_pair_values.json. Needs matplotlib.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import main_results_table as mr  # noqa: E402
import per_unit as pu  # noqa: E402

NAMES = {"inventory": "Inventory Planning", "assortment": "Retail Assortment", "patching": "Patch Prioritization",
         "portfolio": "Portfolio", "fuel": "Fuel"}
METHODS = [m for m in mr.PANELS[0][2] if m != "No-text"]


def pair_values(mu: mr.Means) -> dict[str, list[dict[str, Any]]]:
    """Per task, the linear and boosted percent change in regret for every method with both values."""
    values: dict[str, list[dict[str, Any]]] = {}
    for t in pu.TASKS:
        bl, bb = mu.get(("linear", t, "No-text"), (None, None))[1], mu.get(("boosted", t, "No-text"), (None, None))[1]
        out = []
        for m in METHODS:
            a, b = mu.get(("linear", t, m), (None, None))[1], mu.get(("boosted", t, m), (None, None))[1]
            if None in (a, b, bl, bb):
                continue
            out.append({"method": m, "linear_pct": 100 * (a - bl) / bl, "boosted_pct": 100 * (b - bb) / bb})
        if out:
            values[t] = out
    return values


def draw(values: dict[str, list[dict[str, Any]]], out_dir: Path) -> None:
    """Draw one panel per task."""
    tasks = list(values)
    fig, axes = plt.subplots(1, len(tasks), figsize=(2.3 * len(tasks), 3.1), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        rows = values[t]
        ys = list(range(len(rows)))[::-1]
        for y, r in zip(ys, rows):
            ax.plot([r["linear_pct"], r["boosted_pct"]], [y, y], color="0.7", lw=1, zorder=1)
            ax.scatter(r["linear_pct"], y, s=22, facecolor="white", edgecolor="#b2182b", lw=1.1, zorder=2,
                       label="Linear" if y == ys[0] else None)
            ax.scatter(r["boosted_pct"], y, s=22, color="#2166ac", zorder=3,
                       label="Boosted trees" if y == ys[0] else None)
        ax.axvline(0, color="0.3", lw=0.7)
        ax.set_yticks(ys)
        ax.set_yticklabels([r["method"] for r in rows], fontsize=7)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_title(NAMES.get(t, t), fontsize=8)
        ax.set_xlabel("Change in regret (%)", fontsize=7)
        lo = min(min(r["linear_pct"], r["boosted_pct"]) for r in rows)
        hi = max(max(r["linear_pct"], r["boosted_pct"]) for r in rows)
        pad = 0.08 * (hi - lo + 1)
        ax.set_xlim(min(lo, 0) - pad, max(hi, 0) + pad)
        ax.grid(axis="x", color="0.92", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, fontsize=7, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.93))
    fig.savefig(out_dir / "predictor_pair.pdf")
    plt.close(fig)


def build(per_unit_csv: Path, out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Write the figure and its JSON sidecar to out_dir."""
    values = pair_values(mr.means(pu.read_per_unit(per_unit_csv)))
    out_dir.mkdir(parents=True, exist_ok=True)
    draw(values, out_dir)
    (out_dir / "predictor_pair_values.json").write_text(json.dumps(values, indent=1))
    return values


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("per_unit_csv", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args(argv)
    build(a.per_unit_csv, a.out_dir)
    print(f"Wrote {a.out_dir / 'predictor_pair.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
