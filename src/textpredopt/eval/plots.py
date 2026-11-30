"""Small SVG summary plots without external plotting dependencies."""

from __future__ import annotations

from pathlib import Path


def write_summary_svg(summary: dict, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    values = {
        "pinball": summary["prediction"]["mean_pinball_loss"],
        "profit": summary["decision"]["average_realized_profit"],
        "regret": summary["decision"]["average_regret"],
    }
    width = 420
    height = 260
    max_value = max(abs(value) for value in values.values()) or 1.0
    x = 40
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white" />',
        f'<text x="20" y="24" font-size="16">{summary["run_id"]}</text>',
    ]
    for label, value in values.items():
        bar_height = 140 * (abs(value) / max_value)
        y = 200 - bar_height
        pieces.append(f'<rect x="{x}" y="{y:.1f}" width="70" height="{bar_height:.1f}" fill="#0f62fe" />')
        pieces.append(f'<text x="{x}" y="220" font-size="11">{label}</text>')
        pieces.append(f'<text x="{x}" y="{y - 6:.1f}" font-size="11">{value:.3f}</text>')
        x += 110
    pieces.append("</svg>")
    target.write_text("".join(pieces))
    return target


def write_sweep_svg(
    *,
    title: str,
    x_labels: list[str],
    series_by_name: dict[str, list[float]],
    path: str | Path,
    y_label: str,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    width = 760
    height = 360
    left = 70
    right = 30
    top = 48
    bottom = 64
    plot_width = width - left - right
    plot_height = height - top - bottom
    colors = ["#0f62fe", "#ff832b", "#24a148", "#8a3ffc", "#d12771"]
    all_values = [value for values in series_by_name.values() for value in values]
    min_value = min(all_values) if all_values else 0.0
    max_value = max(all_values) if all_values else 1.0
    if max_value == min_value:
        max_value += 1.0
    value_padding = 0.08 * (max_value - min_value)
    min_value -= value_padding
    max_value += value_padding

    def x_at(index: int) -> float:
        if len(x_labels) == 1:
            return left + plot_width / 2.0
        return left + index * (plot_width / (len(x_labels) - 1))

    def y_at(value: float) -> float:
        scaled = (value - min_value) / (max_value - min_value)
        return top + plot_height * (1.0 - scaled)

    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white" />',
        f'<text x="{left}" y="24" font-size="18">{title}</text>',
        f'<line x1="{left}" y1="{top + plot_height}" x2="{left + plot_width}" y2="{top + plot_height}" stroke="#444" />',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_height}" stroke="#444" />',
        f'<text x="16" y="{top + 12}" font-size="12">{y_label}</text>',
    ]

    for tick_index in range(5):
        fraction = tick_index / 4.0
        value = max_value - fraction * (max_value - min_value)
        y = top + fraction * plot_height
        pieces.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + plot_width}" y2="{y:.1f}" stroke="#e0e0e0" />')
        pieces.append(f'<text x="10" y="{y + 4:.1f}" font-size="11">{value:.2f}</text>')

    for index, label in enumerate(x_labels):
        x = x_at(index)
        pieces.append(f'<line x1="{x:.1f}" y1="{top + plot_height}" x2="{x:.1f}" y2="{top + plot_height + 6}" stroke="#444" />')
        pieces.append(f'<text x="{x:.1f}" y="{height - 24}" font-size="11" text-anchor="middle">{label}</text>')

    legend_x = left
    legend_y = height - 10
    for series_index, (name, values) in enumerate(series_by_name.items()):
        color = colors[series_index % len(colors)]
        points = " ".join(f"{x_at(index):.1f},{y_at(value):.1f}" for index, value in enumerate(values))
        pieces.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{points}" />')
        for index, value in enumerate(values):
            x = x_at(index)
            y = y_at(value)
            pieces.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{color}" />')
        pieces.append(f'<rect x="{legend_x}" y="{legend_y - 10}" width="12" height="12" fill="{color}" />')
        pieces.append(f'<text x="{legend_x + 18}" y="{legend_y}" font-size="12">{name}</text>')
        legend_x += 180

    pieces.append("</svg>")
    target.write_text("".join(pieces))
    return target
