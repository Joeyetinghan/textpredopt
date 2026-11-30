"""Command-line interface for the conformance merge gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from textpredopt.conformance import run_all
from textpredopt.conformance.cell import resolve_cell
from textpredopt.conformance.model import CheckStatus, ConformanceReport


def _compact(value: Any, *, limit: int = 96) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return text if len(text) <= limit else f"{text[: limit - 3]}..."


def render_table(report: ConformanceReport) -> str:
    """Render a stable, readable table with one row per measured check."""

    rows = [
        (
            check.check_id,
            check.status.value
            + ("*" if check.warning else "")
            + ("" if check.gating else "#"),
            check.title,
            check.explanation,
            _compact(check.value),
        )
        for check in report.checks
    ]
    headers = ("CHECK", "STATUS", "TITLE", "MEASUREMENT", "VALUE")
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]
    lines = [f"Cell: {report.cell_name}    Gate: {report.status.value}"]
    lines.append("  ".join(header.ljust(width) for header, width in zip(headers, widths)))
    lines.append("  ".join("-" * width for width in widths))
    lines.extend(
        "  ".join(value.ljust(width) for value, width in zip(row, widths))
        for row in rows
    )
    if any(check.warning for check in report.checks):
        lines.append("* PASS with a reported warning diagnostic.")
    if any(not check.gating for check in report.checks):
        lines.append("# Informational only; this check does not decide the gate.")
    if any(check.status is CheckStatus.DECLARED for check in report.checks):
        lines.append(
            "DECLARED does not block the gate: the cell declared a limitation the "
            "gate cannot verify. Read its declaration before accepting the result."
        )
    explained = [check for check in report.checks if check.reason]
    lines.extend(
        f"{check.status.value} {check.check_id}: {check.reason}" for check in explained
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m textpredopt.conformance")
    parser.add_argument("cell", help="Registered task-cell name")
    parser.add_argument("--registry", help="Path to a versioned task registry")
    parser.add_argument(
        "--json",
        dest="json_path",
        help="CI artifact path (default: artifacts/conformance/<cell>.json)",
    )
    parser.add_argument(
        "--no-json", action="store_true", help="Do not write the default JSON artifact"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cell = resolve_cell(args.cell, registry_path=args.registry)
        report = run_all(cell)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        print(f"conformance: {exc}", file=sys.stderr)
        return 2
    print(render_table(report))
    if not args.no_json:
        path = (
            Path(args.json_path)
            if args.json_path
            else Path("artifacts") / "conformance" / f"{args.cell}.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"JSON: {path}")
    return report.exit_code
