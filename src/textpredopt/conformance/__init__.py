"""Scientific admission and per-cell conformance merge gates."""

from textpredopt.conformance.cell import (
    CellLike,
    ConformanceCell,
    resolve_cell,
)
from textpredopt.conformance.model import (
    CheckResult,
    CheckStatus,
    ConformanceReport,
)


def run_admission(cell: CellLike) -> ConformanceReport:
    """Run the three domain-admission checks."""

    from textpredopt.conformance.checks import run_admission_checks

    resolved = resolve_cell(cell)
    return ConformanceReport(
        cell_name=resolved.name,
        scope="admission",
        checks=tuple(run_admission_checks(resolved)),
    )


def run_conformance(cell: CellLike) -> ConformanceReport:
    """Run the seven per-cell validity checks."""

    from textpredopt.conformance.checks import run_conformance_checks

    resolved = resolve_cell(cell)
    return ConformanceReport(
        cell_name=resolved.name,
        scope="conformance",
        checks=tuple(run_conformance_checks(resolved)),
    )


def run_all(cell: CellLike) -> ConformanceReport:
    """Run admission and per-cell checks against one shared resolved cell."""

    resolved = resolve_cell(cell)
    return ConformanceReport.combine(
        resolved.name,
        (run_admission(resolved), run_conformance(resolved)),
    )


__all__ = [
    "CheckResult",
    "CheckStatus",
    "ConformanceCell",
    "ConformanceReport",
    "resolve_cell",
    "run_admission",
    "run_all",
    "run_conformance",
]
