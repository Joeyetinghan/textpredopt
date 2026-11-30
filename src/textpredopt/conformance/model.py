"""Typed result objects for the conformance merge gate."""

from __future__ import annotations

from enum import Enum
from typing import Any, Iterable

from textpredopt.compat import dataclass


class CheckStatus(str, Enum):
    """The only outcomes a conformance check may return.

    Severity, worst to best: ``ERROR`` > ``FAIL`` > ``DECLARED`` >
    ``PASS``/``SKIP``. ``DECLARED`` sits between ``PASS`` and ``FAIL``. It
    marks a check that the gate could not verify but that the cell has
    explicitly declared, so the limitation is recorded rather than silently
    passed. A declared check does not fail the gate; it is printed with its
    declaration text and it colours the whole report's status so a reader
    cannot miss it.
    """

    PASS = "PASS"
    DECLARED = "DECLARED"
    FAIL = "FAIL"
    ERROR = "ERROR"
    SKIP = "SKIP"


BLOCKING_STATUSES = (CheckStatus.ERROR, CheckStatus.FAIL)
"""Statuses that stop a gating check from admitting a cell."""

NON_PASSING_STATUSES = (CheckStatus.ERROR, CheckStatus.FAIL, CheckStatus.DECLARED)
"""Non-PASS outcomes a gating check may report, worst first.

``DECLARED`` ranks below ``FAIL``/``ERROR`` but above ``PASS``/``SKIP``: it
keeps an unverifiable declaration visible on the summary line without
blocking the gate (see :data:`BLOCKING_STATUSES`).
"""


@dataclass(frozen=True, slots=True)
class CheckResult:
    """One auditable conformance measurement."""

    check_id: str
    title: str
    status: CheckStatus
    explanation: str
    value: Any
    reason: str | None = None
    warning: bool = False
    gating: bool = True

    def __post_init__(self) -> None:
        if not self.explanation.strip():
            raise ValueError("A check result must explain what it measured")
        if self.status is CheckStatus.SKIP and not (self.reason or "").strip():
            raise ValueError("A skipped check must include a reason")
        if self.status is CheckStatus.ERROR and not (self.reason or "").strip():
            raise ValueError("An errored check must name what it could not measure")
        if self.status is CheckStatus.DECLARED and not (self.reason or "").strip():
            raise ValueError("A declared check must include the declaration it accepted")

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "check_id": self.check_id,
            "title": self.title,
            "status": self.status.value,
            "explanation": self.explanation,
            "value": self.value,
            "warning": self.warning,
        }
        if not self.gating:
            payload["gating"] = False
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload


@dataclass(frozen=True, slots=True)
class ConformanceReport:
    """A complete admission, per-cell, or combined gate report."""

    cell_name: str
    scope: str
    checks: tuple[CheckResult, ...]

    @property
    def status(self) -> CheckStatus:
        """Return the worst gating outcome; informational checks never gate.

        Ordered worst to best: ``ERROR`` > ``FAIL`` > ``DECLARED`` >
        ``PASS``/``SKIP``. ``DECLARED`` outranks ``PASS`` so an unverifiable
        declaration stays visible on the summary line, but only
        ``FAIL``/``ERROR`` block the gate (see :attr:`passed`).
        """

        observed = {check.status for check in self.checks if check.gating}
        return next(
            (status for status in NON_PASSING_STATUSES if status in observed),
            CheckStatus.PASS,
        )

    @property
    def passed(self) -> bool:
        return self.status not in BLOCKING_STATUSES

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell": self.cell_name,
            "scope": self.scope,
            "status": self.status.value,
            "checks": [check.to_dict() for check in self.checks],
        }

    @classmethod
    def combine(
        cls, cell_name: str, reports: Iterable["ConformanceReport"]
    ) -> "ConformanceReport":
        checks = tuple(check for report in reports for check in report.checks)
        return cls(cell_name=cell_name, scope="all", checks=checks)
