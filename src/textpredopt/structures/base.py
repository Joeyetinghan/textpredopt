"""Common contract for benchmark decision structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Generic, Mapping, TypeVar

SummaryT = TypeVar("SummaryT")
DecisionT = TypeVar("DecisionT")
OutcomeT = TypeVar("OutcomeT")


class DecisionStructure(ABC, Generic[SummaryT, DecisionT, OutcomeT]):
    """Map uncertainty summaries and instance parameters into scored decisions.

    A new benchmark structure must implement five boundaries:

    * :meth:`solve` converts predictor-visible distributional summaries into a
      feasible decision;
    * :meth:`oracle` converts the benchmark's best-available uncertainty
      summaries into the reference decision;
    * :meth:`trivial_policy` constructs the fixed no-information decision used
      as the normalized metric's zero floor;
    * :meth:`realized_objective` evaluates any decision against held-out
      outcomes without consulting predictor inputs; and
    * :meth:`normalize_metric` orients and scales that realized objective so
      the trivial policy is zero and the oracle is one when the anchors are
      distinct.

    Summary, outcome, parameter, and decision payloads intentionally remain
    structure-specific. Implementations must document their concrete mapping
    keys and validate malformed inputs at their public boundary.
    """

    structure_id: str

    @abstractmethod
    def solve(
        self,
        predicted_summaries: Mapping[str, SummaryT],
        instance_parameters: Mapping[str, Any],
    ) -> DecisionT:
        """Return a feasible decision from predictor-visible summaries."""

    @abstractmethod
    def oracle(
        self,
        oracle_summaries: Mapping[str, SummaryT],
        instance_parameters: Mapping[str, Any],
    ) -> DecisionT:
        """Return the reference decision from gold or oracle summaries."""

    @abstractmethod
    def trivial_policy(self, instance_parameters: Mapping[str, Any]) -> DecisionT:
        """Return the fixed no-information policy that defines metric zero."""

    @abstractmethod
    def realized_objective(
        self,
        decision: DecisionT,
        realized_outcomes: Mapping[str, OutcomeT],
        instance_parameters: Mapping[str, Any],
    ) -> float:
        """Evaluate a decision only against held-out realized outcomes."""

    @abstractmethod
    def normalize_metric(
        self,
        *,
        achieved_value: float,
        oracle_value: float,
        trivial_value: float,
    ) -> float | None:
        """Scale the realized objective to trivial=0 and oracle=1.

        Return ``None`` when oracle and trivial anchors coincide, because the
        normalized metric is then undefined. Values outside ``[0, 1]`` are
        permitted: a submitted policy may underperform the trivial policy or,
        with finite-sample oracles, outperform the reported oracle.
        """
