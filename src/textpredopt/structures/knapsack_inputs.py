"""One canonical budget-knapsack group input set for the conformance gate.

A coupled knapsack group is the set of instances that share one remediation
budget. Its inputs are spread over three places. The per-item cost and loss
parameters sit in each instance's ``optimization_metadata.sku_params``, the
realized exploitation events sit in ``uncertainty_targets.sku_targets``, and
the budget fraction and the integer cost precision sit in the optimizer
config, with an optional per-instance copy in ``optimization_metadata``.

The decision runner reads the optimizer config directly. The A3, B7 and B8
evaluators read this module instead. It reads every stored copy of a shared
scalar and raises when two of them disagree, so a group whose stored copies
contradict each other fails the gate instead of being scored under whichever
copy a caller happened to prefer. The continuous portfolio got the same
treatment in :mod:`textpredopt.structures.portfolio_inputs`, for the
same reason: two representations of one input can disagree, and until one
builder read both, nothing compared them.

A realized event is an indicator. The knapsack's realized objective multiplies
it by ``loss_if_exploited``, so a fractional label there is an expectation
being scored as an outcome. This module rejects one rather than averaging it
in silently.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from textpredopt.compat import dataclass
from textpredopt.harness.schemas import Instance
from textpredopt.structures.scenarios import sku_params

KNAPSACK_REPRESENTATION_TOLERANCE = 1e-12
"""Largest absolute difference two stored copies of one scalar may show."""

BINARY_EVENT_TOLERANCE = 1e-12
"""Largest distance a realized event may sit from exactly 0 or exactly 1."""

DEFAULT_COST_PRECISION = 1000
"""Integer cost units per currency unit when no cell declares a precision."""

REQUIRED_ITEM_FIELDS = (
    "patch_cost",
    "loss_if_exploited",
    "residual_loss_if_patched",
)
"""Per-item parameters the solve and the realized objective both need."""

OPTIONAL_ITEM_FIELDS = ("wait_cost",)
"""Per-item parameters the realized objective defaults to zero when absent."""


class KnapsackInputMismatch(ValueError):
    """Raised when two stored copies of one knapsack input disagree."""


@dataclass(frozen=True, slots=True)
class KnapsackGroupInputs:
    """One coupled group's items, realized events, budget and precision."""

    item_parameters: dict[str, dict[str, Any]]
    realized_events: dict[str, float]
    budget_fraction: float
    cost_precision: int

    @property
    def item_ids(self) -> list[str]:
        """Return the group's item identifiers in the solver's own order."""

        return sorted(self.item_parameters)

    @property
    def total_patch_cost(self) -> float:
        """Return what patching every item in the group would cost."""

        return float(
            sum(
                float(parameters["patch_cost"])
                for parameters in self.item_parameters.values()
            )
        )

    @property
    def budget(self) -> float:
        """Return the group's remediation budget in currency units."""

        return float(self.budget_fraction * self.total_patch_cost)

    def structure_parameters(self) -> dict[str, Any]:
        """Return the parameter mapping the knapsack structure methods take."""

        return {
            "sku_params": {
                item_id: dict(parameters)
                for item_id, parameters in self.item_parameters.items()
            },
            "budget_fraction": float(self.budget_fraction),
            "cost_precision": int(self.cost_precision),
        }


def _validated_item(item_id: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Return one item's parameters after checking every field it must carry."""

    missing = [name for name in REQUIRED_ITEM_FIELDS if parameters.get(name) is None]
    if missing:
        raise ValueError(
            f"Knapsack item {item_id!r} is missing {sorted(missing)}"
        )
    validated = dict(parameters)
    for name in (*REQUIRED_ITEM_FIELDS, *OPTIONAL_ITEM_FIELDS):
        if parameters.get(name) is None:
            continue
        try:
            value = float(parameters[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Knapsack item {item_id!r} has a non-numeric {name}"
            ) from exc
        if not math.isfinite(value):
            raise ValueError(f"Knapsack item {item_id!r} has a non-finite {name}")
        validated[name] = value
    if validated["patch_cost"] <= 0.0:
        raise ValueError(
            f"Knapsack item {item_id!r} has patch_cost "
            f"{validated['patch_cost']!r}, which is not positive"
        )
    return validated


def _group_items(group: Sequence[Instance]) -> dict[str, dict[str, Any]]:
    """Collect the group's items, refusing any item claimed twice."""

    items: dict[str, dict[str, Any]] = {}
    for instance in group:
        try:
            declared = sku_params(instance)
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"Instance {instance.instance_id} carries no "
                f"optimization_metadata.sku_params"
            ) from exc
        for raw_id, parameters in declared.items():
            item_id = str(raw_id)
            if item_id in items:
                raise ValueError(
                    f"Duplicate item in one coupled knapsack group: {item_id}"
                )
            items[item_id] = _validated_item(item_id, parameters)
    if not items:
        raise ValueError("A coupled knapsack group must contain at least one item")
    return items


def _group_events(
    group: Sequence[Instance], item_ids: Sequence[str]
) -> dict[str, float]:
    """Collect the group's realized exploitation events as 0/1 indicators."""

    events: dict[str, float] = {}
    for instance in group:
        targets = instance.uncertainty_targets.get("sku_targets", [])
        for target in targets:
            item_id = str(target["sku_id"])
            if item_id in events:
                raise ValueError(
                    f"Duplicate realized event for knapsack item {item_id}"
                )
            if target.get("realized_risk_event") is None:
                raise ValueError(
                    f"Knapsack item {item_id!r} carries no realized_risk_event"
                )
            event = float(target["realized_risk_event"])
            if not (
                abs(event) <= BINARY_EVENT_TOLERANCE
                or abs(event - 1.0) <= BINARY_EVENT_TOLERANCE
            ):
                raise ValueError(
                    f"Realized event for knapsack item {item_id!r} is {event!r}, "
                    "which is neither 0 nor 1"
                )
            events[item_id] = 0.0 if event < 0.5 else 1.0
    expected = {str(item_id) for item_id in item_ids}
    if set(events) != expected:
        missing = sorted(expected - set(events))
        extra = sorted(set(events) - expected)
        raise ValueError(
            "Knapsack realized events must cover exactly the group's items: "
            f"missing {missing}, unexpected {extra}"
        )
    return events


def _stored_scalars(
    group: Sequence[Instance], optimizer_config: Mapping[str, Any], name: str
) -> list[tuple[str, float]]:
    """Return every stored copy of one event-level scalar, named by origin."""

    found: list[tuple[str, float]] = []
    if optimizer_config.get(name) is not None:
        found.append((f"optimizer_config.{name}", float(optimizer_config[name])))
    for instance in group:
        metadata = instance.optimization_metadata
        if isinstance(metadata, Mapping) and metadata.get(name) is not None:
            found.append(
                (
                    f"{instance.instance_id}.optimization_metadata.{name}",
                    float(metadata[name]),
                )
            )
    return found


def _agreed_scalar(stored: Sequence[tuple[str, float]], name: str) -> float | None:
    """Return the one value every stored copy of a scalar agrees on."""

    if not stored:
        return None
    reference_name, reference = stored[0]
    for other_name, other in stored[1:]:
        if abs(other - reference) > KNAPSACK_REPRESENTATION_TOLERANCE:
            raise KnapsackInputMismatch(
                f"Knapsack {name} disagrees between {reference_name} "
                f"({reference!r}) and {other_name} ({other!r})"
            )
    return float(reference)


def knapsack_group_inputs(
    group: Sequence[Instance],
    optimizer_config: Mapping[str, Any] | None = None,
) -> KnapsackGroupInputs:
    """Assemble one coupled group's knapsack inputs and check them.

    Raises :class:`ValueError` when an item is missing a cost, when one item
    is claimed by two instances, when a realized event is absent or is not an
    indicator, or when the budget fraction is absent or outside ``[0, 1]``.
    Raises :class:`KnapsackInputMismatch` when the optimizer config and an
    instance store different values for the same scalar.
    """

    if not group:
        raise ValueError("A coupled knapsack group cannot be empty")
    config: Mapping[str, Any] = optimizer_config or {}
    items = _group_items(group)
    events = _group_events(group, sorted(items))

    fraction = _agreed_scalar(
        _stored_scalars(group, config, "budget_fraction"), "budget_fraction"
    )
    if fraction is None:
        raise ValueError(
            "A coupled knapsack group needs a budget_fraction, in the optimizer "
            "config or in every instance's optimization_metadata"
        )
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError(
            f"Knapsack budget_fraction must be finite and in [0, 1], not {fraction!r}"
        )

    stored_precision = _agreed_scalar(
        _stored_scalars(group, config, "cost_precision"), "cost_precision"
    )
    if stored_precision is None:
        precision = DEFAULT_COST_PRECISION
    else:
        precision = int(stored_precision)
        if float(precision) != stored_precision or precision <= 0:
            raise ValueError(
                f"Knapsack cost_precision must be a positive whole number, not "
                f"{stored_precision!r}"
            )
    return KnapsackGroupInputs(
        item_parameters=items,
        realized_events=events,
        budget_fraction=float(fraction),
        cost_precision=int(precision),
    )
