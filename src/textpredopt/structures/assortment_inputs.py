"""One canonical assortment parameter set for the runner and the gate.

An assortment decision event is a coupled group of candidate products, one
instance per product, sharing a ``coupling_key``. Each instance carries what is
its own -- the product's listed ``revenue`` and its ``prior_attraction`` -- and
restates what the whole group shares: the candidate list, the cardinality limit
and the margin rate. Restated facts can disagree, and a group whose instances
disagree about how many shelf slots exist is not one decision event.

This module is the single reader. It checks every restatement, raises
:class:`AssortmentInputMismatch` on any disagreement, and returns the parameter
mapping :mod:`textpredopt.structures.mnl_assortment` consumes. The
decision runner calls it, and so must any later evaluator, so the decision
taken and the decision audited are built from the same numbers.

The optimizer config owns nothing here. Cardinality, margin and the candidate
list are properties of the data, not of the policy being evaluated, so a config
that restates one is rejected rather than silently preferred.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from textpredopt.harness.schemas import Instance

ASSORTMENT_SCALAR_TOLERANCE = 1e-12
"""Largest absolute difference two restatements of one scalar may show."""

GROUP_FIELDS: tuple[tuple[str, ...], ...] = (
    ("assets", "candidate_assets"),
    ("cardinality", "K"),
    ("margin_rate", "margin"),
)
"""Fields that describe the decision event, with their accepted aliases."""

INSTANCE_OWNED_FIELDS = (
    "assets",
    "candidate_assets",
    "cardinality",
    "K",
    "margin_rate",
    "margin",
    "revenue",
    "revenues",
    "prior_attraction",
    "prior_attractions",
)
"""Fields an optimizer config must not declare, because the data owns them."""


class AssortmentInputMismatch(ValueError):
    """Raised when a coupled group's instances describe different events."""


def assortment_product(instance: Instance) -> str:
    """Return the single candidate product one assortment instance represents."""

    targets = instance.uncertainty_targets.get("sku_targets", [])
    if len(targets) != 1 or "sku_id" not in targets[0]:
        raise ValueError(
            "Each assortment instance must carry exactly one product target"
        )
    return str(targets[0]["sku_id"])


def _read(metadata: Mapping[str, Any], names: Sequence[str]) -> Any:
    """Return the first present alias of one field, or raise naming it."""

    for name in names:
        if name in metadata:
            return metadata[name]
    raise ValueError(f"Assortment instance is missing {names[0]!r}")


def _as_product_list(value: Any) -> list[str]:
    """Return a declared candidate sequence as a list of identifiers."""

    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, (list, tuple)
    ):
        raise ValueError("Assortment assets must be a sequence of product identifiers")
    products = [str(product) for product in value]
    if not products or len(set(products)) != len(products):
        raise ValueError("Assortment assets must be non-empty and unique")
    return products


def _as_number(value: Any, name: str) -> float:
    """Return one declared scalar as a finite float."""

    if isinstance(value, bool):
        raise ValueError(f"Assortment {name} must be a finite number")
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Assortment {name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"Assortment {name} must be a finite number")
    return converted


def _agreed_group_field(
    group: Sequence[Instance], names: Sequence[str]
) -> Any:
    """Return one event-level field after checking every instance restates it."""

    values: list[tuple[str, Any]] = []
    for instance in group:
        values.append(
            (instance.instance_id, _read(instance.optimization_metadata, names))
        )
    reference_id, reference = values[0]
    for other_id, other in values[1:]:
        if isinstance(reference, (list, tuple)) or isinstance(other, (list, tuple)):
            if list(reference) != list(other):
                raise AssortmentInputMismatch(
                    f"Assortment {names[0]} differs between {reference_id} and "
                    f"{other_id}"
                )
            continue
        left = _as_number(reference, names[0])
        right = _as_number(other, names[0])
        if abs(left - right) > ASSORTMENT_SCALAR_TOLERANCE:
            raise AssortmentInputMismatch(
                f"Assortment {names[0]} disagrees between {reference_id} "
                f"({left!r}) and {other_id} ({right!r})"
            )
    return reference


def assortment_group_parameters(
    group: Sequence[Instance],
    optimizer_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one decision event's assortment parameters from its instances.

    Every instance in ``group`` must name the same candidate list, cardinality
    and margin rate, must represent one distinct product of that list, and the
    group as a whole must cover the list exactly. Anything else raises, because
    a partially covered candidate list would silently change the problem the
    optimizer solves.
    """

    if not group:
        raise ValueError("Cannot solve an empty assortment group")
    config: Mapping[str, Any] = optimizer_config or {}
    declared = [field for field in INSTANCE_OWNED_FIELDS if field in config]
    if declared:
        raise ValueError(
            "The optimizer config must not declare instance-owned assortment "
            f"fields: {sorted(declared)}"
        )

    products = _as_product_list(_agreed_group_field(group, GROUP_FIELDS[0]))
    cardinality_value = _as_number(
        _agreed_group_field(group, GROUP_FIELDS[1]), "cardinality"
    )
    margin_rate = _as_number(_agreed_group_field(group, GROUP_FIELDS[2]), "margin_rate")

    own = [assortment_product(instance) for instance in group]
    if len(own) != len(set(own)):
        raise ValueError("Duplicate product in an assortment group")
    if set(own) != set(products):
        raise ValueError(
            "An assortment group must carry exactly one instance per candidate "
            "product it declares"
        )

    revenues: dict[str, float] = {}
    priors: dict[str, float] = {}
    for instance, product in zip(group, own):
        metadata = instance.optimization_metadata
        revenues[product] = _as_number(_read(metadata, ("revenue",)), "revenue")
        priors[product] = _as_number(
            _read(metadata, ("prior_attraction",)), "prior_attraction"
        )
    return {
        "assets": products,
        "revenues": revenues,
        "prior_attractions": priors,
        "cardinality": cardinality_value,
        "margin_rate": margin_rate,
    }


def assortment_realized_attractions(group: Sequence[Instance]) -> dict[str, float]:
    """Return one decision event's realized attraction weight per product."""

    realized: dict[str, float] = {}
    for instance in group:
        for target in instance.uncertainty_targets.get("sku_targets", []):
            product = str(target["sku_id"])
            if product in realized:
                raise ValueError(f"Duplicate assortment product {product!r}")
            outcome = target.get("realized_demand")
            if outcome is None:
                raise ValueError(f"Realized attraction for {product!r} is missing")
            realized[product] = _as_number(outcome, "realized attraction")
    return realized
