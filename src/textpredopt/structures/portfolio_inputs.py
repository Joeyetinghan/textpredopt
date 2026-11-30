"""One canonical portfolio parameter set for the runner and the gate.

A StockNet portfolio day is materialized as one instance per asset, and each
instance carries the day's inputs twice over: a ``covariance_row`` and a
``previous_weight`` scalar of its own, and the whole day's ``covariance``
matrix and ``previous_weights`` map repeated on every row. Two representations
of one thing can disagree, and until this module existed they were read by
different code. The decision runner preferred the matrix and the map; the
conformance evaluator rebuilt the matrix from the rows and used the scalars.
Nothing compared them, so a corrupted matrix moved the runner's result and left
the evaluator's untouched, and the gate would have certified the difference.

Both callers now build their parameters here. Every representation that is
present is read, and any disagreement beyond
:data:`PORTFOLIO_REPRESENTATION_TOLERANCE` raises rather than resolving
silently in one direction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from textpredopt.harness.schemas import Instance

PORTFOLIO_REPRESENTATION_TOLERANCE = 1e-12
"""Largest absolute difference two representations of one input may show."""

COVARIANCE_SYMMETRY_TOLERANCE = 1e-10
"""Largest asymmetry a reconstructed covariance matrix may show."""

SHARED_SCALAR_FIELDS = ("risk_aversion", "position_limit", "turnover_cost")
"""Parameters that are properties of the decision event, not of one asset."""


class PortfolioInputMismatch(ValueError):
    """Raised when two stored representations of one portfolio input disagree."""


def portfolio_asset(instance: Instance) -> str:
    """Return the single asset one portfolio instance represents."""

    targets = instance.uncertainty_targets.get("sku_targets", [])
    if len(targets) != 1 or "sku_id" not in targets[0]:
        raise ValueError("Each portfolio instance must carry exactly one asset target")
    return str(targets[0]["sku_id"])


def _as_asset_list(value: Any) -> list[str] | None:
    """Return a declared asset sequence as a list of identifiers."""

    if value is None:
        return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value, (list, tuple)
    ):
        raise ValueError("Portfolio assets must be a non-empty sequence of identifiers")
    return [str(asset) for asset in value]


def _require_agreement(name: str, left: np.ndarray, right: np.ndarray) -> None:
    """Raise when two representations of the same input differ."""

    if left.shape != right.shape:
        raise PortfolioInputMismatch(
            f"Portfolio {name} representations have shapes {left.shape} and "
            f"{right.shape}"
        )
    delta = float(np.max(np.abs(left - right))) if left.size else 0.0
    if delta > PORTFOLIO_REPRESENTATION_TOLERANCE:
        raise PortfolioInputMismatch(
            f"Portfolio {name} representations disagree by {delta:.3e}, above "
            f"the {PORTFOLIO_REPRESENTATION_TOLERANCE:.0e} tolerance"
        )


def _resolve_assets(
    group: Sequence[Instance],
    metadata: Sequence[Mapping[str, Any]],
    optimizer_config: Mapping[str, Any],
) -> list[str]:
    """Return the asset order the day's matrix and weights are indexed by."""

    own_assets = [portfolio_asset(instance) for instance in group]
    if len(own_assets) != len(set(own_assets)):
        raise ValueError("Duplicate asset in portfolio group")
    declared = [_as_asset_list(item.get("covariance_assets")) for item in metadata]
    present = [order for order in declared if order is not None]
    if present and any(order != present[0] for order in present):
        raise PortfolioInputMismatch(
            "Portfolio covariance asset order differs within a decision event"
        )
    assets = _as_asset_list(optimizer_config.get("assets"))
    if assets is None:
        assets = present[0] if present else sorted(own_assets)
    if not assets or len(assets) != len(set(assets)):
        raise ValueError("Portfolio assets must be non-empty and unique")
    if set(assets) != set(own_assets):
        raise ValueError(
            "Portfolio group assets must match the assets represented by its "
            "instances"
        )
    return assets


def _covariance_from_rows(
    group: Sequence[Instance],
    metadata: Sequence[Mapping[str, Any]],
    assets: Sequence[str],
) -> np.ndarray | None:
    """Rebuild the day's covariance from one stored row per asset."""

    rows: dict[str, list[float]] = {}
    for instance, item in zip(group, metadata):
        row = item.get("covariance_row")
        if row is None:
            continue
        own_asset = portfolio_asset(instance)
        if own_asset in rows:
            raise ValueError(
                f"Duplicate covariance row for portfolio asset: {own_asset}"
            )
        values = [float(value) for value in row]
        order = _as_asset_list(item.get("covariance_assets")) or list(assets)
        if len(values) != len(order) or set(order) != set(assets):
            raise ValueError(
                "Portfolio covariance rows must align with covariance_assets"
            )
        index = {asset: position for position, asset in enumerate(order)}
        rows[own_asset] = [values[index[asset]] for asset in assets]
    if not rows:
        return None
    if set(rows) != set(assets):
        raise ValueError(
            "Portfolio covariance must be supplied as a full matrix or one row "
            "per asset"
        )
    return np.asarray([rows[asset] for asset in assets], dtype=float)


def _covariance_matrices(
    metadata: Sequence[Mapping[str, Any]],
    optimizer_config: Mapping[str, Any],
    assets: Sequence[str],
) -> list[tuple[str, np.ndarray]]:
    """Return every stored full covariance matrix, named by where it came from."""

    found: list[tuple[str, np.ndarray]] = []
    configured = optimizer_config.get("covariance")
    if configured is not None:
        found.append(("optimizer_config.covariance", np.asarray(configured, float)))
    for field in ("covariance", "covariance_matrix"):
        for position, item in enumerate(metadata):
            stored = item.get(field)
            if stored is None:
                continue
            found.append((f"metadata[{position}].{field}", np.asarray(stored, float)))
    size = len(assets)
    for name, matrix in found:
        if matrix.shape != (size, size):
            raise ValueError(
                f"Portfolio {name} is {matrix.shape}, not ({size}, {size})"
            )
    return found


def _previous_weight_maps(
    group: Sequence[Instance],
    metadata: Sequence[Mapping[str, Any]],
    optimizer_config: Mapping[str, Any],
    assets: Sequence[str],
) -> list[tuple[str, np.ndarray]]:
    """Return every stored previous-weight representation as a vector."""

    found: list[tuple[str, np.ndarray]] = []

    def add(name: str, mapping: Mapping[str, Any]) -> None:
        missing = [asset for asset in assets if asset not in mapping]
        if missing:
            raise ValueError(
                f"Portfolio {name} is missing weights for {sorted(missing)}"
            )
        found.append(
            (name, np.asarray([float(mapping[asset]) for asset in assets], float))
        )

    configured = optimizer_config.get("previous_weights")
    if isinstance(configured, Mapping):
        add("optimizer_config.previous_weights", configured)
    for position, item in enumerate(metadata):
        stored = item.get("previous_weights")
        if isinstance(stored, Mapping):
            add(f"metadata[{position}].previous_weights", stored)
    scalars: dict[str, float] = {}
    for instance, item in zip(group, metadata):
        if "previous_weight" in item:
            scalars[portfolio_asset(instance)] = float(item["previous_weight"])
    if len(scalars) == len(assets):
        add("metadata.previous_weight", scalars)
    return found


def _shared_scalar(
    metadata: Sequence[Mapping[str, Any]],
    optimizer_config: Mapping[str, Any],
    name: str,
    *aliases: str,
) -> float:
    """Return one event-level scalar after checking every copy of it agrees."""

    values: list[tuple[str, float]] = []
    for key in (name, *aliases):
        if key in optimizer_config:
            values.append((f"optimizer_config.{key}", float(optimizer_config[key])))
            break
    for position, item in enumerate(metadata):
        for key in (name, *aliases):
            if key in item:
                values.append((f"metadata[{position}].{key}", float(item[key])))
                break
    if not values:
        raise ValueError(f"Portfolio decision event is missing {name!r}")
    reference_name, reference = values[0]
    for other_name, other in values[1:]:
        if abs(other - reference) > PORTFOLIO_REPRESENTATION_TOLERANCE:
            raise PortfolioInputMismatch(
                f"Portfolio {name} disagrees between {reference_name} "
                f"({reference!r}) and {other_name} ({other!r})"
            )
    return reference


def portfolio_group_parameters(
    group: Sequence[Instance],
    optimizer_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble one decision event's portfolio parameters from its instances.

    Every stored representation of the covariance, of the previous weights and
    of the event-level scalars is read and compared. A disagreement raises
    :class:`PortfolioInputMismatch`, so the decision runner and the conformance
    evaluator cannot silently consume different inputs for the same day.
    """

    if not group:
        raise ValueError("Cannot solve an empty portfolio group")
    config: Mapping[str, Any] = optimizer_config or {}
    metadata = [instance.optimization_metadata for instance in group]
    assets = _resolve_assets(group, metadata, config)

    matrices = _covariance_matrices(metadata, config, assets)
    from_rows = _covariance_from_rows(group, metadata, assets)
    if from_rows is not None:
        matrices.append(("metadata.covariance_row", from_rows))
    if not matrices:
        raise ValueError(
            "Portfolio covariance must be supplied as a full matrix or one row "
            "per asset"
        )
    covariance = matrices[0][1]
    for name, matrix in matrices[1:]:
        _require_agreement(f"covariance ({matrices[0][0]} vs {name})", covariance, matrix)
    if not np.allclose(
        covariance, covariance.T, atol=COVARIANCE_SYMMETRY_TOLERANCE, rtol=0.0
    ):
        raise ValueError("Portfolio covariance is not symmetric")

    weights = _previous_weight_maps(group, metadata, config, assets)
    if weights:
        previous = weights[0][1]
        for name, vector in weights[1:]:
            _require_agreement(
                f"previous_weights ({weights[0][0]} vs {name})", previous, vector
            )
        previous_weights = {
            asset: float(value) for asset, value in zip(assets, previous)
        }
    else:
        previous_weights = {asset: 1.0 / len(assets) for asset in assets}

    parameters: dict[str, Any] = {
        "assets": list(assets),
        "covariance": covariance,
        "previous_weights": previous_weights,
        "position_limit": _shared_scalar(metadata, config, "position_limit", "u"),
        "risk_aversion": _shared_scalar(metadata, config, "risk_aversion", "lambda"),
        "turnover_cost": _shared_scalar(metadata, config, "turnover_cost", "kappa"),
    }
    if "solver" in config:
        parameters["solver"] = config["solver"]
    return parameters


def portfolio_realized_returns(group: Sequence[Instance]) -> dict[str, float]:
    """Return one decision event's realized return per asset."""

    realized: dict[str, float] = {}
    for instance in group:
        for target in instance.uncertainty_targets.get("sku_targets", []):
            asset = str(target["sku_id"])
            if asset in realized:
                raise ValueError(f"Duplicate portfolio asset {asset!r}")
            outcome = target.get("realized_demand", target.get("realized_return"))
            if outcome is None:
                raise ValueError(f"Realized return for {asset!r} is missing")
            realized[asset] = float(outcome)
    return realized
