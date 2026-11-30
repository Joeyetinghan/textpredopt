"""Strict JSON and finite-value helpers shared by model and cache boundaries.

Python's :mod:`json` module accepts ``NaN`` and infinities by default even
though they are outside the JSON specification.  Model responses and cache
entries cross several transport boundaries in this project, so the rejection
and recursive finite-value check live here rather than in one provider
adapter.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any


class NonFiniteJSONError(ValueError):
    """Raised when a JSON constant or structured number is non-finite."""

    def __init__(self, value: Any, *, path: str = "$") -> None:
        self.value = value
        self.path = path
        super().__init__(f"non-finite JSON number at {path}: {value!r}")


def _reject_json_constant(value: str) -> None:
    raise NonFiniteJSONError(value)


def strict_json_loads(text: str) -> Any:
    """Decode JSON while rejecting the non-standard constants NaN/Infinity."""

    return json.loads(text, parse_constant=_reject_json_constant)


def ensure_finite_json(value: Any, *, path: str = "$") -> Any:
    """Validate recursively that all structured numeric values are finite.

    The original object is returned so callers can use this as a boundary
    assertion without changing integer/float types or mapping implementations.
    ``bool`` is handled before ``int`` because it is a JSON scalar, not a
    numeric feature value.
    """

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        try:
            finite = math.isfinite(float(value))
        except (OverflowError, TypeError, ValueError):
            finite = False
        if not finite:
            raise NonFiniteJSONError(value, path=path)
        return value
    if isinstance(value, Mapping):
        for key, nested in value.items():
            ensure_finite_json(nested, path=f"{path}.{key}")
        return value
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, nested in enumerate(value):
            ensure_finite_json(nested, path=f"{path}[{index}]")
        return value
    # Objects such as provider SDK response wrappers are parsed before they
    # reach this helper.  Leave opaque values to the provider/parser boundary.
    return value

