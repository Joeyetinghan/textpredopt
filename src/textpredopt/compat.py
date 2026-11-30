"""Compatibility helpers for Python runtimes older than the primary dev env."""

from __future__ import annotations

import sys
from dataclasses import dataclass as _dataclass
from dataclasses import field
from typing import Any


def dataclass(_cls: Any | None = None, /, **kwargs: Any) -> Any:
    """Backport-friendly dataclass wrapper.

    Python 3.9 does not support ``slots=`` on ``dataclasses.dataclass``.
    The benchmark code uses slots opportunistically, so older runtimes
    simply ignore that flag.
    """

    if sys.version_info < (3, 10):
        kwargs.pop("slots", None)
    decorator = _dataclass(**kwargs)
    if _cls is None:
        return decorator
    return decorator(_cls)


__all__ = ["dataclass", "field"]
