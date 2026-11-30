"""Compatibility alias for :mod:`textpredopt.adapters.base`."""

import sys
from textpredopt.adapters import base as _implementation

sys.modules[__name__] = _implementation
