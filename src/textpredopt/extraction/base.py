"""Compatibility alias for :mod:`textpredopt.representations.base`."""

import sys
from textpredopt.representations import base as _implementation

sys.modules[__name__] = _implementation
