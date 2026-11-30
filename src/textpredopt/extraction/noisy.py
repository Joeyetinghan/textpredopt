"""Compatibility alias for the canonical representation module."""

import sys
from textpredopt.representations import noisy as _implementation

sys.modules[__name__] = _implementation
