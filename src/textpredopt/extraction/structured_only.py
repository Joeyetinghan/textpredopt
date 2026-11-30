"""Compatibility alias for the canonical representation module."""

import sys
from textpredopt.representations import structured_only as _implementation

sys.modules[__name__] = _implementation
