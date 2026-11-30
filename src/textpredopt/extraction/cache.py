"""Compatibility alias for :mod:`textpredopt.representations.cache`."""

import sys
from textpredopt.representations import cache as _implementation

sys.modules[__name__] = _implementation
