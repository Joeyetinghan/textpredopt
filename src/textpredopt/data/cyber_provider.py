"""Compatibility alias for :mod:`textpredopt.adapters.nvd_kev`."""

import sys
from textpredopt.adapters import nvd_kev as _implementation

sys.modules[__name__] = _implementation
