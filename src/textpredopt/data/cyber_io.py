"""Compatibility alias for :mod:`textpredopt.adapters.nvd_kev_io`."""

import sys
from textpredopt.adapters import nvd_kev_io as _implementation

sys.modules[__name__] = _implementation
