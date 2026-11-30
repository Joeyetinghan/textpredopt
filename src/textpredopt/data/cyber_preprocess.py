"""Compatibility alias for :mod:`textpredopt.adapters.nvd_kev_preprocess`."""

import sys
from textpredopt.adapters import nvd_kev_preprocess as _implementation

sys.modules[__name__] = _implementation
