"""Compatibility alias for :mod:`textpredopt.adapters.synthetic_latent`."""

import sys
from textpredopt.adapters import synthetic_latent as _implementation

sys.modules[__name__] = _implementation
