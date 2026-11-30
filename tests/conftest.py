"""Test configuration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

#: Hermetic modules that make up the quick contributor suite
#: (``pytest -m quick``): provider determinism, the instance contract, the
#: scaffold, conformance fixtures and the registry schema. None needs a data
#: root, a network or an API key.
QUICK_MODULES = {
    "test_providers.py",
    "test_instance_contract.py",
    "test_scaffold.py",
    "test_schemas.py",
    "test_registry_schema.py",
    "test_conformance.py",
    "test_knapsack_conformance.py",
    "test_mnl_conformance.py",
    "test_portfolio_conformance.py",
}

def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Attach the ``quick`` marker to the hermetic contributor tests."""

    for item in items:
        if Path(str(item.fspath)).name not in QUICK_MODULES:
            continue
        item.add_marker(pytest.mark.quick)
