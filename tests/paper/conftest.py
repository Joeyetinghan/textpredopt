"""Make the paper scripts importable and build a small synthetic per_unit.csv."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts" / "paper"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import per_unit as pu  # noqa: E402
from paper_fixtures import synthetic_rows  # noqa: E402

@pytest.fixture()
def per_unit_csv(tmp_path: Path) -> Path:
    path = tmp_path / "per_unit.csv"
    pu.write_rows(synthetic_rows(skip=("GPT-6-Luna-Dec",)), path)
    return path
