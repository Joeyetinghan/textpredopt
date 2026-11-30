"""The Fuel label root reaches the default-path period as well as the --embargoed-fuel path."""
from __future__ import annotations

from pathlib import Path

import pytest

from textpredopt.pipeline import __main__ as cli
from textpredopt.pipeline.fuel import EmbargoedFuelPeriod, fuel_origin_id


def _args(argv: list[str]):
    return cli._parser().parse_args(argv)


def test_default_fuel_path_receives_label_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    args = _args(["evaluate", "--task", "timemmd", "--seeds", "13", "--label-root", "/labels",
                  "--output", "out.csv"])
    (period,) = cli._periods(args)
    assert isinstance(period, EmbargoedFuelPeriod)
    assert period.label_root == Path("/labels")
    assert period.directory.name == fuel_origin_id(13)


def test_explicit_embargoed_fuel_path_receives_label_root(tmp_path: Path) -> None:
    args = _args(["evaluate", "--task", "timemmd", "--seeds", "13", "--embargoed-fuel", str(tmp_path),
                  "--label-root", "/labels", "--output", "out.csv"])
    (period,) = cli._periods(args)
    assert period.label_root == Path("/labels")
