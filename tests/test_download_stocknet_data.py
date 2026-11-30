"""Tests for offline, idempotent staging of the StockNet corpus."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
from pytest import MonkeyPatch

FIXTURE_ROOT = Path("tests/fixtures/stocknet")


def _staging_module() -> ModuleType:
    """Load the staging script without requiring scripts to be a package."""

    script_path = Path("scripts/download_stocknet_data.py")
    spec = importlib.util.spec_from_file_location("stocknet_staging", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture_checkout(root: Path) -> Path:
    """Copy the fixtures into a directory shaped like an upstream checkout."""

    checkout = root / "stocknet-dataset"
    for source in FIXTURE_ROOT.rglob("*"):
        if not source.is_file():
            continue
        target = checkout / source.relative_to(FIXTURE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    (checkout / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    (checkout / "StockTable").write_text("Sector\tSymbol\tCompany\n", encoding="utf-8")
    return checkout


def test_the_pin_and_the_license_finding_are_recorded_constants() -> None:
    """The license is verified in the source tree, not left to a reader."""

    staging = _staging_module()
    assert staging.STOCKNET_COMMIT == "330708b5ddc359961078bef469f43f48992fd6e4"
    assert staging.STOCKNET_COMMIT_DATE == "2018-11-02"
    assert "MIT" in staging.STOCKNET_LICENSE
    assert "source terms apply to tweet bodies and price data" in staging.STOCKNET_LICENSE.lower()
    assert "September 12 and 15, 2026" in staging.STOCKNET_LICENSE_SOURCE
    assert "does not bundle the tweet bodies or prices" in staging.STOCKNET_LICENSE_SOURCE
    assert staging.STAGED_SUBTREES == ("price/raw", "tweet/raw")
    # The source paper's own preprocessing is deliberately not staged.
    assert all("preprocessed" not in name for name in staging.STAGED_SUBTREES)


def test_staging_from_a_source_dir_makes_no_network_call(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """--source-dir copies both subtrees and writes a digested manifest."""

    staging = _staging_module()
    checkout = _fixture_checkout(tmp_path / "source")
    output_dir = tmp_path / "staged"

    def refuse_clone(*args: object, **kwargs: object) -> None:
        raise AssertionError("staging must not clone when --source-dir is given")

    monkeypatch.setattr(staging, "clone_pinned_commit", refuse_clone)
    exit_code = staging.main(
        [
            "--source-dir",
            str(checkout),
            "--output-dir",
            str(output_dir),
            "--skip-price-cross-check",
        ]
    )
    assert exit_code == 0
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"] == "stocknet"
    assert manifest["source_kind"] == "existing_checkout"
    assert manifest["price_cross_check"]["status"] == "skipped"
    assert set(manifest["subtrees"]) == {"price/raw", "tweet/raw"}
    assert manifest["subtrees"]["price/raw"]["files"] == 14
    assert (output_dir / "price" / "raw" / "AAPL.csv").is_file()
    assert [entry["path"] for entry in manifest["files"]] == ["LICENSE", "StockTable"]


def test_the_tree_digest_changes_when_a_staged_byte_changes(tmp_path: Path) -> None:
    """The manifest must prove a later run read the same bytes."""

    staging = _staging_module()
    root = tmp_path / "tree"
    (root / "AAPL").mkdir(parents=True)
    (root / "AAPL" / "2014-01-02").write_text("one\n", encoding="utf-8")
    before, files, size = staging.tree_digest(root)
    assert (files, size) == (1, 4)
    (root / "AAPL" / "2014-01-02").write_text("two\n", encoding="utf-8")
    after, _, _ = staging.tree_digest(root)
    assert before != after
    (root / "AAPL" / "2014-01-03").write_text("two\n", encoding="utf-8")
    assert staging.tree_digest(root)[0] != after


def test_staging_twice_is_idempotent(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Re-running rewrites the manifest and nothing else."""

    staging = _staging_module()
    checkout = _fixture_checkout(tmp_path / "source")
    output_dir = tmp_path / "staged"
    arguments = [
        "--source-dir",
        str(checkout),
        "--output-dir",
        str(output_dir),
        "--skip-price-cross-check",
    ]
    monkeypatch.setattr(staging, "clone_pinned_commit", lambda *a, **k: None)
    staging.main(arguments)
    first = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    staging.main(arguments)
    second = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert first["subtrees"] == second["subtrees"]
    assert first["files"] == second["files"]


def test_the_cross_check_is_skipped_rather_than_failing_without_yfinance(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """The optional dependency must never turn staging into an error."""

    staging = _staging_module()
    monkeypatch.setitem(__import__("sys").modules, "yfinance", None)
    result = staging.cross_check_prices(
        FIXTURE_ROOT / "price" / "raw", start="2014-01-01", end="2014-12-31"
    )
    assert result["status"] == "skipped"


def test_pinned_checkout_rejects_modified_cached_bytes(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Validate worktree bytes even when the source reports the pinned HEAD."""
    staging = _staging_module()
    checkout = _fixture_checkout(tmp_path)
    paths = sorted(path.relative_to(checkout).as_posix() for path in checkout.rglob("*") if path.is_file())
    real_git = staging.run_git
    blobs = real_git(["hash-object", "--no-filters", "--", *paths], cwd=checkout).splitlines()
    tree = "".join(f"100644 blob {blob}\t{path}\0" for path, blob in zip(paths, blobs, strict=True))

    def git(args: list[str], *, cwd: Path) -> str:
        assert cwd == checkout
        if args[0] == "hash-object":
            return real_git(args, cwd=cwd)
        return {
            "rev-parse": staging.STOCKNET_COMMIT,
            "show": staging.STOCKNET_COMMIT_DATE,
            "ls-tree": tree,
        }[args[0]]

    monkeypatch.setattr(staging, "run_git", git)
    args = ["--source-dir", str(checkout), "--output-dir", str(checkout), "--skip-price-cross-check"]
    assert staging.main(args) == 0
    (checkout / "price/raw/AAPL.csv").write_bytes(b"modified")
    with pytest.raises(SystemExit, match="price/raw/AAPL.csv: the staged bytes differ"):
        staging.main(args)
