"""Tests for offline, idempotent staging of the Time-MMD Energy files."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
from pytest import MonkeyPatch

FIXTURE_ROOT = Path("tests/fixtures/timemmd")


def _staging_module() -> ModuleType:
    """Load the staging script without requiring scripts to be a package."""

    script_path = Path("scripts/download_timemmd_data.py")
    spec = importlib.util.spec_from_file_location("timemmd_staging", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture_checkout(root: Path) -> Path:
    """Copy the fixtures into a directory shaped like an upstream checkout."""

    checkout = root / "Time-MMD"
    for relative in _staging_module().ENERGY_FILES:
        target = checkout / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((FIXTURE_ROOT / relative).read_bytes())
    return checkout


def test_pinned_commit_and_license_are_recorded_constants() -> None:
    """The license finding is verified in the source, not left to a reader."""

    staging = _staging_module()
    assert staging.TIMEMMD_COMMIT == "00281e2d86058286d5548b15a7670e8eda57ef62"
    assert staging.TIMEMMD_LICENSE == "ODC-By v1.0"
    assert "Appendix V" in staging.TIMEMMD_LICENSE_SOURCE
    assert staging.ENERGY_FILES == (
        "numerical/Energy/Energy.csv",
        "textual/Energy/Energy_report.csv",
        "textual/Energy/Energy_search.csv",
    )


def test_staging_from_a_source_dir_makes_no_network_call(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """--source-dir copies the Energy files and writes a hashed manifest."""

    staging = _staging_module()
    checkout = _fixture_checkout(tmp_path / "source")
    output_dir = tmp_path / "staged"

    def no_clone(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("--source-dir must not clone")

    monkeypatch.setattr(staging, "clone_pinned_commit", no_clone)
    assert (
        staging.main(
            ["--source-dir", str(checkout), "--output-dir", str(output_dir)]
        )
        == 0
    )

    for relative in staging.ENERGY_FILES:
        assert (output_dir / relative).is_file()
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["license"] == "ODC-By v1.0"
    assert manifest["expected_commit"] == staging.TIMEMMD_COMMIT
    assert manifest["source_kind"] == "existing_checkout"
    assert [entry["path"] for entry in manifest["files"]] == list(staging.ENERGY_FILES)
    for entry in manifest["files"]:
        assert len(entry["sha256"]) == 64
        assert entry["bytes"] > 0


def test_staging_is_idempotent_and_stable_across_runs(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """A second run restages the same bytes and reports the same hashes."""

    staging = _staging_module()
    checkout = _fixture_checkout(tmp_path / "source")
    output_dir = tmp_path / "staged"
    monkeypatch.setattr(
        staging, "clone_pinned_commit", lambda *_a, **_k: pytest.fail("no clone")
    )
    arguments = ["--source-dir", str(checkout), "--output-dir", str(output_dir)]

    assert staging.main(arguments) == 0
    first = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert staging.main(arguments) == 0
    second = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))

    assert first["files"] == second["files"]


def test_staging_tolerates_a_source_that_is_already_the_output(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Staging in place is a no-op copy, not a same-file error."""

    staging = _staging_module()
    checkout = _fixture_checkout(tmp_path / "source")
    monkeypatch.setattr(
        staging, "clone_pinned_commit", lambda *_a, **_k: pytest.fail("no clone")
    )

    assert (
        staging.main(["--source-dir", str(checkout), "--output-dir", str(checkout)])
        == 0
    )
    manifest = json.loads((checkout / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 3


def test_missing_upstream_file_is_a_clear_failure(tmp_path: Path) -> None:
    staging = _staging_module()
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(SystemExit, match="Missing expected upstream file"):
        staging.main(["--source-dir", str(empty), "--output-dir", str(tmp_path / "out")])


def test_pinned_checkout_rejects_modified_cached_bytes(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """The pinned commit identifies the expected bytes even for staging in place."""
    staging = _staging_module()
    checkout = _fixture_checkout(tmp_path)
    real_git = staging.run_git
    blobs = real_git(["hash-object", "--no-filters", "--", *staging.ENERGY_FILES], cwd=checkout)

    def git(args: list[str], *, cwd: Path) -> str:
        if args == ["rev-parse", "HEAD"]:
            return staging.TIMEMMD_COMMIT
        if args[0] == "show":
            return "2024-12-01"
        if args[0] == "rev-parse":
            return blobs
        return real_git(args, cwd=cwd)

    monkeypatch.setattr(staging, "run_git", git)
    args = ["--source-dir", str(checkout), "--output-dir", str(checkout)]
    assert staging.main(args) == 0
    (checkout / staging.ENERGY_FILES[0]).write_bytes(b"modified")
    with pytest.raises(SystemExit, match="the staged bytes differ from the pinned Git blob"):
        staging.main(args)
