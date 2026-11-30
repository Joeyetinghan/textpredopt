"""Stage the Time-MMD Energy files this benchmark reads.

Staging copies the three Energy files from a pinned upstream Git commit.

  numerical/Energy/Energy.csv
  textual/Energy/Energy_report.csv
  textual/Energy/Energy_search.csv

The script clones the pinned commit or reads a local checkout passed with
``--source-dir``. If HEAD matches the pin, it checks the source files against
their Git blobs before staging. The manifest records the commit, license
finding, and SHA-256 of every staged file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from textpredopt.harness.config import expand_config_values  # noqa: E402

#: Upstream repository holding the Time-MMD dataset.
TIMEMMD_REPOSITORY_URL = "https://github.com/AdityaLab/Time-MMD"

#: The commit this benchmark pins. Changing it changes the staged bytes, so it
#: must be changed together with the dataset manifest and any frozen results.
TIMEMMD_COMMIT = "00281e2d86058286d5548b15a7670e8eda57ef62"

TIMEMMD_LICENSE = "ODC-By v1.0"
TIMEMMD_LICENSE_SOURCE = (
    "Checks on September 12 and 15, 2026 found the ODC-By v1.0 dataset statement "
    "in the Time-MMD paper, Appendix V, and found no license file at the pinned commit. "
    "ODC-By requires attribution and preserves separate rights in contributed contents. "
    "Search-result text remains subject to its source terms. See docs/DATA_LICENSES.md."
)

#: Files copied out of the upstream tree, as repository-relative paths.
ENERGY_FILES: tuple[str, ...] = (
    "numerical/Energy/Energy.csv",
    "textual/Energy/Energy_report.csv",
    "textual/Energy/Energy_search.csv",
)


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_git(arguments: Sequence[str], *, cwd: Path | None = None) -> str:
    """Run one git command and return its stripped stdout."""

    completed = subprocess.run(
        ["git", *arguments],
        cwd=None if cwd is None else str(cwd),
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def clone_pinned_commit(destination: Path, *, commit: str, url: str) -> Path:
    """Fetch exactly ``commit`` from ``url`` into ``destination``."""

    destination.mkdir(parents=True, exist_ok=True)
    run_git(["init", "--quiet"], cwd=destination)
    run_git(["remote", "add", "origin", url], cwd=destination)
    run_git(["fetch", "--quiet", "--depth", "1", "origin", commit], cwd=destination)
    run_git(["checkout", "--quiet", "FETCH_HEAD"], cwd=destination)
    return destination


def resolved_commit(source_dir: Path, *, expected: str) -> dict[str, Any]:
    """Report the commit a source tree is on and whether it matches the pin."""

    try:
        actual = run_git(["rev-parse", "HEAD"], cwd=source_dir)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "expected_commit": expected, "matches_pin": False}
    return {
        "commit": actual,
        "expected_commit": expected,
        "matches_pin": actual == expected,
    }


def _verify_checkout(source_dir: Path, commit: str) -> None:
    for relative in ENERGY_FILES:
        source = source_dir / relative
        if not source.is_file() or source.is_symlink():
            raise SystemExit(f"{relative}: expected a regular file from the pinned Git tree")
    expected = run_git(["rev-parse", *(f"{commit}:{path}" for path in ENERGY_FILES)], cwd=source_dir).splitlines()
    actual = run_git(["hash-object", "--no-filters", "--", *ENERGY_FILES], cwd=source_dir).splitlines()
    for path, pin, blob in zip(ENERGY_FILES, expected, actual, strict=True):
        if blob != pin:
            raise SystemExit(f"{path}: the staged bytes differ from the pinned Git blob")


def stage_files(
    source_dir: Path, output_dir: Path, *, relative_paths: Sequence[str]
) -> list[dict[str, Any]]:
    """Copy the named files into ``output_dir``, preserving their layout."""

    staged: list[dict[str, Any]] = []
    for relative in relative_paths:
        source = source_dir / relative
        if not source.is_file():
            raise SystemExit(f"Missing expected upstream file: {source}")
        target = output_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        staged.append(
            {
                "path": relative,
                "bytes": target.stat().st_size,
                "sha256": sha256_of(target),
            }
        )
    return staged


def write_manifest(output_dir: Path, payload: dict[str, Any]) -> Path:
    """Write the staging manifest atomically and return its path."""

    path = output_dir / "manifest.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def build_parser() -> argparse.ArgumentParser:
    """Define the source and staging options for Time-MMD."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        default="${TEXTPREDOPT_DATA}/timemmd",
        help=(
            "Directory the Energy files are staged into. ${TEXTPREDOPT_DATA} "
            "defaults to the repository's data/ directory when unset."
        ),
    )
    parser.add_argument(
        "--source-dir",
        default=None,
        help=(
            "Existing Time-MMD checkout to copy from. Without it the script "
            "clones the pinned commit into a temporary directory."
        ),
    )
    parser.add_argument(
        "--commit",
        default=TIMEMMD_COMMIT,
        help="Upstream commit to pin (default: the commit this benchmark froze).",
    )
    parser.add_argument(
        "--repository-url",
        default=TIMEMMD_REPOSITORY_URL,
        help="Upstream repository URL to clone when --source-dir is absent.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Stage the selected checkout and write the data provenance manifest."""
    args = build_parser().parse_args(argv)
    output_dir = Path(str(expand_config_values(args.output_dir))).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    temporary: tempfile.TemporaryDirectory[str] | None = None
    if args.source_dir:
        source_dir = Path(args.source_dir).expanduser()
        if not source_dir.is_dir():
            raise SystemExit(f"--source-dir is not a directory: {source_dir}")
        source_kind = "existing_checkout"
    else:
        temporary = tempfile.TemporaryDirectory(prefix="timemmd-")
        source_dir = clone_pinned_commit(
            Path(temporary.name) / "Time-MMD",
            commit=str(args.commit),
            url=str(args.repository_url),
        )
        source_kind = "fresh_clone"
    try:
        commit_info = resolved_commit(source_dir, expected=str(args.commit))
        if commit_info["matches_pin"]:
            _verify_checkout(source_dir, str(args.commit))
        else:
            print(
                "WARNING: source tree is at commit "
                f"{commit_info['commit']}, not the pinned {args.commit}",
                file=sys.stderr,
            )
        staged = stage_files(source_dir, output_dir, relative_paths=ENERGY_FILES)
    finally:
        if temporary is not None:
            temporary.cleanup()

    manifest = {
        "dataset": "timemmd_energy",
        "repository_url": str(args.repository_url),
        "source_kind": source_kind,
        "staged_at_utc": datetime.now(timezone.utc).isoformat(),
        "license": TIMEMMD_LICENSE,
        "license_source": TIMEMMD_LICENSE_SOURCE,
        "files": staged,
        **commit_info,
    }
    manifest_path = write_manifest(output_dir, manifest)
    print(f"Staged {len(staged)} Time-MMD Energy files into {output_dir}")
    for entry in staged:
        print(f"  {entry['path']}  {entry['bytes']} bytes  sha256:{entry['sha256'][:16]}")
    print(f"Manifest: {manifest_path}")
    print(f"License: {TIMEMMD_LICENSE} ({TIMEMMD_LICENSE_SOURCE})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
