"""Stage the StockNet tweets-and-prices corpus this benchmark reads.

StockNet is distributed as a git repository, so staging means pinning one
upstream commit and copying two subtrees out of it:

  price/raw/<TICKER>.csv          daily Yahoo Finance OHLCV bars
  tweet/raw/<TICKER>/<date>       JSON-lines tweets mentioning the cashtag

``tweet/preprocessed`` and ``price/preprocessed`` are deliberately not staged:
they are the source paper's own tokenization and normalization, and this
benchmark's subject is what a representation extracts from raw text.

The script clones the pinned commit or reads a checkout passed with
``--source-dir``. If HEAD matches the pin, it checks the source files against
their Git blobs before staging. The manifest records the commit, subtree
digests, source rights, and the optional ``yfinance`` price cross-check.
With ``--source-dir`` and ``--skip-price-cross-check``, staging runs offline.
"""

from __future__ import annotations

import argparse
import csv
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

#: Upstream repository holding the StockNet dataset.
STOCKNET_REPOSITORY_URL = "https://github.com/yumoxu/stocknet-dataset"

#: The commit this benchmark pins. Changing it changes the staged bytes, so it
#: must be changed together with the dataset manifest and any frozen results.
STOCKNET_COMMIT = "330708b5ddc359961078bef469f43f48992fd6e4"

#: Author date of :data:`STOCKNET_COMMIT`, recorded so a stale mirror is visible.
STOCKNET_COMMIT_DATE = "2018-11-02"

STOCKNET_LICENSE = "MIT for the repository. Source terms apply to tweet bodies and price data."
STOCKNET_LICENSE_SOURCE = (
    "Checks on September 12 and 15, 2026 found an MIT license in the pinned repository. "
    "Tweet bodies and price data remain subject to their applicable source terms. "
    "TextPredOpt distributes a staging script and does not bundle the tweet bodies or prices. "
    "See docs/DATA_LICENSES.md."
)

#: Paper the corpus was released with.
STOCKNET_CITATION = (
    "Yumo Xu and Shay B. Cohen, Stock Movement Prediction from Tweets and "
    "Historical Prices, ACL 2018 (Volume 1: Long Papers), ACL Anthology P18-1183."
)

#: Subtrees copied out of the upstream checkout, as repository-relative paths.
STAGED_SUBTREES: tuple[str, ...] = ("price/raw", "tweet/raw")

#: Single files copied alongside them. ``StockTable`` is the source's own sector
#: assignment, which ``src/textpredopt/adapters/stocknet_preprocess.py`` transcribes.
STAGED_FILES: tuple[str, ...] = ("LICENSE", "README.md", "StockTable")

#: Window the cross-check compares, matching the corpus coverage.
CROSS_CHECK_START = "2014-01-01"
CROSS_CHECK_END = "2016-01-02"


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_digest(root: Path) -> tuple[str, int, int]:
    """Return a digest over a staged tree, plus its file and byte counts.

    The digest folds every file's repository-relative POSIX path and content
    digest in sorted order, so it changes if a file is added, removed, renamed
    or edited, and does not change with filesystem timestamps or ordering.
    """

    digest = hashlib.sha256()
    files = 0
    total_bytes = 0
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_of(path).encode("ascii"))
        digest.update(b"\n")
        files += 1
        total_bytes += path.stat().st_size
    return digest.hexdigest(), files, total_bytes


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
        authored = run_git(["show", "-s", "--format=%cI", "HEAD"], cwd=source_dir)
    except (OSError, subprocess.CalledProcessError):
        return {
            "commit": None,
            "commit_date": None,
            "expected_commit": expected,
            "matches_pin": False,
        }
    return {
        "commit": actual,
        "commit_date": authored,
        "expected_commit": expected,
        "matches_pin": actual == expected,
    }


def _verify_checkout(source_dir: Path, commit: str) -> None:
    paths = sorted(
        path.relative_to(source_dir).as_posix()
        for subtree in STAGED_SUBTREES
        for path in (source_dir / subtree).rglob("*")
        if path.is_file() or path.is_symlink()
    )
    paths.extend(name for name in STAGED_FILES if (source_dir / name).exists())
    tree = run_git(["ls-tree", "-rz", commit, "--", *STAGED_SUBTREES, *STAGED_FILES], cwd=source_dir)
    pins = {}
    for entry in filter(None, tree.split("\0")):
        header, path = entry.split("\t", 1)
        mode, kind, pin = header.split()
        if kind == "blob" and mode in {"100644", "100755"}:
            pins[path] = pin
    if set(paths) != pins.keys() or any((source_dir / path).is_symlink() for path in paths):
        raise SystemExit("StockNet source files differ from the pinned Git tree")
    # Keep argv bounded for the full corpus and use an invocation supported across Git versions.
    batch_size = 256
    for start in range(0, len(paths), batch_size):
        batch = paths[start:start + batch_size]
        hashes = run_git(["hash-object", "--no-filters", "--", *batch], cwd=source_dir).splitlines()
        for path, actual in zip(batch, hashes, strict=True):
            if actual != pins[path]:
                raise SystemExit(f"{path}: the staged bytes differ from the pinned Git blob")


def stage_tree(source_dir: Path, output_dir: Path, relative: str) -> None:
    """Copy one upstream subtree into the staging root, preserving its layout."""

    source = source_dir / relative
    if not source.is_dir():
        raise SystemExit(f"Missing expected upstream directory: {source}")
    target = output_dir / relative
    if source.resolve() == target.resolve():
        return
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)


def stage_file(source_dir: Path, output_dir: Path, relative: str) -> dict[str, Any] | None:
    """Copy one upstream file and describe it, or return ``None`` when absent."""

    source = source_dir / relative
    if not source.is_file():
        return None
    target = output_dir / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != target.resolve():
        shutil.copy2(source, target)
    return {
        "path": relative,
        "bytes": target.stat().st_size,
        "sha256": sha256_of(target),
    }


def read_staged_prices(
    price_dir: Path, *, start: str, end: str
) -> dict[str, dict[str, float]]:
    """Return ``{ticker: {date: adjusted_close}}`` inside a window.

    Only the adjusted close is read, because it is the series this cell labels
    with and the only one the cross-check compares.
    """

    staged: dict[str, dict[str, float]] = {}
    for path in sorted(price_dir.glob("*.csv")):
        rows: dict[str, float] = {}
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                day = str(row.get("Date", ""))[:10]
                if not start <= day <= end:
                    continue
                try:
                    rows[day] = float(row["Adj Close"])
                except (KeyError, TypeError, ValueError):
                    continue
        if rows:
            staged[path.stem] = rows
    return staged


def cross_check_prices(price_dir: Path, *, start: str, end: str) -> dict[str, Any]:
    """Compare the staged prices with an independent yfinance download.

    Price *levels* are not comparable across snapshots and this is not a
    subtlety worth glossing over: Yahoo back-adjusts both its ``Close`` and its
    ``Adj Close`` columns for every split and dividend that happens after a
    download, so a 2018 snapshot and a download taken today disagree by a
    constant factor per ticker. GOOG is the extreme case in this corpus -- its
    2022 20-for-1 split makes today's history exactly one twentieth of the
    staged one -- and reading that as a data error would be wrong.

    Two scale-invariant quantities are compared instead.

    ``adjusted_return`` is the day-over-day ratio of adjusted closes, which is
    the quantity this cell labels with, and it is invariant to any constant
    rescaling of either series.

    ``normalized_path`` is each ticker's adjusted close divided by its own
    first value in the window, compared relatively. It catches a disagreement
    that accumulates over the window, which a per-day return difference can
    hide.

    The staged StockNet prices remain the label source, for fidelity with the
    stock-movement literature that reports on them; this check records how far
    they sit from an independent vendor and corrects nothing.
    """

    try:
        import yfinance  # noqa: PLC0415 - optional, dev-time only dependency
    except ImportError as exc:
        return {"status": "skipped", "reason": f"yfinance is not installed ({exc})"}
    staged = read_staged_prices(price_dir, start=start, end=end)
    if not staged:
        return {"status": "skipped", "reason": "No staged price rows in the window"}
    worst_path = {"value": 0.0, "ticker": None, "date": None}
    worst_return = {"value": 0.0, "ticker": None, "date": None}
    compared_rows = 0
    compared_tickers = 0
    unavailable: list[str] = []
    for ticker, rows in staged.items():
        try:
            frame = yfinance.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=False,
                progress=False,
                threads=False,
            )
        except Exception as exc:  # noqa: BLE001 - any vendor error is a skip, not a stop
            unavailable.append(f"{ticker}: {type(exc).__name__}")
            continue
        if frame is None or len(frame) == 0:
            unavailable.append(f"{ticker}: no rows returned")
            continue
        vendor: dict[str, float] = {}
        for stamp, row in frame.iterrows():
            adjusted = row["Adj Close"]
            vendor[str(stamp)[:10]] = float(
                getattr(adjusted, "item", lambda: adjusted)()
            )
        shared = sorted(set(rows) & set(vendor))
        if len(shared) < 2:
            unavailable.append(f"{ticker}: fewer than two overlapping dates")
            continue
        base_staged = rows[shared[0]]
        base_vendor = vendor[shared[0]]
        if base_staged <= 0.0 or base_vendor <= 0.0:
            unavailable.append(f"{ticker}: non-positive base price")
            continue
        compared_tickers += 1
        for index, day in enumerate(shared):
            compared_rows += 1
            staged_ratio = rows[day] / base_staged
            vendor_ratio = vendor[day] / base_vendor
            if vendor_ratio > 0.0:
                relative = abs(staged_ratio - vendor_ratio) / vendor_ratio
                if relative > worst_path["value"]:
                    worst_path = {"value": relative, "ticker": ticker, "date": day}
            if index == 0:
                continue
            previous = shared[index - 1]
            staged_previous = rows[previous]
            vendor_previous = vendor[previous]
            if staged_previous <= 0.0 or vendor_previous <= 0.0:
                continue
            difference = abs(
                rows[day] / staged_previous - vendor[day] / vendor_previous
            )
            if difference > worst_return["value"]:
                worst_return = {"value": difference, "ticker": ticker, "date": day}
    return {
        "status": "compared",
        "vendor": "yfinance",
        "vendor_version": getattr(yfinance, "__version__", "unknown"),
        "window": {"start": start, "end": end},
        "tickers_compared": compared_tickers,
        "rows_compared": compared_rows,
        "max_absolute_relative_normalized_path_discrepancy": worst_path,
        "max_absolute_adjusted_return_discrepancy": worst_return,
        "unavailable_tickers": sorted(unavailable),
        "note": (
            "Adjusted-close levels are rescaled by every split and dividend "
            "after a snapshot, so only scale-invariant quantities are "
            "compared: each ticker's adjusted close normalized by its own "
            "first value in the window, and the day-over-day adjusted return "
            "the cell labels with. StockNet's prices stay the label source; "
            "the discrepancy is recorded, not corrected."
        ),
    }


def write_manifest(output_dir: Path, payload: dict[str, Any]) -> Path:
    """Write the staging manifest atomically and return its path."""

    path = output_dir / "manifest.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def build_parser() -> argparse.ArgumentParser:
    """Define the source and staging options for StockNet."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        default="${TEXTPREDOPT_DATA}/stocknet",
        help=(
            "Directory the StockNet files are staged into. ${TEXTPREDOPT_DATA} "
            "defaults to the repository's data/ directory when unset."
        ),
    )
    parser.add_argument(
        "--source-dir",
        default=None,
        help=(
            "Existing stocknet-dataset checkout to copy from. Without it the "
            "script clones the pinned commit into a temporary directory."
        ),
    )
    parser.add_argument(
        "--commit",
        default=STOCKNET_COMMIT,
        help="Upstream commit to pin (default: the commit this benchmark froze).",
    )
    parser.add_argument(
        "--repository-url",
        default=STOCKNET_REPOSITORY_URL,
        help="Upstream repository URL to clone when --source-dir is absent.",
    )
    parser.add_argument(
        "--skip-price-cross-check",
        action="store_true",
        help=(
            "Skip the yfinance comparison. The check needs network access and "
            "the optional yfinance package; skipping records that in the manifest."
        ),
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
        temporary = tempfile.TemporaryDirectory(prefix="stocknet-")
        source_dir = clone_pinned_commit(
            Path(temporary.name) / "stocknet-dataset",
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
        for subtree in STAGED_SUBTREES:
            stage_tree(source_dir, output_dir, subtree)
        staged_files = [
            entry
            for entry in (
                stage_file(source_dir, output_dir, name) for name in STAGED_FILES
            )
            if entry is not None
        ]
    finally:
        if temporary is not None:
            temporary.cleanup()

    subtree_digests = {}
    for subtree in STAGED_SUBTREES:
        digest, files, total_bytes = tree_digest(output_dir / subtree)
        subtree_digests[subtree] = {
            "sha256": digest,
            "files": files,
            "bytes": total_bytes,
        }
    cross_check = (
        {"status": "skipped", "reason": "--skip-price-cross-check was given"}
        if args.skip_price_cross_check
        else cross_check_prices(
            output_dir / "price" / "raw",
            start=CROSS_CHECK_START,
            end=CROSS_CHECK_END,
        )
    )

    manifest = {
        "dataset": "stocknet",
        "repository_url": str(args.repository_url),
        "source_kind": source_kind,
        "staged_at_utc": datetime.now(timezone.utc).isoformat(),
        "expected_commit_date": STOCKNET_COMMIT_DATE,
        "license": STOCKNET_LICENSE,
        "license_source": STOCKNET_LICENSE_SOURCE,
        "citation": STOCKNET_CITATION,
        "subtrees": subtree_digests,
        "files": staged_files,
        "price_cross_check": cross_check,
        **commit_info,
    }
    manifest_path = write_manifest(output_dir, manifest)
    print(f"Staged StockNet into {output_dir}")
    for subtree, entry in subtree_digests.items():
        print(
            f"  {subtree}  {entry['files']} files  {entry['bytes']} bytes  "
            f"sha256:{entry['sha256'][:16]}"
        )
    print(f"Manifest: {manifest_path}")
    print(f"License: {STOCKNET_LICENSE}")
    if cross_check.get("status") == "compared":
        path = cross_check["max_absolute_relative_normalized_path_discrepancy"]
        returns = cross_check["max_absolute_adjusted_return_discrepancy"]
        print(
            "Price cross-check against yfinance "
            f"{cross_check['vendor_version']}: {cross_check['rows_compared']} rows, "
            f"max |relative normalized path| {path['value']:.3e} "
            f"({path['ticker']} {path['date']}), "
            f"max |adjusted return| {returns['value']:.3e} "
            f"({returns['ticker']} {returns['date']})"
        )
    else:
        print(f"Price cross-check: {cross_check.get('reason')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
