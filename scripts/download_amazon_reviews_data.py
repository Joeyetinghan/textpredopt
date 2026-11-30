"""Stage one Amazon Reviews 2023 category for the assortment cells.

The corpus is published as two gzipped JSON-lines files per category -- one
review per line and one item-metadata record per line -- served over plain
HTTPS with no credentials and no API. Staging therefore means downloading two
URLs and recording exactly what came back:

  raw/<Category>.jsonl.gz
  raw/meta_<Category>.jsonl.gz

``PINNED_DIGESTS`` records the paper's digests for Appliances. Staging checks
these digests on new transfers and on reuse.

Downloads resume: a partial file is kept as ``<name>.part`` and continued with a
byte-range request, so an interrupted 270 MB transfer does not start over.
A second run verifies completed pinned files and rewrites the manifest with
the current timestamp and cache status.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from textpredopt.harness.config import expand_config_values  # noqa: E402

#: Root the McAuley Lab serves the 2023 corpus from.
AMAZON_REVIEWS_BASE_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023"
)

#: Landing page, which is where the category table and the citation live.
AMAZON_REVIEWS_HOME_URL = "https://amazon-reviews-2023.github.io/"

#: The category this benchmark pins. Changing it changes every staged byte, so
#: it must be changed together with the dataset configs and any frozen results.
PINNED_CATEGORY = "Appliances"

#: URL suffixes for the two files a category is published as.
REVIEW_PATH_TEMPLATE = "raw/review_categories/{category}.jsonl.gz"
META_PATH_TEMPLATE = "raw/meta_categories/meta_{category}.jsonl.gz"

#: SHA-256 digests of the pinned category as staged for the recorded results.
#: Upstream publishes no checksums; these were computed from the downloaded
#: bytes and exist so that a later download can be compared with them.
PINNED_DIGESTS: dict[str, str] = {
    "Appliances.jsonl.gz": (
        "150f209befceaa6f837abc997065b2d251034bbbda19bebc4ad56dac779730c2"
    ),
    "meta_Appliances.jsonl.gz": (
        "5a94cffb9ec3be23e42b99643fcab5f48160b3c7a53835451c4457aadcdf9365"
    ),
}

AMAZON_REVIEWS_LICENSE = "No corpus license identified in the September 2026 source checks"
AMAZON_REVIEWS_LICENSE_SOURCE = (
    "Checks on September 12 and 15, 2026 found no corpus license on the project "
    "introduction or in the Hugging Face dataset card. The companion repository's "
    "MIT license covers its code. See docs/DATA_LICENSES.md."
)

#: Citation the distributor asks for.
AMAZON_REVIEWS_CITATION = (
    "Hou, Yupeng and Li, Jiacheng and He, Zhankui and Yan, An and Chen, Xiusi "
    "and McAuley, Julian. Bridging Language and Items for Retrieval and "
    "Recommendation. arXiv:2403.03952, 2024."
)

#: Bytes read per socket call while streaming a download.
CHUNK_BYTES = 1 << 20


def category_files(category: str) -> tuple[tuple[str, str], ...]:
    """Return the ``(filename, url)`` pairs one category is published as."""

    name = str(category)
    paths = [
        template.format(category=name)
        for template in (REVIEW_PATH_TEMPLATE, META_PATH_TEMPLATE)
    ]
    return tuple(
        (Path(path).name, f"{AMAZON_REVIEWS_BASE_URL}/{path}") for path in paths
    )


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of one file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_pin(path: Path, expected: str | None) -> None:
    if expected is not None and (actual := sha256_of(path)) != expected:
        raise OSError(f"{path.name}: the staged bytes differ from the recorded paper digest "
                      f"(got {actual}, expected {expected}). Move the file aside before retrying.")


def download_resumable(
    url: str, target: Path, *, expected_sha256: str | None = None, opener: Any = None,
) -> str:
    """Download ``url`` to ``target``, continuing a partial transfer.

    Returns ``"downloaded"``, ``"resumed"`` or ``"cached"``. The partial file is
    retained beside the target as ``<name>.part`` until the transfer matches
    the response's length and range headers, when supplied, and any supplied pin.
    """

    if target.is_file():
        _verify_pin(target, expected_sha256)
        return "cached"
    request_opener = opener or urllib.request.urlopen
    partial = target.with_suffix(target.suffix + ".part")
    offset = partial.stat().st_size if partial.is_file() else 0
    request = urllib.request.Request(url)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with request_opener(request) as response:
        length = response.headers.get("Content-Length")
        if length is not None and re.fullmatch(r"[0-9]+", length) is None:
            raise OSError(f"Invalid Content-Length for {target.name}: {length!r}")
        expected_bytes = int(length) if length is not None else None
        content_range = response.headers.get("Content-Range")
        resumed = response.status == 206
        total = None
        if resumed:
            match = re.fullmatch(r"bytes ([0-9]+)-([0-9]+)/([0-9]+)", content_range or "")
            if not offset or match is None:
                raise OSError(f"Unexpected Content-Range for {target.name}: {content_range!r}")
            start, end, total = map(int, match.groups())
            if not start == offset <= end < total or expected_bytes not in (None, end - start + 1):
                raise OSError(f"Invalid Content-Range for {target.name}: {content_range!r}")
            expected_bytes = end - start + 1
        elif response.status != 200 or content_range is not None:
            raise OSError(f"Unexpected HTTP response for {target.name}: {response.status}")

        received = 0
        with partial.open("ab" if resumed else "wb") as handle:
            try:
                for chunk in iter(lambda: response.read(CHUNK_BYTES), b""):
                    received += len(chunk)
                    if expected_bytes is not None and received > expected_bytes:
                        handle.truncate(offset if resumed else 0)
                        raise OSError(f"HTTP body exceeds its declared length for {target.name}")
                    handle.write(chunk)
            except http.client.IncompleteRead as exc:
                if expected_bytes is None or received + len(exc.partial) <= expected_bytes:
                    handle.write(exc.partial)
                raise OSError(f"Incomplete transfer for {target.name}: retained {handle.tell()} bytes") from exc
        if ((expected_bytes is not None and received != expected_bytes)
                or (total is not None and offset + received != total)):
            raise OSError(f"Incomplete transfer for {target.name}: retained {partial.stat().st_size} bytes")
    _verify_pin(partial, expected_sha256)
    partial.replace(target)
    return "resumed" if resumed else "downloaded"


def stage_category(
    category: str, output_dir: Path, *, opener: Any = None
) -> list[dict[str, Any]]:
    """Download both files of ``category`` and describe what was staged."""

    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    staged: list[dict[str, Any]] = []
    for filename, url in category_files(category):
        target = raw_dir / filename
        expected = PINNED_DIGESTS.get(filename)
        try:
            action = download_resumable(url, target, expected_sha256=expected, opener=opener)
        except urllib.error.HTTPError as error:
            raise SystemExit(f"Download failed for {url}: HTTP {error.code}") from error
        except urllib.error.URLError as error:
            raise SystemExit(f"Download failed for {url}: {error.reason}") from error
        except OSError as error:
            raise SystemExit(str(error)) from error
        digest = expected or sha256_of(target)
        staged.append(
            {
                "path": f"raw/{filename}",
                "url": url,
                "bytes": target.stat().st_size,
                "sha256": digest,
                "expected_sha256": expected,
                "matches_pin": None if expected is None else digest == expected,
                "action": action,
            }
        )
    return staged


def write_manifest(output_dir: Path, payload: dict[str, Any]) -> Path:
    """Write the staging manifest atomically and return its path."""

    path = output_dir / "manifest.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tmp.replace(path)
    return path


def build_parser() -> argparse.ArgumentParser:
    """Define the category and staging-directory options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        default="${TEXTPREDOPT_DATA}/amazon_reviews",
        help=(
            "Directory the category is staged into. ${TEXTPREDOPT_DATA} "
            "defaults to the repository's data/ directory when unset."
        ),
    )
    parser.add_argument(
        "--category",
        default=PINNED_CATEGORY,
        help=(
            "Category to stage (default: the category this benchmark pinned). "
            "Any other value stages files the registered configs do not read."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Stage the requested category and write its source manifest."""
    args = build_parser().parse_args(argv)
    output_dir = Path(str(expand_config_values(args.output_dir))).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    category = str(args.category)
    if category != PINNED_CATEGORY:
        print(
            f"WARNING: staging {category}, not the pinned {PINNED_CATEGORY}; "
            "the registered dataset configs read the pinned category",
            file=sys.stderr,
        )
    staged = stage_category(category, output_dir)
    manifest = {
        "dataset": "amazon_reviews_2023",
        "category": category,
        "pinned_category": PINNED_CATEGORY,
        "base_url": AMAZON_REVIEWS_BASE_URL,
        "home_url": AMAZON_REVIEWS_HOME_URL,
        "staged_at_utc": datetime.now(timezone.utc).isoformat(),
        "license": AMAZON_REVIEWS_LICENSE,
        "license_source": AMAZON_REVIEWS_LICENSE_SOURCE,
        "citation": AMAZON_REVIEWS_CITATION,
        "files": staged,
    }
    manifest_path = write_manifest(output_dir, manifest)
    print(f"Staged {len(staged)} Amazon Reviews files into {output_dir}")
    for entry in staged:
        print(
            f"  {entry['path']}  {entry['bytes']} bytes  "
            f"sha256:{entry['sha256'][:16]}  ({entry['action']})"
        )
    print(f"Manifest: {manifest_path}")
    print(f"License: {AMAZON_REVIEWS_LICENSE} ({AMAZON_REVIEWS_LICENSE_SOURCE})")
    print(f"Cite: {AMAZON_REVIEWS_CITATION}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
