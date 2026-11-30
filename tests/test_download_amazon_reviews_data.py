"""Tests for offline, resumable staging of one Amazon Reviews 2023 category."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REVIEW_BYTES = b'{"parent_asin": "P01", "verified_purchase": true}\n' * 40
META_BYTES = b'{"parent_asin": "P01", "price": 9.99}\n' * 10


def _staging_module() -> ModuleType:
    """Load the staging script without requiring scripts to be a package."""

    script_path = Path("scripts/download_amazon_reviews_data.py")
    spec = importlib.util.spec_from_file_location("amazon_staging", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    """A urlopen stand-in that serves fixed bytes and honours one Range header."""

    def __init__(self, payload: bytes, offset: int) -> None:
        self._payload = payload[offset:]
        self._cursor = 0
        self.status = 206 if offset else 200
        self.headers = {"Content-Length": str(len(self._payload))}
        if offset:
            self.headers["Content-Range"] = f"bytes {offset}-{len(payload) - 1}/{len(payload)}"

    def read(self, size: int) -> bytes:
        """Read at most the requested number of bytes."""
        chunk = self._payload[self._cursor : self._cursor + size]
        self._cursor += len(chunk)
        return chunk

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False


class FakeServer:
    """Serves the two category files and records every request it answered."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str | None]] = []

    def __call__(self, request: Any) -> FakeResponse:
        url = request.full_url
        header = request.get_header("Range")
        self.requests.append((url, header))
        payload = META_BYTES if "meta_" in url else REVIEW_BYTES
        offset = int(header.split("=")[1].rstrip("-")) if header else 0
        return FakeResponse(payload, offset)


@pytest.fixture
def staging() -> ModuleType:
    """Provide a downloader pinned to the test corpus."""
    module = _staging_module()
    module.PINNED_DIGESTS = {
        "Appliances.jsonl.gz": hashlib.sha256(REVIEW_BYTES).hexdigest(),
        "meta_Appliances.jsonl.gz": hashlib.sha256(META_BYTES).hexdigest(),
    }
    return module


def test_the_pin_category_and_license_finding_are_recorded_constants() -> None:
    """The license finding is verified in the source, not left to a reader."""

    staging = _staging_module()
    assert staging.PINNED_CATEGORY == "Appliances"
    assert staging.AMAZON_REVIEWS_LICENSE == "No corpus license identified in the September 2026 source checks"
    assert "September 12 and 15, 2026" in staging.AMAZON_REVIEWS_LICENSE_SOURCE
    assert "MIT license covers its code" in staging.AMAZON_REVIEWS_LICENSE_SOURCE
    assert "arXiv:2403.03952" in staging.AMAZON_REVIEWS_CITATION
    assert set(staging.PINNED_DIGESTS) == {
        "Appliances.jsonl.gz",
        "meta_Appliances.jsonl.gz",
    }
    assert all(len(value) == 64 for value in staging.PINNED_DIGESTS.values())


def test_category_files_name_both_upstream_urls() -> None:
    """A category is two URLs, and the review file is not the metadata file."""

    staging = _staging_module()
    files = staging.category_files("Appliances")
    assert [name for name, _ in files] == [
        "Appliances.jsonl.gz",
        "meta_Appliances.jsonl.gz",
    ]
    assert files[0][1].endswith("raw/review_categories/Appliances.jsonl.gz")
    assert files[1][1].endswith("raw/meta_categories/meta_Appliances.jsonl.gz")
    assert all(url.startswith(staging.AMAZON_REVIEWS_BASE_URL) for _, url in files)


def test_staging_downloads_both_files_and_hashes_them(tmp_path: Path, staging: ModuleType) -> None:
    """A fresh download writes the raw tree and reports a digest per file."""

    server = FakeServer()
    staged = staging.stage_category("Appliances", tmp_path, opener=server)

    assert [entry["action"] for entry in staged] == ["downloaded", "downloaded"]
    assert (tmp_path / "raw" / "Appliances.jsonl.gz").read_bytes() == REVIEW_BYTES
    assert (tmp_path / "raw" / "meta_Appliances.jsonl.gz").read_bytes() == META_BYTES
    assert staged[0]["sha256"] == hashlib.sha256(REVIEW_BYTES).hexdigest()
    assert staged[0]["bytes"] == len(REVIEW_BYTES)
    assert staged[0]["matches_pin"] is True
    assert not list(tmp_path.glob("raw/*.part"))


def test_staging_is_idempotent(tmp_path: Path, staging: ModuleType) -> None:
    """A second run neither re-downloads nor changes a digest."""

    server = FakeServer()
    first = staging.stage_category("Appliances", tmp_path, opener=server)
    second = staging.stage_category("Appliances", tmp_path, opener=server)
    assert len(server.requests) == 2
    assert [entry["action"] for entry in second] == ["cached", "cached"]
    assert [entry["sha256"] for entry in second] == [
        entry["sha256"] for entry in first
    ]


def test_an_interrupted_download_resumes_from_the_partial_file(
    tmp_path: Path, staging: ModuleType,
) -> None:
    """The partial file is continued with a byte-range request, not restarted."""

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    partial = raw_dir / "Appliances.jsonl.gz.part"
    partial.write_bytes(REVIEW_BYTES[:100])
    server = FakeServer()

    staged = staging.stage_category("Appliances", tmp_path, opener=server)

    assert staged[0]["action"] == "resumed"
    assert (raw_dir / "Appliances.jsonl.gz").read_bytes() == REVIEW_BYTES
    assert server.requests[0][1] == "bytes=100-"
    assert not partial.exists()


def test_the_manifest_records_url_digest_and_license(tmp_path: Path, staging: ModuleType) -> None:
    """The manifest is the record that a later run read the same bytes."""

    staged = staging.stage_category("Appliances", tmp_path, opener=FakeServer())
    path = staging.write_manifest(
        tmp_path,
        {
            "dataset": "amazon_reviews_2023",
            "category": "Appliances",
            "license": staging.AMAZON_REVIEWS_LICENSE,
            "citation": staging.AMAZON_REVIEWS_CITATION,
            "files": staged,
        },
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["license"] == staging.AMAZON_REVIEWS_LICENSE
    assert payload["category"] == "Appliances"
    assert {entry["path"] for entry in payload["files"]} == {
        "raw/Appliances.jsonl.gz",
        "raw/meta_Appliances.jsonl.gz",
    }
    assert all(entry["url"].startswith("https://") for entry in payload["files"])
    assert not list(tmp_path.glob("*.tmp"))


def test_a_transport_failure_is_a_clear_exit(tmp_path: Path) -> None:
    """A failed download must not leave a truncated file that looks complete."""

    import urllib.error

    staging = _staging_module()

    def failing(request: Any) -> FakeResponse:
        raise urllib.error.HTTPError(
            request.full_url, 404, "Not Found", {}, None
        )

    with pytest.raises(SystemExit, match="Download failed"):
        staging.stage_category("Appliances", tmp_path, opener=failing)
    assert not list(tmp_path.glob("raw/*.jsonl.gz"))


@pytest.mark.parametrize("offset", [0, 5])
def test_short_http_body_retains_partial(tmp_path: Path, offset: int) -> None:
    """Five bytes of a declared hundred stay available for the next request."""
    module = _staging_module()
    target = tmp_path / "category.gz"
    partial = target.with_suffix(".gz.part")
    if offset:
        partial.write_bytes(b"a" * offset)
    response = FakeResponse(b"a" * offset + b"12345", offset)
    response.headers["Content-Length"] = "100"
    if offset:
        response.headers["Content-Range"] = "bytes 5-104/105"
    with pytest.raises(OSError, match="Incomplete transfer"):
        module.download_resumable("https://example.test/category", target, opener=lambda _: response)
    assert not target.exists()
    assert partial.read_bytes() == b"a" * offset + b"12345"


@pytest.mark.parametrize("content_range", ["bytes 4-8/9", "bytes 5-9/100", None])
def test_bad_or_incomplete_ranges_are_not_promoted(tmp_path: Path, content_range: str | None) -> None:
    """A resumed transfer must start at the requested offset and complete the file."""
    module = _staging_module()
    target = tmp_path / "category.gz"
    partial = target.with_suffix(".gz.part")
    partial.write_bytes(b"abcde")
    response = FakeResponse(b"abcdefghij", 5)
    if content_range is None:
        response.headers.pop("Content-Range")
    else:
        response.headers["Content-Range"] = content_range
    with pytest.raises(OSError, match="Content-Range|Incomplete transfer"):
        module.download_resumable("https://example.test/category", target, opener=lambda _: response)
    assert not target.exists()
    assert partial.read_bytes() == (b"abcdefghij" if content_range == "bytes 5-9/100" else b"abcde")


@pytest.mark.parametrize("cached", [False, True])
def test_paper_digest_mismatch_fails_staging(tmp_path: Path, cached: bool) -> None:
    """Both transfer and cache paths reject bytes that miss the recorded pin."""
    module = _staging_module()
    target = tmp_path / "raw" / "Appliances.jsonl.gz"
    if cached:
        target.parent.mkdir()
        target.write_bytes(REVIEW_BYTES)
    server = FakeServer()
    with pytest.raises(SystemExit, match="staged bytes differ from the recorded paper digest"):
        module.stage_category("Appliances", tmp_path, opener=server)
    assert len(server.requests) == (0 if cached else 1)
    assert target.exists() == cached
