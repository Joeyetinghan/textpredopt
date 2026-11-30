"""Tests for resilient CyberActWait data downloads."""

from __future__ import annotations

from datetime import date, datetime, timezone
import http.client
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from pytest import MonkeyPatch


def _downloader_module() -> ModuleType:
    """Load the downloader script without requiring scripts to be a package."""

    script_path = Path("scripts/download_cyberpatch_data.py")
    spec = importlib.util.spec_from_file_location("cyberactwait_downloader", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _JsonResponse:
    """Minimal context-managed HTTP response for offline downloader tests."""

    status = 200
    headers: dict[str, str] = {}

    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def __enter__(self) -> _JsonResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        """Return the encoded JSON response body."""

        return json.dumps(self._payload).encode("utf-8")


def test_http_get_json_retries_incomplete_read_then_succeeds(monkeypatch: MonkeyPatch) -> None:
    """A torn HTTP response is retried and eventually returns parsed JSON."""

    downloader = _downloader_module()
    calls = 0
    sleeps: list[float] = []

    def fake_urlopen(*_args: object, **_kwargs: object) -> _JsonResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise http.client.IncompleteRead(b"", 10)
        return _JsonResponse({"status": "ok"})

    monkeypatch.setattr(downloader.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(downloader.time, "sleep", sleeps.append)

    assert downloader.http_get_json("https://example.test/data") == {"status": "ok"}
    assert calls == 2
    assert sleeps == [1.0]


def test_http_get_json_raises_after_incomplete_read_retries(monkeypatch: MonkeyPatch) -> None:
    """Persistent torn responses produce a clear error after the retry budget."""

    downloader = _downloader_module()
    calls = 0

    def fake_urlopen(*_args: object, **_kwargs: object) -> _JsonResponse:
        nonlocal calls
        calls += 1
        raise http.client.IncompleteRead(b"", 10)

    monkeypatch.setattr(downloader.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(downloader.time, "sleep", lambda _seconds: None)

    with pytest.raises(RuntimeError, match="Failed to fetch"):
        downloader.http_get_json("https://example.test/data", max_retries=2)
    assert calls == 3


def test_http_get_json_rejects_short_valid_json(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """A five-byte body with a valid object still fails a 100-byte response."""
    downloader = _downloader_module()

    class ShortResponse(_JsonResponse):
        """Serve a complete JSON object from an incomplete HTTP body."""

        headers = {"Content-Length": "100"}

        def read(self) -> bytes:
            """Return a bounded test body with a valid empty JSON object."""
            return b"{}   "

    monkeypatch.setattr(downloader.urllib.request, "urlopen", lambda *_a, **_k: ShortResponse({}))
    partial = tmp_path / "page.json.part"
    with pytest.raises(RuntimeError, match="IncompleteRead"):
        downloader.http_get_json("https://example.test/data", partial_path=partial, max_retries=0)
    assert partial.read_bytes() == b"{}   "


def test_cached_api_file_is_checked_against_previous_manifest(tmp_path: Path) -> None:
    """A changed cached object cannot silently acquire a new digest on reuse."""
    downloader = _downloader_module()
    source = tmp_path / "nvd_recent.json"
    source.write_bytes(b'{"totalResults": 0}')
    downloader.write_manifest(tmp_path, {"files": {source.name: {"sha256": downloader.sha256_of(source)}}})
    downloader._verify_cached_files(tmp_path, (source,))
    source.write_bytes(b'{"totalResults": 1}')
    with pytest.raises(SystemExit, match="cached bytes differ"):
        downloader._verify_cached_files(tmp_path, (source,))


def test_cli_default_uses_configured_data_root(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """The default resolves TEXTPREDOPT_DATA before looking for cached files."""
    downloader = _downloader_module()
    output = tmp_path / "cyberpatch"
    output.mkdir()
    source = output / "known_exploited_vulnerabilities.json"
    source.write_bytes(b"modified")
    downloader.write_manifest(output, {"files": {source.name: {"sha256": "a" * 64}}})
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["download_cyberpatch_data.py"])
    with pytest.raises(SystemExit, match="cached bytes differ"):
        downloader.main()


def test_download_nvd_resumes_from_page_checkpoints(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """NVD page checkpoints recreate the same final payload without network calls."""

    downloader = _downloader_module()
    output_path = tmp_path / "nvd_recent.json"
    page_dir = tmp_path / "nvd_pages"
    calls: list[int] = []
    pages = {
        0: {
            "totalResults": 4000,
            "resultsPerPage": 2000,
            "vulnerabilities": [{"cve": {"id": "CVE-0000-20210001"}}],
        },
        2000: {
            "totalResults": 4000,
            "resultsPerPage": 2000,
            "vulnerabilities": [{"cve": {"id": "CVE-0000-20210002"}}],
        },
    }

    def fake_get_json(_url: str, **kwargs: object) -> dict[str, object]:
        params = kwargs["params"]
        assert isinstance(params, list)
        start_index = int(dict(params)["startIndex"])
        calls.append(start_index)
        return pages[start_index]

    frozen_now = datetime(2024, 1, 1, tzinfo=timezone.utc)

    class _FrozenDateTime:
        @classmethod
        def now(cls, _tz: timezone) -> datetime:
            return frozen_now

    monkeypatch.setattr(downloader, "http_get_json", fake_get_json)
    monkeypatch.setattr(downloader, "datetime", _FrozenDateTime)
    first = downloader.download_nvd(
        output_path,
        start_date=date(2021, 4, 14),
        end_date=date(2021, 4, 14),
        record_limit=4000,
        api_key=None,
        sleep_seconds=0,
        window_days=1,
        force=False,
        page_dir=page_dir,
    )

    assert calls == [0, 2000]
    assert sorted(path.name for path in page_dir.iterdir()) == [
        "2021-04-14_2021-04-14_0.json",
        "2021-04-14_2021-04-14_2000.json",
    ]

    output_path.unlink()

    def no_network(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("checkpoint resume should not call the network")

    monkeypatch.setattr(downloader, "http_get_json", no_network)
    second = downloader.download_nvd(
        output_path,
        start_date=date(2021, 4, 14),
        end_date=date(2021, 4, 14),
        record_limit=4000,
        api_key=None,
        sleep_seconds=0,
        window_days=1,
        force=False,
        page_dir=page_dir,
    )

    assert second == first
    with pytest.raises(ValueError, match="different bounds or cap"):
        downloader.download_nvd(
            output_path,
            start_date=date(2021, 4, 14),
            end_date=date(2021, 4, 15),
            record_limit=4000,
            api_key=None,
            sleep_seconds=0,
            window_days=1,
            force=False,
            page_dir=page_dir,
        )


def test_download_nvd_force_clears_page_directory(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Forcing an NVD download discards stale page checkpoints first."""

    downloader = _downloader_module()
    output_path = tmp_path / "nvd_recent.json"
    page_dir = tmp_path / "nvd_pages"
    page_dir.mkdir()
    stale_checkpoint = page_dir / "stale.json"
    stale_checkpoint.write_text("{}", encoding="utf-8")

    def fake_get_json(_url: str, **_kwargs: object) -> dict[str, object]:
        return {
            "totalResults": 1,
            "resultsPerPage": 2000,
            "vulnerabilities": [{"cve": {"id": "CVE-0000-20210001"}}],
        }

    monkeypatch.setattr(downloader, "http_get_json", fake_get_json)
    downloader.download_nvd(
        output_path,
        start_date=date(2021, 4, 14),
        end_date=date(2021, 4, 14),
        record_limit=1,
        api_key=None,
        sleep_seconds=0,
        window_days=1,
        force=True,
        page_dir=page_dir,
    )

    assert not stale_checkpoint.exists()
    assert sorted(path.name for path in page_dir.iterdir()) == [
        "2021-04-14_2021-04-14_0.json"
    ]


def test_manifest_records_digests_licences_and_the_snapshot_date(tmp_path: Path) -> None:
    """The crawl date is evidence here, not bookkeeping.

    This cell's central declared defect is that its CVE text is a snapshot
    value rather than an anchor-time one. A reader who cannot tell when the
    snapshot was taken cannot reason about what B5 rejects, and until now this
    was the only real-data downloader that recorded none of it.
    """

    import json

    from scripts.download_cyberpatch_data import (
        SOURCE_LICENSES,
        sha256_of,
        write_manifest,
    )

    staged = tmp_path / "known_exploited_vulnerabilities.json"
    staged.write_text('{"vulnerabilities": []}', encoding="utf-8")

    digest = sha256_of(staged)
    path = write_manifest(
        tmp_path,
        {
            "downloaded_at": "2026-09-02T00:00:00+00:00",
            "files": {staged.name: {"sha256": digest, **SOURCE_LICENSES[staged.name]}},
            "snapshot_note": "snapshot timing",
        },
    )

    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["downloaded_at"].startswith("2026-09-02")
    entry = manifest["files"]["known_exploited_vulnerabilities.json"]
    assert entry["sha256"] == digest and len(digest) == 64
    assert entry["license"] == "CC0-1.0"
    assert "snapshot" in manifest["snapshot_note"]


def test_every_staged_source_carries_a_licence_finding() -> None:
    """An unverifiable licence is recorded as unverified, never invented."""

    from scripts.download_cyberpatch_data import SOURCE_LICENSES

    assert set(SOURCE_LICENSES) == {
        "known_exploited_vulnerabilities.json",
        "nvd_change_history.json",
        "nvd_recent.json",
        "epss_anchor_scores.csv",
    }
    for name, finding in SOURCE_LICENSES.items():
        assert finding["license_source"].startswith("https://"), name
        assert finding["verified"], name
    # NVD's terms could not be quoted, so it must say so rather than assert one.
    assert SOURCE_LICENSES["nvd_recent.json"]["license"] == "unverified"


def _history_page(changes: list[dict[str, object]], total: int) -> dict[str, object]:
    """Build one NVD change-history API page in the shape the service returns."""

    return {
        "format": "NVD_CVEHistory",
        "version": "2.0",
        "totalResults": total,
        "resultsPerPage": 5000,
        "cveChanges": [{"change": change} for change in changes],
    }


def _initial_event(cve_id: str, created: str, description: str) -> dict[str, object]:
    return {
        "cveId": cve_id,
        "eventName": "New CVE Received",
        "cveChangeId": f"{cve_id}-initial",
        "sourceIdentifier": "cna@example.test",
        "created": created,
        "details": [{"action": "Added", "type": "Description", "newValue": description}],
    }


def _nvd_payload() -> dict[str, object]:
    return {
        "vulnerabilities": [
            {"cve": {"id": "CVE-0000-20240001", "published": "2024-01-03T10:00:00.000"}},
            {"cve": {"id": "CVE-0000-20240002", "published": "2024-01-04T11:30:00.000"}},
        ]
    }


def test_change_history_keeps_only_events_at_or_before_each_anchor(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """A post-anchor edit is what B5 rejects, so the staged file never holds it."""

    downloader = _downloader_module()
    changes = [
        _initial_event("CVE-0000-20240001", "2024-01-03T10:00:00.000", "as published"),
        {
            "cveId": "CVE-0000-20240001",
            "eventName": "CVE Modified",
            "cveChangeId": "CVE-0000-20240001-later",
            "sourceIdentifier": "nvd@example.test",
            "created": "2024-03-20T14:00:00.000",
            "details": [
                {
                    "action": "Changed",
                    "type": "Description",
                    "oldValue": "as published",
                    "newValue": "amended after the anchor",
                }
            ],
        },
        _initial_event("CVE-0000-20240002", "2024-01-04T11:30:00.000", "second record"),
        _initial_event("CVE-0000-20999999", "2024-01-04T12:00:00.000", "out of scope"),
    ]

    monkeypatch.setattr(
        downloader,
        "http_get_json",
        lambda *_args, **_kwargs: _history_page(changes, len(changes)),
    )
    output = downloader.download_change_history(
        tmp_path / "nvd_change_history.json",
        nvd_payload=_nvd_payload(),
        lead_days=1,
        api_key=None,
        sleep_seconds=0,
        window_days=120,
        force=False,
        page_dir=tmp_path / "nvd_history_pages",
    )

    assert set(output["changes"]) == {"CVE-0000-20240001", "CVE-0000-20240002"}
    events = output["changes"]["CVE-0000-20240001"]
    assert [event["eventName"] for event in events] == ["New CVE Received"]
    assert output["event_count"] == 2
    assert output["staged_cves"] == 2
    assert output["cves_without_history"] == 0
    assert "created timestamp is no later than" in output["prune_rule"]


def test_change_history_resumes_from_page_checkpoints(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """A resumed crawl reproduces the same staged file without a network call."""

    downloader = _downloader_module()
    changes = [_initial_event("CVE-0000-20240001", "2024-01-03T10:00:00.000", "as published")]
    page_dir = tmp_path / "nvd_history_pages"
    output_path = tmp_path / "nvd_change_history.json"
    monkeypatch.setattr(
        downloader,
        "http_get_json",
        lambda *_args, **_kwargs: _history_page(changes, len(changes)),
    )
    first = downloader.download_change_history(
        output_path,
        nvd_payload=_nvd_payload(),
        lead_days=1,
        api_key=None,
        sleep_seconds=0,
        window_days=120,
        force=False,
        page_dir=page_dir,
    )
    output_path.unlink()

    def no_network(*_args: object, **_kwargs: object) -> dict[str, object]:
        raise AssertionError("checkpoint resume should not call the network")

    monkeypatch.setattr(downloader, "http_get_json", no_network)
    second = downloader.download_change_history(
        output_path,
        nvd_payload=_nvd_payload(),
        lead_days=1,
        api_key=None,
        sleep_seconds=0,
        window_days=120,
        force=False,
        page_dir=page_dir,
    )

    assert second["changes"] == first["changes"]
    assert (page_dir / "scope.json").is_file()


def test_change_history_discards_checkpoints_pruned_against_another_crawl(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    """Pruned pages are only valid for the CVE set they were pruned against."""

    downloader = _downloader_module()
    page_dir = tmp_path / "nvd_history_pages"
    changes = [_initial_event("CVE-0000-20240001", "2024-01-03T10:00:00.000", "as published")]
    monkeypatch.setattr(
        downloader,
        "http_get_json",
        lambda *_args, **_kwargs: _history_page(changes, len(changes)),
    )
    downloader.download_change_history(
        tmp_path / "first.json",
        nvd_payload=_nvd_payload(),
        lead_days=1,
        api_key=None,
        sleep_seconds=0,
        window_days=120,
        force=False,
        page_dir=page_dir,
    )
    stale = sorted(path.name for path in page_dir.glob("2*.json"))
    assert stale, "the first crawl should have written a page checkpoint"

    wider = _nvd_payload()
    wider["vulnerabilities"].append(
        {"cve": {"id": "CVE-0000-20240003", "published": "2024-01-05T09:15:00.000"}}
    )
    calls: list[int] = []

    def counting_get(*_args: object, **_kwargs: object) -> dict[str, object]:
        calls.append(1)
        return _history_page(changes, len(changes))

    monkeypatch.setattr(downloader, "http_get_json", counting_get)
    downloader.download_change_history(
        tmp_path / "second.json",
        nvd_payload=wider,
        lead_days=1,
        api_key=None,
        sleep_seconds=0,
        window_days=120,
        force=False,
        page_dir=page_dir,
    )

    assert calls, "a changed CVE scope must refetch rather than reuse pruned pages"


def test_change_history_rejects_a_window_nvd_will_not_serve(tmp_path: Path) -> None:
    """NVD caps a change-date range at 120 days; fail before the first request."""

    downloader = _downloader_module()

    with pytest.raises(SystemExit, match="120 days"):
        downloader.download_change_history(
            tmp_path / "nvd_change_history.json",
            nvd_payload=_nvd_payload(),
            lead_days=1,
            api_key=None,
            sleep_seconds=0,
            window_days=121,
            force=False,
            page_dir=tmp_path / "nvd_history_pages",
        )
