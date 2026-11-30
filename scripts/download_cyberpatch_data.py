"""Download and stage the public CyberPatch data files.

The downloader stages the following files for the CyberPatch and CyberActWait
dataset configs.

  nvd_recent.json
  nvd_change_history.json
  known_exploited_vulnerabilities.json
  epss_anchor_scores.csv

``nvd_recent.json`` contains crawl-time values. The history file supplies the
events for publication-time reconstruction. The downloader queries NVD change
history in date windows and retains relevant events for staged CVEs.

The output defaults to ``${TEXTPREDOPT_DATA}/cyberpatch`` with a data root of
``./data`` when unset. An optional ``NVD_API_KEY`` sets the authenticated request
mode. See ``tasks/cyberpatch_knapsack/datasheet.md`` for the paper crawl.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import os
import shutil
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

NVD_CVE_API_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
NVD_CVE_HISTORY_API_URL = "https://services.nvd.nist.gov/rest/json/cvehistory/2.0"
#: NVD rejects a change-date range wider than this.
NVD_HISTORY_MAX_WINDOW_DAYS = 120
NVD_HISTORY_RESULTS_PER_PAGE = 5000
CISA_KEV_JSON_URL = (
    "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
)
CISA_KEV_GITHUB_FALLBACK_URL = (
    "https://raw.githubusercontent.com/cisagov/kev-data/develop/"
    "known_exploited_vulnerabilities.json"
)
FIRST_EPSS_API_URL = "https://api.first.org/data/v1/epss"
EPSS_FIRST_HISTORICAL_DATE = date(2021, 4, 14)


_NVD_LICENSE = {
    "license": "unverified",
    "license_source": "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=150396",
    "verified": (
        "An October 2005 NIST bulletin described NVD information as available without licensing "
        "restrictions and requested credit. The NVD FAQ identifies CVE descriptions and reference "
        "links as contributed CVE List material. See docs/DATA_LICENSES.md for the source-specific findings."
    ),
}

SOURCE_LICENSES: dict[str, dict[str, str]] = {
    "known_exploited_vulnerabilities.json": {
        "license": "CC0-1.0",
        "license_source": "https://github.com/cisagov/kev-data/blob/develop/LICENSE",
        "verified": "The KEV repository applies CC0-1.0 to the canonical CISA copy as well.",
    },
    "nvd_change_history.json": _NVD_LICENSE,
    "nvd_recent.json": _NVD_LICENSE,
    "epss_anchor_scores.csv": {
        "license": "No license identifier recorded",
        "license_source": "https://www.first.org/epss/faq",
        "verified": "The FIRST EPSS FAQ describes free access and requests attribution.",
    },
}


def sha256_of(path: Path) -> str:
    """Return the SHA-256 digest of one staged file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_cached_files(output_dir: Path, paths: tuple[Path, ...]) -> None:
    manifest = output_dir / "manifest.json"
    if not manifest.is_file():
        return
    pins = json.loads(manifest.read_text(encoding="utf-8")).get("files", {})
    for path in paths:
        expected = pins.get(path.name, {}).get("sha256")
        if expected and path.is_file() and sha256_of(path) != expected:
            raise SystemExit(f"{path.name}: cached bytes differ from the staging manifest digest. "
                             "Use --force to download fresh data.")


def write_manifest(output_dir: Path, payload: dict[str, Any]) -> Path:
    """Write the staging manifest atomically and return its path.

    Every other real-data downloader here writes one. This cell's central
    declared defect is that its CVE text is a snapshot value rather than an
    anchor-time one, so the crawl date is not bookkeeping: it is the number a
    reader needs to reason about what B5 rejects.
    """

    path = output_dir / "manifest.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def parse_date(value: str | None) -> date | None:
    """Parse a date or datetime string into a date, or return None."""

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def iso_start(day: date) -> str:
    """Render a date as the NVD API's start-of-day timestamp."""

    return f"{day.isoformat()}T00:00:00.000Z"


def iso_end(day: date) -> str:
    """Render a date as the NVD API's end-of-day timestamp."""

    return f"{day.isoformat()}T23:59:59.999Z"


def build_url(url: str, params: list[tuple[str, str | None]]) -> str:
    """Build a query URL, allowing valueless flags such as ``noRejected``."""

    parts: list[str] = []
    for key, value in params:
        encoded_key = urllib.parse.quote(str(key), safe="")
        if value is None:
            parts.append(encoded_key)
        else:
            parts.append(f"{encoded_key}={urllib.parse.quote(str(value), safe='')}")
    if not parts:
        return url
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}{'&'.join(parts)}"


def http_get_json(
    url: str,
    *,
    params: list[tuple[str, str | None]] | None = None,
    headers: dict[str, str] | None = None,
    timeout_seconds: int = 60,
    max_retries: int = 6,
    empty_422_ok: bool = False,
    partial_path: Path | None = None,
) -> dict[str, Any]:
    """Fetch one complete JSON document, retaining short bodies when given a .part path."""

    request_url = build_url(url, params or [])
    request_headers = {
        "Accept": "application/json",
        "User-Agent": "textpredopt-cyberpatch-downloader/0.1",
    }
    request_headers.update(headers or {})
    for attempt in range(max_retries + 1):
        request = urllib.request.Request(request_url, headers=request_headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                length = response.headers.get("Content-Length")
                if response.status != 200 or response.headers.get("Content-Range") is not None:
                    raise http.client.HTTPException("Unexpected partial or non-200 JSON response")
                if length is not None and (not length.isascii() or not length.isdecimal()):
                    raise http.client.HTTPException(f"Invalid Content-Length: {length!r}")
                expected_bytes = int(length) if length is not None else None
                try:
                    payload = response.read()
                    if expected_bytes is not None and len(payload) > expected_bytes:
                        raise http.client.HTTPException("JSON response exceeds its declared length")
                    if expected_bytes is not None and len(payload) < expected_bytes:
                        raise http.client.IncompleteRead(payload, expected_bytes - len(payload))
                except http.client.IncompleteRead as exc:
                    if partial_path is not None:
                        partial_path.write_bytes(exc.partial)
                    raise
            data = json.loads(payload.decode("utf-8"))
            if not isinstance(data, dict):
                raise RuntimeError(f"Expected JSON object from {request_url}")
            if partial_path is not None:
                partial_path.unlink(missing_ok=True)
            return data
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            # FIRST's EPSS API signals "this query matched nothing" with a 422 rather
            # than an empty 200. It has used more than one sentinel for that condition,
            # so match any of them and treat the response as an empty result set.
            empty_sentinels = ("No records available", "listNoResults")
            if exc.code == 422 and empty_422_ok and any(s in body for s in empty_sentinels):
                return {"status": "OK", "total": 0, "data": []}
            retry_after = exc.headers.get("Retry-After")
            should_retry = exc.code in {429, 500, 502, 503, 504}
            if attempt >= max_retries or not should_retry:
                message = exc.headers.get("message") or body
                raise RuntimeError(f"HTTP {exc.code} for {request_url}: {message}") from exc
            sleep_seconds = float(retry_after) if retry_after else min(60.0, 2.0**attempt)
            retry_exception_name = type(exc).__name__
        except (
            urllib.error.URLError,
            TimeoutError,
            socket.timeout,
            http.client.HTTPException,
            ConnectionError,
            json.JSONDecodeError,
        ) as exc:
            if attempt >= max_retries:
                raise RuntimeError(f"Failed to fetch {request_url}: {exc}") from exc
            sleep_seconds = min(60.0, 2.0**attempt)
            retry_exception_name = type(exc).__name__
        print(
            f"Retrying {request_url} after {retry_exception_name} "
            f"(attempt {attempt + 1}/{max_retries}): sleeping {sleep_seconds:g}s"
        )
        time.sleep(sleep_seconds)
    raise RuntimeError(f"Failed to fetch {request_url}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write one JSON document atomically, creating parent directories."""

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def download_kev(output_path: Path, *, force: bool) -> dict[str, Any]:
    """Stage the CISA KEV catalogue, falling back to the GitHub mirror."""

    if output_path.exists() and not force:
        print(f"KEV exists, reusing: {output_path}")
        return json.loads(output_path.read_text(encoding="utf-8"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = http_get_json(CISA_KEV_JSON_URL, partial_path=output_path.with_suffix(".feed.part"))
        source_url = CISA_KEV_JSON_URL
    except RuntimeError as exc:
        print(f"CISA KEV direct feed failed; falling back to GitHub mirror: {exc}", file=sys.stderr)
        payload = http_get_json(CISA_KEV_GITHUB_FALLBACK_URL, partial_path=output_path.with_suffix(".mirror.part"))
        source_url = CISA_KEV_GITHUB_FALLBACK_URL
    payload.setdefault("download_source_url", source_url)
    payload.setdefault("downloaded_at", datetime.now(timezone.utc).isoformat())
    write_json(output_path, payload)
    print(
        f"Wrote KEV catalog: {output_path} "
        f"({len(payload.get('vulnerabilities', []))} vulnerabilities)"
    )
    return payload


def kev_observation_date(payload: dict[str, Any]) -> date:
    """Return the date the staged KEV catalogue was released."""

    released = parse_date(payload.get("dateReleased"))
    if released is not None:
        return released
    dates = [
        parsed
        for item in payload.get("vulnerabilities", [])
        if isinstance(item, dict)
        for parsed in [parse_date(item.get("dateAdded"))]
        if parsed is not None
    ]
    return max(dates) if dates else date.today()


def date_windows(start: date, end: date, window_days: int) -> list[tuple[date, date]]:
    """Split an inclusive date range into windows the API will accept."""

    windows: list[tuple[date, date]] = []
    cursor = start
    while cursor <= end:
        window_end = min(end, cursor + timedelta(days=window_days - 1))
        windows.append((cursor, window_end))
        cursor = window_end + timedelta(days=1)
    return windows


def download_nvd(
    output_path: Path,
    *,
    start_date: date,
    end_date: date,
    record_limit: int,
    api_key: str | None,
    sleep_seconds: float,
    window_days: int,
    force: bool,
    page_dir: Path | None = None,
) -> dict[str, Any]:
    """Stage NVD CVE records for a publication window, resumably by page."""

    if page_dir is None:
        page_dir = output_path.parent / "nvd_pages"
    if force and page_dir.exists():
        shutil.rmtree(page_dir)
    if output_path.exists() and not force:
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        query = payload.get("query", {})
        if (query.get("pubStartDate"), query.get("pubEndDate"), query.get("record_limit")) != (
            start_date.isoformat(), end_date.isoformat(), record_limit,
        ):
            raise ValueError("Existing NVD crawl has different bounds or cap. Use a new directory or --force.")
        print(f"NVD exists, reusing: {output_path}")
        return payload

    headers = {"apiKey": api_key} if api_key else {}
    vulnerabilities: list[dict[str, Any]] = []
    request_count = 0
    for window_start, window_end in date_windows(start_date, end_date, window_days):
        if len(vulnerabilities) >= record_limit:
            break
        start_index = 0
        total_results: int | None = None
        while total_results is None or start_index < total_results:
            if len(vulnerabilities) >= record_limit:
                break
            params = [
                ("pubStartDate", iso_start(window_start)),
                ("pubEndDate", iso_end(window_end)),
                ("resultsPerPage", "2000"),
                ("startIndex", str(start_index)),
                ("noRejected", None),
            ]
            checkpoint_path = page_dir / (
                f"{window_start.isoformat()}_{window_end.isoformat()}_{start_index}.json"
            )
            resumed = False
            if checkpoint_path.exists():
                try:
                    checkpoint_payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    print(
                        f"NVD checkpoint unreadable, refetching: {checkpoint_path} "
                        f"({type(exc).__name__})"
                    )
                else:
                    if isinstance(checkpoint_payload, dict):
                        payload = checkpoint_payload
                        resumed = True
                    else:
                        print(f"NVD checkpoint invalid, refetching: {checkpoint_path}")
            if not resumed:
                payload = http_get_json(NVD_CVE_API_URL, params=params, headers=headers,
                                        partial_path=checkpoint_path.with_suffix(".part"))
                write_json(checkpoint_path, payload)
            request_count += 1
            page = payload.get("vulnerabilities", [])
            if not isinstance(page, list):
                raise RuntimeError("NVD response missing vulnerabilities list")
            total_results = int(payload.get("totalResults", len(page)))
            vulnerabilities.extend(dict(item) for item in page)
            print(
                "NVD "
                f"{window_start.isoformat()}..{window_end.isoformat()} "
                f"startIndex={start_index} got={len(page)} "
                f"total={total_results} accumulated={len(vulnerabilities)}"
                f"{' resumed' if resumed else ''}"
            )
            start_index += int(payload.get("resultsPerPage", len(page) or 2000))
            if not resumed and sleep_seconds > 0:
                time.sleep(sleep_seconds)
            if not page:
                break

    vulnerabilities = vulnerabilities[:record_limit]
    output = {
        "format": "NVD_CVE",
        "version": "2.0",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "download_source_url": NVD_CVE_API_URL,
        "query": {
            "pubStartDate": start_date.isoformat(),
            "pubEndDate": end_date.isoformat(),
            "record_limit": record_limit,
            "window_days": window_days,
            "requests": request_count,
        },
        "resultsPerPage": len(vulnerabilities),
        "startIndex": 0,
        "totalResults": len(vulnerabilities),
        "vulnerabilities": vulnerabilities,
    }
    write_json(output_path, output)
    print(f"Wrote NVD records: {output_path} ({len(vulnerabilities)} vulnerabilities)")
    return output


def cve_rows_from_nvd(payload: dict[str, Any]) -> list[tuple[str, date]]:
    """Return the (CVE id, publication date) pairs in a staged NVD payload."""

    rows: list[tuple[str, date]] = []
    for item in payload.get("vulnerabilities", []):
        if not isinstance(item, dict):
            continue
        cve = item.get("cve", item)
        if not isinstance(cve, dict):
            continue
        cve_id = str(cve.get("id") or cve.get("cve_id") or cve.get("cveID") or "").strip().upper()
        published = parse_date(cve.get("published") or cve.get("published_date"))
        if cve_id.startswith("CVE-") and published is not None:
            rows.append((cve_id, published))
    return rows


def cve_anchor_days(payload: dict[str, Any]) -> dict[str, date]:
    """Map each staged CVE id to the publication date that is its anchor."""

    return {cve_id: published for cve_id, published in cve_rows_from_nvd(payload)}


def scope_fingerprint(anchor_days: dict[str, date]) -> str:
    """Digest the CVE set and anchors a pruned history checkpoint is valid for.

    Change-history pages are stored pruned to the staged CVE set, so a
    checkpoint written against a different NVD crawl says nothing about the
    current one. Recording the fingerprint next to the checkpoints makes a
    stale page directory visible instead of silently truncating the history.
    """

    digest = hashlib.sha256()
    for cve_id in sorted(anchor_days):
        digest.update(f"{cve_id}:{anchor_days[cve_id].isoformat()}\n".encode("utf-8"))
    return digest.hexdigest()


def prune_history_page(
    changes: list[Any], anchor_days: dict[str, date]
) -> list[dict[str, Any]]:
    """Keep the change events an as-of-anchor reconstruction can use.

    An event is kept when its CVE is in the staged set and it was created no
    later than the end of that CVE's publication day. The end of the day is
    the loosest cutoff any anchor policy in
    ``src/textpredopt/adapters/nvd_kev_preprocess.ANCHOR_CUTOFF_POLICIES`` uses, so the staged
    file supports both policies and the provider applies the exact one.
    """

    kept: list[dict[str, Any]] = []
    for item in changes:
        if not isinstance(item, dict):
            continue
        change = item.get("change", item)
        if not isinstance(change, dict):
            continue
        cve_id = str(change.get("cveId") or "").strip().upper()
        anchor = anchor_days.get(cve_id)
        if anchor is None:
            continue
        created = parse_date(change.get("created"))
        if created is None or created > anchor:
            continue
        kept.append(dict(change))
    return kept


def download_change_history(
    output_path: Path,
    *,
    nvd_payload: dict[str, Any],
    lead_days: int,
    api_key: str | None,
    sleep_seconds: float,
    window_days: int,
    force: bool,
    page_dir: Path | None = None,
) -> dict[str, Any]:
    """Stage every NVD edit event recorded at or before each CVE's anchor.

    The deployed change-history service rejects the documented ``cveId``
    parameter (see the module docstring), so the change stream is walked in
    ``changeStartDate``/``changeEndDate`` windows and pruned to the staged CVE
    set. ``lead_days`` extends the first window backwards, because a CVE can
    carry an event recorded shortly before NVD publishes it.
    """

    if page_dir is None:
        page_dir = output_path.parent / "nvd_history_pages"
    anchor_days = cve_anchor_days(nvd_payload)
    if not anchor_days:
        raise RuntimeError("No staged NVD records to reconstruct change history for")
    fingerprint = scope_fingerprint(anchor_days)
    fingerprint_path = page_dir / "scope.json"
    if force and page_dir.exists():
        shutil.rmtree(page_dir)
    elif fingerprint_path.is_file():
        try:
            recorded = json.loads(fingerprint_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            recorded = {}
        if recorded.get("scope_fingerprint") != fingerprint:
            print(
                "NVD change-history checkpoints were pruned against a different "
                "NVD crawl; discarding them and refetching."
            )
            shutil.rmtree(page_dir)
    if output_path.exists() and not force:
        print(f"NVD change history exists, reusing: {output_path}")
        return json.loads(output_path.read_text(encoding="utf-8"))

    if int(window_days) > NVD_HISTORY_MAX_WINDOW_DAYS:
        raise SystemExit(
            f"NVD change-date windows cannot exceed {NVD_HISTORY_MAX_WINDOW_DAYS} days"
        )
    page_dir.mkdir(parents=True, exist_ok=True)
    write_json(fingerprint_path, {"scope_fingerprint": fingerprint, "cves": len(anchor_days)})

    start_date = min(anchor_days.values()) - timedelta(days=int(lead_days))
    end_date = max(anchor_days.values())
    headers = {"apiKey": api_key} if api_key else {}
    by_cve: dict[str, list[dict[str, Any]]] = {}
    request_count = 0
    kept_total = 0
    for window_start, window_end in date_windows(start_date, end_date, int(window_days)):
        start_index = 0
        total_results: int | None = None
        while total_results is None or start_index < total_results:
            checkpoint_path = page_dir / (
                f"{window_start.isoformat()}_{window_end.isoformat()}_{start_index}.json"
            )
            resumed = False
            payload: dict[str, Any] | None = None
            if checkpoint_path.is_file():
                try:
                    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    print(
                        f"NVD history checkpoint unreadable, refetching: {checkpoint_path} "
                        f"({type(exc).__name__})"
                    )
                    payload = None
                else:
                    resumed = isinstance(payload, dict)
            if not resumed:
                response = http_get_json(
                    NVD_CVE_HISTORY_API_URL,
                    params=[
                        ("changeStartDate", iso_start(window_start)),
                        ("changeEndDate", iso_end(window_end)),
                        ("resultsPerPage", str(NVD_HISTORY_RESULTS_PER_PAGE)),
                        ("startIndex", str(start_index)),
                    ],
                    headers=headers,
                    partial_path=checkpoint_path.with_suffix(".part"),
                )
                raw_changes = response.get("cveChanges", [])
                if not isinstance(raw_changes, list):
                    raise RuntimeError("NVD change-history response missing cveChanges list")
                payload = {
                    "totalResults": int(response.get("totalResults", len(raw_changes))),
                    "resultsPerPage": int(
                        response.get("resultsPerPage", len(raw_changes))
                        or NVD_HISTORY_RESULTS_PER_PAGE
                    ),
                    "returned": len(raw_changes),
                    "changes": prune_history_page(raw_changes, anchor_days),
                }
                write_json(checkpoint_path, payload)
            assert payload is not None
            request_count += 1
            total_results = int(payload.get("totalResults", 0))
            kept = [dict(change) for change in payload.get("changes", [])]
            for change in kept:
                by_cve.setdefault(str(change["cveId"]).upper(), []).append(change)
            kept_total += len(kept)
            returned = int(payload.get("returned", len(kept)))
            print(
                "NVD history "
                f"{window_start.isoformat()}..{window_end.isoformat()} "
                f"startIndex={start_index} returned={returned} kept={len(kept)} "
                f"total={total_results} accumulated={kept_total}"
                f"{' resumed' if resumed else ''}"
            )
            start_index += int(payload.get("resultsPerPage", 0)) or NVD_HISTORY_RESULTS_PER_PAGE
            if not resumed and sleep_seconds > 0:
                time.sleep(sleep_seconds)
            if returned == 0:
                break

    for events in by_cve.values():
        events.sort(
            key=lambda change: (str(change.get("created")), str(change.get("cveChangeId")))
        )
    output = {
        "format": "NVD_CVEHistory",
        "version": "2.0",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "download_source_url": NVD_CVE_HISTORY_API_URL,
        "query": {
            "changeStartDate": start_date.isoformat(),
            "changeEndDate": end_date.isoformat(),
            "window_days": int(window_days),
            "lead_days": int(lead_days),
            "requests": request_count,
        },
        "scope_fingerprint": fingerprint,
        "prune_rule": (
            "Kept only events whose CVE is in the staged NVD set and whose "
            "created timestamp is no later than the end of that CVE's "
            "publication day, which is the loosest anchor cutoff the provider "
            "supports."
        ),
        "staged_cves": len(anchor_days),
        "cves_with_history": len(by_cve),
        "cves_without_history": len(anchor_days) - len(by_cve),
        "event_count": kept_total,
        "changes": by_cve,
    }
    write_json(output_path, output)
    print(
        f"Wrote NVD change history: {output_path} "
        f"({kept_total} events for {len(by_cve)} of {len(anchor_days)} CVEs)"
    )
    return output


def cve_batches(cve_ids: list[str], *, max_chars: int) -> list[list[str]]:
    """Group CVE ids into batches short enough for one EPSS query string."""

    batches: list[list[str]] = []
    current: list[str] = []
    current_chars = 0
    for cve_id in cve_ids:
        added = len(cve_id) + (1 if current else 0)
        if current and current_chars + added > max_chars:
            batches.append(current)
            current = []
            current_chars = 0
            added = len(cve_id)
        current.append(cve_id)
        current_chars += added
    if current:
        batches.append(current)
    return batches


def download_epss(
    output_path: Path,
    *,
    nvd_payload: dict[str, Any],
    batch_char_limit: int,
    sleep_seconds: float,
    force: bool,
) -> int:
    """Stage each staged CVE's EPSS score as of its own publication date."""

    if output_path.exists() and not force:
        print(f"EPSS exists, reusing: {output_path}")
        with output_path.open("r", encoding="utf-8", newline="") as handle:
            return max(0, sum(1 for _ in handle) - 1)

    by_date: dict[date, list[str]] = defaultdict(list)
    for cve_id, published in cve_rows_from_nvd(nvd_payload):
        if published >= EPSS_FIRST_HISTORICAL_DATE:
            by_date[published].append(cve_id)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    row_count = 0
    request_count = 0
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "cve", "epss", "percentile"])
        writer.writeheader()
        for score_date in sorted(by_date):
            cves = sorted(set(by_date[score_date]))
            for batch in cve_batches(cves, max_chars=batch_char_limit):
                payload = http_get_json(
                    FIRST_EPSS_API_URL,
                    params=[("date", score_date.isoformat()), ("cve", ",".join(batch))],
                    empty_422_ok=True,
                    partial_path=output_path.with_suffix(".response.part"),
                )
                request_count += 1
                data = payload.get("data", [])
                if not isinstance(data, list):
                    raise RuntimeError("EPSS response missing data list")
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    writer.writerow(
                        {
                            "date": item.get("date") or score_date.isoformat(),
                            "cve": str(item.get("cve", "")).upper(),
                            "epss": item.get("epss", ""),
                            "percentile": item.get("percentile", ""),
                        }
                    )
                    row_count += 1
                print(
                    f"EPSS {score_date.isoformat()} cves={len(batch)} "
                    f"rows={len(data)} accumulated={row_count}"
                )
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)
    tmp.replace(output_path)
    print(
        f"Wrote EPSS anchor scores: {output_path} "
        f"({row_count} rows from {request_count} requests)"
    )
    return row_count


def main() -> None:
    """Stage every CyberPatch input file and write the staging manifest."""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("TEXTPREDOPT_DATA") or "data") / "cyberpatch",
        help="Staging directory (default: cyberpatch under TEXTPREDOPT_DATA or ./data).",
    )
    parser.add_argument(
        "--start-date",
        default="2021-04-14",
        help="First NVD publication date to include. EPSS history begins on 2021-04-14.",
    )
    parser.add_argument(
        "--end-date",
        help=(
            "Last NVD publication date to include. Defaults to KEV observation date "
            "minus --horizon-days."
        ),
    )
    parser.add_argument("--horizon-days", type=int, default=180)
    parser.add_argument(
        "--nvd-record-limit",
        type=int,
        default=20000,
        help="Maximum NVD records to stage.",
    )
    parser.add_argument(
        "--nvd-window-days",
        type=int,
        default=120,
        help="NVD date window size. NVD allows at most 120 days.",
    )
    parser.add_argument(
        "--nvd-sleep-seconds",
        type=float,
        default=None,
        help="Delay between NVD requests. Defaults to 6.1 seconds, or 0.7 with NVD_API_KEY set.",
    )
    parser.add_argument(
        "--nvd-page-dir",
        default=None,
        help=(
            "Directory for resumable NVD page checkpoints. Defaults to "
            "<output-dir>/nvd_pages; existing checkpoints are reused unless --force is set."
        ),
    )
    parser.add_argument(
        "--nvd-history-window-days",
        type=int,
        default=NVD_HISTORY_MAX_WINDOW_DAYS,
        help=(
            "NVD change-date window size. NVD allows at most "
            f"{NVD_HISTORY_MAX_WINDOW_DAYS} days."
        ),
    )
    parser.add_argument(
        "--nvd-history-lead-days",
        type=int,
        default=30,
        help=(
            "Days before the earliest staged publication date to start the "
            "change-history crawl, so an event recorded shortly before "
            "publication is not missed."
        ),
    )
    parser.add_argument(
        "--nvd-history-page-dir",
        default=None,
        help=(
            "Directory for resumable change-history page checkpoints. Defaults "
            "to <output-dir>/nvd_history_pages."
        ),
    )
    parser.add_argument(
        "--skip-change-history",
        action="store_true",
        help=(
            "Do not stage nvd_change_history.json. Without it only the "
            "snapshot-timed build configs can be materialized."
        ),
    )
    parser.add_argument("--epss-sleep-seconds", type=float, default=0.2)
    parser.add_argument("--epss-batch-char-limit", type=int, default=1800)
    parser.add_argument("--skip-epss", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite staged files and delete NVD page checkpoints before downloading.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser()
    kev_path = output_dir / "known_exploited_vulnerabilities.json"
    nvd_path = output_dir / "nvd_recent.json"
    nvd_page_dir = Path(args.nvd_page_dir) if args.nvd_page_dir else output_dir / "nvd_pages"
    history_path = output_dir / "nvd_change_history.json"
    history_page_dir = (
        Path(args.nvd_history_page_dir)
        if args.nvd_history_page_dir
        else output_dir / "nvd_history_pages"
    )
    epss_path = output_dir / "epss_anchor_scores.csv"
    source_paths = (kev_path, nvd_path, history_path, epss_path)
    if not args.force:
        _verify_cached_files(output_dir, source_paths)

    kev_payload = download_kev(kev_path, force=bool(args.force))
    observation_date = kev_observation_date(kev_payload)
    start_date = parse_date(args.start_date)
    if start_date is None:
        raise SystemExit(f"Invalid --start-date: {args.start_date}")
    configured_end_date = parse_date(args.end_date) if args.end_date else None
    default_end_date = observation_date - timedelta(days=int(args.horizon_days))
    end_date = min(configured_end_date, default_end_date) if configured_end_date else default_end_date
    if start_date > end_date:
        raise SystemExit(
            f"No uncensored label window: start_date={start_date} end_date={end_date} "
            f"observation_date={observation_date} horizon_days={args.horizon_days}"
        )
    if int(args.nvd_window_days) > 120:
        raise SystemExit("NVD date windows cannot exceed 120 days")
    nvd_sleep = args.nvd_sleep_seconds
    api_key = os.environ.get("NVD_API_KEY")
    if nvd_sleep is None:
        nvd_sleep = 0.7 if api_key else 6.1

    print(f"Output directory: {output_dir}")
    print(f"KEV observation date: {observation_date.isoformat()}")
    print(f"NVD publication window: {start_date.isoformat()}..{end_date.isoformat()}")
    print(f"NVD API key: {'set' if api_key else 'unset'}")

    nvd_payload = download_nvd(
        nvd_path,
        start_date=start_date,
        end_date=end_date,
        record_limit=int(args.nvd_record_limit),
        api_key=api_key,
        sleep_seconds=float(nvd_sleep),
        window_days=int(args.nvd_window_days),
        force=bool(args.force),
        page_dir=nvd_page_dir,
    )
    if not args.skip_change_history:
        download_change_history(
            history_path,
            nvd_payload=nvd_payload,
            lead_days=int(args.nvd_history_lead_days),
            api_key=api_key,
            sleep_seconds=float(nvd_sleep),
            window_days=int(args.nvd_history_window_days),
            force=bool(args.force),
            page_dir=history_page_dir,
        )
    else:
        print("Skipping NVD change-history download by request.")
    if not args.skip_epss:
        download_epss(
            epss_path,
            nvd_payload=nvd_payload,
            batch_char_limit=int(args.epss_batch_char_limit),
            sleep_seconds=float(args.epss_sleep_seconds),
            force=bool(args.force),
        )
    else:
        print("Skipping EPSS download by request.")

    staged: dict[str, Any] = {}
    for path in source_paths:
        if path.is_file():
            staged[path.name] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_of(path),
                **SOURCE_LICENSES.get(path.name, {}),
            }
    manifest_path = write_manifest(
        output_dir,
        {
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "kev_observation_date": observation_date.isoformat(),
            "nvd_publication_window": {
                "start": start_date.isoformat(),
                "end": end_date.isoformat(),
            },
            "horizon_days": int(args.horizon_days),
            "nvd_record_limit": int(args.nvd_record_limit),
            "files": staged,
            "as_of_reconstruction_available": history_path.is_file(),
            "snapshot_note": (
                "In nvd_recent.json the CVE descriptions, CVSS vectors and CWE "
                "ids are the values NVD served at downloaded_at. "
                "nvd_change_history.json carries NVD edit events through each "
                "CVE's publication day for as-of-anchor reconstruction. "
                "See tasks/cyberpatch_knapsack/datasheet.md."
            ),
        },
    )
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
