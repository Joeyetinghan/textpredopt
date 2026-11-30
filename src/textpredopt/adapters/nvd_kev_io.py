"""I/O helpers for public cyber vulnerability data."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from textpredopt.adapters.nvd_kev_preprocess import normalize_cve_id


def load_json(path: str | Path) -> dict[str, Any] | list[Any]:
    """Load a JSON or JSONL payload from disk."""

    text = Path(path).read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        if records:
            return records
        raise


def load_nvd_records(path: str | Path) -> list[dict[str, Any]]:
    """Load NVD CVE records from API-style or compact fixture JSON."""

    payload = load_json(path)
    if isinstance(payload, list):
        return [dict(item) for item in payload]
    if not isinstance(payload, dict):
        raise ValueError(f"Unsupported NVD payload type: {type(payload)!r}")
    if isinstance(payload.get("vulnerabilities"), list):
        return [dict(item) for item in payload["vulnerabilities"]]
    if isinstance(payload.get("records"), list):
        return [dict(item) for item in payload["records"]]
    if "cve" in payload or "cve_id" in payload or "id" in payload:
        return [dict(payload)]
    if all(isinstance(value, dict) for value in payload.values()):
        records = []
        for key, value in payload.items():
            record = dict(value)
            record.setdefault("cve_id", key)
            records.append(record)
        return records
    raise ValueError("NVD payload must contain 'vulnerabilities', 'records', or a CVE record")


def load_kev_records(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load CISA KEV records and return a cve_id -> metadata mapping."""

    payload = load_json(path)
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and isinstance(payload.get("vulnerabilities"), list):
        records = payload["vulnerabilities"]
    elif isinstance(payload, dict):
        if "cveID" in payload or "cve_id" in payload or "cve" in payload:
            records = [payload]
        elif all(isinstance(value, dict) for value in payload.values()):
            records = []
            for key, value in payload.items():
                record = dict(value)
                record.setdefault("cveID", key)
                records.append(record)
        else:
            records = []
    else:
        records = []
    output: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        raw_id = record.get("cveID") or record.get("cve_id") or record.get("cve")
        if not raw_id:
            continue
        output[normalize_cve_id(str(raw_id))] = dict(record)
    return output


def load_epss_scores(path: str | Path) -> dict[tuple[str, str], dict[str, float]]:
    """Parse EPSS CSV rows keyed by (date, CVE ID).

    Rows without a date are accepted with an empty date key. Provider feature
    construction ignores those undated rows to avoid temporal leakage.
    """

    output: dict[tuple[str, str], dict[str, float]] = {}
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"cve", "epss", "percentile"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError("EPSS CSV must contain cve, epss, and percentile columns")
        for row in reader:
            cve_id = normalize_cve_id(row["cve"])
            date_value = str(row.get("date") or "").strip()
            output[(date_value, cve_id)] = {
                "epss": float(row["epss"]),
                "percentile": float(row["percentile"]),
            }
    return output
