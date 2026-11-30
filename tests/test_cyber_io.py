"""Tests for loading cybersecurity data."""

from __future__ import annotations

from pathlib import Path

from textpredopt.data.cyber_io import load_epss_scores, load_kev_records, load_nvd_records
from textpredopt.data.cyber_preprocess import normalize_nvd_vulnerability

FIXTURE_DIR = Path("tests/fixtures/cyber")


def test_load_nvd_records_from_tiny_fixture() -> None:
    records = load_nvd_records(FIXTURE_DIR / "nvd_tiny.json")
    assert len(records) == 24
    normalized = normalize_nvd_vulnerability(records[0])
    assert normalized["cve_id"] == "CVE-0000-20219001"
    assert "remote unauthenticated" in normalized["description"].lower()


def test_load_kev_records_from_tiny_fixture() -> None:
    records = load_kev_records(FIXTURE_DIR / "kev_tiny.json")
    assert len(records) == 8
    assert records["CVE-0000-20219001"]["dateAdded"] == "2021-03-15"


def test_load_epss_scores_from_tiny_fixture() -> None:
    scores = load_epss_scores(FIXTURE_DIR / "epss_tiny.csv")
    assert scores[("2021-01-01", "CVE-0000-20219001")] == {"epss": 0.120, "percentile": 0.940}
    assert scores[("2021-01-24", "CVE-0000-20219024")]["epss"] == 0.009
