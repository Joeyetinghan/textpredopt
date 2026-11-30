"""Tests for as-of-anchor reconstruction of NVD records.

The fixtures under ``tests/fixtures/cyber/`` are synthetic and written by this
project. ``nvd_asof_tiny.json`` holds each CVE as a late crawl would serve it
and ``history_asof_tiny.json`` holds the change events that produced those
values, so a test can assert what the record looked like on its publication day
against what it looks like now.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import pytest

from textpredopt.adapters.nvd_kev import CyberActWaitProvider
from textpredopt.adapters.nvd_kev_history import (
    cvss_v2_base_score,
    cvss_v3_base_score,
    describes_exploitation,
    index_change_history,
    load_change_history,
    parse_cvss_v2_vector,
    parse_cvss_v3_vector,
    parse_history_timestamp,
    reconstruct_as_of,
)
from textpredopt.adapters.nvd_kev_preprocess import normalize_nvd_vulnerability_as_of

FIXTURES = Path("tests/fixtures/cyber")
NVD_FIXTURE = FIXTURES / "nvd_asof_tiny.json"
HISTORY_FIXTURE = FIXTURES / "history_asof_tiny.json"
KEV_FIXTURE = FIXTURES / "kev_asof_tiny.json"

NVD_CVE_API_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
NVD_CVE_HISTORY_API_URL = "https://services.nvd.nist.gov/rest/json/cvehistory/2.0"


def _records() -> dict[str, dict[str, object]]:
    payload = json.loads(NVD_FIXTURE.read_text(encoding="utf-8"))
    return {item["cve"]["id"]: item for item in payload["vulnerabilities"]}


def _as_of(cve_id: str, *, policy: str = "published_timestamp") -> dict[str, object]:
    history = load_change_history(HISTORY_FIXTURE)
    return normalize_nvd_vulnerability_as_of(
        _records()[cve_id], history.get(cve_id, []), policy=policy
    )


def _provider(**overrides: object) -> CyberActWaitProvider:
    params: dict[str, object] = {
        "dataset_id": "cyberpatch_asof_tiny",
        "nvd_path": str(NVD_FIXTURE),
        "kev_path": str(KEV_FIXTURE),
        "epss_path": None,
        "split_sizes": {
            "train": 7,
            "val": 0,
            "test_id": 0,
            "test_ood_style": 0,
            "test_ood_regime": 0,
        },
        "label_observation_date": "2024-12-31",
        "horizon_days": 180,
        "change_history_path": str(HISTORY_FIXTURE),
        "as_of_reconstruction": True,
        "text_provenance": "anchor_reconstructed",
    }
    params.update(overrides)
    return CyberActWaitProvider(**params)


@pytest.mark.parametrize(
    ("vector", "expected"),
    [
        ("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", 9.8),
        ("AV:N/AC:L/PR:L/UI:R/S:U/C:L/I:L/A:L", 5.5),
        ("AV:L/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H", 7.8),
        ("CVSS:3.1/AV:L/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H", 9.3),
        ("AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:N", 10.0),
    ],
)
def test_cvss_v3_base_score_reproduces_published_scores(vector: str, expected: float) -> None:
    """The history records vectors, not scores, so the score has to be recomputed."""

    metrics = parse_cvss_v3_vector(vector)
    assert metrics is not None
    assert cvss_v3_base_score(metrics) == expected


@pytest.mark.parametrize(
    ("vector", "expected"),
    [
        ("AV:N/AC:L/Au:N/C:P/I:P/A:P", 7.5),
        ("AV:N/AC:L/Au:N/C:C/I:C/A:C", 10.0),
        ("AV:L/AC:H/Au:N/C:P/I:N/A:N", 1.2),
    ],
)
def test_cvss_v2_base_score_reproduces_published_scores(vector: str, expected: float) -> None:
    """A record whose only anchor-time metric is v2 still needs a score."""

    metrics = parse_cvss_v2_vector(vector)
    assert metrics is not None
    assert cvss_v2_base_score(metrics) == expected


def test_description_amended_after_the_anchor_reconstructs_to_the_original() -> None:
    """The amendment that names exploitation must not reach the anchor record.

    ``CVE-0000-20240001`` is the case B5 exists for. The crawled description says
    the vulnerability is known to be exploited in the wild, which is the label
    in prose; the change history shows that sentence was added on 2024-03-20,
    two and a half months after publication and two days after the KEV listing.
    """

    record = _as_of("CVE-0000-20240001")
    snapshot = _records()["CVE-0000-20240001"]["cve"]["descriptions"][0]["value"]

    assert describes_exploitation(snapshot)
    assert not describes_exploitation(str(record["description"]))
    assert record["description"].endswith("run arbitrary commands.")
    assert record["differs_from_snapshot"]["description"] is True
    assert record["description_as_of"] == "2024-01-03T10:00:00"


def test_cvss_assigned_after_the_anchor_is_absent_not_backfilled() -> None:
    """An analyst score attached weeks later is not an input at the anchor."""

    record = _as_of("CVE-0000-20240002")

    assert record["missing_cvss"] is True
    assert record["cvss_base_score"] == 0.0
    assert record["cvss_as_of"] is None
    assert record["cvss_version"] is None
    assert record["cwe_id"] is None
    assert record["differs_from_snapshot"]["cvss"] is True


def test_unchanged_record_reconstructs_to_the_snapshot() -> None:
    """A CNA that published everything at once must reconstruct identically."""

    record = _as_of("CVE-0000-20240003")

    assert record["differs_from_snapshot"] == {
        "description": False,
        "cvss": False,
        "cwe": False,
    }
    assert record["cvss_base_score"] == 5.5
    assert record["cwe_id"] == "CWE-200"


def test_cwe_remapped_after_the_anchor_keeps_the_anchor_value() -> None:
    """A later NVD remapping does not rewrite the weakness a defender saw."""

    record = _as_of("CVE-0000-20240004")

    assert record["cwe_id"] == "CWE-79"
    assert record["differs_from_snapshot"]["cwe"] is True


def test_cvss_v2_only_at_the_anchor_is_used_and_scored() -> None:
    """A v2 vector is the anchor-time metric when no v3 vector existed yet."""

    record = _as_of("CVE-0000-20240006")

    assert record["cvss_version"] == "2.0"
    assert record["cvss_base_score"] == 7.5
    assert record["cvss_attack_vector"] == "NETWORK"
    assert record["cvss_user_interaction"] == "unknown"


def test_placeholder_cwe_is_not_a_weakness() -> None:
    """``NVD-CWE-noinfo`` says NVD declined to map, so nothing is mapped."""

    record = _as_of("CVE-0000-20240007")

    assert record["cwe_id"] is None


def test_end_of_day_policy_admits_same_day_enrichment() -> None:
    """The looser anchor cutoff is available and does what it says."""

    events = load_change_history(HISTORY_FIXTURE)["CVE-0000-20240002"]
    same_day = dict(events[1])
    same_day["created"] = "2024-01-04T23:00:00.000"

    strict = reconstruct_as_of([events[0], same_day], datetime(2024, 1, 4, 11, 30))
    loose = reconstruct_as_of([events[0], same_day], datetime(2024, 1, 4, 23, 59, 59))

    assert strict["cvss"] is None
    assert loose["cvss"] is not None
    assert loose["cvss"]["cvss_base_score"] == 9.8


def test_provider_drops_a_cve_with_no_change_history() -> None:
    """Nothing is reconstructed from an absent history, so nothing is guessed."""

    provider = _provider()
    rows = provider.build("train", seed=13)
    identifiers = {row.structured_covariates["skus"][0]["sku_id"] for row in rows}

    assert "CVE-0000-20240005" not in identifiers
    assert provider.build_metadata()["dropped_no_change_history"] == 1


def test_provider_reports_reconstruction_counts_and_exploitation_naming() -> None:
    """The counts the dataset manifest carries come from the provider."""

    metadata = _provider().build_metadata()

    assert metadata["as_of_reconstruction"] is True
    assert metadata["anchor_cutoff_policy"] == "published_timestamp"
    assert metadata["eligible_candidates"] == 7
    assert metadata["description_differs_from_snapshot"] == 1
    assert metadata["cvss_differs_from_snapshot"] == 2
    assert metadata["cwe_differs_from_snapshot"] == 3
    assert metadata["missing_cvss_at_anchor"] == 1
    # Counted after reconstruction and without conditioning on the label. The
    # crawled corpus has two such descriptions; only the one the CNA published
    # that way survives the reconstruction.
    assert metadata["exploitation_naming_descriptions"] == 1


def test_every_instance_carries_the_timestamp_its_features_came_from() -> None:
    """Provenance rides in optimization metadata, not among the covariates."""

    for row in _provider().build("train", seed=13):
        as_of = row.optimization_metadata["feature_as_of"]
        anchor = row.structured_covariates["context"]["anchor_date"]
        assert as_of["reconstructed"] is True
        assert as_of["policy"] == "published_timestamp"
        assert str(as_of["cutoff"])[:10] == anchor
        assert str(as_of["description"])[:10] <= anchor
        if as_of["cvss"] is not None:
            assert str(as_of["cvss"])[:10] <= anchor
        assert row.text_docs[0].metadata["text_as_of"] == as_of["description"]
        assert row.text_docs[0].metadata["text_provenance"] == "anchor_reconstructed"
        # A timestamp among the covariates would become a one-hot feature.
        assert "as_of" not in json.dumps(row.structured_covariates)


def test_reconstruction_requires_a_history_and_a_matching_declaration() -> None:
    """Neither flag may be set without the other, and neither lies by default."""

    with pytest.raises(ValueError, match="requires change_history_path"):
        _provider(change_history_path=None).build("train", seed=13)
    with pytest.raises(ValueError, match="requires text_provenance"):
        _provider(text_provenance="snapshot_approximation").build("train", seed=13)
    with pytest.raises(ValueError, match="reconstructs nothing"):
        _provider(as_of_reconstruction=False).build("train", seed=13)


def test_load_change_history_accepts_the_raw_api_page_shape() -> None:
    """A staged file and a raw API page must both index the same way."""

    index = load_change_history(HISTORY_FIXTURE)

    assert index["CVE-0000-20240001"][0]["eventName"] == "New CVE Received"
    assert {change["cveId"] for change in index["CVE-0000-20240001"]} == {"CVE-0000-20240001"}
    assert "CVE-0000-20240005" not in index


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("TEXTPREDOPT_NETWORK_TESTS"),
    reason="set TEXTPREDOPT_NETWORK_TESTS=1 to call the live NVD API",
)
def test_live_change_history_parses_for_three_well_known_cves() -> None:
    """Parse the real API response for three CVEs whose stories are known.

    NVD documents a ``cveId`` parameter on the change-history endpoint, but the
    deployed service rejects it -- ``404 Invalid parameter: cveId.``, the same
    answer it gives an invented parameter name -- so the three CVEs are reached
    through the change-date window covering their publication day, which is how
    ``scripts/download_cyberpatch_data.py`` fetches history too.

    The three are xz-utils, FortiOS and ScreenConnect, all published after NVD
    began emitting an initial-record event in November 2023. That event is what
    a forward replay starts from, and its ``created`` timestamp is asserted to
    equal the record's ``published`` timestamp, because the whole anchor cutoff
    rests on those being the same moment.
    """

    import urllib.parse
    import urllib.request

    def fetch(url: str, params: dict[str, str]) -> dict[str, object]:
        request = urllib.request.Request(
            f"{url}?{urllib.parse.urlencode(params)}",
            headers={
                "Accept": "application/json",
                "User-Agent": "textpredopt-test/0.1",
            },
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))

    for cve_id in ("CVE-0000-20243094", "CVE-0000-202421762", "CVE-0000-20241709"):
        record = fetch(NVD_CVE_API_URL, {"cveId": cve_id})["vulnerabilities"][0]
        published = str(record["cve"]["published"])
        day = published[:10]
        page = fetch(
            NVD_CVE_HISTORY_API_URL,
            {
                "changeStartDate": f"{day}T00:00:00.000",
                "changeEndDate": f"{day}T23:59:59.999",
                "resultsPerPage": "5000",
            },
        )

        assert page["format"] == "NVD_CVEHistory"
        events = index_change_history(page).get(cve_id)
        assert events, f"no change events for {cve_id} on {day}"
        initial = [event for event in events if event["eventName"] == "New CVE Received"]
        assert len(initial) == 1, f"{cve_id} has {len(initial)} initial events"
        assert initial[0]["created"] == published

        as_of = normalize_nvd_vulnerability_as_of(record, events)
        assert as_of["description"], f"{cve_id} reconstructed to an empty description"
        assert as_of["description_as_of"] == parse_history_timestamp(published).isoformat()
        assert as_of["reference_count_as_of"] >= 1
        if cve_id == "CVE-0000-20243094":
            # xz-utils was revised twice on its publication day. The strict
            # cutoff takes the record as published, not as it stood that night.
            amended = reconstruct_as_of(events, datetime(2024, 3, 29, 23, 59, 59))
            assert amended["description"] != as_of["description"]


def test_a_declared_observation_date_beyond_the_staged_catalogue_is_refused() -> None:
    """KEV is append-only, so declaring a later date under-counts positives."""

    with pytest.raises(ValueError, match="later than the"):
        _provider(label_observation_date="2025-06-01").build("train", seed=13)
