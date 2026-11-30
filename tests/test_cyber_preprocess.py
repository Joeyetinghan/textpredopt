"""Tests for CyberActWait normalization, labels, features, and costs."""

from __future__ import annotations

from datetime import date

from textpredopt.data.cyber_io import load_nvd_records
from textpredopt.data.cyber_preprocess import (
    choose_epss_at_or_before_anchor,
    compute_kev_label,
    extract_cvss_features,
    make_act_wait_costs,
    normalize_cve_id,
    parse_date,
)


def test_normalize_cve_id() -> None:
    assert normalize_cve_id(" cve-0000-20231234 ") == "CVE-0000-20231234"


def test_parse_date_variants() -> None:
    assert parse_date("2023-04-01") == date(2023, 4, 1)
    assert parse_date("2023-04-01T12:13:14.000Z") == date(2023, 4, 1)
    assert parse_date(None) is None


def test_extract_cvss_features_v31() -> None:
    record = load_nvd_records("tests/fixtures/cyber/nvd_tiny.json")[0]
    features = extract_cvss_features(record)
    assert features["cvss_base_score"] == 9.8
    assert features["cvss_attack_vector"] == "NETWORK"
    assert features["missing_cvss"] is False


def test_extract_cvss_features_missing() -> None:
    features = extract_cvss_features({"cve": {"id": "CVE-0000-20231234"}})
    assert features["missing_cvss"] is True
    assert features["cvss_base_score"] == 0.0


def test_compute_kev_label_within_horizon() -> None:
    kev = {"CVE-0000-20231234": {"dateAdded": "2023-04-10"}}
    label, kev_date = compute_kev_label("CVE-0000-20231234", date(2023, 4, 1), 30, kev)
    assert label == 1
    assert kev_date == "2023-04-10"


def test_compute_kev_label_after_horizon_is_negative() -> None:
    kev = {"CVE-0000-20231234": {"dateAdded": "2023-07-10"}}
    label, kev_date = compute_kev_label("CVE-0000-20231234", date(2023, 4, 1), 30, kev)
    assert label == 0
    assert kev_date == "2023-07-10"


def test_compute_kev_label_before_anchor_is_excluded_or_flagged() -> None:
    kev = {"CVE-0000-20231234": {"dateAdded": "2023-03-01"}}
    label, kev_date = compute_kev_label("CVE-0000-20231234", date(2023, 4, 1), 30, kev)
    assert label == 0
    assert kev_date == "2023-03-01"


def test_choose_epss_at_or_before_anchor_ignores_future_and_undated_rows() -> None:
    rows = {
        ("", "CVE-0000-20231234"): {"epss": 0.9, "percentile": 0.99},
        ("2023-03-30", "CVE-0000-20231234"): {"epss": 0.1, "percentile": 0.8},
        ("2023-04-02", "CVE-0000-20231234"): {"epss": 0.7, "percentile": 0.95},
    }
    chosen = choose_epss_at_or_before_anchor("CVE-0000-20231234", date(2023, 4, 1), rows)
    assert chosen["epss_at_anchor"] == 0.1
    assert chosen["epss_feature_date"] == "2023-03-30"


def test_make_act_wait_costs_are_positive() -> None:
    costs = make_act_wait_costs(
        {
            "missing_cvss": False,
            "cvss_base_score": 9.8,
            "cvss_attack_vector": "NETWORK",
            "cvss_attack_complexity": "LOW",
        },
        base_loss=100.0,
        base_patch_cost=15.0,
        residual_loss_fraction=0.05,
    )
    assert costs["loss_if_exploited"] > costs["patch_cost"] > 0.0
    assert costs["residual_loss_if_patched"] < costs["loss_if_exploited"]


def test_make_act_wait_costs_ignore_cvss_when_disabled() -> None:
    costs = make_act_wait_costs(
        {
            "missing_cvss": False,
            "cvss_base_score": 9.8,
            "cvss_attack_vector": "NETWORK",
            "cvss_attack_complexity": "HIGH",
        },
        base_loss=80.0,
        base_patch_cost=12.0,
        residual_loss_fraction=0.10,
        use_cvss=False,
    )

    assert costs == {
        "loss_if_exploited": 80.0,
        "patch_cost": 12.0,
        "residual_loss_if_patched": 8.0,
        "wait_cost": 0.0,
    }


def test_kev_label_is_censored_to_the_observation_date() -> None:
    """A CVE added to KEV after the pinned date must not leak backwards.

    KEV is append-only, so an uncensored catalogue makes labels a function of
    download time. Pinning the observation date must make them deterministic.
    """
    anchor = date(2021, 6, 1)
    catalogue = {"CVE-0000-20210001": {"dateAdded": "2021-08-01"}}

    # Observed through 2026: the entry is visible, so the label is positive.
    late, _ = compute_kev_label(
        "CVE-0000-20210001", anchor, 180, catalogue, label_observed_through=date(2026, 8, 31)
    )
    assert late == 1

    # Observed through 2021-07-01: CISA had not added it yet, so it must be 0.
    early, kev_date = compute_kev_label(
        "CVE-0000-20210001", anchor, 180, catalogue, label_observed_through=date(2021, 7, 1)
    )
    assert early == 0
    assert kev_date is None

    # Unpinned keeps the historical behaviour.
    unpinned, _ = compute_kev_label("CVE-0000-20210001", anchor, 180, catalogue)
    assert unpinned == 1


def test_indexed_epss_lookup_matches_flat_scan() -> None:
    """The per-CVE index must reproduce the flat scan for every anchor."""

    from datetime import date

    from textpredopt.adapters.nvd_kev_preprocess import (
        choose_epss_at_or_before_anchor,
        choose_epss_from_index,
        index_epss_by_cve,
    )

    epss_by_date = {
        ("2024-01-03", "CVE-0000-20240001"): {"epss": 0.10, "percentile": 0.50},
        ("2024-01-10", "cve-0000-20240001"): {"epss": 0.20, "percentile": 0.60},
        ("2024-01-05", "CVE-0000-20240002"): {"epss": 0.30, "percentile": 0.70},
        ("not-a-date", "CVE-0000-20240002"): {"epss": 0.99, "percentile": 0.99},
    }
    index = index_epss_by_cve(epss_by_date)
    assert [row_date for row_date, _ in index["CVE-0000-20240001"]] == [
        date(2024, 1, 3),
        date(2024, 1, 10),
    ]
    for cve_id in ("CVE-0000-20240001", "CVE-0000-20240002", "CVE-0000-20249999"):
        for anchor in (date(2024, 1, 1), date(2024, 1, 4), date(2024, 1, 10), date(2024, 2, 1)):
            assert choose_epss_from_index(cve_id, anchor, index) == (
                choose_epss_at_or_before_anchor(cve_id, anchor, epss_by_date)
            )
