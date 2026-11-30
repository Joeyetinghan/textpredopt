"""Tests for src/textpredopt/tools/cyberpatch_decision_builder_v2.py on a synthetic fixture.

No real data, model or network is used. The fixture is written by this test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import copy
import json
from datetime import date, datetime, timedelta

import pytest

from textpredopt.tools import cyberpatch_decision_builder_v2 as b

CONFIG = {"first_month": "2022-08", "last_complete_month": "2024-02", "test_months": ("2024-02",)}
OBSERVATION = date(2024, 12, 31)
VECTORS = [
    "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H",
    "AV:L/AC:H/PR:L/UI:R/S:U/C:L/I:L/A:N",
    None,
]


def _event(cve_id, created, name="New CVE Received", details=None):
    return {
        "cveId": cve_id,
        "eventName": name,
        "cveChangeId": f"{cve_id}-{created}",
        "created": created,
        "details": details or [],
    }


def _initial(cve_id, created, text, cwe, vector):
    details = [{"action": "Added", "type": "Description", "newValue": text}]
    if cwe:
        details.append({"action": "Added", "type": "CWE", "newValue": f"Acme {cwe}"})
    if vector:
        details.append({"action": "Added", "type": "CVSS V3.1", "newValue": f"Acme {vector}"})
    return _event(cve_id, created, details=details)


def make_inputs() -> b.Inputs:
    records, history, kev = [], {}, {}
    n = 0
    for month in b.month_range("2022-08", "2024-02"):
        for day in (5, 15, 25):
            n += 1
            cve_id = f"CVE-0000-2023{n:05d}"
            pub = f"{month}-{day:02d}T10:00:00.000"
            vector = VECTORS[n % 3]
            records.append(
                {
                    "cve": {
                        "id": cve_id,
                        "published": pub,
                        "vulnStatus": "Analyzed",
                        "lastModified": "2026-01-01T00:00:00.000",
                        "cisaExploitAdd": None,
                    }
                }
            )
            history[cve_id] = [
                _initial(cve_id, pub, f"Synthetic flaw {n} in Acme gateway.", "CWE-79" if n % 2 else None, vector)
            ]
    return b.Inputs(
        nvd_records=records,
        history_by_cve=history,
        kev_by_cve={},
        kev_observation_date=OBSERVATION,
        source_pins={"synthetic": True},
    )


def _with_kev(inputs: b.Inputs, entries: dict) -> b.Inputs:
    return b.Inputs(
        nvd_records=inputs.nvd_records,
        history_by_cve=inputs.history_by_cve,
        kev_by_cve=entries,
        kev_observation_date=inputs.kev_observation_date,
        source_pins=inputs.source_pins,
    )


def _test_month_ids(inputs):
    return [r["cve"]["id"] for r in inputs.nvd_records if r["cve"]["published"].startswith("2024-02")]


def base_kev(inputs: b.Inputs) -> dict[str, dict[str, str]]:
    ids = _test_month_ids(inputs)
    return {
        ids[0]: {"dateAdded": "2024-03-10"},   # inside (D, D+180]: positive
        ids[1]: {"dateAdded": "2024-02-29"},   # on D: already known, excluded
        ids[2]: {"dateAdded": "2024-11-01"},   # after the window: negative
    }


def test_cohort_label_and_counts() -> None:
    inputs = make_inputs()
    result = b.build_from_inputs(_with_kev(inputs, base_kev(inputs)), config=CONFIG)
    month = result["report"]["monthly"]["2024-02"]
    assert month["published_in_month"] == 3
    assert month["kev_listed_by_D_excluded"] == 1
    assert month["pool_size"] == 2
    assert month["positives_H180"] == 1
    origin = result["report"]["origins"][0]
    assert origin["train_rows"] == 36 and origin["validation_rows"] == 3 and origin["test_rows"] == 2
    assert origin["validation_month"] == "2023-08"
    assert origin["train_months"] == ["2022-08", "2023-07"]


def test_instance_context_and_fields() -> None:
    inputs = make_inputs()
    result = b.build_from_inputs(_with_kev(inputs, base_kev(inputs)), config=CONFIG)
    inst = result["pools"]["2024-02"][0]
    ctx = inst["structured_covariates"]["context"]
    assert ctx["anchor_date"] == "2024-02-29"
    assert ctx["horizon_days"] == 180
    assert ctx["label_type"] == "kev_within_horizon_from_decision"
    assert ctx["label_observation_date"] == (date(2024, 2, 29) + timedelta(days=180)).isoformat()
    assert inst["optimization_metadata"]["text_provenance"] == "publication_time_replay"
    assert inst["structured_covariates"]["skus"][0]["age_days_at_decision"] == 24.0
    text = json.dumps(result["pools"])
    for banned in ("epss", "published_age_days", "remaining_horizon_days", "vulnStatus", "lastModified"):
        assert banned.lower() not in text.lower()


def test_rolling_split_semantics_and_ood_empty() -> None:
    inputs = make_inputs()
    result = b.build_from_inputs(_with_kev(inputs, base_kev(inputs)), config=CONFIG)
    splits = b.origin_instances(result, "2024-02")
    assert [len(splits[k]) for k in ("train", "val", "test_id", "test_ood_style", "test_ood_regime")] == [36, 3, 2, 0, 0]
    assert {i["structured_covariates"]["context"]["split_semantic"] for i in splits["test_id"]} == {"test_future"}
    assert {i["split"] for i in splits["train"]} == {"train"}
    assert {i["optimization_metadata"]["coupling_key"] for i in splits["test_id"]} == {"2024-02"}


def test_counterfactual_invariance_to_post_window_and_post_publication_changes() -> None:
    inputs = make_inputs()
    kev = base_kev(inputs)
    baseline = b.canonical_bytes(b.build_from_inputs(_with_kev(inputs, kev), config=CONFIG))

    # 1. A KEV listing after the window (or a different later date) changes no byte.
    ids = _test_month_ids(inputs)
    kev2 = copy.deepcopy(kev)
    kev2[ids[2]] = {"dateAdded": "2024-12-30", "notes": "changed", "shortDescription": "x"}
    assert b.canonical_bytes(b.build_from_inputs(_with_kev(inputs, kev2), config=CONFIG)) == baseline

    # 2. KEV listing of a CVE that is not in the cohort window at all.
    kev3 = copy.deepcopy(kev)
    kev3["CVE-0000-209900001"] = {"dateAdded": "2024-03-01"}
    assert b.canonical_bytes(b.build_from_inputs(_with_kev(inputs, kev3), config=CONFIG)) == baseline

    # 3. Current-snapshot NVD fields and later history events change no byte.
    records = copy.deepcopy(list(inputs.nvd_records))
    for r in records:
        r["cve"].update(
            {"vulnStatus": "Rejected", "lastModified": "2030-01-01T00:00:00.000", "cisaExploitAdd": "2024-04-01",
             "metrics": {"cvssMetricV31": [{"cvssData": {"baseScore": 10.0}}]}, "references": [{"url": "x"}]}
        )
    history = copy.deepcopy({k: list(v) for k, v in inputs.history_by_cve.items()})
    for cve_id, events in history.items():
        events.append(
            _event(
                cve_id, "2026-01-01T00:00:00.000", name="CVE Modified",
                details=[
                    {"action": "Changed", "type": "Description", "oldValue": "a", "newValue": "REJECTED later text"},
                    {"action": "Added", "type": "CVSS V3.1", "newValue": "Acme AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H"},
                    {"action": "Added", "type": "CWE", "newValue": "Acme CWE-89"},
                ],
            )
        )
        events.append(_event(cve_id, "2026-02-01T00:00:00.000", name="CVE Rejected"))
    changed = b.Inputs(records, history, _with_kev(inputs, kev).kev_by_cve, OBSERVATION, inputs.source_pins)
    assert b.canonical_bytes(b.build_from_inputs(changed, config=CONFIG)) == baseline

    # 4. Moving the snapshot date later (still after every endpoint) changes no byte.
    later = b.Inputs(records, history, kev, date(2026, 9, 2), inputs.source_pins)
    assert b.canonical_bytes(b.build_from_inputs(later, config=CONFIG)) == baseline


def test_label_does_change_when_listing_enters_window() -> None:
    inputs = make_inputs()
    kev = base_kev(inputs)
    ids = _test_month_ids(inputs)
    kev_in = copy.deepcopy(kev)
    kev_in[ids[2]] = {"dateAdded": "2024-04-01"}
    r = b.build_from_inputs(_with_kev(inputs, kev_in), config=CONFIG)
    assert r["report"]["monthly"]["2024-02"]["positives_H180"] == 2
    window_end = b.build_from_inputs(
        _with_kev(inputs, {**kev, ids[2]: {"dateAdded": (date(2024, 2, 29) + timedelta(days=180)).isoformat()}}),
        config=CONFIG,
    )
    assert window_end.get("report")["monthly"]["2024-02"]["positives_H180"] == 2
    just_after = b.build_from_inputs(
        _with_kev(inputs, {**kev, ids[2]: {"dateAdded": (date(2024, 2, 29) + timedelta(days=181)).isoformat()}}),
        config=CONFIG,
    )
    assert just_after["report"]["monthly"]["2024-02"]["positives_H180"] == 1


def test_rejected_at_publication_is_excluded_and_counted() -> None:
    inputs = make_inputs()
    ids = _test_month_ids(inputs)
    history = {k: list(v) for k, v in inputs.history_by_cve.items()}
    pub = next(r for r in inputs.nvd_records if r["cve"]["id"] == ids[0])["cve"]["published"]
    history[ids[0]].append(_event(ids[0], pub, name="CVE Rejected"))
    custom = b.Inputs(inputs.nvd_records, history, {}, OBSERVATION, inputs.source_pins)
    month = b.build_from_inputs(custom, config=CONFIG)["report"]["monthly"]["2024-02"]
    assert month["rejected_at_publication_excluded"] == 1 and month["pool_size"] == 2


def test_guard_missing_publication_baseline() -> None:
    inputs = make_inputs()
    ids = _test_month_ids(inputs)
    history = {k: list(v) for k, v in inputs.history_by_cve.items()}
    del history[ids[0]]
    with pytest.raises(b.BuildHold, match="baseline"):
        b.build_from_inputs(b.Inputs(inputs.nvd_records, history, {}, OBSERVATION, inputs.source_pins), config=CONFIG)


def test_guard_baseline_created_after_publication() -> None:
    inputs = make_inputs()
    ids = _test_month_ids(inputs)
    history = {k: list(v) for k, v in inputs.history_by_cve.items()}
    ev = copy.deepcopy(history[ids[0]][0])
    ev["created"] = "2024-02-28T00:00:00.000"
    history[ids[0]] = [ev]
    with pytest.raises(b.BuildHold, match="baseline"):
        b.build_from_inputs(b.Inputs(inputs.nvd_records, history, {}, OBSERVATION, inputs.source_pins), config=CONFIG)


def test_guard_missing_description() -> None:
    inputs = make_inputs()
    ids = _test_month_ids(inputs)
    history = {k: list(v) for k, v in inputs.history_by_cve.items()}
    ev = copy.deepcopy(history[ids[0]][0])
    ev["details"] = [d for d in ev["details"] if d["type"] != "Description"]
    history[ids[0]] = [ev]
    with pytest.raises(b.BuildHold, match="description"):
        b.build_from_inputs(b.Inputs(inputs.nvd_records, history, {}, OBSERVATION, inputs.source_pins), config=CONFIG)


def test_guard_pool_size() -> None:
    inputs = make_inputs()
    with pytest.raises(b.BuildHold, match="pool size"):
        b.build_from_inputs(inputs, config={**CONFIG, "max_pool": 3})
    with pytest.raises(b.BuildHold, match="only be tightened"):
        b.build_from_inputs(inputs, config={**CONFIG, "max_pool": 7000})


def test_guard_dp_cells() -> None:
    inputs = make_inputs()
    with pytest.raises(b.BuildHold, match="exact-DP guard"):
        b.build_from_inputs(inputs, config={**CONFIG, "max_dp_cells": 5})
    with pytest.raises(b.BuildHold, match="only be tightened"):
        b.build_from_inputs(inputs, config={**CONFIG, "max_dp_cells": 60_000_000})


def test_dp_size_formula() -> None:
    dp = b.dp_size([1.5, 1.5, 3.0, 4.5])
    # scaled 1500,1500,3000,4500 -> gcd 1500 -> 1,1,2,3; total 7; cap floor(0.7)=0
    assert dp["gcd_divisor"] == 1500 and dp["capacity_B"] == 0 and dp["nB_cells"] == 4
    big = b.dp_size([15.0] * 20)
    assert big["capacity_B"] == 2 and big["nB_cells"] == 60


def test_guard_fit_label_not_observed_by_decision_date() -> None:
    # A validation month only five months before test has its label endpoint after D(test).
    with pytest.raises(b.BuildHold, match="fit label endpoint"):
        b.check_fit_label_maturity(["2024-01", "2024-02"], "2024-03")
    assert b.check_fit_label_maturity(["2023-08"], "2024-02") == "2024-02-27"
    # Boundary: endpoint exactly on D is allowed.
    assert b.check_fit_label_maturity(["2024-12"], "2025-06") == "2025-06-29"


def test_guard_test_endpoint_past_kev_snapshot() -> None:
    inputs = make_inputs()
    early = b.Inputs(
        inputs.nvd_records, inputs.history_by_cve, {}, date(2024, 8, 1), inputs.source_pins
    )
    with pytest.raises(b.BuildHold, match="KEV snapshot"):
        b.build_from_inputs(early, config=CONFIG)


def test_guard_schedule_must_fit_inside_first_month() -> None:
    inputs = make_inputs()
    with pytest.raises(b.BuildHold, match="starts before"):
        b.build_from_inputs(inputs, config={**CONFIG, "first_month": "2022-09"})


def test_config_rejects_protocol_fixed_keys() -> None:
    inputs = make_inputs()
    with pytest.raises(b.BuildHold, match="fixed by the protocol"):
        b.build_from_inputs(inputs, config={**CONFIG, "horizon_days": 90})


def test_duplicate_nvd_record_is_a_hold() -> None:
    inputs = make_inputs()
    dup = list(inputs.nvd_records) + [inputs.nvd_records[0]]
    with pytest.raises(b.BuildHold, match="duplicate"):
        b.build_from_inputs(
            b.Inputs(dup, inputs.history_by_cve, {}, OBSERVATION, inputs.source_pins), config=CONFIG
        )


def test_leakage_scan_maps_every_field_and_catches_extras() -> None:
    inputs = make_inputs()
    result = b.build_from_inputs(_with_kev(inputs, base_kev(inputs)), config=CONFIG)
    rows = [i for p in result["pools"].values() for i in p]
    scan = b.leakage_scan(rows)
    assert scan["pass"], scan
    leaky = copy.deepcopy(rows[0])
    leaky["structured_covariates"]["skus"][0]["epss_score"] = 0.5
    bad = b.leakage_scan([leaky])
    assert not bad["pass"] and "structured_covariates.skus[].epss_score" in bad["unmapped_fields"]
    bad_label = copy.deepcopy(rows[0])
    bad_label["uncertainty_targets"]["sku_targets"][0]["kev_date"] = "2030-01-01"
    assert b.leakage_scan([bad_label])["label_violations"] == 1


# --------------------------------------------------------------------------
# Replay cutoff sensitivity (review fix 1)
# --------------------------------------------------------------------------

import textpredopt.adapters.nvd_kev_history as history_module  # noqa: E402
from textpredopt.adapters.nvd_kev_pseudonym_v2 import (  # noqa: E402
    PSEUDONYM_FORM,
    PSEUDONYM_SALT,
    contains_literal_cve,
    pseudonym,
    scrub_text,
)

LEAK_VECTOR = "AV:N/AC:L/PR:N/UI:N/S:C/C:H/I:H/A:H"
LEAK_TEXT = "LEAKED later description"


def _modification(cve_id, created, baseline_events, name="CVE Modified"):
    """An event that changes description, CVSS vector and CWE relative to the baseline."""

    base = {d["type"]: d["newValue"] for d in baseline_events[0]["details"]}
    details = [{"action": "Changed", "type": "Description", "oldValue": base["Description"], "newValue": LEAK_TEXT}]
    if "CVSS V3.1" in base:
        details.append({"action": "Changed", "type": "CVSS V3.1", "oldValue": base["CVSS V3.1"],
                        "newValue": f"Acme {LEAK_VECTOR}"})
    else:
        details.append({"action": "Added", "type": "CVSS V3.1", "newValue": f"Acme {LEAK_VECTOR}"})
    if "CWE" in base:
        details.append({"action": "Changed", "type": "CWE", "oldValue": base["CWE"], "newValue": "Acme CWE-89"})
    else:
        details.append({"action": "Added", "type": "CWE", "newValue": "Acme CWE-89"})
    return _event(cve_id, created, name=name, details=details)


def _published(inputs, cve_id):
    return next(r for r in inputs.nvd_records if r["cve"]["id"] == cve_id)["cve"]["published"]


def _with_events(inputs, when):
    """Append one modification per CVE at the time ``when(pub_string)`` returns."""

    history = {k: list(v) for k, v in inputs.history_by_cve.items()}
    for cve_id, events in history.items():
        events.append(_modification(cve_id, when(_published(inputs, cve_id)), events))
    return b.Inputs(inputs.nvd_records, history, inputs.kev_by_cve, inputs.kev_observation_date, inputs.source_pins)


def _after_one_second(pub):
    dt = datetime.fromisoformat(pub) + timedelta(seconds=1)
    return dt.isoformat(timespec="milliseconds")


def _later_same_day(pub):
    return pub[:10] + "T23:30:00.000"


def _mid_month_before_d(pub):
    return pub[:8] + "28T12:00:00.000"  # every fixture month has a day 28 and every pub is on day 5, 15 or 25


CUTOFF_CASES = {
    "one_second_after_publication": _after_one_second,
    "later_on_publication_day": _later_same_day,
    "mid_month_between_publication_and_D": _mid_month_before_d,
}


@pytest.mark.parametrize("case", sorted(CUTOFF_CASES))
def test_events_after_publication_never_enter_the_replay(case: str) -> None:
    inputs = make_inputs()
    kev = base_kev(inputs)
    baseline = b.canonical_bytes(b.build_from_inputs(_with_kev(inputs, kev), config=CONFIG))
    changed = _with_events(_with_kev(inputs, kev), CUTOFF_CASES[case])
    assert b.canonical_bytes(b.build_from_inputs(changed, config=CONFIG)) == baseline
    text = b.canonical_bytes(b.build_from_inputs(changed, config=CONFIG)).decode()
    assert LEAK_TEXT not in text and "CWE-89" not in text


def test_events_at_or_before_publication_do_enter_the_replay() -> None:
    """Control for the tests above: the same events at pub or pub minus one second are applied."""

    inputs = make_inputs()
    kev = base_kev(inputs)
    at_pub = lambda p: p  # noqa: E731
    before_pub = lambda p: (datetime.fromisoformat(p) - timedelta(seconds=1)).isoformat(timespec="milliseconds")  # noqa: E731
    for when in (at_pub, before_pub):
        changed = _with_events(_with_kev(inputs, kev), when)
        result = b.build_from_inputs(changed, config=CONFIG)
        row = result["pools"]["2024-02"][0]
        assert row["text_docs"][0]["text"] == LEAK_TEXT
        assert row["structured_covariates"]["skus"][0]["cwe_id"] == "CWE-89"
        assert row["structured_covariates"]["skus"][0]["cvss_attack_complexity"] == "LOW"


def test_replay_cutoff_mutations_are_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    """Moving the replay cutoff to end of publication day or to D changes the output bytes."""

    inputs = make_inputs()
    kev = base_kev(inputs)
    original = history_module.reconstruct_as_of

    def end_of_pub_day(events: list[dict[str, Any]], cutoff: Any) -> Any:
        return original(events, cutoff.replace(hour=23, minute=59, second=59, microsecond=999000))

    def decision_date(events: list[dict[str, Any]], cutoff: Any) -> Any:
        end = datetime.combine(b.month_end(b.month_key(cutoff)), datetime.max.time())
        return original(events, end)

    for case, fn in CUTOFF_CASES.items():
        changed = _with_events(_with_kev(inputs, kev), fn)
        baseline = b.canonical_bytes(b.build_from_inputs(changed, config=CONFIG))
        clean = b.canonical_bytes(b.build_from_inputs(_with_kev(inputs, kev), config=CONFIG))
        assert baseline == clean
        for name, mutant in (("end_of_publication_day", end_of_pub_day), ("decision_date", decision_date)):
            with monkeypatch.context() as mp:
                mp.setattr(b, "reconstruct_as_of", mutant)
                mutated = b.canonical_bytes(b.build_from_inputs(changed, config=CONFIG))
            caught = mutated != clean
            if case == "mid_month_between_publication_and_D" and name == "end_of_publication_day":
                assert not caught  # this event lies beyond the mutated cutoff, so only the D mutation sees it
            else:
                assert caught, (case, name)


def test_timezone_aware_history_stamps_are_compared_in_utc() -> None:
    inputs = make_inputs()
    ids = _test_month_ids(inputs)
    pub = _published(inputs, ids[0])  # 2024-02-05T10:00:00.000 UTC
    history = {k: list(v) for k, v in inputs.history_by_cve.items()}
    events = history[ids[0]]
    inside = _modification(ids[0], "2024-02-05T14:00:00+05:00", events)  # 09:00 UTC, before pub
    history[ids[0]] = events + [inside]
    row = b.build_from_inputs(b.Inputs(inputs.nvd_records, history, {}, OBSERVATION, inputs.source_pins), config=CONFIG)
    assert row["pools"]["2024-02"][0]["text_docs"][0]["text"] == LEAK_TEXT
    outside = _modification(ids[0], "2024-02-05T05:30:00-05:00", events)  # 10:30 UTC, after pub; naive 05:30 is before
    history[ids[0]] = events + [outside]
    row = b.build_from_inputs(b.Inputs(inputs.nvd_records, history, {}, OBSERVATION, inputs.source_pins), config=CONFIG)
    assert row["pools"]["2024-02"][0]["text_docs"][0]["text"] != LEAK_TEXT
    assert pub.startswith("2024-02-05T10:00")


def test_publication_late_on_decision_day_is_in_cohort_with_age_zero() -> None:
    inputs = make_inputs()
    ids = _test_month_ids(inputs)
    records = copy.deepcopy(list(inputs.nvd_records))
    history = {k: list(v) for k, v in inputs.history_by_cve.items()}
    late = "2024-02-29T23:59:59.000"
    for r in records:
        if r["cve"]["id"] == ids[2]:
            r["cve"]["published"] = late
    ev = copy.deepcopy(history[ids[2]][0])
    ev["created"] = late
    history[ids[2]] = [ev, _modification(ids[2], "2024-03-01T00:00:00.000", [ev])]
    result = b.build_from_inputs(b.Inputs(records, history, {}, OBSERVATION, inputs.source_pins), config=CONFIG)
    row = next(i for i in result["pools"]["2024-02"] if i["text_docs"][0]["metadata"]["published_date"] == "2024-02-29")
    assert row["structured_covariates"]["skus"][0]["age_days_at_decision"] == 0.0
    assert row["text_docs"][0]["text"] != LEAK_TEXT


# --------------------------------------------------------------------------
# Imprecise history stamps (review fix 6)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("stamp", ["2024-02-06", "2024-02-06 10:00:00", "", None, 20240206])
def test_guard_imprecise_history_created_is_a_hold(stamp: str) -> None:
    inputs = make_inputs()
    ids = _test_month_ids(inputs)
    history = {k: list(v) for k, v in inputs.history_by_cve.items()}
    history[ids[1]] = history[ids[1]] + [_event(ids[1], stamp, name="CVE Modified")]
    with pytest.raises(b.BuildHold, match="created"):
        b.build_from_inputs(b.Inputs(inputs.nvd_records, history, {}, OBSERVATION, inputs.source_pins), config=CONFIG)


# --------------------------------------------------------------------------
# CVE identifier pseudonymization (review fix 4)
# --------------------------------------------------------------------------

def test_pseudonym_is_deterministic_keyed_and_well_formed() -> None:
    a = pseudonym("CVE-0000-202412345")
    assert a == pseudonym("cve-0000-202412345") == pseudonym(" CVE-0000-202412345 ")
    assert PSEUDONYM_FORM.match(a) and "CVE" not in a
    assert a != pseudonym("CVE-0000-202412346")
    assert a != pseudonym("CVE-0000-202412345", salt="another salt")
    assert pseudonym("CVE-0000-202412345") == "VID-" + __import__("hmac").new(
        PSEUDONYM_SALT.encode(), b"CVE-0000-202412345", "sha256").hexdigest()[:16]


def test_scrub_text_rewrites_every_literal_identifier_to_its_own_pseudonym() -> None:
    text = "Fixes CVE-0000-20231234 and cve-0000-202456789; also CVE‑0000‑20213156 and CVE 0000 202011111. See CVE-0000-20231234 again."
    out, n = scrub_text(text)
    assert n == 5 and not contains_literal_cve(out) and "CVE-" not in out
    assert out.count(pseudonym("CVE-0000-20231234")) == 2
    assert pseudonym("CVE-0000-202456789") in out and pseudonym("CVE-0000-20213156") in out
    assert scrub_text("No identifier here, CVE-ish 2024 text, CVE-0000-123 short.")[1] == 0


def test_scrub_text_catches_identifiers_glued_to_neighbouring_text() -> None:
    # NVD product tables run cells together: "...30.1.1AnyCVE-0000-202541233 6.8".
    out, n = scrub_text("Avi Load Balancer30.1.1AnyCVE-0000-202541233 6.8 and xCVE-0000-20241234567890y")
    assert n == 2 and not contains_literal_cve(out) and "CVE-" not in out
    assert out.startswith("Avi Load Balancer30.1.1Any" + pseudonym("CVE-0000-202541233"))


def test_instances_carry_only_pseudonyms_and_scrubbed_text() -> None:
    inputs = make_inputs()
    ids = _test_month_ids(inputs)
    history = {k: list(v) for k, v in inputs.history_by_cve.items()}
    ev = copy.deepcopy(history[ids[0]][0])
    for d in ev["details"]:
        if d["type"] == "Description":
            d["newValue"] = f"Variant of CVE-0000-202144228 in {ids[0]} gateway, unlike cve-0000-20220001."
    history[ids[0]] = [ev]
    result = b.build_from_inputs(
        b.Inputs(inputs.nvd_records, history, base_kev(inputs), OBSERVATION, inputs.source_pins), config=CONFIG
    )
    rows = [i for p in result["pools"].values() for i in p]
    blob = json.dumps(rows)
    assert not contains_literal_cve(blob) and "CVE-0000-2023" not in blob
    first = next(i for i in result["pools"]["2024-02"] if pseudonym(ids[0]) in i["instance_id"])
    pid = pseudonym(ids[0])
    assert first["structured_covariates"]["skus"][0]["sku_id"] == pid
    assert first["uncertainty_targets"]["sku_targets"][0]["sku_id"] == pid
    assert first["optimization_metadata"]["sku_params"][0]["sku_id"] == pid
    assert first["text_docs"][0]["metadata"]["cve_id"] == pid and first["text_docs"][0]["doc_id"].startswith(pid)
    assert pseudonym("CVE-0000-202144228") in first["text_docs"][0]["text"]
    assert first["text_docs"][0]["text"].count(pid) == 1
    report = result["report"]["pseudonymization"]
    assert report["rows_with_literal_cve_in_text"] == 1 and report["literal_cve_ids_rewritten_in_text"] == 3
    assert report["salt"] == PSEUDONYM_SALT
    assert set(result["pseudonym_owner"].values()) >= {ids[0]}
    assert b.leakage_scan(rows)["pass"]


def test_leakage_scan_flags_a_literal_cve_identifier() -> None:
    inputs = make_inputs()
    result = b.build_from_inputs(_with_kev(inputs, base_kev(inputs)), config=CONFIG)
    row = copy.deepcopy(result["pools"]["2024-02"][0])
    row["text_docs"][0]["text"] += " see CVE-0000-20240001"
    scan = b.leakage_scan([row])
    assert scan["rows_with_literal_cve_identifier"] == 1 and not scan["pass"]


def test_pseudonym_collision_is_a_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    inputs = make_inputs()
    monkeypatch.setattr(b, "pseudonym", lambda cve_id: "VID-0000000000000000")
    with pytest.raises(b.BuildHold, match="collision"):
        b.build_from_inputs(inputs, config=CONFIG)
