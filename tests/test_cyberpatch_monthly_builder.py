"""Exercise public Patch staging, monthly selection, and Direct replay offline."""

from __future__ import annotations

import csv
import json
from datetime import timedelta
from hashlib import sha256
from pathlib import Path

import pytest

from scripts.materialize_cyberpatch_monthly import main
from test_pipeline import _schema_example
from textpredopt.pipeline._io import json_rows, write_jsonl
from textpredopt.pipeline.build import build_requests
from textpredopt.pipeline.evaluate import direct_counts, evaluate
from textpredopt.pipeline.patch_inputs import PatchMonth, patch_periods
from textpredopt.pipeline.periods import MaterializedPeriod
from textpredopt.pipeline.replies import Replies
from textpredopt.prediction.direct import direct_row_ids
from textpredopt.prediction.capacity_protocol import month_end, origin_schedule
from textpredopt.tools.cyberpatch_decision_builder_v2 import FIRST_MONTH, LAST_COMPLETE_MONTH, month_range


@pytest.fixture
def monthly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PatchMonth:
    """Stage a complete tiny crawl with publication events and KEV outcomes."""
    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    source = tmp_path / "cyberpatch"
    source.mkdir()
    records, changes, kev = [], {}, []
    for month in month_range(FIRST_MONTH, LAST_COMPLETE_MONTH):
        for index in range(20 if month == "2025-06" else 2):
            item = f"CVE-0000-2023{len(records) + 1000:04}"
            published = f"{month}-10T12:00:00.000"
            records.append({"cve": {"id": item, "published": published}})
            changes[item] = [{"cveId": item, "eventName": "New CVE Received", "created": published,
                              "details": [{"action": "Added", "type": "Description",
                                           "newValue": f"Synthetic case {index} in an example component."}]}]
            if index == 0:
                kev.append({"cveID": item, "dateAdded": (month_end(month) + timedelta(days=1)).isoformat()})
    inputs = {
        "nvd_recent.json": json.dumps({"vulnerabilities": records}),
        "nvd_change_history.json": json.dumps({"changes": changes}),
        "known_exploited_vulnerabilities.json": json.dumps({
            "dateReleased": "2026-09-30T00:00:00.000Z", "vulnerabilities": kev,
        }),
        "epss_anchor_scores.csv": "cve,date,epss,percentile\n",
    }
    pins = {}
    for name, payload in inputs.items():
        data = payload.encode()
        (source / name).write_bytes(data)
        pins[name] = {"bytes": len(data), "sha256": sha256(data).hexdigest()}
    snapshot = {"files": pins, "nvd_record_limit": 200000,
                "nvd_publication_window": {"start": "2023-12-01", "end": "2026-03-04"}}
    (source / "manifest.json").write_text(json.dumps(snapshot))
    assert main([]) == 0
    return patch_periods(tmp_path / "cyberpatch_monthly", [13])[0]


def test_monthly_build_is_label_free_and_runs_paper_evaluation(monthly: PatchMonth, tmp_path: Path) -> None:
    manifest = json.loads((monthly.directory / "execution-manifest-v5.json").read_text())
    assert manifest["settings"]["budget_fraction"] == 0.01
    assert len(manifest["pins"]["decision_inputs"]) == 27
    rows = list(json_rows(monthly.directory / "decision-inputs-v1/inputs-2025-06.jsonl"))
    assert all("uncertainty_targets" not in row for row in rows)
    assert "CVE-0000-2023" not in json.dumps(rows)
    assert len(manifest["origin_schedules"]["2025-06"]["forward_folds"]) == 5
    assert sum(monthly.events.values()) == 1
    output = tmp_path / "scores.csv"
    assert evaluate([monthly], methods=("notext", "tfidf"), families=("linear",),
                    output=output, work=tmp_path / "work") == 2


def test_january_and_february_refits_keep_reply_keys_for_mature_cohorts(monthly: PatchMonth, tmp_path: Path) -> None:
    """Run both late refits with newly mature training rows and one bad test reply each."""
    seeds = [20, 21]
    origins = patch_periods(monthly.directory, seeds)
    assert [origin.unit for origin in origins] == ["2026-01", "2026-02"]
    for origin in origins:
        assert monthly.unit in origin_schedule(origin.unit)["final_train_months"]
    bundle, response = tmp_path / "requests.jsonl", tmp_path / "replies.jsonl"
    cohorts = patch_periods(monthly.directory, seeds, for_build=True)
    build_requests(cohorts, model="gemma_e2b", methods=("pred",), output=bundle)
    requests = list(json_rows(bundle))
    assert any(member[:2] == [monthly.unit, "test_id"] for row in requests for member in row["members"])
    failed = {next(row["id"] for row in requests if row["members"][0][:2] == [origin.unit, "test_id"])
              for origin in origins}
    write_jsonl(response, ({"id": row["id"], "status": "invalid_json", "raw_output": None}
                           if row["id"] in failed else
                           {"id": row["id"], "status": "ok", "raw_output": _schema_example(row["schema"])}
                           for row in requests))
    output = tmp_path / "refits.csv"
    assert evaluate(origins, methods=("notext", "pred"), families=("linear",),
                    model="gemma_e2b", replies=Replies(bundle, response),
                    output=output, work=tmp_path / "work") == 4
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert all(row["loss"] and row["regret"] for row in rows)
    for row in rows:
        if row["method"] == "Gemma-E2B-Pred":
            assert (row["usable_count"], row["fallback_count"], row["neutral_feature_count"]) == ("1", "0", "1")


@pytest.mark.parametrize("monthly_path", [False, True])
@pytest.mark.parametrize("failed", [1, 2, 20])
def test_direct_fallback_scores_all_periods_on_both_patch_paths(
    monthly: PatchMonth, tmp_path: Path, monthly_path: bool, failed: int,
) -> None:
    period: PatchMonth | MaterializedPeriod
    if monthly_path:
        period = monthly
    else:
        plan = origin_schedule(monthly.unit)
        split_months = {"train": plan["fit_months"][0], "val": plan["fit_months"][-1], "test_id": monthly.unit}
        for split, month in split_months.items():
            cohort = PatchMonth(monthly.directory, month)
            rows = []
            for instance in cohort.labeled(cohort.split):
                row = instance.to_dict()
                row["split"] = split
                row["optimization_metadata"]["optimizer_type"] = "budget_knapsack"
                row["optimization_metadata"]["budget_fraction"] = 0.1
                rows.append(row)
            write_jsonl(tmp_path / f"{split}.jsonl", rows)
        period = MaterializedPeriod("cyberpatch", monthly.unit, 13, tmp_path)

    bundle, reply_path = tmp_path / "requests.jsonl", tmp_path / "replies.jsonl"
    assert build_requests([period], model="gemma_e2b", methods=("direct",), output=bundle) >= 20
    requests = list(json_rows(bundle))
    test_ids = [row["id"] for row in requests if row["members"][0][1] == "test_id"]
    unavailable = set(test_ids[:failed])
    # The archived Direct schema lists no row IDs, so each reply names the IDs from its instance.
    instances = {instance.instance_id: instance
                 for split in {row["members"][0][1] for row in requests} for instance in period.features(split)}
    # An unavailable reply is an explicit terminal result, as the batch collector writes it.
    write_jsonl(reply_path, ({"id": row["id"], "status": "missing_execution", "raw_output": None}
                             if row["id"] in unavailable else
                             {"id": row["id"], "status": "ok",
                              "raw_output": {"predictions": [
                                  {"sku_id": sku_id, "probability": 0.5}
                                  for sku_id in direct_row_ids(instances[row["members"][0][2]])]}}
                             for row in requests))
    output = tmp_path / "direct.csv"
    assert evaluate([period], methods=("notext", "direct"), families=("linear",), model="gemma_e2b",
                    replies=Replies(bundle, reply_path), output=output, work=tmp_path / "work") == 2
    with output.open(newline="") as stream:
        baseline, row = csv.DictReader(stream)
    assert int(row["usable_count"]) == 20 - failed
    assert int(row["fallback_count"]) == failed
    assert "gate" not in row
    assert row["loss"] and row["regret"]
    if failed == 20:
        assert float(row["loss"]) == pytest.approx(float(baseline["loss"]))
        assert float(row["regret"]) == pytest.approx(float(baseline["regret"]))


@pytest.mark.parametrize(("total", "failed"), [(0, 0), (-1, 0), (20, -1), (20, 21)])
def test_direct_counts_reject_invalid_counts(total: int, failed: int) -> None:
    with pytest.raises(ValueError, match="Invalid Direct forecast counts"):
        direct_counts(total, failed)
