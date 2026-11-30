"""Tests for the CyberPatch monthly rolling-origin materialization.

The corpus is generated rather than committed: a rolling design needs many
months of CVEs to have anything to roll over, and a generator states the
construction the assertions rely on more clearly than a large JSON blob would.
The generated records and their change history follow the shape the live NVD
APIs return, verified against them in
``tests/test_cyber_asof_reconstruction.py``.
"""

from __future__ import annotations

import calendar
import importlib.util
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from pytest import MonkeyPatch

HORIZON_DAYS = 30
OBSERVATION_DATE = "2024-09-30"
MONTHS = [f"2024-{month:02d}" for month in range(1, 9)]
CVES_PER_MONTH = 6
VECTOR = "AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
EXPLOITED_PHRASE = "This flaw is being actively exploited against internet-facing hosts."


def _materializer_module() -> ModuleType:
    """Load the rolling materializer without requiring scripts to be a package."""

    script_path = Path("scripts/materialize_cyberpatch_rolling.py")
    spec = importlib.util.spec_from_file_location("cyberpatch_rolling", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _identifier(month: str, index: int) -> str:
    year, month_number = month.split("-")
    return f"CVE-0000-{year}{int(month_number) * 100 + index + 1000:05d}"


def _published(month: str, index: int) -> str:
    day = min(2 + index * 3, calendar.monthrange(*(int(part) for part in month.split("-")))[1])
    return f"{month}-{day:02d}T09:00:00.000"


def write_corpus(root: Path) -> dict[str, str]:
    """Write a synthetic NVD, change-history and KEV corpus under ``root``.

    Every CVE carries an initial event at its publication timestamp, as NVD has
    emitted since November 2023. One CVE a month names exploitation in the text
    the CNA published, and one a month has that sentence appended after the
    anchor so the reconstruction has something to strip.
    """

    records: list[dict[str, object]] = []
    changes: list[dict[str, object]] = []
    kev: list[dict[str, str]] = []
    for month in MONTHS:
        for index in range(CVES_PER_MONTH):
            cve_id = _identifier(month, index)
            published = _published(month, index)
            anchor = date.fromisoformat(published[:10])
            base = f"Product {cve_id} mishandles a request and allows remote code execution."
            names_exploitation_at_anchor = index == 0
            amended_after_anchor = index == 1
            anchor_text = (
                f"{base} {EXPLOITED_PHRASE}" if names_exploitation_at_anchor else base
            )
            snapshot_text = (
                f"{base} {EXPLOITED_PHRASE}"
                if names_exploitation_at_anchor or amended_after_anchor
                else base
            )
            records.append(
                {
                    "cve": {
                        "id": cve_id,
                        "published": published,
                        "lastModified": "2024-09-01T00:00:00.000",
                        "vulnStatus": "Analyzed",
                        "descriptions": [{"lang": "en", "value": snapshot_text}],
                        "metrics": {
                            "cvssMetricV31": [
                                {
                                    "cvssData": {
                                        "version": "3.1",
                                        "vectorString": f"CVSS:3.1/{VECTOR}",
                                        "baseScore": 9.8,
                                        "attackVector": "NETWORK",
                                        "attackComplexity": "LOW",
                                        "privilegesRequired": "NONE",
                                        "userInteraction": "NONE",
                                    }
                                }
                            ]
                        },
                        "weaknesses": [
                            {"description": [{"lang": "en", "value": "CWE-77"}]}
                        ],
                    }
                }
            )
            changes.append(
                {
                    "change": {
                        "cveId": cve_id,
                        "eventName": "New CVE Received",
                        "cveChangeId": f"{cve_id}-initial",
                        "sourceIdentifier": "cna@example.test",
                        "created": published,
                        "details": [
                            {"action": "Added", "type": "Description", "newValue": anchor_text},
                            {"action": "Added", "type": "CWE", "newValue": "Vendor CWE-77"},
                            {
                                "action": "Added",
                                "type": "CVSS V3.1",
                                "newValue": f"Vendor {VECTOR}",
                            },
                        ],
                    }
                }
            )
            if amended_after_anchor:
                changes.append(
                    {
                        "change": {
                            "cveId": cve_id,
                            "eventName": "CVE Modified",
                            "cveChangeId": f"{cve_id}-amended",
                            "sourceIdentifier": "nvd@example.test",
                            "created": (
                                f"{(anchor + timedelta(days=40)).isoformat()}T12:00:00.000"
                            ),
                            "details": [
                                {
                                    "action": "Changed",
                                    "type": "Description",
                                    "oldValue": anchor_text,
                                    "newValue": snapshot_text,
                                }
                            ],
                        }
                    }
                )
            # One CVE a month is listed inside its own horizon, and one is
            # listed long after it, so every origin has both classes.
            if index == 2:
                kev.append(
                    {
                        "cveID": cve_id,
                        "dateAdded": (anchor + timedelta(days=10)).isoformat(),
                        "vendorProject": "Vendor",
                        "product": "Product",
                        "vulnerabilityName": f"{cve_id} exploited",
                        "shortDescription": "Exploited.",
                        "requiredAction": "Apply updates.",
                        "dueDate": (anchor + timedelta(days=31)).isoformat(),
                    }
                )
            if index == 3:
                kev.append(
                    {
                        "cveID": cve_id,
                        "dateAdded": (anchor + timedelta(days=120)).isoformat(),
                        "vendorProject": "Vendor",
                        "product": "Product",
                        "vulnerabilityName": f"{cve_id} exploited late",
                        "shortDescription": "Exploited later.",
                        "requiredAction": "Apply updates.",
                        "dueDate": (anchor + timedelta(days=141)).isoformat(),
                    }
                )

    root.mkdir(parents=True, exist_ok=True)
    paths = {
        "nvd_path": root / "nvd_recent.json",
        "change_history_path": root / "nvd_change_history.json",
        "kev_path": root / "known_exploited_vulnerabilities.json",
    }
    paths["nvd_path"].write_text(
        json.dumps({"vulnerabilities": records}), encoding="utf-8"
    )
    paths["change_history_path"].write_text(
        json.dumps({"cveChanges": changes}), encoding="utf-8"
    )
    paths["kev_path"].write_text(
        json.dumps(
            {
                "title": "CISA Catalog of Known Exploited Vulnerabilities",
                "dateReleased": f"{OBSERVATION_DATE}T00:00:00.000Z",
                "count": len(kev),
                "vulnerabilities": kev,
            }
        ),
        encoding="utf-8",
    )
    return {key: str(value) for key, value in paths.items()}


def build_config(paths: dict[str, str], **overrides: object) -> dict[str, object]:
    """Return a three-origin build config over the synthetic corpus."""

    config: dict[str, object] = {
        "provider": "cyber_act_wait",
        "dataset_id": "cyberpatch_knapsack_rolling_tiny",
        "split_sizes": {
            "train": 0,
            "val": 0,
            "test_id": 0,
            "test_ood_style": 0,
            "test_ood_regime": 0,
        },
        "label_type": "kev_within_horizon",
        "horizon_days": HORIZON_DAYS,
        "label_observation_date": OBSERVATION_DATE,
        "as_of_reconstruction": True,
        "text_provenance": "anchor_reconstructed",
        "rolling_origins": 3,
        "rolling_train_window_months": 2,
        "rolling_validation_window_months": 1,
        "minimum_decision_events_per_origin": 4,
        "train_instances_per_origin": None,
        "val_instances_per_origin": None,
        "test_instances_per_origin": None,
        **paths,
    }
    config.update(overrides)
    return config


@pytest.fixture(name="rolling")
def _rolling(tmp_path: Path) -> tuple[ModuleType, dict[str, object], Path]:
    """Materialize three rolling origins over the synthetic corpus."""

    materializer = _materializer_module()
    paths = write_corpus(tmp_path / "staged")
    output_dir = tmp_path / "rolling"
    manifest = materializer.materialize(
        build_config(paths), output_dir=output_dir, seed_start=13, origins=3
    )
    return materializer, manifest, output_dir


def _origin_manifest(output_dir: Path, seed: int) -> dict[str, object]:
    return json.loads((output_dir / f"s{seed}" / "manifest.json").read_text(encoding="utf-8"))


def _rows(output_dir: Path, seed: int, split: str) -> list[dict[str, object]]:
    path = output_dir / f"s{seed}" / "instances" / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_origins_are_the_last_eligible_months_one_directory_each(rolling: tuple[ModuleType, dict[str, object], Path]) -> None:
    """Ten origins on the real corpus; three here, chosen by the calendar."""

    _, manifest, output_dir = rolling
    rolling_block = manifest["rolling_origins"]

    assert rolling_block["origin_months"] == ["2024-06", "2024-07", "2024-08"]
    assert rolling_block["count"] == 3
    assert [row["seed"] for row in rolling_block["seed_to_origin"]] == [13, 14, 15]
    assert sorted(path.name for path in output_dir.glob("s*")) == ["s13", "s14", "s15"]
    for seed, month in zip((13, 14, 15), rolling_block["origin_months"]):
        assert _origin_manifest(output_dir, seed)["rolling_origin"]["origin_month"] == month


def test_decision_events_are_disjoint_across_origins(rolling: tuple[ModuleType, dict[str, object], Path]) -> None:
    """B10 fails on shared instances; disjoint months make sharing impossible."""

    _, manifest, output_dir = rolling
    drawn: list[str] = []
    for seed, month in zip((13, 14, 15), ("2024-06", "2024-07", "2024-08")):
        rows = _rows(output_dir, seed, "test_id")
        assert rows, f"origin s{seed} has no decision events"
        anchors = {row["structured_covariates"]["context"]["anchor_date"][:7] for row in rows}
        assert anchors == {month}
        drawn.extend(row["instance_id"] for row in rows)

    assert len(drawn) == len(set(drawn))
    assert manifest["seed_independence"]["distinct_instance_fraction"] == 1.0
    assert manifest["seed_independence"]["drawn_instances"] == len(drawn)


def test_each_origin_is_chronological_and_declares_a_future_test_split(rolling: tuple[ModuleType, dict[str, object], Path]) -> None:
    """Training and validation end before the origin month begins."""

    _, _, output_dir = rolling
    for seed in (13, 14, 15):
        manifest = _origin_manifest(output_dir, seed)
        ranges = manifest["split_ranges"]
        assert ranges["train"]["max_anchor_date"] < ranges["val"]["min_anchor_date"]
        assert ranges["val"]["max_anchor_date"] < ranges["test_id"]["min_anchor_date"]
        assert manifest["split_semantics"]["test_id"] == "test_future"
        assert manifest["split_counts"]["test_ood_style"] == 0
        assert manifest["split_counts"]["test_ood_regime"] == 0
        origin = manifest["rolling_origin"]
        assert origin["train_start_month"] < origin["validation_start_month"]
        assert origin["validation_end_month"] < origin["origin_start_date"][:7]


def test_labels_are_censored_at_each_origins_own_horizon(rolling: tuple[ModuleType, dict[str, object], Path]) -> None:
    """No KEV listing later than the origin's observation date reaches it."""

    _, _, output_dir = rolling
    for seed, month in zip((13, 14, 15), ("2024-06", "2024-07", "2024-08")):
        year, month_number = (int(part) for part in month.split("-"))
        expected = (
            date(year, month_number, calendar.monthrange(year, month_number)[1])
            + timedelta(days=HORIZON_DAYS)
        ).isoformat()
        manifest = _origin_manifest(output_dir, seed)
        assert manifest["rolling_origin"]["label_observation_date"] == expected
        for split in ("train", "val", "test_id"):
            for row in _rows(output_dir, seed, split):
                target = row["uncertainty_targets"]["sku_targets"][0]
                assert row["structured_covariates"]["context"][
                    "label_observation_date"
                ] == expected
                if target["kev_date"] is not None:
                    assert target["kev_date"] <= expected
                anchor = date.fromisoformat(target["target_start"])
                if target["realized_risk_event"] == 1:
                    listed = date.fromisoformat(target["kev_date"])
                    assert anchor < listed <= anchor + timedelta(days=HORIZON_DAYS)


def test_a_listing_after_the_observation_date_is_not_a_positive() -> None:
    """The censoring rule itself, applied to a listing nobody could have seen."""

    materializer = _materializer_module()
    instance = SimpleNamespace(
        structured_covariates={"context": {"anchor_date": "2024-06-10"}, "skus": []},
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": "CVE-0000-202411111",
                    "realized_demand": 1.0,
                    "realized_risk_event": 1,
                    "kev_date": "2024-07-05",
                    "target_start": "2024-06-10",
                    "target_end": "2024-07-10",
                    "oracle_quantiles": {"q10": 1.0, "q50": 1.0, "q90": 1.0},
                }
            ]
        },
        optimization_metadata={"kev_catalogue_date": "2024-07-05"},
    )

    materializer.apply_origin_censoring(
        instance, horizon_days=HORIZON_DAYS, observation_date=date(2024, 6, 30)
    )
    target = instance.uncertainty_targets["sku_targets"][0]

    assert target["realized_risk_event"] == 0
    assert target["kev_date"] is None
    assert target["oracle_quantiles"] == {"q10": 0.0, "q50": 0.0, "q90": 0.0}

    materializer.apply_origin_censoring(
        instance, horizon_days=HORIZON_DAYS, observation_date=date(2024, 7, 31)
    )
    target = instance.uncertainty_targets["sku_targets"][0]

    assert target["realized_risk_event"] == 1
    assert target["kev_date"] == "2024-07-05"


def test_instances_are_reconstructed_as_of_their_anchor(rolling: tuple[ModuleType, dict[str, object], Path]) -> None:
    """A post-anchor amendment must not survive into the materialized text."""

    _, manifest, output_dir = rolling
    amended = [
        row
        for seed in (13, 14, 15)
        for split in ("train", "val", "test_id")
        for row in _rows(output_dir, seed, split)
        if row["structured_covariates"]["skus"][0]["sku_id"].endswith("01")
    ]

    assert amended, "the synthetic corpus should contain an amended description"
    for row in amended:
        assert EXPLOITED_PHRASE not in row["text_docs"][0]["text"]
        assert row["text_docs"][0]["metadata"]["text_provenance"] == "anchor_reconstructed"
    assert manifest["provider_metadata"]["as_of_reconstruction"] is True
    assert manifest["provider_metadata"]["description_differs_from_snapshot"] == len(MONTHS)


def test_exploitation_naming_is_counted_once_per_cve_without_a_label_filter(
    rolling: tuple[ModuleType, dict[str, object], Path],
) -> None:
    """One CVE a month names exploitation in the text the CNA published."""

    _, manifest, output_dir = rolling
    exploitation = manifest["exploitation_naming"]
    written = {
        row["instance_id"]
        for seed in (13, 14, 15)
        for split in ("train", "val", "test_id")
        for row in _rows(output_dir, seed, split)
    }
    naming = {
        row["instance_id"]
        for seed in (13, 14, 15)
        for split in ("train", "val", "test_id")
        for row in _rows(output_dir, seed, split)
        if EXPLOITED_PHRASE in row["text_docs"][0]["text"]
    }

    assert exploitation["distinct_instances"] == len(written)
    assert exploitation["descriptions_naming_exploitation"] == len(naming)
    assert len(naming) > 0
    labels = {
        row["uncertainty_targets"]["sku_targets"][0]["realized_risk_event"]
        for seed in (13, 14, 15)
        for split in ("train", "val", "test_id")
        for row in _rows(output_dir, seed, split)
        if row["instance_id"] in naming
    }
    assert labels == {0}, "the count must not be conditioned on the label"


def test_every_instance_carries_its_origin_month_as_the_budget_coupling_key(
    rolling: tuple[ModuleType, dict[str, object], Path],
) -> None:
    """One month is one patch budget, so the coupling key is that month."""

    _, _, output_dir = rolling
    for seed in (13, 14, 15):
        for split in ("train", "val", "test_id"):
            for row in _rows(output_dir, seed, split):
                anchor = row["structured_covariates"]["context"]["anchor_date"]
                assert row["optimization_metadata"]["coupling_key"] == anchor[:7]


def test_a_month_below_the_declared_minimum_is_not_an_origin(tmp_path: Path) -> None:
    """A2 needs ten origins each carrying the declared decision-event count."""

    materializer = _materializer_module()
    paths = write_corpus(tmp_path / "staged")
    with pytest.raises(RuntimeError, match="rolling origins"):
        materializer.materialize(
            build_config(paths, minimum_decision_events_per_origin=CVES_PER_MONTH + 1),
            output_dir=tmp_path / "rolling",
            seed_start=13,
            origins=3,
        )


def test_more_origins_than_the_corpus_supports_fails_loudly(tmp_path: Path) -> None:
    """A short corpus must not silently produce fewer origins than declared."""

    materializer = _materializer_module()
    paths = write_corpus(tmp_path / "staged")
    with pytest.raises(RuntimeError, match="only 5 calendar months"):
        materializer.materialize(
            build_config(paths),
            output_dir=tmp_path / "rolling",
            seed_start=13,
            origins=6,
        )


def test_manifests_record_no_absolute_path(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """Neither the top-level manifest nor an origin's may leak a local layout."""

    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    materializer = _materializer_module()
    paths = write_corpus(tmp_path / "staged")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "materialize_cyberpatch_rolling.py",
            "--dataset-config",
            str(tmp_path / "build.json"),
            "--output-dir",
            "${TEXTPREDOPT_DATA}/rolling",
            "--seed-start",
            "13",
            "--origins",
            "3",
        ],
    )
    (tmp_path / "build.json").write_text(json.dumps(build_config(paths)), encoding="utf-8")

    materializer.main()

    output_dir = tmp_path / "rolling"

    def assert_path_free(value: object) -> None:
        if isinstance(value, str):
            assert not value.startswith("/"), value
            assert str(tmp_path) not in value, value
        elif isinstance(value, dict):
            for item in value.values():
                assert_path_free(item)
        elif isinstance(value, list):
            for item in value:
                assert_path_free(item)

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert_path_free(manifest)
    assert manifest["output_dir"] == "${TEXTPREDOPT_DATA}/rolling"
    assert manifest["dataset_config_path"] == "${TEXTPREDOPT_DATA}/build.json"
    for seed in (13, 14, 15):
        origin_manifest = _origin_manifest(output_dir, seed)
        assert_path_free(origin_manifest)
        assert origin_manifest["output_dir"] == f"${{TEXTPREDOPT_DATA}}/rolling/s{seed}"


def test_month_helpers_walk_the_calendar(rolling: tuple[ModuleType, dict[str, object], Path]) -> None:
    """Origin selection is calendar arithmetic, so it is tested as such."""

    materializer, _, _ = rolling

    assert materializer.month_key(date(2024, 2, 29)) == "2024-02"
    assert materializer.month_end("2024-02") == date(2024, 2, 29)
    assert materializer.month_start("2024-02") == date(2024, 2, 1)
    assert materializer.shift_month("2024-01", -1) == "2023-12"
    assert materializer.shift_month("2024-12", 1) == "2025-01"
    assert materializer.shift_month("2024-06", -13) == "2023-05"


def test_the_fitting_label_lookahead_is_measured_not_hidden(rolling: tuple[ModuleType, dict[str, object], Path]) -> None:
    """Censoring at the origin's horizon admits labels the origin lacked."""

    _, _, output_dir = rolling
    for seed in (13, 14, 15):
        integrity = _origin_manifest(output_dir, seed)["rolling_integrity"]
        assert integrity["fitting_rows"] > 0
        assert 0 <= integrity["fitting_labels_observed_after_origin_anchor"] <= (
            integrity["fitting_rows"]
        )
        assert integrity["fitting_label_lookahead_fraction"] is not None
        assert integrity["duplicate_instance_ids"] == 0


def test_generated_history_matches_the_published_timestamp() -> None:
    """The generator's initial events must sit exactly on the anchor."""

    from textpredopt.adapters.nvd_kev_history import parse_history_timestamp

    published = _published("2024-03", 2)
    assert parse_history_timestamp(published) == datetime(2024, 3, 8, 9, 0)


BUILD_CONFIG_PATH = Path("configs/dataset/cyberpatch_knapsack_rolling_build.yaml")
RUNTIME_CONFIG_PATH = Path("configs/dataset/cyberpatch_knapsack_rolling.yaml")
OPTIMIZER_CONFIG_PATH = Path("configs/optimizer/cyberpatch_budget_knapsack.yaml")


def _config(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_committed_configs_declare_one_rolling_design() -> None:
    """The build recipe and the runtime config must not drift apart."""

    build = _config(BUILD_CONFIG_PATH)
    runtime = _config(RUNTIME_CONFIG_PATH)

    assert build["provider"] == "cyber_act_wait"
    assert runtime["provider"] == "materialized_instances"
    assert build["dataset_id"] == runtime["dataset_id"] == "cyberpatch_knapsack_rolling"
    for key in (
        "horizon_days",
        "text_provenance",
        "selection_strategy",
        "rolling_origins",
        "rolling_seed_start",
        "rolling_train_window_months",
        "rolling_validation_window_months",
        "minimum_decision_events_per_origin",
        "split_semantics",
        "budget_fraction",
    ):
        assert build[key] == runtime[key], key
    assert runtime["split_semantics"]["test_id"] == "test_future"
    assert "{seed}" in runtime["instances_dir"]
    assert "{seed}" in runtime["source_manifest"]
    assert build["as_of_reconstruction"] is True
    assert build["text_provenance"] == "anchor_reconstructed"
    assert build["change_history_path"].endswith("nvd_change_history.json")


def test_the_budget_fraction_the_dataset_declares_is_the_one_the_optimizer_uses() -> None:
    """``budget_fraction`` is a policy property, so the optimizer config owns it.

    The dataset configs record the same number because the per-origin block
    sizes were chosen for that budget. A test rather than a comment keeps the
    two from drifting.
    """

    optimizer = _config(OPTIMIZER_CONFIG_PATH)

    assert optimizer["optimizer"] == "budget_knapsack"
    assert _config(BUILD_CONFIG_PATH)["budget_fraction"] == optimizer["budget_fraction"]
    assert _config(RUNTIME_CONFIG_PATH)["budget_fraction"] == optimizer["budget_fraction"]


def test_the_declared_corpus_window_can_hold_the_declared_origins() -> None:
    """Ten origins, twelve training months and one validation month must fit."""

    build = _config(BUILD_CONFIG_PATH)
    materializer = _materializer_module()
    last_origin = materializer.month_key(
        date.fromisoformat(str(build["label_observation_date"]))
        - timedelta(days=int(build["horizon_days"]))
        - timedelta(days=31)
    )
    history_months = (
        int(build["rolling_train_window_months"])
        + int(build["rolling_validation_window_months"])
    )
    first_needed = materializer.shift_month(
        last_origin, -(int(build["rolling_origins"]) - 1 + history_months)
    )

    assert first_needed >= materializer.month_key(
        date.fromisoformat(str(build["min_publish_date"]))
    ), (
        f"the corpus floor {build['min_publish_date']} is later than the first month "
        f"{first_needed} the declared rolling window needs"
    )
    assert int(build["test_instances_per_origin"]) >= int(
        build["minimum_decision_events_per_origin"]
    )
