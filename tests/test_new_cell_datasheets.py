"""Guard the CyberPatch and Amazon Assortment datasheets against drift.

This module checks two parts of their datasheets:

1. Both datasheets exist and carry the section headings the other task
   datasheets in this repository use (``tasks/stocknet_portfolio/datasheet.md``
   is the model both were written against).
2. Every numeric claim either datasheet attributes to a staged manifest
   actually matches that manifest.

Part 2 only runs when the corresponding corpus is staged locally under
``${TEXTPREDOPT_DATA}`` (default ``data``, matching every other real-data
build script in this repository): neither corpus is committed, so a clone
without the staged data skips those checks rather than failing on missing
files. The datasheets also describe diagnostics that were measured outside
the staged manifests, such as the 2024-03-01 CVSS/CWE drift sample.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CYBERPATCH_DATASHEET = REPO_ROOT / "tasks" / "cyberpatch_knapsack" / "datasheet.md"
AMAZON_DATASHEET = REPO_ROOT / "tasks" / "amazon_assortment" / "datasheet.md"

REQUIRED_HEADING_PATTERNS = (
    re.compile(r"^# Datasheet: .+"),
    re.compile(r"^## Summary$"),
    re.compile(r"^## .*Licensing.*$"),
    re.compile(r"^## .*(Source|Construction).*$", re.IGNORECASE),
    re.compile(r"^## Known limitations$"),
)


def _data_root() -> Path:
    """Return the staged-data root, matching every other build script's default."""

    return Path(os.environ.get("TEXTPREDOPT_DATA", "data"))


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalized(text: str) -> str:
    """Collapse whitespace runs to one space.

    A prose line wrap in the markdown source must not break a substring
    check against text that reads as one phrase.
    """

    return re.sub(r"\s+", " ", text)


def _table_rows(text: str, header_marker: str) -> list[list[str]]:
    """Return a markdown table's data rows as lists of trimmed cell strings.

    ``header_marker`` must be a substring of the table's header line, unique
    within the document. The header line and the ``---`` divider line beneath
    it are skipped; collection stops at the first line that is not a
    ``|``-delimited table row.
    """

    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if header_marker in line)
    rows: list[list[str]] = []
    for line in lines[start + 2 :]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            break
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        rows.append(cells)
    assert rows, f"No table rows found after header containing {header_marker!r}"
    return rows


def _int(cell: str) -> int:
    return int(cell.replace(",", ""))


def _pct(cell: str) -> float:
    return float(cell.rstrip("%"))


# --------------------------------------------------------------------------
# Structural checks: both files exist and carry the required shape.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("path", [CYBERPATCH_DATASHEET, AMAZON_DATASHEET])
def test_datasheet_exists(path: Path) -> None:
    assert path.is_file(), f"Missing datasheet: {path}"


@pytest.mark.parametrize("path", [CYBERPATCH_DATASHEET, AMAZON_DATASHEET])
def test_datasheet_has_required_headings(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    missing = [
        pattern.pattern
        for pattern in REQUIRED_HEADING_PATTERNS
        if not any(pattern.match(line) for line in lines)
    ]
    assert not missing, f"{path} is missing required heading pattern(s): {missing}"


def test_cyberpatch_datasheet_identifies_the_historical_rolling_protocol() -> None:
    """Keep the ten-origin rolling build distinct from monthly paper inputs."""

    text = CYBERPATCH_DATASHEET.read_text(encoding="utf-8")
    assert "ten monthly" in text
    assert "historical `cyberpatch_knapsack_rolling_multiseed`" in text
    assert "## Stage the paper protocol" in text


def test_amazon_datasheet_identifies_the_rolling_protocol() -> None:
    """Describe the chronological splits and link to the staging guide."""

    text = AMAZON_DATASHEET.read_text(encoding="utf-8")
    assert "Ten test periods total" in text
    assert "../../docs/DATA.md#retail-amazon-reviews-2023-appliances" in text


# --------------------------------------------------------------------------
# CyberPatch: every manifest-attributed number in the datasheet must match
# the staged manifest it is attributed to.
# --------------------------------------------------------------------------

def _cyberpatch_root() -> Path:
    return _data_root() / "cyberpatch" / "cyberpatch_knapsack_rolling"


def _cyberpatch_manifest() -> dict | None:
    manifest_path = _cyberpatch_root() / "manifest.json"
    if not manifest_path.is_file():
        return None
    return _load_json(manifest_path)


def _require_cyberpatch_manifest() -> dict:
    manifest = _cyberpatch_manifest()
    if manifest is None:
        pytest.skip(
            "CyberPatch corpus not staged under "
            f"{_cyberpatch_root()}; set TEXTPREDOPT_DATA to verify against it."
        )
    return manifest


def test_cyberpatch_exploitation_naming_matches_manifest() -> None:
    manifest = _require_cyberpatch_manifest()
    text = CYBERPATCH_DATASHEET.read_text(encoding="utf-8")
    match = re.search(r"\*\*(\d[\d,]*) of (\d[\d,]*) distinct instances", text)
    assert match, "Datasheet does not state the exploitation-naming headline figure"
    naming = manifest["exploitation_naming"]
    assert _int(match.group(1)) == naming["descriptions_naming_exploitation"]
    assert _int(match.group(2)) == naming["distinct_instances"]


def test_cyberpatch_seed_independence_matches_manifest() -> None:
    manifest = _require_cyberpatch_manifest()
    text = CYBERPATCH_DATASHEET.read_text(encoding="utf-8")
    independence = manifest["seed_independence"]
    assert independence["distinct_instance_fraction"] == 1.0
    assert "distinct_instance_fraction = 1.0" in text
    assert f"{independence['drawn_instances']:,}" in text


def test_cyberpatch_provider_metadata_drift_table_matches_manifest() -> None:
    manifest = _require_cyberpatch_manifest()
    provider_metadata = manifest["provider_metadata"]
    eligible = provider_metadata["eligible_candidates"]
    rows = _table_rows(
        CYBERPATCH_DATASHEET.read_text(encoding="utf-8"),
        "what differs between the anchor and the 2026-09 crawl",
    )
    expected_order = [
        "cvss_differs_from_snapshot",
        "cwe_differs_from_snapshot",
        "description_differs_from_snapshot",
        "missing_cvss_at_anchor",
        "missing_cwe_at_anchor",
    ]
    assert len(rows) == len(expected_order)
    for row, field in zip(rows, expected_order):
        _label, count_cell, share_cell = row
        expected_count = provider_metadata[field]
        assert _int(count_cell) == expected_count, (field, row)
        assert _pct(share_cell) == pytest.approx(
            100.0 * expected_count / eligible, abs=0.05
        ), (field, row)


def test_cyberpatch_origin_anchor_ranges_match_manifest() -> None:
    manifest = _require_cyberpatch_manifest()
    origins = {
        origin["seed"]: origin
        for origin in manifest["rolling_origins"]["seed_to_origin"]
    }
    rows = _table_rows(
        CYBERPATCH_DATASHEET.read_text(encoding="utf-8"),
        "test period (seed) | month | anchor date range",
    )
    assert len(rows) == 10
    for seed_cell, month_cell, range_cell in rows:
        seed = int(seed_cell.lstrip("s"))
        origin = origins[seed]
        assert month_cell == origin["origin_month"]
        start, end = [part.strip() for part in range_cell.split("..")]
        assert start == origin["origin_start_date"]
        assert end == origin["origin_end_date"]


def test_cyberpatch_origin_test_id_table_matches_per_origin_manifests() -> None:
    _require_cyberpatch_manifest()
    rows = _table_rows(
        CYBERPATCH_DATASHEET.read_text(encoding="utf-8"),
        "test_id positives | test_id rate",
    )
    assert len(rows) == 10
    for seed_cell, month_cell, positives_cell, rate_cell, exploit_cell in rows:
        seed = int(seed_cell.lstrip("s"))
        origin_manifest = _load_json(_cyberpatch_root() / f"s{seed}" / "manifest.json")
        test_id = origin_manifest["split_ranges"]["test_id"]
        assert month_cell == origin_manifest["rolling_origin"]["origin_month"]
        positives, count = (int(part) for part in positives_cell.split(" / "))
        assert positives == test_id["positives"]
        assert count == test_id["count"]
        assert _pct(rate_cell) == pytest.approx(100.0 * test_id["positive_rate"], abs=0.01)
        assert _int(exploit_cell) == test_id["exploitation_naming_descriptions"]


# --------------------------------------------------------------------------
# Amazon assortment: every manifest-attributed number must match the staged
# manifest it is attributed to.
# --------------------------------------------------------------------------

def _amazon_root() -> Path:
    root = _data_root()
    documented = root / "amazon_assortment_rolling"
    if (documented / "manifest.json").is_file():
        return documented
    return root / "amazon_reviews" / "amazon_assortment_rolling"


def _amazon_manifest() -> dict | None:
    manifest_path = _amazon_root() / "manifest.json"
    if not manifest_path.is_file():
        return None
    return _load_json(manifest_path)


def _require_amazon_manifest() -> dict:
    manifest = _amazon_manifest()
    if manifest is None:
        pytest.skip(
            "Stage the Amazon assortment corpus in amazon_assortment_rolling or "
            "amazon_reviews/amazon_assortment_rolling under TEXTPREDOPT_DATA "
            "(default data) to verify the datasheet."
        )
    return manifest


def test_amazon_totals_match_manifest() -> None:
    manifest = _require_amazon_manifest()
    text = _normalized(AMAZON_DATASHEET.read_text(encoding="utf-8"))
    assert f"{manifest['total_instances']:,} materialized instances" in text
    assert f"{manifest['distinct_test_instances']:,} test instances are distinct" in text


def test_amazon_origin_table_matches_manifest() -> None:
    manifest = _require_amazon_manifest()
    origins = {
        origin["seed"]: origin
        for origin in manifest["rolling_origins"]["seed_to_origin"]
    }
    rows = _table_rows(
        AMAZON_DATASHEET.read_text(encoding="utf-8"),
        "| test period | seed | anchor | train window",
    )
    assert len(rows) == 10
    for row in rows:
        (
            quarter_cell,
            seed_cell,
            anchor_cell,
            train_window_cell,
            val_cell,
            groups_cell,
            dropped_cell,
            test_rows_cell,
            group_size_cell,
            cardinality_cell,
        ) = row
        seed = int(seed_cell)
        origin = origins[seed]
        assert quarter_cell == origin["target_quarter"]
        assert anchor_cell == origin["anchor_date"]
        train_start, train_end = [part.strip() for part in train_window_cell.split("..")]
        assert [train_start, train_end] == origin["train_window"]
        assert val_cell == origin["validation_window"][0]
        assert _int(groups_cell) == origin["groups"]
        assert _int(dropped_cell) == origin["groups_dropped_below_min_size"]
        assert _int(test_rows_cell) == origin["test_instances"]
        group_size_min, group_size_med, group_size_max = (
            int(part) for part in group_size_cell.split(" / ")
        )
        assert group_size_min == origin["group_size"]["min"]
        assert group_size_med == origin["group_size"]["median"]
        assert group_size_max == origin["group_size"]["max"]
        k_min, k_med, k_max = (int(part) for part in cardinality_cell.split(" / "))
        assert k_min == origin["cardinality"]["min"]
        assert k_med == origin["cardinality"]["median"]
        assert k_max == origin["cardinality"]["max"]


def test_amazon_cap_statistics_match_2020q2_manifest() -> None:
    _require_amazon_manifest()
    origin_manifest = _load_json(_amazon_root() / "s22" / "manifest.json")
    pool = origin_manifest["provider_metadata"]["split_pools"]["test_id"]
    text = _normalized(AMAZON_DATASHEET.read_text(encoding="utf-8"))
    assert f"{pool['candidates_eligible']:,} item-quarters passed eligibility" in text
    assert f"{pool['items_without_group_key']} belonged to no family" in text
    assert (
        f"{pool['candidates_dropped_with_small_group']} sat in a family too small"
        in text
    )
    assert f"cap set aside {pool['candidates_dropped_by_cap']:,} more" in text
    assert f"{pool['candidates_kept']} reached the decision" in text


def test_amazon_price_imputation_range_matches_manifests() -> None:
    _require_amazon_manifest()
    s13 = _load_json(_amazon_root() / "s13" / "manifest.json")["provider_metadata"]
    s22 = _load_json(_amazon_root() / "s22" / "manifest.json")["provider_metadata"]
    earliest_share = 100.0 * s13["price_imputed"] / s13["instances"]
    latest_share = 100.0 * s22["price_imputed"] / s22["instances"]
    text = _normalized(AMAZON_DATASHEET.read_text(encoding="utf-8"))
    match = re.search(
        r"ranges from (\d+\.\d)% on the earliest test period .*"
        r" to (\d+\.\d)% on the latest",
        text,
    )
    assert match, "Datasheet does not state the price-imputation range as expected"
    assert float(match.group(1)) == pytest.approx(earliest_share, abs=0.05)
    assert float(match.group(2)) == pytest.approx(latest_share, abs=0.05)
