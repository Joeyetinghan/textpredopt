"""Inventory ground-truth extraction: feature hashes of the archived seed-seven records and the cohort lists."""

import json
import re
from pathlib import Path

import pytest

from textpredopt.experiments.inventory_control import (
    CONFIRMATION_SEEDS,
    PRIMARY_SEEDS,
    public_decision_inputs,
)
from textpredopt.harness.providers import build_provider
from textpredopt.harness.schemas import Instance
from textpredopt.pipeline._io import digest, json_text
from textpredopt.representations.inventory_parsed import ParsedInventory, parsed_features

ROOT = Path(__file__).resolve().parents[1]
# Hashes of the feature rows of seed 7, split test_id, recorded by the archived runs. The 23-field hash
# is the one stored in the shuffle-control unit result, the other two come from the same parser.
FULL_HASH = "e77bd39612c144f43be201370d73d01c19a2419e27981a2a9dbbf7ac165f1909"
TEN_HASH = "cd1933745fb773a992a98ec1d5e7b8f10f4c41b2c6577d207f0fbdce7346f2e7"
SHUFFLE_0_HASH = "552f0bb73dffaa78b98b2da79b51c16c436e183bc6eae2bbe8e891e1def58493"


@pytest.fixture(scope="module")
def rows() -> list[Instance]:
    path = ROOT / "configs/dataset/demandshift_inventory_v2.yaml"
    return build_provider(json.loads(path.read_text(encoding="utf-8"))).build("test_id", seed=7)


def _joined(features) -> str:
    return digest("".join(json_text(f) for f in features).encode())


def test_ten_and_23_field_features_match_archived_hashes(rows: list[Instance]) -> None:
    full = [parsed_features(r.text_docs, indicators=True) for r in rows]
    ten = [parsed_features(r.text_docs, indicators=False) for r in rows]
    assert _joined(full) == FULL_HASH
    assert _joined(ten) == TEN_HASH
    assert len(full[0]["parse_meta"]) == 13
    assert "parse_meta" not in ten[0] and ten[0]["confidence"] == 0.0


def test_shuffle_permutes_whole_records_within_the_split(rows: list[Instance]) -> None:
    shuffled = ParsedInventory([rows], seed=7, indicators=True, permutation=0)
    assert _joined([shuffled.extract(r).features for r in rows]) == SHUFFLE_0_HASH
    with pytest.raises(ValueError):
        ParsedInventory([rows], seed=7, indicators=True, permutation=5)


def test_unknown_brief_type_is_rejected(rows: list[Instance]) -> None:
    from dataclasses import replace

    with pytest.raises(ValueError):
        parsed_features([replace(rows[0].text_docs[0], doc_type="memo")], indicators=False)


def test_public_decision_inputs_add_economics_and_hash_linear_ids(rows: list[Instance]) -> None:
    linear = public_decision_inputs(rows[:2], "linear", 7)
    boosted = public_decision_inputs(rows[:2], "boosted", 7)
    assert linear[0].instance_id.startswith("demandshift_inventory_v2_public_decision_inputs_v1::s07::test_id::")
    assert boosted[0].instance_id.endswith(rows[0].instance_id)
    assert "public_decision_capacity" in linear[0].structured_covariates["context"]
    assert {"public_sell_price", "public_unit_cost", "public_salvage_value"} <= set(linear[0].structured_covariates["skus"][0])


def test_cohorts_match_the_data_document() -> None:
    text = (ROOT / "docs/DATA.md").read_text(encoding="utf-8")
    block = text.split("### Additional Inventory confirmation seeds")[1].split("```text")[1].split("```")[0]
    assert tuple(int(n) for n in re.findall(r"\d+", block)) == CONFIRMATION_SEEDS
    assert len(set(CONFIRMATION_SEEDS)) == 32 and not set(CONFIRMATION_SEEDS) & set(PRIMARY_SEEDS)
    assert PRIMARY_SEEDS == tuple(range(7, 39))
