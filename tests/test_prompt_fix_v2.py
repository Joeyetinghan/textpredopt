"""Opt-in ``prompt_fix_v2`` template revision (display-only fixes).

F1: TimeMMD (fuel purchase timing) prompts show purchase-timing cost names
instead of the CyberPatch names.  F2: the DemandShift extraction instruction
carries the "Use only the provided text" sentence.  Default renders must stay
byte-identical to the published prompts (golden digests below were taken from
the code at HEAD before the revision was added).
"""

from __future__ import annotations

import hashlib

import pytest

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.prediction.direct import render_direct_prompt
from textpredopt.representations.prompt_core import (
    inventory_json_prompt_template,
    task_json_prompt,
    task_json_prompt_template,
)

REVISION = "prompt_fix_v2"
VERSIONS = ("evidence_neutral_v1", "v1")
TASKS = ("timemmd_energy", "cyberpatch", "demandshift_inventory")
MODES = ("prediction_only", "decision_aware")

OLD_TO_NEW = {
    "loss_if_exploited": "loss_if_price_rises",
    "patch_cost": "prebuy_cost",
    "residual_loss_if_patched": "residual_loss_if_prebought",
}
SENTENCE = "Use only the provided text, not outside knowledge. "

GOLDEN: dict[str, str] = {
    "cyberpatch|evidence_neutral_v1|decision_aware|direct": "aa9abffc6dba6da0ea84f883b12679a348b1c9ec090cebdfc1c1a3a27f3b2546",
    "cyberpatch|evidence_neutral_v1|decision_aware|extract": "1a9ae5d52c1ca8d563fb7d51d39987c5dcb4876d532db50146e88067ae25a58a",
    "cyberpatch|evidence_neutral_v1|decision_aware|template": "b684e0ed47bbba80d9507beab6ba0ab43be300d92c4e746b192c5be7f27a7a92",
    "cyberpatch|evidence_neutral_v1|prediction_only|direct": "22085f1b68a182042d0e35d6634c66728793f13fe20a54695bf56d48525758c3",
    "cyberpatch|evidence_neutral_v1|prediction_only|extract": "61ecc087af723656f7a79bdc8abcd71b3a82bc3b68f880b14ce2aacaa8ed7dea",
    "cyberpatch|evidence_neutral_v1|prediction_only|template": "522d2222cf7366813beeca19986386058c1a0c81999d13d4be7c11d06af7eeaf",
    "cyberpatch|v1|decision_aware|direct": "f9f1cd93fc1e763abef07f4d3960f88c3d7c03accd9b0b3db15684d877fd8547",
    "cyberpatch|v1|decision_aware|extract": "ec7e7007622ef00b89fa6e02b8aee00e09e1364f0e369accb6f51632505fdf2e",
    "cyberpatch|v1|decision_aware|template": "5b82d705ae31480a4e64c96267409e633e9d9fe0a46eeaecb6153b723804fcff",
    "cyberpatch|v1|prediction_only|direct": "ea7e1472052524722809e8c006efff2171799b28e88a7ecf08a82f84cfc1fa9b",
    "cyberpatch|v1|prediction_only|extract": "366533560a60897d71faffb89342fb43cfb471041ba3187fc88989a92285f4b6",
    "cyberpatch|v1|prediction_only|template": "6c1409a600a24b02ab48a013e7f9689fbb03e914fa32511d01ba43594c7fe7e4",
    "demandshift_inventory|evidence_neutral_v1|decision_aware|direct": "fce048451bd71902dd7856db01155bdd7bfd26834712ebd324a85a63a534c37b",
    "demandshift_inventory|evidence_neutral_v1|decision_aware|extract": "07d15eaf628445af26fa39f0b8fc34882bee964c2b2fa63984d5e1ef533ec2b4",
    "demandshift_inventory|evidence_neutral_v1|decision_aware|template": "206df465bf97a38890c69ac5e616e41197c269878250a932c4e6b136ffdf316b",
    "demandshift_inventory|evidence_neutral_v1|prediction_only|direct": "0c52cfd929b86586b24a2535f320883f21d8ffb36f8d3446d872ae2a624cbd6c",
    "demandshift_inventory|evidence_neutral_v1|prediction_only|extract": "1034ab64adf2d75aa524ae10552dac59a61996a786522c502ffb414a89c092b8",
    "demandshift_inventory|evidence_neutral_v1|prediction_only|template": "20228033d39919b4aa40a3f62c1765ae0fc2fceb89c6905779504361b9bf9c66",
    "demandshift_inventory|v1|decision_aware|direct": "519ac30989313423be434229d033047645210798f9dd1f004265f60f158211a1",
    "demandshift_inventory|v1|decision_aware|extract": "0e7a2c1487838234330ba4fcbb61af767d8bbd17c31b9f81104dfb9779c96b54",
    "demandshift_inventory|v1|decision_aware|template": "c75212d0c18b12c2b5fb2565f12caecda4822ac0c66872fee41e95c5fe8365b5",
    "demandshift_inventory|v1|prediction_only|direct": "6b29801a094e738546eef20987f5c07933c9f57ddc3d078231cc3f549329daaf",
    "demandshift_inventory|v1|prediction_only|extract": "691948fce66dc4e4903be757471e292c4073ff977d156f57ee72b1a8173fe87f",
    "demandshift_inventory|v1|prediction_only|template": "0170c74031a52f682b260c226cdb5f8fc3c623ad509f0bb66680cc2a58ffb06a",
    "timemmd_energy|evidence_neutral_v1|decision_aware|direct": "e5fcc107968e9f5f4b2e3480b67635951cbd7b9506bf680906ebaca6d579fe46",
    "timemmd_energy|evidence_neutral_v1|decision_aware|extract": "2decb8c2c8ee21c7c416fa596fd8ada5641a313283f1e6acf8b708d612db627e",
    "timemmd_energy|evidence_neutral_v1|decision_aware|template": "a4d51fa97f81de226d3b8a72a0334d0330640d8ce792e8ffabf4d05216c01e35",
    "timemmd_energy|evidence_neutral_v1|prediction_only|direct": "3be8cb7d7b13c3b4d785ea09dd8274b3dbfdb0931747d65a2879ffe69c34a020",
    "timemmd_energy|evidence_neutral_v1|prediction_only|extract": "a5125ea23cc70d66c8e6cdd4aff34e2bd498ddcb49fe2ca33b898210f7c5bafe",
    "timemmd_energy|evidence_neutral_v1|prediction_only|template": "fee40405b2a6caeb24c13ab43672c8fd2d858dee5cbb3bb909423bd0a3b31a45",
    "timemmd_energy|v1|decision_aware|direct": "cc52b7c1e2e9c0cfbc0014f1980b9fe53ff7aab8b3833628fba37710f89fba16",
    "timemmd_energy|v1|decision_aware|extract": "4bb192e5c0550febb529f47c1cda6418f2e3d746871e59d3789ba52cfe14be43",
    "timemmd_energy|v1|decision_aware|template": "4a6d6c8cfdce67ba848b2f55433cda7d684fd4bc3977fb17c5b776433ab44d54",
    "timemmd_energy|v1|prediction_only|direct": "73df1bb30831d3fad7b08448887c50b05ad0564970ebb73156c6ea3002592abd",
    "timemmd_energy|v1|prediction_only|extract": "c8df7275789bdacec96012139785b30f29dd52c404be1e1db936a2f21b94e21f",
    "timemmd_energy|v1|prediction_only|template": "3dc028145c6e027b86dcc46100376e6e5caca2fe2ff7978845597a5f4019e374",
}


def _instance(task: str) -> Instance:
    sku = {
        "patch_cost": 17.5,
        "wait_cost": 0.0,
        "loss_if_exploited": 55.25,
        "residual_loss_if_patched": 2.75,
    }
    metadata = {
        "sku_params": [
            {"sku_id": "a", **sku},
            {"sku_id": "b", **{k: v + 1 for k, v in sku.items()}},
        ],
        "capacity": 4.0,
        "budget_fraction": 0.5,
        "oracle_quantiles": {"q50": 1.0},
    }
    if task == "demandshift_inventory":
        metadata["sku_params"] = [
            {"sku_id": "a", "sell_price": 5.0, "unit_cost": 2.0, "salvage_value": 1.0},
            {"sku_id": "b", "sell_price": 6.0, "unit_cost": 3.0, "salvage_value": 1.5},
        ]
    context = {
        "task_type": task,
        "anchor_date": "2025-01-01",
        "horizon_weeks": 4,
        "horizon_days": 30,
        "region": "NE",
        "season_week": 2,
        "demand_scale": 1.0,
    }
    return Instance(
        instance_id=f"fx-{task}",
        split="test_id",
        text_docs=[
            TextDocument(
                doc_id="d",
                doc_type="note",
                text="anchor-valid note",
                metadata={"source": "src", "cve_id": "CVE-2099-0001"},
            )
        ],
        structured_covariates={
            "context": context,
            "skus": [{"sku_id": "a", "price": 2.0, "base_demand": 3.0, "cvss_base_score": 7.0},
                     {"sku_id": "b", "price": 2.5, "base_demand": 3.5, "cvss_base_score": 8.0}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {"sku_id": "a", "realized_demand": 1.0},
                {"sku_id": "b", "realized_demand": 2.0},
            ]
        },
        optimization_metadata=metadata,
    )


def _render(task: str, version: str, mode: str) -> dict[str, str]:
    instance = _instance(task)
    schema = {"__SCHEMA__": 1}
    return {
        "extract": task_json_prompt(
            task=task, instance=instance, json_schema=schema,
            prompt_version=version, prompt_mode=mode,
        ),
        "template": task_json_prompt_template(
            task=task, json_schema=schema, prompt_version=version, prompt_mode=mode,
        ),
        "direct": render_direct_prompt(
            task=task, instance=instance, prompt_version=version, prompt_mode=mode,
        ),
    }


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _all(suffix: str = "") -> dict[str, str]:
    out: dict[str, str] = {}
    for task in TASKS:
        for version in VERSIONS:
            for mode in MODES:
                for kind, text in _render(task, version + suffix, mode).items():
                    out[f"{task}|{version}|{mode}|{kind}"] = text
    return out


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_default_renders_are_byte_identical(key: str) -> None:
    task, version, mode, kind = key.split("|")
    assert _digest(_render(task, version, mode)[kind]) == GOLDEN[key]


def test_default_timemmd_still_uses_old_names() -> None:
    text = _render("timemmd_energy", "evidence_neutral_v1", "prediction_only")["extract"]
    assert "loss_if_exploited" in text and "loss_if_price_rises" not in text


def _normalize(text: str, task: str, version: str) -> str:
    text = text.replace(f"{version}+{REVISION}", version)
    for old, new in OLD_TO_NEW.items():
        text = text.replace(new, old)
    return text


def test_timemmd_revision_only_renames_three_keys() -> None:
    base = _all()
    rev = _all("+" + REVISION)
    for key, old_text in base.items():
        task, version, _mode, kind = key.split("|")
        new_text = rev[key]
        if task == "timemmd_energy":
            if kind != "template":  # the static template carries no inputs
                assert "loss_if_price_rises" in new_text
                assert "loss_if_exploited" not in new_text
                assert "prebuy_cost" in new_text and "wait_cost" in new_text
            assert new_text != old_text
            assert _normalize(new_text, task, version) == old_text, key


def test_cyberpatch_identical_under_both_revisions() -> None:
    base = _all()
    rev = _all("+" + REVISION)
    for key, old_text in base.items():
        task, version, _mode, kind = key.split("|")
        if task == "cyberpatch":
            assert _normalize(rev[key], task, version) == old_text, key
            if kind != "template":
                assert "loss_if_exploited" in rev[key]


def test_demandshift_revision_adds_one_sentence() -> None:
    base = _all()
    rev = _all("+" + REVISION)
    for key, old_text in base.items():
        task, version, _mode, kind = key.split("|")
        if task != "demandshift_inventory":
            continue
        new_text = rev[key]
        if kind == "direct":
            assert _normalize(new_text, task, version) == old_text
            continue
        assert SENTENCE in new_text and SENTENCE not in old_text
        assert _normalize(new_text, task, version).replace(SENTENCE, "", 1) == old_text, key


def test_other_tasks_instructions_unchanged_in_timemmd() -> None:
    # TimeMMD already carries its own use-only-text sentence; F2 must not add another.
    text = _render("timemmd_energy", "v1+" + REVISION, "prediction_only")["extract"]
    assert SENTENCE not in text


def test_revision_id_reaches_prompt_and_template_hash() -> None:
    schema = {"__SCHEMA__": 1}
    old = inventory_json_prompt_template(json_schema=schema, prompt_version="v1")
    new = inventory_json_prompt_template(json_schema=schema, prompt_version="v1+" + REVISION)
    assert f"Prompt version: v1+{REVISION}." in new
    assert _digest(old) != _digest(new)
    direct = _render("timemmd_energy", "v1+" + REVISION, "decision_aware")["direct"]
    assert f"Prompt version: v1+{REVISION}." in direct


def test_registered_setting_survives_suffix() -> None:
    text = _render("timemmd_energy", "evidence_neutral_v1+" + REVISION, "prediction_only")
    for body in text.values():
        assert "Registered prompt setting: evidence_neutral_v1." in body
