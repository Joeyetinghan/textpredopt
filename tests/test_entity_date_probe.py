"""Offline checks for the entity-and-date-only pretraining-leakage probe.

These tests never touch a network: every hosted call goes through
``FakeHostedClient``, a stand-in that records the prompt it was asked to send
and returns a fixed, schema-valid reply. They pin the two properties B11 (the
conformance check in ``conformance/checks.py``) relies on: the probe's
rendered prompt carries no document text, and its extraction-cache identity
never collides with the wrapped extractor's.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.representations.base import build_extractor
from textpredopt.representations.cache import CacheStore
from textpredopt.representations.cyber_llm_json import cyber_risk_template
from textpredopt.representations.entity_date_probe import (
    resolve_instance_field,
)

SENTINEL = "ZZZ_ONLY_IN_THE_DOCUMENT_TEXT_ZZZ"

PROBE_CONFIG: dict[str, Any] = {
    "extractor": "entity_date_probe",
    "extractor_id": "entity_date_probe_cyber_llm_json_ollama_qwen25_3b_test",
    "schema_version": "cyberactwait_v1",
    "entity_fields": [{"label": "CVE", "field": "structured_covariates.skus[].sku_id"}],
    "anchor_field": "structured_covariates.context.anchor_date",
    "anchor_label": "Decision date",
    "wrapped_extractor": {
        "extractor": "cyber_llm_json",
        "extractor_id": "cyber_llm_json_ollama_qwen25_3b_probed_internal_test",
        "schema_version": "cyberactwait_v1",
        "provider": "ollama",
        "model": "qwen2.5:3b",
        "temperature": 0.0,
        "prompt_version": "v1",
        "timeout_seconds": 300,
    },
}

WRAPPED_CONFIG: dict[str, Any] = dict(PROBE_CONFIG["wrapped_extractor"])


class FakeHostedClient:
    """Hosted client stand-in that records prompts and never calls a network."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def extract_json(
        self, *, prompt: str, schema: dict[str, Any], model: str, temperature: float
    ) -> dict[str, Any]:
        del schema, model, temperature
        self.prompts.append(prompt)
        return cyber_risk_template()


def _cyber_instance(
    *, instance_id: str, cve_id: str, anchor_date: str, text: str
) -> Instance:
    return Instance(
        instance_id=instance_id,
        split="test_id",
        text_docs=[
            TextDocument(
                doc_id=f"{cve_id}-nvd-description",
                doc_type="cve_description",
                text=text,
                metadata={"cve_id": cve_id},
            )
        ],
        structured_covariates={
            "context": {"anchor_date": anchor_date},
            "skus": [{"sku_id": cve_id}],
        },
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )


def test_resolve_instance_field_flattens_a_list_and_reads_a_scalar() -> None:
    payload = {
        "structured_covariates": {
            "context": {"anchor_date": "2015-03-04"},
            "skus": [{"sku_id": "CVE-0000-20150001"}, {"sku_id": "CVE-0000-20150002"}],
        }
    }

    assert resolve_instance_field(payload, "structured_covariates.skus[].sku_id") == [
        "CVE-0000-20150001",
        "CVE-0000-20150002",
    ]
    assert resolve_instance_field(
        payload, "structured_covariates.context.anchor_date"
    ) == ["2015-03-04"]


def test_probe_prompt_carries_entity_and_date_but_no_document_text(tmp_path: Path) -> None:
    """The probe's rendered prompt has the facts and none of the text."""

    instance = _cyber_instance(
        instance_id="cyberactwait::CVE-0000-20150001::2015-03-04",
        cve_id="CVE-0000-20150001",
        anchor_date="2015-03-04",
        text=f"An attacker can exploit this remotely. {SENTINEL}",
    )

    wrapped_client = FakeHostedClient()
    wrapped = build_extractor(
        WRAPPED_CONFIG, cache_store=CacheStore(tmp_path / "wrapped"), client=wrapped_client
    )
    wrapped.extract(instance)
    assert SENTINEL in wrapped_client.prompts[0]

    probe_client = FakeHostedClient()
    probe = build_extractor(
        PROBE_CONFIG, cache_store=CacheStore(tmp_path / "probe"), client=probe_client
    )
    probe.extract(instance)

    assert len(probe_client.prompts) == 1
    probe_prompt = probe_client.prompts[0]
    assert SENTINEL not in probe_prompt
    assert "An attacker" not in probe_prompt
    assert "CVE-0000-20150001" in probe_prompt
    assert "2015-03-04" in probe_prompt


def test_probe_cache_key_differs_from_the_wrapped_extractor(tmp_path: Path) -> None:
    """A probe and its wrapped extractor must never share a cache entry."""

    instance = _cyber_instance(
        instance_id="cyberactwait::CVE-0000-20150001::2015-03-04",
        cve_id="CVE-0000-20150001",
        anchor_date="2015-03-04",
        text="An attacker can exploit this remotely.",
    )

    wrapped = build_extractor(
        WRAPPED_CONFIG, cache_store=CacheStore(tmp_path / "wrapped"), client=FakeHostedClient()
    )
    probe = build_extractor(
        PROBE_CONFIG, cache_store=CacheStore(tmp_path / "probe"), client=FakeHostedClient()
    )

    wrapped_record = wrapped.extract(instance)
    probe_record = probe.extract(instance)

    assert probe_record.cache_key != wrapped_record.cache_key
    assert probe.cache_identity(instance)["extractor"] != wrapped.cache_identity(instance)[
        "extractor"
    ]


def test_probe_cache_key_changes_when_the_anchor_date_changes() -> None:
    """The cache identity must move with the declared anchor field."""

    probe = build_extractor(
        PROBE_CONFIG, cache_store=CacheStore(mode="off"), client=FakeHostedClient()
    )
    first = _cyber_instance(
        instance_id="cyberactwait::CVE-0000-20150001::2015-03-04",
        cve_id="CVE-0000-20150001",
        anchor_date="2015-03-04",
        text="An attacker can exploit this remotely.",
    )
    second = _cyber_instance(
        instance_id="cyberactwait::CVE-0000-20150001::2015-03-11",
        cve_id="CVE-0000-20150001",
        anchor_date="2015-03-11",
        text="An attacker can exploit this remotely.",
    )

    assert probe.cache_key(first) != probe.cache_key(second)


def test_probe_rejects_a_wrapped_extractor_without_a_schema() -> None:
    """Only LLM JSON extractors can be wrapped; a schema-less one is refused."""

    config = dict(PROBE_CONFIG)
    config["wrapped_extractor"] = {
        "extractor": "structured_only",
        "extractor_id": "structured_only_test",
        "schema_version": "cyberactwait_v1",
    }
    with pytest.raises(ValueError, match="entity_date_probe requires a wrapped"):
        build_extractor(config, client=FakeHostedClient())


def test_probe_uses_a_shared_cache_store_with_the_wrapped_extractor() -> None:
    """Both arms read and write the same on-disk cache, only under distinct keys."""

    shared_cache = CacheStore(mode="off")
    probe = build_extractor(PROBE_CONFIG, cache_store=shared_cache, client=FakeHostedClient())

    assert probe.cache_store is shared_cache
    assert probe.wrapped_extractor.cache_store is shared_cache
