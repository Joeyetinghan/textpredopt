"""Tests for the cybersecurity lexicon extractor."""

from __future__ import annotations

from textpredopt.benchmark.schemas import Instance, TextDocument
from textpredopt.extraction.cyber_lexicon import CyberLexiconExtractor


def _instance(text: str) -> Instance:
    return Instance(
        instance_id="i",
        split="test_id",
        text_docs=[TextDocument(doc_id="d", text=text, doc_type="cve_description")],
        structured_covariates={"context": {}, "skus": [{"sku_id": "CVE-0000-20231234"}]},
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": "CVE-0000-20231234",
                    "realized_demand": 0.0,
                    "oracle_quantiles": {"q10": 0.0, "q50": 0.0, "q90": 0.0},
                }
            ]
        },
        optimization_metadata={"sku_params": []},
    )


def test_cyber_lexicon_detects_remote_code_execution() -> None:
    record = CyberLexiconExtractor(extractor_id="cyber", schema_version="v1").extract(
        _instance("remote unauthenticated code execution")
    )
    assert record.features["mentions_remote"] == 1.0
    assert record.features["mentions_unauthenticated"] == 1.0
    assert record.features["mentions_code_execution"] == 1.0


def test_cyber_lexicon_detects_privilege_escalation() -> None:
    record = CyberLexiconExtractor(extractor_id="cyber", schema_version="v1").extract(
        _instance("local privilege escalation")
    )
    assert record.features["mentions_privilege_escalation"] == 1.0


def test_cyber_lexicon_handles_empty_or_short_text() -> None:
    record = CyberLexiconExtractor(extractor_id="cyber", schema_version="v1").extract(_instance("none"))
    assert record.features["token_count"] == 1.0
    assert record.parse_ok is True
