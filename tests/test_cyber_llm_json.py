"""Tests for structured cybersecurity extraction."""

from __future__ import annotations

from pathlib import Path

from textpredopt.benchmark.schemas import Instance, TextDocument
from textpredopt.extraction.base import build_extractor
from textpredopt.extraction.cache import CacheStore


class FakeCyberHostedClient:
    def __init__(self) -> None:
        self.extract_calls = 0

    def extract_json(self, *, prompt: str, schema: dict, model: str, temperature: float) -> dict:
        assert "vulnerability prioritization" in prompt
        assert schema["properties"]["mentions_remote"]["type"] == "boolean"
        assert model == "gemini-2.5-flash-lite"
        assert temperature == 0.0
        self.extract_calls += 1
        return {
            "mentions_remote": True,
            "mentions_code_execution": True,
            "mentions_unauthenticated": True,
            "mentions_privilege_escalation": False,
            "mentions_sql_injection": False,
            "mentions_xss": False,
            "mentions_path_traversal": False,
            "mentions_deserialization": False,
            "mentions_memory_corruption": False,
            "mentions_denial_of_service": False,
            "mentions_zero_day": False,
            "mentions_public_exploit": True,
            "mentions_patch_available": True,
            "severity_signal": 4,
            "exploitability_signal": 4,
            "confidence": 0.9,
        }


def _instance() -> Instance:
    return Instance(
        instance_id="cyberactwait::CVE-0000-202412345::2024-01-01",
        split="test_id",
        text_docs=[
            TextDocument(
                doc_id="CVE-0000-202412345-nvd-description",
                doc_type="cve_description",
                text="Remote unauthenticated code execution with public exploit reports.",
                metadata={"cve_id": "CVE-0000-202412345"},
            )
        ],
        structured_covariates={"context": {}, "skus": [{"sku_id": "CVE-0000-202412345"}]},
        semantic_targets_optional=None,
        uncertainty_targets={
            "sku_targets": [
                {
                    "sku_id": "CVE-0000-202412345",
                    "realized_demand": 1.0,
                    "oracle_quantiles": {"q10": 1.0, "q50": 1.0, "q90": 1.0},
                }
            ]
        },
        optimization_metadata={"sku_params": []},
    )


def test_cyber_llm_json_cache_hits_and_validates(tmp_path: Path) -> None:
    client = FakeCyberHostedClient()
    extractor = build_extractor(
        {
            "extractor": "cyber_llm_json",
            "extractor_id": "llm_json_gemini_2_5_flash_lite",
            "schema_version": "cyberactwait_v1",
            "provider": "gemini",
            "model": "gemini-2.5-flash-lite",
            "prompt_version": "v1",
            "temperature": 0.0,
        },
        cache_store=CacheStore(tmp_path),
        client=client,
    )
    first = extractor.extract(_instance())
    second = extractor.extract(_instance())
    assert first.parse_ok
    assert first.features["mentions_remote"] == 1.0
    assert first.features["severity_signal"] == 4.0
    assert second.features == first.features
    assert client.extract_calls == 1
