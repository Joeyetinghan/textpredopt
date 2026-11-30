"""Deterministic cyber vulnerability lexicon extractor."""

from __future__ import annotations

import re

from textpredopt.harness.schemas import ExtractionRecord, Instance
from textpredopt.representations.interface import BaseExtractor

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _has(pattern: str, text: str) -> float:
    return 1.0 if re.search(pattern, text) else 0.0


class CyberLexiconExtractor(BaseExtractor):
    """Fast offline lexical baseline for CVE descriptions."""

    representation_kind = "cyber_lexicon"

    def __init__(self, *, extractor_id: str, schema_version: str) -> None:
        self.extractor_id = extractor_id
        self.schema_version = schema_version

    def extract(self, instance: Instance) -> ExtractionRecord:
        text = " ".join(doc.text for doc in instance.text_docs)
        lowered = text.lower()
        tokens = TOKEN_PATTERN.findall(lowered)
        features = {
            "mentions_remote": _has(r"\bremote\b|over (?:the )?network|network attacker", lowered),
            "mentions_code_execution": _has(
                r"code execution|execute arbitrary (?:code|commands?)|arbitrary command", lowered
            ),
            "mentions_rce": _has(r"\brce\b|remote code execution", lowered),
            "mentions_authentication": _has(r"authenticat|credential|login", lowered),
            "mentions_unauthenticated": _has(
                r"unauthenticated|without authentication|pre-authentication|authentication bypass",
                lowered,
            ),
            "mentions_privilege_escalation": _has(r"privilege escalation|gain privileges|gain root", lowered),
            "mentions_sql_injection": _has(r"sql injection|\bsqli\b", lowered),
            "mentions_xss": _has(r"cross-site scripting|\bxss\b", lowered),
            "mentions_buffer_overflow": _has(r"buffer overflow|stack overflow|heap overflow", lowered),
            "mentions_deserialization": _has(r"deseriali[sz]ation|deserialize", lowered),
            "mentions_path_traversal": _has(r"path traversal|directory traversal|\.\./", lowered),
            "mentions_command_injection": _has(r"command injection|os command|shell command", lowered),
            "mentions_memory_corruption": _has(r"memory corruption|use-after-free|use after free", lowered),
            "mentions_denial_of_service": _has(r"denial of service|\bdos\b", lowered),
            "mentions_zero_day": _has(r"zero-day|0-day|zero day", lowered),
            "mentions_exploit": _has(r"exploit", lowered),
            "mentions_public_exploit": _has(r"public exploit|exploit-db|metasploit|proof of concept|poc", lowered),
            "mentions_patch": _has(r"patch|update|upgrade|fixed in", lowered),
            "mentions_vendor_advisory": _has(r"vendor advisory|security advisory|bulletin", lowered),
            "token_count": float(len(tokens)),
            "description_length": float(len(text)),
        }
        return ExtractionRecord(
            instance_id=instance.instance_id,
            extractor_id=self.extractor_id,
            representation_kind=self.representation_kind,
            schema_version=self.schema_version,
            features=features,
            raw_output_optional=None,
            parse_ok=True,
            cache_key=f"{self.extractor_id}:{instance.instance_id}",
        )
