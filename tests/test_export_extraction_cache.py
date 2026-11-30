"""The exported cache must omit corpus text and still support local replay.

The export carries model outputs with document text omitted. A consumer with
the exact staged documents can still compute the same key rather than reading
the identity back from the entry. These checks hold both halves of that: no
document text survives an export, and a matching local lookup resolves against
the export.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.export_extraction_cache import (
    REDACTED_FIELD,
    export_cache,
    export_caches,
    redact_identity,
)
from textpredopt.representations.cache import (
    CacheStore,
    extraction_identity,
    extraction_cache_key,
)

SECRET = "GE to sell its transportation finance unit to BMO"


def _identity(documents: list[str]) -> dict:
    return extraction_identity(
        extractor="stocknet_llm_json",
        provider="ollama",
        model="qwen2.5:3b",
        prompt_version="v1",
        prompt_template="Read the posts. <<document-1>>",
        schema={"type": "object"},
        schema_version="stocknet_portfolio_v1",
        temperature=0.0,
        num_predict=None,
        documents=documents,
    )


def _seed_cache(root: Path) -> tuple[str, dict]:
    """Write one real entry into a cache at ``root`` and return its key."""

    identity = _identity([SECRET])
    key = extraction_cache_key(identity)
    entry = {
        "cache_format_version": 2,
        "key": key,
        "extractor_ids": ["stocknet_llm_json_ollama_qwen25_3b"],
        "identity": identity,
        "raw_output": '{"news_sentiment": 1}',
        "payload": {"news_sentiment": 1.0},
        "parse_ok": True,
        "elapsed_seconds": 0.5,
        "created_at": "2026-09-02T00:00:00+00:00",
    }
    path = root / key[:2] / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entry), encoding="utf-8")
    return key, identity


def test_export_withholds_every_document_and_keeps_the_key(tmp_path: Path) -> None:
    source, output = tmp_path / "cache", tmp_path / "export"
    key, _ = _seed_cache(source)

    manifest = export_cache(source, output)

    assert manifest["entries"] == 1
    assert manifest["withheld_identity_fields"] == [REDACTED_FIELD]
    exported_text = (output / key[:2] / f"{key}.json").read_text(encoding="utf-8")
    assert SECRET not in exported_text
    assert "documents" not in json.loads(exported_text)["identity"]
    # The whole export, manifest included, carries no corpus text.
    assert all(SECRET not in p.read_text(encoding="utf-8") for p in output.rglob("*.json"))
    assert json.loads(exported_text)["key"] == key


def test_a_consumer_holding_the_corpus_still_resolves_the_entry(tmp_path: Path) -> None:
    """The point of the export: replay works from your own copy of the text."""

    source, output = tmp_path / "cache", tmp_path / "export"
    _seed_cache(source)
    export_cache(source, output)

    # The consumer stages the corpus themselves and computes the key from it,
    # exactly as BaseExtractor does, having never seen our stored identity.
    key = extraction_cache_key(_identity([SECRET]))
    store = CacheStore(output, mode="read")
    entry = store.peek_entry(key)

    assert entry is not None
    assert entry.payload == {"news_sentiment": 1.0}
    assert entry.parse_ok is True


def test_a_consumer_with_different_documents_misses(tmp_path: Path) -> None:
    """Redaction must not make the key permissive."""

    source, output = tmp_path / "cache", tmp_path / "export"
    _seed_cache(source)
    export_cache(source, output)

    key = extraction_cache_key(_identity(["a different post entirely"]))
    assert CacheStore(output, mode="read").peek_entry(key) is None


def test_export_can_select_a_single_arm(tmp_path: Path) -> None:
    source, output = tmp_path / "cache", tmp_path / "export"
    _seed_cache(source)

    manifest = export_cache(source, output, extractor_ids={"some_other_arm"})

    assert manifest["entries"] == 0
    assert manifest["entries_skipped"] == 1


def test_redaction_keeps_the_metadata_a_reader_needs() -> None:
    identity = _identity([SECRET, "a second post"])

    redacted = redact_identity(identity)

    assert redacted["model"] == "qwen2.5:3b"
    assert redacted["prompt_template_sha256"] == identity["prompt_template_sha256"]
    assert redacted["documents_redacted"]["count"] == 2
    assert len(redacted["documents_redacted"]["sha256"]) == 2
    with pytest.raises(KeyError):
        redacted["documents"]


def test_an_export_of_an_export_keeps_the_published_digests(tmp_path: Path) -> None:
    """Merging an earlier export with a working cache must keep its digests."""

    source, first, second = tmp_path / "cache", tmp_path / "one", tmp_path / "two"
    key, identity = _seed_cache(source)
    export_cache(source, first)

    export_cache(first, second)

    republished = json.loads((second / key[:2] / f"{key}.json").read_text(encoding="utf-8"))
    assert republished["identity"]["documents_redacted"]["count"] == 1
    assert republished["identity"]["documents_redacted"]["sha256"] == redact_identity(
        identity
    )["documents_redacted"]["sha256"]


def test_two_sources_merge_into_one_export(tmp_path: Path) -> None:
    """A proposed export can combine an earlier export and a working cache."""

    first, second, output = tmp_path / "a", tmp_path / "b", tmp_path / "export"
    key, _ = _seed_cache(first)
    other = extraction_identity(
        extractor="llm_json",
        provider="ollama",
        model="qwen2.5:3b",
        prompt_version="v1",
        prompt_template="Read the brief. <<document-1>>",
        schema={"type": "object"},
        schema_version="demandshift_inventory_v1",
        temperature=0.0,
        num_predict=None,
        documents=["A market brief."],
    )
    other_key = extraction_cache_key(other)
    path = second / other_key[:2] / f"{other_key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "cache_format_version": 2,
                "key": other_key,
                "extractor_ids": ["llm_json_ollama_qwen25_3b"],
                "identity": other,
                "raw_output": {"confidence": 0.5},
                "payload": {"confidence": 0.5},
                "parse_ok": True,
                "elapsed_seconds": 0.5,
                "created_at": "2026-09-02T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    manifest = export_caches([first, second], output)

    assert manifest["entries"] == 2
    assert set(manifest["entries_by_extractor_id"]) == {
        "stocknet_llm_json_ollama_qwen25_3b",
        "llm_json_ollama_qwen25_3b",
    }
    assert (output / key[:2] / f"{key}.json").exists()
    assert (output / other_key[:2] / f"{other_key}.json").exists()


def test_a_key_in_two_sources_is_written_once_with_both_arms(tmp_path: Path) -> None:
    """Merging must not double-count an entry two arms both used."""

    first, second, output = tmp_path / "a", tmp_path / "b", tmp_path / "export"
    key, _ = _seed_cache(first)
    _seed_cache(second)
    duplicate = second / key[:2] / f"{key}.json"
    entry = json.loads(duplicate.read_text(encoding="utf-8"))
    entry["extractor_ids"] = ["a_later_arm"]
    duplicate.write_text(json.dumps(entry), encoding="utf-8")

    manifest = export_caches([first, second], output)

    assert manifest["entries"] == 1
    assert manifest["entries_by_extractor_id"] == {
        "a_later_arm": 1,
        "stocknet_llm_json_ollama_qwen25_3b": 1,
    }
    merged = json.loads((output / key[:2] / f"{key}.json").read_text(encoding="utf-8"))
    assert merged["extractor_ids"] == [
        "stocknet_llm_json_ollama_qwen25_3b",
        "a_later_arm",
    ]
