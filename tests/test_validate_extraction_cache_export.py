"""The export validator must pass a real export and fail a tampered one.

The redaction invariants for a proposed export should be checked by code rather
than only by reading the exporter or scanning an archive by hand. These checks
hold the validator to the three ways that scan could have been wrong: text left
in an identity, text hidden in a model output, and an entry sitting under a key
that is not its own. Each is planted into an export the real exporter produced,
and each must fail.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from scripts.export_extraction_cache import REDACTED_FIELD, export_cache
from scripts.validate_extraction_cache_export import (
    MAX_STRING_CHARS,
    resolve_parser,
    run,
    validate_export,
)
from textpredopt.harness.schemas import (
    inventory_semantic_template,
    validate_inventory_semantic_payload,
)
from textpredopt.representations.cache import (
    CACHED_EXTRACTOR_TYPES,
    CacheEntry,
    CacheStore,
    extraction_cache_key,
    extraction_identity,
)
from textpredopt.representations.entity_date_probe import (
    ENTITY_DATE_PROBE_EXTRACTOR,
)
from textpredopt.representations.stocknet_llm_json import (
    validate_stocknet_payload,
)

SECRET = "GE to sell its transportation finance unit to BMO"

STOCKNET_OUTPUT = {
    "reports_realized_move": False,
    "tweets_disagree": True,
    "retail_promotion": False,
    "analyst_action": True,
    "expected_price_direction": 1,
    "news_sentiment": -1,
    "event_type": "earnings",
    "confidence": 0.7,
}


def _identity(extractor: str, documents: list[str]) -> dict:
    return extraction_identity(
        extractor=extractor,
        provider="ollama",
        model="qwen2.5:3b",
        prompt_version="continuous_v1",
        prompt_template="Read the posts. <<document-1>>",
        schema={"type": "object"},
        schema_version="stocknet_portfolio_continuous_v1",
        temperature=0.0,
        num_predict=None,
        documents=documents,
    )


def _store(root: Path, extractor: str, documents: list[str], raw_output: dict) -> str:
    """Write one entry through the real cache and return its key."""

    identity = _identity(extractor, documents)
    key = extraction_cache_key(identity)
    CacheStore(root, mode="readwrite").store_entry(
        CacheEntry(
            key=key,
            extractor_ids=[f"{extractor}_ollama_qwen25_3b"],
            identity=identity,
            raw_output=raw_output,
            payload={"news_sentiment": -1.0},
            parse_ok=True,
            elapsed_seconds=0.5,
        )
    )
    return key


def _seed_cache(root: Path) -> tuple[str, str]:
    """Fill a cache with one entry per extractor family, and return their keys."""

    stocknet = _store(root, "stocknet_llm_json", [SECRET], STOCKNET_OUTPUT)
    inventory = _store(
        root, "llm_json", ["A market brief."], inventory_semantic_template()
    )
    return stocknet, inventory


def _export(tmp_path: Path) -> tuple[Path, str, str]:
    """Produce a real export of a seeded cache and return it with its keys."""

    source, output = tmp_path / "cache", tmp_path / "export"
    stocknet, inventory = _seed_cache(source)
    export_cache(source, output)
    return output, stocknet, inventory


def _rewrite(export: Path, key: str, mutate) -> None:
    """Edit one exported entry in place."""

    path = export / key[:2] / f"{key}.json"
    entry = json.loads(path.read_text(encoding="utf-8"))
    mutate(entry)
    path.write_text(json.dumps(entry, indent=2, sort_keys=True), encoding="utf-8")


def test_a_real_export_passes_and_reports_what_it_holds(tmp_path: Path) -> None:
    export, _, _ = _export(tmp_path)

    failures, summary = validate_export(export)

    assert failures == []
    assert summary["entries"] == 2
    assert set(summary["entries_by_extractor_id"]) == {
        "stocknet_llm_json_ollama_qwen25_3b",
        "llm_json_ollama_qwen25_3b",
    }
    assert summary["longest_raw_output_chars"] > 0


def test_the_command_exits_zero_and_writes_one_summary_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    export, _, _ = _export(tmp_path)

    status = run([str(export)])

    lines = capsys.readouterr().out.splitlines()
    assert status == 0
    assert len(lines) == 1
    assert lines[0].startswith("extraction cache export OK:")


def test_an_entry_carrying_documents_fails(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The one thing the export exists to prevent."""

    export, stocknet, _ = _export(tmp_path)
    _rewrite(
        export,
        stocknet,
        lambda entry: entry["identity"].update({REDACTED_FIELD: [SECRET]}),
    )

    failures, _ = validate_export(export)

    assert any(REDACTED_FIELD in failure for failure in failures)
    assert run([str(export)]) == 1
    assert "FAILED" in capsys.readouterr().out


def test_a_raw_output_holding_free_text_fails(tmp_path: Path) -> None:
    """A reply that is not a bounded feature object could carry anything."""

    export, stocknet, _ = _export(tmp_path)
    _rewrite(export, stocknet, lambda entry: entry.update({"raw_output": SECRET}))

    failures, _ = validate_export(export)

    assert any("does not parse" in failure for failure in failures)


def test_a_raw_output_missing_one_field_fails(tmp_path: Path) -> None:
    """The parser is the extractor's own, so a partial reply is rejected here."""

    export, stocknet, _ = _export(tmp_path)
    _rewrite(export, stocknet, lambda entry: entry["raw_output"].pop("event_type"))

    failures, _ = validate_export(export)

    assert any("does not parse" in failure for failure in failures)


def test_an_entry_filed_under_the_wrong_key_fails(tmp_path: Path) -> None:
    """A lookup must not be able to answer with some other entry's output."""

    export, stocknet, _ = _export(tmp_path)
    elsewhere = "ab" + "0" * 62
    moved = export / elsewhere[:2] / f"{elsewhere}.json"
    moved.parent.mkdir(parents=True, exist_ok=True)
    (export / stocknet[:2] / f"{stocknet}.json").rename(moved)

    failures, summary = validate_export(export)

    # The count still matches the manifest, so only the location check can
    # notice that a lookup for one key now opens another key's output.
    assert summary["entries"] == 2
    assert any(f"recorded key {stocknet} belongs at" in failure for failure in failures)


def test_a_missing_entry_contradicts_the_manifest(tmp_path: Path) -> None:
    export, stocknet, _ = _export(tmp_path)
    (export / stocknet[:2] / f"{stocknet}.json").unlink()

    failures, _ = validate_export(export)

    assert any("declares 2 entries" in failure for failure in failures)


def test_a_malformed_redaction_block_fails(tmp_path: Path) -> None:
    export, stocknet, _ = _export(tmp_path)
    _rewrite(
        export,
        stocknet,
        lambda entry: entry["identity"]["documents_redacted"].update({"count": 3}),
    )

    failures, _ = validate_export(export)

    assert any("claims 3 documents but lists 1 digests" in failure for failure in failures)


def test_a_long_string_outside_raw_output_fails(tmp_path: Path) -> None:
    """Corpus text is long; every field an entry legitimately holds is short."""

    export, stocknet, _ = _export(tmp_path)
    _rewrite(
        export,
        stocknet,
        lambda entry: entry["payload"].update({"note": "x" * (MAX_STRING_CHARS + 1)}),
    )

    failures, _ = validate_export(export)

    assert any("over the" in failure for failure in failures)


def test_an_archive_validates_and_its_digest_is_checked(tmp_path: Path) -> None:
    export, _, _ = _export(tmp_path)
    archive = tmp_path / "cache.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        for path in sorted(export.rglob("*")):
            handle.add(path, arcname=str(path.relative_to(export)))

    from scripts.validate_extraction_cache_export import file_sha256

    assert run([str(archive), "--expected-sha256", file_sha256(archive)]) == 0
    assert run([str(archive), "--expected-sha256", "0" * 64]) == 1


def test_every_cached_extractor_has_a_strict_parser() -> None:
    """A new cache-served extractor cannot slip past the output check."""

    for extractor_type in CACHED_EXTRACTOR_TYPES:
        if extractor_type == ENTITY_DATE_PROBE_EXTRACTOR:
            continue
        assert resolve_parser(extractor_type) is not None, extractor_type
    assert (
        resolve_parser(f"{ENTITY_DATE_PROBE_EXTRACTOR}:stocknet_semantic_json")
        is validate_stocknet_payload
    )
    assert resolve_parser("semantic_json") is None
    assert resolve_parser("llm_json") is validate_inventory_semantic_payload
