"""Prepare an extraction-cache export with document text omitted.

Replaying an LLM arm needs the cached model outputs, not the corpus they were
read from.  A stored entry carries both: ``identity.documents`` holds the
verbatim text the extractor saw, which for this benchmark includes tweets and
customer reviews. This exporter omits that field and keeps its per-document
digests. The omission is a packaging choice; it does not determine whether
the cache or model outputs may be redistributed. Any proposed distribution
still needs review of reproduced source content, personal data, attribution,
and applicable source and model terms.

The cache is content-addressed: the key is a digest of the whole identity, and
a consumer computes that key from the exact documents they stage themselves
with the download scripts. Nothing downstream reads ``identity`` back, and
nothing recomputes the key from an exported entry. A matching staged identity
can therefore resolve an exported entry without the text being present in the
export; a different document sequence correctly misses.

    python scripts/export_extraction_cache.py --output dist/extraction_cache
    python scripts/export_extraction_cache.py --output dist/cache --extractor-id tfidf

The result is a directory in the same sharded layout the reader expects, plus
``MANIFEST.json`` recording what was exported and what was withheld.

``--source`` is repeatable, so one proposed export can be assembled from several
caches: an earlier export whose text is already omitted, plus a working cache
holding entries a later cell added. Redaction is idempotent for that reason --
re-exporting an entry that already carries ``documents_redacted`` keeps its
recorded digests rather than replacing them with an empty block. A key that
appears in more than one source is written once, and its ``extractor_ids`` are
the union of what the sources recorded.

Validate the result before considering distribution::

    python scripts/validate_extraction_cache_export.py dist/extraction_cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from textpredopt.representations.cache import (
    CACHE_FORMAT_VERSION,
    default_extraction_cache_dir,
)

#: Identity field holding verbatim corpus text. This exporter omits this field;
#: omission alone does not establish permission to redistribute an export.
REDACTED_FIELD = "documents"

#: Identity field an export writes in place of :data:`REDACTED_FIELD`.
REDACTED_DIGEST_FIELD = "documents_redacted"

#: File recording what an export holds and what it withheld.
MANIFEST_NAME = "MANIFEST.json"


def _document_digest(document: Any) -> str:
    """Return a stable digest of one document, whatever shape it has."""

    serialized = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def redact_identity(identity: dict[str, Any]) -> dict[str, Any]:
    """Return the identity with document text replaced by digests.

    Every other field is kept: the model, the provider, the prompt-template and
    schema digests and the sampling settings are this benchmark's own metadata
    and are what a reader needs to confirm which arm an entry belongs to.
    """

    redacted = dict(identity)
    if REDACTED_FIELD not in redacted and REDACTED_DIGEST_FIELD in redacted:
        # Already exported. Re-redacting would replace the published digests
        # with an empty block, so an export of an export is a copy.
        return redacted
    documents = redacted.pop(REDACTED_FIELD, [])
    redacted[REDACTED_DIGEST_FIELD] = {
        "count": len(documents),
        "sha256": [_document_digest(document) for document in documents],
    }
    return redacted


def export_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Return one cache entry with its document text replaced by digests."""

    exported = dict(entry)
    exported["identity"] = redact_identity(dict(entry.get("identity", {})))
    return exported


def _write_exported(destination: Path, entry: dict[str, Any]) -> None:
    """Write one redacted entry to ``destination``."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(export_entry(entry), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def export_caches(
    sources: Sequence[Path], output: Path, *, extractor_ids: set[str] | None = None
) -> dict[str, Any]:
    """Write one export merging entries from every cache in ``sources``.

    Returns the manifest, which is also written to ``output/MANIFEST.json``.
    Sources are read in order.  A key already written by an earlier source
    keeps that source's copy of the output; only extractor ids the earlier copy
    did not record are appended, so the merged entry names every arm that used
    it without the entry itself being written twice.
    """

    output.mkdir(parents=True, exist_ok=True)
    per_extractor: Counter[str] = Counter()
    written: set[str] = set()
    exported = skipped = 0
    for source in sources:
        for path in sorted(source.rglob("*.json")):
            if path.name == MANIFEST_NAME:
                continue
            entry = json.loads(path.read_text(encoding="utf-8"))
            ids = [str(name) for name in entry.get("extractor_ids", [])]
            if extractor_ids is not None and not extractor_ids.intersection(ids):
                skipped += 1
                continue
            key = str(entry["key"])
            destination = output / key[:2] / f"{key}.json"
            if key in written:
                existing = json.loads(destination.read_text(encoding="utf-8"))
                recorded = [str(name) for name in existing.get("extractor_ids", [])]
                added = [name for name in ids if name not in recorded]
                if added:
                    existing["extractor_ids"] = [*recorded, *added]
                    _write_exported(destination, existing)
                    per_extractor.update(added)
                continue
            _write_exported(destination, entry)
            written.add(key)
            per_extractor.update(ids)
            exported += 1
    manifest = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "entries": exported,
        "entries_skipped": skipped,
        "entries_by_extractor_id": dict(sorted(per_extractor.items())),
        "withheld_identity_fields": [REDACTED_FIELD],
        "note": (
            "Document text is omitted from this export. That omission alone does "
            "not establish permission to redistribute the cache or model outputs; "
            "review reproduced source content, personal data, attribution, and "
            "applicable source and model terms before distribution. For local "
            "replay, stage the exact documents with the repository's download "
            "scripts: the cache key is computed from that canonical identity, so "
            "different document content correctly misses."
        ),
    }
    (output / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def export_cache(
    source: Path, output: Path, *, extractor_ids: set[str] | None = None
) -> dict[str, Any]:
    """Write an export of one cache under ``output``."""

    return export_caches([source], output, extractor_ids=extractor_ids)


def main() -> None:
    """Export the cache named on the command line."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        default=None,
        help=(
            "Cache root to read. Repeatable, so one export can merge several "
            "caches. Defaults to ${TEXTPREDOPT_DATA}/extraction_cache."
        ),
    )
    parser.add_argument("--output", required=True, help="Directory to write.")
    parser.add_argument(
        "--extractor-id",
        action="append",
        default=None,
        help="Export only entries used by this extractor id. Repeatable.",
    )
    args = parser.parse_args()
    sources = (
        [Path(name) for name in args.source]
        if args.source
        else [default_extraction_cache_dir()]
    )
    manifest = export_caches(
        sources,
        Path(args.output),
        extractor_ids=set(args.extractor_id) if args.extractor_id else None,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
