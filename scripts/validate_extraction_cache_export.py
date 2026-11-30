"""Check extraction-cache redaction invariants and replay layout.

``scripts/export_extraction_cache.py`` drops ``identity.documents`` so a release
asset carries model outputs rather than the tweets and customer reviews the
model read.  That the drop worked was, until this script existed, established by
reading the exporter and scanning one archive by hand.  A release asset deserves
a check that runs on demand and fails loudly, because the cost of a wrong answer
is exposing corpus text that the export was intended to omit. Passing these
checks does not establish permission to distribute the cache or its outputs.

The script takes an export directory or the ``.tar.gz`` built from one and
answers four questions.

*Is everything withheld that should be?*  No identity may carry ``documents``,
and every identity must carry a well-formed ``documents_redacted`` block: a
count and exactly that many SHA-256 digests.

*Does the manifest describe the export?*  The entry count, the per-extractor
breakdown, the withheld-field list and the cache format version must all match
what the files actually hold.

*Can a lookup return some other entry?*  See :func:`check_entry_location` for
what is and is not checkable once the text is gone.

*Could corpus text hide somewhere other than the withheld field?*  Every
``raw_output`` must parse under the same strict validator its extractor uses --
imported from the extractor, not restated here -- so an entry holding a
transcript rather than a bounded feature object is rejected.  Every other string
anywhere in an entry must fit the structural bound :data:`MAX_STRING_CHARS`.
That bound does not rule out short source excerpts or personal data.

    python scripts/validate_extraction_cache_export.py dist/extraction_cache
    python scripts/validate_extraction_cache_export.py cache.tar.gz \\
        --expected-sha256 1eecbbf3... --breakdown

Exit status is 0 when every check passes and 1 otherwise.  A one-line summary
goes to standard output; failures and the optional per-extractor breakdown go to
standard error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

# ``scripts`` is a directory of entry points rather than an installed package,
# so a direct ``python scripts/...`` run has only ``scripts/`` on the path. Put
# the repository root ahead of it, so the redaction constants come from the
# exporter that defines them instead of being restated here.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.export_extraction_cache import (  # noqa: E402
    MANIFEST_NAME,
    REDACTED_DIGEST_FIELD,
    REDACTED_FIELD,
)
from textpredopt.harness.schemas import (  # noqa: E402
    validate_inventory_semantic_payload,
)
from textpredopt.representations.amazon_llm_json import (  # noqa: E402
    AmazonLLMJsonExtractor,
    validate_amazon_reviews_payload,
)
from textpredopt.representations.cache import (  # noqa: E402
    CACHE_FORMAT_VERSION,
    CacheStore,
)
from textpredopt.representations.cyber_llm_json import (  # noqa: E402
    CyberLLMJsonExtractor,
    validate_cyber_risk_payload,
)
from textpredopt.representations.embeddings import (  # noqa: E402
    HostedEmbeddingExtractor,
)
from textpredopt.representations.entity_date_probe import (  # noqa: E402
    ENTITY_DATE_PROBE_EXTRACTOR,
)
from textpredopt.representations.llm_json import LLMJsonExtractor  # noqa: E402
from textpredopt.representations.stocknet_llm_json import (  # noqa: E402
    StockNetLLMJsonExtractor,
    validate_stocknet_payload,
)
from textpredopt.representations.timemmd_llm_json import (  # noqa: E402
    TimeMMDLLMJsonExtractor,
    validate_timemmd_energy_payload,
)

#: Structural bound on strings an entry may carry outside ``raw_output``.
#: It catches unexpectedly large metadata fields; it is not a content or
#: rights check. Short source excerpts or personal data could still fit under
#: this limit and require the separate review described in docs/DATA_LICENSES.md.
MAX_STRING_CHARS = 256

#: Longest canonical JSON encoding ``raw_output`` may have.  These are bounded
#: schema objects of a dozen flags, ordinals and one enum; the longest in the
#: v0.1.0 release asset encodes to 483 characters.  The cap is the backstop for
#: the one field the string cap exempts, against an entry that stored a
#: transcript instead of a reply.
MAX_RAW_OUTPUT_CHARS = 4096

#: Strict validators, keyed by the ``representation_kind`` of the extractor that
#: produced the output.  Each is the extractor's own validator, imported rather
#: than restated, so a schema this build would reject in a run is rejected here.
STRICT_PARSERS: dict[str, Callable[[Any], Any]] = {}

#: Extractor type (``identity.extractor``) to the representation kind whose
#: validator parses its output.  Read off the extractor classes, so a rename
#: cannot silently desync this registry from the code that writes the entries.
EXTRACTOR_REPRESENTATION_KINDS: dict[str, str] = {}

_DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _validate_embedding_vector(raw_output: Any) -> list[float]:
    """Validate an embedding reply: a non-empty vector of real numbers."""

    if not isinstance(raw_output, list) or not raw_output:
        raise ValueError("Embedding output must be a non-empty list")
    for index, value in enumerate(raw_output):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Embedding component {index} is not a number")
    return [float(value) for value in raw_output]


def _register(extractor_type: str, kind: str, parser: Callable[[Any], Any]) -> None:
    """Record the strict parser for one extractor type and its output kind."""

    EXTRACTOR_REPRESENTATION_KINDS[extractor_type] = kind
    STRICT_PARSERS[kind] = parser


_register(
    "llm_json",
    LLMJsonExtractor.representation_kind,
    validate_inventory_semantic_payload,
)
_register(
    "amazon_llm_json",
    AmazonLLMJsonExtractor.representation_kind,
    validate_amazon_reviews_payload,
)
_register(
    "cyber_llm_json",
    CyberLLMJsonExtractor.representation_kind,
    validate_cyber_risk_payload,
)
_register(
    "stocknet_llm_json",
    StockNetLLMJsonExtractor.representation_kind,
    validate_stocknet_payload,
)
_register(
    "timemmd_llm_json",
    TimeMMDLLMJsonExtractor.representation_kind,
    validate_timemmd_energy_payload,
)
_register(
    "embeddings",
    HostedEmbeddingExtractor.representation_kind,
    _validate_embedding_vector,
)


def resolve_parser(extractor: str) -> Callable[[Any], Any] | None:
    """Return the strict parser for one ``identity.extractor`` value.

    The entity-date probe wraps another extractor and records itself as
    ``entity_date_probe:<representation kind>``, so it resolves to the wrapped
    extractor's validator, which is what the probe's own ``parse_output``
    delegates to.  ``None`` means no parser is registered, which this script
    treats as a failure rather than as permission to skip the entry.
    """

    if extractor.startswith(f"{ENTITY_DATE_PROBE_EXTRACTOR}:"):
        return STRICT_PARSERS.get(extractor.split(":", 1)[1])
    kind = EXTRACTOR_REPRESENTATION_KINDS.get(extractor)
    return None if kind is None else STRICT_PARSERS[kind]


def iter_strings(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Yield every ``(path, string)`` pair nested anywhere inside ``value``.

    Mapping keys are yielded at their own child's path, so a key is capped like
    the value it names rather than like the object holding it.
    """

    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for name, child in value.items():
            child_path = f"{path}.{name}" if path else str(name)
            yield child_path, str(name)
            yield from iter_strings(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from iter_strings(child, f"{path}[{index}]")


def check_entry_location(root: Path, path: Path, key: str) -> list[str]:
    """Check that an entry sits where its own recorded key says it belongs.

    What this verifies: the reader derives the path from the key alone
    (``<root>/<key[:2]>/<key>.json``), so requiring ``path`` to equal that
    derivation for the entry's own ``key`` field is exactly the property that
    makes a lookup answer with the entry it asked for.  Together with the
    loader's own key check, a hit is then an entry that both sits at, and
    records, the requested key.

    What it cannot verify in an export: that the key is the digest of the
    identity.  The key hashes the whole identity *including* ``documents``, and
    an export omits ``documents``, so nothing in the file re-derives the digest.
    A holder of the exact staged corpus can rederive it on replay: they hash
    their own documents, and an entry keyed from different text simply misses.
    The digests in
    ``documents_redacted`` do not close the gap either, because they hash each
    document on its own while the key hashes the identity as one object.
    """

    expected = CacheStore(root).entry_path(key)
    if path != expected:
        return [
            f"{path.relative_to(root)}: recorded key {key} belongs at "
            f"{expected.relative_to(root)}"
        ]
    return []


def check_redaction_block(name: Path, block: Any) -> list[str]:
    """Check the digest block an export writes in place of the documents."""

    if not isinstance(block, dict):
        return [f"{name}: identity has no {REDACTED_DIGEST_FIELD} object"]
    count = block.get("count")
    digests = block.get("sha256")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        return [f"{name}: {REDACTED_DIGEST_FIELD}.count {count!r} is not a count"]
    if not isinstance(digests, list):
        return [f"{name}: {REDACTED_DIGEST_FIELD}.sha256 is not a list"]
    if len(digests) != count:
        return [
            f"{name}: {REDACTED_DIGEST_FIELD} claims {count} documents but lists "
            f"{len(digests)} digests"
        ]
    if not all(isinstance(one, str) and _DIGEST_PATTERN.match(one) for one in digests):
        return [f"{name}: {REDACTED_DIGEST_FIELD}.sha256 holds a non-digest"]
    return []


def check_entry(root: Path, path: Path) -> tuple[list[str], list[str], int]:
    """Check one entry file.

    Returns its failures, the extractor ids it records, and the length of the
    canonical JSON encoding of its ``raw_output``.
    """

    name = path.relative_to(root)
    try:
        entry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"{name}: unreadable ({type(exc).__name__}: {exc})"], [], 0
    if not isinstance(entry, dict):
        return [f"{name}: entry is not a JSON object"], [], 0

    failures: list[str] = []
    version = entry.get("cache_format_version")
    if version != CACHE_FORMAT_VERSION:
        failures.append(
            f"{name}: cache_format_version {version!r}, this build reads "
            f"{CACHE_FORMAT_VERSION}"
        )

    key = entry.get("key")
    if not isinstance(key, str) or not _DIGEST_PATTERN.match(key):
        failures.append(f"{name}: key {key!r} is not a SHA-256 hex digest")
    else:
        failures.extend(check_entry_location(root, path, key))

    identity = entry.get("identity")
    if not isinstance(identity, dict):
        failures.append(f"{name}: identity is missing or is not an object")
        identity = {}
    if REDACTED_FIELD in identity:
        failures.append(f"{name}: identity still carries {REDACTED_FIELD!r}")
    failures.extend(check_redaction_block(name, identity.get(REDACTED_DIGEST_FIELD)))

    raw_output = entry.get("raw_output")
    extractor = identity.get("extractor")
    if not isinstance(extractor, str):
        failures.append(f"{name}: identity.extractor {extractor!r} is not a string")
    else:
        parser = resolve_parser(extractor)
        if parser is None:
            failures.append(
                f"{name}: no strict parser is registered for extractor "
                f"{extractor!r}"
            )
        else:
            try:
                parser(raw_output)
            except Exception as exc:  # noqa: BLE001 - any rejection is a failure.
                failures.append(
                    f"{name}: raw_output does not parse as {extractor} "
                    f"({type(exc).__name__}: {exc})"
                )

    encoded = len(json.dumps(raw_output, sort_keys=True, separators=(",", ":")))
    if encoded > MAX_RAW_OUTPUT_CHARS:
        failures.append(
            f"{name}: raw_output encodes to {encoded} characters, over the "
            f"{MAX_RAW_OUTPUT_CHARS}-character cap"
        )
    for field, text in iter_strings(entry):
        if field == "raw_output":
            continue
        if len(text) > MAX_STRING_CHARS:
            failures.append(
                f"{name}: {field} holds a {len(text)}-character string, over "
                f"the {MAX_STRING_CHARS}-character cap"
            )

    ids = entry.get("extractor_ids")
    if not isinstance(ids, list) or not all(isinstance(one, str) for one in ids):
        failures.append(f"{name}: extractor_ids is not a list of strings")
        return failures, [], encoded
    return failures, list(ids), encoded


def check_manifest(root: Path) -> tuple[list[str], dict[str, Any]]:
    """Read the manifest and check what it says about itself."""

    path = root / MANIFEST_NAME
    if not path.exists():
        return [f"{MANIFEST_NAME} is missing"], {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        return [f"{MANIFEST_NAME} is not valid JSON ({exc})"], {}
    if not isinstance(manifest, dict):
        return [f"{MANIFEST_NAME} is not a JSON object"], {}

    failures: list[str] = []
    if manifest.get("cache_format_version") != CACHE_FORMAT_VERSION:
        failures.append(
            f"{MANIFEST_NAME}: cache_format_version "
            f"{manifest.get('cache_format_version')!r}, this build reads "
            f"{CACHE_FORMAT_VERSION}"
        )
    if manifest.get("withheld_identity_fields") != [REDACTED_FIELD]:
        failures.append(
            f"{MANIFEST_NAME}: withheld_identity_fields "
            f"{manifest.get('withheld_identity_fields')!r}, expected "
            f"{[REDACTED_FIELD]!r}"
        )
    return failures, manifest


def validate_export(root: Path) -> tuple[list[str], dict[str, Any]]:
    """Validate the export rooted at ``root``.

    Returns the failures and a summary of what the export holds.
    """

    failures, manifest = check_manifest(root)
    manifest_path = root / MANIFEST_NAME

    per_extractor: Counter[str] = Counter()
    entries = 0
    longest = 0
    for path in sorted(root.rglob("*.json")):
        if path == manifest_path:
            continue
        entry_failures, ids, encoded = check_entry(root, path)
        failures.extend(entry_failures)
        per_extractor.update(ids)
        entries += 1
        longest = max(longest, encoded)

    by_extractor = dict(sorted(per_extractor.items()))
    if manifest:
        if manifest.get("entries") != entries:
            failures.append(
                f"{MANIFEST_NAME}: declares {manifest.get('entries')!r} entries, "
                f"the export holds {entries}"
            )
        if manifest.get("entries_by_extractor_id") != by_extractor:
            failures.append(
                f"{MANIFEST_NAME}: entries_by_extractor_id does not match the "
                "extractor ids the entries record"
            )
    summary = {
        "entries": entries,
        "entries_by_extractor_id": by_extractor,
        "longest_raw_output_chars": longest,
        "cache_format_version": CACHE_FORMAT_VERSION,
    }
    return failures, summary


@contextmanager
def opened_export(path: Path) -> Iterator[Path]:
    """Yield the export root for a directory or for a ``.tar.gz`` archive.

    An archive is unpacked into a temporary directory under tarfile's ``data``
    filter, which refuses absolute paths and paths escaping the destination.
    The root is the directory holding the manifest, so an archive that wraps the
    export in one top-level directory works as well as one that does not.
    """

    if path.is_dir():
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="extraction-cache-export-") as scratch:
        destination = Path(scratch)
        with tarfile.open(path, "r:gz") as archive:
            archive.extractall(destination, filter="data")
        if (destination / MANIFEST_NAME).exists():
            yield destination
            return
        roots = sorted(destination.glob(f"*/{MANIFEST_NAME}"))
        if len(roots) != 1:
            raise SystemExit(
                f"{path}: expected one {MANIFEST_NAME} at the archive root or "
                f"one level below it, found {len(roots)}"
            )
        yield roots[0].parent


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file, read in chunks."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def summary_line(target: Path, summary: dict[str, Any], ok: bool) -> str:
    """Return the single line this script writes to standard output."""

    return (
        f"extraction cache export {'OK' if ok else 'FAILED'}: {target.name}, "
        f"{summary['entries']} entries, "
        f"{len(summary['entries_by_extractor_id'])} extractor ids, "
        f"longest raw_output {summary['longest_raw_output_chars']} chars, "
        f"cache_format_version {summary['cache_format_version']}"
    )


def run(argv: Sequence[str] | None = None) -> int:
    """Validate the export named on the command line and return an exit code."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "export", help="Export directory, or the .tar.gz built from one."
    )
    parser.add_argument(
        "--expected-sha256",
        default=None,
        help="Digest the archive must have. Only meaningful for a .tar.gz.",
    )
    parser.add_argument(
        "--breakdown",
        action="store_true",
        help="Write the per-extractor-id entry counts to standard error.",
    )
    parser.add_argument(
        "--max-reported-failures",
        type=int,
        default=20,
        help="Failures to print in full before counting the rest. Default 20.",
    )
    args = parser.parse_args(argv)

    target = Path(args.export)
    if not target.exists():
        print(f"{target}: no such file or directory", file=sys.stderr)
        return 1

    failures: list[str] = []
    if args.expected_sha256 is not None:
        if target.is_dir():
            failures.append(
                "--expected-sha256 needs an archive: the digest is defined over "
                "the published .tar.gz, not over an unpacked directory"
            )
        else:
            digest = file_sha256(target)
            if digest != args.expected_sha256:
                failures.append(
                    f"{target.name}: sha256 {digest}, expected {args.expected_sha256}"
                )

    with opened_export(target) as root:
        export_failures, summary = validate_export(root)
    failures.extend(export_failures)

    if args.breakdown:
        for extractor_id, count in summary["entries_by_extractor_id"].items():
            print(f"  {count:>8}  {extractor_id}", file=sys.stderr)
    shown = max(0, args.max_reported_failures)
    for failure in failures[:shown]:
        print(f"FAIL {failure}", file=sys.stderr)
    if len(failures) > shown:
        print(f"FAIL ... and {len(failures) - shown} more", file=sys.stderr)

    print(summary_line(target, summary, not failures))
    return 1 if failures else 0


def main() -> None:
    """Run :func:`run` and exit with its status."""

    raise SystemExit(run())


if __name__ == "__main__":
    main()
