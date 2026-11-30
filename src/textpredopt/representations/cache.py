"""Persistent on-disk cache for hosted (LLM and embedding) extractions.

Why this exists
---------------
Extraction is the expensive, hardware-bound stage of the benchmark: it needs a
served model, it is slow, and it cannot run on a CPU node.  Fitting and
evaluating an arm is cheap and deterministic.  This module separates the two by
persisting one entry per ``(document content, extractor identity)`` pair, so a
sweep replays anywhere from a staged cache with no model access at all.

Layout
------
Entries live at ``<root>/<key[:2]>/<key>.json``.  ``<root>`` defaults to
``${TEXTPREDOPT_DATA}/extraction_cache``.  The path is derived from the key
alone, so two configs with identical semantics share one entry instead of each
paying for its own copy of the same call.  A read opens exactly one path, so
lookups are O(1) in the number of cached documents, and the two-character shard
keeps single directories small enough for ordinary filesystem tooling.

Entry format (``cache_format_version`` 2)::

    {
      "cache_format_version": 2,
      "key": "<sha256 hex digest>",
      "extractor_ids": ["llm_json_ollama_qwen25_3b"],
      "identity": {...},        # the exact payload the key hashes, see below
      "raw_output": <json>,     # raw model output, as the client returned it
      "payload": {...},         # parsed and validated features
      "parse_ok": true,
      "elapsed_seconds": 1.83,  # wall-clock seconds spent in the model call
      "metadata": {...},         # bounded provider/input/parse provenance
      "created_at": "2026-09-01T10:11:12+00:00"
    }

``extractor_ids`` is append-only operator bookkeeping and is deliberately
outside the key: it names the configs that have used an entry, so listing one
extractor's work stays possible (:meth:`CacheStore.keys_for_extractor`, or
``run_extract --list-cache-entries``) without letting a rename or a duplicate
config split the cache.

Cache key
---------
The key is the SHA-256 digest of the canonical JSON encoding (sorted keys,
compact separators) of the identity payload built by
:func:`extraction_identity`::

    {
      "documents": [...],          # the document text(s) the extractor sees
      "extractor": "llm_json",     # extractor type from the config
      "model": "qwen2.5:3b",
      "num_predict": 1024,
      "options": {...},            # extractor-specific decoding options
      "prompt_template_sha256": "<sha256 hex digest>",
      "prompt_version": "v1",
      "provider": "ollama",
      "schema_sha256": "<sha256 hex digest>",
      "schema_version": "demandshift_inventory_v1",
      "temperature": 0.0
    }

``prompt_version`` and ``schema_version`` stay in the key because they are the
human-readable contract, but they are declarations, not evidence: an edit to
the prompt wording or to the schema object without a version bump would
otherwise serve entries the current code would never have produced.
``prompt_template_sha256`` hashes the prompt the extractor really renders, with
every document slot replaced by a fixed placeholder, and ``schema_sha256``
hashes the canonical JSON of the schema object really handed to the client
(``null`` for extractors, such as the embedding arms, that send none).  Either
edit therefore moves the key on its own.

The key is a content hash: it never contains an instance id, a split name, a
seed, an extractor id, or a filesystem path, so the same document reuses one
entry across seeds, across dataset materializations, and across configs that
differ only in name.

Modes
-----
``off``
    No persistent cache.  Hosted extractors fall back to the legacy flat store
    and call the model on a miss, which is the pre-cache behaviour.
``read``
    Serve from the cache only.  A miss raises :class:`ExtractionCacheMiss`
    naming the extractor and how many documents are missing; the network is
    never called.
``readwrite``
    Serve from the cache and fill misses live.

Legacy layout
-------------
:meth:`CacheStore.get` and :meth:`CacheStore.set` keep the older flat
``<root>/<key>.json`` layout used by the CLI extractor for raw responses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from textpredopt.compat import dataclass, field
from textpredopt.harness.config import DATA_ROOT_ENV_VAR, data_root
from textpredopt.representations.json_utils import strict_json_loads

#: Cache behaviours accepted by ``--extraction-cache``.
CacheMode = Literal["off", "read", "readwrite"]
CACHE_MODES: tuple[str, ...] = ("off", "read", "readwrite")

#: Extractor types whose per-document output the persistent cache serves.
#: ``cli_json`` deliberately stays out: it keeps its own auditable run-record
#: store and is never used inside the offline sweeps.
CACHED_EXTRACTOR_TYPES: frozenset[str] = frozenset(
    {
        "llm_json",
        "cyber_llm_json",
        "timemmd_llm_json",
        "amazon_llm_json",
        "stocknet_llm_json",
        "embeddings",
        "entity_date_probe",
    }
)

#: Directory name appended to the staged-data root.
EXTRACTION_CACHE_DIRNAME = "extraction_cache"

#: Historical namespace shared by on-disk caches and CLI request receipts.
LEGACY_CACHE_NAMESPACE = "textpredopt" + "_bench"

#: Flat store used before the persistent cache existed, and still used for raw
#: CLI responses.
LEGACY_CACHE_ROOT = f".cache/{LEGACY_CACHE_NAMESPACE}"

CACHE_FORMAT_VERSION = 2


class ExtractionCacheMiss(RuntimeError):
    """Raised when ``read`` mode cannot serve a document from the cache."""


def _unique_ids(extractor_ids: Iterable[str]) -> list[str]:
    """Return ``extractor_ids`` in first-seen order, without repeats."""

    seen: dict[str, None] = {}
    for extractor_id in extractor_ids:
        seen.setdefault(str(extractor_id), None)
    return list(seen)


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a same-directory temp file and rename.

    A direct write can interleave with a concurrent reader on a network
    filesystem: the reader can open the path mid-write and see a truncated
    or otherwise partial file. Writing to a private temporary name first and
    renaming it into place means a reader always sees either the previous
    complete content or the new complete content, never a mix. The temporary
    name carries this process's id and a random token because array tasks
    populating the cache in parallel routinely produce the same key: entries
    are content addressed, so two seeds that generate the same document
    collide by design. A shared temporary name would let one task rename the
    file out from under another, failing the loser with ``FileNotFoundError``
    when it went to rename its own, already-moved temp file.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.partial")
    temporary.write_text(text, encoding="utf-8")
    try:
        temporary.replace(path)
    except OSError:
        # Losing the race is harmless: the winner wrote content for the same
        # content-addressed key.
        _unlink_quietly(temporary)
        if not path.exists():
            raise


def _unlink_quietly(path: Path) -> None:
    """Remove ``path`` if present, without raising over a lost race.

    ``missing_ok=True`` only swallows the file already being gone
    (``FileNotFoundError``). A racing writer can also replace or remove the
    file between the caller deciding to discard it and this call running, and
    on a network filesystem that can surface as some other ``OSError`` (for
    example ``ESTALE``). Either way, the outcome this caller wants is the
    same: the path is no longer serving the entry it read, whether that is
    because this call removed it or because someone else already did.
    """

    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _remove_if_same_file(path: Path, identity_before_read: os.stat_result) -> None:
    """Unlink ``path`` only if it still identifies the file that failed to read.

    ``load_entry`` captures ``identity_before_read`` (device and inode) right
    before it opens the entry it is about to try reading. If that read then
    fails, cleanup must remove the file it actually opened, not whatever
    happens to sit at ``path`` afterwards: on a shared filesystem, a second
    writer's atomic write (see :func:`_atomic_write_text`) can replace ``path``
    with a complete, good entry in the gap between the failed read and this
    call. Re-stating here and comparing device and inode against the value
    captured before the read tells the two cases apart. A match means the same
    file is still there and it is safe to drop; a mismatch, or the path no
    longer existing at all, means someone already replaced or removed it, and
    this call leaves it alone.

    This narrows the race to the gap between this re-stat and the unlink
    call, which is the same residual window every check-then-act filesystem
    operation carries, rather than the much larger gap load_entry previously
    left open between opening the file and finishing the read.
    """

    try:
        identity_now = path.stat()
    except OSError:
        return
    if (identity_now.st_dev, identity_now.st_ino) != (
        identity_before_read.st_dev,
        identity_before_read.st_ino,
    ):
        return
    _unlink_quietly(path)


def default_extraction_cache_dir() -> Path:
    """Return ``${TEXTPREDOPT_DATA}/extraction_cache``, resolved at call time."""

    return data_root() / EXTRACTION_CACHE_DIRNAME


def stable_cache_key(payload: dict[str, Any]) -> str:
    """Return the legacy SHA-1 digest used by the flat raw-response store."""

    serialized = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha1(serialized.encode("utf-8")).hexdigest()


def canonical_json(payload: Any) -> str:
    """Serialize ``payload`` so equal content always yields equal bytes."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def content_digest(payload: Any) -> str:
    """Return the SHA-256 digest of ``payload``'s canonical JSON encoding."""

    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def text_digest(text: str) -> str:
    """Return the SHA-256 digest of ``text``, encoded as UTF-8."""

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extraction_cache_key(identity: Mapping[str, Any]) -> str:
    """Hash one extraction identity into its cache key."""

    return content_digest(dict(identity))


def extraction_identity(
    *,
    extractor: str,
    provider: str,
    model: str,
    prompt_version: str | None,
    prompt_template: str,
    schema: Mapping[str, Any] | None,
    schema_version: str,
    temperature: float | None,
    num_predict: int | None,
    documents: Sequence[Any],
    options: Mapping[str, Any] | None = None,
    prompt_mode: str | None = None,
    optimization_context_hash: str | None = None,
    information_contract: str | None = None,
) -> dict[str, Any]:
    """Build the payload that :func:`extraction_cache_key` hashes.

    ``documents`` carries the document content the extractor actually reads, so
    the key is stable across seeds, splits, and dataset paths.

    ``prompt_template`` is the prompt the extractor renders with every document
    slot replaced by a fixed placeholder, and ``schema`` is the schema object
    handed to the client (``None`` for extractors that send none).  Both are
    required, so no extractor can pin its declared versions without also
    pinning what the model is actually sent.  The extractor's own name is
    deliberately absent: it is bookkeeping on the entry, not part of the
    content that produced the output.
    """

    identity = {
        "documents": list(documents),
        "extractor": str(extractor),
        "model": str(model),
        "num_predict": None if num_predict is None else int(num_predict),
        "options": dict(options or {}),
        "prompt_template_sha256": text_digest(prompt_template),
        "prompt_mode": None if prompt_mode is None else str(prompt_mode),
        "prompt_version": None if prompt_version is None else str(prompt_version),
        "provider": str(provider),
        "schema_sha256": None if schema is None else content_digest(dict(schema)),
        "schema_version": str(schema_version),
        "temperature": None if temperature is None else float(temperature),
        "optimization_context_hash": (
            None
            if optimization_context_hash is None
            else str(optimization_context_hash)
        ),
    }
    # Keep historical identities byte-for-byte stable when the opt-in
    # contract is absent.  A new renderer contract is explicit and therefore
    # becomes part of the content identity as well as the prompt-template hash.
    if information_contract is not None:
        identity["information_contract"] = str(information_contract)
    return identity


def _entry_identity_matches_key(entry: "CacheEntry", key: str) -> bool:
    """Validate a local entry without rejecting deliberately redacted exports."""

    if entry.key != key:
        return False
    identity = entry.identity
    # A few pre-v2/hand-built entries carry only a short identity label.  They
    # predate the canonical request-identity fields and remain readable for
    # backward compatibility; whenever the complete identity is present,
    # recompute the digest so a same-path edit cannot become a false hit.
    identity_fields = {
        "documents",
        "extractor",
        "model",
        "num_predict",
        "options",
        "prompt_template_sha256",
        "prompt_mode",
        "prompt_version",
        "provider",
        "schema_sha256",
        "schema_version",
        "temperature",
        "optimization_context_hash",
    }
    if identity_fields.issubset(identity):
        try:
            return extraction_cache_key(identity) == key
        except (TypeError, ValueError):
            return False
    # Exported caches replace corpus text with digest/count metadata.  Their
    # original key remains authoritative because the omitted text is required
    # to recompute it locally.
    redacted = identity.get("documents_redacted")
    if redacted is not None:
        return isinstance(redacted, Mapping)
    # Older callers constructed entries with a short descriptive identity;
    # the stored key is the only integrity signal those entries provide.
    return True


def _entry_payload_matches_digest(entry: "CacheEntry") -> bool:
    """Verify a new entry's payload, while accepting explicitly legacy ones."""

    if entry.payload_sha256 is None:
        return entry.payload_integrity_status == "legacy_unverified"
    try:
        return entry.payload_sha256 == content_digest(entry.payload)
    except (TypeError, ValueError, OverflowError):
        return False


@dataclass(slots=True)
class CacheEntry:
    """One cached extraction: raw output, parsed payload, and call timing.

    ``extractor_ids`` names the configs that have used this entry.  It is
    append-only operator bookkeeping, not part of the key, so it can grow as
    further configs hit the same content without any of them changing what the
    entry is.
    """

    key: str
    extractor_ids: list[str]
    identity: dict[str, Any]
    raw_output: Any
    payload: dict[str, Any]
    parse_ok: bool
    elapsed_seconds: float
    created_at: str = ""
    cache_format_version: int = CACHE_FORMAT_VERSION
    #: Bounded run/provenance details that do not affect cache identity.  This
    #: field was added without changing the v2 format number so old staged
    #: entries remain readable and historical keys remain valid.
    metadata: dict[str, Any] = field(default_factory=dict)
    #: SHA-256 of canonical ``payload`` for entries written by this version.
    #: ``None`` is retained only for legacy entries that predate the digest.
    payload_sha256: str | None = None
    #: Internal constructor flag used to distinguish a manually constructed
    #: new entry (which gets a digest) from a legacy entry read from disk.
    legacy_unverified: bool = False

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.extractor_ids = _unique_ids(self.extractor_ids)
        self.metadata = dict(self.metadata)
        if self.legacy_unverified:
            self.payload_sha256 = None
            self.metadata.setdefault("payload_integrity", "legacy_unverified")
        else:
            if self.payload_sha256 is None:
                self.payload_sha256 = content_digest(self.payload)
            self.metadata["payload_integrity"] = "verified"

    @property
    def payload_integrity_status(self) -> str:
        """Return the auditable integrity state of this cache payload."""

        return (
            "legacy_unverified"
            if self.payload_sha256 is None
            else "verified"
        )

    def with_extractor_id(self, extractor_id: str) -> "CacheEntry":
        """Return this entry with ``extractor_id`` appended if it is new."""

        self.extractor_ids = _unique_ids([*self.extractor_ids, extractor_id])
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_format_version": int(self.cache_format_version),
            "created_at": self.created_at,
            "elapsed_seconds": float(self.elapsed_seconds),
            "extractor_ids": list(self.extractor_ids),
            "identity": self.identity,
            "key": self.key,
            "metadata": self.metadata,
            "parse_ok": bool(self.parse_ok),
            "payload_sha256": self.payload_sha256,
            "payload": self.payload,
            "raw_output": self.raw_output,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CacheEntry":
        if not isinstance(payload, Mapping):
            raise ValueError("Extraction cache entry must be a mapping")
        version = int(payload.get("cache_format_version", CACHE_FORMAT_VERSION))
        if version != CACHE_FORMAT_VERSION:
            raise ValueError(
                f"Unsupported extraction cache format version: {version}. "
                f"This build reads version {CACHE_FORMAT_VERSION}."
            )
        digest = payload.get("payload_sha256")
        metadata = dict(payload.get("metadata") or {})
        legacy_unverified = digest is None
        if legacy_unverified:
            metadata["payload_integrity"] = "legacy_unverified"
        return cls(
            key=str(payload["key"]),
            extractor_ids=[str(name) for name in payload.get("extractor_ids", [])],
            identity=dict(payload.get("identity", {})),
            raw_output=payload.get("raw_output"),
            payload=dict(payload.get("payload") or {}),
            parse_ok=bool(payload["parse_ok"]),
            elapsed_seconds=float(payload.get("elapsed_seconds", 0.0)),
            created_at=str(payload.get("created_at", "")),
            metadata=metadata,
            cache_format_version=version,
            payload_sha256=None if digest is None else str(digest),
            legacy_unverified=legacy_unverified,
        )


@dataclass(slots=True)
class CacheStats:
    """Running hit/miss/write counts for one cache instance."""

    hits: int = 0
    misses: int = 0
    writes: int = 0

    def to_dict(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "writes": self.writes}


class CacheStore:
    """Filesystem extraction cache, plus the legacy flat raw-response store.

    The directory is created on first write, so constructing a store for a
    non-LLM arm touches no filesystem at all.
    """

    def __init__(
        self,
        root: str | Path = LEGACY_CACHE_ROOT,
        *,
        mode: CacheMode = "readwrite",
    ) -> None:
        if mode not in CACHE_MODES:
            raise ValueError(f"Unsupported extraction cache mode: {mode}")
        self.root = Path(root)
        self.mode: CacheMode = mode
        self.stats = CacheStats()

    def __repr__(self) -> str:
        return f"CacheStore(root={str(self.root)!r}, mode={self.mode!r})"

    # -- legacy flat layout -------------------------------------------------

    def path_for(self, key: str) -> Path:
        """Return the flat legacy path for a raw-response ``key``."""

        return self.root / f"{key}.json"

    def get(self, key: str) -> Any | None:
        """Read one raw response from the flat legacy layout.

        A file that cannot be read or parsed is a miss, the same as a
        missing one: a racing or crashed writer can replace or remove the
        file between this check and the read, and the handle opened for the
        old file can then raise ``OSError`` (for example ``ESTALE`` on a
        network filesystem) instead of returning content.
        """

        path = self.path_for(key)
        if not path.exists():
            return None
        try:
            return strict_json_loads(path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError) as exc:
            print(
                f"extraction cache: ignoring unreadable response {path.name} "
                f"({type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
            return None

    def set(self, key: str, payload: Any) -> None:
        """Write one raw response to the flat legacy layout, atomically."""

        _atomic_write_text(
            self.path_for(key),
            json.dumps(payload, sort_keys=True, allow_nan=False),
        )

    # -- entry layout -------------------------------------------------------

    def entry_path(self, key: str) -> Path:
        """Return the sharded path holding one extraction entry.

        The path is a function of the key alone, so extractor configs that
        differ only in name share the entry rather than each filling their own
        directory with identical calls.
        """

        return self.root / key[:2] / f"{key}.json"

    def has_entry(self, key: str) -> bool:
        """Report whether one readable entry is on disk, without counting a hit.

        Existence alone is insufficient in read-only mode: a malformed or
        misplaced file must be reported as a miss so the caller fails closed
        instead of trying to contact a hosted provider.
        """

        if self.mode == "off":
            return False
        path = self.entry_path(key)
        if not path.exists():
            return False
        try:
            entry = CacheEntry.from_dict(
                strict_json_loads(path.read_text(encoding="utf-8"))
            )
        except (OSError, TypeError, ValueError):
            return False
        return _entry_identity_matches_key(entry, key) and _entry_payload_matches_digest(entry)

    def load_entry(self, key: str) -> CacheEntry | None:
        """Return one cached entry, or ``None`` on a miss.

        An entry that cannot be read, or that records a key other than the one
        that opened it, counts as a miss rather than a hit. Either kind of
        failure records the file's device and inode before the read is
        attempted, so that cleanup (see :func:`_remove_if_same_file`) can tell
        a still-bad file from one a racing writer has since replaced with a
        good entry, and delete only the former.
        """

        if self.mode == "off":
            return None
        path = self.entry_path(key)
        try:
            identity_before_read = path.stat()
        except OSError:
            self.stats.misses += 1
            return None
        try:
            entry = CacheEntry.from_dict(
                strict_json_loads(path.read_text(encoding="utf-8"))
            )
        except (OSError, TypeError, ValueError) as exc:
            # A truncated or interleaved file is not evidence about the model:
            # a crashed or racing writer can leave one behind, and a cache that
            # poisons every later run is worse than one that re-extracts. Treat
            # it as a miss, and drop it when this run is allowed to write - but
            # only if it is still the same file this call opened; see
            # _remove_if_same_file.
            print(
                f"extraction cache: discarding unreadable entry {path.name} "
                f"({type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
            if self.mode == "readwrite":
                _remove_if_same_file(path, identity_before_read)
            self.stats.misses += 1
            return None
        if not _entry_identity_matches_key(entry, key):
            # The path is a function of the key, so a file whose stored key is
            # not the key that opened it, or whose identity was hand-edited,
            # was misplaced by a copy or merge. Serving it would answer one
            # lookup with another lookup's model output, which is a wrong
            # number rather than a slow one. Treat it as a miss, on the same
            # terms as an unreadable entry, and drop it under the same identity
            # check.
            print(
                f"extraction cache: discarding entry {path.name} whose key or "
                f"identity does not match requested key {key}; "
                f"recorded key {entry.key}",
                file=sys.stderr,
            )
            if self.mode == "readwrite":
                _remove_if_same_file(path, identity_before_read)
            self.stats.misses += 1
            return None
        if not _entry_payload_matches_digest(entry):
            print(
                f"extraction cache: discarding entry {path.name} with an invalid "
                f"payload digest for requested key {key}; integrity status "
                f"{entry.payload_integrity_status}",
                file=sys.stderr,
            )
            if self.mode == "readwrite":
                _remove_if_same_file(path, identity_before_read)
            self.stats.misses += 1
            return None
        self.stats.hits += 1
        return entry

    def _write_entry(self, entry: CacheEntry) -> None:
        """Write one entry atomically, without touching the statistics.

        Write then rename so a killed job never leaves a truncated entry that
        a later read would mistake for a hit; see :func:`_atomic_write_text`.
        """

        _atomic_write_text(
            self.entry_path(entry.key),
            json.dumps(entry.to_dict(), sort_keys=True, allow_nan=False),
        )

    def store_entry(self, entry: CacheEntry) -> None:
        """Persist one entry, unless the cache is read-only or disabled."""

        if self.mode != "readwrite":
            return
        existing = self.peek_entry(entry.key)
        if existing is not None:
            for extractor_id in existing.extractor_ids:
                entry.with_extractor_id(extractor_id)
            # Keep provenance fields written by an older producer when the
            # replacement entry does not have a value for them.  New values
            # win, so a rerun can repair incomplete metadata deterministically.
            entry.metadata = {**existing.metadata, **entry.metadata}
        self._write_entry(entry)
        self.stats.writes += 1

    def peek_entry(self, key: str) -> CacheEntry | None:
        """Return one entry without counting a hit or a miss.

        An entry that cannot be read or parsed is treated as absent, the same
        as :meth:`load_entry`: a racing writer on a shared filesystem can
        replace or remove the file between the existence check and the read,
        and the handle opened for the old file can then raise ``OSError``
        (for example ``ESTALE`` on a network filesystem) instead of returning
        content. Unlike :meth:`load_entry`, this never deletes the file:
        ``peek_entry`` is only called from :meth:`store_entry`, whose caller
        is about to overwrite the path anyway, so there is nothing to protect
        by dropping it here.
        """

        path = self.entry_path(key)
        if not path.exists():
            return None
        try:
            entry = CacheEntry.from_dict(
                strict_json_loads(path.read_text(encoding="utf-8"))
            )
        except (OSError, TypeError, ValueError) as exc:
            print(
                f"extraction cache: ignoring unreadable entry {path.name} while "
                f"checking for one to merge into ({type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
            return None
        if not _entry_identity_matches_key(entry, key):
            return None
        if not _entry_payload_matches_digest(entry):
            return None
        return entry

    def note_extractor_id(self, entry: CacheEntry, extractor_id: str) -> None:
        """Record that ``extractor_id`` used ``entry``, if it is not listed yet.

        The list is operator bookkeeping rather than part of the key, so this
        rewrites the entry at most once per extractor id, and a lost append
        under concurrent writers costs nothing but a line in a listing.
        """

        if self.mode != "readwrite" or extractor_id in entry.extractor_ids:
            return
        self._write_entry(entry.with_extractor_id(extractor_id))

    def missing_keys(self, keys: Iterable[str]) -> list[str]:
        """Return the subset of ``keys`` with no entry on disk, in order."""

        return [key for key in keys if not self.has_entry(key)]

    def require_cached(self, extractor_id: str, keys: Sequence[str]) -> None:
        """Raise in ``read`` mode when any of ``keys`` is not cached.

        ``extractor_id`` names the arm in the error only; the lookup itself is
        keyed by content.
        """

        if self.mode != "read":
            return
        missing = self.missing_keys(keys)
        if not missing:
            return
        raise ExtractionCacheMiss(
            f"Extraction cache miss for extractor {extractor_id!r}: "
            f"{len(missing)} of {len(keys)} documents are not cached under "
            f"{self.root}. Populate the cache with "
            "`python -m textpredopt.experiments.run_extract --dataset "
            "DATASET_CONFIG --extractor EXTRACTOR_CONFIG "
            "--extraction-cache readwrite`, or rerun with "
            "`--extraction-cache readwrite` to fill misses live."
        )

    def iter_entries(self) -> Iterator[CacheEntry]:
        """Yield every entry under the root, in sorted path order.

        This is a full scan.  Entries shard by content hash, so an operator
        question about one extractor id is answered by reading the entries and
        filtering on the ids they record, not by opening one directory.

        A concurrent writer can replace or remove an entry while this scan is
        in flight; an entry that cannot be read or parsed at that moment is
        skipped rather than failing the whole listing. This is read-only
        bookkeeping, so unlike :meth:`load_entry` there is nothing to drop.
        """

        if not self.root.exists():
            return
        for path in sorted(self.root.glob("*/*.json")):
            try:
                entry = CacheEntry.from_dict(
                    strict_json_loads(path.read_text(encoding="utf-8"))
                )
            except (OSError, TypeError, ValueError) as exc:
                print(
                    f"extraction cache: skipping unreadable entry {path.name} "
                    f"during scan ({type(exc).__name__}: {exc})",
                    file=sys.stderr,
                )
                continue
            if _entry_payload_matches_digest(entry):
                yield entry

    def keys_for_extractor(self, extractor_id: str) -> list[str]:
        """Return the keys of every entry recorded against ``extractor_id``."""

        return [
            entry.key
            for entry in self.iter_entries()
            if extractor_id in entry.extractor_ids
        ]


def extractor_uses_cache(extractor_config: Mapping[str, Any]) -> bool:
    """Report whether an extractor config names a cache-served extractor."""

    extractor_type = str(extractor_config.get("extractor", ""))
    if (
        extractor_type in CACHED_EXTRACTOR_TYPES
        or extractor_type == "embeddings_local_cpu"
    ):
        return True
    wrapped = extractor_config.get("wrapped_extractor")
    return isinstance(wrapped, Mapping) and extractor_uses_cache(wrapped)


def resolve_cache_mode(
    requested: str | None,
    extractor_configs: Iterable[Mapping[str, Any]],
    *,
    default_when_cached: CacheMode = "read",
) -> CacheMode:
    """Resolve an explicit mode, or default from the arms in play.

    Without an explicit request the mode is ``default_when_cached`` when any arm
    is served by the cache and ``off`` otherwise, so non-LLM sweeps behave
    exactly as they did before the cache existed.
    """

    if requested is not None:
        if requested not in CACHE_MODES:
            raise ValueError(f"Unsupported extraction cache mode: {requested}")
        return requested  # type: ignore[return-value]
    if any(extractor_uses_cache(config) for config in extractor_configs):
        return default_when_cached
    return "off"


def open_extraction_cache(
    mode: CacheMode, cache_dir: str | Path | None = None
) -> CacheStore | None:
    """Return a cache for ``mode``, or ``None`` when caching is off."""

    if mode == "off":
        return None
    root = Path(cache_dir) if cache_dir is not None else default_extraction_cache_dir()
    return CacheStore(root, mode=mode)


def add_extraction_cache_arguments(
    parser: argparse.ArgumentParser, *, default_when_cached: CacheMode = "read"
) -> None:
    """Add the shared ``--extraction-cache`` flags to a command-line parser."""

    parser.add_argument(
        "--extraction-cache",
        choices=CACHE_MODES,
        default=None,
        help=(
            "Persistent extraction cache mode. Defaults to "
            f"'{default_when_cached}' when an LLM or embedding arm is present "
            "and 'off' otherwise."
        ),
    )
    parser.add_argument(
        "--extraction-cache-dir",
        default=None,
        help=(
            "Directory holding the extraction cache. Defaults to "
            f"${{{DATA_ROOT_ENV_VAR}}}/{EXTRACTION_CACHE_DIRNAME}."
        ),
    )


__all__ = [
    "CACHED_EXTRACTOR_TYPES",
    "CACHE_FORMAT_VERSION",
    "CACHE_MODES",
    "CacheEntry",
    "CacheMode",
    "CacheStats",
    "CacheStore",
    "EXTRACTION_CACHE_DIRNAME",
    "ExtractionCacheMiss",
    "LEGACY_CACHE_ROOT",
    "add_extraction_cache_arguments",
    "canonical_json",
    "content_digest",
    "default_extraction_cache_dir",
    "extraction_cache_key",
    "extraction_identity",
    "extractor_uses_cache",
    "open_extraction_cache",
    "resolve_cache_mode",
    "stable_cache_key",
    "text_digest",
]
