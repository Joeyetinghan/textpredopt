"""Concurrent writes of one content-addressed cache key must not fail a job."""

from __future__ import annotations

import multiprocessing as mp
from pathlib import Path

import pytest

from textpredopt.representations.cache import CacheEntry, CacheStore


def _store(args: tuple[str, str]) -> str:
    """Write the shared key from a separate process and report the outcome."""

    root, key = args
    store = CacheStore(root=Path(root), mode="readwrite")
    entry = CacheEntry(
        key=key,
        identity={"documents": ["shared"], "extractor": "llm_json"},
        payload={"value": 1.0},
        raw_output='{"value": 1.0}',
        parse_ok=True,
        elapsed_seconds=0.1,
        extractor_ids=["llm_json_probe"],
    )
    try:
        store.store_entry(entry)
    except Exception as exc:  # noqa: BLE001 - the point of the test
        return f"{type(exc).__name__}: {exc}"
    return "ok"


def test_parallel_writes_of_one_key_all_succeed(tmp_path: Path) -> None:
    """Array tasks sharing a document write the same key without failing."""

    key = "a" * 64
    with mp.get_context("spawn").Pool(8) as pool:
        outcomes = pool.map(_store, [(str(tmp_path), key)] * 8)

    assert outcomes == ["ok"] * 8, outcomes
    store = CacheStore(root=tmp_path, mode="read")
    assert store.peek_entry(key) is not None
    leftovers = [p.name for p in tmp_path.rglob("*.partial")]
    assert leftovers == [], leftovers


def test_a_corrupt_entry_is_a_miss_not_a_crash(tmp_path: Path) -> None:
    """A racing writer's interleaved file must not poison every later run."""

    key = "b" * 64
    store = CacheStore(root=tmp_path, mode="readwrite")
    path = store.entry_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Two complete objects in one file: exactly what the fixed-temp-name race
    # produced on the cluster.
    path.write_text('{"key": "x"}{"key": "y"}', encoding="utf-8")

    assert store.load_entry(key) is None
    assert not path.exists(), "a writable run should drop the unreadable entry"

    path.write_text('{"key": "x"}{"key": "y"}', encoding="utf-8")
    read_only = CacheStore(root=tmp_path, mode="read")
    assert read_only.load_entry(key) is None
    assert path.exists(), "a read-only run must not delete cache files"


def test_peek_entry_survives_a_racing_writers_stale_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read that raises a stale file handle is a miss, not a crash.

    This reproduces the cluster failure without a network filesystem:
    ``peek_entry`` sees the file with ``exists()``, but by the time it opens
    the file for reading, a racing writer has replaced it and the handle for
    the old file raises ``OSError``. ``store_entry`` calls ``peek_entry`` on
    its way to writing, so it must complete despite that failure.
    """

    key = "c" * 64
    store = CacheStore(root=tmp_path, mode="readwrite")
    path = store.entry_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"key": "c"}', encoding="utf-8")

    original_read_text = Path.read_text

    def _stale_read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self == path:
            raise OSError(116, "Stale file handle")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _stale_read_text)

    assert store.peek_entry(key) is None

    entry = CacheEntry(
        key=key,
        identity={"documents": ["shared"], "extractor": "llm_json"},
        payload={"value": 1.0},
        raw_output='{"value": 1.0}',
        parse_ok=True,
        elapsed_seconds=0.1,
        extractor_ids=["llm_json_probe"],
    )
    store.store_entry(entry)  # must not raise despite peek_entry's failed read
    assert store.stats.writes == 1


def test_cleanup_does_not_delete_a_second_writers_good_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``load_entry`` must delete only the file it failed to read, never a
    replacement that a second writer put at the same path in the meantime.

    This reproduces the reported race without a network filesystem. Writer A
    opens the entry and its read fails (a stale handle from a racing
    replace, modeled here as ``read_text`` raising ``OSError``). Before A's
    cleanup runs, writer B has already replaced the path with a complete,
    good entry via the normal atomic write path. A's cleanup must leave that
    entry alone: deleting it by path, rather than by the file A actually
    opened, would destroy work B just finished.
    """

    key = "d" * 64
    store = CacheStore(root=tmp_path, mode="readwrite")
    path = store.entry_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"key": "d"}', encoding="utf-8")  # writer A's stale target

    good_entry = CacheEntry(
        key=key,
        identity={"documents": ["shared"], "extractor": "llm_json"},
        payload={"value": 2.0},
        raw_output='{"value": 2.0}',
        parse_ok=True,
        elapsed_seconds=0.2,
        extractor_ids=["llm_json_probe_b"],
    )

    original_read_text = Path.read_text
    triggered = {"n": 0}

    def _racing_read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self == path and triggered["n"] == 0:
            triggered["n"] += 1
            # Writer B finishes a complete, good write of the same key while
            # writer A's read of the old file is still in flight.
            second_writer = CacheStore(root=tmp_path, mode="readwrite")
            second_writer._write_entry(good_entry)
            raise OSError(116, "Stale file handle")
        return original_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _racing_read_text)

    assert store.load_entry(key) is None  # writer A sees a miss, as expected

    survivor = CacheStore(root=tmp_path, mode="read").peek_entry(key)
    assert survivor is not None, "writer B's good entry must survive writer A's cleanup"
    assert survivor.payload == {"value": 2.0}
