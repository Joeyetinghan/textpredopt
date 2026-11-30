"""JSON, hashing, and atomic file writes shared by build, run, and evaluate."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TextIO


def require_distinct_output(output: Path, *inputs: Path | None) -> None:
    """Reject an output that resolves to any supplied input, including through symlinks."""
    destination = os.path.realpath(output)
    for source in inputs:
        if source is not None and os.path.realpath(source) == destination:
            raise ValueError(f"Output path resolves to input file {source.name!r}")


def digest(raw: bytes) -> str:
    """Return the SHA-256 hex digest of a byte string."""
    return hashlib.sha256(raw).hexdigest()


def json_text(value: Any) -> str:
    """Encode portable JSON with stable key order and no nonfinite numbers."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def json_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Yield each nonempty JSON line from a UTF-8 file."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


@contextmanager
def atomic_text(path: Path) -> Iterator[TextIO]:
    """Publish a text file only after its writer finishes successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write JSON lines atomically, streaming the input rows."""
    with atomic_text(path) as stream:
        for row in rows:
            stream.write(json_text(row) + "\n")
