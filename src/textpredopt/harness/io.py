"""JSONL I/O helpers for benchmark records."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar

T = TypeVar("T")


def write_jsonl(records: Iterable[Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = record.to_dict() if hasattr(record, "to_dict") else record
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
    return target


def read_jsonl(path: str | Path, loader: Callable[[dict[str, Any]], T] | None = None) -> list[T | dict[str, Any]]:
    items: list[T | dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)
            items.append(loader(payload) if loader is not None else payload)
    return items


def write_json(payload: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return target
