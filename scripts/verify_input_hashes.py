#!/usr/bin/env python3
"""Check staged input files against a sha256 manifest stored with a task.

Usage:
    python scripts/verify_input_hashes.py tasks/demandshift_inventory_v2/inputs.sha256.json \
        --root "${TEXTPREDOPT_DATA}/demandshift_inventory_v2_fresh_generator32_v1"
    python scripts/verify_input_hashes.py tasks/amazon_assortment/inputs.sha256.json \
        --raw-root "${TEXTPREDOPT_DATA}" --raw-only

``--root`` is the directory the manifest's ``inputs`` paths are relative to. Raw source
paths are relative to ``--raw-root`` (default ``${TEXTPREDOPT_DATA:-data}``).
Build provenance does not affect verification.
Exit status is 0 when every checked file matches, 1 otherwise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(entries: list[dict], root: Path, label: str) -> int:
    """Count missing files and digest mismatches."""
    bad = 0
    for entry in entries:
        target = root / entry["path"]
        if not target.is_file():
            print(f"MISSING  {label} {entry['path']}")
            bad += 1
        elif sha256_file(target) != entry["sha256"]:
            print(f"MISMATCH {label} {entry['path']}")
            bad += 1
    print(f"{label}: {len(entries) - bad}/{len(entries)} match")
    return bad


def main(argv: list[str] | None = None) -> int:
    """Verify the manifest's content pins."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--root", type=Path, help="directory the staged input paths are relative to")
    parser.add_argument("--raw-root", type=Path, help="directory the raw source paths are relative to")
    parser.add_argument("--raw-only", action="store_true", help="check raw sources only")
    args = parser.parse_args(argv)
    manifest = json.loads(args.manifest.read_text())
    data_root = Path(os.environ.get("TEXTPREDOPT_DATA", "data"))
    bad = 0
    if manifest.get("raw_sources"):
        bad += check(manifest["raw_sources"], args.raw_root or data_root, "raw")
    if not args.raw_only:
        inputs = manifest.get("inputs")
        if inputs is None:
            inputs = [entry for entry in manifest["outputs"]
                      if Path(entry["path"]).name != "manifest.json"]
        bad += check(inputs, args.root or data_root, "inputs")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
