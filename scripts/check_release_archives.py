"""Check distribution structure and licensing without extracting archive members.

This checks package contents and prohibited paths, not corpus provenance or
redistribution rights. Final content and rights review remains separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
import zipfile
from pathlib import Path, PurePosixPath


REQUIRED_MODULES = {
    "textpredopt/harness/evaluation_evidence.py",
    "textpredopt/adapters/amazon_reviews.py",
    "textpredopt/pipeline/evaluate.py",
}
PROHIBITED_PARTS = {"artifacts", "archive", ".git", ".env"}


def check_names(names: list[str], *, wheel: bool) -> None:
    if len(set(names)) != len(names):
        raise ValueError("duplicate archive member")
    for name in names:
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name:
            raise ValueError(f"unsafe archive path: {name}")
        if PROHIBITED_PARTS.intersection(path.parts):
            raise ValueError(f"private/recovery path in distribution: {name}")
    paths = set(names)
    if wheel:
        missing = REQUIRED_MODULES - paths
        if missing:
            raise ValueError(f"missing runtime modules: {sorted(missing)}")
        if not any(
            p.endswith((".dist-info/LICENSE", ".dist-info/licenses/LICENSE"))
            for p in paths
        ):
            raise ValueError("wheel is missing LICENSE")
    else:
        roots = {PurePosixPath(name).parts[0] for name in names if name}
        if len(roots) != 1:
            raise ValueError("source archive must have one root directory")
        root = roots.pop()
        for name in ("LICENSE", "pyproject.toml", "scripts/check_release_archives.py"):
            if f"{root}/{name}" not in paths:
                raise ValueError(f"source archive is missing {name}")


def check_directory(directory: Path) -> dict:
    wheels = list(directory.glob("*.whl"))
    sources = list(directory.glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise ValueError("expected exactly one wheel and one source archive")
    records = []
    for path in wheels + sources:
        wheel = path.suffix == ".whl"
        if wheel:
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
        else:
            with tarfile.open(path, "r:gz") as archive:
                members = archive.getmembers()
                if any(not (m.isfile() or m.isdir()) for m in members):
                    raise ValueError("source archive contains a link or special member")
                names = [m.name for m in members]
        check_names(names, wheel=wheel)
        records.append({
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "members": len(names),
        })
    return {"status": "PASS", "scope": "structure, required files and licensing", "archives": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check_directory(parser.parse_args().directory), indent=2))
