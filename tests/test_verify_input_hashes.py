"""Input verification works across machines and distinguishes changed content."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.verify_input_hashes import main, sha256_file


def test_verifier_hashes_inputs_and_ignores_provenance(tmp_path: Path) -> None:
    roots = [tmp_path / name for name in ("first-build", "second-build")]
    for index, root in enumerate(roots):
        root.mkdir()
        (root / "train.jsonl").write_text('{"fixture": 1}\n')
        (root / "manifest.json").write_text(json.dumps({"root": str(root), "timestamp": index}))
    manifest = tmp_path / "manifest.json"
    pins = [{"path": name, "sha256": sha256_file(roots[0] / name)}
            for name in ("train.jsonl", "manifest.json")]
    manifest.write_text(json.dumps({"outputs": pins}))
    assert main([str(manifest), "--root", str(roots[1])]) == 0
    manifest.write_text(json.dumps({"inputs": pins[:1], "provenance": pins[1:]}))
    assert main([str(manifest), "--root", str(roots[1])]) == 0
    (roots[1] / "train.jsonl").write_text('{"fixture": 2}\n')
    assert main([str(manifest), "--root", str(roots[1])]) == 1
