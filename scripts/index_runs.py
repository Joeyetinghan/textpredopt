"""Index the JSONL run records under artifacts/runs into output/run-index.md."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

RUNS_DIR = Path("artifacts/runs")
TARGET = Path("output/run-index.md")


def summarize(path: Path) -> dict[str, object]:
    """Return a one-row summary of a single JSONL run-record file."""

    calls = 0
    parsed = 0
    providers: Counter[str] = Counter()
    models: Counter[str] = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        calls += 1
        parsed += int(bool(row.get("parse_ok", row.get("parse_success", False))))
        if row.get("provider"):
            providers[str(row["provider"])] += 1
        if row.get("model"):
            models[str(row["model"])] += 1
    return {
        "file": path.name,
        "calls": calls,
        "parse_rate": (parsed / calls) if calls else 0.0,
        "provider": providers.most_common(1)[0][0] if providers else "-",
        "model": models.most_common(1)[0][0] if models else "-",
    }


def main() -> None:
    """Write the local index, whether or not run records have been staged."""
    rows = [summarize(p) for p in sorted(RUNS_DIR.glob("*.jsonl"))] if RUNS_DIR.is_dir() else []
    lines = ["# Run index\n\n"]
    if not rows:
        lines.append("_No run records staged in this checkout._\n")
    else:
        lines.append("| file | provider | model | calls | parse rate |\n")
        lines.append("| --- | --- | --- | ---: | ---: |\n")
        for r in rows:
            lines.append(
                f"| `{r['file']}` | {r['provider']} | `{r['model']}` | "
                f"{r['calls']} | {r['parse_rate']:.2f} |\n"
            )
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text("".join(lines), encoding="utf-8")
    print(f"indexed {len(rows)} run-record file(s) into {TARGET}")


if __name__ == "__main__":
    main()
