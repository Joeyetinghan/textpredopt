"""Emit one-at-a-time hyperparameter sensitivity from a multiseed report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from textpredopt.benchmark.io import write_json
from textpredopt.harness.multiseed_schema import MultiSeedReport


def write_hyperparameter_sensitivity(
    multiseed_report: str | Path,
    *,
    output_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Write JSON/Markdown test-regret curves with other settings held selected."""

    source = Path(multiseed_report)
    report = MultiSeedReport.from_dict(json.loads(source.read_text()))
    sensitivity = report.get("hyperparameter_sensitivity")
    if not isinstance(sensitivity, dict) or not sensitivity:
        raise ValueError("Multiseed report does not contain hyperparameter sensitivity data")
    target_dir = Path(output_dir) if output_dir is not None else source.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "source_multiseed_report": str(source),
        "seeds": report["seeds"],
        "note": "For each seed and criterion, non-varied hyperparameters are held at that seed's selected values.",
        "arms": sensitivity,
    }
    json_path = target_dir / "hyperparameter_sensitivity.json"
    markdown_path = target_dir / "hyperparameter_sensitivity.md"
    write_json(payload, json_path)
    lines = [
        "# Hyperparameter sensitivity",
        "",
        (
            "Each row varies one hyperparameter. For every seed and selection criterion, "
            "all other hyperparameters remain at that seed's selected values."
        ),
        "",
        "| arm | criterion | split | hyperparameter | value | mean test regret |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for arm_id, criteria in sensitivity.items():
        for criterion, parameters in criteria.items():
            for parameter, splits in parameters.items():
                for split, values in splits.items():
                    for entry in values.values():
                        lines.append(
                            f"| `{arm_id}` | `{criterion}` | `{split}` | `{parameter}` | "
                            f"`{json.dumps(entry['value'])}` | {entry['mean_test_regret']:.3f} |"
                        )
    markdown_path.write_text("\n".join(lines) + "\n")
    return json_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--multiseed-report", required=True)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    paths = write_hyperparameter_sensitivity(
        args.multiseed_report, output_dir=args.output_dir
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
