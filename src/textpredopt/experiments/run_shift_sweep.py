"""Measure how the representation ranking changes across distribution-shift splits.

This is the experiment behind the benchmark's headline finding: perfect semantic
extraction (``oracle_semantic``) is far the best arm in distribution and the *worst*
arm on the held-out regime split, where a lexical arm that extracts less faithfully
degrades more gracefully. Run it with::

    python -m textpredopt.experiments.run_shift_sweep --seeds 10

It uses no external data, no API keys and no LLM calls, so any clone can reproduce it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from textpredopt.harness.config import load_config
from textpredopt.experiments.common import (
    generate_instances,
    load_experiment_bundle,
    run_extraction,
    run_optimization,
    run_prediction,
)
from textpredopt.experiments.sweep_statistics import paired_bootstrap
from textpredopt.representations.cache import (
    CacheStore,
    add_extraction_cache_arguments,
    open_extraction_cache,
    resolve_cache_mode,
)

DEFAULT_ARMS = ("structured_only", "tfidf", "regex_lexicon", "oracle_semantic")
DEFAULT_SPLITS = ("test_id", "test_ood_style", "test_ood_regime")


def arm_extractor_configs(template: Path, arms: tuple[str, ...]) -> list[dict[str, Any]]:
    """Load the extractor config each arm name resolves to, as the sweep does."""

    directory = template.parent.parent / "extractor"
    return [load_config(directory / f"{arm}.yaml") for arm in arms]


def _regret_by_split(
    config_path: Path,
    splits: tuple[str, ...],
    *,
    cache_store: CacheStore | None = None,
) -> dict[str, float]:
    bundle = load_experiment_bundle(config_path)
    instances = generate_instances(bundle)
    extractions = run_extraction(bundle, instances, cache_store=cache_store)
    decisions = run_optimization(
        bundle,
        instances,
        run_prediction(bundle, instances, extractions, cache_store=cache_store),
        extractions,
    )
    return {s: float(np.mean([d.regret for d in decisions[s]])) for s in splits}


def run_sweep(
    *,
    seeds: int,
    arms: tuple[str, ...],
    splits: tuple[str, ...],
    template: Path,
    reference: str,
    artifact_dir: Path,
    extraction_cache_mode: str | None = None,
    extraction_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run every arm at every seed and return per-split regret plus paired contrasts."""

    cache_mode = resolve_cache_mode(
        extraction_cache_mode, arm_extractor_configs(template, arms)
    )
    cache_store = open_extraction_cache(cache_mode, extraction_cache_dir)
    base = json.loads(template.read_text(encoding="utf-8"))
    acc: dict[str, dict[str, list[float]]] = {a: {s: [] for s in splits} for a in arms}
    scratch = template.parent / "_shift_sweep_tmp.yaml"
    try:
        for seed in range(7, 7 + seeds):
            for arm in arms:
                scratch.write_text(
                    json.dumps(
                        {
                            **base,
                            "name": f"shift_sweep_{arm}",
                            "extractor": f"../extractor/{arm}.yaml",
                            "artifact_dir": str(artifact_dir / "_runs"),
                            "evaluation_splits": list(splits),
                            "seed": seed,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                for split, regret in _regret_by_split(
                    scratch, splits, cache_store=cache_store
                ).items():
                    acc[arm][split].append(regret)
    finally:
        scratch.unlink(missing_ok=True)

    contrasts = {
        f"{arm}_minus_{reference}": {
            s: paired_bootstrap(acc[arm][s], acc[reference][s]) for s in splits
        }
        for arm in arms
        if arm != reference
    }
    return {
        "seeds": seeds,
        "reference": reference,
        "extraction_cache_mode": cache_mode,
        "regret": acc,
        "contrasts": contrasts,
    }


def render_markdown(result: dict[str, Any]) -> str:
    splits = list(next(iter(result["regret"].values())).keys())
    lines = [
        f"# Distribution-shift sweep ({result['seeds']} seeds)",
        "",
        "Mean regret (lower is better), plus or minus the standard error over seeds.",
        "",
        "| arm | " + " | ".join(s.replace("test_", "") for s in splits) + " |",
        "| --- | " + " | ".join("---:" for _ in splits) + " |",
    ]
    for arm, by_split in result["regret"].items():
        cells = []
        for s in splits:
            v = np.asarray(by_split[s], dtype=float)
            cells.append(f"{v.mean():.1f} ± {v.std(ddof=1) / np.sqrt(v.size):.1f}")
        lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")
    lines += ["", f"## Paired contrasts against `{result['reference']}`", ""]
    lines.append("Positive means the arm is WORSE than the reference.")
    lines.append("")
    lines.append("| contrast | split | difference | 95% CI | significant |")
    lines.append("| --- | --- | ---: | --- | --- |")
    for name, by_split in result["contrasts"].items():
        for s, st in by_split.items():
            ci = f"[{st['ci_95'][0]:.1f}, {st['ci_95'][1]:.1f}]"
            lines.append(
                f"| `{name}` | `{s}` | {st['mean']:.1f} | {ci} | "
                f"{'yes' if st['significant'] else 'no'} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--reference", default="structured_only")
    parser.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS))
    parser.add_argument(
        "--template", default="configs/experiment/full_llm_json_ollama_phi4.yaml"
    )
    parser.add_argument("--artifact-dir", default="artifacts/shift_sweep")
    add_extraction_cache_arguments(parser)
    args = parser.parse_args()

    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    result = run_sweep(
        seeds=args.seeds,
        arms=tuple(args.arms),
        splits=DEFAULT_SPLITS,
        template=Path(args.template),
        reference=args.reference,
        artifact_dir=artifact_dir,
        extraction_cache_mode=args.extraction_cache,
        extraction_cache_dir=args.extraction_cache_dir,
    )
    (artifact_dir / "shift_sweep.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    markdown = render_markdown(result)
    (artifact_dir / "shift_sweep.md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
