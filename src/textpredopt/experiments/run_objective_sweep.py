"""Measure how the representation ranking changes when only the objective changes.

The audit found that the capacitated newsvendor's decision reads a quantile set by the
critical ratio and the capacity shadow price, not the median that pinball loss rewards. If
that is what governs decision value, then holding every prediction fixed and moving only
the objective should reorder representations. This experiment tests that on the synthetic
task with validation-tuned predictors and paired multi-seed statistics::

    python -m textpredopt.experiments.run_objective_sweep --seeds 10

It uses no external data, no API keys and no LLM calls. Predictions are made once per
(seed, arm) and re-optimised under every objective cell, so the only thing that varies
across cells is the objective.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

from textpredopt.experiments.common import (
    generate_instances,
    load_experiment_bundle,
    run_extraction,
    run_prediction,
)
from textpredopt.experiments.run_shift_sweep import arm_extractor_configs
from textpredopt.experiments.sweep_statistics import paired_bootstrap
from textpredopt.representations.cache import (
    add_extraction_cache_arguments,
    open_extraction_cache,
    resolve_cache_mode,
)
from textpredopt.structures.newsvendor_capacitated import (
    realized_profit,
    solve_capacitated_newsvendor,
)
from textpredopt.structures.newsvendor_oracle import saa_oracle_solution
from textpredopt.structures.scenarios import (
    prediction_records_by_instance,
    realized_demand_by_instance,
    scenarios_from_predictions,
    sku_params,
)

DEFAULT_ARMS = ("structured_only", "tfidf", "regex_lexicon", "oracle_semantic")
DEFAULT_CRITICAL_RATIOS = (0.10, 0.35, 0.65, 0.90)
DEFAULT_CAPACITY = ("binding", "slack")
PROBS = (0.25, 0.5, 0.25)


def reprice(params: dict[str, dict[str, Any]], critical_ratio: float) -> dict[str, dict[str, Any]]:
    """Rewrite unit cost and salvage so every SKU has the given newsvendor critical ratio.

    Sell price is held fixed; salvage is 15% of price; cost is placed so that
    ``(cost - salvage) / (price - salvage) == critical_ratio``. This moves the quantile the
    unconstrained optimum reads without touching demand or the predictions.
    """

    out = {}
    for sku_id, p in params.items():
        price = float(p["sell_price"])
        salvage = 0.15 * price
        cost = salvage + critical_ratio * (price - salvage)
        out[sku_id] = {**p, "sell_price": price, "unit_cost": cost, "salvage_value": salvage}
    return out


def objective_regret_for_cell(
    instances: list[Any],
    predictions: list[Any],
    *,
    critical_ratio: float,
    capacity_scale: float,
    seed: int,
    oracle_n_scenarios: int = 200,
) -> float:
    """Evaluate fixed predictions after repricing and rescaling the objective."""

    prediction_map = prediction_records_by_instance(predictions)
    regrets = []
    for instance in instances:
        params = reprice(sku_params(instance), critical_ratio)
        capacity = float(instance.optimization_metadata["capacity"]) * capacity_scale
        learned = solve_capacitated_newsvendor(
            sku_params=params,
            scenarios_by_sku=scenarios_from_predictions(prediction_map[instance.instance_id], PROBS),
            capacity=capacity,
        )
        repriced = _with_params(instance, params, capacity)
        oracle = saa_oracle_solution(
            repriced, n_scenarios=oracle_n_scenarios, seed=seed
        )
        realized = realized_demand_by_instance(instance)

        def profit(orders: dict[str, float]) -> float:
            return sum(
                realized_profit(
                    q,
                    realized_demand=realized[k],
                    sell_price=params[k]["sell_price"],
                    unit_cost=params[k]["unit_cost"],
                    salvage_value=params[k]["salvage_value"],
                )
                for k, q in orders.items()
            )

        regrets.append(profit(oracle.orders) - profit(learned.orders))
    return float(np.mean(regrets))


def _with_params(instance: Any, params: dict[str, dict[str, Any]], capacity: float) -> Any:
    """Return a shallow copy of the instance whose optimisation metadata is repriced."""

    from copy import copy

    clone = copy(instance)
    clone.optimization_metadata = {
        **instance.optimization_metadata,
        "capacity": capacity,
        "sku_params": [dict(sku_id=k, **{kk: v for kk, v in p.items() if kk != "sku_id"}) for k, p in params.items()],
    }
    return clone


def run_sweep(
    *,
    seeds: int,
    arms: tuple[str, ...],
    critical_ratios: tuple[float, ...],
    capacities: tuple[str, ...],
    template: Path,
    split: str,
    reference: str,
    artifact_dir: Path,
    extraction_cache_mode: str | None = None,
    extraction_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Predict once per (seed, arm); re-optimise under every objective cell."""

    cache_mode = resolve_cache_mode(
        extraction_cache_mode, arm_extractor_configs(template, arms)
    )
    cache_store = open_extraction_cache(cache_mode, extraction_cache_dir)
    base = json.loads(template.read_text(encoding="utf-8"))
    cap_scale = {"binding": 1.0, "slack": 4.0}
    cells = [(cr, cap) for cr in critical_ratios for cap in capacities]
    acc: dict[str, dict[str, list[float]]] = {
        a: {f"cr={cr}|cap={cap}": [] for cr, cap in cells} for a in arms
    }
    scratch = template.parent / "_objective_sweep_tmp.yaml"
    try:
        for seed in range(7, 7 + seeds):
            for arm in arms:
                scratch.write_text(
                    json.dumps(
                        {
                            **base,
                            "name": f"objective_sweep_{arm}",
                            "extractor": f"../extractor/{arm}.yaml",
                            "artifact_dir": str(artifact_dir / "_runs"),
                            "evaluation_splits": [split],
                            "seed": seed,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                bundle = load_experiment_bundle(scratch)
                instances = generate_instances(bundle)
                extractions = run_extraction(bundle, instances, cache_store=cache_store)
                predictions = run_prediction(
                    bundle, instances, extractions, cache_store=cache_store
                )[split]
                for cr, cap in cells:
                    acc[arm][f"cr={cr}|cap={cap}"].append(
                        objective_regret_for_cell(
                            instances[split],
                            predictions,
                            critical_ratio=cr,
                            capacity_scale=cap_scale[cap],
                            seed=seed,
                        )
                    )
    finally:
        scratch.unlink(missing_ok=True)

    # Rankings per cell and pairwise flips across cells, with paired CIs on the gap change.
    cell_names = list(next(iter(acc.values())).keys())
    rankings = {
        c: sorted(arms, key=lambda a: float(np.mean(acc[a][c]))) for c in cell_names
    }
    flips = []
    for c1, c2 in itertools.combinations(cell_names, 2):
        for a, b in itertools.combinations(arms, 2):
            gap1 = np.asarray(acc[a][c1]) - np.asarray(acc[b][c1])
            gap2 = np.asarray(acc[a][c2]) - np.asarray(acc[b][c2])
            if np.sign(gap1.mean()) != np.sign(gap2.mean()):
                stats = paired_bootstrap(list(gap2), list(gap1))
                flips.append({"pair": [a, b], "cells": [c1, c2],
                              "gap_change": stats["mean"], "ci_95": stats["ci_95"],
                              "significant": stats["significant"]})
    return {"seeds": seeds, "split": split, "reference": reference,
            "extraction_cache_mode": cache_mode,
            "regret": acc, "rankings": rankings, "flips": flips}


def render_markdown(result: dict[str, Any]) -> str:
    cells = list(next(iter(result["regret"].values())).keys())
    arms = list(result["regret"].keys())
    lines = [f"# Objective sweep ({result['seeds']} seeds, `{result['split']}`)", "",
             "Mean regret ± SE over seeds. Predictions are fixed per (seed, arm); only the objective changes.", "",
             "| arm | " + " | ".join(f"`{c}`" for c in cells) + " |",
             "| --- | " + " | ".join("---:" for _ in cells) + " |"]
    for a in arms:
        row = []
        for c in cells:
            v = np.asarray(result["regret"][a][c]); row.append(f"{v.mean():.1f} ± {v.std(ddof=1)/np.sqrt(v.size):.1f}")
        lines.append(f"| `{a}` | " + " | ".join(row) + " |")
    lines += ["", "## Ranking per cell (best first)", ""]
    for c, r in result["rankings"].items():
        lines.append(f"- `{c}`: " + " < ".join(f"`{a}`" for a in r))
    sig = [f for f in result["flips"] if f["significant"]]
    lines += ["", f"## Pairwise ordering flips between cells: {len(result['flips'])} observed, {len(sig)} significant", ""]
    if result["flips"]:
        lines.append("| pair | cells | gap change | 95% CI | significant |")
        lines.append("| --- | --- | ---: | --- | --- |")
        for f in result["flips"]:
            ci = f"[{f['ci_95'][0]:.1f}, {f['ci_95'][1]:.1f}]"
            lines.append(f"| `{f['pair'][0]}` vs `{f['pair'][1]}` | `{f['cells'][0]}` → `{f['cells'][1]}` | {f['gap_change']:.1f} | {ci} | {'yes' if f['significant'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--split", default="test_id")
    parser.add_argument("--reference", default="structured_only")
    parser.add_argument("--arms", nargs="*", default=list(DEFAULT_ARMS))
    parser.add_argument("--template", default="configs/experiment/full_llm_json_ollama_phi4.yaml")
    parser.add_argument("--artifact-dir", default="artifacts/objective_sweep")
    add_extraction_cache_arguments(parser)
    args = parser.parse_args()
    out = Path(args.artifact_dir); out.mkdir(parents=True, exist_ok=True)
    result = run_sweep(seeds=args.seeds, arms=tuple(args.arms), critical_ratios=DEFAULT_CRITICAL_RATIOS,
                       capacities=DEFAULT_CAPACITY, template=Path(args.template), split=args.split,
                       reference=args.reference, artifact_dir=out,
                       extraction_cache_mode=args.extraction_cache,
                       extraction_cache_dir=args.extraction_cache_dir)
    (out / "objective_sweep.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    md = render_markdown(result); (out / "objective_sweep.md").write_text(md, encoding="utf-8"); print(md)


if __name__ == "__main__":
    main()
