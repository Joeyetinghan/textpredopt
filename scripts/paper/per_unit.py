"""Collect per-test-period evaluation values for the paper scripts.

The table and figure builders that consume this module use one long-format CSV,
``per_unit.csv``, with one row per (task, predictor, method, unit):

    task, predictor, method, unit, loss, regret, regret_hashed

* task: inventory, assortment, patching, portfolio, fuel.
* predictor: linear, boosted, or direct (the LLM's own forecast).
* method: No-text, TF-IDF, Granite-Emb, EmbeddingGemma, Gemma-E2B-Pred, Gemma-E2B-Dec, Gemma-E2B-Direct,
  and the same for Gemma-E4B, Gemma-31B and GPT-6-Luna. Inventory may also carry True-state and Parsed-text.
* unit: a generator seed 7–38 for Inventory, a test-quarter selector 13–22 for
  Assortment, a month from 2025-06 through 2026-02 for Patching, a test-date
  index 1–10 for Portfolio, or a 63-week-window index 1–10 for Fuel. Units are
  sorted by seed for Inventory and chronologically for the four real-data tasks.
* loss: test prediction loss (pinball for quantile forecasts, Brier for probabilities).
* regret: test regret in task units.
* regret_hashed: Inventory No-text regret evaluated with hashed identifiers.

``collect`` builds this file from an evaluation-output directory with the layout written by the
test-period driver (``results/<model>/<task>/<method-key>-<unit>.json``, each with a ``rows`` list), plus any
number of flat CSV files in the same schema (for example the feature baselines):

    python scripts/paper/per_unit.py collect EVAL_DIR OUT.csv [--extra-csv FILE ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Iterable

from textpredopt.pipeline.configuration import COUNT_FIELDS, PROVENANCE_FIELDS
from textpredopt.pipeline.periods import ORIGIN_SEED_OFFSET
from textpredopt.pipeline.run import same_served_model
from textpredopt.prediction.reporting import headline_prediction_loss

TASKS = ("inventory", "assortment", "patching", "portfolio", "fuel")
TASK_LABEL = {"inventory": "Inventory", "assortment": "Assortment", "patching": "Patching",
              "portfolio": "Portfolio", "fuel": "Fuel"}
TASK_ALIAS = {
    "inventory": "inventory", "demandshift": "inventory", "inv": "inventory", "inventory planning": "inventory",
    "assortment": "assortment", "amazon": "assortment", "retail": "assortment", "retail assortment": "assortment",
    "patching": "patching", "cyber": "patching", "cyberpatch": "patching", "patch": "patching",
    "patch prioritization": "patching",
    "portfolio": "portfolio", "stocknet": "portfolio", "stock": "portfolio", "stock portfolio": "portfolio",
    "fuel": "fuel", "timemmd": "fuel",
}
# Expected test periods per task (all methods must cover them for a paired contrast).
UNITS: dict[str, list[Any]] = {
    "inventory": list(range(7, 39)),
    "assortment": list(range(13, 23)),
    "patching": ["2025-06", "2025-07", "2025-08", "2025-09", "2025-10", "2025-11", "2025-12", "2026-01", "2026-02"],
    "portfolio": list(range(1, 11)),
    "fuel": list(range(1, 11)),
}
PREDICTOR_ALIAS = {"linear": "linear", "hgb": "boosted", "boosted": "boosted", "direct": "direct"}
MODEL_NAMES = {"gemma_e2b": "Gemma-E2B", "gemma_e4b": "Gemma-E4B", "gemma_31b": "Gemma-31B", "gpt6_luna": "GPT-6-Luna"}
ARM_SUFFIX = {"pred": "Pred", "dec": "Dec", "direct": "Direct"}
# Feature methods (no LLM extraction): the "features" model directory, file prefix to method name.
FEATURE_METHODS = {"notext": "No-text", "tfidf": "TF-IDF", "granite": "Granite-Emb", "embgemma": "EmbeddingGemma"}
METRICS = ("loss", "regret", "regret_hashed", "mae", "pinball3")
FIELDS = ["task", "predictor", "method", "unit", *METRICS,
          "gate", *COUNT_FIELDS, *PROVENANCE_FIELDS, "serving_profile"]
# Published Direct results that were served differently from the public vLLM and OpenAI Batch backends.
# A row's own ``serving_profile`` value takes precedence over this table.
PUBLISHED_SERVING_PROFILES = {
    **{(t, "Gemma-E2B-Direct"): "ollama-4bit"
       for t in ("inventory", "fuel", "patching")},
    ("fuel", "GPT-6-Luna-Direct"): "codex-cli",
}
DEFAULT_SERVING_PROFILE = "default"
Key = tuple[str, str, str]


def canon_method(name: str) -> str:
    """Normalise a method label (TeX-style ``TF--IDF`` becomes ``TF-IDF``)."""
    return name.replace("--", "-").strip()


def canon_task(name: str) -> str:
    """Map any task alias to the canonical task key."""
    return TASK_ALIAS[name.strip().lower()]


def canon_unit(unit: int | str) -> int | str:
    """Parse numeric units with optional seed or origin prefixes, and preserve month strings."""
    s = str(unit).strip()
    if re.fullmatch(r"[0-9]{4}-[0-9]{2}", s):
        return s
    m = re.fullmatch(r"[so]?([0-9]+)", s)
    if not m:
        raise ValueError(f"Unrecognised unit {unit!r}")
    return int(m.group(1))


PAPER_SELECTION = "validation_loss"
MEDIAN_LOSS_TASKS = {"assortment", "portfolio"}


def _finite(value: str, column: str, key: Key, unit: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Nonfinite {column} {value!r} for {', '.join(key)}, unit {unit}")
    return number


def _check_csv_median_loss(row: dict[str, Any], expected: float) -> None:
    reported = row.get("loss")
    if reported not in (None, "") and not math.isclose(float(reported), expected, rel_tol=1e-9):
        raise ValueError(f"Loss {reported!r} disagrees with median pinball loss {expected} "
                         f"for {row['task']}, {row['method']}, unit {row['unit']}")


def read_per_unit(path: Path, *, ablation: str | None = None) -> dict[Key, dict[Any, dict[str, float]]]:
    """Read a per-unit CSV into {(task, predictor, method): {unit: {column: value}}}.

    Paper tables require selection by validation loss. A file selected by any other rule is read only
    when the caller names it as an ablation.
    """
    out: dict[Key, dict[Any, dict[str, float]]] = {}
    provenance: dict[tuple[str, ...], str] = {}
    with Path(path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("gate", "pass") not in ("", "pass"):
                continue
            key = (canon_task(row["task"]), PREDICTOR_ALIAS[row["predictor"]], canon_method(row["method"]))
            _check_provenance(provenance, key, row)
            rule = row.get("selection_rule") or ""
            if rule not in ("", PAPER_SELECTION) and not ablation:
                raise ValueError(f"Selection rule {rule!r} for {', '.join(key)} is not {PAPER_SELECTION!r}; "
                                 "read it with an explicit ablation label")
            unit = canon_unit(row["unit"])
            if unit in out.setdefault(key, {}):
                raise ValueError(f"Duplicate observation for {key}, unit {unit}")
            metrics = {c: _finite(row[c], c, key, unit) for c in METRICS if row.get(c) not in (None, "")}
            if key[0] in MEDIAN_LOSS_TASKS:
                loss = headline_prediction_loss(key[0], predictive=None, mae=metrics.get("mae"))
                _check_csv_median_loss(row, loss)
                metrics["loss"] = loss
            out[key][unit] = metrics
    return out


def series(data: dict[Key, dict[Any, dict[str, float]]], key: Key, column: str,
           units: Iterable[Any]) -> list[float] | None:
    """Values of one column over the expected units, or None when any unit is missing."""
    got = data.get(key)
    if got is None:
        return None
    vals = []
    for u in units:
        cell = got.get(u)
        if cell is None or column not in cell:
            return None
        vals.append(cell[column])
    return vals


def _result_unit(task: str, unit_raw: Any, path: Path) -> int | str:
    message = f"Unexpected test period {unit_raw!r} for {task} in {path.name}"
    try:
        unit = canon_unit(unit_raw)
    except ValueError as exc:
        raise ValueError(message) from exc
    units = UNITS[task]
    if task in ("fuel", "portfolio") and isinstance(unit, int) and unit - ORIGIN_SEED_OFFSET in units:
        unit -= ORIGIN_SEED_OFFSET
    if unit not in units:
        raise ValueError(message)
    return unit


def _score_fields(task: str, row: dict[str, Any], predictive: float | str | None) -> dict[str, Any]:
    fields = {key: row.get(key, "") for key in
              ("regret_hashed", "mae", "pinball3", "gate", *COUNT_FIELDS, *PROVENANCE_FIELDS, "serving_profile")}
    for key, legacy in (("usable_count", "usable_before_fallback"), ("fallback_count", "fallback_instances")):
        if fields[key] == "":
            fields[key] = row.get(legacy, "")
    if fields["gate"] not in ("", "pass"):
        return dict(fields, loss="", regret="")
    return dict(fields, loss=headline_prediction_loss(task, predictive=predictive, mae=fields["mae"]),
                regret=row["regret"])


def _is_linear_direct(row: dict[str, Any]) -> bool:
    """True for a Direct row whose fallback is the linear No-text forecast (direct-vs-linear or canonical direct)."""
    fam = str(row.get("family", ""))
    if fam == "direct-vs-linear":
        return True
    return fam == "direct" and str(row.get("notext_family") or "linear") == "linear"


def collect_results(eval_dir: Path) -> list[dict[str, Any]]:
    """Flatten ``results/<model>/<task>/<method-key>-<unit>.json`` files into per-unit rows."""
    eval_dir = Path(eval_dir)
    if not eval_dir.is_dir():
        raise NotADirectoryError(f"Expected an evaluation directory at {eval_dir}")
    rows: list[dict[str, Any]] = []
    for path in sorted((eval_dir / "results").glob("*/*/*.json")):
        model, task_raw = path.parts[-3], path.parts[-2]
        arm, _, unit_raw = path.stem.partition("-")
        if task_raw.lower() not in TASK_ALIAS:
            continue
        task = canon_task(task_raw)
        if model == "features" and arm in FEATURE_METHODS:
            method = FEATURE_METHODS[arm]
        elif model in MODEL_NAMES and arm in ARM_SUFFIX:
            method = f"{MODEL_NAMES[model]}-{ARM_SUFFIX[arm]}"
        else:
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        if task == "patching":
            unit_raw = result.get("origin", unit_raw)
        unit = _result_unit(task, unit_raw, path)
        picked: dict[str, dict[str, Any]] = {}
        eligible: list[dict[str, Any]] = []
        ineligible: list[str] = []
        for r in result["rows"]:
            fam = str(r.get("family", ""))
            if fam.startswith("direct"):
                if _is_linear_direct(r):
                    eligible.append(r)
                else:
                    ineligible.append(fam)
            elif fam in PREDICTOR_ALIAS:
                if PREDICTOR_ALIAS[fam] in picked:
                    raise ValueError(f"Ambiguous duplicate rows for family {fam!r} in {path.name}")
                picked[PREDICTOR_ALIAS[fam]] = r
        if len(eligible) > 1:
            raise ValueError(f"Ambiguous Direct rows in {path.name}: {len(eligible)} rows use the linear No-text fallback")
        if ineligible and not eligible:
            raise ValueError(f"No Direct row with the linear No-text fallback in {path.name} "
                             f"(found {', '.join(sorted(set(ineligible)))}); Table 2 Direct entries use direct-vs-linear")
        if eligible:
            picked["direct"] = eligible[0]
        for pred, r in picked.items():
            rows.append({"task": task, "predictor": pred, "method": method, "unit": unit,
                         **_score_fields(task, r, r.get("predictive", r.get("brier")))})
    return rows


def write_rows(rows: list[dict[str, Any]], out: Path) -> None:
    """Write rows in the canonical column order."""
    with Path(out).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS, restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _check_provenance(seen: dict[tuple[str, ...], str], key: Key, row: dict[str, Any]) -> None:
    task, predictor, method = key
    # Feature baselines and model arms share a task snapshot and configuration.
    # Direct's fallback always uses prediction selection, including in ablations.
    model = method.rsplit("-", 1)[0] if method.endswith(("-Pred", "-Dec", "-Direct")) else method
    # Historical profiles are inferred only for legacy rows whose CSV has no serving_profile value.
    profile = row.get("serving_profile") or PUBLISHED_SERVING_PROFILES.get((task, method), DEFAULT_SERVING_PROFILE)
    embedding = method in {"Granite-Emb", "EmbeddingGemma"}
    if embedding and str(row.get("model_revision", "")).endswith("@unresolved"):
        raise ValueError(f"Unresolved model_revision for {method}")
    # A model keeps one revision within each serving profile, so a 4-bit Ollama build and a
    # bfloat16 vLLM build of the same model can appear in one table with accurate labels.
    scopes = {"dataset_revision": (task,), "config_revision": (task,),
              "selection_rule": (task, "direct" if predictor == "direct" else "fitted"),
              "model_revision": (method,) if embedding else (model, profile)}
    # One reported mean must come from one serving profile: units of a (task, predictor, method) group
    # may not mix profiles, even when each profile has its own consistent model revision.
    group = ("serving_profile", task, predictor, method)
    if seen.setdefault(group, profile) != profile:
        raise ValueError(f"Mixed serving profiles for {', '.join(key)}: {seen[group]!r} and {profile!r}")
    for field, scope in scopes.items():
        value = row.get(field) or ""
        scoped_field = (field, *scope)
        previous = seen.setdefault(scoped_field, value)
        if previous == value:
            continue
        if field == "model_revision" and model in MODEL_NAMES.values() and same_served_model(previous, value):
            if "@" in value:
                seen[scoped_field] = value
            continue
        raise ValueError(f"Mixed {field} for {', '.join(scope)}")


def _read_csv_rows(extra_csv: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for extra in extra_csv:
        with Path(extra).open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                task = canon_task(r["task"])
                unit = canon_unit(r["unit"])
                scores = _score_fields(task, r, r.get("loss"))
                if task in MEDIAN_LOSS_TASKS and scores["gate"] in ("", "pass"):
                    _check_csv_median_loss(r, scores["loss"])
                rows.append({"task": task, "predictor": PREDICTOR_ALIAS[r["predictor"]],
                             "method": canon_method(r["method"]), "unit": unit, **scores})
    return rows


def _write_checked(rows: list[dict[str, Any]], out: Path) -> int:
    """Reject duplicate observations and mixed provenance, then write the sorted per-unit CSV."""
    seen: set[tuple[Any, ...]] = set()
    provenance: dict[tuple[str, ...], str] = {}
    for r in rows:
        k = (r["task"], r["predictor"], r["method"], r["unit"])
        if k in seen:
            raise ValueError(f"Duplicate observation {k}")
        seen.add(k)
        if r["gate"] in ("", "pass"):
            _check_provenance(provenance, k[:3], r)
    rows.sort(key=lambda r: (TASKS.index(r["task"]), r["predictor"], r["method"], r["unit"]))
    write_rows(rows, out)
    return len(rows)


def collect(eval_dir: Path, out: Path, extra_csv: Iterable[Path] = ()) -> int:
    """Build per_unit.csv from an evaluation-output directory and optional flat CSV files."""
    return _write_checked(collect_results(eval_dir) + _read_csv_rows(extra_csv), out)


def merge_csv(primary: Path, out: Path, extra_csv: Iterable[Path] = ()) -> int:
    """Merge a per-unit CSV with supplemental CSV files under the same duplicate and provenance checks."""
    return _write_checked(_read_csv_rows([primary, *extra_csv]), out)


def main(argv: list[str] | None = None) -> int:
    """Command line entry point (collect subcommand)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="build per_unit.csv from an evaluation-output directory")
    c.add_argument("eval_dir", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--extra-csv", type=Path, action="append", default=[])
    args = ap.parse_args(argv)
    n = collect(args.eval_dir, args.out, args.extra_csv)
    print(f"wrote {n} rows to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
