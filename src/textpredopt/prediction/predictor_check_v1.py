"""Fit and compare predictors, commit forecasts, and verify historical runs."""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from textpredopt.prediction import boosted
from textpredopt.prediction import oracle_signal_diagnostic_v1 as oracle_mod

#: Published selection rule per task ("P" validation prediction loss, "D" validation decision regret), first-wins ties.
PUBLISHED_RULE = {
    "demandshift_inventory": "P",
    "amazon_assortment": "P",
    "stocknet_portfolio": "P",
    "timemmd_energy": "P",
    "cyberpatch": "P",
}

#: Task name -> TARGET_FIELDS / TASKS key of the existing HGB adapter, and kind.
TASK_KIND = {
    "demandshift_inventory": "quantile",
    "amazon_assortment": "quantile",
    "stocknet_portfolio": "quantile",
    "timemmd_energy": "binary_probability",
    "cyberpatch": "binary_probability",
}

#: Frozen family-selection rule.  Computed from validation pilot results only.
FAMILY_RULE = {
    "rule_id": "predictor_family_rule_v1",
    "arm": "S (No-text)",
    "statistic": "mean over pilot units of validation regret at the published-rule-selected candidate",
    "hgb_carries_task_if": [
        "mean HGB validation regret <= (1 - relative_margin) * mean linear validation regret",
        "HGB regret is strictly lower than linear regret in at least min_win_fraction of pilot units",
    ],
    "relative_margin": 0.05,
    "min_win_fraction": 0.6,
    "otherwise": "linear carries the task (the published predictor, no change)",
}


class RunNotApproved(PermissionError):
    """Test-period evaluation was requested without a valid, matching RUN-APPROVED.json."""


APPROVAL_SCHEMA = "predictor_check_run_approval_v1"

def _file_sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def units_registry_sha256(units: Sequence[str]) -> str:
    """Return the SHA-256 of the units registry."""
    import hashlib
    return hashlib.sha256(json.dumps(sorted(str(u) for u in units), separators=(",", ":")).encode()).hexdigest()


def current_pins(root: Path, manifest: Mapping[str, Any], noise_path: Path) -> dict[str, Any]:
    """Recompute the file groups named in a historical approval against its source tree."""
    result = {}
    for key in ("code_sha256", "config_sha256", "input_manifest_sha256"):
        entries = manifest.get(key)
        if not isinstance(entries, dict) or not entries:
            raise RunNotApproved(f"Missing historical file pins in {key}")
        hashes = {}
        for name in entries:
            path = (root / name).resolve()
            if Path(name).is_absolute() or not path.is_relative_to(root.resolve()) or not path.is_file():
                raise RunNotApproved(f"Invalid historical source path: {name}")
            hashes[name] = _file_sha256(path)
        result[key] = hashes
    return {**result, "noise_spec_sha256": _file_sha256(noise_path)}


def require_run_approval(approval_path: Path, *, root: Path, noise_path: Path, task: str | None = None,
                         unit: str | None = None, arm: str = "S", oracle: bool = False,
                         units_registry: Sequence[str] | None = None) -> dict[str, Any]:
    """Verify the approval record against the files on disk and the requested cell, or refuse.

    The approval must pin the sha256 of the code, configs, input manifests and noise spec, authorize the task and
    unit, name arm S, grant the deployable or the oracle permission separately, and pin the unit registry for the
    task.  The tool never creates this file.
    """
    path = Path(approval_path)
    if not path.is_file():
        raise RunNotApproved(f"test-period evaluation refused: {path} does not exist")
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise RunNotApproved(f"approval is not valid JSON: {exc}") from exc
    if not isinstance(rec, dict) or rec.get("schema") != APPROVAL_SCHEMA:
        raise RunNotApproved(f"approval schema must be {APPROVAL_SCHEMA}")
    if rec.get("arm") != "S" or arm != "S":
        raise RunNotApproved("only arm S is approved for this staged test-period evaluation")
    now = current_pins(root, rec, noise_path)
    for key, value in now.items():
        have = rec.get(key)
        if have != value:
            if isinstance(value, dict) and isinstance(have, dict):
                bad = sorted(k for k in set(value) | set(have) if value.get(k) != have.get(k))
                raise RunNotApproved(f"{key} does not match the files on disk: {bad[:5]}")
            raise RunNotApproved(f"{key} does not match the file on disk")
    perms = rec.get("permissions") or {}
    need = "oracle" if oracle else "deployable"
    if perms.get(need) is not True:
        raise RunNotApproved(f"the {need} permission is not granted")
    if task is None or unit is None:
        raise RunNotApproved("task and unit must be named for a test-period cell")
    authorized = (rec.get("authorized") or {}).get(task)
    if not isinstance(authorized, list) or str(unit) not in [str(u) for u in authorized]:
        raise RunNotApproved(f"task {task} unit {unit} is not authorized")
    if units_registry is None:
        raise RunNotApproved("the unit registry for the task is required")
    if (rec.get("unit_registry_sha256") or {}).get(task) != units_registry_sha256(units_registry):
        raise RunNotApproved(f"the unit registry for {task} does not match the approval")
    return rec


def gate_test_period(enabled: bool, approval_path: Path, **request: Any) -> dict[str, Any] | None:
    """Flag-gated entry for test-period evaluation.  Default off.  ``request`` is passed to require_run_approval."""
    if not enabled:
        return None
    return require_run_approval(approval_path, **request)


# ---------------------------------------------------------------------------
# Selection helpers (validation only)
# ---------------------------------------------------------------------------


def pick_index(candidates: Sequence[Mapping[str, Any]], rule: str) -> int:
    """First-wins argmin of the published rule over exactly six candidates."""
    if len(candidates) != 6:
        raise ValueError("exactly six candidates are required")
    key = {"P": "predictive", "D": "decision"}[rule]
    return min(range(6), key=lambda i: (float(candidates[i][key]), i))


def summarize(candidates: Sequence[Mapping[str, Any]], rule: str) -> dict[str, Any]:
    """Summarize per-seed records into mean metrics."""
    idx = pick_index(candidates, rule)
    return {
        "candidates": [dict(c) for c in candidates],
        "rule": rule,
        "selected_index": idx,
        "val_regret": float(candidates[idx]["decision"]),
        "val_predictive": float(candidates[idx]["predictive"]),
        "P_selected_index": pick_index(candidates, "P"),
        "D_selected_index": pick_index(candidates, "D"),
    }


def train_targets(train: Sequence[Any], task: str) -> np.ndarray:
    """Return the training targets used to fit the predictor."""
    return boosted.training_targets(list(train), task)


def make_oracle_specs(train: Sequence[Any], task: str, noise_spec: Mapping[str, Any]
                      ) -> list[oracle_mod.OracleSpec]:
    """Oracle levels for one unit.  Sigma comes from training labels only."""
    y = train_targets(train, task)
    std = oracle_mod.train_target_std(y)
    return [oracle_mod.OracleSpec(level_index=i, multiple=float(m), sigma=float(m) * std,
                                  base_seed=int(noise_spec["base_seed"]))
            for i, m in enumerate(noise_spec["multiples"])]


# ---------------------------------------------------------------------------
# Linear path (published predictor, unchanged)
# ---------------------------------------------------------------------------


def linear_candidates(train: Sequence[Any], val: Sequence[Any], *, extractor_cfg: dict, predictor_cfg: dict,
                      optimizer_cfg: dict, selection_cfg: dict | None, seed: int,
                      oracle: oracle_mod.OracleSpec | None = None) -> list[dict[str, Any]]:
    """Six validation-scored candidates from the registered selector."""
    from textpredopt.prediction import selection
    require_cap_implementation(predictor_cfg)
    attempts = 0

    def observe(event, index, params, error):
        nonlocal attempts
        if event == "attempted":
            attempts += 1
            if attempts > 6:
                raise RuntimeError("registered six-candidate budget exceeded")

    ctx = oracle_mod.oracle_context(oracle) if oracle is not None else contextlib.nullcontext()
    with ctx:
        result = selection.select_from_splits(
            train_instances=list(train), val_instances=list(val), extractor_config=extractor_cfg,
            predictor_config=predictor_cfg, optimizer_config=optimizer_cfg, seed=seed,
            selection_config=selection_cfg, fit_observer=observe)
    if attempts != 6 or len(result.candidates) != 6:
        raise RuntimeError("selector contract failed")
    return [{"candidate_index": i, "hyperparameters": dict(c.hyperparameters),
             "predictive": float(c.predictive), "decision": float(c.decision)}
            for i, c in enumerate(result.candidates)]


# ---------------------------------------------------------------------------
# HGB path
# ---------------------------------------------------------------------------




def extract_records(extractor_cfg: dict, train: Sequence[Any], val: Sequence[Any], optimizer_cfg: dict | None = None) -> tuple[list[Any], list[Any]]:
    """Fit the extractor on train only and extract train and validation records."""
    from textpredopt.prediction.selection import build_extractor
    extractor = build_extractor(dict(extractor_cfg), cache_store=None, optimizer_config=optimizer_cfg)
    extractor.fit(list(train))
    return list(extractor.extract_all(list(train))), list(extractor.extract_all(list(val)))


def output_cap_value(predictor_cfg: Mapping[str, Any], y_fit: np.ndarray) -> float | None:
    """Train-max output cap on the fitting (log) scale, as in the published linear predictor.

    The linear model stores max(y_fit) and clips predictions to it before the back-transform.
    The HGB path clips its raw predictions at the same value.
    """
    cap = predictor_cfg.get("output_cap")
    if cap is None:
        return None
    if cap != "train_max":
        raise ValueError("output_cap must be None or 'train_max'")
    return float(np.max(np.asarray(y_fit, dtype=float)))


def require_cap_implementation(predictor_cfg: Mapping[str, Any]) -> None:
    """The linear numpy model silently ignores output_cap unless the capped source is on the path."""
    if predictor_cfg.get("output_cap") is None:
        return
    from textpredopt.prediction import quantile_models
    if not hasattr(quantile_models, "OUTPUT_CAP_MODES"):
        raise RuntimeError("output_cap requested but the installed quantile_models module lacks output_cap "
                           "support; use the version distributed with this release")


def hgb_tables(predictor_cfg: Mapping[str, Any], train: Sequence[Any], val: Sequence[Any], tr_ext: Sequence[Any],
               va_ext: Sequence[Any], oracle: oracle_mod.OracleSpec | None = None) -> Any:
    """Train/validation feature tables through the task feature policy, train-fit only."""
    from textpredopt.prediction.features import build_feature_table
    from textpredopt.prediction.selection import _resolve_feature_policy
    if oracle is not None:
        oracle_mod.assert_guard_entry()
    interactions = bool(predictor_cfg.get("interactions", False))
    policy = _resolve_feature_policy(dict(predictor_cfg))
    if policy is None:
        tr, vec = build_feature_table(list(train), list(tr_ext), interactions=interactions)
        va, _ = build_feature_table(list(val), list(va_ext), vec, interactions=interactions)
    else:
        state = policy.fit(list(train), list(tr_ext), interactions=interactions)
        tr, _ = build_feature_table(list(train), list(tr_ext), interactions=interactions,
                                    feature_policy=policy, feature_state=state)
        va, _ = build_feature_table(list(val), list(va_ext), interactions=interactions,
                                    feature_policy=policy, feature_state=state)
    if tr.feature_names != va.feature_names:
        raise RuntimeError("train/validation feature coordinates differ")
    if oracle is not None:
        tr = oracle_mod.augment_table(tr, oracle)
        va = oracle_mod.augment_table(va, oracle)
    for table in (tr, va):
        if not np.isfinite(table.matrix).all():
            raise RuntimeError("nonfinite feature matrix")
    return tr, va


def hgb_candidates(train: Sequence[Any], val: Sequence[Any], *, task: str, predictor_cfg: dict,
                   optimizer_cfg: dict, extractor_cfg: dict | None, seed: int, workdir: Path,
                   tag: str, oracle: oracle_mod.OracleSpec | None = None,
                   extractions: tuple[list, list] | None = None) -> list[dict[str, Any]]:
    """Six HGB candidates scored on validation with the registered scorers."""
    kind = TASK_KIND[task]
    require_cap_implementation(predictor_cfg)
    if extractions is not None:
        tr_ext, va_ext = extractions
    elif extractor_cfg is not None:
        tr_ext, va_ext = extract_records(extractor_cfg, train, val, optimizer_cfg)
    else:
        tr_ext, va_ext = [], []
    tr_t, va_t = hgb_tables(predictor_cfg, train, val, tr_ext, va_ext, oracle)
    y = boosted.training_targets(list(train), task)
    if len(y) != tr_t.matrix.shape[0]:
        raise RuntimeError("training target/feature row count differs")
    if kind == "quantile":
        from textpredopt.prediction.quantile_models import resolve_log_target, _fit_targets
        log_target, _ = resolve_log_target(y, bool(predictor_cfg.get("log_target", False)))
        y_fit = _fit_targets(y, log_target)
    else:
        y_fit = y
    cap_value = output_cap_value(predictor_cfg, y_fit)
    predictions = boosted.fit_candidates(kind, tr_t.matrix, y_fit, va_t.matrix, seed)
    out = []
    for i, candidate in enumerate(boosted.GRID):
        pred = predictions[candidate["candidate_id"]]
        if cap_value is not None:
            pred = np.minimum(pred, cap_value)
        records = boosted.prediction_records(
            task=task, arm_id=tag, seed=seed, predictor_cfg=predictor_cfg, train_instances=train,
            policy_instances=val, table=va_t, raw=pred)
        metrics = boosted.validation_scores(
            task=task, seed=seed, val_instances=val, optimizer_cfg=optimizer_cfg, records=records)
        out.append({"candidate_index": i, "hyperparameters": dict(candidate),
                    "predictive": metrics["predictive"], "decision": metrics["decision"]})
    return out


# ---------------------------------------------------------------------------
# Family-selection rule (frozen; validation pilot only)
# ---------------------------------------------------------------------------


def family_pick(linear_by_unit: Mapping[str, float], hgb_by_unit: Mapping[str, float],
                rule: Mapping[str, Any] = FAMILY_RULE) -> dict[str, Any]:
    """Pick the selected candidate within a predictor family."""
    units = sorted(set(linear_by_unit) & set(hgb_by_unit))
    if not units:
        raise ValueError("no paired pilot units")
    lin = np.array([linear_by_unit[u] for u in units], dtype=float)
    hgb = np.array([hgb_by_unit[u] for u in units], dtype=float)
    ratio = float(hgb.mean() / lin.mean()) if lin.mean() > 0 else float("inf")
    wins = float(np.mean(hgb < lin))
    carries = bool(ratio <= 1.0 - rule["relative_margin"] and wins >= rule["min_win_fraction"])
    return {"units": len(units), "mean_linear": float(lin.mean()), "mean_hgb": float(hgb.mean()),
            "hgb_over_linear": ratio, "hgb_win_fraction": wins,
            "carries": "hgb" if carries else "linear"}


def oracle_recovery(base: float, with_oracle: float) -> dict[str, float]:
    """Absolute and relative validation-regret reduction from the oracle feature."""
    return {"absolute": float(base - with_oracle),
            "relative": float((base - with_oracle) / base) if base > 0 else float("nan")}


# ---------------------------------------------------------------------------
# Test-period engine (gated by RUN-APPROVED.json; never run by the validation pilot)
# ---------------------------------------------------------------------------
#
# Order of events for one (task, unit, family, arm):
#   A. select on train+validation with the published rule, refit on TRAIN ONLY (refit_on_train_val is false in every
#      published config), predict the target-free test instances, write a commit record (sha256 of the predictions)
#      with an exclusive create.  No test label has been read.
#   B. ``open_test_labels`` verifies the commit token and only then lets a loader read test labels.  The score is
#      computed from the committed predictions, never from a recomputed fit.
# The oracle diagnostic is a separate invocation: it needs test labels to build its feature, so it can never be
# committed first.  Its rows are written with ``deployable: false`` and ``assert_deployable`` rejects them.


class CommitError(RuntimeError):
    """A prediction commit is missing, altered, or not deployable."""


@dataclass(frozen=True)
class CommitToken:
    """Digest of the committed predictions, required before test labels are opened."""
    path: str
    sha256: str
    task: str
    unit: str
    family: str
    arm: str


def _sha256_bytes(raw: bytes) -> str:
    import hashlib
    return hashlib.sha256(raw).hexdigest()


def canonical(value: Any) -> bytes:
    """Return the canonical JSON encoding used for hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


_META_KEYS = frozenset({"sku_id", "label_type", "anchor_date", "target_date", "target_end", "target_quarter",
                        "target_start"})


def scrub_target_text(line: str) -> str:
    """Blank every target number in a raw instance line BEFORE it is parsed.

    Amazon and StockNet test files carry targets inline in ``uncertainty_targets``.  The values of the
    ``realized_*`` keys, ``close_to_close_return`` and ``oracle_quantiles`` are replaced in the text, so the JSON
    parser never receives a label value.
    """
    import re
    line = re.sub(r'("realized_[A-Za-z_]+"\s*:\s*)(?:-?[0-9][0-9eE+.\-]*|null|true|false)', r"\g<1>0.0", line)
    line = re.sub(r'("close_to_close_return"\s*:\s*)(?:-?[0-9][0-9eE+.\-]*|null)', r"\g<1>0.0", line)
    line = re.sub(r'("oracle_quantiles"\s*:\s*)\{[^{}]*\}', r'\g<1>{"q10": 0.0, "q50": 0.0, "q90": 0.0}', line)
    return line


def read_feature_only_rows(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    """Verified feature-only rows of a test input file that carries targets inline.

    The file bytes must match the pinned sha256.  Targets are scrubbed from the text before parsing, and the
    parsed rows are then checked: every per-row target field is zero and no unexpected field is present.
    """
    raw = Path(path).read_bytes()
    if _sha256_bytes(raw) != expected_sha256:
        raise CommitError(f"test input file differs from its pin: {path}")
    rows = []
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(scrub_target_text(line))
        if row.get("semantic_targets_optional") not in (None, {}):
            raise CommitError("test row carries semantic targets; not a feature-only input")
        for item in (row.get("uncertainty_targets") or {}).get("sku_targets", []):
            for key, value in item.items():
                if key in _META_KEYS:
                    continue
                if key == "oracle_quantiles":
                    if any(float(v) != 0.0 for v in value.values()):
                        raise CommitError("oracle_quantiles survived the scrub")
                elif key.startswith("realized_") or key == "close_to_close_return":
                    if float(value) != 0.0:
                        raise CommitError(f"target field {key} survived the scrub")
                else:
                    raise CommitError(f"unexpected target-row field {key}")
        rows.append(row)
    return rows


def verify_commit_pins(body: Mapping[str, Any], pins: Mapping[str, Any]) -> None:
    """A commit is resumed only if the pins it recorded equal the pins now (code, config, inputs, approval)."""
    have = body.get("pins")
    if not isinstance(have, dict):
        raise CommitError("existing commit carries no pins; it cannot be resumed")
    now = dict(pins)
    if have != now:
        bad = sorted(k for k in set(now) | set(have) if have.get(k) != now.get(k))
        raise CommitError(f"existing commit pins differ from the current pins: {bad[:5]}")


def resume_commit(commit_dir: Path, *, task: str, unit: str, family: str, arm: str,
                  pins: Mapping[str, Any]) -> "CommitToken | None":
    """Token of an existing, valid commit for this cell (requeue), or None when no commit exists yet."""
    path = Path(commit_dir) / f"{task}-{unit}-{family}-{arm}.commit.json"
    if not path.is_file():
        return None
    token = CommitToken(str(path), _sha256_bytes(path.read_bytes()), task, unit, family, arm)
    body = verify_commit(token)
    if (body.get("task"), body.get("unit"), body.get("family"), body.get("arm")) != (task, unit, family, arm):
        raise CommitError("existing commit names a different cell")
    verify_commit_pins(body, pins)
    return token


def target_free_projection(instances: Sequence[Any]) -> list[Any]:
    """Zero-label copies of test instances, as used for the boosted predictor."""
    out = boosted.target_free_instances(list(instances))
    for inst in out:
        for row in inst.uncertainty_targets["sku_targets"]:
            if any(float(row[k]) != 0.0 for k in ("realized_demand", "realized_risk_event", "realized_return")):
                raise CommitError("target-free projection retained a nonzero target")
    return out


def commit_predictions(commit_dir: Path, *, task: str, unit: str, family: str, arm: str,
                       records: Sequence[Any], selection: Mapping[str, Any], inputs: Mapping[str, Any],
                       deployable: bool = True, level: str | None = None,
                       pins: Mapping[str, Any]) -> CommitToken:
    """Exclusive write of the predictions and their hash.  Must precede every test-label read."""
    if not deployable or level is not None:
        raise CommitError("only deployable predictions are committed; the oracle diagnostic has no commit path")
    import dataclasses
    rows = [dataclasses.asdict(r) if dataclasses.is_dataclass(r) else dict(r) for r in records]
    body = {"schema": "predictor_check_commit_v1", "task": task, "unit": unit, "family": family, "arm": arm,
            "deployable": True, "selection": dict(selection), "inputs": dict(inputs),
            "refit_on_train_val": False, "pins": dict(pins),
            "predictions": rows,
            "predictions_sha256": _sha256_bytes(canonical(rows)), "test_labels_read": False}
    raw = (json.dumps(body, indent=1, sort_keys=True) + "\n").encode()
    commit_dir = Path(commit_dir)
    commit_dir.mkdir(parents=True, exist_ok=True)
    path = commit_dir / f"{task}-{unit}-{family}-{arm}.commit.json"
    try:
        with open(path, "xb") as f:  # exclusive: a second write for the same cell never replaces a commit
            f.write(raw)
    except FileExistsError:
        # Requeue: an existing commit that verifies and names this cell is resumed, never overwritten.
        token = CommitToken(str(path), _sha256_bytes(path.read_bytes()), task, unit, family, arm)
        body_old = verify_commit(token)
        if (body_old.get("task"), body_old.get("unit"), body_old.get("family"), body_old.get("arm")) != \
                (task, unit, family, arm):
            raise CommitError("existing commit names a different cell")
        verify_commit_pins(body_old, pins)
        return token
    return CommitToken(str(path), _sha256_bytes(raw), task, unit, family, arm)


def verify_commit(token: Any) -> dict[str, Any]:
    """Raise if the commit token no longer matches the committed predictions."""
    if not isinstance(token, CommitToken):
        raise CommitError("a CommitToken from commit_predictions is required before test labels are opened")
    raw = Path(token.path).read_bytes()
    if _sha256_bytes(raw) != token.sha256:
        raise CommitError("commit file changed after it was written")
    body = json.loads(raw)
    if not body.get("deployable") or body.get("test_labels_read"):
        raise CommitError("commit is not a deployable pre-label commit")
    if _sha256_bytes(canonical(body["predictions"])) != body["predictions_sha256"]:
        raise CommitError("prediction payload does not match its recorded hash")
    return body


def open_test_labels(token: Any, loader: Any) -> Any:
    """Call ``loader()`` (which reads labeled test data) only after the commit verifies."""
    verify_commit(token)
    return loader()


def score_committed(token: Any, labeled_test: Sequence[Any], optimizer_cfg: Mapping[str, Any], *, kind: str,
                    seed: int) -> dict[str, Any]:
    """Score the committed predictions on labeled test instances (predictive loss and event-weighted regret)."""
    from textpredopt.eval.decision_metrics import event_weighted_mean
    from textpredopt.prediction import selection
    from textpredopt.prediction.direct import DirectLLMPredictor
    from textpredopt.harness.schemas import PredictionRecord
    body = verify_commit(token)
    records = [PredictionRecord(**r) if not isinstance(r, PredictionRecord) else r for r in body["predictions"]]
    predictive = (DirectLLMPredictor.brier_loss(list(labeled_test), records) if kind == "binary_probability"
                  else DirectLLMPredictor.pinball_loss(list(labeled_test), records))
    decisions = selection.decision_records(list(labeled_test), records, dict(optimizer_cfg), seed=seed)
    regret = event_weighted_mean([d.regret for d in decisions],
                                 selection.decision_event_keys(list(labeled_test), dict(optimizer_cfg)))
    return {"task": token.task, "unit": token.unit, "family": token.family, "arm": token.arm, "deployable": True,
            "predictive": float(predictive), "regret": float(regret), "commit_sha256": token.sha256}


def assert_deployable(row: Mapping[str, Any]) -> None:
    """Every deployable aggregation calls this on each row; oracle rows fail."""
    if not row.get("deployable", False) or row.get("oracle_level") is not None or row.get("oracle"):
        raise CommitError("oracle or non-deployable row reached a deployable comparison")


def deployable_rows(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Return the rows available at decision time (target-free)."""
    out = [r for r in rows if r.get("deployable", False) and r.get("oracle_level") is None and not r.get("oracle")]
    for r in out:
        assert_deployable(r)
    return out


def refuse_val_refit(selection_cfg: Mapping[str, Any] | None, predictor_cfg: Mapping[str, Any]) -> None:
    """The published configs refit on train only.  A config that asks for train+validation refit is refused."""
    for cfg in (selection_cfg or {}, predictor_cfg):
        if bool(cfg.get("refit_on_train_val", False)):
            raise CommitError("config asks for a train+validation refit; the predictor check follows the published "
                              "train-only refit and will not silently change it")


def linear_test_records(train: Sequence[Any], test_target_free: Sequence[Any], *, extractor_cfg: Any, predictor_cfg: Any,
                        hyperparameters: Any, seed: int, selection_cfg: Any = None) -> Any:
    """Train-only refit of the selected linear candidate and its test-period predictions."""
    from textpredopt.prediction import selection
    refuse_val_refit(selection_cfg, predictor_cfg)
    require_cap_implementation(predictor_cfg)
    fitted = selection.fit_arm(list(train), extractor_cfg, predictor_cfg, dict(hyperparameters), seed=seed,
                               refit_on_train_val=False)
    records, _ = selection.predict_arm(fitted, list(test_target_free), seed=seed)
    return records


def hgb_test_records(train: Sequence[Any], val: Sequence[Any], test_target_free: Sequence[Any], *, task: str,
                     predictor_cfg: Any, optimizer_cfg: Any, extractor_cfg: Any, seed: int, candidate_id: Any,
                     workdir: Any, tag: str, extractions: Any = None, selection_cfg: Any = None,
                     oracle: Any = None) -> Any:
    """Train-only refit of the selected HGB candidate and its test-period predictions."""
    refuse_val_refit(selection_cfg, predictor_cfg)
    require_cap_implementation(predictor_cfg)
    kind = TASK_KIND[task]
    from textpredopt.prediction.features import build_feature_table
    from textpredopt.prediction.selection import _resolve_feature_policy
    if extractions is not None:
        tr_ext, te_ext = extractions
    else:
        tr_ext, te_ext = extract_records(extractor_cfg, train, test_target_free, optimizer_cfg)
    interactions = bool(predictor_cfg.get("interactions", False))
    policy = _resolve_feature_policy(dict(predictor_cfg))
    if policy is None:
        tr, vec = build_feature_table(list(train), list(tr_ext), interactions=interactions)
        te, _ = build_feature_table(list(test_target_free), list(te_ext), vec, interactions=interactions)
    else:
        state = policy.fit(list(train), list(tr_ext), interactions=interactions)
        tr, _ = build_feature_table(list(train), list(tr_ext), interactions=interactions,
                                    feature_policy=policy, feature_state=state)
        te, _ = build_feature_table(list(test_target_free), list(te_ext), interactions=interactions,
                                    feature_policy=policy, feature_state=state)
    if oracle is not None:
        # diagnostic only: the test table carries realized targets here, so this is never a deployable row
        oracle_mod.assert_guard_entry()
        tr = oracle_mod.augment_table(tr, oracle)
        te = oracle_mod.augment_table(te, oracle)
    y = boosted.training_targets(list(train), task)
    if kind == "quantile":
        from textpredopt.prediction.quantile_models import resolve_log_target, _fit_targets
        log_target, _ = resolve_log_target(y, bool(predictor_cfg.get("log_target", False)))
        y_fit = _fit_targets(y, log_target)
    else:
        y_fit = y
    cap_value = output_cap_value(predictor_cfg, y_fit)
    grid = {c["candidate_id"]: c for c in boosted.GRID}
    if candidate_id not in grid:
        raise RuntimeError(f"unknown selected candidate {candidate_id}")
    raw = boosted.fit_predict(kind, grid[candidate_id], tr.matrix, y_fit, te.matrix, seed)
    if cap_value is not None:
        raw = np.minimum(raw, cap_value)
    return boosted.prediction_records(
        task=task, arm_id=tag, seed=seed, predictor_cfg=predictor_cfg, train_instances=train,
        policy_instances=boosted.target_free_instances(test_target_free), table=te, raw=raw)


def selected_candidate_index(candidates: Sequence[Mapping[str, Any]], rule: str) -> int:
    """Return the index of the selected candidate."""
    return pick_index(candidates, rule)
