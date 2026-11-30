"""Rebuild the publication-time replay used by the monthly Patch materializer.

Decision date D(m) is the last UTC calendar day of cohort month m. A CVE is in
cohort(m) when it was published in UTC month m, its publication-time replayed
record is not self-flagged rejected, and CISA KEV ``dateAdded`` is not on or
before D(m). The label is y = 1 iff KEV ``dateAdded`` is in (D, D + 180 days].
Every feature is the publication-time replay of the NVD change history. No
current-snapshot field (vulnStatus, lastModified, cisa*, metrics) is read, and
EPSS is not read at all.

Two entry points:

``build_from_inputs`` is pure and in memory. It never opens a file.
``build_from_paths`` verifies the four pinned source files by SHA-256, streams
the minimum fields it needs, and calls ``build_from_inputs``.

This module opens no network connection and invokes no model, solver or
scheduler.
"""

from __future__ import annotations

import calendar
import copy
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from textpredopt.harness.config import data_root as _data_root
from textpredopt.adapters.nvd_kev_history import parse_history_timestamp, reconstruct_as_of
from textpredopt.adapters.nvd_kev_preprocess import make_act_wait_costs
from textpredopt.adapters.nvd_kev_pseudonym_v2 import (
    CVE_STRICT,
    PSEUDONYM_ALGORITHM,
    PSEUDONYM_SALT,
    pseudonym,
    scrub_text,
)

BUILDER_ID = "cyberpatch_decision_builder_v2"
TASK_ID = "cyberpatch_decision_v2"
INSTANCE_ID_PREFIX = "cyberpatch_decision_v2"

HORIZON_DAYS = 180
TRAIN_MONTHS = 12
VAL_LAG_MONTHS = 6
FIRST_MONTH = "2023-12"
LAST_COMPLETE_MONTH = "2026-02"
REGISTERED_TEST_MONTHS = (
    "2025-06", "2025-07", "2025-08", "2025-09", "2025-10",
    "2025-11", "2025-12", "2026-01", "2026-02",
)
MAX_POOL = 6000
MAX_DP_CELLS = 50_400_000
BUDGET_FRACTION = 0.10
COST_PRECISION = 1000
BASE_LOSS = 100.0
BASE_PATCH_COST = 15.0
RESIDUAL_LOSS_FRACTION = 0.05

LABEL_TYPE = "kev_within_horizon_from_decision"
TEXT_PROVENANCE = "publication_time_replay"
TASK_TYPE = "cyber_threshold_act_wait"
OPTIMIZER_TYPE = "threshold_act_wait"
ROLLING_SPLIT_SEMANTICS = {
    "train": "train",
    "val": "validation",
    "test_id": "test_future",
    "test_ood_style": "test_future",
    "test_ood_regime": "test_future",
}

#: SHA-256 pins of the four source files, equal to the downloader manifest.
EXPECTED_SOURCE_SHA256 = {
    "nvd_recent.json": "cd49509120164f73737ab56846657cd903b830c8aa53d0f9293b247d83d0a1dc",
    "nvd_change_history.json": "78eba7f118f6dda32f3e3697bd293fa305f4cb7ca44f2bff7d6f126bec2f15e3",
    "known_exploited_vulnerabilities.json": "0e5580ef7f9f3599ad2dd4697a30ce81c6d20bce7e2b4fcaf46197c6c03e6e56",
    "epss_anchor_scores.csv": "afe3c68e9c9da8e1984feaa101a03ed144a11b74454faaec4d23b02d49dbcb44",
}
EXPECTED_SOURCE_BYTES = {
    "nvd_recent.json": 870900258,
    "nvd_change_history.json": 166125713,
    "known_exploited_vulnerabilities.json": 1521266,
    "epss_anchor_scores.csv": 1338962,
}

def default_data() -> Path:
    """Directory holding the four pinned CyberPatch source files."""

    return _data_root() / "cyberpatch"


class BuildHold(RuntimeError):
    """A source, coverage or guard condition failed. The build stops."""


# --------------------------------------------------------------------------
# Calendar helpers
# --------------------------------------------------------------------------

def month_key(d: date | datetime) -> str:
    return f"{d.year:04d}-{d.month:02d}"


def month_end(key: str) -> date:
    y, m = (int(p) for p in key.split("-"))
    return date(y, m, calendar.monthrange(y, m)[1])


def shift_month(key: str, k: int) -> str:
    y, m = (int(p) for p in key.split("-"))
    i = y * 12 + (m - 1) + k
    return f"{i // 12:04d}-{i % 12 + 1:02d}"


def month_range(first: str, last: str) -> list[str]:
    out, m = [], first
    while m <= last:
        out.append(m)
        m = shift_month(m, 1)
    return out


def _parse_utc_naive(text: Any, what: str) -> datetime:
    if not isinstance(text, str) or "T" not in text:
        raise BuildHold(f"{what} must be a precise ISO timestamp")
    parsed = parse_history_timestamp(text)
    if parsed is None:
        raise BuildHold(f"{what} is malformed")
    return parsed


# --------------------------------------------------------------------------
# Inputs and configuration
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Inputs:
    """Source content already in memory.

    ``nvd_records`` items need only ``cve.id`` and ``cve.published``; every other
    key (vulnStatus, lastModified, cisa*, metrics, ...) is carried by tests to
    prove it is ignored. ``kev_by_cve`` maps an upper-case CVE id to the KEV
    catalogue entry; only ``dateAdded`` is read. ``history_by_cve`` maps an
    upper-case CVE id to its NVD change events.
    """

    nvd_records: Sequence[Mapping[str, Any]]
    history_by_cve: Mapping[str, Sequence[Mapping[str, Any]]]
    kev_by_cve: Mapping[str, Mapping[str, Any]]
    kev_observation_date: date
    source_pins: Mapping[str, Any]


_CONFIG_KEYS = {"first_month", "last_complete_month", "test_months", "max_pool", "max_dp_cells"}


def resolve_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the effective configuration.

    Only the month range and the two size guards may be overridden, and the two
    guards only downward. Everything else (H, schedule lags, costs, budget) is
    fixed by the protocol. The defaults are the registered schedule.
    """

    supplied = dict(config or {})
    unknown = set(supplied) - _CONFIG_KEYS
    if unknown:
        raise BuildHold(f"configuration keys are fixed by the protocol: {sorted(unknown)}")
    cfg: dict[str, Any] = {
        "first_month": FIRST_MONTH,
        "last_complete_month": LAST_COMPLETE_MONTH,
        "test_months": tuple(REGISTERED_TEST_MONTHS),
        "max_pool": MAX_POOL,
        "max_dp_cells": MAX_DP_CELLS,
    }
    cfg.update(supplied)
    cfg["test_months"] = tuple(cfg["test_months"])
    if int(cfg["max_pool"]) > MAX_POOL or int(cfg["max_dp_cells"]) > MAX_DP_CELLS:
        raise BuildHold("size guards may only be tightened, not loosened")
    if not cfg["test_months"]:
        raise BuildHold("at least one test month is required")
    if list(cfg["test_months"]) != sorted(set(cfg["test_months"])):
        raise BuildHold("test months must be unique and ascending")
    if cfg["test_months"][-1] > cfg["last_complete_month"]:
        raise BuildHold("a test month is later than the last complete month")
    cfg["registered_schedule"] = (
        cfg["first_month"] == FIRST_MONTH
        and cfg["last_complete_month"] == LAST_COMPLETE_MONTH
        and cfg["test_months"] == tuple(REGISTERED_TEST_MONTHS)
        and int(cfg["max_pool"]) == MAX_POOL
        and int(cfg["max_dp_cells"]) == MAX_DP_CELLS
    )
    return cfg


# --------------------------------------------------------------------------
# Guards
# --------------------------------------------------------------------------

def dp_size(costs: Sequence[float], *, budget_fraction: float = BUDGET_FRACTION) -> dict[str, Any]:
    """Exact-DP size preflight. Mirrors the registered budget_knapsack sizing."""

    scaled = [int(round(c * COST_PRECISION)) for c in costs]
    if any(abs(s / COST_PRECISION - c) > 1e-9 for s, c in zip(scaled, costs)):
        raise BuildHold("patch cost cannot be represented at the registered precision")
    divisor = math.gcd(*scaled) if scaled else 1
    weights = [s // divisor for s in scaled]
    total = sum(weights)
    capacity = min(total, int(math.floor(total * budget_fraction + 1e-12)))
    return {
        "n": len(costs),
        "gcd_divisor": divisor,
        "capacity_B": capacity,
        "nB_cells": len(costs) * (capacity + 1),
        "_weights": weights,
    }


def check_fit_label_maturity(
    fit_months: Sequence[str], test_month: str, horizon_days: int | None = None
) -> str:
    """Every fit label endpoint (D(f) + H) must be on or before D(test)."""

    horizon = HORIZON_DAYS if horizon_days is None else horizon_days
    decision = month_end(test_month)
    latest = max(month_end(f) + timedelta(days=horizon) for f in fit_months)
    if latest > decision:
        raise BuildHold(
            f"fit label endpoint {latest.isoformat()} is after decision date {decision.isoformat()} "
            f"for test month {test_month}"
        )
    return latest.isoformat()


def _kev_added(entry: Mapping[str, Any] | None) -> date | None:
    if entry is None:
        return None
    raw = entry.get("dateAdded")
    if not isinstance(raw, str):
        raise BuildHold("KEV entry lacks a date-only dateAdded")
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        raise BuildHold("KEV dateAdded is malformed") from exc


# --------------------------------------------------------------------------
# Row construction
# --------------------------------------------------------------------------

def _cve_parts(record: Mapping[str, Any]) -> tuple[str, str]:
    cve = record.get("cve", record)
    if not isinstance(cve, Mapping):
        raise BuildHold("NVD CVE object is malformed")
    cid, published = cve.get("id"), cve.get("published")
    if not isinstance(cid, str) or not cid:
        raise BuildHold("NVD CVE identifier is missing")
    if not isinstance(published, str):
        raise BuildHold(f"NVD published timestamp is missing for {cid}")
    return cid.upper(), published


def _replay_row(
    cve_id: str, pub: datetime, events: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    for event in events:
        # A date-only or otherwise imprecise stamp would be read as midnight by the
        # lenient history parser and could admit same-day post-publication events.
        _parse_utc_naive(event.get("created"), f"change history created of {cve_id}")
    rec = reconstruct_as_of(list(events), pub)
    baseline = False
    for event in events:
        if str(event.get("eventName") or "") != "New CVE Received":
            continue
        created = parse_history_timestamp(event.get("created"))
        if created is not None and created <= pub:
            baseline = True
            break
    raw_description = rec["description"] or ""
    rejected = bool(rec["is_rejected"]) or raw_description.strip().lower().startswith("** reject **")
    # Literal CVE identifiers inside the text would let a model recall KEV status.
    # Each is replaced by the pseudonym of the identifier it names.
    description, scrubbed = scrub_text(raw_description)
    return {
        "id": cve_id,
        "pseudonym": pseudonym(cve_id),
        "pub": pub,
        "rec": rec,
        "baseline": baseline,
        "description": description,
        "scrubbed_literals": scrubbed,
        "rejected_at_pub": rejected,
    }


def _instance(row: dict[str, Any], decision: date, kev_added: date | None) -> dict[str, Any]:
    """Build one instance dict in the existing schema from a replayed row."""

    rec = row["rec"]
    cve_id = row["pseudonym"]  # the real identifier is never emitted
    pub: datetime = row["pub"]
    endpoint = decision + timedelta(days=HORIZON_DAYS)
    label = int(kev_added is not None and decision < kev_added <= endpoint)
    cvss = rec["cvss"]
    cwe_id = rec["cwe_id"]
    sku = {
        "sku_id": cve_id,
        "cvss_base_score": float(cvss["cvss_base_score"]) if cvss else 0.0,
        "cvss_attack_vector": str(cvss["cvss_attack_vector"]) if cvss else "unknown",
        "cvss_attack_complexity": str(cvss["cvss_attack_complexity"]) if cvss else "unknown",
        "cvss_privileges_required": str(cvss["cvss_privileges_required"]) if cvss else "unknown",
        "cvss_user_interaction": str(cvss["cvss_user_interaction"]) if cvss else "unknown",
        "cwe_id": cwe_id or "unknown",
        "has_cwe": cwe_id is not None,
        "missing_cvss": cvss is None,
        "age_days_at_decision": float((decision - pub.date()).days),
    }
    costs = make_act_wait_costs(
        {
            "missing_cvss": sku["missing_cvss"],
            "cvss_base_score": sku["cvss_base_score"],
            "cvss_attack_vector": sku["cvss_attack_vector"],
            "cvss_attack_complexity": sku["cvss_attack_complexity"],
        },
        BASE_LOSS,
        BASE_PATCH_COST,
        RESIDUAL_LOSS_FRACTION,
        use_cvss=True,
    )

    def stamp(value: datetime | None) -> str | None:
        return value.isoformat() if value is not None else None

    return {
        "instance_id": f"{INSTANCE_ID_PREFIX}::{cve_id}::{decision.isoformat()}",
        "split": "train",
        "text_docs": [
            {
                "doc_id": f"{cve_id}-nvd-description",
                "doc_type": "cve_description",
                "text": row["description"],
                "metadata": {
                    "cve_id": cve_id,
                    "source": "nvd",
                    "published_date": pub.date().isoformat(),
                    "anchor_date": decision.isoformat(),
                    "text_provenance": TEXT_PROVENANCE,
                    "text_as_of": stamp(rec["description_as_of"]),
                },
            }
        ],
        "structured_covariates": {
            "context": {
                "task_type": TASK_TYPE,
                "anchor_date": decision.isoformat(),
                "horizon_days": HORIZON_DAYS,
                "label_type": LABEL_TYPE,
                "label_observation_date": endpoint.isoformat(),
            },
            "skus": [sku],
        },
        "semantic_targets_optional": None,
        "uncertainty_targets": {
            "sku_targets": [
                {
                    "sku_id": cve_id,
                    "realized_demand": float(label),
                    "realized_risk_event": label,
                    "label_type": LABEL_TYPE,
                    # Only a listing inside (D, D + H] is recorded. A later listing is
                    # not part of this task's label and must not change any byte.
                    "kev_date": kev_added.isoformat() if label else None,
                    "target_start": decision.isoformat(),
                    "target_end": endpoint.isoformat(),
                    "oracle_quantiles": {"q10": float(label), "q50": float(label), "q90": float(label)},
                }
            ]
        },
        "optimization_metadata": {
            "optimizer_type": OPTIMIZER_TYPE,
            "text_provenance": TEXT_PROVENANCE,
            "anchor_date": decision.isoformat(),
            "coupling_key": month_key(decision),
            "feature_as_of": {
                "cutoff": pub.isoformat(),
                "policy": TEXT_PROVENANCE,
                "reconstructed": True,
                "description": stamp(rec["description_as_of"]),
                "cvss": stamp(rec["cvss_as_of"]),
                "cvss_version": cvss["cvss_version"] if cvss else None,
                "cwe": stamp(rec["cwe_as_of"]),
            },
            "sku_params": [
                {
                    "sku_id": cve_id,
                    "patch_cost": float(costs["patch_cost"]),
                    "wait_cost": float(costs["wait_cost"]),
                    "loss_if_exploited": float(costs["loss_if_exploited"]),
                    "residual_loss_if_patched": float(costs["residual_loss_if_patched"]),
                }
            ],
        },
    }


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

def build_from_inputs(
    inputs: Inputs, *, config: Mapping[str, Any] | None = None,
    budget_fraction: float = BUDGET_FRACTION,
) -> dict[str, Any]:
    """Build every monthly pool and every rolling origin. Pure and in memory."""

    cfg = resolve_config(config)
    first, last = cfg["first_month"], cfg["last_complete_month"]
    pool_months = month_range(first, last)
    observation = inputs.kev_observation_date
    history = {str(k).upper(): list(v) for k, v in inputs.history_by_cve.items()}
    kev = {str(k).upper(): v for k, v in inputs.kev_by_cve.items()}

    seen: set[str] = set()
    by_month: dict[str, list[tuple[str, datetime]]] = {}
    outside: dict[str, int] = {}
    for record in inputs.nvd_records:
        cve_id, published = _cve_parts(record)
        if cve_id in seen:
            raise BuildHold(f"duplicate NVD record for {cve_id}")
        seen.add(cve_id)
        pub = _parse_utc_naive(published, f"published of {cve_id}")
        key = month_key(pub)
        if key in pool_months:
            by_month.setdefault(key, []).append((cve_id, pub))
        else:
            outside[key] = outside.get(key, 0) + 1

    pools: dict[str, list[dict[str, Any]]] = {}
    monthly: dict[str, dict[str, Any]] = {}
    pool_meta: dict[str, dict[str, Any]] = {}
    unique_texts: set[str] = set()
    pseudo_owner: dict[str, str] = {}
    scrub_rows = scrub_literals = 0
    for month in pool_months:
        decision = month_end(month)
        endpoint = decision + timedelta(days=HORIZON_DAYS)
        if endpoint > observation:
            raise BuildHold(
                f"label endpoint {endpoint.isoformat()} of pool month {month} is after the KEV snapshot "
                f"date {observation.isoformat()}"
            )
        rows = sorted(by_month.get(month, []), key=lambda item: item[0])
        rejected = kev_by_d = 0
        instances: list[dict[str, Any]] = []
        meta: list[dict[str, Any]] = []
        for cve_id, pub in rows:
            row = _replay_row(cve_id, pub, history.get(cve_id, []))
            if row["rejected_at_pub"]:
                rejected += 1
                continue
            if not row["baseline"]:
                raise BuildHold(f"no pre-publication 'New CVE Received' baseline for {cve_id}")
            if not row["description"].strip():
                raise BuildHold(f"publication-time description is missing for {cve_id}")
            added = _kev_added(kev.get(cve_id))
            if added is not None and added <= decision:
                kev_by_d += 1
                continue
            owner = pseudo_owner.setdefault(row["pseudonym"], cve_id)
            if owner != cve_id:
                raise BuildHold(f"pseudonym collision between {owner} and {cve_id}")
            if row["scrubbed_literals"]:
                scrub_rows += 1
                scrub_literals += row["scrubbed_literals"]
            instance = _instance(row, decision, added)
            instances.append(instance)
            unique_texts.add(row["description"])
            meta.append(
                {
                    "has_cvss": row["rec"]["cvss"] is not None,
                    "has_cwe": row["rec"]["cwe_id"] is not None,
                    "age": (decision - pub.date()).days,
                }
            )
        if len(instances) >= int(cfg["max_pool"]):
            raise BuildHold(f"pool size {len(instances)} for {month} reaches the guard {cfg['max_pool']}")
        pools[month] = instances
        positives = sum(i["uncertainty_targets"]["sku_targets"][0]["realized_risk_event"] for i in instances)
        ages = sorted(m["age"] for m in meta)
        n = len(instances)
        monthly[month] = {
            "decision_date_D": decision.isoformat(),
            "published_in_month": len(rows),
            "rejected_at_publication_excluded": rejected,
            "kev_listed_by_D_excluded": kev_by_d,
            "pool_size": n,
            "positives_H180": positives,
            "label_endpoint": endpoint.isoformat(),
            "cvss_at_publication_fraction": round(sum(m["has_cvss"] for m in meta) / max(1, n), 4),
            "cwe_at_publication_fraction": round(sum(m["has_cwe"] for m in meta) / max(1, n), 4),
            "median_age_days_at_D": ages[n // 2] if n else None,
        }

    origins: dict[str, dict[str, Any]] = {}
    for test_month in cfg["test_months"]:
        val = shift_month(test_month, -VAL_LAG_MONTHS)
        trains = [shift_month(val, -k) for k in range(TRAIN_MONTHS, 0, -1)]
        if trains[0] < first:
            raise BuildHold(f"training window for {test_month} starts before {first}")
        fit_months = trains + [val]
        latest_fit_endpoint = check_fit_label_maturity(fit_months, test_month)
        decision = month_end(test_month)
        test_endpoint = decision + timedelta(days=HORIZON_DAYS)
        if test_endpoint > observation:
            raise BuildHold(
                f"test endpoint {test_endpoint.isoformat()} is after KEV snapshot date {observation.isoformat()}"
            )
        test_pool = pools[test_month]
        if not test_pool or any(not pools[f] for f in fit_months):
            raise BuildHold(f"empty pool in the schedule for {test_month}")
        costs = [i["optimization_metadata"]["sku_params"][0]["patch_cost"] for i in test_pool]
        dp = dp_size(costs, budget_fraction=budget_fraction)
        weights = dp.pop("_weights")
        if dp["nB_cells"] >= int(cfg["max_dp_cells"]):
            raise BuildHold(
                f"exact-DP guard reached for {test_month}: n={dp['n']}, B={dp['capacity_B']}, nB={dp['nB_cells']}"
            )

        def label_of(inst: dict[str, Any]) -> int:
            return inst["uncertainty_targets"]["sku_targets"][0]["realized_risk_event"]

        pos_weight = sum(w for w, inst in zip(weights, test_pool) if label_of(inst) == 1)
        origins[test_month] = {
            "test_month": test_month,
            "decision_date_D": decision.isoformat(),
            "validation_month": val,
            "train_months": [trains[0], trains[-1]],
            "fit_months": fit_months,
            "train_rows": sum(len(pools[m]) for m in trains),
            "train_positives_H180": sum(label_of(i) for m in trains for i in pools[m]),
            "validation_rows": len(pools[val]),
            "validation_positives_H180": sum(label_of(i) for i in pools[val]),
            "test_rows": len(test_pool),
            "test_positives_H180": sum(label_of(i) for i in test_pool),
            "latest_fit_label_endpoint": latest_fit_endpoint,
            "fit_labels_all_observed_by_D": True,
            "test_label_endpoint": test_endpoint.isoformat(),
            "test_label_observed_in_kev_snapshot": True,
            "exact_dp": dp,
            "oracle_positive_weight_over_capacity": (
                round(pos_weight / dp["capacity_B"], 4) if dp["capacity_B"] else None
            ),
        }

    total_rows = sum(len(p) for p in pools.values())
    report = {
        "schema": "cyberpatch_decision_v2_count_report_v1",
        "builder_id": BUILDER_ID,
        "task_id": TASK_ID,
        "config": {**{k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}},
        "fixed": {
            "horizon_days": HORIZON_DAYS,
            "train_months": TRAIN_MONTHS,
            "validation_lag_months": VAL_LAG_MONTHS,
            "budget_fraction": budget_fraction,
            "cost_precision": COST_PRECISION,
            "base_loss": BASE_LOSS,
            "base_patch_cost": BASE_PATCH_COST,
            "residual_loss_fraction": RESIDUAL_LOSS_FRACTION,
        },
        "kev_observation_date": observation.isoformat(),
        "source_pins": dict(inputs.source_pins),
        "monthly": monthly,
        "pool_totals": {
            "months": len(pool_months),
            "rows": total_rows,
            "positives_H180": sum(m["positives_H180"] for m in monthly.values()),
            "rejected_at_publication_excluded": sum(m["rejected_at_publication_excluded"] for m in monthly.values()),
            "kev_listed_by_D_excluded": sum(m["kev_listed_by_D_excluded"] for m in monthly.values()),
        },
        "records_outside_pool_months": dict(sorted(outside.items())),
        "origins": [origins[m] for m in cfg["test_months"]],
        "origin_totals": {
            "test_months": len(origins),
            "test_rows": sum(o["test_rows"] for o in origins.values()),
            "test_positives_H180": sum(o["test_positives_H180"] for o in origins.values()),
            "max_test_pool": max(o["test_rows"] for o in origins.values()),
            "max_nB": max(o["exact_dp"]["nB_cells"] for o in origins.values()),
        },
        "pseudonymization": {
            "algorithm": PSEUDONYM_ALGORITHM,
            "salt": PSEUDONYM_SALT,
            "emitted_identifiers": "instance_id, doc_id, metadata.cve_id, sku_id (three copies)",
            "rows_with_literal_cve_in_text": scrub_rows,
            "literal_cve_ids_rewritten_in_text": scrub_literals,
            "pseudonyms_distinct": len(pseudo_owner),
        },
        "extraction_documents": {
            "pooled_rows_needing_text_features": total_rows,
            "distinct_description_texts": len(unique_texts),
        },
    }
    return {
        "builder_id": BUILDER_ID,
        "pseudonym_owner": dict(pseudo_owner),
        "pools": pools,
        "origins": origins,
        "report": report,
    }


def origin_instances(result: Mapping[str, Any], test_month: str) -> dict[str, list[dict[str, Any]]]:
    """Return the rolling split for one origin, restamped from the monthly pools."""

    origin = result["origins"][test_month]
    pools = result["pools"]
    blocks = {
        "train": [i for m in origin["fit_months"][:-1] for i in pools[m]],
        "val": list(pools[origin["validation_month"]]),
        "test_id": list(pools[test_month]),
        "test_ood_style": [],
        "test_ood_regime": [],
    }
    out: dict[str, list[dict[str, Any]]] = {}
    for split, rows in blocks.items():
        stamped = []
        for row in rows:
            copy_ = copy.deepcopy(row)
            copy_["split"] = split
            copy_["structured_covariates"]["context"]["split_semantic"] = ROLLING_SPLIT_SEMANTICS[split]
            stamped.append(copy_)
        out[split] = stamped
    return out


def dumps_instance(instance: Mapping[str, Any]) -> str:
    return json.dumps(instance, sort_keys=True, allow_nan=False)


def canonical_bytes(result: Mapping[str, Any]) -> bytes:
    """Deterministic serialization of every emitted instance, for invariance tests."""

    lines: list[str] = []
    for month in sorted(result["pools"]):
        lines.extend(f"pool:{month}:{dumps_instance(i)}" for i in result["pools"][month])
    for test_month in sorted(result["origins"]):
        for split, rows in origin_instances(result, test_month).items():
            lines.extend(f"{test_month}:{split}:{dumps_instance(i)}" for i in rows)
    return "\n".join(lines).encode("utf-8")


# --------------------------------------------------------------------------
# Paths: pins, streaming read, output
# --------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_source_pins(data_root: Path, *, archived: bool = True) -> dict[str, Any]:
    """Verify downloader hashes and, for the historical build, snapshot pins."""

    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    pins: dict[str, Any] = {}
    for name, expected in EXPECTED_SOURCE_SHA256.items():
        path = data_root / name
        size = path.stat().st_size
        digest = sha256_file(path)
        manifest_entry = manifest["files"][name]
        if archived and (size != EXPECTED_SOURCE_BYTES[name] or digest != expected):
            raise BuildHold(f"{name} does not match the protocol pin")
        if digest != manifest_entry["sha256"] or size != manifest_entry["bytes"]:
            raise BuildHold(f"{name} does not match the downloader manifest")
        pins[name] = {"sha256": digest, "bytes": size, "matches_download_manifest": True}
    pins["epss_anchor_scores.csv"]["read_by_builder"] = False
    return pins


def stream_nvd_minimal(path: Path) -> Iterator[dict[str, Any]]:
    """Yield ``{"cve": {"id", "published"}}`` for each record. No other field is kept."""

    text = path.read_text(encoding="utf-8")
    marker = '"vulnerabilities": ['
    i = text.index(marker) + len(marker)
    decoder = json.JSONDecoder()
    n = len(text)
    while True:
        while i < n and text[i] in " \n\r\t,":
            i += 1
        if i >= n or text[i] == "]":
            break
        obj, i = decoder.raw_decode(text, i)
        cve = obj["cve"]
        yield {"cve": {"id": cve["id"], "published": cve["published"]}}


def load_inputs(data_root: Path, *, archived: bool = True) -> Inputs:
    """Read a verified source snapshot for the publication-time replay."""
    pins = verify_source_pins(data_root, archived=archived)
    kev_doc = json.loads((data_root / "known_exploited_vulnerabilities.json").read_text(encoding="utf-8"))
    released = _parse_utc_naive(kev_doc["dateReleased"], "KEV dateReleased")
    kev: dict[str, dict[str, Any]] = {}
    for entry in kev_doc["vulnerabilities"]:
        cid = str(entry["cveID"]).upper()
        if cid in kev:
            raise BuildHold(f"duplicate KEV entry for {cid}")
        # Only the date is carried forward. All KEV text fields are dropped here.
        kev[cid] = {"dateAdded": entry["dateAdded"]}
    history_doc = json.loads((data_root / "nvd_change_history.json").read_text(encoding="utf-8"))
    history = {str(k).upper(): v for k, v in history_doc["changes"].items()}
    records = list(stream_nvd_minimal(data_root / "nvd_recent.json"))
    pins_out = dict(pins)
    pins_out["kev_catalog_version"] = kev_doc.get("catalogVersion")
    return Inputs(
        nvd_records=records,
        history_by_cve=history,
        kev_by_cve=kev,
        kev_observation_date=released.date(),
        source_pins=pins_out,
    )


def build_from_paths(
    data_root: str | Path | None = None, *, config: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Verify the pinned files, read them, and build. Writes nothing.

    ``data_root`` defaults to ``<TEXTPREDOPT_DATA>/cyberpatch``.
    """

    root = default_data() if data_root is None else Path(data_root)
    return build_from_inputs(load_inputs(root), config=config)


# --------------------------------------------------------------------------
# Leakage scan
# --------------------------------------------------------------------------

ROW_PUBLISHED = "NVD published (cohort month, age)"
ROW_DESC = "description text"
ROW_CVSS = "CVSS base score and vector components"
ROW_CWE = "CWE id"
ROW_IND = "has_cwe, missing_cvss (indicators)"
ROW_AGE = "age_days_at_decision"
ROW_COST = "patch cost, loss, residual, wait cost"
ROW_LABEL = "KEV dateAdded in (D, D+180] (label only)"
ROW_STRUCT = "structural identifier or schema field (no data content; not a section 3 row)"

#: Emitted field path (list indexes written as [], mapping keys verbatim) to a section 3 row.
FIELD_TO_ROW: dict[str, str] = {
    "instance_id": ROW_STRUCT,
    "split": ROW_STRUCT,
    "semantic_targets_optional": ROW_STRUCT,
    "text_docs[].doc_id": ROW_STRUCT,
    "text_docs[].doc_type": ROW_STRUCT,
    "text_docs[].text": ROW_DESC,
    "text_docs[].metadata.cve_id": ROW_STRUCT,
    "text_docs[].metadata.source": ROW_STRUCT,
    "text_docs[].metadata.published_date": ROW_PUBLISHED,
    "text_docs[].metadata.anchor_date": ROW_PUBLISHED,
    "text_docs[].metadata.text_provenance": ROW_STRUCT,
    "text_docs[].metadata.text_as_of": ROW_DESC,
    "structured_covariates.context.task_type": ROW_STRUCT,
    "structured_covariates.context.anchor_date": ROW_PUBLISHED,
    "structured_covariates.context.horizon_days": ROW_LABEL,
    "structured_covariates.context.label_type": ROW_LABEL,
    "structured_covariates.context.label_observation_date": ROW_LABEL,
    "structured_covariates.context.split_semantic": ROW_STRUCT,
    "structured_covariates.skus[].sku_id": ROW_STRUCT,
    "structured_covariates.skus[].cvss_base_score": ROW_CVSS,
    "structured_covariates.skus[].cvss_attack_vector": ROW_CVSS,
    "structured_covariates.skus[].cvss_attack_complexity": ROW_CVSS,
    "structured_covariates.skus[].cvss_privileges_required": ROW_CVSS,
    "structured_covariates.skus[].cvss_user_interaction": ROW_CVSS,
    "structured_covariates.skus[].cwe_id": ROW_CWE,
    "structured_covariates.skus[].has_cwe": ROW_IND,
    "structured_covariates.skus[].missing_cvss": ROW_IND,
    "structured_covariates.skus[].age_days_at_decision": ROW_AGE,
    "uncertainty_targets.sku_targets[].sku_id": ROW_STRUCT,
    "uncertainty_targets.sku_targets[].realized_demand": ROW_LABEL,
    "uncertainty_targets.sku_targets[].realized_risk_event": ROW_LABEL,
    "uncertainty_targets.sku_targets[].label_type": ROW_LABEL,
    "uncertainty_targets.sku_targets[].kev_date": ROW_LABEL,
    "uncertainty_targets.sku_targets[].target_start": ROW_LABEL,
    "uncertainty_targets.sku_targets[].target_end": ROW_LABEL,
    "uncertainty_targets.sku_targets[].oracle_quantiles.q10": ROW_LABEL,
    "uncertainty_targets.sku_targets[].oracle_quantiles.q50": ROW_LABEL,
    "uncertainty_targets.sku_targets[].oracle_quantiles.q90": ROW_LABEL,
    "optimization_metadata.optimizer_type": ROW_STRUCT,
    "optimization_metadata.text_provenance": ROW_STRUCT,
    "optimization_metadata.anchor_date": ROW_PUBLISHED,
    "optimization_metadata.coupling_key": ROW_PUBLISHED,
    "optimization_metadata.feature_as_of.cutoff": ROW_PUBLISHED,
    "optimization_metadata.feature_as_of.policy": ROW_STRUCT,
    "optimization_metadata.feature_as_of.reconstructed": ROW_STRUCT,
    "optimization_metadata.feature_as_of.description": ROW_DESC,
    "optimization_metadata.feature_as_of.cvss": ROW_CVSS,
    "optimization_metadata.feature_as_of.cvss_version": ROW_CVSS,
    "optimization_metadata.feature_as_of.cwe": ROW_CWE,
    "optimization_metadata.sku_params[].sku_id": ROW_STRUCT,
    "optimization_metadata.sku_params[].patch_cost": ROW_COST,
    "optimization_metadata.sku_params[].wait_cost": ROW_COST,
    "optimization_metadata.sku_params[].loss_if_exploited": ROW_COST,
    "optimization_metadata.sku_params[].residual_loss_if_patched": ROW_COST,
}

FORBIDDEN_KEY_SUBSTRINGS = (
    "epss", "published_age_days", "remaining_horizon", "vulnstatus", "lastmodified", "cisa",
    "kev_catalogue", "differs_from_snapshot", "reference", "dateadded", "date_added", "duedate",
    "ransomware", "known_exploited",
)


def iter_field_paths(value: Any, prefix: str = "") -> Iterator[str]:
    """Yield leaf field paths with list indexes normalized to ``[]``."""

    if isinstance(value, Mapping):
        for key, sub in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(sub, (Mapping, list)):
                yield from iter_field_paths(sub, path)
            else:
                yield path
    elif isinstance(value, list):
        if not value:
            yield prefix + "[]"
        for sub in value:
            if isinstance(sub, (Mapping, list)):
                yield from iter_field_paths(sub, prefix + "[]")
            else:
                yield prefix + "[]"
    else:
        yield prefix


def leakage_scan(instance_rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Map every emitted field to a section 3 row. Unmapped or forbidden fields fail."""

    seen: dict[str, int] = {}
    rows = 0
    label_violations = 0
    literal_cve_rows = 0
    for row in instance_rows:
        rows += 1
        if CVE_STRICT.search(json.dumps(row, sort_keys=True)):
            literal_cve_rows += 1
        for path in iter_field_paths(row):
            seen[path] = seen.get(path, 0) + 1
        target = row["uncertainty_targets"]["sku_targets"][0]
        if target["kev_date"] is not None:
            ctx = row["structured_covariates"]["context"]
            anchor = date.fromisoformat(ctx["anchor_date"])
            kev_date = date.fromisoformat(target["kev_date"])
            if not (anchor < kev_date <= anchor + timedelta(days=HORIZON_DAYS)) or target["realized_risk_event"] != 1:
                label_violations += 1
        elif target["realized_risk_event"] != 0:
            label_violations += 1
    unmapped = sorted(p for p in seen if p not in FIELD_TO_ROW)
    forbidden = sorted(
        p for p in seen if any(s in p.lower() for s in FORBIDDEN_KEY_SUBSTRINGS)
    )
    by_row: dict[str, list[str]] = {}
    for path in sorted(seen):
        by_row.setdefault(FIELD_TO_ROW.get(path, "UNMAPPED"), []).append(path)
    return {
        "rows_scanned": rows,
        "distinct_field_paths": len(seen),
        "unmapped_fields": unmapped,
        "forbidden_name_fields": forbidden,
        "label_violations": label_violations,
        "rows_with_literal_cve_identifier": literal_cve_rows,
        "fields_by_proposal_row": by_row,
        "structural_fields_without_section3_row": by_row.get(ROW_STRUCT, []),
        "pass": not unmapped and not forbidden and label_violations == 0 and literal_cve_rows == 0,
    }
