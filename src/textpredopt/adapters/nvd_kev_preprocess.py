"""Preprocessing helpers for NVD/KEV vulnerability data."""

from __future__ import annotations

import math
import re
from datetime import date, datetime, time, timedelta
from typing import Any

from textpredopt.adapters.nvd_kev_history import parse_history_timestamp, reconstruct_as_of

CVE_PATTERN = re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE)

#: How the as-of cutoff is derived from an NVD record.
#:
#: ``published_timestamp`` cuts at the exact moment NVD published the record.
#: The ``New CVE Received`` change event's ``created`` value equals that
#: timestamp, so the reconstruction admits the CNA's initial description, CWE,
#: CVSS and references and nothing later. It is the strictest reading of the
#: anchor, and it is the default.
#:
#: ``anchor_end_of_day`` cuts at the last microsecond of the publication date,
#: which also admits analyst enrichment recorded later the same calendar day.
#: A defender reading the record at the end of publication day would have seen
#: those values, so the looser rule is offered; it is not the default, because
#: how fast NVD enriches a record is itself a function of the attention that
#: precedes a KEV listing.
ANCHOR_CUTOFF_POLICIES = ("published_timestamp", "anchor_end_of_day")


def normalize_cve_id(value: str) -> str:
    """Normalize a CVE identifier to uppercase CVE-year-number form."""

    cleaned = value.strip().upper()
    match = CVE_PATTERN.search(cleaned)
    if not match:
        raise ValueError(f"Invalid CVE ID: {value!r}")
    return match.group(0).upper()


def parse_date(value: str | None) -> date | None:
    """Parse common date and datetime strings into a date."""

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if "T" not in text and len(text) >= 10:
        text = text[:10]
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _cve_payload(raw: dict[str, Any]) -> dict[str, Any]:
    return dict(raw.get("cve", raw))


def _english_description(cve: dict[str, Any]) -> str:
    descriptions = cve.get("descriptions") or []
    for item in descriptions:
        if isinstance(item, dict) and item.get("lang") == "en" and str(item.get("value", "")).strip():
            return str(item["value"]).strip()
    for item in descriptions:
        if isinstance(item, dict) and str(item.get("value", "")).strip():
            return str(item["value"]).strip()
    return str(cve.get("description") or cve.get("summary") or "").strip()


def _first_metric(metrics: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        items = metrics.get(key)
        if isinstance(items, list) and items:
            return dict(items[0])
    return None


def extract_cvss_features(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract a small stable CVSS feature set from an NVD record."""

    cve = _cve_payload(raw)
    metric = _first_metric(cve.get("metrics") or {})
    defaults = {
        "cvss_base_score": 0.0,
        "cvss_attack_vector": "unknown",
        "cvss_attack_complexity": "unknown",
        "cvss_privileges_required": "unknown",
        "cvss_user_interaction": "unknown",
        "missing_cvss": True,
    }
    if metric is None:
        return defaults
    data = dict(metric.get("cvssData") or {})
    score = data.get("baseScore")
    if score is None:
        return defaults
    attack_vector = data.get("attackVector") or data.get("accessVector") or "unknown"
    attack_complexity = data.get("attackComplexity") or data.get("accessComplexity") or "unknown"
    privileges = data.get("privilegesRequired") or data.get("authentication") or "unknown"
    user_interaction = data.get("userInteraction")
    if user_interaction is None and "userInteractionRequired" in metric:
        user_interaction = "REQUIRED" if metric.get("userInteractionRequired") else "NONE"
    return {
        "cvss_base_score": float(score),
        "cvss_attack_vector": str(attack_vector).upper(),
        "cvss_attack_complexity": str(attack_complexity).upper(),
        "cvss_privileges_required": str(privileges).upper(),
        "cvss_user_interaction": str(user_interaction or "unknown").upper(),
        "missing_cvss": False,
    }


def extract_cwe(raw: dict[str, Any]) -> str | None:
    """Extract the first concrete CWE ID, if any."""

    cve = _cve_payload(raw)
    for weakness in cve.get("weaknesses") or []:
        if not isinstance(weakness, dict):
            continue
        for item in weakness.get("description") or []:
            if not isinstance(item, dict):
                continue
            value = str(item.get("value") or "").strip().upper()
            if value.startswith("CWE-") and value not in {"NVD-CWE-OTHER", "NVD-CWE-NOINFO"}:
                return value
    return None


def normalize_nvd_vulnerability(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize one NVD API vulnerability object."""

    cve = _cve_payload(raw)
    cve_id = normalize_cve_id(str(cve.get("id") or cve.get("cve_id") or cve.get("cveID")))
    description = _english_description(cve)
    cwe_id = extract_cwe(raw)
    cvss = extract_cvss_features(raw)
    vuln_status = str(cve.get("vulnStatus") or "").lower()
    is_rejected = "reject" in vuln_status or description.lower().startswith("** reject **")
    normalized = {
        "cve_id": cve_id,
        "published_date": parse_date(cve.get("published") or cve.get("published_date")),
        "last_modified_date": parse_date(cve.get("lastModified") or cve.get("last_modified_date")),
        "description": description,
        "cwe_id": cwe_id,
        "is_rejected": is_rejected,
    }
    normalized.update(cvss)
    return normalized


def anchor_cutoff(
    raw: dict[str, Any], anchor_date: date, policy: str = "published_timestamp"
) -> datetime:
    """Return the as-of cutoff for one NVD record under ``policy``.

    ``published_timestamp`` prefers the record's own ``published`` value and
    falls back to the end of the anchor date when the record carries no usable
    timestamp, which is what compact test fixtures do.
    """

    if policy not in ANCHOR_CUTOFF_POLICIES:
        raise ValueError(
            f"anchor_cutoff_policy must be one of {ANCHOR_CUTOFF_POLICIES}: {policy!r}"
        )
    end_of_day = datetime.combine(anchor_date, time.max)
    if policy == "anchor_end_of_day":
        return end_of_day
    cve = _cve_payload(raw)
    published = parse_history_timestamp(cve.get("published") or cve.get("published_date"))
    if published is None or published.date() != anchor_date:
        return end_of_day
    return published


def normalize_nvd_vulnerability_as_of(
    raw: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    policy: str = "published_timestamp",
) -> dict[str, Any]:
    """Normalize one NVD record as it stood at its own decision anchor.

    The snapshot record supplies only the CVE id, the publication date and the
    rejection status; every model-input field -- description, CVSS, CWE -- comes
    from replaying ``events`` up to the anchor cutoff. A field with no event at
    or before the cutoff is absent, and is never filled in from the snapshot.

    Rejection is the one snapshot value that still gates eligibility. A record
    NVD later rejected is not a vulnerability, so its KEV label means nothing
    and it is dropped; that is a selection filter, not a feature, and
    ``is_rejected_as_of`` records what the record's status was at the anchor.
    """

    snapshot = normalize_nvd_vulnerability(raw)
    anchor_date = snapshot["published_date"]
    if anchor_date is None:
        raise ValueError(f"NVD record {snapshot['cve_id']} has no publication date")
    cutoff = anchor_cutoff(raw, anchor_date, policy)
    as_of = reconstruct_as_of(events, cutoff)
    cvss = as_of["cvss"]
    record: dict[str, Any] = {
        "cve_id": snapshot["cve_id"],
        "published_date": anchor_date,
        "last_modified_date": snapshot["last_modified_date"],
        "description": as_of["description"] or "",
        "cwe_id": as_of["cwe_id"],
        "is_rejected": bool(snapshot["is_rejected"] or as_of["is_rejected"]),
        "is_rejected_as_of": bool(as_of["is_rejected"]),
        "cvss_base_score": float(cvss["cvss_base_score"]) if cvss else 0.0,
        "cvss_attack_vector": cvss["cvss_attack_vector"] if cvss else "unknown",
        "cvss_attack_complexity": cvss["cvss_attack_complexity"] if cvss else "unknown",
        "cvss_privileges_required": cvss["cvss_privileges_required"] if cvss else "unknown",
        "cvss_user_interaction": cvss["cvss_user_interaction"] if cvss else "unknown",
        "cvss_version": cvss["cvss_version"] if cvss else None,
        "missing_cvss": cvss is None,
        "as_of_cutoff": cutoff.isoformat(),
        "as_of_policy": policy,
        "description_as_of": _isoformat_or_none(as_of["description_as_of"]),
        "cvss_as_of": _isoformat_or_none(as_of["cvss_as_of"]),
        "cwe_as_of": _isoformat_or_none(as_of["cwe_as_of"]),
        "reference_as_of": _isoformat_or_none(as_of["reference_as_of"]),
        "reference_count_as_of": len(as_of["reference_urls"]),
        "history_events_applied": int(as_of["events_applied"]),
        "history_events_available": int(as_of["events_available"]),
    }
    record["differs_from_snapshot"] = {
        "description": record["description"].strip() != snapshot["description"].strip(),
        "cvss": (
            bool(snapshot["missing_cvss"]) != record["missing_cvss"]
            or (
                not record["missing_cvss"]
                and abs(
                    float(snapshot["cvss_base_score"]) - record["cvss_base_score"]
                )
                > 1e-9
            )
        ),
        "cwe": snapshot["cwe_id"] != record["cwe_id"],
    }
    return record


def _isoformat_or_none(value: datetime | None) -> str | None:
    """Return an ISO-8601 string for a timestamp, or ``None``."""

    return value.isoformat() if value is not None else None


def choose_epss_at_or_before_anchor(
    cve_id: str,
    anchor_date: date,
    epss_by_date: dict[tuple[str, str], dict[str, float]],
) -> dict[str, Any]:
    """Choose the latest dated EPSS row at or before the anchor date."""

    normalized_id = normalize_cve_id(cve_id)
    best_date: date | None = None
    best_values: dict[str, float] | None = None
    for (date_text, row_cve_id), values in epss_by_date.items():
        if normalize_cve_id(row_cve_id) != normalized_id:
            continue
        row_date = parse_date(date_text)
        if row_date is None or row_date > anchor_date:
            continue
        if best_date is None or row_date > best_date:
            best_date = row_date
            best_values = values
    if best_date is None or best_values is None:
        return {
            "epss_at_anchor": 0.0,
            "epss_percentile_at_anchor": 0.0,
            "epss_feature_date": None,
            "missing_epss": True,
        }
    return {
        "epss_at_anchor": float(best_values["epss"]),
        "epss_percentile_at_anchor": float(best_values["percentile"]),
        "epss_feature_date": best_date.isoformat(),
        "missing_epss": False,
    }


def index_epss_by_cve(
    epss_by_date: dict[tuple[str, str], dict[str, float]],
) -> dict[str, list[tuple[date, dict[str, float]]]]:
    """Group dated EPSS rows by normalized CVE id, sorted by date.

    ``load_epss_scores`` returns one entry per (date, cve) pair. Choosing the
    row at or before an anchor by scanning that flat mapping costs O(rows) per
    CVE, which is quadratic over a 166k-record staged window (hours). Indexing
    once makes each lookup O(rows for that CVE).
    """

    index: dict[str, list[tuple[date, dict[str, float]]]] = {}
    for (date_text, row_cve_id), values in epss_by_date.items():
        row_date = parse_date(date_text)
        if row_date is None:
            continue
        index.setdefault(normalize_cve_id(row_cve_id), []).append((row_date, values))
    for rows in index.values():
        rows.sort(key=lambda item: item[0])
    return index


def choose_epss_from_index(
    cve_id: str,
    anchor_date: date,
    epss_index: dict[str, list[tuple[date, dict[str, float]]]],
) -> dict[str, Any]:
    """Choose the latest dated EPSS row at or before the anchor from an index.

    Equivalent to :func:`choose_epss_at_or_before_anchor` on the un-indexed
    mapping, but linear in the number of rows for this CVE.
    """

    best: tuple[date, dict[str, float]] | None = None
    for row_date, values in epss_index.get(normalize_cve_id(cve_id), []):
        if row_date > anchor_date:
            break
        best = (row_date, values)
    if best is None:
        return {
            "epss_at_anchor": 0.0,
            "epss_percentile_at_anchor": 0.0,
            "epss_feature_date": None,
            "missing_epss": True,
        }
    return {
        "epss_at_anchor": float(best[1]["epss"]),
        "epss_percentile_at_anchor": float(best[1]["percentile"]),
        "epss_feature_date": best[0].isoformat(),
        "missing_epss": False,
    }


def kev_label_within_horizon(
    kev_date: date | None,
    anchor_date: date,
    horizon_days: int,
    label_observed_through: date | None = None,
) -> tuple[int, str | None]:
    """Decide one KEV label from a listing date, an anchor and a horizon.

    Returns the binary label and the listing date to retain, which is ``None``
    when the catalogue holds nothing for the CVE or holds an entry added after
    the observation date. Kept separate from :func:`compute_kev_label` so a
    materializer that re-censors an already-built candidate pool at a different
    observation date runs the same arithmetic instead of restating it.
    """

    if kev_date is None:
        return 0, None
    if label_observed_through is not None and kev_date > label_observed_through:
        # Added to KEV after the pinned observation date: unknowable then, so
        # treat it as absent rather than leaking a later observation backwards.
        return 0, None
    target_end = anchor_date + timedelta(days=int(horizon_days))
    return int(anchor_date < kev_date <= target_end), kev_date.isoformat()


def compute_kev_label(
    cve_id: str,
    anchor_date: date,
    horizon_days: int,
    kev_by_cve: dict[str, dict[str, Any]],
    label_observed_through: date | None = None,
) -> tuple[int, str | None]:
    """Compute whether a CVE enters KEV within the post-anchor horizon.

    KEV is append-only, so the catalogue an experiment downloads determines the
    labels it computes: a CVE added after an earlier download flips from 0 to 1
    with no change to the vulnerability itself. Passing
    ``label_observed_through`` censors the catalogue to that date, ignoring any
    entry CISA added later, which makes the label a deterministic function of
    (anchor date, horizon, observation date) rather than of download time. Any
    snapshot at least as recent as the observation date then yields identical
    labels.
    """

    record = kev_by_cve.get(normalize_cve_id(cve_id))
    kev_date = (
        parse_date(record.get("dateAdded") or record.get("kevDate"))
        if record is not None
        else None
    )
    return kev_label_within_horizon(
        kev_date,
        anchor_date,
        horizon_days,
        label_observed_through=label_observed_through,
    )


def make_act_wait_costs(
    cve_features: dict[str, Any],
    base_loss: float,
    base_patch_cost: float,
    residual_loss_fraction: float,
    *,
    use_cvss: bool = True,
) -> dict[str, float]:
    """Construct deterministic act/wait costs from allowed CVSS information.

    CVSS affects the objective only when ``use_cvss`` is true and a score is
    available. When CVSS is disabled as a model input, or is missing, costs use
    the configured CVSS-free defaults: ``base_loss``, ``base_patch_cost``, and
    ``residual_loss_fraction * base_loss``. This keeps disabled information out
    of both the predictor and the downstream objective.
    """

    if not use_cvss or bool(cve_features.get("missing_cvss", False)):
        return {
            "loss_if_exploited": float(base_loss),
            "patch_cost": float(base_patch_cost),
            "residual_loss_if_patched": float(residual_loss_fraction) * float(base_loss),
            "wait_cost": 0.0,
        }
    score = float(cve_features.get("cvss_base_score", 0.0))
    attack_vector = str(cve_features.get("cvss_attack_vector", "unknown")).upper()
    complexity = str(cve_features.get("cvss_attack_complexity", "unknown")).upper()
    vector_multiplier = {
        "NETWORK": 1.25,
        "ADJACENT_NETWORK": 1.05,
        "ADJACENT": 1.05,
        "LOCAL": 0.85,
        "PHYSICAL": 0.60,
    }.get(attack_vector, 1.00)
    complexity_multiplier = {"LOW": 1.00, "HIGH": 1.40}.get(complexity, 1.10)
    loss = float(base_loss) * (0.5 + score / 10.0) * vector_multiplier
    patch = float(base_patch_cost) * complexity_multiplier
    residual = float(residual_loss_fraction) * loss
    values = {
        "loss_if_exploited": loss,
        "patch_cost": patch,
        "residual_loss_if_patched": residual,
        "wait_cost": 0.0,
    }
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Act/wait costs must be finite")
    return values
