"""Reconstruct an NVD CVE record as it stood at a decision anchor.

An NVD record is mutable. The CNA may revise the description after
publication, and NVD analysts attach the CVSS vector, the CWE mapping and the
CPE list days to months later. A single crawl therefore carries post-anchor
values, which is what conformance check ``B5`` rejects: a model input must be
the value that existed at the decision anchor.

NVD publishes every edit through the CVE Change History API. Each event
carries a ``created`` timestamp and a list of ``details``, one per field
touched, with an ``action`` (``Added``, ``Changed``, ``Removed``), a ``type``
(``Description``, ``CWE``, ``CVSS V3.1``, ``Reference`` and so on) and the old
and new values. The first event on a record is ``New CVE Received``, whose
``created`` equals the record's ``published`` timestamp and whose details carry
the CNA-supplied description, CWE, CVSS vector and references.

This module replays those events forward, from nothing, applying only events
with ``created <= cutoff``. A field with no event at or before the cutoff has
no as-of value and stays absent; nothing is ever filled in from the later
crawl.

Two consequences are worth stating.

The history records CVSS *vectors*, not base scores, so a base score has to be
recomputed from the as-of vector. The CVSS v3.0/v3.1 and v2.0 base-score
formulas are implemented here from their specifications. CVSS v4.0 is not:
its score is a macro-vector table lookup rather than a closed-form equation,
so a record whose only as-of metric is v4.0 reconstructs with no CVSS.

The history's ``Description`` details carry no language tag. NVD's initial
event carries the CNA's English description; translations arrive later as
separate events and are almost always after the anchor. The reconstruction
keeps the live descriptions in the order they were added and uses the first.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

#: Description phrases that name exploitation. This is the detector the
#: archived CyberActWait provenance analysis used to measure how often a
#: description states the outcome the label encodes
#: (the private archive). It is reused verbatim
#: so the reconstructed count is comparable with the snapshot-timed one.
EXPLOITATION_NAMING_PATTERN = re.compile(
    r"in[- ]the[- ]wild|activ\w* exploit|known to be exploited", re.IGNORECASE
)

#: History ``type`` strings that carry a CVSS vector, mapped to the version key
#: used when choosing which metric to emit. CVSS v4.0 is deliberately absent:
#: see the module docstring.
CVSS_HISTORY_TYPES: dict[str, str] = {
    "CVSS V3.1": "v3.1",
    "CVSS V3.0": "v3.0",
    "CVSS V3": "v3.0",
    "CVSS V2": "v2.0",
}

#: Preference order when more than one CVSS version has an as-of value. It
#: matches ``textpredopt.adapters.nvd_kev_preprocess._first_metric`` for the versions both
#: understand.
CVSS_VERSION_PRIORITY: tuple[str, ...] = ("v3.1", "v3.0", "v2.0")

#: Event names that withdraw or restore a record.
_REJECT_EVENTS = {"CVE Rejected"}
_UNREJECT_EVENTS = {"CVE Unrejected", "CVE Unrejected by CNA"}

_CVSS_V3_VECTOR = re.compile(
    r"(?:CVSS:3\.[01]/)?"
    r"AV:[NALP]/AC:[LH]/PR:[NLH]/UI:[NR]/S:[UC]/C:[NLH]/I:[NLH]/A:[NLH]"
)
_CVSS_V2_VECTOR = re.compile(r"AV:[LAN]/AC:[HML]/Au:[MSN]/C:[NPC]/I:[NPC]/A:[NPC]")
_CWE_VALUE = re.compile(r"(CWE-\d+|NVD-CWE-[A-Za-z]+)")

#: CWE placeholders NVD uses when it declines to map a weakness. The snapshot
#: extractor rejects them, so the reconstruction rejects them too.
_CWE_PLACEHOLDERS = {"NVD-CWE-OTHER", "NVD-CWE-NOINFO"}


def parse_history_timestamp(value: str | None) -> datetime | None:
    """Parse an NVD ``created`` timestamp into a naive UTC datetime.

    NVD serves change timestamps without an offset and documents them as UTC.
    An offset-aware value is converted to UTC and stripped so every comparison
    in this module is between naive UTC datetimes.
    """

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            parsed = datetime.fromisoformat(text[:10])
        except ValueError:
            return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def describes_exploitation(text: str) -> bool:
    """Return whether a description names exploitation of the vulnerability."""

    return bool(EXPLOITATION_NAMING_PATTERN.search(str(text or "")))


def _strip_source_prefix(value: str, pattern: re.Pattern[str]) -> str | None:
    """Return the first value matching ``pattern`` inside a history detail.

    History details render as ``"<source name> <value>"``, and the source name
    is free text supplied by the recording organisation, so the value is found
    by matching rather than by splitting on whitespace.
    """

    match = pattern.search(str(value or ""))
    return match.group(0) if match else None


def parse_cvss_v3_vector(value: str) -> dict[str, str] | None:
    """Parse a CVSS v3.x base vector into its metric letters."""

    vector = _strip_source_prefix(value, _CVSS_V3_VECTOR)
    if vector is None:
        return None
    body = vector.split("/", 1)[1] if vector.startswith("CVSS:3.") else vector
    metrics: dict[str, str] = {}
    for part in body.split("/"):
        key, _, letter = part.partition(":")
        metrics[key] = letter
    return metrics


def parse_cvss_v2_vector(value: str) -> dict[str, str] | None:
    """Parse a CVSS v2.0 base vector into its metric letters."""

    vector = _strip_source_prefix(value, _CVSS_V2_VECTOR)
    if vector is None:
        return None
    metrics: dict[str, str] = {}
    for part in vector.split("/"):
        key, _, letter = part.partition(":")
        metrics[key] = letter
    return metrics


def _round_up_1dp(value: float, *, integer_arithmetic: bool) -> float:
    """Round a CVSS score up to one decimal place.

    CVSS v3.1 specifies an integer-arithmetic ``Roundup`` that avoids the
    floating-point edge cases of ``ceil(x * 10) / 10``; v3.0 specifies the
    plain ceiling. Both are implemented so a v3.0 vector scores the way v3.0
    says it does.
    """

    if integer_arithmetic:
        scaled = int(round(value * 100000))
        if scaled % 10000 == 0:
            return scaled / 100000.0
        return (math.floor(scaled / 10000) + 1) / 10.0
    return math.ceil(value * 10) / 10.0


def cvss_v3_base_score(metrics: dict[str, str], *, version: str = "v3.1") -> float | None:
    """Compute a CVSS v3.x base score from parsed vector metrics."""

    attack_vector = {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2}
    attack_complexity = {"L": 0.77, "H": 0.44}
    privileges_unchanged = {"N": 0.85, "L": 0.62, "H": 0.27}
    privileges_changed = {"N": 0.85, "L": 0.68, "H": 0.50}
    user_interaction = {"N": 0.85, "R": 0.62}
    impact_weight = {"H": 0.56, "L": 0.22, "N": 0.0}
    try:
        scope_changed = metrics["S"] == "C"
        privileges = privileges_changed if scope_changed else privileges_unchanged
        exploitability = (
            8.22
            * attack_vector[metrics["AV"]]
            * attack_complexity[metrics["AC"]]
            * privileges[metrics["PR"]]
            * user_interaction[metrics["UI"]]
        )
        base_impact = 1.0 - (
            (1.0 - impact_weight[metrics["C"]])
            * (1.0 - impact_weight[metrics["I"]])
            * (1.0 - impact_weight[metrics["A"]])
        )
    except KeyError:
        return None
    if scope_changed:
        impact = 7.52 * (base_impact - 0.029) - 3.25 * (base_impact - 0.02) ** 15
    else:
        impact = 6.42 * base_impact
    if impact <= 0:
        return 0.0
    total = impact + exploitability
    if scope_changed:
        total *= 1.08
    return _round_up_1dp(min(total, 10.0), integer_arithmetic=version != "v3.0")


def cvss_v2_base_score(metrics: dict[str, str]) -> float | None:
    """Compute a CVSS v2.0 base score from parsed vector metrics."""

    access_vector = {"L": 0.395, "A": 0.646, "N": 1.0}
    access_complexity = {"H": 0.35, "M": 0.61, "L": 0.71}
    authentication = {"M": 0.45, "S": 0.56, "N": 0.704}
    impact_weight = {"N": 0.0, "P": 0.275, "C": 0.660}
    try:
        impact = 10.41 * (
            1.0
            - (1.0 - impact_weight[metrics["C"]])
            * (1.0 - impact_weight[metrics["I"]])
            * (1.0 - impact_weight[metrics["A"]])
        )
        exploitability = (
            20.0
            * access_vector[metrics["AV"]]
            * access_complexity[metrics["AC"]]
            * authentication[metrics["Au"]]
        )
    except KeyError:
        return None
    adjustment = 0.0 if impact == 0 else 1.176
    return round(((0.6 * impact) + (0.4 * exploitability) - 1.5) * adjustment, 1)


#: Map a CVSS v3 vector onto the field names the provider's feature block uses.
_V3_ATTACK_VECTOR = {"N": "NETWORK", "A": "ADJACENT_NETWORK", "L": "LOCAL", "P": "PHYSICAL"}
_V3_COMPLEXITY = {"L": "LOW", "H": "HIGH"}
_V3_PRIVILEGES = {"N": "NONE", "L": "LOW", "H": "HIGH"}
_V3_USER_INTERACTION = {"N": "NONE", "R": "REQUIRED"}
_V2_ACCESS_VECTOR = {"L": "LOCAL", "A": "ADJACENT_NETWORK", "N": "NETWORK"}
_V2_COMPLEXITY = {"H": "HIGH", "M": "MEDIUM", "L": "LOW"}
_V2_AUTHENTICATION = {"M": "MULTIPLE", "S": "SINGLE", "N": "NONE"}


def cvss_features_from_vector(vector: str, version: str) -> dict[str, Any] | None:
    """Turn one as-of CVSS vector into the provider's CVSS feature block."""

    if version == "v2.0":
        metrics = parse_cvss_v2_vector(vector)
        if metrics is None:
            return None
        score = cvss_v2_base_score(metrics)
        if score is None:
            return None
        return {
            "cvss_base_score": float(score),
            "cvss_attack_vector": _V2_ACCESS_VECTOR.get(metrics["AV"], "unknown"),
            "cvss_attack_complexity": _V2_COMPLEXITY.get(metrics["AC"], "unknown"),
            "cvss_privileges_required": _V2_AUTHENTICATION.get(metrics["Au"], "unknown"),
            "cvss_user_interaction": "unknown",
            "cvss_version": "2.0",
            "missing_cvss": False,
        }
    metrics = parse_cvss_v3_vector(vector)
    if metrics is None:
        return None
    score = cvss_v3_base_score(metrics, version=version)
    if score is None:
        return None
    return {
        "cvss_base_score": float(score),
        "cvss_attack_vector": _V3_ATTACK_VECTOR.get(metrics["AV"], "unknown"),
        "cvss_attack_complexity": _V3_COMPLEXITY.get(metrics["AC"], "unknown"),
        "cvss_privileges_required": _V3_PRIVILEGES.get(metrics["PR"], "unknown"),
        "cvss_user_interaction": _V3_USER_INTERACTION.get(metrics["UI"], "unknown"),
        "cvss_version": version.removeprefix("v"),
        "missing_cvss": False,
    }


def _apply_list_detail(
    live: list[tuple[str, datetime]],
    detail: dict[str, Any],
    created: datetime,
    extract: Callable[[Any], str | None],
) -> None:
    """Apply one Added/Changed/Removed detail to an ordered live-value list."""

    action = str(detail.get("action") or "")
    old_value = extract(detail.get("oldValue"))
    new_value = extract(detail.get("newValue"))
    if action in {"Changed", "Removed"} and old_value is not None:
        for index, (value, _) in enumerate(live):
            if value == old_value:
                del live[index]
                break
    if action in {"Added", "Changed"} and new_value is not None:
        if all(value != new_value for value, _ in live):
            live.append((new_value, created))


def reconstruct_as_of(
    events: Iterable[dict[str, Any]], cutoff: datetime
) -> dict[str, Any]:
    """Replay change events up to ``cutoff`` and return the as-of record.

    ``events`` are NVD ``change`` objects for one CVE, in any order. The
    returned mapping carries only fields an event at or before ``cutoff``
    established. ``description``, ``cvss`` and ``cwe_id`` are ``None`` when no
    such event exists, and ``as_of`` timestamps say which event each field came
    from.
    """

    ordered = sorted(
        (
            (parse_history_timestamp(event.get("created")), event)
            for event in events
            if parse_history_timestamp(event.get("created")) is not None
        ),
        key=lambda item: (item[0], str(item[1].get("cveChangeId") or "")),
    )
    descriptions: list[tuple[str, datetime]] = []
    cwes: list[tuple[str, datetime]] = []
    references: list[tuple[str, datetime]] = []
    cvss_by_version: dict[str, list[tuple[str, datetime]]] = {
        version: [] for version in CVSS_VERSION_PRIORITY
    }
    rejected = False
    applied = 0
    latest: datetime | None = None
    for created, event in ordered:
        if created > cutoff:
            break
        applied += 1
        latest = created
        event_name = str(event.get("eventName") or "")
        if event_name in _REJECT_EVENTS:
            rejected = True
        elif event_name in _UNREJECT_EVENTS:
            rejected = False
        for detail in event.get("details") or []:
            if not isinstance(detail, dict):
                continue
            detail_type = str(detail.get("type") or "")
            if detail_type == "Description":
                _apply_list_detail(
                    descriptions,
                    detail,
                    created,
                    lambda value: str(value).strip() or None if value else None,
                )
            elif detail_type == "CWE":
                _apply_list_detail(
                    cwes,
                    detail,
                    created,
                    lambda value: _strip_source_prefix(value, _CWE_VALUE) if value else None,
                )
            elif detail_type == "Reference":
                _apply_list_detail(
                    references,
                    detail,
                    created,
                    lambda value: _strip_source_prefix(value, re.compile(r"https?://\S+"))
                    if value
                    else None,
                )
            elif detail_type in CVSS_HISTORY_TYPES:
                version = CVSS_HISTORY_TYPES[detail_type]
                pattern = _CVSS_V2_VECTOR if version == "v2.0" else _CVSS_V3_VECTOR
                _apply_list_detail(
                    cvss_by_version[version],
                    detail,
                    created,
                    lambda value, pattern=pattern: _strip_source_prefix(value, pattern)
                    if value
                    else None,
                )

    cvss: dict[str, Any] | None = None
    cvss_as_of: datetime | None = None
    for version in CVSS_VERSION_PRIORITY:
        for vector, created in cvss_by_version[version]:
            features = cvss_features_from_vector(vector, version)
            if features is not None:
                cvss = {**features, "cvss_vector": vector}
                cvss_as_of = created
                break
        if cvss is not None:
            break
    concrete_cwes = [
        (value, created)
        for value, created in cwes
        if value.upper().startswith("CWE-") and value.upper() not in _CWE_PLACEHOLDERS
    ]
    return {
        "description": descriptions[0][0] if descriptions else None,
        "description_as_of": descriptions[0][1] if descriptions else None,
        "description_count": len(descriptions),
        "cvss": cvss,
        "cvss_as_of": cvss_as_of,
        "cwe_id": concrete_cwes[0][0].upper() if concrete_cwes else None,
        "cwe_as_of": concrete_cwes[0][1] if concrete_cwes else None,
        "reference_urls": [value for value, _ in references],
        "reference_as_of": references[-1][1] if references else None,
        "is_rejected": rejected,
        "events_applied": applied,
        "events_available": len(ordered),
        "latest_event_as_of": latest,
    }


def load_change_history(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load a staged change-history file into a CVE-keyed event index.

    Accepts the file ``scripts/download_cyberpatch_data.py`` stages, which
    keys pruned event lists by CVE id under ``changes``, and the raw API page
    shape, which carries a flat ``cveChanges`` list. Test fixtures may use
    either.
    """

    return index_change_history(json.loads(Path(path).read_text(encoding="utf-8")))


def index_change_history(payload: Any) -> dict[str, list[dict[str, Any]]]:
    """Index an already-parsed change-history payload by CVE id.

    Accepts the staged shape, which keys pruned event lists by CVE id under
    ``changes``; the raw API shape, which carries a flat ``cveChanges`` list of
    ``{"change": {...}}`` wrappers; and a bare list of either.
    """

    index: dict[str, list[dict[str, Any]]] = {}
    if isinstance(payload, dict) and isinstance(payload.get("changes"), dict):
        for cve_id, events in payload["changes"].items():
            index[str(cve_id).upper()] = [dict(event) for event in events]
        return index
    raw_changes: list[Any]
    if isinstance(payload, dict) and isinstance(payload.get("cveChanges"), list):
        raw_changes = payload["cveChanges"]
    elif isinstance(payload, list):
        raw_changes = payload
    else:
        raise ValueError("Change-history payload must carry 'changes' or 'cveChanges'")
    for item in raw_changes:
        if not isinstance(item, dict):
            continue
        change = item.get("change", item)
        if not isinstance(change, dict):
            continue
        cve_id = str(change.get("cveId") or "").upper()
        if not cve_id:
            continue
        index.setdefault(cve_id, []).append(dict(change))
    return index
