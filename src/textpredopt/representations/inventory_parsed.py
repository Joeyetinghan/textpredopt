"""Ground-truth extraction of the Inventory Planning briefs.

A rule-based parser reads the visible text of the two briefs, matches each sentence against the
generator's sentence banks, and resolves disagreements in favor of the field's own brief. It returns
ten ground-truth features (demand level, trend, volatility, event type, four category effects, supply risk,
and a confidence field fixed at 0). With the indicator block, 13 more indicators bring the total to 23.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

import numpy as np

from textpredopt.generation.text_v2 import _surface_banks
from textpredopt.harness.schemas import ExtractionRecord, Instance, TextDocument
from textpredopt.pipeline._io import digest
from textpredopt.representations.interface import BaseExtractor

_CATEGORIES = ("cat_1", "cat_2", "cat_3", "cat_4")
_CATEGORY_VALUES = {-3: -0.425, -2: -0.225, -1: -0.085, 0: 0.0, 1: 0.085, 2: 0.225, 3: 0.425}
_SUPPLY_VALUES = (0.125, 0.30, 0.50, 0.675)
_BANKS = {"demand": "demand_regime", "trend": "trend_score", "volatility": "volatility_regime",
          "event": "event_type", "supply": "supply_risk"}
_RISK = {"volatility_regime", "supply_risk"}


def _vocabulary() -> tuple[dict[str, list[str]], dict[str, tuple[str, str | int]]]:
    """Collect the brief headers and the sentence to claim table of both text styles."""
    headers: dict[str, list[str]] = {"risk": [], "level": []}
    claims = {}
    for style in ("id_style", "ood_style"):
        banks, names = _surface_banks(style)
        for role in headers:
            headers[role].extend(banks["headers"][role])
        for bank, field in _BANKS.items():
            for code, sentences in banks[bank].items():
                value = str(code) if bank in {"volatility", "event"} else int(code)
                claims.update((sentence, (field, value)) for sentence in sentences)
        for code, sentences in banks["category"].items():
            for category in _CATEGORIES:
                for sentence in sentences:
                    claims[sentence.format(category=names[category])] = (category, int(code))
    return headers, claims


_HEADERS, _CLAIMS = _vocabulary()


def parsed_features(documents: Sequence[TextDocument], *, indicators: bool) -> dict[str, Any]:
    """Resolve claims using the field's preferred brief and return ten or 23 fields."""
    claims: dict[str, dict[str, list[Any]]] = {}
    roles = set()
    for doc in documents:
        role = doc.doc_type
        if role not in _HEADERS:
            raise ValueError(f"Unknown Inventory brief type: {role}")
        roles.add(role)
        header = next((h for h in _HEADERS[role] if doc.text.startswith(h)), "")
        for sentence in re.split(r"(?<=\.)\s+", doc.text[len(header):].strip()):
            if sentence in _CLAIMS:
                field, code = _CLAIMS[sentence]
                claims.setdefault(field, {"level": [], "risk": []})[role].append(code)

    codes: dict[str, Any] = {}
    meta: dict[str, Any] = {"level_present": float("level" in roles), "risk_present": float("risk" in roles),
                            "n_conflicts": 0.0, "n_fallback_nonhome": 0.0}
    for field in (*_BANKS.values(), *_CATEGORIES):
        by_role = claims.get(field, {})
        home, other = ("risk", "level") if field in _RISK else ("level", "risk")
        preferred, secondary = by_role.get(home, []), by_role.get(other, [])
        counts = Counter(preferred or secondary)
        # The published tie break uses lexicographic order of the encoded codes.
        codes[field] = min(counts, key=lambda c: (-counts[c], str(c))) if counts else None
        conflict = float(len(set(preferred + secondary)) > 1)
        meta["n_conflicts"] += conflict
        meta["n_fallback_nonhome"] += float(bool(secondary) and not preferred)
        if field in ("demand_regime", "volatility_regime"):
            alt = next((code for code in secondary if code != codes[field]), None) if preferred else None
            meta["conflict_" + field] = conflict
            meta["alt_" + field] = (alt or "none") if field == "volatility_regime" else float(alt or 0)
        elif field == "supply_risk" or field in _CATEGORIES:
            meta[field + "_bin"] = float(codes[field] or 0)

    supply = codes["supply_risk"]
    features = {
        "global_state": {"demand_regime": codes["demand_regime"] or 0, "trend_score": codes["trend_score"] or 0,
                         "volatility_regime": codes["volatility_regime"] or "medium",
                         "event_type": codes["event_type"] or "none"},
        "group_or_item_effects": {key: _CATEGORY_VALUES[codes[key] or 0] for key in _CATEGORIES},
        "risk_signals": {"supply_risk": 0.0 if supply is None else _SUPPLY_VALUES[supply]},
        "confidence": 0.0,
    }
    if indicators:
        features["parse_meta"] = meta
    return features


def _derangement(seed: int, permutation: int, split: str, n: int) -> np.ndarray:
    """Return a seeded uniform derangement of range(n), so no instance keeps its own fields."""
    if n < 2:
        raise ValueError("A shuffled control needs at least two instances per split")
    key = f"textpredopt-r3-shuffle-v2-derangement|seed={seed}|perm={permutation}|split={split}"
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))
    identity = np.arange(n)
    while True:
        order = rng.permutation(n)
        if not (order == identity).any():
            return order


class ParsedInventory(BaseExtractor):
    """Associate each event with a complete feature record from the same split."""

    representation_kind = "ladder_features"
    schema_version = "demandshift_information_ladder_v1"

    def __init__(self, splits: Sequence[Sequence[Instance]], *, seed: int, indicators: bool,
                 permutation: int | None = None) -> None:
        self.extractor_id = "parsed-23" if indicators else "parsed-10"
        self.records = {}
        if permutation is not None and permutation not in range(5):
            raise ValueError("Expected a shuffle index from 0 through 4")
        for instances in splits:
            rows = [parsed_features(item.text_docs, indicators=indicators) for item in instances]
            if permutation is not None and instances:
                split = instances[0].split
                order = _derangement(seed, permutation, split, len(rows))
                rows = [rows[i] for i in order]
            self.records.update(((item.split, item.instance_id), row) for item, row in zip(instances, rows, strict=True))

    def extract(self, instance: Instance) -> ExtractionRecord:
        """Return the visible-text fields for one predictor input."""
        fields = self.records[instance.split, instance.instance_id]
        return ExtractionRecord(instance.instance_id, self.extractor_id, self.representation_kind,
                                self.schema_version, fields, None, True, f"{self.extractor_id}:{instance.instance_id}")
