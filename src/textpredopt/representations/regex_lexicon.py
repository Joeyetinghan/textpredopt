"""Template-matching semantic control for synthetic inventory text."""

from __future__ import annotations

from collections import Counter, defaultdict

from textpredopt.harness.dataset_versioning import CATEGORY_KEYS
from textpredopt.harness.schemas import (
    ExtractionRecord,
    Instance,
    inventory_semantic_template,
)
from textpredopt.representations.interface import BaseExtractor
from textpredopt.generation.text import CATEGORY_DISPLAY_NAMES

DEMAND_PHRASES = {
    "sell-through stepped down sharply": -2,
    "traffic softened a bit": -1,
    "demand was broadly steady": 0,
    "traffic improved modestly": 1,
    "traffic accelerated materially": 2,
}
TREND_PHRASES = {
    "momentum faded as the week progressed": -1,
    "the pattern stayed roughly flat through the week": 0,
    "momentum improved into the weekend": 1,
}
VOLATILITY_PHRASES = {
    "store-to-store variation stayed contained": "low",
    "read-through was uneven across banners": "medium",
    "channel dispersion widened and day-to-day moves were noisy": "high",
}
EVENT_PHRASES = {
    "no single external catalyst dominated the week": "none",
    "festival traffic supported impulse-heavy baskets": "festival",
    "weather disruptions distorted trip timing": "weather",
    "the recent competitor launch pressured value-seeking trips": "competitor_launch",
    "supplier delays fed into uneven shelf positions": "supply_disruption",
}
SUPPLY_PHRASES = {
    "replenishment was visibly strained, with several late arrivals still unresolved": 0.70,
    "fill rates were patchy in a few lanes and replenishment was not fully settled": 0.50,
    "lead times were manageable, though a few replenishment windows slipped": 0.30,
    "replenishment was mostly on time and inbound flow looked stable": 0.10,
}


def _category_phrases(category: str) -> dict[str, float]:
    label = CATEGORY_DISPLAY_NAMES[category]
    capitalized = label.capitalize()
    copula = "were" if label.endswith("s") else "was"
    return {
        f"{capitalized} ran well ahead of baseline": 0.45,
        f"{capitalized} outperformed plan by a clear margin": 0.45,
        f"{capitalized} tracked ahead of plan": 0.25,
        f"{capitalized} {copula} firmer than baseline": 0.25,
        f"{capitalized} looked slightly firmer than usual": 0.09,
        f"{capitalized} leaned modestly positive versus baseline": 0.09,
        f"{capitalized} stayed close to baseline": 0.0,
        f"{capitalized} {copula} roughly in line with plan": 0.0,
        f"{capitalized} {copula} a touch softer than plan": -0.09,
        f"{capitalized} trailed baseline slightly": -0.09,
        f"{capitalized} {copula} below plan": -0.25,
        f"{capitalized} ran softer than expected": -0.25,
        f"{capitalized} lagged badly versus baseline": -0.45,
        f"{capitalized} underperformed plan by a clear margin": -0.45,
        f"availability remained tight where {label} demand ran ahead of plan": 0.25,
        f"{capitalized} availability looked more comfortable as sell-through softened": -0.25,
        f"{capitalized} replenishment was closer to normal than the more volatile lines": 0.0,
    }


def _matches(text: str, phrases: dict[str, object]) -> list[object]:
    lowered = text.lower()
    return [value for phrase, value in phrases.items() if phrase.lower() in lowered]


def _mode_or_default(values: list[object], default: object) -> object:
    if not values:
        return default
    counts = Counter(values)
    return max(counts, key=lambda value: (counts[value], -values.index(value)))


class RegexLexiconExtractor(BaseExtractor):
    """Recover generated semantic phrases with a finite, deterministic lexicon."""

    representation_kind = "regex_lexicon"

    def __init__(self, *, extractor_id: str, schema_version: str) -> None:
        self.extractor_id = extractor_id
        self.schema_version = schema_version

    def extract(self, instance: Instance) -> ExtractionRecord:
        text = " ".join(document.text for document in instance.text_docs)
        features = inventory_semantic_template()
        matches: dict[str, list[object]] = defaultdict(list)
        matches["demand"].extend(_matches(text, DEMAND_PHRASES))
        matches["trend"].extend(_matches(text, TREND_PHRASES))
        matches["volatility"].extend(_matches(text, VOLATILITY_PHRASES))
        matches["event"].extend(_matches(text, EVENT_PHRASES))
        matches["supply"].extend(_matches(text, SUPPLY_PHRASES))
        features["global_state"]["demand_regime"] = int(
            _mode_or_default(matches["demand"], 0)
        )
        features["global_state"]["trend_score"] = int(
            _mode_or_default(matches["trend"], 0)
        )
        features["global_state"]["volatility_regime"] = str(
            _mode_or_default(matches["volatility"], "medium")
        )
        features["global_state"]["event_type"] = str(
            _mode_or_default(matches["event"], "none")
        )
        features["risk_signals"]["supply_risk"] = float(
            _mode_or_default(matches["supply"], 0.0)
        )
        for category in CATEGORY_KEYS:
            category_matches = [float(value) for value in _matches(text, _category_phrases(category))]
            features["group_or_item_effects"][category] = (
                float(sum(category_matches) / len(category_matches)) if category_matches else 0.0
            )
        match_count = sum(len(values) for values in matches.values())
        return ExtractionRecord(
            instance_id=instance.instance_id,
            extractor_id=self.extractor_id,
            representation_kind=self.representation_kind,
            schema_version=self.schema_version,
            features=features,
            raw_output_optional={"matched_global_phrases": match_count},
            parse_ok=True,
            cache_key=f"{self.extractor_id}:{instance.instance_id}",
        )
