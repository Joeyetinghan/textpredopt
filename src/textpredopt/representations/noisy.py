"""Noisy semantic extractor built from oracle semantics."""

from __future__ import annotations

import numpy as np

from textpredopt.harness.dataset_versioning import EVENT_TYPES, VOLATILITY_REGIMES
from textpredopt.harness.schemas import (
    ExtractionRecord,
    Instance,
    validate_inventory_semantic_payload,
)
from textpredopt.representations.interface import BaseExtractor


class NoisySemanticExtractor(BaseExtractor):
    representation_kind = "semantic_noisy"

    def __init__(
        self,
        *,
        extractor_id: str,
        schema_version: str,
        noise_scale: float,
        seed: int,
    ) -> None:
        self.extractor_id = extractor_id
        self.schema_version = schema_version
        self.noise_scale = noise_scale
        self.seed = seed

    def extract(self, instance: Instance) -> ExtractionRecord:
        if instance.semantic_targets_optional is None:
            raise ValueError("Noisy semantic extractor requires semantic_targets_optional")
        rng = np.random.default_rng(self.seed + sum(ord(ch) for ch in instance.instance_id))
        features = validate_inventory_semantic_payload(instance.semantic_targets_optional)
        features["global_state"]["demand_regime"] = int(
            np.clip(features["global_state"]["demand_regime"] + rng.integers(-1, 2), -2, 2)
        )
        features["global_state"]["trend_score"] = int(
            np.clip(features["global_state"]["trend_score"] + rng.integers(-1, 2), -2, 2)
        )
        if rng.random() < self.noise_scale:
            features["global_state"]["volatility_regime"] = str(rng.choice(VOLATILITY_REGIMES))
        if rng.random() < self.noise_scale:
            features["global_state"]["event_type"] = str(rng.choice(EVENT_TYPES))
        for key, value in features["group_or_item_effects"].items():
            features["group_or_item_effects"][key] = float(value + rng.normal(0.0, self.noise_scale))
        features["risk_signals"]["supply_risk"] = float(
            np.clip(
                features["risk_signals"]["supply_risk"] + rng.normal(0.0, self.noise_scale / 2.0),
                0.0,
                1.0,
            )
        )
        features["confidence"] = float(
            np.clip(features["confidence"] * (1.0 - 0.5 * self.noise_scale), 0.0, 1.0)
        )
        return ExtractionRecord(
            instance_id=instance.instance_id,
            extractor_id=self.extractor_id,
            representation_kind=self.representation_kind,
            schema_version=self.schema_version,
            features=features,
            raw_output_optional=None,
            parse_ok=True,
            cache_key=f"{self.extractor_id}:{instance.instance_id}",
        )
