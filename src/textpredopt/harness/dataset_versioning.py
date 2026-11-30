"""Frozen benchmark constants."""

from __future__ import annotations

from pathlib import Path

VALID_SPLITS = ("train", "val", "test_id", "test_ood_style", "test_ood_regime")
ARTIFACT_ROOTS = {
    "runs": "artifacts/runs",
    "extractions": "artifacts/extractions",
    "predictions": "artifacts/predictions",
    "decisions": "artifacts/decisions",
    "summaries": "artifacts/summaries",
}
VOLATILITY_REGIMES = ("low", "medium", "high")
EVENT_TYPES = ("none", "festival", "weather", "competitor_launch", "supply_disruption")
CATEGORY_KEYS = ("cat_1", "cat_2", "cat_3", "cat_4")
SCHEMA_VERSION = "demandshift_inventory_v1"


def ensure_split(split: str) -> str:
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split: {split}")
    return split


def make_run_id(
    dataset_id: str,
    extractor_id: str,
    predictor_id: str,
    optimizer_id: str,
    split: str,
    seed: int,
) -> str:
    ensure_split(split)
    return f"{dataset_id}.{extractor_id}.{predictor_id}.{optimizer_id}.{split}.{seed}"


def artifact_path(kind: str, filename: str) -> Path:
    if kind not in ARTIFACT_ROOTS:
        raise KeyError(f"Unknown artifact kind: {kind}")
    return Path(ARTIFACT_ROOTS[kind]) / filename
