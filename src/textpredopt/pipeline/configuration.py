"""Shared task, model, and configuration names for build, run, and evaluate."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any, Literal

SelectionMode = Literal["validation_loss", "validation_regret"]
DEFAULT_SELECTION: SelectionMode = "validation_loss"
SELECTION_MODES = (DEFAULT_SELECTION, "validation_regret")
COUNT_FIELDS = ("usable_count", "fallback_count", "invalid_reply_count",
                "validation_invalid_reply_count", "neutral_feature_count")
PROVENANCE_FIELDS = ("selection_rule", "dataset_revision", "config_revision", "model_revision", "vector_revision")

SCHEMAS = {
    "demandshift": "inventory_planning",
    "timemmd": "fuel_purchase_timing",
    "amazon": "product_assortment",
    "cyberpatch": "patch_prioritization",
    "stocknet": "stock_portfolio",
}

MODELS = {
    "gemma_e2b": "google/gemma-4-E2B-it",
    "gemma_e4b": "google/gemma-4-E4B-it",
    "gemma_31b": "google/gemma-4-31B-it",
    "gpt6_luna": "gpt-6-luna",
}
MODEL_LABELS = {
    "gemma_e2b": "Gemma-E2B",
    "gemma_e4b": "Gemma-E4B",
    "gemma_31b": "Gemma-31B",
    "gpt6_luna": "GPT-6-Luna",
}
GEMMA_REVISIONS = {
    "gemma_e2b": "4adf15748de9e1a0097b6274cee9c15836c41c37",
    "gemma_e4b": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    "gemma_31b": "842da3794eaa0b77d5f08bae87a17459d91ff475",
}
FEATURE_METHODS = {
    "notext": "No-text", "tfidf": "TF-IDF",
    "granite": "Granite-Emb", "embgemma": "EmbeddingGemma",
}
EXTRACTION_MODES = {"pred": "prediction_only", "dec": "decision_aware"}
METHOD_SPLITS = {
    "pred": ("train", "val", "test_id"),
    "dec": ("train", "val", "test_id"),
    "direct": ("val", "test_id"),
}
DIRECT_PROMPT_VERSION = "evidence_neutral_v1+direct_fix_v1"
MODEL_CONTEXT_TOKENS = 8192
GEMMA_OUTPUT_TOKENS = 1024


def config(name: str) -> dict[str, Any]:
    """Load a fresh copy of a packaged pipeline configuration."""
    source = files(__package__).joinpath("configs", f"{name}.json")
    return json.loads(source.read_text(encoding="utf-8"))


def method_kind(task: str, method: str) -> str:
    """Resolve a method explicitly declared for this task."""
    kind = config(task)["methods"].get(method)
    if kind not in {"structured_only", "tfidf", "embedding", "extraction", "direct"}:
        raise ValueError(f"Unsupported task–method pair: {task}/{method}")
    return kind


def selection_criterion(mode: SelectionMode) -> Literal["predictive", "decision"]:
    """Translate the public selection name into the predictor's score field."""
    if mode == "validation_loss":
        return "predictive"
    if mode == "validation_regret":
        return "decision"
    raise ValueError(f"Unknown selection mode: {mode}")
