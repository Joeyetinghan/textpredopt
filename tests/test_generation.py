"""Tests for synthetic instance and document generation."""

from __future__ import annotations

from dataclasses import replace
from math import exp, log, sqrt
from statistics import NormalDist

import numpy as np
import pytest

from textpredopt.data.synthetic_provider import SyntheticLatentProvider
from textpredopt.generation.text_v2 import content_ngrams, surface_realizations
from textpredopt.generation.world import OOD_REGIME_COMBOS
from textpredopt.generation.world import (
    generate_structured_covariates,
    generate_targets_and_metadata,
    sample_latent_state_with_config,
)
from textpredopt.representations.regex_lexicon import RegexLexiconExtractor


def _split_sizes(size: int = 1) -> dict[str, int]:
    return {
        "train": size,
        "val": size,
        "test_id": size,
        "test_ood_style": size,
        "test_ood_regime": size,
    }


def _implied_mean_std(target: dict[str, object]) -> tuple[float, float]:
    quantiles = target["oracle_quantiles"]
    q10 = float(quantiles["q10"])
    q50 = float(quantiles["q50"])
    q90 = float(quantiles["q90"])
    z90 = NormalDist().inv_cdf(0.90)
    z10 = NormalDist().inv_cdf(0.10)
    mu = log(q50)
    sigma = (log(q90) - log(q10)) / (z90 - z10)
    mean = exp(mu + 0.5 * sigma * sigma)
    variance = (exp(sigma * sigma) - 1.0) * exp(2.0 * mu + sigma * sigma)
    return mean, sqrt(variance)


def test_generation_version_defaults_to_byte_compatible_v1() -> None:
    implicit = SyntheticLatentProvider(dataset_id="same", split_sizes=_split_sizes())
    explicit = SyntheticLatentProvider(
        dataset_id="same", split_sizes=_split_sizes(), generation_version="v1"
    )
    assert implicit.build("train", seed=31) == explicit.build("train", seed=31)


def test_v2_spread_is_decoupled_from_level_and_quantiles_remain_exact() -> None:
    latent = sample_latent_state_with_config(
        "train",
        np.random.default_rng(41),
        text_reliability_range=(0.8, 0.8),
        generation_version="v2",
    )
    structured = generate_structured_covariates(
        latent, np.random.default_rng(42), 12, "metro", 1
    )
    low_targets, _ = generate_targets_and_metadata(
        replace(latent, demand_regime=-2),
        structured,
        np.random.default_rng(43),
        generation_version="v2",
    )
    high_targets, _ = generate_targets_and_metadata(
        replace(latent, demand_regime=2),
        structured,
        np.random.default_rng(43),
        generation_version="v2",
    )
    low_mean, low_std = _implied_mean_std(low_targets["sku_targets"][0])
    high_mean, high_std = _implied_mean_std(high_targets["sku_targets"][0])
    assert high_mean > low_mean
    assert high_std == pytest.approx(low_std, rel=1e-12, abs=1e-12)
    for target in low_targets["sku_targets"] + high_targets["sku_targets"]:
        quantiles = target["oracle_quantiles"]
        assert log(float(quantiles["q50"])) == pytest.approx(
            0.5
            * (log(float(quantiles["q10"])) + log(float(quantiles["q90"]))),
            abs=1e-12,
        )


def test_v2_role_documents_and_error_bookkeeping() -> None:
    complete = SyntheticLatentProvider(
        dataset_id="roles",
        split_sizes=_split_sizes(),
        generation_version="v2",
        text_reliability_range=(1.0, 1.0),
        p_drop=0.0,
        p_contradict=1.0,
    ).build("train", seed=47)[0]
    assert {document.doc_type for document in complete.text_docs} == {
        "level",
        "risk",
    }
    by_role = {document.doc_type: document for document in complete.text_docs}
    assert by_role["level"].metadata["mentioned_categories"]
    assert by_role["risk"].metadata["mentioned_categories"] == []
    assert sum(
        int(document.metadata["contradicted_claims"])
        for document in complete.text_docs
    ) == 2
    assert sum(
        int(document.metadata["corrupted_claims"])
        for document in complete.text_docs
    ) >= 2

    dropped = SyntheticLatentProvider(
        dataset_id="roles",
        split_sizes=_split_sizes(),
        generation_version="v2",
        text_reliability_range=(1.0, 1.0),
        p_drop=1.0,
        p_contradict=0.0,
    ).build("train", seed=47)[0]
    assert len(dropped.text_docs) == 1
    assert dropped.text_docs[0].metadata["dropped_roles"]
    assert int(dropped.text_docs[0].metadata["omitted_claims"]) > 0
    assert float(dropped.text_docs[0].metadata["claim_error_rate"]) > 0.0


def test_v2_surface_defeats_v1_regex_lexicon() -> None:
    instance = SyntheticLatentProvider(
        dataset_id="surface",
        split_sizes=_split_sizes(),
        generation_version="v2",
        p_drop=0.0,
        p_contradict=0.0,
    ).build("train", seed=53)[0]
    extraction = RegexLexiconExtractor(
        extractor_id="regex", schema_version="demandshift_inventory_v1"
    ).extract(instance)
    assert extraction.raw_output_optional == {"matched_global_phrases": 0}
    assert len(surface_realizations("id_style")) >= 100
    assert any(
        "not the strongest week" in phrase.lower()
        for phrase in surface_realizations("id_style")
    )


def test_v2_ood_surface_bank_has_no_shared_content_ngrams() -> None:
    for n in (1, 2, 3, 4):
        assert not (
            content_ngrams("id_style", n) & content_ngrams("ood_style", n)
        )


def test_ood_regime_split_uses_held_out_combos() -> None:
    provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 8, "val": 2, "test_id": 2, "test_ood_style": 2, "test_ood_regime": 8},
    )
    train = provider.build("train", seed=5)
    ood = provider.build("test_ood_regime", seed=5)
    train_combos = {
        (
            item.semantic_targets_optional["global_state"]["demand_regime"],
            item.semantic_targets_optional["global_state"]["event_type"],
        )
        for item in train
    }
    ood_combos = {
        (
            item.semantic_targets_optional["global_state"]["demand_regime"],
            item.semantic_targets_optional["global_state"]["event_type"],
        )
        for item in ood
    }
    assert not (train_combos & OOD_REGIME_COMBOS)
    assert ood_combos <= OOD_REGIME_COMBOS


def test_ood_style_split_changes_document_style_tag() -> None:
    provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 1, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
    )
    style_instance = provider.build("test_ood_style", seed=9)[0]
    id_instance = provider.build("test_id", seed=9)[0]
    style_doc = style_instance.text_docs[0]
    id_doc = id_instance.text_docs[0]
    assert len(style_instance.text_docs) >= 2
    assert len(id_instance.text_docs) >= 2
    assert style_doc.metadata["style_key"] == "ood_style"
    assert id_doc.metadata["style_key"] == "id_style"
    assert "source_type" in style_doc.metadata
    assert all("cat_" not in doc.text for doc in style_instance.text_docs)
    assert all("cat_" not in doc.text for doc in id_instance.text_docs)


def test_reliability_range_controls_semantic_confidence() -> None:
    low_provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 4, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
        text_reliability_range=(0.45, 0.55),
    )
    high_provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 4, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
        text_reliability_range=(0.90, 0.95),
    )
    low_confidence = [item.semantic_targets_optional["confidence"] for item in low_provider.build("train", seed=11)]
    high_confidence = [item.semantic_targets_optional["confidence"] for item in high_provider.build("train", seed=11)]
    assert max(low_confidence) <= 0.55
    assert min(high_confidence) >= 0.90
    assert sum(high_confidence) > sum(low_confidence)


def test_reliability_changes_claim_corruption_not_document_plan() -> None:
    low_provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 6, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
        text_reliability_range=(0.45, 0.50),
    )
    high_provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 6, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
        text_reliability_range=(0.92, 0.96),
    )
    low_instances = low_provider.build("train", seed=19)
    high_instances = high_provider.build("train", seed=19)
    for low_instance, high_instance in zip(low_instances, high_instances):
        assert len(low_instance.text_docs) == len(high_instance.text_docs)
        assert [doc.doc_type for doc in low_instance.text_docs] == [doc.doc_type for doc in high_instance.text_docs]
        assert [doc.metadata["mentioned_categories"] for doc in low_instance.text_docs] == [
            doc.metadata["mentioned_categories"] for doc in high_instance.text_docs
        ]

    low_claim_total = sum(float(doc.metadata["claim_total"]) for item in low_instances for doc in item.text_docs)
    high_claim_total = sum(float(doc.metadata["claim_total"]) for item in high_instances for doc in item.text_docs)
    low_corrupted = sum(float(doc.metadata["corrupted_claims"]) for item in low_instances for doc in item.text_docs)
    high_corrupted = sum(float(doc.metadata["corrupted_claims"]) for item in high_instances for doc in item.text_docs)
    assert low_claim_total == high_claim_total
    assert low_corrupted > high_corrupted


def test_capacity_multiplier_changes_capacity_not_demand_targets() -> None:
    tight_provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 2, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
        capacity_multiplier=0.45,
    )
    loose_provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 2, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
        capacity_multiplier=0.75,
    )
    tight = tight_provider.build("train", seed=13)[0]
    loose = loose_provider.build("train", seed=13)[0]
    assert tight.uncertainty_targets == loose.uncertainty_targets
    assert tight.optimization_metadata["capacity"] < loose.optimization_metadata["capacity"]
