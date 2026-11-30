"""Tests for the live NVD/KEV CyberActWait provider."""

from __future__ import annotations

from datetime import date, timedelta

from textpredopt.benchmark.schemas import Instance
from textpredopt.data.cyber_preprocess import parse_date
from textpredopt.data.cyber_provider import CyberActWaitProvider


def _provider(**overrides) -> CyberActWaitProvider:
    params = {
        "dataset_id": "cyber_provider_fixture",
        "nvd_path": "tests/fixtures/cyber/nvd_tiny.json",
        "kev_path": "tests/fixtures/cyber/kev_tiny.json",
        "epss_path": "tests/fixtures/cyber/epss_tiny.csv",
        "split_sizes": {
            "train": 12,
            "val": 3,
            "test_id": 3,
            "test_ood_style": 3,
            "test_ood_regime": 3,
        },
        "label_observation_date": "2021-12-31",
    }
    params.update(overrides)
    return CyberActWaitProvider(**params)


def test_cyber_provider_emits_instance_contract() -> None:
    records = _provider().build("train", seed=7)
    assert len(records) == 12
    for instance in records:
        assert isinstance(instance, Instance)
        assert instance.semantic_targets_optional is None
        assert len(instance.text_docs) == 1
        assert len(instance.structured_covariates["skus"]) == 1
        assert len(instance.uncertainty_targets["sku_targets"]) == 1
        assert len(instance.optimization_metadata["sku_params"]) == 1
        sku_id = instance.structured_covariates["skus"][0]["sku_id"]
        target = instance.uncertainty_targets["sku_targets"][0]
        params = instance.optimization_metadata["sku_params"][0]
        assert sku_id == target["sku_id"] == params["sku_id"]
        assert target["realized_demand"] in {0.0, 1.0}
        assert set(target["oracle_quantiles"].values()) == {target["realized_demand"]}
        assert params["patch_cost"] > 0.0
        assert params["loss_if_exploited"] > 0.0
        assert params["residual_loss_if_patched"] >= 0.0
        assert instance.optimization_metadata["text_provenance"] == "snapshot_approximation"
        assert instance.text_docs[0].metadata["text_provenance"] == "snapshot_approximation"
        assert "num_references" not in instance.structured_covariates["skus"][0]
        assert (
            "has_public_exploit_ref_at_anchor"
            not in instance.structured_covariates["skus"][0]
        )


def test_cyber_provider_no_temporal_leakage() -> None:
    provider = _provider()
    for split, instances in provider.build_all(seed=7).items():
        for instance in instances:
            context = instance.structured_covariates["context"]
            sku = instance.structured_covariates["skus"][0]
            target = instance.uncertainty_targets["sku_targets"][0]
            anchor = parse_date(context["anchor_date"])
            assert parse_date(instance.text_docs[0].metadata["published_date"]) <= anchor
            epss_date = parse_date(sku["epss_feature_date"])
            if epss_date is not None:
                assert epss_date <= anchor
            assert target["target_start"] == context["anchor_date"]
            assert parse_date(target["target_end"]) == anchor + timedelta(days=180)
            assert parse_date(target["target_end"]) <= date(2021, 12, 31)
            if target["kev_date"] is not None:
                assert parse_date(target["kev_date"]) > anchor
        if split == "test_ood_style":
            assert instances[0].structured_covariates["context"]["ood_style_fallback"] is True
        if split == "test_ood_regime":
            assert instances[0].structured_covariates["context"]["ood_regime_fallback"] is True


def test_cyber_provider_excludes_censored_negatives() -> None:
    provider = _provider(label_observation_date="2021-03-01")
    records = provider.build("train", seed=7)
    assert records == []


def test_cyber_provider_disables_cvss_in_features_and_costs() -> None:
    instance = _provider(
        include_cvss=False,
        base_loss=80.0,
        base_patch_cost=12.0,
        residual_loss_fraction=0.10,
    ).build("train", seed=7)[0]

    sku = instance.structured_covariates["skus"][0]
    costs = instance.optimization_metadata["sku_params"][0]
    assert sku["cvss_base_score"] == 0.0
    assert sku["missing_cvss"] is True
    assert costs["loss_if_exploited"] == 80.0
    assert costs["patch_cost"] == 12.0
    assert costs["residual_loss_if_patched"] == 8.0
