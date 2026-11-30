"""Tests for the v2 benchmark harness."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest

from textpredopt.benchmark.schemas import TextDocument
from textpredopt.data.synthetic_provider import SyntheticLatentProvider
from textpredopt.eval.decision_metrics import decision_skill_score, evaluate_decisions
from textpredopt.eval.extraction_metrics import evaluate_extractions
from textpredopt.experiments.run_multiseed import (
    kendall_tau,
    run_multiseed,
    two_level_bootstrap_ci,
)
from textpredopt.harness.multiseed_schema import MultiSeedReport
from textpredopt.experiments.run_hyperparameter_sensitivity import (
    write_hyperparameter_sensitivity,
)
from textpredopt.extraction.base import build_extractor
from textpredopt.extraction.regex_lexicon import RegexLexiconExtractor
from textpredopt.extraction.shuffled_text import (
    ShuffledTextExtractor,
    split_permutation_seed,
)
from textpredopt.optimization.oracle import (
    discretized_oracle_solution,
    negative_regret_fraction,
    saa_oracle_solution,
)
from textpredopt.optimization.scenario import sku_params
from textpredopt.prediction.features import build_feature_table
from textpredopt.prediction.quantile_models import (
    AutoQuantileRegressor,
    MLPQuantileRegressor,
    NumpyQuantileRegressor,
)


def _provider(size: int = 3) -> SyntheticLatentProvider:
    return SyntheticLatentProvider(
        dataset_id="v2",
        split_sizes={
            "train": size,
            "val": size,
            "test_id": size,
            "test_ood_style": size,
            "test_ood_regime": size,
        },
    )


def _expected_solution_profit(instance, solution) -> float:
    normal = NormalDist()
    z10 = normal.inv_cdf(0.10)
    z90 = normal.inv_cdf(0.90)
    params = sku_params(instance)
    targets = {
        str(target["sku_id"]): target for target in instance.uncertainty_targets["sku_targets"]
    }
    total = 0.0
    for sku_id, quantity in solution.orders.items():
        quantiles = targets[sku_id]["oracle_quantiles"]
        mu = math.log(float(quantiles["q50"]))
        sigma = (
            math.log(float(quantiles["q90"])) - math.log(float(quantiles["q10"]))
        ) / (z90 - z10)
        if quantity <= 0.0:
            expected_sold = 0.0
        elif sigma <= 1e-14:
            expected_sold = min(quantity, math.exp(mu))
        else:
            log_quantity = math.log(quantity)
            truncated_mean = math.exp(mu + 0.5 * sigma**2) * normal.cdf(
                (log_quantity - mu - sigma**2) / sigma
            )
            expected_sold = truncated_mean + quantity * (
                1.0 - normal.cdf((log_quantity - mu) / sigma)
            )
        sku = params[sku_id]
        total += (
            float(sku["sell_price"]) * expected_sold
            + float(sku["salvage_value"]) * (quantity - expected_sold)
            - float(sku["unit_cost"]) * quantity
        )
    return total


def test_saa_oracle_is_reproducible_better_in_expectation_and_stable() -> None:
    provider = _provider(1)
    expected_advantages = []
    scenario_stability = []
    for data_seed in range(8):
        instance = provider.build("test_id", seed=data_seed)[0]
        candidate = saa_oracle_solution(instance, n_scenarios=200, seed=99)
        repeated = saa_oracle_solution(instance, n_scenarios=200, seed=99)
        assert candidate.orders == repeated.orders
        higher_resolution = saa_oracle_solution(instance, n_scenarios=1000, seed=99)
        discretized = discretized_oracle_solution(instance, (0.25, 0.50, 0.25))
        candidate_profit = _expected_solution_profit(instance, candidate)
        expected_advantages.append(
            candidate_profit - _expected_solution_profit(instance, discretized)
        )
        scenario_stability.append(
            abs(candidate_profit - _expected_solution_profit(instance, higher_resolution))
        )
    assert min(expected_advantages) > 0.0
    assert float(np.mean(scenario_stability)) < 1.0
    with pytest.raises(ValueError, match="positive"):
        saa_oracle_solution(instance, n_scenarios=0, seed=1)


def test_negative_regret_fraction_validates_values() -> None:
    assert negative_regret_fraction([-1.0, 0.0, 2.0, -3.0]) == 0.5
    assert negative_regret_fraction([]) == 0.0
    with pytest.raises(ValueError, match="finite"):
        negative_regret_fraction([float("nan")])


def test_backend_is_explicit_and_unavailable_torch_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    import textpredopt.prediction.quantile_models as quantile_models

    monkeypatch.setattr(quantile_models, "torch", None)
    with pytest.raises(TypeError, match="backend"):
        AutoQuantileRegressor(
            quantiles=[0.1, 0.5, 0.9],
            learning_rate=0.1,
            epochs=1,
            l2_penalty=0.0,
        )
    with pytest.raises(RuntimeError, match="not installed"):
        AutoQuantileRegressor(
            backend="torch",
            quantiles=[0.1, 0.5, 0.9],
            learning_rate=0.1,
            epochs=1,
            l2_penalty=0.0,
        )


def test_log_target_round_trips_and_is_serialized() -> None:
    X = np.zeros((6, 2), dtype=float)
    y = np.full(6, np.exp(2.0), dtype=float)
    model = NumpyQuantileRegressor(
        quantiles=[0.5],
        learning_rate=0.1,
        epochs=5,
        l2_penalty=0.0,
        log_target=True,
    ).fit(X, y)
    assert np.allclose(model.predict(X), y[:, None])
    artifact = model.to_artifact("log_model", ["a", "b"])
    assert artifact.parameters["backend"] == "numpy"
    assert artifact.parameters["log_target"] is True


def test_numpy_mlp_is_deterministic() -> None:
    X = np.arange(12, dtype=float).reshape(6, 2)
    y = np.linspace(2.0, 7.0, 6)
    options = {
        "quantiles": [0.1, 0.5, 0.9],
        "learning_rate": 0.01,
        "epochs": 20,
        "l2_penalty": 0.0,
        "hidden_dim": 4,
        "activation": "tanh",
        "seed": 5,
    }
    first = MLPQuantileRegressor(**options).fit(X, y)
    second = MLPQuantileRegressor(**options).fit(X, y)
    assert np.allclose(first.predict(X), second.predict(X))
    assert first.to_artifact("mlp", ["a", "b"]).parameters["model_class"] == "mlp"


def test_interactions_bind_category_and_are_noop_without_semantic_effects() -> None:
    instances = _provider().build("train", seed=11)
    structured = build_extractor(
        {
            "extractor": "structured_only",
            "extractor_id": "structured_only",
            "schema_version": "demandshift_inventory_v1",
        }
    ).extract_all(instances)
    plain, _ = build_feature_table(instances, structured)
    interacted, _ = build_feature_table(instances, structured, interactions=True)
    assert plain.feature_names == interacted.feature_names
    assert np.array_equal(plain.matrix, interacted.matrix)

    oracle = build_extractor(
        {
            "extractor": "oracle",
            "extractor_id": "oracle",
            "schema_version": "demandshift_inventory_v1",
        }
    ).extract_all(instances)
    semantic, _ = build_feature_table(instances, oracle, interactions=True)
    assert "interact::eff_x_cat.cat_1" in semantic.feature_names
    assert "interact::eff_x_cat_x_base.cat_1" in semantic.feature_names
    first_row = semantic.feature_dicts[0]
    assert first_row["interact::eff_x_cat.cat_2"] == 0.0


def test_shuffled_text_is_deterministic_and_avoids_self_documents() -> None:
    instances = _provider(4).build("train", seed=3)
    wrapped = build_extractor(
        {
            "extractor": "tfidf",
            "extractor_id": "inner",
            "schema_version": "demandshift_inventory_v1",
            "max_features": 50,
            "ngram_range": [1, 1],
        }
    )
    extractor = ShuffledTextExtractor(
        extractor_id="shuffled",
        schema_version="demandshift_inventory_v1",
        wrapped_extractor=wrapped,
        seed=8,
    )
    extractor.fit(instances)
    shuffled = extractor._shuffle(instances)
    for original, reassigned in zip(instances, shuffled):
        assert [doc.doc_id for doc in original.text_docs] != [
            doc.doc_id for doc in reassigned.text_docs
        ]
    assert [record.to_dict() for record in extractor.extract_all(instances)] == [
        record.to_dict() for record in extractor.extract_all(instances)
    ]
    ood_instances = _provider(4).build("test_ood_style", seed=3)
    shuffled_ood = extractor._shuffle(ood_instances)
    ood_ids = {
        document.doc_id for instance in ood_instances for document in instance.text_docs
    }
    assert all(
        document.doc_id in ood_ids
        for instance in shuffled_ood
        for document in instance.text_docs
    )
    assert extractor.extract_all(ood_instances)
    with pytest.raises(RuntimeError, match="extract_all"):
        extractor.extract(ood_instances[0])
    with pytest.raises(ValueError, match="at least two"):
        extractor.extract_all(ood_instances[:1])


def test_regex_lexicon_recovers_known_phrase_bank_entries() -> None:
    instance = _provider(1).build("train", seed=12)[0]
    instance.text_docs = [
        TextDocument(
            doc_id="known",
            doc_type="retail_memo",
            text=(
                "Traffic accelerated materially. Momentum improved into the weekend. "
                "Channel dispersion widened and day-to-day moves were noisy. "
                "Festival traffic supported impulse-heavy baskets. "
                "Beverages tracked ahead of plan. "
                "Fill rates were patchy in a few lanes and replenishment was not fully settled."
            ),
        )
    ]
    record = RegexLexiconExtractor(
        extractor_id="regex", schema_version="demandshift_inventory_v1"
    ).extract(instance)
    assert record.features["global_state"] == {
        "demand_regime": 2,
        "trend_score": 1,
        "volatility_regime": "high",
        "event_type": "festival",
    }
    assert record.features["group_or_item_effects"]["cat_1"] == 0.25
    assert record.features["risk_signals"]["supply_risk"] == 0.50


def test_undefined_extraction_metrics_and_decision_skill_are_explicit() -> None:
    instances = _provider().build("train", seed=4)
    records = build_extractor(
        {
            "extractor": "structured_only",
            "extractor_id": "structured_only",
            "schema_version": "demandshift_inventory_v1",
        }
    ).extract_all(instances)
    metrics = evaluate_extractions(instances, records)
    assert metrics["field_mae"] is None
    assert metrics["field_accuracy"] is None
    assert metrics["numeric_correlation"] is None
    oracle_records = build_extractor(
        {
            "extractor": "oracle",
            "extractor_id": "oracle",
            "schema_version": "demandshift_inventory_v1",
        }
    ).extract_all(instances)
    oracle_metrics = evaluate_extractions(instances, oracle_records)
    assert oracle_metrics["field_mae"] == 0.0
    assert oracle_metrics["field_accuracy"] == 1.0
    assert oracle_metrics["numeric_correlation"] == pytest.approx(1.0)
    assert decision_skill_score(2.0, 4.0) == 0.5
    assert decision_skill_score(2.0, 0.0) is None
    assert evaluate_decisions([])["negative_regret_fraction"] == 0.0


def test_bootstrap_kendall_and_multiseed_report(tmp_path: Path) -> None:
    assert kendall_tau([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) == -1.0
    assert kendall_tau([1.0], [2.0]) is None
    ci = two_level_bootstrap_ci(
        [[1.0, 2.0], [2.0, 3.0]],
        [[2.0, 3.0], [3.0, 4.0]],
        n_bootstrap=50,
        seed=4,
    )
    assert ci == (-1.0, -1.0)

    configs = tmp_path / "configs"
    configs.mkdir()
    dataset = {
        "provider": "synthetic_latent",
        "dataset_id": "multi",
        "split_sizes": {
            "train": 4,
            "val": 1,
            "test_id": 2,
            "test_ood_style": 1,
            "test_ood_regime": 1,
        },
        "season_week": 12,
        "region": "metro",
        "num_skus_per_category": 1,
    }
    predictor = {
        "predictor_id": "q",
        "backend": "numpy",
        "log_target": True,
        "interactions": True,
        "quantiles": [0.1, 0.5, 0.9],
        "learning_rate": 0.05,
        "epochs": 10,
        "l2_penalty": 0.0,
    }
    optimizer = {
        "optimizer": "newsvendor_saa",
        "optimizer_id": "newsvendor_saa",
        "scenario_probabilities": [0.25, 0.5, 0.25],
        "oracle_n_scenarios": 20,
    }
    structured = {
        "extractor": "structured_only",
        "extractor_id": "structured_only",
        "schema_version": "demandshift_inventory_v1",
    }
    regex = {
        "extractor": "regex_lexicon",
        "extractor_id": "regex_lexicon",
        "schema_version": "demandshift_inventory_v1",
    }
    for name, payload in (
        ("dataset.yaml", dataset),
        ("predictor.yaml", predictor),
        ("optimizer.yaml", optimizer),
        ("structured_only.yaml", structured),
        ("regex_lexicon.yaml", regex),
    ):
        (configs / name).write_text(json.dumps(payload))
    experiment = {
        "name": "multi",
        "dataset": "configs/dataset.yaml",
        "extractors": [
            "configs/structured_only.yaml",
            "configs/regex_lexicon.yaml",
        ],
        "extractor": "configs/structured_only.yaml",
        "predictor": "configs/predictor.yaml",
        "optimizer": "configs/optimizer.yaml",
        "artifact_dir": str(tmp_path / "runs"),
        "evaluation_splits": ["test_id"],
        "seed": 0,
    }
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(json.dumps(experiment))
    json_path, markdown_path = run_multiseed(
        experiment_path,
        seeds=1,
        bootstrap_samples=10,
        output_dir=tmp_path / "report",
    )
    report = json.loads(json_path.read_text())
    assert report["schema_version"] == "textpredopt_multiseed_v2"
    assert set(report["results"]) == {"structured_only", "regex_lexicon"}
    provenance = report["arm_provenance"]
    assert set(provenance) == {"structured_only", "regex_lexicon"}
    assert provenance["regex_lexicon"]["identity"]["extractor"] == "regex_lexicon"
    assert provenance["regex_lexicon"]["wrapped_extractor"] is None
    assert provenance["regex_lexicon"]["seeds"] == [0]
    regex_split = provenance["regex_lexicon"]["splits"]["test_id"]
    assert regex_split["instance_counts"] == [2]
    assert (
        regex_split["instance_id_digest"]
        == provenance["structured_only"]["splits"]["test_id"]["instance_id_digest"]
    )
    assert "negative_regret_fraction" in report["results"]["regex_lexicon"]["test_id"]
    prediction = report["results"]["regex_lexicon"]["test_id"]["prediction"]
    assert prediction["metric"] == "mean_pinball_loss"
    assert prediction["selection_criterion"] == report["selection"]["regex_lexicon"][
        "primary_criterion"
    ]
    assert len(prediction["per_instance_loss"]) == 1
    assert len(prediction["per_instance_loss"][0]) == 2
    assert prediction["paired_bootstrap_95_ci"] is not None
    assert set(report["selection"]["structured_only"]["mode_by_criterion"]) == {
        "predictive",
        "decision",
    }
    assert "selection_criteria" in report["results"]["regex_lexicon"]["test_id"]
    assert "test_regret_spread" in report["results"]["regex_lexicon"]["test_id"][
        "grid_sensitivity"
    ]
    sensitivity_json, sensitivity_markdown = write_hyperparameter_sensitivity(
        json_path, output_dir=tmp_path / "sensitivity"
    )
    assert sensitivity_json.exists()
    assert "remain at that seed's selected values" in sensitivity_markdown.read_text()
    assert "Kendall tau" in markdown_path.read_text()
    assert "mean pinball" in markdown_path.read_text()


def test_bootstrap_uses_equal_weight_decision_events_when_keys_are_present() -> None:
    row_level = two_level_bootstrap_ci(
        [[0.0, 0.0, 10.0, 10.0]],
        [[0.0, 0.0, 0.0, 0.0]],
        n_bootstrap=50,
        seed=4,
    )
    event_level = two_level_bootstrap_ci(
        [[0.0, 0.0, 10.0, 10.0]],
        [[0.0, 0.0, 0.0, 0.0]],
        event_keys=[["left", "left", "right", "right"]],
        n_bootstrap=50,
        seed=4,
    )
    collapsed = two_level_bootstrap_ci(
        [[0.0, 10.0]],
        [[0.0, 0.0]],
        n_bootstrap=50,
        seed=4,
    )

    assert event_level == collapsed
    assert event_level != row_level


def test_multiseed_schema_rejects_unversioned_report() -> None:
    """Prevent a pre-schema artifact from becoming an implicit contract again."""

    with pytest.raises(ValueError, match="schema is outdated"):
        MultiSeedReport.from_dict({})


def test_multiseed_records_what_a_shuffled_arm_wraps(tmp_path: Path) -> None:
    """A shuffled arm must carry the extractor, seed, and split behind it.

    Without this the report names a ``shuffled_*`` arm but records nothing that
    ties it to the arm it is the control for.
    """

    configs = tmp_path / "configs"
    configs.mkdir()
    payloads: dict[str, dict[str, object]] = {
        "dataset.yaml": {
            "provider": "synthetic_latent",
            "dataset_id": "shuffle_provenance",
            "split_sizes": {
                "train": 4,
                "val": 2,
                "test_id": 2,
                "test_ood_style": 2,
                "test_ood_regime": 2,
            },
            "season_week": 12,
            "region": "metro",
            "num_skus_per_category": 1,
        },
        "predictor.yaml": {
            "predictor_id": "q",
            "backend": "numpy",
            "log_target": True,
            "interactions": True,
            "quantiles": [0.1, 0.5, 0.9],
            "learning_rate": 0.05,
            "epochs": 10,
            "l2_penalty": 0.0,
        },
        "optimizer.yaml": {
            "optimizer": "newsvendor_saa",
            "optimizer_id": "newsvendor_saa",
            "scenario_probabilities": [0.25, 0.5, 0.25],
            "oracle_n_scenarios": 20,
        },
        "regex_lexicon.yaml": {
            "extractor": "regex_lexicon",
            "extractor_id": "regex_lexicon",
            "schema_version": "demandshift_inventory_v1",
        },
        "shuffled_regex_lexicon.yaml": {
            "extractor": "shuffled_text",
            "extractor_id": "shuffled_regex_lexicon",
            "schema_version": "demandshift_inventory_v1",
            "seed": 0,
            "wrapped_extractor": {
                "extractor": "regex_lexicon",
                "extractor_id": "regex_lexicon_unshuffled_internal",
                "schema_version": "demandshift_inventory_v1",
            },
        },
    }
    for name, payload in payloads.items():
        (configs / name).write_text(json.dumps(payload))
    experiment_path = tmp_path / "experiment.yaml"
    experiment_path.write_text(
        json.dumps(
            {
                "name": "shuffle_provenance",
                "dataset": "configs/dataset.yaml",
                "extractor": "configs/regex_lexicon.yaml",
                "extractors": [
                    "configs/regex_lexicon.yaml",
                    "configs/shuffled_regex_lexicon.yaml",
                ],
                "predictor": "configs/predictor.yaml",
                "optimizer": "configs/optimizer.yaml",
                "artifact_dir": str(tmp_path / "runs"),
                "evaluation_splits": ["test_id"],
                "seed": 0,
            }
        )
    )

    json_path, _ = run_multiseed(
        experiment_path,
        seeds=1,
        reference_extractor="regex_lexicon",
        bootstrap_samples=10,
        output_dir=tmp_path / "report",
    )

    provenance = json.loads(json_path.read_text())["arm_provenance"]
    shuffled = provenance["shuffled_regex_lexicon"]
    assert shuffled["extractor"] == "shuffled_text"
    assert shuffled["shuffle_seed"] == 0
    assert (
        shuffled["wrapped_extractor"]["identity"]
        == provenance["regex_lexicon"]["identity"]
    )
    assert shuffled["wrapped_extractor"]["extractor_id"] != "regex_lexicon"
    split_record = shuffled["splits"]["test_id"]
    assert split_record["shuffled_within_split"] == "test_id"
    assert split_record["split_permutation_seed"] == split_permutation_seed(0, "test_id")
    assert (
        split_record["instance_id_digest"]
        == provenance["regex_lexicon"]["splits"]["test_id"]["instance_id_digest"]
    )
