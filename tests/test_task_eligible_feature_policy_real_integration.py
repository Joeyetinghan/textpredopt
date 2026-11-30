"""Public fitted-path checks for the opt-in task-eligible feature policy.

These are small deterministic fixtures.  They exercise the real ``fit_arm``
and ``predict_arm`` implementations for both model families without providers,
network access, or benchmark data.
"""

from __future__ import annotations

import copy

import pytest

from textpredopt.harness.schemas import ExtractionRecord, Instance, TextDocument
from textpredopt.prediction.features import build_feature_table
from textpredopt.prediction import selection as selection_module
from textpredopt.prediction.selection import (
    fit_arm,
    predict_arm,
    select_from_splits,
)
from textpredopt.representations.interface import BaseExtractor
from textpredopt.prediction.task_eligible_feature_policy import (
    FEATURE_POLICY_ID,
    TaskEligibleFeaturePolicy,
    TaskFeatureState,
)


def _instance(
    task: str,
    split: str,
    index: int,
    *,
    unseen: bool = False,
) -> Instance:
    if task == "amazon_assortment":
        sku_id = f"{'new-item' if unseen else 'base-item'}@2024Q{2 if unseen else 1}"
        target = {
            "sku_id": sku_id,
            "realized_demand": float(index + 1),
            "oracle_quantiles": {"q10": 1.0, "q50": 2.0, "q90": 3.0},
        }
        context = {"task_type": task, "anchor_date": "2024-01-01"}
        sku = {"sku_id": sku_id, "price": 5.0, "category": "home"}
    elif task == "stocknet_portfolio":
        sku_id = "NEW" if unseen else "KNOWN"
        target = {
            "sku_id": sku_id,
            "realized_return": float(index + 1) / 100.0,
            "oracle_quantiles": {"q10": -0.01, "q50": 0.01, "q90": 0.03},
            "label_type": "next_day_excess_return",
        }
        context = {
            "task_type": task,
            "label_type": "next_day_excess_return",
            "anchor_date": "2024-01-01",
        }
        sku = {"sku_id": sku_id, "sector": "technology", "previous_weight": 0.1}
    elif task == "cyberpatch":
        sku_id = f"CVE-{index + 1:04d}"
        target = {
            "sku_id": sku_id,
            "realized_risk_event": int(index % 2),
            "oracle_quantiles": {"q10": 0.0, "q50": 0.0, "q90": 1.0},
        }
        context = {"task_type": task, "anchor_date": "2024-01-01"}
        sku = {
            "sku_id": sku_id,
            "cwe_id": "CWE-79",
            "cvss_attack_vector": "NETWORK",
            "epss": 0.4,
        }
    else:
        sku_id = f"{'unseen' if unseen else 'entity'}-{index}"
        target = {
            "sku_id": sku_id,
            "realized_risk_event": int(index % 2),
            "realized_demand": float(index + 1),
            "oracle_quantiles": {"q10": 1.0, "q50": 2.0, "q90": 3.0},
        }
        context = {"task_type": task, "horizon_days": 7.0, "anchor_date": "2024-01-01"}
        sku = {"sku_id": sku_id, "category": "home", "base_demand": 2.0}
        if task == "timemmd_energy":
            target.pop("realized_demand")
        elif task == "demandshift_inventory":
            target.pop("realized_risk_event")

    metadata = {"cash_rate_daily": 0.0} if task == "stocknet_portfolio" else {}
    return Instance(
        instance_id=f"{task}-{split}-{index}",
        split=split,
        text_docs=[TextDocument(doc_id=f"doc-{task}-{index}", text="fixture", doc_type="note")],
        structured_covariates={"context": context, "skus": [sku]},
        semantic_targets_optional=None,
        uncertainty_targets={"sku_targets": [target]},
        optimization_metadata=metadata,
    )


def _configs(task: str, kind: str) -> tuple[dict[str, object], dict[str, object]]:
    extractor = {
        "extractor": "structured_only",
        "extractor_id": f"structured_only_{task}",
        "schema_version": f"{task}_v1",
    }
    if kind == "binary":
        predictor: dict[str, object] = {
            "predictor": "numpy_binary_probability",
            "predictor_id": f"binary-{task}-policy-v2",
            "prediction_kind": "binary_probability",
            "model_family": "numpy_binary_probability_v1",
            "output_task": task,
            "output_policy": {
                "policy_id": "shared_target_domain_v1",
                "target_contract": "binary_event",
            },
            "learning_rate": 1.0,
            "max_iter": 100,
            "gradient_tolerance": 1e-6,
            "objective_tolerance": 1e-12,
            "max_line_search": 20,
            "max_memory": 10,
            "max_function_evaluations": 1000,
            "l2_penalty": 5e-4,
        }
    else:
        predictor = {
            "predictor": "quantile_linear_auto",
            "predictor_id": f"quantile-{task}-policy-v2",
            "output_task": task,
            "backend": "numpy",
            "quantiles": [0.1, 0.5, 0.9],
            "learning_rate": 0.05,
            "epochs": 4,
            "l2_penalty": 5e-4,
        }
        if task in {"demandshift_inventory", "amazon_assortment"}:
            predictor["output_policy"] = {
                "policy_id": "shared_target_domain_v1",
                "target_contract": "nonnegative_demand",
            }
        elif task == "stocknet_portfolio":
            predictor["output_policy"] = {
                "policy_id": "shared_target_domain_v1",
                "target_contract": "next_day_excess_return",
                "cash_rate_daily": 0.0,
            }
    predictor["feature_policy_id"] = FEATURE_POLICY_ID
    predictor["feature_policy_task"] = task
    return extractor, predictor


CASES = [
    pytest.param("timemmd_energy", "binary", False, id="timemmd-binary-train"),
    pytest.param("timemmd_energy", "binary", True, id="timemmd-binary-refit"),
    pytest.param("cyberpatch", "binary", False, id="cyber-binary-train"),
    pytest.param("cyberpatch", "binary", True, id="cyber-binary-refit"),
    pytest.param("demandshift_inventory", "quantile", False, id="demand-quantile-train"),
    pytest.param("demandshift_inventory", "quantile", True, id="demand-quantile-refit"),
    pytest.param("amazon_assortment", "quantile", False, id="amazon-quantile-train"),
    pytest.param("stocknet_portfolio", "quantile", True, id="stocknet-quantile-refit"),
]


@pytest.mark.parametrize("task,kind,refit_on_train_val", CASES)
def test_real_fit_predict_policy_v2_across_public_arms(
    task: str,
    kind: str,
    refit_on_train_val: bool,
) -> None:
    train = [_instance(task, "train", index) for index in range(4)]
    val = [_instance(task, "val", 20, unseen=True)]
    extractor, predictor = _configs(task, kind)
    fitted = fit_arm(
        train,
        extractor,
        predictor,
        {},
        seed=17,
        val_instances=val if refit_on_train_val else None,
        refit_on_train_val=refit_on_train_val,
    )

    assert fitted.feature_policy is not None
    assert fitted.feature_policy_state is not None
    assert fitted.feature_policy_identity is not None
    assert fitted.feature_policy_identity["feature_policy_id"] == FEATURE_POLICY_ID
    assert fitted.feature_policy_state.train_row_count == len(train)
    persisted = fitted.artifact.parameters["feature_policy_state"]
    assert TaskFeatureState.from_dict(persisted).state_digest == (
        fitted.feature_policy_state.state_digest
    )
    assert fitted.artifact.parameters["feature_policy_fit_split"] == "train"
    expected_model_fit_split = "train_val" if refit_on_train_val else "train"
    assert fitted.artifact.parameters["feature_policy_model_fit_split"] == expected_model_fit_split
    assert fitted.artifact.parameters["feature_policy_refit_on_train_val"] is refit_on_train_val
    for key in (
        "feature_policy_model_fit_row_id_hash",
        "feature_policy_model_fit_input_hash",
    ):
        assert len(fitted.artifact.parameters[key]) == 64
    assert fitted.feature_policy_identity["feature_train_row_id_hash"] == (
        fitted.feature_policy_state.train_row_hash
    )

    records, extractions = predict_arm(fitted, val, seed=17)
    assert len(records) == 1
    table, _ = build_feature_table(
        val,
        extractions,
        feature_policy=fitted.feature_policy,
        feature_state=fitted.feature_policy_state,
    )
    assert tuple(table.feature_names) == fitted.feature_policy_state.feature_names
    assert table.matrix.shape[1] == len(fitted.vectorizer.feature_names_)
    if task in {"demandshift_inventory", "timemmd_energy", "stocknet_portfolio"}:
        assert any("sku.sku_id=__UNKNOWN__" == name for name in table.feature_names)
        unknown_index = table.feature_names.index("sku.sku_id=__UNKNOWN__")
        assert table.matrix[0, unknown_index] == 1.0
    else:
        assert not any("sku.sku_id" in name for name in table.feature_names)
    if kind == "binary":
        assert records[0].prediction_kind == "binary_probability"
        assert records[0].quantiles is None
        assert 0.0 <= float(records[0].probability) <= 1.0
    else:
        assert records[0].prediction_kind == "quantile"
        assert records[0].quantiles is not None
        assert set(records[0].quantiles) == {"q10", "q50", "q90"}


def test_real_fit_arm_accepts_empty_structured_only_extraction_set(monkeypatch: pytest.MonkeyPatch) -> None:
    class EmptyStructuredExtractor(BaseExtractor):
        representation_kind = "structured_only"
        extractor_id = "structured_only_empty_fixture"
        schema_version = "fixture_v1"

        def extract(self, instance: Instance) -> ExtractionRecord:
            raise AssertionError("empty structured fixture should not call extract")

        def extract_all(self, instances: list[Instance]) -> list[ExtractionRecord]:
            del instances
            return []

    monkeypatch.setattr(
        selection_module,
        "build_extractor",
        lambda *args, **kwargs: EmptyStructuredExtractor(),
    )
    train = [_instance("timemmd_energy", "train", index) for index in range(3)]
    extractor, predictor = _configs("timemmd_energy", "binary")
    fitted = fit_arm(
        train,
        extractor,
        predictor,
        {},
        seed=17,
    )
    assert fitted.feature_policy is not None
    assert fitted.feature_policy_state is not None


def test_legacy_builder_remains_unchanged_without_opt_in() -> None:
    train = [_instance("demandshift_inventory", "train", index) for index in range(2)]
    extractor, predictor = _configs("demandshift_inventory", "quantile")
    legacy_predictor = copy.deepcopy(predictor)
    legacy_predictor.pop("feature_policy_id")
    legacy_predictor.pop("feature_policy_task")
    fitted = fit_arm(train, extractor, legacy_predictor, {}, seed=3)
    assert fitted.feature_policy is None
    assert fitted.feature_policy_state is None
    assert not any("__UNKNOWN__" in name for name in fitted.vectorizer.feature_names_)


def test_policy_state_rejects_registry_and_coordinate_tampering() -> None:
    train = [_instance("timemmd_energy", "train", index) for index in range(2)]
    extractor, predictor = _configs("timemmd_energy", "binary")
    fitted = fit_arm(train, extractor, predictor, {}, seed=2)
    payload = copy.deepcopy(fitted.feature_policy_state.to_dict())
    payload["registry_digest"] = "0" * 64
    with pytest.raises(ValueError, match="registry digest"):
        TaskFeatureState.from_dict(payload)
    payload = copy.deepcopy(fitted.feature_policy_state.to_dict())
    payload["feature_names"] = list(reversed(payload["feature_names"]))
    with pytest.raises(ValueError, match="sorted order"):
        TaskFeatureState.from_dict(payload)
    payload = copy.deepcopy(fitted.feature_policy_state.to_dict())
    payload["unexpected"] = True
    with pytest.raises(ValueError, match="keys must be exactly"):
        TaskFeatureState.from_dict(payload)


def test_real_binary_selection_serializes_policy_identity_per_candidate() -> None:
    train = [_instance("timemmd_energy", "train", index) for index in range(4)]
    val = [_instance("timemmd_energy", "val", 20, unseen=True)]
    for instance in [*train, *val]:
        sku_id = instance.structured_covariates["skus"][0]["sku_id"]
        instance.optimization_metadata["sku_params"] = [
            {
                "sku_id": sku_id,
                "patch_cost": 1.0,
                "wait_cost": 0.0,
                "loss_if_exploited": 4.0,
                "residual_loss_if_patched": 0.0,
            }
        ]
    extractor, predictor = _configs("timemmd_energy", "binary")
    result = select_from_splits(
        train_instances=train,
        val_instances=val,
        extractor_config=extractor,
        predictor_config=predictor,
        optimizer_config={"optimizer_id": "threshold_act_wait"},
        seed=19,
        selection_config={"criterion": "predictive"},
    )
    assert len(result.candidates) == 6
    assert all(candidate.feature_policy_identity for candidate in result.candidates)
    serialized = result.to_dict()
    assert serialized["feature_policy_identity"]["per_candidate"]
    assert serialized["feature_policy_config_identity"]["per_candidate"]
    for candidate in serialized["candidates"]:
        assert candidate["feature_policy_identity"]["feature_policy_id"] == FEATURE_POLICY_ID
        assert candidate["feature_policy_identity"]["source_config_identity"]


def _multi_sku_instance(*, duplicate: bool = False) -> Instance:
    sku_ids = ["series-a", "series-b"]
    if duplicate:
        sku_ids[1] = sku_ids[0]
    targets = [
        {
            "sku_id": sku_id,
            "realized_risk_event": index % 2,
            "oracle_quantiles": {"q10": 0.0, "q50": 0.0, "q90": 1.0},
        }
        for index, sku_id in enumerate(sku_ids)
    ]
    return Instance(
        instance_id="multi-sku-train",
        split="train",
        text_docs=[TextDocument(doc_id="doc-multi", text="fixture", doc_type="note")],
        structured_covariates={
            "context": {"task_type": "timemmd_energy"},
            "skus": [{"sku_id": sku_id, "price": float(index + 1)} for index, sku_id in enumerate(sku_ids)],
        },
        semantic_targets_optional=None,
        uncertainty_targets={"sku_targets": targets},
        optimization_metadata={},
    )


def _extraction(features: dict[str, object]) -> ExtractionRecord:
    return ExtractionRecord(
        instance_id="multi-sku-train",
        extractor_id="semantic_fixture",
        representation_kind="semantic_json",
        schema_version="fixture_v1",
        features=features,
        raw_output_optional=None,
        parse_ok=True,
        cache_key="semantic_fixture:multi-sku-train",
    )


def test_policy_aligns_complete_multisku_semantics_without_identifier_coordinates() -> None:
    instance = _multi_sku_instance()
    policy = TaskEligibleFeaturePolicy("timemmd_energy")
    state, table = policy.fit_transform(
        [instance],
        [_extraction({"per_item": {"series-a": {"effect": 1.0}, "series-b": {"effect": 2.0}}})],
    )
    del state
    effect_name = "extract::per_item.effect"
    assert [row[effect_name] for row in table.feature_dicts] == [1.0, 2.0]
    semantic_names = [name for name in table.feature_names if name.startswith("extract::")]
    assert semantic_names == [effect_name]


@pytest.mark.parametrize(
    "features",
    [
        {"per_item": {"series-a": {"effect": 1.0}}},
        {"per_item": [{"effect": 1.0}]},
        {"per_item": 3.0},
    ],
    ids=["missing-map-key", "short-sequence", "unaligned-scalar"],
)
def test_policy_rejects_incomplete_or_ambiguous_multisku_semantics(
    features: dict[str, object],
) -> None:
    instance = _multi_sku_instance()
    policy = TaskEligibleFeaturePolicy("timemmd_energy")
    with pytest.raises(ValueError, match="(exactly the SKU ids|length must equal|aligned mapping)"):
        policy.fit([instance], [_extraction(features)])


def test_policy_rejects_duplicate_multisku_routing_ids() -> None:
    instance = _multi_sku_instance(duplicate=True)
    policy = TaskEligibleFeaturePolicy("timemmd_energy")
    with pytest.raises(ValueError, match="duplicate routing sku_id"):
        policy.fit([instance])
