"""Focused offline checks for optimizer context in semantic extractors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.representations.base import build_extractor
from textpredopt.representations.cache import CacheStore, extraction_cache_key
from textpredopt.representations.cli_json import CliJsonExtractor
from textpredopt.representations.decision_context import optimization_context
from textpredopt.representations.prompt_core import task_json_schema


def test_pinned_cyberpatch_context_still_says_budget_knapsack() -> None:
    assert optimization_context("cyberpatch")["optimization_form"] == "budget_knapsack"


TASKS: tuple[tuple[str, str, str], ...] = (
    ("demandshift_inventory", "llm_json", "demandshift_inventory_v1"),
    ("timemmd_energy", "timemmd_llm_json", "timemmd_energy_v1"),
    ("amazon_assortment", "amazon_llm_json", "amazon_reviews_v1"),
    ("cyberpatch", "cyber_llm_json", "cyberactwait_v1"),
    ("stocknet_portfolio", "stocknet_llm_json", "stocknet_portfolio_continuous_v1"),
)

OPTIMIZER_INPUTS: dict[str, dict[str, int | float]] = {
    "demandshift_inventory": {"capacity": 17.0},
    "timemmd_energy": {"threshold_override": 0.75},
    "amazon_assortment": {
        "cardinality": 2,
        "margin_rate": 0.4,
        "demand_scale": 1.3,
    },
    "cyberpatch": {"budget_fraction": 0.2},
    "stocknet_portfolio": {
        "risk_aversion": 3.0,
        "position_limit": 0.9,
        "turnover_cost": 0.02,
    },
}


def _instance(task: str) -> Instance:
    metadata: dict[str, Any] = {
        "capacity": 10.0,
        "threshold_override": 0.5,
        "assets": ["asset-0", "asset-1"],
        "group_size": 2,
        "cardinality": 1,
        "margin_rate": 0.3,
        "demand_scale": 1.0,
        "budget_fraction": 0.1,
        "risk_aversion": 2.0,
        "position_limit": 0.8,
        "turnover_cost": 0.01,
        "solver_name": "legacy-solver",
        "label_metadata": {"target": 123456.0},
        "oracle_solution": {"asset-0": 123456.0},
        "target_value": 123456.0,
    }
    return Instance(
        instance_id=f"optimizer-context::{task}",
        split="test_id",
        text_docs=[
            TextDocument(
                doc_id="doc-0",
                doc_type="fixture",
                text="A short anchor document with a qualitative signal.",
                metadata={"source": "fixture"},
            )
        ],
        structured_covariates={},
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata=metadata,
    )


def _hosted_config(task: str, extractor_type: str, schema_version: str) -> dict[str, Any]:
    return {
        "extractor": extractor_type,
        "extractor_id": f"optimizer-context::{task}",
        "schema_version": schema_version,
        "provider": "ollama",
        "model": "offline-fixture",
        "temperature": 0.0,
        "prompt_version": "v1",
    }


def _extractor(
    task: str,
    extractor_type: str,
    schema_version: str,
    mode: str,
    optimizer_config: dict[str, Any],
    tmp_path: Path,
) -> Any:
    cache = CacheStore(tmp_path / f"cache-{task}-{mode}", mode="readwrite")
    return build_extractor(
        _hosted_config(task, extractor_type, schema_version) | {"prompt_mode": mode},
        cache_store=cache,
        optimizer_config=optimizer_config,
    )


def _cli_extractor(
    task: str,
    schema_version: str,
    mode: str,
    optimizer_config: dict[str, Any],
    tmp_path: Path,
) -> CliJsonExtractor:
    return CliJsonExtractor(
        extractor_id=f"optimizer-context::{task}::{mode}",
        schema_version=schema_version,
        provider="claude",
        model="offline-fixture",
        prompt_version="v1",
        prompt_mode=mode,
        json_schema=task_json_schema(task),
        cache_store=CacheStore(tmp_path / f"cache-cli-{task}-{mode}", mode="readwrite"),
        task=task,
        runner=lambda *_args, **_kwargs: None,
        optimizer_config=optimizer_config,
    )


def _prompt_and_identity(extractor: Any, instance: Instance) -> tuple[str, dict[str, Any]]:
    if isinstance(extractor, CliJsonExtractor):
        prompt = extractor.prompt_for(instance)
        return prompt, extractor._request_identity(instance, prompt)
    prompt = extractor._prompt(instance)
    return prompt, extractor.cache_identity(instance)


@pytest.mark.parametrize("task,extractor_type,schema_version", TASKS, ids=lambda row: row[0])
def test_each_hosted_mode_threads_optimizer_inputs_into_prompt_and_cache(
    task: str,
    extractor_type: str,
    schema_version: str,
    tmp_path: Path,
) -> None:
    instance = _instance(task)
    base_config = dict(OPTIMIZER_INPUTS[task])
    changed_config = dict(base_config)
    changed_config[next(iter(changed_config))] = 91.0

    baseline = _extractor(
        task, extractor_type, schema_version, "prediction_only", base_config, tmp_path
    )
    changed = _extractor(
        task, extractor_type, schema_version, "prediction_only", changed_config, tmp_path
    )
    baseline_prompt, baseline_identity = _prompt_and_identity(baseline, instance)
    changed_prompt, changed_identity = _prompt_and_identity(changed, instance)

    assert baseline_prompt != changed_prompt
    assert baseline_identity["optimization_context_hash"] != changed_identity[
        "optimization_context_hash"
    ]
    assert baseline_identity["prompt_template_sha256"] != changed_identity[
        "prompt_template_sha256"
    ]
    assert extraction_cache_key(baseline_identity) != extraction_cache_key(changed_identity)


@pytest.mark.parametrize("task,extractor_type,schema_version", TASKS, ids=lambda row: row[0])
def test_cli_threads_optimizer_inputs_into_prompt_and_cache(
    task: str,
    extractor_type: str,
    schema_version: str,
    tmp_path: Path,
) -> None:
    del extractor_type
    instance = _instance(task)
    base_config = dict(OPTIMIZER_INPUTS[task])
    changed_config = dict(base_config)
    changed_config[next(iter(changed_config))] = 91.0

    baseline = _cli_extractor(task, schema_version, "prediction_only", base_config, tmp_path)
    changed = _cli_extractor(task, schema_version, "prediction_only", changed_config, tmp_path)
    baseline_prompt, baseline_identity = _prompt_and_identity(baseline, instance)
    changed_prompt, changed_identity = _prompt_and_identity(changed, instance)

    assert baseline_prompt != changed_prompt
    assert baseline_identity["optimization_context_hash"] != changed_identity[
        "optimization_context_hash"
    ]
    assert baseline_identity["prompt_template_sha256"] != changed_identity[
        "prompt_template_sha256"
    ]
    assert extraction_cache_key(baseline_identity) != extraction_cache_key(changed_identity)


@pytest.mark.parametrize("task,extractor_type,schema_version", TASKS, ids=lambda row: row[0])
def test_optimizer_context_is_mode_paired_and_forbidden_fields_are_excluded(
    task: str,
    extractor_type: str,
    schema_version: str,
    tmp_path: Path,
) -> None:
    instance = _instance(task)
    optimizer_config = dict(OPTIMIZER_INPUTS[task])
    forbidden_config = {
        **optimizer_config,
        "solver_name": "different-solver",
        "label_metadata": {"target": -987654.0},
        "scenario_seed": 991,
    }
    context = optimization_context(task, instance, optimizer_config)
    anchor_json = json.dumps(
        context["anchor_inputs"], sort_keys=True, separators=(",", ":")
    )
    for backend in ("hosted", "cli"):
        if backend == "cli":
            prediction = _cli_extractor(
                task, schema_version, "prediction_only", optimizer_config, tmp_path
            )
            decision = _cli_extractor(
                task, schema_version, "decision_aware", optimizer_config, tmp_path
            )
            forbidden = _cli_extractor(
                task, schema_version, "prediction_only", forbidden_config, tmp_path
            )
        else:
            prediction = _extractor(
                task,
                extractor_type,
                schema_version,
                "prediction_only",
                optimizer_config,
                tmp_path,
            )
            decision = _extractor(
                task,
                extractor_type,
                schema_version,
                "decision_aware",
                optimizer_config,
                tmp_path,
            )
            forbidden = _extractor(
                task,
                extractor_type,
                schema_version,
                "prediction_only",
                forbidden_config,
                tmp_path,
            )

        prediction_prompt, prediction_identity = _prompt_and_identity(prediction, instance)
        decision_prompt, decision_identity = _prompt_and_identity(decision, instance)
        forbidden_prompt, forbidden_identity = _prompt_and_identity(forbidden, instance)

        assert anchor_json in prediction_prompt
        assert anchor_json in decision_prompt
        assert "optimization_form:" not in prediction_prompt
        assert "optimization_form:" in decision_prompt
        assert prediction_prompt != decision_prompt
        assert prediction_identity["optimization_context_hash"] == decision_identity[
            "optimization_context_hash"
        ]
        assert prediction_identity["optimization_context_hash"] == forbidden_identity[
            "optimization_context_hash"
        ]
        assert prediction_prompt == forbidden_prompt
        assert extraction_cache_key(prediction_identity) == extraction_cache_key(
            forbidden_identity
        )

        changed_instance = _instance(task)
        changed_instance.optimization_metadata["label_metadata"] = {"target": -1.0}
        changed_instance.optimization_metadata["oracle_solution"] = {"asset-0": -1.0}
        changed_prompt, changed_identity = _prompt_and_identity(prediction, changed_instance)
        assert changed_prompt == prediction_prompt
        assert extraction_cache_key(changed_identity) == extraction_cache_key(
            prediction_identity
        )


def test_factory_optimizer_argument_is_optional_and_reaches_semantic_extractor(
    tmp_path: Path,
) -> None:
    config = _hosted_config(
        "demandshift_inventory", "llm_json", "demandshift_inventory_v1"
    )
    instance = _instance("demandshift_inventory")
    legacy = build_extractor(config, cache_store=CacheStore(tmp_path / "legacy"))
    explicit = build_extractor(
        config,
        cache_store=CacheStore(tmp_path / "explicit"),
        optimizer_config={"capacity": 22.0},
    )
    legacy_prompt, legacy_identity = _prompt_and_identity(legacy, instance)
    explicit_prompt, explicit_identity = _prompt_and_identity(explicit, instance)
    assert legacy_prompt != explicit_prompt
    assert legacy_identity["optimization_context_hash"] != explicit_identity[
        "optimization_context_hash"
    ]
