"""Config-level checks for the CyberPatch and Amazon assortment cells.

Both cells are registered with pinned conformance evidence. These checks load
configs without building adapters or touching staged data: each config must
parse, every referenced file must exist, and its optimizer must agree with the
decision structure described by the dataset config.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from textpredopt.harness.config import load_config, resolve_relative_path

CYBERPATCH_EXPERIMENT = "configs/experiment/cyberpatch_knapsack_rolling_multiseed.yaml"
AMAZON_EXPERIMENT = "configs/experiment/amazon_assortment_rolling_multiseed.yaml"


def _resolved(experiment_path: Path, entry: str) -> Path:
    return resolve_relative_path(experiment_path, entry)


@pytest.mark.parametrize(
    "experiment_path_str",
    [CYBERPATCH_EXPERIMENT, AMAZON_EXPERIMENT],
)
def test_experiment_config_loads_and_names_only_files_that_exist(
    experiment_path_str: str,
) -> None:
    experiment_path = Path(experiment_path_str)
    experiment = load_config(experiment_path)

    for key in ("dataset", "extractor", "predictor", "optimizer"):
        resolved = _resolved(experiment_path, experiment[key])
        assert resolved.is_file(), f"{key} config missing: {resolved}"
        load_config(resolved)  # every referenced config must itself parse

    extractors = experiment["extractors"]
    assert len(extractors) == 4, (
        "The rolling multi-arm shape is four arms: a structured-only "
        "reference, a real LLM arm, that arm's shuffled control, and an "
        "entity/date-only leakage probe."
    )
    for entry in extractors:
        resolved = _resolved(experiment_path, entry)
        assert resolved.is_file(), f"extractor config missing: {resolved}"
        load_config(resolved)

    assert experiment["evaluation_splits"] == ["test_id"]
    assert experiment["seed"] == 13
    assert experiment["artifact_dir"].startswith("artifacts/")


@pytest.mark.parametrize(
    "experiment_path_str",
    [CYBERPATCH_EXPERIMENT, AMAZON_EXPERIMENT],
)
def test_the_four_arms_are_a_reference_an_llm_arm_its_shuffle_and_a_probe(
    experiment_path_str: str,
) -> None:
    experiment_path = Path(experiment_path_str)
    experiment = load_config(experiment_path)
    configs = [
        load_config(_resolved(experiment_path, entry))
        for entry in experiment["extractors"]
    ]

    reference, llm_arm, shuffled_arm, probe_arm = configs
    assert reference["extractor"] == "structured_only"
    assert llm_arm["extractor"] in {"cyber_llm_json", "amazon_llm_json"}
    assert shuffled_arm["extractor"] == "shuffled_text"
    assert shuffled_arm["wrapped_extractor"]["extractor"] == llm_arm["extractor"]
    assert probe_arm["extractor"] == "entity_date_probe"
    assert probe_arm["wrapped_extractor"]["extractor"] == llm_arm["extractor"]
    # The probe carries no document text into its prompt, only the entity and
    # anchor-date fields it is configured to read.
    assert probe_arm["entity_fields"]
    assert probe_arm["anchor_field"]


def test_cyberpatch_optimizer_agrees_with_its_dataset_config() -> None:
    experiment_path = Path(CYBERPATCH_EXPERIMENT)
    experiment = load_config(experiment_path)
    dataset = load_config(_resolved(experiment_path, experiment["dataset"]))
    optimizer = load_config(_resolved(experiment_path, experiment["optimizer"]))

    assert optimizer["optimizer"] == "budget_knapsack"
    assert "knapsack" in dataset["dataset_id"]
    # The dataset config and the optimizer config each independently declare
    # budget_fraction; a knapsack cell whose two declarations disagree is
    # scoring against one policy while documenting another.
    assert dataset["budget_fraction"] == pytest.approx(optimizer["budget_fraction"])
    # Every origin's test_id split couples on one month, so the registered
    # optimizer must say so explicitly rather than relying on the
    # pool-the-whole-split default, which the cell's declared
    # decision_event_key does not literally match. See
    # configs/optimizer/cyberpatch_budget_knapsack.yaml.
    assert optimizer["coupling_key"] == "coupling_key"
    # Keep report configuration labels identical during the coupling-only audit.
    assert optimizer["optimizer_id"] == "budget_knapsack"


def test_amazon_optimizer_agrees_with_its_dataset_config() -> None:
    experiment_path = Path(AMAZON_EXPERIMENT)
    experiment = load_config(experiment_path)
    dataset = load_config(_resolved(experiment_path, experiment["dataset"]))
    optimizer = load_config(_resolved(experiment_path, experiment["optimizer"]))

    assert optimizer["optimizer"] == "mnl_assortment"
    assert dataset["assortment_formulation"] == "mnl"
    # mnl_assortment pools candidates by coupling_key: several assortment
    # groups exist per rolling origin, unlike the single-coupling-key
    # knapsack cell above, so the optimizer config must declare the key.
    assert optimizer["coupling_key"] == "coupling_key"
    # Keep report configuration labels aligned with the Amazon optimizer.
    assert optimizer["optimizer_id"] == "mnl_assortment"
