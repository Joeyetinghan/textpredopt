"""Tests for the provider registry and the adapters it dispatches to."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from textpredopt.data.real_provider_stub import RealTextProviderStub
from textpredopt.data.synthetic_provider import SyntheticLatentProvider
from textpredopt.harness.config import load_config
from textpredopt.harness.providers import (
    PROVIDER_REGISTRY_FILE,
    PROVIDERS,
    build_provider,
    check_cell_adapter,
    dataset_provider_name,
    provider_names,
)
from textpredopt.harness.registry import load_task_registry


def test_synthetic_provider_is_seed_reproducible() -> None:
    provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 3, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
    )
    first = provider.build("train", seed=11)
    second = provider.build("train", seed=11)
    assert [item.to_dict() for item in first] == [item.to_dict() for item in second]


def test_real_provider_stub_emits_instance_contract() -> None:
    provider = RealTextProviderStub()
    records = provider.build("test_id", seed=3)
    assert len(records) == 1
    assert records[0].semantic_targets_optional is None
    assert records[0].uncertainty_targets["sku_targets"][0]["sku_id"] == "stub_sku_0"


def test_unregistered_provider_names_the_registry_file_and_the_known_names() -> None:
    """The error a new domain hits first has to say where to register it."""

    with pytest.raises(ValueError) as raised:
        build_provider({"provider": "my_new_domain", "dataset_id": "x"})
    message = str(raised.value)
    assert "my_new_domain" in message
    assert PROVIDER_REGISTRY_FILE in message
    assert "PROVIDERS" in message
    for name in provider_names():
        assert name in message
    assert "docs/INSTANCE_CONTRACT.md" in message


def test_every_registered_cell_declares_the_provider_its_dataset_selects() -> None:
    """The registry's adapter field and the dataset's provider are one fact."""

    registry = load_task_registry()
    root = registry.path.parent.parent
    for cell in registry.cells:
        declared = dataset_provider_name(root / cell.experiment)
        assert declared == cell.adapter, cell.name
        assert cell.adapter in PROVIDERS, cell.name


def test_loader_rejects_a_cell_whose_adapter_contradicts_its_dataset(
    tmp_path: Path,
) -> None:
    """A registry entry that names one provider and runs another is a lie."""

    (tmp_path / "registry").mkdir()
    (tmp_path / "configs" / "dataset").mkdir(parents=True)
    (tmp_path / "configs" / "experiment").mkdir(parents=True)
    (tmp_path / "configs" / "dataset" / "cell.yaml").write_text(
        json.dumps({"provider": "synthetic_latent", "dataset_id": "cell"}),
        encoding="utf-8",
    )
    experiment_path = tmp_path / "configs" / "experiment" / "cell.yaml"
    experiment_path.write_text(
        json.dumps({"name": "cell", "dataset": "../dataset/cell.yaml"}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as raised:
        check_cell_adapter(
            cell_name="cell",
            adapter="materialized_instances",
            experiment_path=experiment_path,
        )
    assert "synthetic_latent" in str(raised.value)
    assert PROVIDER_REGISTRY_FILE in str(raised.value)

    check_cell_adapter(
        cell_name="cell",
        adapter="synthetic_latent",
        experiment_path=experiment_path,
    )
    check_cell_adapter(
        cell_name="cell",
        adapter="anything",
        experiment_path=tmp_path / "configs" / "experiment" / "absent.yaml",
    )


def test_a_config_with_yaml_syntax_fails_with_a_message_naming_the_file(
    tmp_path: Path,
) -> None:
    """Configs carry a .yaml extension but the loader only reads JSON."""

    path = tmp_path / "dataset.yaml"
    path.write_text("provider: synthetic_latent\ndataset_id: demo\n", encoding="utf-8")

    with pytest.raises(ValueError) as raised:
        load_config(path)
    message = str(raised.value)
    assert str(path) in message
    assert "JSON" in message
