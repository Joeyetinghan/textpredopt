"""Opt-in checks for a locally staged BGE-small encoder."""

from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

if os.environ.get("TEXTPREDOPT_MODEL_ASSET_TESTS") != "1":
    pytest.skip("set TEXTPREDOPT_MODEL_ASSET_TESTS=1 to test staged models", allow_module_level=True)

pytest.importorskip(
    "safetensors",
    minversion="0.4.3",
    reason="local BGE tests require the isolated safetensors dependency",
)

from textpredopt.harness.config import load_config
from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.representations.cache import CacheStore
from textpredopt.representations.local_bge_cpu import (
    BGEInputTooLongError,
    LocalBGESmallCPUExtractor,
    build_local_bge_cpu_extractor,
)


CONFIG_PATH = Path(os.environ.get(
    "TEXTPREDOPT_BGE_CONFIG", "data/model-assets/embeddings_bge_small_local_cpu.yaml"
))


def _instance() -> Instance:
    return Instance(
        instance_id="local-bge-fixture",
        split="train",
        text_docs=[
            TextDocument(
                doc_id="doc-a",
                text="A short public document about inventory demand.",
                doc_type="news",
            ),
            TextDocument(
                doc_id="doc-b",
                text="A second public document describes a supply change.",
                doc_type="news",
            ),
        ],
        structured_covariates={},
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )


@pytest.fixture(scope="module")
def extractor(tmp_path_factory: pytest.TempPathFactory) -> LocalBGESmallCPUExtractor:
    cache_root = tmp_path_factory.mktemp("local-bge-cache")
    config = load_config(CONFIG_PATH)
    return build_local_bge_cpu_extractor(
        config,
        cache_store=CacheStore(cache_root),
    )


def test_local_bge_loads_pinned_cpu_contract(extractor: LocalBGESmallCPUExtractor) -> None:
    assert extractor.model_revision == (
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    )
    assert extractor.model.config.hidden_size == 384
    assert extractor.model.config.max_position_embeddings == 512
    assert extractor._torch.get_num_threads() == 2
    assert extractor.model.training is False
    assert extractor.safetensors_version_observed == "0.4.3"
    assert extractor.torch_version


def test_single_document_is_cls384_and_l2_normalized(extractor: LocalBGESmallCPUExtractor) -> None:
    vector, metadata = extractor.embed_text_with_metadata(
        "A short public document about inventory demand."
    )
    assert len(vector) == 384
    assert all(math.isfinite(value) for value in vector)
    assert metadata["dimension"] == 384
    assert metadata["token_count_including_specials"] <= 512
    assert metadata["l2_norm"] == pytest.approx(1.0, abs=1e-5)
    assert math.sqrt(math.fsum(value * value for value in vector)) == pytest.approx(
        1.0, abs=1e-5
    )


def test_overlength_rejects_before_model_execution_including_specials(extractor: LocalBGESmallCPUExtractor) -> None:
    long_text = "token " * 511
    with pytest.raises(BGEInputTooLongError) as error:
        extractor.embed_text_with_metadata(long_text)
    assert error.value.token_count > 512
    assert error.value.max_input_tokens == 512


def test_multi_document_aggregation_is_coordinatewise_mean_without_post_norm(
    extractor: LocalBGESmallCPUExtractor,
) -> None:
    first, _ = extractor.embed_text_with_metadata("A short public document.")
    second, _ = extractor.embed_text_with_metadata("A different public document.")
    mean, metadata = extractor.embed_documents_with_metadata(
        ["A short public document.", "A different public document."]
    )
    assert len(metadata) == 2
    assert mean == pytest.approx(
        [(left + right) / 2.0 for left, right in zip(first, second)], abs=1e-6
    )
    mean_norm = math.sqrt(math.fsum(value * value for value in mean))
    assert mean_norm < 1.0 - 1e-6


def test_cache_identity_binds_backend_model_tokenizer_and_settings(extractor: LocalBGESmallCPUExtractor) -> None:
    identity = extractor.cache_identity(_instance())
    options = identity["options"]
    assert identity["extractor"] == "embeddings_local_cpu"
    assert identity["provider"] == "local_transformers"
    for name in (
        "backend_source_sha256",
        "model_sha256",
        "tokenizer_sha256",
        "model_config_sha256",
        "pooling_config_sha256",
        "manifest_sha256",
        "settings_sha256",
    ):
        assert len(options[name]) == 64
        assert all(character in "0123456789abcdef" for character in options[name])
    assert options["torch_version"] == extractor.torch_version
    assert options["settings"]["torch_version"] == extractor.torch_version
    assert options["safetensors_wheel_sha256"] == (
        "7c4fa560ebd4522adddb71dcd25d09bf211b5634003f015a4b815b7647d62ebe"
    )
    before = extractor.cache_key(_instance())
    extractor.fit([_instance()])
    assert extractor.cache_key(_instance()) == before


def test_extraction_cache_replays_without_second_model_call(extractor: LocalBGESmallCPUExtractor, monkeypatch: pytest.MonkeyPatch) -> None:
    instance = _instance()
    first = extractor.extract(instance)
    entry = extractor.cache_store.peek_entry(first.cache_key)
    assert entry is not None
    assert entry.metadata["torch_version"] == extractor.torch_version
    assert entry.metadata["transformers_version"] == extractor.transformers_version
    assert entry.metadata["tokenizers_version"] == extractor.tokenizers_version

    def fail_if_called(_texts: list[str]) -> None:
        raise AssertionError("cached local BGE extraction called the model")

    monkeypatch.setattr(extractor, "embed_documents_with_metadata", fail_if_called)
    second = extractor.extract(instance)
    assert second.cache_key == first.cache_key
    assert second.features == first.features
    assert second.parse_ok is True
