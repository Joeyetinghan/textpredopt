"""Tests for extractor behavior and caching."""

from __future__ import annotations

from pathlib import Path

from textpredopt.benchmark.schemas import inventory_semantic_template
from textpredopt.data.synthetic_provider import SyntheticLatentProvider
from textpredopt.extraction.base import build_extractor
from textpredopt.extraction.cache import CacheStore


class FakeHostedClient:
    def __init__(self) -> None:
        self.embed_calls = 0
        self.extract_calls = 0

    def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
        del text, model, output_dimensionality
        self.embed_calls += 1
        return [0.1, 0.2, 0.3]

    def extract_json(self, *, prompt: str, schema: dict, model: str, temperature: float) -> dict:
        del prompt, schema, model, temperature
        self.extract_calls += 1
        payload = inventory_semantic_template()
        payload["global_state"]["demand_regime"] = 1
        payload["confidence"] = 0.8
        return payload


def _sample_instances():
    provider = SyntheticLatentProvider(
        dataset_id="demo",
        split_sizes={"train": 3, "val": 1, "test_id": 1, "test_ood_style": 1, "test_ood_regime": 1},
    )
    return provider.build("train", seed=13)


def test_tfidf_is_deterministic() -> None:
    instances = _sample_instances()
    extractor = build_extractor(
        {"extractor": "tfidf", "extractor_id": "tfidf", "schema_version": "demandshift_inventory_v1"}
    )
    extractor.fit(instances)
    first = [record.to_dict() for record in extractor.extract_all(instances)]
    second = [record.to_dict() for record in extractor.extract_all(instances)]
    assert first == second


def test_embedding_cache_hits(tmp_path: Path) -> None:
    instances = _sample_instances()
    client = FakeHostedClient()
    extractor = build_extractor(
        {
            "extractor": "embeddings",
            "extractor_id": "emb",
            "schema_version": "demandshift_inventory_v1",
            "provider": "gemini",
            "model": "embed",
            "output_dimensionality": 3,
        },
        cache_store=CacheStore(tmp_path),
        client=client,
    )
    extractor.extract(instances[0])
    extractor.extract(instances[0])
    assert client.embed_calls == 1


def test_embeddings_mean_aggregation_is_per_document_and_records_provenance(tmp_path: Path) -> None:
    instances = _sample_instances()

    class MeanClient(FakeHostedClient):
        def __init__(self) -> None:
            super().__init__()
            self.texts: list[str] = []

        def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
            del model, output_dimensionality
            self.texts.append(text)
            self.embed_calls += 1
            return [float(len(self.texts)), 2.0]

    client = MeanClient()
    extractor = build_extractor(
        {
            "extractor": "embeddings",
            "extractor_id": "emb_mean",
            "schema_version": "demandshift_inventory_v1",
            "provider": "ollama",
            "model": "embeddinggemma",
            "output_dimensionality": 2,
            "document_aggregation": "mean",
        },
        cache_store=CacheStore(tmp_path),
        client=client,
    )
    record = extractor.extract(instances[0])
    assert client.embed_calls == len(instances[0].text_docs)
    assert client.texts == [doc.text for doc in instances[0].text_docs]
    assert record.parse_ok
    expected_mean = sum(range(1, len(instances[0].text_docs) + 1)) / len(
        instances[0].text_docs
    )
    assert record.features["embedding_0000"] == expected_mean
    assert record.features["embedding_0001"] == 2.0
    entry = extractor.cache_store.peek_entry(record.cache_key)
    assert entry is not None
    assert entry.metadata["aggregation"] == "mean"
    assert entry.metadata["document_count"] == len(instances[0].text_docs)
    assert entry.metadata["output_dimensionality"] == 2
    assert entry.metadata["preprocessing"] == "none_inference_only"


def test_embedding_dimension_mismatch_is_cached_as_a_failed_neutral_vector(tmp_path: Path) -> None:
    instances = _sample_instances()

    class WrongDimensionClient(FakeHostedClient):
        def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
            del text, model, output_dimensionality
            self.embed_calls += 1
            return [0.1, 0.2]

    extractor = build_extractor(
        {
            "extractor": "embeddings",
            "extractor_id": "emb_wrong_dim",
            "schema_version": "demandshift_inventory_v1",
            "provider": "gemini",
            "model": "embeddinggemma",
            "output_dimensionality": 3,
        },
        cache_store=CacheStore(tmp_path),
        client=WrongDimensionClient(),
    )
    record = extractor.extract(instances[0])
    assert not record.parse_ok
    assert record.features == {
        "embedding_0000": 0.0,
        "embedding_0001": 0.0,
        "embedding_0002": 0.0,
    }


def test_embedding_provider_failure_is_cached_at_configured_width(tmp_path: Path) -> None:
    instances = _sample_instances()

    class FailedClient(FakeHostedClient):
        def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
            del text, model, output_dimensionality
            self.embed_calls += 1
            from textpredopt.extraction.hosted import HostedResponseError

            raise HostedResponseError(
                "embedding failed", reason="invalid_embedding"
            )

    client = FailedClient()
    extractor = build_extractor(
        {
            "extractor": "embeddings",
            "extractor_id": "emb_provider_failure",
            "schema_version": "demandshift_inventory_v1",
            "provider": "gemini",
            "model": "embeddinggemma",
            "output_dimensionality": 3,
        },
        cache_store=CacheStore(tmp_path),
        client=client,
    )
    record = extractor.extract(instances[0])
    assert not record.parse_ok
    assert record.features == {
        "embedding_0000": 0.0,
        "embedding_0001": 0.0,
        "embedding_0002": 0.0,
    }
    entry = extractor.cache_store.peek_entry(record.cache_key)
    assert entry is not None
    assert entry.metadata["error_reason"] == "invalid_embedding"


def test_vllm_embedding_dimension_is_checked_even_without_projection(tmp_path: Path) -> None:
    instances = _sample_instances()

    class WrongDimensionClient(FakeHostedClient):
        endpoint_kind = "openai_compatible_chat_completions"
        base_url = "https://user:secret@vllm.example/v1?api_key=secret"

        def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
            del text, model, output_dimensionality
            self.embed_calls += 1
            return [0.1, 0.2]

    client = WrongDimensionClient()
    extractor = build_extractor(
        {
            "extractor": "embeddings",
            "extractor_id": "emb_vllm_wrong_dim",
            "schema_version": "demandshift_inventory_v1",
            "provider": "vllm",
            "model": "BAAI/test",
            "output_dimensionality": 3,
            "document_aggregation": "mean",
        },
        cache_store=CacheStore(tmp_path),
        client=client,
    )
    record = extractor.extract(instances[0])
    assert not record.parse_ok
    assert record.features == {
        "embedding_0000": 0.0,
        "embedding_0001": 0.0,
        "embedding_0002": 0.0,
    }
    entry = extractor.cache_store.peek_entry(record.cache_key)
    assert entry is not None
    assert entry.metadata["endpoint_base_url"] == "https://vllm.example/v1"
    assert "secret" not in entry.to_dict().__repr__()


def test_ollama_embedding_dimension_is_checked_against_configuration(tmp_path: Path) -> None:
    instances = _sample_instances()

    class WrongDimensionClient(FakeHostedClient):
        def embed(self, *, text: str, model: str, output_dimensionality: int | None = None) -> list[float]:
            del text, model, output_dimensionality
            self.embed_calls += 1
            return [0.1, 0.2]

    record = build_extractor(
        {
            "extractor": "embeddings",
            "extractor_id": "emb_ollama_wrong_dim",
            "schema_version": "demandshift_inventory_v1",
            "provider": "ollama",
            "model": "embeddinggemma",
            "output_dimensionality": 3,
        },
        cache_store=CacheStore(tmp_path),
        client=WrongDimensionClient(),
    ).extract(instances[0])
    assert not record.parse_ok
    assert record.features == {
        "embedding_0000": 0.0,
        "embedding_0001": 0.0,
        "embedding_0002": 0.0,
    }


def test_hosted_structured_boundary_rejects_direct_non_finite_values(tmp_path: Path) -> None:
    instances = _sample_instances()

    class NonFiniteClient(FakeHostedClient):
        def extract_json(self, *, prompt: str, schema: dict, model: str, temperature: float) -> dict:
            del prompt, schema, model, temperature
            return {
                **inventory_semantic_template(),
                "confidence": float("nan"),
            }

    record = build_extractor(
        {
            "extractor": "llm_json",
            "extractor_id": "llm_nonfinite",
            "schema_version": "demandshift_inventory_v1",
            "provider": "gemini",
            "model": "flash",
            "temperature": 0.0,
        },
        cache_store=CacheStore(tmp_path),
        client=NonFiniteClient(),
    ).extract(instances[0])
    assert not record.parse_ok
    assert record.features == inventory_semantic_template()


def test_llm_json_cache_hits_and_validates(tmp_path: Path) -> None:
    instances = _sample_instances()
    client = FakeHostedClient()
    extractor = build_extractor(
        {
            "extractor": "llm_json",
            "extractor_id": "llm",
            "schema_version": "demandshift_inventory_v1",
            "provider": "gemini",
            "model": "flash",
            "prompt_version": "v1",
            "temperature": 0.0,
        },
        cache_store=CacheStore(tmp_path),
        client=client,
    )
    first = extractor.extract(instances[0])
    second = extractor.extract(instances[0])
    assert first.parse_ok
    assert second.features == first.features
    assert client.extract_calls == 1


def test_noisy_extractor_changes_oracle_features() -> None:
    instances = _sample_instances()
    extractor = build_extractor(
        {
            "extractor": "noisy",
            "extractor_id": "noisy",
            "schema_version": "demandshift_inventory_v1",
            "noise_scale": 0.25,
            "seed": 9,
        }
    )
    record = extractor.extract(instances[0])
    assert record.features != instances[0].semantic_targets_optional
