"""Test the paper embedding chunking path without downloading a model."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from textpredopt.pipeline.embeddings import EmbeddingFeatures


class _Tokenizer:
    init_kwargs: dict[str, Any] = {}

    def __call__(self, text: str, *, add_special_tokens: bool = True, **_: Any) -> dict[str, list[int]]:
        ids = [ord(char) for char in text]
        return {"input_ids": [1, 2, *ids, 3] if add_special_tokens else ids}

    def num_special_tokens_to_add(self, *, pair: bool) -> int:
        assert not pair
        return 3


class _TokenizerWithBuilder(_Tokenizer):
    def build_inputs_with_special_tokens(self, ids: list[int]) -> list[int]:
        return [1, 2, *ids, 3]


class _TokenizerWithIdentityBuilder(_Tokenizer):
    def build_inputs_with_special_tokens(self, ids: list[int]) -> list[int]:
        """Return bare tokens, like the inherited Granite builder at the dependency floor."""
        return ids


def test_long_document_chunks_match_with_and_without_tokenizer_builder() -> None:
    """Both tokenizer APIs produce the same prefixed chunks and pooled vector."""
    torch = pytest.importorskip("torch", reason="long-document encoding requires PyTorch")

    def encode(tokenizer: _Tokenizer) -> tuple[list[list[int]], np.ndarray]:
        chunks: list[list[int]] = []

        def encoder(features: dict[str, Any]) -> dict[str, Any]:
            tokens = features["input_ids"]
            assert torch.equal(features["attention_mask"], torch.ones_like(tokens))
            chunks.append(tokens[0].tolist())
            return {"sentence_embedding": torch.stack((tokens.sum(dim=1), tokens[:, 3]), dim=1)}

        extractor = EmbeddingFeatures("embgemma")
        extractor.spec = replace(extractor.spec, prefix="P", limit=7)
        extractor.encoder = encoder
        extractor.tokenizer = tokenizer
        extractor._encode({"long": "abcdefg"})
        return chunks, extractor.cache["long"]

    old_chunks, old_vector = encode(_TokenizerWithBuilder())
    new_chunks, new_vector = encode(_Tokenizer())
    identity_chunks, identity_vector = encode(_TokenizerWithIdentityBuilder())

    assert old_chunks == new_chunks == identity_chunks == [[1, 2, *map(ord, s), 3] for s in ("Pabc", "Pdef", "Pg")]
    np.testing.assert_array_equal(old_vector, new_vector)
    np.testing.assert_array_equal(old_vector, identity_vector)


@pytest.mark.parametrize("method", ["granite", "embgemma"])
def test_live_encoder_resolves_one_snapshot(method: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both components load the resolved snapshot without consulting tokenizer metadata."""
    encoder = EmbeddingFeatures(method)
    revision = encoder.spec.revision
    snapshot = str(tmp_path / "snapshots" / revision)
    calls = []
    monkeypatch.delenv("HF_TOKEN", raising=False)

    def resolve(repository: str, **options: Any) -> str:
        calls.append(("snapshot", repository, options))
        return snapshot

    def model(path: str, **options: Any) -> Any:
        calls.append(("encoder", path, options))
        return SimpleNamespace(eval=lambda: None)

    def tokenizer(path: str, **options: Any) -> Any:
        calls.append(("tokenizer", path, options))
        return object()

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=resolve))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=model))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer)))
    assert encoder.model_revision == f"{encoder.spec.repository}@{revision}"
    assert encoder.vector_revision == ""
    assert calls == [
        ("snapshot", encoder.spec.repository, {"revision": revision, "token": False}),
        ("encoder", snapshot, {"device": "cpu", "local_files_only": True, "trust_remote_code": False}),
        ("tokenizer", snapshot, {"local_files_only": True, "trust_remote_code": False}),
    ]


@pytest.mark.parametrize(("method", "revision"), [
    ("granite", "2ab6fa8ea2d674564defd37171ae19079b864b33"),
    ("embgemma", "57c266a740f537b4dc058e1b0cda161fd15afa75"),
])
def test_live_encoders_pin_paper_checkpoints(method: str, revision: str) -> None:
    """Live encoders resolve the checkpoints recorded in the paper's vector manifests."""
    assert EmbeddingFeatures(method).spec.revision == revision


@pytest.mark.parametrize("method", ["granite", "embgemma"])
def test_vector_store_separates_checkpoint_and_file_digests(tmp_path: Path, method: str) -> None:
    """An extended store keeps its encoder identity and acquires a different content digest."""
    folder = tmp_path / method
    folder.mkdir()
    index = folder / "index.csv"
    matrix = folder / "vectors.npy"
    index.write_text(f"row,text_sha256\n0,{'a' * 64}\n", encoding="utf-8")
    np.save(matrix, np.array([[1, 0]], dtype=np.float32))
    legacy = EmbeddingFeatures(method, tmp_path)
    assert legacy.model_revision == legacy.vector_revision
    revision = legacy.spec.revision or "b" * 40
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"model": legacy.spec.repository, "revision": revision, "validation": {"PASS": True}}))
    original = EmbeddingFeatures(method, tmp_path)
    assert original.model_revision == f"{legacy.spec.repository}@{revision}"
    assert original.vector_revision == legacy.vector_revision
    index.write_text(f"row,text_sha256\n0,{'a' * 64}\n1,{'b' * 64}\n", encoding="utf-8")
    np.save(matrix, np.array([[1, 0], [0, 1]], dtype=np.float32))
    extended = EmbeddingFeatures(method, tmp_path)
    assert extended.model_revision == original.model_revision
    assert extended.vector_revision != original.vector_revision
    manifest.write_text(json.dumps({"model": "different/encoder", "revision": revision}))
    with pytest.raises(ValueError, match="Invalid encoder provenance"):
        EmbeddingFeatures(method, tmp_path)
    manifest.write_text(json.dumps({"model": legacy.spec.repository, "revision": revision, "validation": {"PASS": False}}))
    with pytest.raises(ValueError, match="Invalid encoder provenance"):
        EmbeddingFeatures(method, tmp_path)
