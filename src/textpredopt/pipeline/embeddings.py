"""Provide mean-pooled document embeddings to the evaluate stage.

The encoder uses the paper's document prompts, token limits, and normalization.
Both live encoders load the checkpoints that produced the paper's vectors.
HF_TOKEN supplies any required Hugging Face credentials.

Vector stores can include a manifest.json naming the encoder in "model" and
its checkpoint SHA in "revision". The index and matrix have a separate digest.
Without a manifest, the digest identifies the store for collection.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np

from textpredopt.harness.schemas import ExtractionRecord, Instance
from textpredopt.representations.interface import BaseExtractor

from ._io import digest, json_text


@dataclass(frozen=True)
class _Model:
    repository: str
    limit: int
    prefix: str = ""
    revision: str | None = None


_MODELS = {
    "granite": _Model("ibm-granite/granite-embedding-small-english-r2", 8192,
                      revision="2ab6fa8ea2d674564defd37171ae19079b864b33"),
    "embgemma": _Model("google/embeddinggemma-300m", 2048, "title: none | text: ",
                       revision="57c266a740f537b4dc058e1b0cda161fd15afa75"),
}
_BATCH_SIZE = 32
_COMMIT = re.compile(r"[0-9a-f]{40}")


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _special_token_wrapper(tokenizer: Any, count: int) -> Callable[[list[int]], list[int]]:
    bare = tokenizer("a", add_special_tokens=False)["input_ids"]
    wrapped = tokenizer("a", add_special_tokens=True)["input_ids"]
    if bare and len(wrapped) - len(bare) == count:
        build = getattr(tokenizer, "build_inputs_with_special_tokens", None)
        if callable(build) and build(bare) == wrapped:
            return build
        for start in range(count + 1):
            end = start + len(bare)
            if wrapped[start:end] == bare:
                head, tail = wrapped[:start], wrapped[end:]
                return lambda ids: head + ids + tail
    raise ValueError("Tokenizer probe did not match its single-sequence special-token count")


class EmbeddingFeatures(BaseExtractor):
    """Average normalized document vectors in float64 before feature construction."""

    representation_kind = "dense_embedding"
    schema_version = "newemb_v1"

    def __init__(self, method: str, vector_root: Path | None = None) -> None:
        """Load a local encoder lazily or read an existing hash-indexed vector file."""
        self.extractor_id = method
        self.spec = _MODELS[method]
        self.encoder: Any = None
        self.tokenizer: Any = None
        self.cache: dict[str, np.ndarray] = {}
        self.index: dict[str, int] = {}
        self.matrix: np.ndarray | None = None
        self.vector_files: tuple[Path, ...] = ()
        self._revision: str | None = None
        if vector_root is not None:
            folder = vector_root / method
            manifest_path = folder / "manifest.json"
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if not isinstance(manifest, dict):
                    raise ValueError(f"Invalid encoder provenance in {method}/manifest.json")
                revision = manifest.get("revision")
                validation = manifest.get("validation", {})
                if (manifest.get("model") != self.spec.repository or not isinstance(revision, str)
                        or not _COMMIT.fullmatch(revision) or not isinstance(validation, dict)
                        or validation.get("PASS") is False):
                    raise ValueError(f"Invalid encoder provenance in {method}/manifest.json")
                self._revision = revision
            self.vector_files = (folder / "index.csv", folder / "vectors.npy")
            self.matrix = np.load(folder / "vectors.npy", mmap_mode="r", allow_pickle=False)
            with (folder / "index.csv").open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    key, index = row["text_sha256"], int(row["row"])
                    if key in self.index or not 0 <= index < len(self.matrix):
                        raise ValueError("Invalid embedding vector index")
                    self.index[key] = index

    @property
    def model_revision(self) -> str:
        """Identify the encoder checkpoint or, for a legacy store, the vector files."""
        if self._revision is not None:
            return f"{self.spec.repository}@{self._revision}"
        if self.vector_files:
            return self.vector_revision
        self._load()
        return f"{self.spec.repository}@{self._revision}"

    @cached_property
    def vector_revision(self) -> str:
        """Identify the supplied index and matrix, or return an empty value for live encoding."""
        if not self.vector_files:
            return ""
        hashes = []
        for path in self.vector_files:
            with path.open("rb") as stream:
                hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
        return "vectors-sha256:" + digest(json_text(hashes).encode("utf-8"))

    def _load(self) -> None:
        if self.encoder is not None:
            return
        revision = self.spec.revision or ""
        if not _COMMIT.fullmatch(revision):
            raise ValueError(f"{self.spec.repository} needs a full checkpoint SHA")
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer
        from transformers import AutoTokenizer

        snapshot = snapshot_download(self.spec.repository, revision=revision, token=os.environ.get("HF_TOKEN") or False)
        resolved = Path(snapshot).name
        if resolved != revision:
            raise ValueError(f"Resolved checkpoint for {self.spec.repository} differs from {revision}")
        options = {"local_files_only": True, "trust_remote_code": False}
        encoder = SentenceTransformer(snapshot, device="cpu", **options)
        encoder.max_seq_length = self.spec.limit
        encoder.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, **options)
        self.encoder = encoder
        self._revision = resolved

    @cached_property
    def _wrap_tokens(self) -> Callable[[list[int]], list[int]]:
        return _special_token_wrapper(self.tokenizer, self.tokenizer.num_special_tokens_to_add(pair=False))

    def _long_document(self, text: str) -> np.ndarray:
        import torch

        prefix = self.tokenizer(self.spec.prefix, add_special_tokens=False)["input_ids"] if self.spec.prefix else []
        special_count = self.tokenizer.num_special_tokens_to_add(pair=False)
        capacity = self.spec.limit - special_count - len(prefix)
        wrap = self._wrap_tokens
        body = self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        chunks = [body[start:start + capacity] for start in range(0, len(body), capacity)]
        vectors = []
        for chunk in chunks:
            tokens = torch.tensor([wrap(prefix + chunk)])
            with torch.no_grad():
                features = {"input_ids": tokens, "attention_mask": torch.ones_like(tokens)}
                vector = self.encoder(features)["sentence_embedding"][0].float().numpy()
            vectors.append(_unit(vector))
        weighted = np.average(np.stack(vectors), axis=0, weights=[len(chunk) for chunk in chunks])
        return _unit(weighted).astype(np.float32)

    def _encode(self, documents: dict[str, str]) -> None:
        pending = {key: text for key, text in documents.items() if key not in self.cache}
        if not pending or self.matrix is not None:
            return
        self._load()
        short = {}
        for key, text in pending.items():
            prefixed = self.spec.prefix + text
            length = len(self.tokenizer(prefixed, truncation=False, verbose=False)["input_ids"])
            if length > self.spec.limit:
                self.cache[key] = self._long_document(text)
            else:
                short[key] = prefixed
        if short:
            vectors = self.encoder.encode(list(short.values()), batch_size=_BATCH_SIZE,
                                          prompt="", convert_to_numpy=True, show_progress_bar=False)
            self.cache.update(zip(short, _unit(vectors.astype(np.float32)), strict=True))

    def extract_all(self, instances: list[Instance]) -> list[ExtractionRecord]:
        """Encode each unique document once, then return features in instance order."""
        self._encode({digest(doc.text.encode("utf-8")): doc.text for item in instances for doc in item.text_docs})
        return [self.extract(item) for item in instances]

    def extract(self, instance: Instance) -> ExtractionRecord:
        """Return the coordinatewise mean of this instance's document vectors."""
        documents = {digest(doc.text.encode("utf-8")): doc.text for doc in instance.text_docs}
        self._encode(documents)
        keys = [digest(doc.text.encode("utf-8")) for doc in instance.text_docs]
        vectors = [self.matrix[self.index[key]] if self.matrix is not None else self.cache[key] for key in keys]
        mean = np.mean(np.stack(vectors).astype(np.float64), axis=0, dtype=np.float64)
        if not np.isfinite(mean).all():
            raise ValueError(f"Nonfinite document embedding for {instance.instance_id}")
        return ExtractionRecord(instance.instance_id, self.extractor_id, self.representation_kind,
                                self.schema_version, {f"embedding_{index:04d}": float(value)
                                                      for index, value in enumerate(mean)},
                                None, True, digest(json_text([self.extractor_id, keys]).encode("utf-8")))
