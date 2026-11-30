"""Offline BGE-small CPU embeddings from a pinned local Hugging Face cache.

This module is deliberately separate from the hosted/vLLM embedding adapter.
It never resolves a model name, contacts a provider, or truncates an input.  A
caller supplies a local cache containing the pinned ``model.safetensors`` and
receipt manifest.  The adapter verifies those bytes before loading a BERT model
with ``local_files_only=True`` and ``trust_remote_code=False``.  The default
long-document policy rejects inputs above 512 tokens.  A separately configured
versioned policy can partition them into fixed non-overlapping body-token
windows without changing the default adapter or its configuration.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import sys
from pathlib import Path
from typing import Any

from textpredopt.harness.schemas import ExtractionRecord, Instance
from textpredopt.representations.cache import (
    CacheEntry,
    CacheStore,
    content_digest,
    extraction_identity,
)
from textpredopt.representations.interface import BaseExtractor
from textpredopt.representations.stocknet_public_view import (
    assert_stocknet_public_text_safe,
    stocknet_profile_cache_options,
    stocknet_public_view_profile,
)


MODEL_ID = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
BACKEND_ID = "transformers_cpu"
BACKEND_VERSION = "local_bge_cpu_v1"
CHUNKED_BACKEND_VERSION = "local_bge_cpu_chunked_v1"
CHUNK_MEAN_W3_BACKEND_VERSION = "local_bge_cpu_chunk_mean_w3_v1"
OUTPUT_DIMENSION = 384
MAX_INPUT_TOKENS = 512
TOKENIZER_REVISION = MODEL_REVISION
SAFETENSORS_VERSION = "0.4.3"
ENCODER_FAMILY = "conventional_bert_encoder"
LONG_DOCUMENT_POLICY_REJECT = "reject"
LONG_DOCUMENT_POLICY_CHUNKED_V1 = "chunk_nonoverlap_510_v1"
# Decision W3: same 510-token windows, plain (equal-weight) mean of the window vectors, then L2.
LONG_DOCUMENT_POLICY_CHUNK_MEAN_W3 = "chunk_mean_510_w3"
CHUNK_WEIGHTING_EQUAL = "equal"
CHUNKING_VERSION = "bge_chunking_v1"
CHUNK_LENGTH = 510
CHUNK_STRIDE = 510
CHUNK_WEIGHTING = "token_count"
CHUNK_SPECIAL_TOKENS = "CLS_SEP"
CHUNK_VECTOR_NORMALIZATION = "l2"
CHUNK_DOCUMENT_NORMALIZATION = "l2"


class LocalBGEError(ValueError):
    """Base class for fail-closed local BGE errors."""


class BGEInputTooLongError(LocalBGEError):
    """Raised before model execution when specials-inclusive input is too long."""

    def __init__(self, *, token_count: int, max_input_tokens: int) -> None:
        self.token_count = int(token_count)
        self.max_input_tokens = int(max_input_tokens)
        super().__init__(
            "BGE input has "
            f"{self.token_count} tokens including special tokens; "
            f"the limit is {self.max_input_tokens}"
        )


@dataclass(frozen=True)
class _ManifestBinding:
    manifest_path: Path
    manifest_sha256: str
    model_sha256: str
    tokenizer_sha256: str
    config_sha256: str
    pooling_config_sha256: str
    revision: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_local_path(value: str | Path, *, name: str) -> Path:
    raw = str(value).strip()
    if not raw or "://" in raw:
        raise LocalBGEError(f"{name} must be a local filesystem path")
    path = Path(raw).expanduser()
    try:
        resolved = path.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise LocalBGEError(f"{name} must name an existing local path") from exc
    return resolved


def _safe_child(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve(strict=True)
    try:
        candidate.relative_to(root.resolve(strict=True))
    except ValueError as exc:
        raise LocalBGEError(f"manifest path escapes the model directory: {relative}") from exc
    return candidate


def _load_manifest_binding(
    model_dir: Path,
    manifest_path: str | Path,
    *,
    expected_revision: str,
) -> _ManifestBinding:
    manifest_file = _resolve_local_path(manifest_path, name="manifest_path")
    if not manifest_file.is_file():
        raise LocalBGEError("manifest_path must name a JSON file")
    try:
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LocalBGEError("BGE download manifest is not valid JSON") from exc
    if payload.get("repo_id") != MODEL_ID:
        raise LocalBGEError("BGE manifest repo_id does not match the pinned model")
    revision = str(payload.get("revision", "")).strip()
    if revision != expected_revision:
        raise LocalBGEError("BGE manifest revision does not match model_revision")
    entries = {
        str(entry.get("path")): entry
        for entry in payload.get("selected_files", [])
        if isinstance(entry, Mapping)
    }
    required = (
        "model.safetensors",
        "tokenizer.json",
        "config.json",
        "1_Pooling/config.json",
    )
    for relative in required:
        if relative not in entries:
            raise LocalBGEError(f"BGE manifest omits required file: {relative}")

    actual_digests: dict[str, str] = {}
    for relative, entry in entries.items():
        path = _safe_child(model_dir, relative)
        expected_size = int(entry.get("expected_bytes", -1))
        if path.stat().st_size != expected_size:
            raise LocalBGEError(f"BGE file size mismatch: {relative}")
        actual = _sha256_file(path)
        if actual != str(entry.get("sha256", "")).lower():
            raise LocalBGEError(f"BGE file hash mismatch: {relative}")
        actual_digests[relative] = actual

    # The local backend is safetensors-only.  A colocated PyTorch checkpoint
    # could otherwise make a future loader silently choose the wrong format.
    if (model_dir / "pytorch_model.bin").exists():
        raise LocalBGEError("safetensors-only BGE cache contains pytorch_model.bin")

    return _ManifestBinding(
        manifest_path=manifest_file,
        manifest_sha256=_sha256_file(manifest_file),
        model_sha256=actual_digests["model.safetensors"],
        tokenizer_sha256=actual_digests["tokenizer.json"],
        config_sha256=actual_digests["config.json"],
        pooling_config_sha256=actual_digests["1_Pooling/config.json"],
        revision=revision,
    )


def _installed_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError as exc:
        raise LocalBGEError(f"local BGE backend requires installed {package}") from exc


class LocalBGESmallCPUExtractor(BaseExtractor):
    """Run the pinned BGE-small encoder locally on CPU.

    The class owns no training state.  ``fit`` is intentionally a no-op.  Each
    document is tokenized and encoded independently, CLS is selected from the
    last hidden state, and that vector is L2-normalized before an optional
    coordinatewise document mean.  The document mean is not normalized again.
    The opt-in chunked policy applies the same CLS/L2 operation to each fixed
    body-token window, then token-weights and L2-normalizes the document mean.
    """

    representation_kind = "dense_embedding"

    def __init__(
        self,
        *,
        extractor_id: str,
        schema_version: str,
        model_path: str | Path,
        manifest_path: str | Path,
        model_revision: str = MODEL_REVISION,
        tokenizer_revision: str = TOKENIZER_REVISION,
        output_dimensionality: int = OUTPUT_DIMENSION,
        max_input_tokens: int = MAX_INPUT_TOKENS,
        truncation_policy: str = "reject",
        truncation_side: str = "right",
        long_document_policy: str = LONG_DOCUMENT_POLICY_REJECT,
        chunk_length: int = CHUNK_LENGTH,
        chunk_stride: int = CHUNK_STRIDE,
        chunk_weighting: str = CHUNK_WEIGHTING,
        encoder_family: str = ENCODER_FAMILY,
        pooling_type: str = "CLS",
        normalize_embeddings: bool = True,
        document_aggregation: str = "mean",
        post_document_mean_normalization: bool = False,
        threads: int = 2,
        safetensors_version: str = SAFETENSORS_VERSION,
        dependency_manifest_path: str | Path | None = None,
        cache_store: CacheStore | None = None,
    ) -> None:
        self.extractor_id = str(extractor_id)
        self.schema_version = str(schema_version)
        self.model_path = _resolve_local_path(model_path, name="model_path")
        self.manifest_path = _resolve_local_path(
            manifest_path, name="manifest_path"
        )
        self.model_revision = str(model_revision).strip()
        self.tokenizer_revision = str(tokenizer_revision).strip()
        self.output_dimensionality = int(output_dimensionality)
        self.max_input_tokens = int(max_input_tokens)
        self.truncation_policy = str(truncation_policy).strip().lower()
        self.truncation_side = str(truncation_side).strip().lower()
        self.long_document_policy = str(long_document_policy).strip().lower()
        self.chunk_length = int(chunk_length)
        self.chunk_stride = int(chunk_stride)
        self.chunk_weighting = str(chunk_weighting).strip().lower()
        self.encoder_family = str(encoder_family).strip().lower()
        self.pooling_type = str(pooling_type).strip().upper()
        self.normalize_embeddings = bool(normalize_embeddings)
        self.document_aggregation = str(document_aggregation).strip().lower()
        self.post_document_mean_normalization = bool(
            post_document_mean_normalization
        )
        self.threads = int(threads)
        self.safetensors_version = str(safetensors_version).strip()
        self.cache_store = cache_store
        self._source_sha256 = _sha256_file(Path(__file__).resolve())
        self._safetensors_wheel_sha256: str | None = None
        self._dependency_root: Path | None = None

        if self.model_revision != MODEL_REVISION:
            raise LocalBGEError("local BGE model_revision is not the pinned commit")
        if self.tokenizer_revision != MODEL_REVISION:
            raise LocalBGEError("local BGE tokenizer_revision must equal the pinned commit")
        if self.output_dimensionality != OUTPUT_DIMENSION:
            raise LocalBGEError("local BGE output_dimensionality must be 384")
        if self.max_input_tokens != MAX_INPUT_TOKENS:
            raise LocalBGEError("local BGE max_input_tokens must be 512")
        if self.truncation_policy != "reject":
            raise LocalBGEError("local BGE truncation_policy must be reject")
        if self.truncation_side != "right":
            raise LocalBGEError("local BGE truncation_side must be right")
        if self.long_document_policy not in {
            LONG_DOCUMENT_POLICY_REJECT,
            LONG_DOCUMENT_POLICY_CHUNKED_V1,
            LONG_DOCUMENT_POLICY_CHUNK_MEAN_W3,
        }:
            raise LocalBGEError(
                "local BGE long_document_policy must be reject, "
                "chunk_nonoverlap_510_v1 or chunk_mean_510_w3"
            )
        if self._is_chunked:
            if self.chunk_length != CHUNK_LENGTH:
                raise LocalBGEError(
                    "local BGE chunked policy requires chunk_length=510"
                )
            if self.chunk_stride != CHUNK_STRIDE:
                raise LocalBGEError(
                    "local BGE chunked policy requires chunk_stride=510"
                )
            expected_weighting = (
                CHUNK_WEIGHTING_EQUAL
                if self.long_document_policy == LONG_DOCUMENT_POLICY_CHUNK_MEAN_W3
                else CHUNK_WEIGHTING
            )
            if self.chunk_weighting != expected_weighting:
                raise LocalBGEError(
                    "local BGE chunked policy requires "
                    f"chunk_weighting={expected_weighting}"
                )
            if self.encoder_family != ENCODER_FAMILY:
                raise LocalBGEError(
                    "local BGE chunked policy requires encoder_family="
                    "conventional_bert_encoder"
                )
        if self.pooling_type != "CLS":
            raise LocalBGEError("local BGE pooling_type must be CLS")
        if not self.normalize_embeddings:
            raise LocalBGEError("local BGE requires per-document L2 normalization")
        if self.document_aggregation != "mean":
            raise LocalBGEError("local BGE document_aggregation must be mean")
        if self.post_document_mean_normalization:
            raise LocalBGEError(
                "local BGE forbids post-document-mean normalization"
            )
        if self.threads != 2:
            raise LocalBGEError("local BGE CPU backend is pinned to two threads")
        if self.safetensors_version != SAFETENSORS_VERSION:
            raise LocalBGEError("local BGE safetensors pin must be 0.4.3")

        self._binding = _load_manifest_binding(
            self.model_path,
            self.manifest_path,
            expected_revision=self.model_revision,
        )
        if dependency_manifest_path is not None:
            (
                self._safetensors_wheel_sha256,
                self._dependency_root,
            ) = self._verify_dependency_manifest(dependency_manifest_path)

        # Imports are deliberately delayed until construction so importing the
        # benchmark package does not require the optional local CPU backend.  A
        # pinned dependency manifest owns an isolated safetensors wheel; make
        # that verified root visible for this import transaction instead of
        # requiring callers to mutate PYTHONPATH or the global environment.
        isolated_dependency_root = (
            None if self._dependency_root is None else str(self._dependency_root)
        )
        dependency_path_original_index: int | None = None
        if isolated_dependency_root is not None:
            try:
                dependency_path_original_index = sys.path.index(isolated_dependency_root)
            except ValueError:
                sys.path.insert(0, isolated_dependency_root)
            else:
                if dependency_path_original_index != 0:
                    sys.path.pop(dependency_path_original_index)
                    sys.path.insert(0, isolated_dependency_root)
        try:
            import safetensors  # type: ignore[import-not-found]
            import torch
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:  # noqa: BLE001 - preserve one clear boundary.
            raise LocalBGEError(
                "local BGE CPU backend requires torch, transformers, tokenizers, "
                "and the isolated safetensors dependency"
            ) from exc
        finally:
            if (
                isolated_dependency_root is not None
                and dependency_path_original_index is None
            ):
                try:
                    sys.path.remove(isolated_dependency_root)
                except ValueError:
                    pass
            elif (
                isolated_dependency_root is not None
                and dependency_path_original_index != 0
            ):
                try:
                    sys.path.remove(isolated_dependency_root)
                except ValueError:
                    pass
                sys.path.insert(dependency_path_original_index, isolated_dependency_root)
        observed_safetensors = getattr(safetensors, "__version__", "")
        if observed_safetensors != self.safetensors_version:
            raise LocalBGEError(
                "installed safetensors version does not match the pinned dependency"
            )
        if self._dependency_root is not None:
            module_path = Path(str(getattr(safetensors, "__file__", ""))).resolve(
                strict=True
            )
            try:
                module_path.relative_to(self._dependency_root)
            except ValueError as exc:
                raise LocalBGEError(
                    "safetensors was not imported from the isolated dependency root"
                ) from exc
        self._torch = torch
        self.torch_version = str(getattr(torch, "__version__", "")).strip()
        if not self.torch_version:
            raise LocalBGEError(
                "local BGE backend could not determine the installed torch version"
            )
        self.transformers_version = _installed_version("transformers")
        self.tokenizers_version = _installed_version("tokenizers")
        self.safetensors_version_observed = observed_safetensors
        torch.set_num_threads(self.threads)
        self.device = torch.device("cpu")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                trust_remote_code=False,
                use_fast=True,
            )
            self.model = AutoModel.from_pretrained(
                str(self.model_path),
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                torch_dtype=torch.float32,
            )
        except Exception as exc:  # noqa: BLE001 - make local-only failures clear.
            raise LocalBGEError(
                "pinned local BGE tokenizer/model load failed; no network fallback is allowed"
            ) from exc
        self.model.to(self.device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        hidden_size = int(getattr(self.model.config, "hidden_size", -1))
        max_positions = int(
            getattr(self.model.config, "max_position_embeddings", -1)
        )
        if hidden_size != self.output_dimensionality:
            raise LocalBGEError(
                f"loaded BGE hidden size {hidden_size} does not equal 384"
            )
        if max_positions != self.max_input_tokens:
            raise LocalBGEError(
                f"loaded BGE max positions {max_positions} does not equal 512"
            )

        self.backend_version = (
            CHUNK_MEAN_W3_BACKEND_VERSION
            if self.long_document_policy == LONG_DOCUMENT_POLICY_CHUNK_MEAN_W3
            else CHUNKED_BACKEND_VERSION
            if self._is_chunked
            else BACKEND_VERSION
        )
        self._settings = {
            "backend": BACKEND_ID,
            "backend_version": self.backend_version,
            "torch_version": self.torch_version,
            "transformers_version": self.transformers_version,
            "tokenizers_version": self.tokenizers_version,
            "safetensors_version": self.safetensors_version_observed,
            "safetensors_wheel_sha256": self._safetensors_wheel_sha256,
            "threads": self.threads,
            "device": "cpu",
            "model_revision": self.model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "output_dimensionality": self.output_dimensionality,
            "max_input_tokens": self.max_input_tokens,
            "truncation_policy": self.truncation_policy,
            "truncation_side": self.truncation_side,
            "pooling_type": self.pooling_type,
            "normalize_embeddings": self.normalize_embeddings,
            "document_aggregation": self.document_aggregation,
            "post_document_mean_normalization": self.post_document_mean_normalization,
        }
        if self._is_chunked:
            self._settings.update(
                {
                    "encoder_family": self.encoder_family,
                    "long_document_policy": self.long_document_policy,
                    "chunking_version": CHUNKING_VERSION,
                    "chunk_length": self.chunk_length,
                    "chunk_stride": self.chunk_stride,
                    "chunk_weighting": self.chunk_weighting,
                    "chunk_special_tokens": CHUNK_SPECIAL_TOKENS,
                    "chunk_vector_normalization": CHUNK_VECTOR_NORMALIZATION,
                    "chunk_document_normalization": CHUNK_DOCUMENT_NORMALIZATION,
                }
            )
        self.settings_sha256 = content_digest(self._settings)

    def _verify_dependency_manifest(self, path: str | Path) -> tuple[str, Path]:
        dependency_path = _resolve_local_path(path, name="dependency_manifest_path")
        try:
            payload = json.loads(dependency_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LocalBGEError("dependency manifest is not valid JSON") from exc
        if payload.get("package") != "safetensors":
            raise LocalBGEError("dependency manifest is not for safetensors")
        if str(payload.get("version")) != self.safetensors_version:
            raise LocalBGEError("dependency manifest safetensors pin mismatch")
        wheel_sha256 = str(payload.get("wheel_sha256", "")).lower()
        if len(wheel_sha256) != 64:
            raise LocalBGEError("dependency manifest lacks a wheel SHA-256")
        wheel_filename = str(payload.get("wheel_filename", "")).strip()
        if not wheel_filename or Path(wheel_filename).name != wheel_filename:
            raise LocalBGEError("dependency manifest has an invalid wheel filename")
        wheel_path = dependency_path.parent / "wheels" / wheel_filename
        if not wheel_path.is_file():
            raise LocalBGEError("pinned safetensors wheel is missing")
        if _sha256_file(wheel_path) != wheel_sha256:
            raise LocalBGEError("pinned safetensors wheel hash mismatch")
        dependency_root = dependency_path.parent / "deps"
        if not dependency_root.is_dir():
            raise LocalBGEError("isolated safetensors dependency root is missing")
        return wheel_sha256, dependency_root.resolve(strict=True)

    def fit(self, instances: list[Instance]) -> None:
        """Keep this representation inference-only and data-independent."""

        del instances

    @property
    def manifest_sha256(self) -> str:
        return self._binding.manifest_sha256

    @property
    def model_sha256(self) -> str:
        return self._binding.model_sha256

    @property
    def tokenizer_sha256(self) -> str:
        return self._binding.tokenizer_sha256

    @staticmethod
    def _input_ids_from_encoded(encoded: Mapping[str, Any]) -> list[int]:
        """Return one unpadded input-id sequence without retaining tensors."""

        input_ids = encoded.get("input_ids")
        if input_ids is None:
            raise LocalBGEError("BGE tokenizer did not return input_ids")
        if hasattr(input_ids, "detach"):
            input_ids = input_ids.detach().cpu().tolist()
        elif hasattr(input_ids, "tolist") and not isinstance(input_ids, list):
            input_ids = input_ids.tolist()
        if (
            isinstance(input_ids, Sequence)
            and input_ids
            and isinstance(input_ids[0], Sequence)
            and not isinstance(input_ids[0], (str, bytes, bytearray))
        ):
            input_ids = input_ids[0]
        if not isinstance(input_ids, Sequence) or isinstance(
            input_ids, (str, bytes, bytearray)
        ):
            raise LocalBGEError("BGE tokenizer returned invalid input_ids")
        values = [int(value) for value in input_ids]
        if not values:
            raise LocalBGEError("BGE tokenizer returned an empty input")
        return values

    def _tokenize_unbounded(self, text: str) -> tuple[dict[str, Any], int]:
        """Tokenize one document with specials and without truncation."""

        if not isinstance(text, str) or not text.strip():
            raise LocalBGEError("BGE document text must be a non-empty string")
        encoded = self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_ids = self._input_ids_from_encoded(encoded)
        # The caller decides whether a long document is rejected or
        # partitioned.  The tokenizer itself never silently truncates.
        return encoded, len(input_ids)

    def _tokenize(self, text: str) -> tuple[dict[str, Any], int]:
        """Tokenize a strict single input and reject over-limit sequences."""

        encoded, token_count = self._tokenize_unbounded(text)
        if token_count > self.max_input_tokens:
            raise BGEInputTooLongError(
                token_count=token_count,
                max_input_tokens=self.max_input_tokens,
            )
        return encoded, token_count

    def _tokenize_body_ids(self, text: str) -> tuple[list[int], int]:
        """Return all body ids and the full specials-inclusive count."""

        if not isinstance(text, str) or not text.strip():
            raise LocalBGEError("BGE document text must be a non-empty string")
        body_encoded = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )
        body_ids = self._input_ids_from_encoded(body_encoded)
        builder = getattr(self.tokenizer, "build_inputs_with_special_tokens", None)
        if not callable(builder):
            raise LocalBGEError(
                "BGE tokenizer cannot build the pinned CLS/SEP sequence"
            )
        expected_ids = [int(value) for value in builder(body_ids)]
        full_count = len(expected_ids)
        if len(expected_ids) != len(body_ids) + 2:
            raise LocalBGEError(
                "BGE tokenizer special-token contract is not exactly CLS/SEP"
            )
        return body_ids, full_count

    def _chunk_body_ids(self, body_ids: Sequence[int]) -> list[list[int]]:
        """Partition all body ids into fixed, non-overlapping windows."""

        if not self._is_chunked:
            raise LocalBGEError("body chunking is unavailable under the reject policy")
        if not body_ids:
            raise LocalBGEError("BGE chunking requires at least one body token")
        chunks = [
            [int(value) for value in body_ids[start : start + self.chunk_length]]
            for start in range(0, len(body_ids), self.chunk_stride)
        ]
        flattened = [value for chunk in chunks for value in chunk]
        if flattened != [int(value) for value in body_ids]:
            raise LocalBGEError("BGE chunking would drop or duplicate body tokens")
        if any(len(chunk) > self.chunk_length for chunk in chunks):
            raise LocalBGEError("BGE chunk exceeds the fixed body-token length")
        return chunks

    def _prepare_chunk(self, body_ids: Sequence[int]) -> tuple[dict[str, Any], int]:
        """Build a specials-inclusive, model-ready tensor for one chunk."""

        builder = getattr(self.tokenizer, "build_inputs_with_special_tokens", None)
        prepare = getattr(self.tokenizer, "prepare_for_model", None)
        if not callable(builder) or not callable(prepare):
            raise LocalBGEError("BGE tokenizer lacks the chunk preparation API")
        body = [int(value) for value in body_ids]
        expected_ids = [int(value) for value in builder(body)]
        if len(expected_ids) != len(body) + 2:
            raise LocalBGEError("BGE chunk does not have exactly CLS and SEP")
        if len(expected_ids) > self.max_input_tokens:
            raise LocalBGEError("BGE chunk preparation exceeded the model limit")
        encoded = prepare(
            body,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=True,
            return_token_type_ids=True,
            return_tensors="pt",
        )
        # ``prepare_for_model`` in the pinned Transformers release returns a
        # one-dimensional tensor for one sequence, whereas the model contract
        # requires an explicit batch axis.  Do this locally and retain every
        # token; no padding or truncation is introduced.
        for name in ("input_ids", "attention_mask", "token_type_ids"):
            value = encoded.get(name)
            if value is not None and getattr(value, "ndim", None) == 1:
                encoded[name] = value.unsqueeze(0)
        actual_ids = self._input_ids_from_encoded(encoded)
        if actual_ids != expected_ids:
            raise LocalBGEError("BGE chunk preparation changed token ids")
        return encoded, len(actual_ids)

    @property
    def _is_chunked(self) -> bool:
        return self.long_document_policy in {
            LONG_DOCUMENT_POLICY_CHUNKED_V1,
            LONG_DOCUMENT_POLICY_CHUNK_MEAN_W3,
        }

    def count_tokens(self, text: str) -> int:
        """Count tokenizer tokens including CLS/SEP without model execution."""

        if self._is_chunked:
            _body_ids, token_count = self._tokenize_body_ids(text)
            return token_count
        _encoded, token_count = self._tokenize(text)
        return token_count

    def _embed_encoded(
        self, encoded: Mapping[str, Any], token_count: int
    ) -> tuple[list[float], dict[str, Any]]:
        """Run one CLS pooling pass and normalize that vector exactly once."""

        with self._torch.inference_mode():
            outputs = self.model(**encoded)
            hidden = outputs.last_hidden_state[:, 0, :].to(
                device=self.device, dtype=self._torch.float32
            )
            norm = self._torch.sqrt(self._torch.sum(hidden * hidden, dim=-1))
            if not bool(self._torch.isfinite(norm).all().item()) or bool(
                (norm <= 0).any().item()
            ):
                raise LocalBGEError("BGE CLS vector has a zero or non-finite norm")
            normalized = hidden / norm.unsqueeze(-1)
            # ``tolist`` avoids NumPy conversion, which is important in the
            # current Torch/NumPy ABI environment.
            values = [float(value) for value in normalized[0].detach().cpu().tolist()]
        if len(values) != self.output_dimensionality or not all(
            math.isfinite(value) for value in values
        ):
            raise LocalBGEError("BGE output is not a finite 384-dimensional vector")
        observed_norm = math.sqrt(math.fsum(value * value for value in values))
        if abs(observed_norm - 1.0) > 1e-4:
            raise LocalBGEError("BGE per-document vector is not unit-normalized")
        return values, {
            "token_count_including_specials": token_count,
            "dimension": len(values),
            "l2_norm": observed_norm,
        }

    @staticmethod
    def _weighted_l2_mean(
        vectors: Sequence[Sequence[float]], weights: Sequence[int]
    ) -> tuple[list[float], float]:
        """Token-weight chunk vectors, then normalize the document vector."""

        if not vectors or len(vectors) != len(weights):
            raise LocalBGEError("BGE chunk vectors and weights must be non-empty and aligned")
        dimension = len(vectors[0])
        if dimension <= 0 or any(len(vector) != dimension for vector in vectors):
            raise LocalBGEError("BGE chunk vectors have inconsistent dimensions")
        if any(isinstance(weight, bool) or int(weight) <= 0 for weight in weights):
            raise LocalBGEError("BGE chunk weights must be positive token counts")
        total_weight = math.fsum(float(weight) for weight in weights)
        mean = [
            math.fsum(float(vector[index]) * float(weight) for vector, weight in zip(vectors, weights))
            / total_weight
            for index in range(dimension)
        ]
        if not all(math.isfinite(value) for value in mean):
            raise LocalBGEError("BGE weighted chunk mean contains non-finite values")
        norm = math.sqrt(math.fsum(value * value for value in mean))
        if not math.isfinite(norm) or norm <= 0.0:
            raise LocalBGEError("BGE weighted chunk mean has a zero or non-finite norm")
        normalized = [value / norm for value in mean]
        observed_norm = math.sqrt(math.fsum(value * value for value in normalized))
        if abs(observed_norm - 1.0) > 1e-4:
            raise LocalBGEError("BGE weighted document vector is not unit-normalized")
        return normalized, observed_norm

    def _embed_chunked_text(
        self, text: str
    ) -> tuple[list[float], dict[str, Any]]:
        body_ids, full_token_count = self._tokenize_body_ids(text)
        chunks = self._chunk_body_ids(body_ids)
        if len(body_ids) <= self.chunk_length:
            # Preserve byte-for-byte model inputs and floating-point behavior
            # for every document that already fits the original adapter.
            encoded, token_count = self._tokenize(text)
            vector, metadata = self._embed_encoded(encoded, token_count)
            metadata.update(
                {
                    "long_document_policy": self.long_document_policy,
                    "chunking_version": CHUNKING_VERSION,
                    "chunk_count": 1,
                    "chunk_body_token_counts": [len(body_ids)],
                    "chunk_token_counts_including_specials": [token_count],
                    "chunk_weights": [
                        1
                        if self.chunk_weighting == CHUNK_WEIGHTING_EQUAL
                        else len(body_ids)
                    ],
                    "chunk_weighting": self.chunk_weighting,
                    "document_token_count_including_specials": full_token_count,
                }
            )
            return vector, metadata

        vectors: list[list[float]] = []
        chunk_metadata: list[dict[str, Any]] = []
        weights: list[int] = []
        for body_chunk in chunks:
            encoded, token_count = self._prepare_chunk(body_chunk)
            vector, metadata = self._embed_encoded(encoded, token_count)
            vectors.append(vector)
            chunk_metadata.append(metadata)
            weights.append(
                1
                if self.chunk_weighting == CHUNK_WEIGHTING_EQUAL
                else len(body_chunk)
            )
        vector, document_norm = self._weighted_l2_mean(vectors, weights)
        return vector, {
            "token_count_including_specials": full_token_count,
            "document_token_count_including_specials": full_token_count,
            "dimension": len(vector),
            "l2_norm": document_norm,
            "long_document_policy": self.long_document_policy,
            "chunking_version": CHUNKING_VERSION,
            "chunk_count": len(chunks),
            "chunk_body_token_counts": [len(chunk) for chunk in chunks],
            "chunk_token_counts_including_specials": [
                item["token_count_including_specials"] for item in chunk_metadata
            ],
            "chunk_weights": weights,
            "chunk_weighting": self.chunk_weighting,
            "chunk_vector_l2_norms": [item["l2_norm"] for item in chunk_metadata],
        }

    def embed_text_with_metadata(self, text: str) -> tuple[list[float], dict[str, Any]]:
        if self._is_chunked:
            return self._embed_chunked_text(text)
        encoded, token_count = self._tokenize(text)
        return self._embed_encoded(encoded, token_count)

    def embed_documents_with_metadata(
        self, texts: Sequence[str]
    ) -> tuple[list[float], list[dict[str, Any]]]:
        if not texts:
            raise LocalBGEError("BGE document aggregation requires at least one document")
        vectors: list[list[float]] = []
        metadata: list[dict[str, Any]] = []
        for text in texts:
            vector, item_metadata = self.embed_text_with_metadata(str(text))
            vectors.append(vector)
            metadata.append(item_metadata)
        mean = [
            math.fsum(vector[index] for vector in vectors) / len(vectors)
            for index in range(self.output_dimensionality)
        ]
        if not all(math.isfinite(value) for value in mean):
            raise LocalBGEError("BGE document mean contains non-finite values")
        return mean, metadata

    def embed_documents(self, texts: Sequence[str]) -> list[float]:
        values, _metadata = self.embed_documents_with_metadata(texts)
        return values

    def _documents(self, instance: Instance) -> list[str]:
        profile = stocknet_public_view_profile(instance)
        documents = [str(document.text) for document in instance.text_docs]
        assert_stocknet_public_text_safe(documents, profile=profile)
        return documents

    def cache_identity(self, instance: Instance) -> dict[str, Any]:
        settings = dict(self._settings)
        options = {
            "backend": BACKEND_ID,
            "backend_version": self.backend_version,
            "backend_source_sha256": self._source_sha256,
            "model_revision": self.model_revision,
            "model_sha256": self.model_sha256,
            "torch_version": self.torch_version,
            "tokenizer_revision": self.tokenizer_revision,
            "tokenizer_sha256": self.tokenizer_sha256,
            "model_config_sha256": self._binding.config_sha256,
            "pooling_config_sha256": self._binding.pooling_config_sha256,
            "manifest_sha256": self.manifest_sha256,
            "settings_sha256": content_digest(settings),
            "safetensors_wheel_sha256": self._safetensors_wheel_sha256,
            "settings": settings,
        }
        if self._is_chunked:
            options.update(
                {
                    "encoder_family": self.encoder_family,
                    "long_document_policy": self.long_document_policy,
                    "chunking_version": CHUNKING_VERSION,
                    "chunk_length": self.chunk_length,
                    "chunk_stride": self.chunk_stride,
                    "chunk_weighting": self.chunk_weighting,
                    "chunk_special_tokens": CHUNK_SPECIAL_TOKENS,
                    "chunk_vector_normalization": CHUNK_VECTOR_NORMALIZATION,
                    "chunk_document_normalization": CHUNK_DOCUMENT_NORMALIZATION,
                }
            )
        options.update(stocknet_profile_cache_options(instance))
        return extraction_identity(
            extractor="embeddings_local_cpu",
            provider="local_transformers",
            model=MODEL_ID,
            prompt_version=None,
            prompt_template=(
                "local_bge_cpu_chunk_mean_w3_v1"
                if self.long_document_policy == LONG_DOCUMENT_POLICY_CHUNK_MEAN_W3
                else "local_bge_cpu_chunked_v1"
                if self._is_chunked
                else "local_bge_cpu_v1"
            ),
            schema=None,
            schema_version=self.schema_version,
            temperature=None,
            num_predict=None,
            documents=self._documents(instance),
            options=options,
        )

    def cache_key(self, instance: Instance) -> str:
        return content_digest(self.cache_identity(instance))

    def _feature_payload(self, vector: Sequence[float]) -> dict[str, float]:
        return {
            f"embedding_{index:04d}": float(value)
            for index, value in enumerate(vector)
        }

    def extract(self, instance: Instance) -> ExtractionRecord:
        identity = self.cache_identity(instance)
        key = content_digest(identity)
        if self.cache_store is not None:
            entry = self.cache_store.load_entry(key)
            if entry is not None:
                if not entry.parse_ok:
                    raise LocalBGEError("local BGE cache contains a failed extraction")
                self.cache_store.note_extractor_id(entry, self.extractor_id)
                return ExtractionRecord(
                    instance_id=instance.instance_id,
                    extractor_id=self.extractor_id,
                    representation_kind=self.representation_kind,
                    schema_version=self.schema_version,
                    features=dict(entry.payload),
                    raw_output_optional=None,
                    parse_ok=True,
                    cache_key=entry.key,
                )

        import time

        started = time.perf_counter()
        vector, item_metadata = self.embed_documents_with_metadata(
            self._documents(instance)
        )
        elapsed = time.perf_counter() - started
        payload = self._feature_payload(vector)
        if self.cache_store is not None:
            cache_metadata = {
                "backend": BACKEND_ID,
                "backend_version": self.backend_version,
                "model": MODEL_ID,
                "model_revision": self.model_revision,
                "model_sha256": self.model_sha256,
                "torch_version": self.torch_version,
                "transformers_version": self.transformers_version,
                "tokenizers_version": self.tokenizers_version,
                "tokenizer_revision": self.tokenizer_revision,
                "tokenizer_sha256": self.tokenizer_sha256,
                "settings_sha256": self.settings_sha256,
                "safetensors_wheel_sha256": self._safetensors_wheel_sha256,
                "backend_source_sha256": self._source_sha256,
                "document_count": len(item_metadata),
                "token_counts_including_specials": [
                    item["token_count_including_specials"]
                    for item in item_metadata
                ],
                "preprocessing": "none_inference_only",
                "status": "ok",
            }
            if self._is_chunked:
                cache_metadata.update(
                    {
                        "encoder_family": self.encoder_family,
                        "long_document_policy": self.long_document_policy,
                        "chunking_version": CHUNKING_VERSION,
                        "chunk_length": self.chunk_length,
                        "chunk_stride": self.chunk_stride,
                        "chunk_weighting": self.chunk_weighting,
                        "chunk_special_tokens": CHUNK_SPECIAL_TOKENS,
                        "chunk_vector_normalization": CHUNK_VECTOR_NORMALIZATION,
                        "chunk_document_normalization": CHUNK_DOCUMENT_NORMALIZATION,
                        "chunk_counts": [
                            item["chunk_count"] for item in item_metadata
                        ],
                    }
                )
            self.cache_store.store_entry(
                CacheEntry(
                    key=key,
                    extractor_ids=[self.extractor_id],
                    identity=identity,
                    raw_output=None,
                    payload=payload,
                    parse_ok=True,
                    elapsed_seconds=elapsed,
                    metadata=cache_metadata,
                )
            )
        return ExtractionRecord(
            instance_id=instance.instance_id,
            extractor_id=self.extractor_id,
            representation_kind=self.representation_kind,
            schema_version=self.schema_version,
            features=payload,
            raw_output_optional=None,
            parse_ok=True,
            cache_key=key,
        )


def build_local_bge_cpu_extractor(
    config: Mapping[str, Any], *, cache_store: CacheStore | None = None
) -> LocalBGESmallCPUExtractor:
    """Build the standalone local adapter from its dedicated config."""

    if str(config.get("extractor")) != "embeddings_local_cpu":
        raise LocalBGEError("local BGE config must set extractor=embeddings_local_cpu")
    return LocalBGESmallCPUExtractor(
        extractor_id=str(config["extractor_id"]),
        schema_version=str(config.get("schema_version", "demandshift_inventory_v1")),
        model_path=str(config["model_path"]),
        manifest_path=str(config["manifest_path"]),
        model_revision=str(config.get("model_revision", MODEL_REVISION)),
        tokenizer_revision=str(
            config.get("tokenizer_revision", TOKENIZER_REVISION)
        ),
        output_dimensionality=int(config.get("output_dimensionality", OUTPUT_DIMENSION)),
        max_input_tokens=int(config.get("max_input_tokens", MAX_INPUT_TOKENS)),
        truncation_policy=str(config.get("truncation_policy", "reject")),
        truncation_side=str(config.get("truncation_side", "right")),
        long_document_policy=str(
            config.get("long_document_policy", LONG_DOCUMENT_POLICY_REJECT)
        ),
        chunk_length=int(config.get("chunk_length", CHUNK_LENGTH)),
        chunk_stride=int(config.get("chunk_stride", CHUNK_STRIDE)),
        chunk_weighting=str(config.get("chunk_weighting", CHUNK_WEIGHTING)),
        encoder_family=str(config.get("encoder_family", ENCODER_FAMILY)),
        pooling_type=str(config.get("pooling_type", "CLS")),
        normalize_embeddings=bool(config.get("normalize_embeddings", True)),
        document_aggregation=str(config.get("document_aggregation", "mean")),
        post_document_mean_normalization=bool(
            config.get("post_document_mean_normalization", False)
        ),
        threads=int(config.get("threads", 2)),
        safetensors_version=str(
            config.get("safetensors_version", SAFETENSORS_VERSION)
        ),
        dependency_manifest_path=config.get("dependency_manifest_path"),
        cache_store=cache_store,
    )


__all__ = [
    "BGEInputTooLongError",
    "LocalBGEError",
    "LocalBGESmallCPUExtractor",
    "build_local_bge_cpu_extractor",
]
