"""Hosted embedding baseline with caching."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import importlib.metadata
import math
from pathlib import Path
from typing import Any

from textpredopt.harness.schemas import Instance
from textpredopt.representations.cache import (
    CacheEntry,
    CacheStore,
    content_digest,
    extraction_identity,
)
from textpredopt.representations.hosted import (
    HostedResponseError,
    create_hosted_client,
    redact_endpoint_url,
)
from textpredopt.representations.interface import CachedHostedExtractor
from textpredopt.representations.prompt_core import DOCUMENT_PLACEHOLDERS
from textpredopt.representations.stocknet_public_view import (
    assert_stocknet_public_text_safe,
    stocknet_profile_cache_options,
    stocknet_public_view_profile,
)


_RECEIPT_FIELDS = (
    "receipt_type",
    "verified",
    "served_model_name",
    "huggingface_revision",
    "tokenizer_revision",
    "tokenizer_sha256",
    "vllm_version",
    "endpoint",
    "runner",
    "pooler_task",
    "pooling_type",
    "use_activation",
    "max_model_len",
    "max_embed_len",
    "output_dimension",
    "observed_at",
)


@dataclass(frozen=True)
class LocalTokenizerBinding:
    """A tokenizer loaded from one locally hashed file.

    Strict embedding extraction accepts this binding rather than an arbitrary
    tokenizer object.  The path, revision, and bytes digest are retained so a
    deployment receipt can bind the tokenizer used for the preflight.  Strict
    bindings retain the installed ``tokenizers`` distribution version so a
    runtime upgrade cannot replay a cache entry created under a different
    preflight implementation; legacy bindings may leave that field empty.
    """

    tokenizer: Any
    path: Path
    revision: str
    sha256: str
    tokenizers_version: str = ""


def _tokenizer_file_path(path: str | Path) -> Path:
    """Resolve the local tokenizer artifact without interpreting URLs."""

    raw_path = str(path).strip()
    if not raw_path or "://" in raw_path:
        raise ValueError(
            "strict embedding tokenizer_path must be a local filesystem path"
        )
    candidate = Path(raw_path).expanduser()
    if candidate.is_dir():
        candidate = candidate / "tokenizer.json"
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise ValueError(
            "strict embedding tokenizer_path must name an existing local file"
        ) from exc
    if not resolved.is_file():
        raise ValueError(
            "strict embedding tokenizer_path must name a local tokenizer file"
        )
    if resolved.name != "tokenizer.json":
        raise ValueError(
            "strict embedding tokenizer_path must name the receipt-bound tokenizer.json"
        )
    return resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _installed_tokenizers_version() -> str:
    """Return the installed tokenizers distribution version or fail closed."""

    try:
        version = importlib.metadata.version("tokenizers")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ValueError(
            "strict embedding runtime requires an installed tokenizers distribution"
        ) from exc
    normalized = str(version).strip()
    if not normalized:
        raise ValueError(
            "strict embedding runtime could not determine the tokenizers version"
        )
    return normalized


def _load_tokenizer_json(path: Path, *, revision: str) -> Any:
    """Load only the receipt-bound tokenizer.json with truncation disabled."""

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:  # pragma: no cover - dependency is optional.
        raise ValueError(
            "strict embedding runtime requires local tokenizers support"
        ) from exc
    try:
        tokenizer = Tokenizer.from_file(str(path))
        # The receipt-bound JSON is the sole tokenizer input.  Explicitly turn
        # off any serialized truncation so preflight counts the full request.
        no_truncation = getattr(tokenizer, "no_truncation", None)
        if callable(no_truncation):
            no_truncation()
        return tokenizer
    except Exception as exc:  # noqa: BLE001 - provider-independent local loader.
        raise ValueError(
            "strict embedding tokenizer.json load failed locally; no network fallback is allowed"
        ) from exc


def load_local_tokenizer(
    path: str | Path,
    *,
    revision: str,
    expected_sha256: str,
) -> LocalTokenizerBinding:
    """Load and hash a pinned local tokenizer without any network fallback."""

    tokenizer_path = _tokenizer_file_path(path)
    normalized_revision = str(revision).strip()
    if not normalized_revision or normalized_revision.upper().startswith(
        ("PENDING", "UNVERIFIED")
    ):
        raise ValueError("strict embedding tokenizer requires a pinned revision")
    normalized_sha256 = str(expected_sha256).strip().lower()
    if len(normalized_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in normalized_sha256
    ):
        raise ValueError("strict embedding tokenizer requires a SHA-256 file digest")
    actual_sha256 = _sha256_file(tokenizer_path)
    if actual_sha256 != normalized_sha256:
        raise ValueError(
            "strict embedding tokenizer file hash does not match tokenizer_sha256"
        )
    tokenizer = _load_tokenizer_json(
        tokenizer_path,
        revision=normalized_revision,
    )
    return LocalTokenizerBinding(
        tokenizer=tokenizer,
        path=tokenizer_path,
        revision=normalized_revision,
        sha256=actual_sha256,
        tokenizers_version=_installed_tokenizers_version(),
    )


class HostedEmbeddingExtractor(CachedHostedExtractor):
    """Embed instance documents with an auditable runtime contract.

    Legacy configurations retain their historical request and cache behavior.
    A strict runtime profile is opt-in and requires a pinned model/tokenizer,
    explicit pooling and normalization settings, a verified deployment
    receipt, and a tokenizer preflight before any provider call.
    """

    representation_kind = "dense_embedding"
    # The vector already lives in the record's features; repeating it as raw
    # output would double the size of every extraction artifact.
    record_raw_output = False

    def __init__(
        self,
        *,
        extractor_id: str,
        schema_version: str,
        provider: str,
        model: str,
        output_dimensionality: int | None,
        document_aggregation: str = "concat",
        max_retries: int,
        timeout_seconds: int | None,
        request_interval_seconds: float | None,
        retry_base_seconds: float | None,
        retry_max_seconds: float | None,
        cache_store: CacheStore,
        client: Any | None = None,
        supports_dimensions: bool | None = None,
        truncate_embeddings: bool | None = None,
        model_revision: str | None = None,
        tokenizer_revision: str | None = None,
        max_input_tokens: int | None = None,
        truncation_policy: str | None = None,
        truncation_side: str | None = None,
        pooling_type: str | None = None,
        normalize_embeddings: bool | None = None,
        post_document_mean_normalization: bool = False,
        runtime_settings: Mapping[str, Any] | None = None,
        deployment_receipt: Mapping[str, Any] | None = None,
        tokenizer: Any | None = None,
        tokenizer_path: str | Path | None = None,
        tokenizer_sha256: str | None = None,
        token_counter: Callable[[str], int] | None = None,
        normalization_tolerance: float = 1e-4,
        strict_runtime: bool = False,
    ) -> None:
        self.extractor_id = extractor_id
        self.schema_version = schema_version
        self.provider = provider
        self.model = model
        if output_dimensionality is not None and int(output_dimensionality) <= 0:
            raise ValueError("output_dimensionality must be positive when provided")
        self.output_dimensionality = (
            None if output_dimensionality is None else int(output_dimensionality)
        )
        if document_aggregation not in {"concat", "mean"}:
            raise ValueError("document_aggregation must be 'concat' or 'mean'")
        self.document_aggregation = document_aggregation
        self.supports_dimensions = (
            None if supports_dimensions is None else bool(supports_dimensions)
        )
        self.truncate_embeddings = truncate_embeddings
        self.model_revision = (
            None if model_revision is None else str(model_revision).strip()
        ) or None
        self.tokenizer_revision = (
            None
            if tokenizer_revision is None
            else str(tokenizer_revision).strip()
        ) or None
        if max_input_tokens is not None:
            if (
                isinstance(max_input_tokens, bool)
                or int(max_input_tokens) != max_input_tokens
            ):
                raise ValueError("max_input_tokens must be an integer when provided")
            if int(max_input_tokens) <= 0:
                raise ValueError("max_input_tokens must be positive when provided")
        self.max_input_tokens = (
            None if max_input_tokens is None else int(max_input_tokens)
        )
        self._truncation_policy_declared = truncation_policy is not None
        self.truncation_policy = (
            "legacy"
            if truncation_policy is None and not strict_runtime
            else (
                "reject"
                if truncation_policy is None
                else str(truncation_policy).strip()
            )
        )
        if self.truncation_policy not in {"legacy", "reject"}:
            raise ValueError("truncation_policy must be 'legacy' or 'reject'")
        self.truncation_side = (
            None if truncation_side is None else str(truncation_side).strip().lower()
        )
        if self.truncation_side is not None and self.truncation_side not in {
            "left",
            "right",
        }:
            raise ValueError("truncation_side must be 'left' or 'right'")
        self.pooling_type = (
            None if pooling_type is None else str(pooling_type).strip().upper()
        )
        self.normalize_embeddings = (
            None
            if normalize_embeddings is None
            else bool(normalize_embeddings)
        )
        self.post_document_mean_normalization = bool(
            post_document_mean_normalization
        )
        if (
            not math.isfinite(float(normalization_tolerance))
            or float(normalization_tolerance) <= 0.0
        ):
            raise ValueError("normalization_tolerance must be finite and positive")
        self.normalization_tolerance = float(normalization_tolerance)
        self.runtime_settings = dict(runtime_settings or {})
        self.deployment_receipt = (
            None
            if deployment_receipt is None
            else dict(deployment_receipt)
        )
        self.strict_runtime = bool(strict_runtime)
        self._tokenizer_binding_verified = False
        self.tokenizer_path: str | None = None
        self.tokenizer_sha256: str | None = None
        self.tokenizers_version: str | None = None
        if isinstance(tokenizer, LocalTokenizerBinding):
            bound_path = _tokenizer_file_path(tokenizer.path)
            actual_sha256 = _sha256_file(bound_path)
            if actual_sha256 != str(tokenizer.sha256).strip().lower():
                raise ValueError(
                    "local tokenizer binding no longer matches its file hash"
                )
            if self.tokenizer_revision != tokenizer.revision:
                raise ValueError(
                    "local tokenizer binding revision does not match tokenizer_revision"
                )
            if tokenizer_path is not None:
                configured_path = _tokenizer_file_path(tokenizer_path)
                if configured_path != bound_path:
                    raise ValueError(
                        "local tokenizer binding path does not match tokenizer_path"
                    )
            if tokenizer_sha256 is not None:
                configured_sha256 = str(tokenizer_sha256).strip().lower()
                if configured_sha256 != actual_sha256:
                    raise ValueError(
                        "local tokenizer binding hash does not match tokenizer_sha256"
                    )
            bound_tokenizers_version = str(tokenizer.tokenizers_version).strip()
            if self.strict_runtime and not bound_tokenizers_version:
                raise ValueError(
                    "local tokenizer binding requires tokenizers_version"
                )
            self.tokenizer = tokenizer.tokenizer
            self.tokenizer_path = str(bound_path)
            self.tokenizer_sha256 = actual_sha256
            self.tokenizers_version = bound_tokenizers_version or None
            self._tokenizer_binding_verified = True
        else:
            self.tokenizer = tokenizer
            self.tokenizer_path = (
                None if tokenizer_path is None else str(tokenizer_path)
            )
            self.tokenizer_sha256 = (
                None
                if tokenizer_sha256 is None
                else str(tokenizer_sha256).strip().lower()
            )
        self.token_counter = token_counter
        if self.strict_runtime and self.token_counter is not None:
            raise ValueError(
                "strict embedding runtime requires a locally loaded tokenizer, not token_counter"
            )
        self.max_retries = max_retries
        self.timeout_seconds = timeout_seconds
        self.request_interval_seconds = request_interval_seconds
        self.retry_base_seconds = retry_base_seconds
        self.retry_max_seconds = retry_max_seconds
        self.cache_store = cache_store
        # A lazily-created client may discover deployment capabilities from
        # the environment.  Do not let that discovery change the request
        # identity after a cache lookup; only an explicitly injected client
        # can contribute a capability that was already fixed at construction.
        self._client_injected = client is not None
        self.client = client
        self._validate_runtime_contract()

    @staticmethod
    def _receipt_summary(receipt: Mapping[str, Any] | None) -> dict[str, Any]:
        """Keep the bounded deployment receipt that enters metadata and keys."""

        if receipt is None:
            return {}
        summary: dict[str, Any] = {}
        for field in _RECEIPT_FIELDS:
            if field not in receipt:
                continue
            value = receipt[field]
            if field == "endpoint":
                value = redact_endpoint_url(value)
            elif isinstance(value, float):
                if not math.isfinite(value):
                    raise ValueError(f"deployment_receipt.{field} must be finite")
            elif not isinstance(value, (str, int, bool)) and value is not None:
                value = str(value)
            summary[field] = value
        return summary

    def _deployment_receipt_digest(self) -> str | None:
        summary = self._receipt_summary(self.deployment_receipt)
        return None if not summary else content_digest(summary)

    def _validate_runtime_contract(self) -> None:
        """Validate the opt-in strict profile before a provider can be called."""

        if not self.strict_runtime:
            return
        if self.output_dimensionality != 384:
            raise ValueError(
                "strict embedding runtime requires output_dimensionality=384"
            )
        if not self.model_revision:
            raise ValueError("strict embedding runtime requires model_revision")
        if self.model_revision.upper().startswith(("PENDING", "UNVERIFIED")):
            raise ValueError("strict embedding runtime requires a pinned model revision")
        if not self.tokenizer_revision:
            raise ValueError("strict embedding runtime requires tokenizer_revision")
        if self.tokenizer_revision.upper().startswith(("PENDING", "UNVERIFIED")):
            raise ValueError(
                "strict embedding runtime requires a verified tokenizer revision"
            )
        if not self._tokenizer_binding_verified:
            raise ValueError(
                "strict embedding runtime requires a locally loaded tokenizer binding"
            )
        if not self.tokenizer_sha256:
            raise ValueError(
                "strict embedding runtime requires tokenizer_sha256"
            )
        if not self.tokenizers_version:
            raise ValueError(
                "strict embedding runtime requires tokenizers_version"
            )
        if self.max_input_tokens is None:
            raise ValueError(
                "strict embedding runtime requires max_input_tokens"
            )
        if self.truncation_policy != "reject":
            raise ValueError(
                "strict embedding runtime requires truncation_policy='reject'"
            )
        if self.truncation_side is None:
            raise ValueError("strict embedding runtime requires truncation_side")
        if self.pooling_type is None:
            raise ValueError("strict embedding runtime requires pooling_type")
        if self.normalize_embeddings is None:
            raise ValueError(
                "strict embedding runtime requires explicit normalize_embeddings"
            )
        runtime_expectations = {
            "runner": "pooling",
            "task": "embed",
            "pooling_type": self.pooling_type,
            "use_activation": self.normalize_embeddings,
            "max_model_len": self.max_input_tokens,
            "max_embed_len": self.max_input_tokens,
        }
        for field, expected in runtime_expectations.items():
            if field not in self.runtime_settings:
                continue
            observed = self.runtime_settings[field]
            if field in {"max_model_len", "max_embed_len"}:
                try:
                    observed_is_integer = (
                        not isinstance(observed, bool)
                        and int(observed) == observed
                    )
                except (TypeError, ValueError, OverflowError):
                    observed_is_integer = False
                if not observed_is_integer:
                    raise ValueError(
                        f"runtime_settings.{field} must be an integer"
                    )
                if int(observed) < int(expected):
                    raise ValueError(
                        f"runtime_settings.{field} is below max_input_tokens"
                    )
                continue
            if field == "pooling_type":
                observed = str(observed).upper()
            elif field in {"runner", "task"}:
                observed = str(observed).lower()
                expected = str(expected).lower()
            if observed != expected:
                raise ValueError(
                    f"runtime_settings.{field} does not match strict settings"
                )
        if self.deployment_receipt is None:
            raise ValueError(
                "strict embedding runtime requires a verified deployment receipt"
            )
        receipt = self.deployment_receipt
        required = set(_RECEIPT_FIELDS)
        missing = sorted(field for field in required if field not in receipt)
        if missing:
            raise ValueError(
                "deployment receipt is missing required fields: "
                + ", ".join(missing)
            )
        if receipt.get("receipt_type") != "vllm_embedding_deployment_v1":
            raise ValueError(
                "deployment receipt must be vllm_embedding_deployment_v1"
            )
        if receipt.get("verified") is not True:
            raise ValueError("deployment receipt must set verified=true")
        if str(receipt.get("served_model_name")) != self.model:
            raise ValueError("deployment receipt model does not match extractor model")
        if str(receipt.get("huggingface_revision")) != self.model_revision:
            raise ValueError(
                "deployment receipt revision does not match model_revision"
            )
        if str(receipt.get("tokenizer_revision")) != self.tokenizer_revision:
            raise ValueError(
                "deployment receipt tokenizer revision does not match tokenizer_revision"
            )
        if str(receipt.get("tokenizer_sha256", "")).lower() != self.tokenizer_sha256:
            raise ValueError(
                "deployment receipt tokenizer_sha256 does not match local tokenizer"
            )
        if not str(receipt.get("vllm_version", "")).strip():
            raise ValueError("deployment receipt requires vllm_version")
        if not str(receipt.get("endpoint", "")).strip():
            raise ValueError("deployment receipt requires endpoint")
        if not str(receipt.get("observed_at", "")).strip():
            raise ValueError("deployment receipt requires observed_at")
        if str(receipt.get("runner")).lower() != "pooling":
            raise ValueError("deployment receipt runner must be pooling")
        task = receipt.get("pooler_task")
        if str(task).lower() != "embed":
            raise ValueError("deployment receipt pooler_task must be embed")
        if str(receipt.get("pooling_type")).upper() != self.pooling_type:
            raise ValueError(
                "deployment receipt pooling_type does not match extractor settings"
            )
        if bool(receipt.get("use_activation")) != self.normalize_embeddings:
            raise ValueError(
                "deployment receipt use_activation does not match normalization"
        )
        for field in ("max_model_len", "max_embed_len", "output_dimension"):
            value = receipt[field]
            try:
                value_is_integer = (
                    not isinstance(value, bool) and int(value) == value
                )
            except (TypeError, ValueError, OverflowError):
                value_is_integer = False
            if not value_is_integer:
                raise ValueError(f"deployment receipt {field} must be an integer")
        if int(receipt["max_model_len"]) < self.max_input_tokens:
            raise ValueError("deployment max_model_len is below max_input_tokens")
        if int(receipt["max_embed_len"]) < self.max_input_tokens:
            raise ValueError("deployment max_embed_len is below max_input_tokens")
        if int(receipt["output_dimension"]) != self.output_dimensionality:
            raise ValueError(
                "deployment receipt output_dimension does not match extractor"
            )

    def _count_tokens(self, text: str) -> int:
        """Count untruncated input tokens using a verified local tokenizer."""

        if self.token_counter is not None:
            try:
                raw_count = self.token_counter(text)
            except Exception as exc:  # noqa: BLE001 - tokenizer is an external adapter.
                raise HostedResponseError(
                    "Tokenizer preflight failed",
                    reason="tokenizer_error",
                    metadata={"error_type": type(exc).__name__},
                ) from exc
            if isinstance(raw_count, bool) or not isinstance(raw_count, int):
                raise HostedResponseError(
                    "Tokenizer preflight returned a non-integer count",
                    reason="tokenizer_error",
                )
            count = raw_count
        elif self.tokenizer is not None:
            try:
                # Low-level ``tokenizers.Tokenizer`` adapters can expose both
                # ``encode`` and ``__call__``.  The latter does not promise the
                # Hugging Face tokenizer keyword contract, so prefer the
                # stable low-level API; wrappers that only provide ``__call__``
                # retain the fallback below.
                if hasattr(self.tokenizer, "encode"):
                    encoded = self.tokenizer.encode(
                        text,
                        add_special_tokens=True,
                    )
                elif callable(self.tokenizer):
                    encoded = self.tokenizer(
                        text,
                        add_special_tokens=True,
                        truncation=False,
                    )
                else:
                    raise TypeError("tokenizer has no callable or encode interface")
            except Exception as exc:  # noqa: BLE001 - tokenizer is an external adapter.
                raise HostedResponseError(
                    "Tokenizer preflight failed",
                    reason="tokenizer_error",
                    metadata={"error_type": type(exc).__name__},
                ) from exc
            if isinstance(encoded, Mapping):
                encoded = encoded.get("input_ids")
            if hasattr(encoded, "ids"):
                encoded = encoded.ids
            if (
                isinstance(encoded, Sequence)
                and encoded
                and isinstance(encoded[0], Sequence)
                and not isinstance(encoded[0], (str, bytes, bytearray))
            ):
                encoded = encoded[0]
            if not isinstance(encoded, Sequence) or isinstance(
                encoded, (str, bytes, bytearray)
            ):
                raise HostedResponseError(
                    "Tokenizer preflight returned no input_ids",
                    reason="tokenizer_error",
                )
            count = len(encoded)
        else:
            raise HostedResponseError(
                "Strict embedding runtime has no verified tokenizer preflight",
                reason="tokenizer_unverified",
                metadata={"tokenizer_revision": self.tokenizer_revision},
            )
        if count < 0:
            raise HostedResponseError(
                "Tokenizer preflight returned a negative count",
                reason="tokenizer_error",
            )
        return int(count)

    def _validate_input_texts(self, texts: Sequence[str]) -> None:
        """Reject over-limit inputs before any hosted embedding request."""

        if self.max_input_tokens is None or self.truncation_policy == "legacy":
            return
        for index, text in enumerate(texts):
            token_count = self._count_tokens(text)
            if token_count > self.max_input_tokens:
                raise HostedResponseError(
                    "Embedding input exceeds the registered token limit",
                    reason="input_too_long",
                    metadata={
                        "document_index": index,
                        "token_count": token_count,
                        "max_input_tokens": self.max_input_tokens,
                        "truncation_policy": self.truncation_policy,
                        "truncation_side": self.truncation_side,
                        "tokenizer_revision": self.tokenizer_revision,
                    },
                )

    def _runtime_identity_options(self) -> dict[str, Any]:
        """Return settings that must participate in a new runtime cache key."""

        options: dict[str, Any] = {}
        values = {
            "model_revision": self.model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "tokenizer_sha256": self.tokenizer_sha256,
            "max_input_tokens": self.max_input_tokens,
            "truncation_side": self.truncation_side,
            "pooling_type": self.pooling_type,
            "normalize_embeddings": self.normalize_embeddings,
        }
        if self.strict_runtime:
            values["tokenizers_version"] = self.tokenizers_version
        if self.normalize_embeddings is True:
            values["normalization_tolerance"] = self.normalization_tolerance
        if (
            self.document_aggregation == "mean"
            or self.post_document_mean_normalization
            or self.strict_runtime
        ):
            values["post_document_mean_normalization"] = (
                self.post_document_mean_normalization
            )
        if self.strict_runtime:
            values["strict_runtime"] = True
        if self._truncation_policy_declared or self.strict_runtime:
            values["truncation_policy"] = self.truncation_policy
        for name, value in values.items():
            if value is not None:
                options[name] = value
        if self.runtime_settings:
            options["runtime_settings"] = dict(self.runtime_settings)
        receipt_digest = self._deployment_receipt_digest()
        if receipt_digest is not None:
            options["deployment_receipt_sha256"] = receipt_digest
        return options

    def _client(self) -> Any:
        if self.client is None:
            self.client = create_hosted_client(
                self.provider,
                max_retries=self.max_retries,
                timeout_seconds=self.timeout_seconds,
                request_interval_seconds=self.request_interval_seconds,
                retry_base_seconds=self.retry_base_seconds,
                retry_max_seconds=self.retry_max_seconds,
                truncate_embeddings=self.truncate_embeddings,
                **(
                    {}
                    if self.supports_dimensions is None
                    else {"supports_dimensions": self.supports_dimensions}
                ),
            )
        return self.client

    def _requested_dimensions(self) -> int | None:
        # Native Ollama and the usual vLLM-compatible embedding endpoint do not
        # accept OpenAI's ``dimensions`` parameter.  Their configured dimension
        # is therefore an expectation/recording field, while providers that
        # support projection receive it in the request and are checked below.
        if self.output_dimensionality is None:
            return None
        provider = self.provider.lower()
        if provider == "ollama" or provider in {
            "vllm",
            "vllm_openai",
            "vllm-openai",
            "openai_compatible",
            "openai-compatible",
        }:
            # vLLM deployments differ: the common endpoint ignores OpenAI's
            # projection parameter, while some compatible servers advertise
            # support for it.  An explicit config value is stable before and
            # after lazy client construction, so it cannot change the cache key
            # between lookup and request.  Injected clients remain useful in
            # tests and local adapters when they declare the capability.
            if self.supports_dimensions is True:
                return self.output_dimensionality
            if (
                self.supports_dimensions is None
                and self._client_injected
                and self.client is not None
            ):
                if bool(getattr(self.client, "supports_dimensions", False)):
                    return self.output_dimensionality
            return None
        if (
            self._client_injected
            and self.client is not None
            and hasattr(self.client, "supports_dimensions")
        ):
            if not bool(getattr(self.client, "supports_dimensions")):
                return None
        return self.output_dimensionality

    def _expected_dimensions(self) -> int | None:
        """Return the dimension accepted by the representation parser.

        A compatible embedding endpoint may not implement OpenAI's optional
        ``dimensions`` request parameter.  The configured endpoint dimension
        remains an invariant of the arm, so validate it after the response
        even when projection was not requested.  Native Ollama likewise has no
        projection request, but a configured dimension is still a contract and
        a mismatch must fail closed.
        """

        requested = self._requested_dimensions()
        if requested is not None:
            return requested
        if self.provider.lower() in {
            "ollama",
            "vllm",
            "vllm_openai",
            "vllm-openai",
            "openai_compatible",
            "openai-compatible",
        }:
            return self.output_dimensionality
        return None

    @staticmethod
    def _render_input(document_texts: Sequence[str]) -> str:
        """Return the exact string handed to the embedding endpoint."""

        return " ".join(document_texts)

    def _text(self, instance: Instance) -> str:
        return self._render_input(self._document_texts(instance))

    @staticmethod
    def _document_texts(instance: Instance) -> list[str]:
        profile = stocknet_public_view_profile(instance)
        texts = [str(doc.text) for doc in instance.text_docs]
        assert_stocknet_public_text_safe(texts, profile=profile)
        return texts

    def prompt_template(self) -> str:
        """Return the input formatting with placeholders for the documents.

        An embedding call carries no instructions, so what a prompt template is
        for a JSON arm, the input formatting is here: the separator between
        documents, and any instruction prefix a later revision introduces.
        """

        return self._render_input(DOCUMENT_PLACEHOLDERS)

    def cache_identity(self, instance: Instance) -> dict[str, Any]:
        documents = (
            [self._text(instance)]
            if self.document_aggregation == "concat"
            else self._document_texts(instance)
        )
        options: dict[str, Any] = {
            "output_dimensionality": self._requested_dimensions(),
        }
        # Preserve the historical concat identity exactly.  The aggregation
        # choice is part of every new mean-aggregation key, preventing a
        # concatenated vector from being replayed as a mean of per-document
        # vectors.
        if self.document_aggregation != "concat" or self.provider.lower() in {
            "vllm",
            "vllm_openai",
            "vllm-openai",
            "openai_compatible",
            "openai-compatible",
        }:
            options["document_aggregation"] = self.document_aggregation
            options["configured_output_dimensionality"] = self.output_dimensionality
            options["supports_dimensions"] = self.supports_dimensions
        options.update(self._runtime_identity_options())
        options.update(stocknet_profile_cache_options(instance))
        return extraction_identity(
            extractor="embeddings",
            provider=self.provider,
            model=self.model,
            prompt_version=None,
            prompt_template=self.prompt_template(),
            schema=self.json_schema,
            schema_version=self.schema_version,
            temperature=None,
            num_predict=None,
            documents=documents,
            options=options,
        )

    def call_model(self, instance: Instance) -> Any:
        texts = (
            [self._text(instance)]
            if self.document_aggregation == "concat"
            else self._document_texts(instance)
        )
        self._validate_input_texts(texts)
        client = self._client()
        requested = self._requested_dimensions()
        if self.document_aggregation == "concat":
            return client.embed(
                text=texts[0],
                model=self.model,
                output_dimensionality=requested,
            )
        vectors: list[list[float]] = []
        for document_index, text in enumerate(texts):
            vector = client.embed(
                text=text,
                model=self.model,
                output_dimensionality=requested,
            )
            if not isinstance(vector, Sequence) or isinstance(
                vector, (str, bytes, bytearray)
            ):
                raise HostedResponseError(
                    "Embedding provider returned no per-document vectors",
                    reason="missing_embedding",
                )
            try:
                values = [float(item) for item in vector]
            except (TypeError, ValueError, OverflowError) as exc:
                raise HostedResponseError(
                    "Per-document embedding vectors contain non-numeric values",
                    reason="invalid_embedding",
                ) from exc
            if not values or not all(math.isfinite(item) for item in values):
                raise HostedResponseError(
                    "Per-document embedding vectors contain non-finite values",
                    reason="invalid_embedding",
                )
            expected = self._expected_dimensions()
            if expected is not None and len(values) != expected:
                raise HostedResponseError(
                    "Per-document embedding vector has the wrong dimension",
                    reason="invalid_embedding",
                    metadata={
                        "document_index": document_index,
                        "expected_dimension": expected,
                        "actual_dimension": len(values),
                    },
                )
            if self.normalize_embeddings is True:
                norm = math.sqrt(math.fsum(value * value for value in values))
                if not math.isfinite(norm) or norm <= 0.0:
                    raise HostedResponseError(
                        "Normalized embedding vector has a zero or non-finite norm",
                        reason="invalid_embedding",
                        metadata={
                            "document_index": document_index,
                            "norm": norm,
                            "normalization_tolerance": self.normalization_tolerance,
                        },
                    )
                if abs(norm - 1.0) > self.normalization_tolerance:
                    raise HostedResponseError(
                        "Embedding vector is not unit-normalized as registered",
                        reason="invalid_embedding",
                        metadata={
                            "document_index": document_index,
                            "norm": norm,
                            "normalization_tolerance": self.normalization_tolerance,
                        },
                    )
            vectors.append(values)
        if not vectors:
            raise HostedResponseError(
                "Embedding provider returned no per-document vectors",
                reason="missing_embedding",
            )
        lengths = {len(vector) for vector in vectors}
        if len(lengths) != 1 or not next(iter(lengths), 0):
            raise HostedResponseError(
                "Per-document embedding vectors have inconsistent dimensions",
                reason="invalid_embedding",
                metadata={"dimensions": sorted(lengths)},
            )
        mean_vector = [
            math.fsum(vector[index] for vector in vectors) / len(vectors)
            for index in range(next(iter(lengths)))
        ]
        if not self.post_document_mean_normalization:
            return mean_vector
        norm_squared = math.fsum(value * value for value in mean_vector)
        norm = math.sqrt(norm_squared)
        if not math.isfinite(norm) or norm <= 0.0:
            raise HostedResponseError(
                "Cannot L2-normalize a zero or non-finite document mean",
                reason="invalid_embedding",
            )
        return [value / norm for value in mean_vector]

    def parse_output(self, raw_output: Any) -> tuple[dict[str, Any], bool]:
        if not isinstance(raw_output, Sequence) or isinstance(
            raw_output, (str, bytes, bytearray)
        ):
            if self.strict_runtime:
                raise HostedResponseError(
                    "Embedding provider returned no vector",
                    reason="missing_embedding",
                )
            return {}, False
        try:
            values = [float(value) for value in raw_output]
        except (TypeError, ValueError, OverflowError):
            if self.strict_runtime:
                raise HostedResponseError(
                    "Embedding provider returned a non-numeric vector",
                    reason="invalid_embedding",
                )
            return {}, False
        if not values or not all(math.isfinite(value) for value in values):
            if self.strict_runtime:
                raise HostedResponseError(
                    "Embedding provider returned a non-finite vector",
                    reason="invalid_embedding",
                )
            return {}, False
        expected = self._expected_dimensions()
        if expected is not None and len(values) != expected:
            if self.strict_runtime:
                raise HostedResponseError(
                    "Embedding provider returned a vector with the wrong dimension",
                    reason="invalid_embedding",
                    metadata={
                        "expected_dimension": expected,
                        "actual_dimension": len(values),
                    },
                )
            # Preserve a stable feature shape while refusing to treat the
            # wrong dimensionality as a successful representation.
            return {
                f"embedding_{index:04d}": 0.0 for index in range(expected)
            }, False
        if self.normalize_embeddings is True and (
            self.document_aggregation == "concat"
            or self.post_document_mean_normalization
        ):
            norm = math.sqrt(math.fsum(value * value for value in values))
            if not math.isfinite(norm) or norm <= 0.0:
                raise HostedResponseError(
                    "Normalized embedding vector has a zero or non-finite norm",
                    reason="invalid_embedding",
                    metadata={
                        "norm": norm,
                        "normalization_tolerance": self.normalization_tolerance,
                    },
                )
            if abs(norm - 1.0) > self.normalization_tolerance:
                raise HostedResponseError(
                    "Embedding vector is not unit-normalized as registered",
                    reason="invalid_embedding",
                    metadata={
                        "norm": norm,
                        "normalization_tolerance": self.normalization_tolerance,
                    },
                )
        return (
            {
                f"embedding_{index:04d}": value
                for index, value in enumerate(values)
            },
            True,
        )

    def model_error_payload(
        self, error: HostedResponseError
    ) -> tuple[dict[str, Any], bool]:
        """Raise strict failures instead of materializing neutral vectors."""

        if self.strict_runtime:
            raise error
        expected = self._expected_dimensions()
        if expected is None:
            return {}, False
        return {
            f"embedding_{index:04d}": 0.0 for index in range(expected)
        }, False

    def cache_entry(self, instance: Instance) -> CacheEntry:
        """Reject previously cached strict failures rather than replaying them."""

        if self.strict_runtime:
            key = self.cache_key(instance)
            entry = self.cache_store.load_entry(key)
            if entry is not None:
                if not entry.parse_ok:
                    raise HostedResponseError(
                        "Strict embedding cache contains a failed extraction",
                        reason="cached_embedding_failure",
                        metadata={
                            "cache_key": key,
                            "error_reason": entry.metadata.get("error_reason"),
                        },
                    )
                self.cache_store.note_extractor_id(entry, self.extractor_id)
                return entry
        return super().cache_entry(instance)

    def cache_metadata(
        self,
        instance: Instance,
        *,
        raw_output: Any,
        payload: dict[str, Any],
        parse_ok: bool,
    ) -> dict[str, Any]:
        actual_dimension = (
            len(raw_output)
            if isinstance(raw_output, Sequence)
            and not isinstance(raw_output, (str, bytes, bytearray))
            else None
        )
        metadata = {
            "provider": self.provider,
            "model": self.model,
            "model_revision": self.model_revision,
            "tokenizer_revision": self.tokenizer_revision,
            "tokenizer_sha256": self.tokenizer_sha256,
            "tokenizers_version": self.tokenizers_version,
            "aggregation": self.document_aggregation,
            "model_token_pooling": self.pooling_type,
            "model_embedding_normalization": self.normalize_embeddings,
            "post_document_mean_normalization": (
                self.post_document_mean_normalization
            ),
            "document_count": len(instance.text_docs),
            "input_chars": sum(len(doc.text) for doc in instance.text_docs),
            "rendered_input_chars": len(self._text(instance)),
            "configured_output_dimensionality": self.output_dimensionality,
            "requested_output_dimensionality": self._requested_dimensions(),
            "max_input_tokens": self.max_input_tokens,
            "truncation_policy": self.truncation_policy,
            "truncation_side": self.truncation_side,
            "strict_runtime": self.strict_runtime,
            "normalization_tolerance": self.normalization_tolerance,
            "output_dimensionality": actual_dimension,
            "preprocessing": "none_inference_only",
            "parse_ok": bool(parse_ok),
            "feature_count": len(payload),
        }
        if self.runtime_settings:
            metadata["runtime_settings"] = dict(self.runtime_settings)
        receipt_summary = self._receipt_summary(self.deployment_receipt)
        if receipt_summary:
            metadata["deployment_receipt"] = receipt_summary
            metadata["deployment_receipt_sha256"] = content_digest(receipt_summary)
        client = self.client
        if client is not None:
            endpoint_kind = getattr(client, "endpoint_kind", None)
            endpoint_base_url = getattr(client, "base_url", None)
            if endpoint_kind is not None:
                metadata["endpoint_kind"] = str(endpoint_kind)
            if endpoint_base_url is not None:
                metadata["endpoint_base_url"] = redact_endpoint_url(endpoint_base_url)
        for name in ("max_retries", "timeout_seconds", "request_interval_seconds"):
            value = getattr(self, name, None)
            if value is not None:
                metadata[name] = value
        return metadata
