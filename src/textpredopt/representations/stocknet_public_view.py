"""Shared boundary helpers for the StockNet public text view.

The data provider transforms documents once, before any representation sees
them.  This module lets text arms validate and identify that same immutable
view without keeping the private HMAC secret or reversible mapping.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.representations.stocknet_pseudonymization import (
    CONTRACT,
    RawIdentifierLeakageError,
    scan_payload_for_raw_identifiers,
)
from textpredopt.representations.stocknet_pseudonymization_v2 import (
    CONTRACT as CONTRACT_V2,
)

PROFILE_METADATA_KEY = "stocknet_pseudonymization_profile"
_PROFILE_FIELDS = frozenset(
    {
        "contract",
        "version",
        "origin_id",
        "salt_id",
        "mapping_digest",
        "train_fit_digest",
    }
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_SUPPORTED_PROFILE_CONTRACTS = frozenset({CONTRACT, CONTRACT_V2})


def stocknet_public_view_profile(instance: Instance) -> dict[str, str] | None:
    """Return the canonical provider-supplied profile, or ``None`` for raw data.

    The function rejects partial or conflicting profiles.  A partially tagged
    batch is ambiguous about which representation contract was used and must
    not silently share a cache entry with either a raw or transformed view.
    """

    profiles: list[Mapping[str, Any] | None] = []
    for document in instance.text_docs:
        raw = document.metadata.get(PROFILE_METADATA_KEY)
        profiles.append(raw if isinstance(raw, Mapping) else None)
        if raw is not None and not isinstance(raw, Mapping):
            raise ValueError("StockNet public-view profile must be a mapping")

    present = [profile is not None for profile in profiles]
    if not any(present):
        return None
    if not all(present):
        raise ValueError("StockNet public-view profile must be present on every document")

    canonical: dict[str, str] | None = None
    for raw in profiles:
        assert raw is not None
        if set(raw) != _PROFILE_FIELDS:
            raise ValueError("StockNet public-view profile has unexpected fields")
        profile = {str(key): str(value) for key, value in raw.items()}
        if profile["contract"] not in _SUPPORTED_PROFILE_CONTRACTS:
            raise ValueError("unsupported StockNet pseudonymization profile contract")
        if not profile["version"].strip() or not profile["origin_id"].strip():
            raise ValueError("StockNet public-view profile is missing its version or origin")
        if not profile["salt_id"].strip():
            raise ValueError("StockNet public-view profile requires a non-empty salt_id")
        for digest_field in ("mapping_digest", "train_fit_digest"):
            if not _SHA256_RE.fullmatch(profile[digest_field]):
                raise ValueError(
                    f"StockNet public-view profile {digest_field} must be a SHA-256 digest"
                )
        if canonical is None:
            canonical = profile
        elif profile != canonical:
            raise ValueError("StockNet documents have conflicting public-view profiles")
    assert canonical is not None
    return canonical


def assert_stocknet_public_text_safe(
    value: str | Sequence[str] | Sequence[TextDocument],
    *,
    profile: Mapping[str, str] | None,
) -> None:
    """Reject recognizable raw identifiers in text from a profiled view.

    The provider performs the stronger train-map-aware check while the private
    mapping is in scope.  Representation boundaries repeat the public scanner
    against the exact strings they are about to use, catching post-provider
    edits such as an accidentally reintroduced cashtag, date, username or URL.
    """

    if profile is None:
        return
    if isinstance(value, str):
        payload: Any = value
    else:
        payload = [item.text if isinstance(item, TextDocument) else str(item) for item in value]
    scan_payload_for_raw_identifiers(payload, raise_on_violation=True)


def assert_stocknet_private_routing_ids_absent(
    documents: Sequence[Mapping[str, Any]],
    *,
    private_ids: Sequence[str],
) -> None:
    """Reject private StockNet join IDs in the final model-facing documents.

    The provider has the train-fitted ticker map and performs the strongest
    scan.  Direct prediction also knows the private response-routing IDs, so
    it can catch a post-provider mutation that reintroduces a bare ticker even
    when that ticker was not available to the public date/cashtag scanner.
    Only complete token matches are rejected; opaque ``<TICKER:...>`` values
    do not match their private source ticker.
    """

    surfaces: list[str] = []
    for index, document in enumerate(documents):
        if not isinstance(document, Mapping):
            raise TypeError(f"documents[{index}] must be a mapping")
        for value in document.values():
            if isinstance(value, str):
                surfaces.append(value)

    for private_id in private_ids:
        if not isinstance(private_id, str) or not private_id.strip():
            raise TypeError("private routing IDs must be non-empty strings")
        surface = private_id.strip()
        if surface.startswith("$"):
            surface = surface[1:]
        if not surface:
            continue
        pattern = re.compile(
            rf"(?<![A-Za-z0-9])\$?{re.escape(surface)}(?![A-Za-z0-9])",
            flags=re.IGNORECASE,
        )
        if any(pattern.search(text) for text in surfaces):
            raise RawIdentifierLeakageError(
                "StockNet final direct documents contain a private routing identifier"
            )


def stocknet_profile_cache_options(instance: Instance) -> dict[str, Any]:
    """Return cache-key options for the view, preserving raw legacy identities."""

    profile = stocknet_public_view_profile(instance)
    if profile is None:
        return {}
    return {"stocknet_public_view_profile": profile}


__all__ = [
    "PROFILE_METADATA_KEY",
    "assert_stocknet_public_text_safe",
    "stocknet_profile_cache_options",
    "stocknet_public_view_profile",
]
