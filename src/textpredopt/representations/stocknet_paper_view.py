"""Build the paper's train-fitted, pseudonymized StockNet document view.

Tweet text is pseudonymized from training tweets only. Structured SKU rows, targets and
solver joins keep the original ticker, because Stock Direct copies each row identifier
into its reply (the archived first test request lists ``["AAPL"]``).
"""

from __future__ import annotations

import hmac
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from textpredopt.harness.schemas import Instance, TextDocument

from .stocknet_pseudonymization import (
    _CASHTAG_RE,
    _TICKER_RE,
    RawIdentifierLeakageError,
    StockNetOriginPseudonymizer,
    _mapping_add,
    _normalize_alias,
    _normalize_ticker,
)


class _PaperPseudonymizer(StockNetOriginPseudonymizer):
    """Preserve registered aliases, long foreign cashtags and fixed-point scrubbing."""

    def _canonical_ticker(self, value: str) -> str:
        ticker = _normalize_ticker(value)
        return self._lexicon_surfaces.get(_normalize_alias(ticker), ticker)

    def _register_recognition_ticker(self, ticker: str) -> str:
        canonical = self._canonical_ticker(ticker)
        if 12 < len(canonical) <= 15 and _TICKER_RE.fullmatch(canonical):
            _mapping_add(self._recognition_surfaces, canonical, canonical, kind="ticker")
            return canonical
        return super()._register_recognition_ticker(canonical)

    def _replace_cashtags(self, text: str) -> str:
        return _CASHTAG_RE.sub(
            lambda match: self._token_for_surface("ticker", match[0], self._canonical_ticker(match[0])), text
        )

    def transform_text(self, text: str, *, split: str | None = None) -> str:
        """Run the ordered replacements until no remaining identifier becomes visible."""
        transformed = super().transform_text(text, split=split)
        for _ in range(8):
            before = transformed
            transformed = self._replace_urls(transformed)
            transformed = self._replace_dates(transformed)
            transformed = self._replace_cashtags(transformed)
            transformed = self._replace_usernames(transformed)
            transformed = self._replace_confirmed_tickers(transformed)
            if transformed == before:
                return transformed
        raise RawIdentifierLeakageError("identifier_transform_did_not_reach_fixed_point")


def _ticker(row: Instance) -> str:
    sku, = row.structured_covariates["skus"]
    return str(sku["sku_id"])


def _within_budget(texts: list[tuple[TextDocument, str]], budget: int) -> list[tuple[TextDocument, str]]:
    """Drop the oldest tweets until the pseudonymized text fits the budget, keeping at least one."""
    if budget <= 0:
        raise ValueError("The text budget must be positive")
    kept = list(texts)
    total = sum(len(text) for _, text in kept)
    while len(kept) > 1 and total > budget:
        total -= len(kept[0][1])
        kept = kept[1:]
    return kept


def pseudonymize_origin(
    splits: Mapping[str, Sequence[Instance]], *, origin_id: str, secret: bytes, salt_id: str,
    ticker_lexicon: Mapping[str, Any], paper_clock: bool = False, max_text_characters: int | None = None,
) -> dict[str, list[Instance]]:
    """Fit from training tweets and pseudonymize tweet text and document IDs in every split.

    Structured SKU rows, targets and solver joins keep the original ticker. With
    ``max_text_characters``, the text budget applies to the pseudonymized tweets: the oldest
    tweets are dropped until the total length fits, at least one tweet is kept, and
    ``context.num_text_docs`` records the number of kept tweets.
    """
    training = [{"split": "train", "ticker": _ticker(row), "text": doc.text}
                for row in splits["train"] for doc in row.text_docs]
    pseudonymizer = _PaperPseudonymizer.fit_train(
        training, origin_id=origin_id, secret=secret, salt_id=salt_id, ticker_lexicon=ticker_lexicon,
    )
    provenance = pseudonymizer.public_provenance
    profile = {key: provenance[key] for key in
               ("contract", "version", "origin_id", "salt_id", "mapping_digest", "train_fit_digest")}

    public: dict[str, list[Instance]] = {}
    for split, rows in splits.items():
        public[split] = []
        for index, row in enumerate(rows):
            ticker = _ticker(row)
            texts = [(doc, pseudonymizer.transform_text(doc.text, split=split)) for doc in row.text_docs]
            if max_text_characters is not None:
                texts = _within_budget(texts, int(max_text_characters))
            documents = [TextDocument(
                doc_id=f"document-{position:04d}" if paper_clock else "document-" + hmac.digest(
                    secret, f"stocknet-document-v1:{doc.doc_id}".encode("utf-8"), "sha256"
                ).hex(),
                doc_type="tweet",
                text=text,
                metadata={"stocknet_pseudonymization_profile": profile,
                          "stocknet_public_asset_id": pseudonymizer.opaque_id("ticker", ticker)},
            ) for position, (doc, text) in enumerate(texts)]
            pseudonymizer.assert_payload_safe([doc.to_dict() for doc in documents])

            metadata = dict(row.optimization_metadata)
            day = metadata["target_date"]
            covariates = row.structured_covariates
            if max_text_characters is not None:
                covariates = {**covariates, "context": {**covariates["context"], "num_text_docs": len(documents)}}
            public[split].append(replace(
                row, instance_id=f"{origin_id}:{split}:{day}:{index:05d}", text_docs=documents,
                optimization_metadata=metadata, structured_covariates=covariates,
            ))
    return public
