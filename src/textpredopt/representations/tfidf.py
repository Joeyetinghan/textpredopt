"""Deterministic numpy TF-IDF baseline."""

from __future__ import annotations

import math
import re
from collections import Counter

from textpredopt.harness.schemas import ExtractionRecord, Instance
from textpredopt.representations.cache import content_digest
from textpredopt.representations.interface import BaseExtractor
from textpredopt.representations.stocknet_public_view import (
    assert_stocknet_public_text_safe,
    stocknet_profile_cache_options,
    stocknet_public_view_profile,
)

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _ngrams(tokens: list[str], ngram_range: tuple[int, int]) -> list[str]:
    grams: list[str] = []
    for n in range(ngram_range[0], ngram_range[1] + 1):
        for index in range(0, max(0, len(tokens) - n + 1)):
            grams.append("_".join(tokens[index : index + n]))
    return grams


class TfidfExtractor(BaseExtractor):
    representation_kind = "tfidf"

    def __init__(
        self,
        *,
        extractor_id: str,
        schema_version: str,
        max_features: int,
        ngram_range: tuple[int, int],
    ) -> None:
        self.extractor_id = extractor_id
        self.schema_version = schema_version
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vocabulary: list[str] = []
        self.idf: dict[str, float] = {}

    @staticmethod
    def _texts(instance: Instance) -> list[str]:
        profile = stocknet_public_view_profile(instance)
        texts = [str(doc.text) for doc in instance.text_docs]
        assert_stocknet_public_text_safe(texts, profile=profile)
        return texts

    def fit(self, instances: list[Instance]) -> None:
        doc_freq: Counter[str] = Counter()
        term_freq: Counter[str] = Counter()
        for instance in instances:
            text = " ".join(self._texts(instance))
            grams = _ngrams(_tokenize(text), self.ngram_range)
            doc_freq.update(set(grams))
            term_freq.update(grams)
        ranked_terms = sorted(doc_freq, key=lambda term: (-doc_freq[term], -term_freq[term], term))
        self.vocabulary = ranked_terms[: self.max_features]
        total_docs = max(1, len(instances))
        self.idf = {
            term: math.log((1 + total_docs) / (1 + doc_freq[term])) + 1.0 for term in self.vocabulary
        }

    def extract(self, instance: Instance) -> ExtractionRecord:
        texts = self._texts(instance)
        counts = Counter(_ngrams(_tokenize(" ".join(texts)), self.ngram_range))
        total = max(1, sum(counts.values()))
        features = {
            f"tfidf::{term}": float((counts[term] / total) * self.idf[term])
            for term in self.vocabulary
            if counts[term] > 0
        }
        cache_key = f"{self.extractor_id}:{instance.instance_id}"
        profile_options = stocknet_profile_cache_options(instance)
        if profile_options:
            # This is a record identity rather than a persistent feature
            # cache, but binding it to the same public view prevents a raw
            # and transformed run from sharing a misleading key.
            cache_key += ":" + content_digest(
                {
                    "documents": texts,
                    "view": profile_options["stocknet_public_view_profile"],
                }
            )
        return ExtractionRecord(
            instance_id=instance.instance_id,
            extractor_id=self.extractor_id,
            representation_kind=self.representation_kind,
            schema_version=self.schema_version,
            features=features,
            raw_output_optional=None,
            parse_ok=True,
            cache_key=cache_key,
        )
