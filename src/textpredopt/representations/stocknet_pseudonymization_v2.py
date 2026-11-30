"""Version 2 StockNet pseudonymization contract.

Version 1 remains available for historical artifacts.  This contract keeps
explicit ``$TICKER`` surfaces separate from bare names and converts any bare
alias shared by multiple securities to the fixed unknown ticker marker.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from textpredopt.representations import stocknet_pseudonymization as _v1


CONTRACT_ID = "stocknet_origin_pseudonymization"
CONTRACT_VERSION = "v2"
CONTRACT = f"{CONTRACT_ID}_{CONTRACT_VERSION}"


def _safe_error(message: str) -> _v1.StockNetPseudonymizationError:
    return _v1.StockNetPseudonymizationError(message)


def _sequence_values(value: Any) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return list(value)
    return [value]


def _nested_aliases(value: Mapping[str, Any]) -> list[Any]:
    output: list[Any] = []
    for key in ("aliases", "alias", "company", "company_name", "name", "surfaces"):
        if key not in value:
            continue
        nested = value[key]
        output.extend(_sequence_values(nested))
    return output


def _lexicon_pairs(
    lexicon: Mapping[str, Any] | Sequence[str] | None,
) -> list[tuple[str, str]]:
    """Parse supported lexicon shapes without collapsing cashtags into aliases."""

    if lexicon is None:
        return []
    rows: list[tuple[str, str]] = []

    def add(ticker_value: Any, surfaces: Iterable[Any]) -> None:
        ticker = _v1._normalize_ticker(str(ticker_value))
        if not ticker or not _v1._looks_like_ticker(ticker):
            raise _safe_error("StockNet v2 ticker lexicon entry is invalid")
        rows.append((ticker, ticker))
        for surface_value in surfaces:
            if isinstance(surface_value, Mapping):
                for nested_key in ("alias", "name", "company", "surface", "value"):
                    if nested_key in surface_value:
                        surface = str(surface_value[nested_key]).strip()
                        if surface:
                            rows.append((ticker, surface))
            elif isinstance(surface_value, Sequence) and not isinstance(
                surface_value, (str, bytes, bytearray)
            ):
                for nested in surface_value:
                    surface = str(nested).strip()
                    if surface:
                        rows.append((ticker, surface))
            else:
                surface = str(surface_value).strip()
                if surface:
                    rows.append((ticker, surface))

    if isinstance(lexicon, Mapping):
        for raw_key, raw_value in lexicon.items():
            key = str(raw_key).strip()
            if isinstance(raw_value, Mapping):
                add(key, _nested_aliases(raw_value))
            elif _v1._is_probable_ticker_key(key):
                add(key, _sequence_values(raw_value))
            elif isinstance(raw_value, str) and _v1._looks_like_ticker(raw_value):
                add(raw_value, [key])
            elif isinstance(raw_value, Sequence) and not isinstance(
                raw_value, (str, bytes, bytearray)
            ):
                raise _safe_error("StockNet v2 ticker lexicon shape is ambiguous")
            else:
                raise _safe_error("StockNet v2 ticker lexicon shape is invalid")
    elif isinstance(lexicon, Sequence) and not isinstance(
        lexicon, (str, bytes, bytearray)
    ):
        for item in lexicon:
            add(item, [])
    else:
        raise _safe_error("StockNet v2 ticker lexicon must be a mapping or sequence")
    return rows


class StockNetOriginPseudonymizerV2(_v1.StockNetOriginPseudonymizer):
    """Train-fitted v2 map with explicit cashtag and ambiguous-alias handling."""

    contract = CONTRACT
    version = CONTRACT_VERSION

    def __init__(
        self,
        origin_id: str | None = None,
        secret: str | bytes | bytearray | None = None,
        *,
        origin: str | None = None,
        salt: str | bytes | bytearray | None = None,
        hmac_key: str | bytes | bytearray | None = None,
        origin_salt: str | bytes | bytearray | None = None,
        salt_id: str | None = None,
        ticker_lexicon: Mapping[str, Any] | Sequence[str] | None = None,
        ticker_aliases: Mapping[str, Any] | Sequence[str] | None = None,
        lexicon: Mapping[str, Any] | Sequence[str] | None = None,
        company_aliases: Mapping[str, Any] | Sequence[str] | None = None,
        aliases: Mapping[str, Any] | Sequence[str] | None = None,
        unknown_policy: str = _v1.UNKNOWN_POLICY,
        hmac_digest_chars: int = 24,
    ) -> None:
        # Let v1 initialize secret/safety state, then replace its alias maps
        # with v2 maps assembled without lossy cashtag normalization.
        super().__init__(
            origin_id,
            secret,
            origin=origin,
            salt=salt,
            hmac_key=hmac_key,
            origin_salt=origin_salt,
            salt_id=salt_id,
            ticker_lexicon=None,
            company_aliases=None,
            unknown_policy=unknown_policy,
            hmac_digest_chars=hmac_digest_chars,
        )
        if ticker_lexicon is None:
            ticker_lexicon = ticker_aliases if ticker_aliases is not None else lexicon
        if company_aliases is None:
            company_aliases = aliases

        bare_candidates: dict[str, set[str]] = {}
        cashtag_candidates: dict[str, set[str]] = {}
        for source in (ticker_lexicon, company_aliases):
            for ticker, surface in _lexicon_pairs(source):
                normalized = _v1._normalize_alias(surface)
                if not normalized:
                    continue
                if normalized.startswith("$"):
                    key = _v1._normalize_ticker(normalized)
                    cashtag_candidates.setdefault(key, set()).add(ticker)
                else:
                    bare_candidates.setdefault(normalized, set()).add(ticker)

        self._ambiguous_aliases = {
            surface for surface, tickers in bare_candidates.items() if len(tickers) > 1
        }
        self._recognition_surfaces = {
            surface: next(iter(tickers))
            for surface, tickers in sorted(bare_candidates.items())
            if len(tickers) == 1
        }
        self._lexicon_surfaces = dict(self._recognition_surfaces)
        self._lexicon_by_ticker: dict[str, tuple[str, ...]] = {}
        surfaces_by_ticker: dict[str, set[str]] = {}
        for surface, ticker in self._recognition_surfaces.items():
            surfaces_by_ticker.setdefault(ticker, set()).add(surface)
        self._lexicon_by_ticker = {
            ticker: tuple(sorted(surfaces))
            for ticker, surfaces in sorted(surfaces_by_ticker.items())
        }
        self._ambiguous_cashtag_aliases = {
            surface for surface, tickers in cashtag_candidates.items() if len(tickers) > 1
        }
        self._configured_cashtag_aliases = {
            surface: next(iter(tickers))
            for surface, tickers in sorted(cashtag_candidates.items())
            if len(tickers) == 1
        }
        self._fitted_cashtag_aliases: dict[str, str] = {}

    def _pattern_for_surface(self, surface: str) -> re.Pattern[str]:
        """Compile v2 surfaces with normalized, variable internal whitespace."""

        pattern = self._surface_pattern_cache.get(surface)
        if pattern is None:
            escaped = re.escape(surface).replace(r"\ ", r"\s+")
            pattern = re.compile(
                rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])",
                flags=re.IGNORECASE,
            )
            self._surface_pattern_cache[surface] = pattern
        return pattern

    def _hmac_digest(self, kind: str, canonical: str) -> str:
        message = f"{CONTRACT}|{self.origin_id}|{kind}|{canonical}".encode("utf-8")
        return hmac.new(self._secret, message, hashlib.sha256).hexdigest()

    def _mark_bare_alias(self, surface: str, canonical: str) -> bool:
        normalized = _v1._normalize_alias(surface)
        if not normalized or normalized.startswith("$"):
            return False
        current = self._recognition_surfaces.get(normalized)
        if normalized in self._ambiguous_aliases or (current is not None and current != canonical):
            self._recognition_surfaces.pop(normalized, None)
            self._ambiguous_aliases.add(normalized)
            for identity_key in [
                key for key in self._surface_to_identity
                if key[0] == "ticker" and key[1] == normalized
            ]:
                self._surface_to_identity.pop(identity_key, None)
            return False
        self._recognition_surfaces[normalized] = canonical
        return True

    def _register_recognition_ticker(self, ticker: str) -> str:
        raw = str(ticker).strip()
        canonical = _v1._normalize_ticker(raw)
        if not canonical or not _v1._looks_like_ticker(canonical):
            raise _safe_error("StockNet v2 train ticker value is invalid")
        if raw.startswith("$"):
            surface = canonical
            configured = self._configured_cashtag_aliases.get(surface)
            if surface in self._ambiguous_cashtag_aliases:
                self._fitted_cashtag_aliases.pop(surface, None)
                return canonical
            bound = configured or canonical
            previous = self._fitted_cashtag_aliases.get(surface)
            if previous is not None and previous != bound:
                self._fitted_cashtag_aliases.pop(surface, None)
                self._ambiguous_cashtag_aliases.add(surface)
                return canonical
            self._fitted_cashtag_aliases[surface] = bound
            return bound
        self._mark_bare_alias(canonical, canonical)
        return canonical

    def _bind_surface(self, kind: str, surface: str, canonical: str) -> None:
        if kind == "ticker":
            raw = str(surface).strip()
            if raw.startswith("$"):
                key = _v1._normalize_ticker(raw)
                if key in self._ambiguous_cashtag_aliases:
                    return
                bound = self._fitted_cashtag_aliases.get(
                    key, self._configured_cashtag_aliases.get(key, _v1._normalize_ticker(canonical))
                )
                previous = self._fitted_cashtag_aliases.get(key)
                if previous is None:
                    self._fitted_cashtag_aliases[key] = bound
                elif previous != bound:
                    self._fitted_cashtag_aliases.pop(key, None)
                    self._ambiguous_cashtag_aliases.add(key)
                return
            normalized = _v1._normalize_alias(raw)
            if normalized in self._ambiguous_aliases:
                return
            current = self._recognition_surfaces.get(normalized)
            if current is not None and current != canonical:
                self._mark_bare_alias(raw, canonical)
                return
        try:
            super()._bind_surface(kind, surface, canonical)
        except _v1.AliasAmbiguityError as exc:
            raise _v1.AliasAmbiguityError(
                "ambiguous StockNet v2 train surface; raw value omitted"
            ) from None

    def _fit_record(self, record: Any, *, index: int) -> tuple[list[tuple[str, str, str]], list[str]]:
        split = self._record_split(record)
        if split is not None and split != _v1.FIT_SPLIT:
            raise _safe_error("StockNet v2 train fit received a non-train record")
        identities: list[tuple[str, str, str]] = []
        digest_leaves: list[str] = []
        ticker_values: list[str] = []
        alias_values: list[str] = []
        for text, _path, hint in _v1._iter_strings(record, path=f"train[{index}]"):
            digest_leaves.append(text)
            if hint in _v1._TICKER_KEYS:
                ticker_values.extend(
                    candidate.strip()
                    for candidate in re.split(r"[,;|]", text)
                    if candidate.strip()
                )
            if hint in _v1._ALIAS_KEYS:
                alias_values.append(text)
            identities.extend(self._fit_text_entities(text))
        for raw_ticker in ticker_values:
            canonical = self._register_recognition_ticker(raw_ticker)
            self._bind_surface("ticker", raw_ticker, canonical)
            self._fit_identity("ticker", canonical)
            identities.append(("ticker", canonical, raw_ticker))
            for alias in alias_values:
                if alias.strip() and not _v1._looks_like_ticker(alias):
                    if self._mark_bare_alias(alias, canonical):
                        self._bind_surface("ticker", alias, canonical)
                        self._fit_identity("ticker", canonical)
                        identities.append(("ticker", canonical, alias))
        return identities, digest_leaves

    def _replace_ambiguous_aliases(self, text: str) -> str:
        surfaces = sorted(self._ambiguous_aliases, key=lambda value: (-len(value), value))
        for surface in surfaces:
            # Alias normalization collapses internal whitespace. The v2
            # matcher therefore recognizes every spelling with the same
            # normalized surface, not only literal single spaces.
            pattern = self._pattern_for_surface(surface)

            def replace(match: re.Match[str]) -> str:
                before = text.rfind("<", 0, match.start())
                after = text.rfind(">", 0, match.start())
                if before > after:
                    return match.group(0)
                return _v1._UNKNOWN_TOKENS["ticker"]

            text = pattern.sub(replace, text)
        return text

    def _replace_cashtags(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            raw = match.group(0)
            surface = _v1._normalize_ticker(raw)
            if surface in self._ambiguous_cashtag_aliases:
                return _v1._UNKNOWN_TOKENS["ticker"]
            canonical = self._fitted_cashtag_aliases.get(
                surface, self._configured_cashtag_aliases.get(surface, surface)
            )
            return self._token_for_surface("ticker", raw, canonical)

        return _v1._CASHTAG_RE.sub(replace, text)

    def transform_text(self, text: str, *, split: str | None = None) -> str:
        self._require_fitted()
        if not isinstance(text, str):
            raise TypeError("transform_text expects a string")
        if split is not None and str(split).strip().casefold() not in _v1.SUPPORTED_SPLITS:
            raise ValueError("unsupported StockNet v2 split")
        transformed = self._replace_urls(text)
        transformed = self._replace_dates(transformed)
        transformed = self._replace_cashtags(transformed)
        transformed = self._replace_usernames(transformed)
        transformed = self._replace_ambiguous_aliases(transformed)
        transformed = self._replace_confirmed_tickers(transformed)
        transformed = self._replace_cashtags(transformed)
        return transformed

    def fit(self, train_records: Iterable[Any], **kwargs: Any) -> "StockNetOriginPseudonymizerV2":
        try:
            super().fit(train_records, **kwargs)
        except _v1.AliasAmbiguityError:
            raise _v1.AliasAmbiguityError(
                "ambiguous StockNet v2 train fit; raw value omitted"
            ) from None
        except _v1.PseudonymizationCollisionError:
            raise _v1.PseudonymizationCollisionError(
                "StockNet v2 opaque identifier collision"
            ) from None
        except _v1.StockNetPseudonymizationError:
            raise _safe_error("StockNet v2 train fit failed; raw value omitted") from None
        mapping_payload = {
            "contract": CONTRACT,
            "identity_mapping_digest": self._mapping_digest,
            "bare_alias_map_digest": _v1._sha256(sorted(self._recognition_surfaces.items())),
            "ambiguous_bare_alias_digest": _v1._sha256(sorted(self._ambiguous_aliases)),
            "configured_cashtag_map_digest": _v1._sha256(
                sorted(self._configured_cashtag_aliases.items())
            ),
            "cashtag_map_digest": _v1._sha256(sorted(self._fitted_cashtag_aliases.items())),
            "ambiguous_cashtag_digest": _v1._sha256(sorted(self._ambiguous_cashtag_aliases)),
        }
        self._mapping_digest = _v1._sha256(mapping_payload)
        self._counts["ambiguous_bare_aliases"] = len(self._ambiguous_aliases)
        self._counts["ambiguous_cashtag_aliases"] = len(self._ambiguous_cashtag_aliases)
        self._counts["fitted_cashtag_aliases"] = len(self._fitted_cashtag_aliases)
        return self

    @property
    def provenance(self) -> _v1.StockNetPseudonymizationProvenance:
        if not self._fitted:
            raise _safe_error("fit the StockNet v2 pseudonymizer before reading provenance")
        return _v1.StockNetPseudonymizationProvenance(
            contract=CONTRACT,
            version=CONTRACT_VERSION,
            origin_id=self.origin_id,
            salt_id=self.salt_id,
            mapping_digest=self._mapping_digest,
            train_fit_digest=self._train_fit_digest,
            fit_split=_v1.FIT_SPLIT,
            unknown_policy=_v1.UNKNOWN_POLICY,
            counts=dict(self._counts),
        )


def fit_stocknet_pseudonymizer_v2(
    train_records: Iterable[Any],
    *,
    origin_id: str,
    secret: str | bytes | bytearray,
    salt_id: str | None = None,
    ticker_lexicon: Mapping[str, Any] | Sequence[str] | None = None,
    company_aliases: Mapping[str, Any] | Sequence[str] | None = None,
) -> StockNetOriginPseudonymizerV2:
    return StockNetOriginPseudonymizerV2.fit_train(
        train_records,
        origin_id=origin_id,
        secret=secret,
        salt_id=salt_id,
        ticker_lexicon=ticker_lexicon,
        company_aliases=company_aliases,
    )


__all__ = [
    "CONTRACT",
    "CONTRACT_ID",
    "CONTRACT_VERSION",
    "StockNetOriginPseudonymizerV2",
    "fit_stocknet_pseudonymizer_v2",
]
