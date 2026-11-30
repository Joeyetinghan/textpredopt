"""Origin-scoped, train-fitted pseudonymization for StockNet text.

This module is intentionally a small boundary object.  It does not know how a
StockNet provider builds an instance and it does not call a model.  Callers fit
one :class:`StockNetOriginPseudonymizer` on the training rows for an origin and
then reuse that frozen object for validation and test text.

The public representation contains no raw secret and no reversible mapping.
Known values are rendered as type-tagged HMAC identifiers, for example
``<TICKER:2b...>``.  Values that are recognized by the parser but were not
present in the training fit are rendered with a fixed type-specific unknown
marker.  This makes an accidental validation/test vocabulary fit observable
and keeps unknown handling independent of row order.

The implementation deliberately treats a bare ticker as an identifier only
when a ticker lexicon confirms it.  A word such as ``CAT`` or ``MO`` is common
English and must not become a stock identifier merely because it looks like a
ticker.  Cashtags are self-identifying and are therefore recognized by their
``$`` prefix.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, ClassVar, Final
from urllib.parse import urlsplit, urlunsplit


CONTRACT_ID: Final[str] = "stocknet_origin_pseudonymization"
CONTRACT_VERSION: Final[str] = "v1"
CONTRACT: Final[str] = f"{CONTRACT_ID}_{CONTRACT_VERSION}"
FIT_SPLIT: Final[str] = "train"
UNKNOWN_POLICY: Final[str] = "fixed"

# Public aliases are useful when a downstream manifest uses a more explicit
# name.  Keep one canonical value so a digest cannot vary with terminology.
STOCKNET_PSEUDONYMIZATION_CONTRACT: Final[str] = CONTRACT
STOCKNET_PSEUDONYMIZATION_VERSION: Final[str] = CONTRACT_VERSION

SUPPORTED_SPLITS: Final[frozenset[str]] = frozenset(
    {
        "train",
        "val",
        "validation",
        "test",
        "test_id",
        "test_ood_style",
        "test_ood_regime",
    }
)

_HEX = frozenset("0123456789abcdef")
_TICKER_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:[.-][A-Za-z0-9]+)*$")
_CASHTAG_RE = re.compile(
    r"(?<![A-Za-z0-9_$])\$[A-Za-z][A-Za-z0-9]*(?:[.-][A-Za-z0-9]+)*",
)
_USERNAME_RE = re.compile(r"(?<![A-Za-z0-9_.@])@[A-Za-z0-9_]{1,30}(?![A-Za-z0-9_])")
_URL_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9@])(?:https?://|www\.)[^\s<>\"']+",
)
_DATE_RE = re.compile(
    r"(?ix)(?<![0-9])(?:"
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"|\d{1,2}[-/]\d{1,2}[-/]\d{4}"
    r"|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
    r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,)?\s+\d{4}"
    r")(?=[^0-9]|$)",
)

# Mapping keys that often carry identifiers in provider payloads.  These are
# hints for fitting metadata; all string leaves are still searched for generic
# URLs, dates, usernames, and cashtags.
_TICKER_KEYS = frozenset(
    {
        "ticker",
        "symbol",
        "asset",
        "asset_id",
        "ticker_symbol",
        "cashtag",
        "stock",
    }
)
_ALIAS_KEYS = frozenset(
    {
        "alias",
        "aliases",
        "company",
        "company_name",
        "company_alias",
        "company_aliases",
        "issuer",
        "name",
    }
)
_SPLIT_KEYS = frozenset({"split", "dataset_split"})

_TYPE_TAGS: Final[dict[str, str]] = {
    "ticker": "TICKER",
    "username": "USERNAME",
    "url": "URL",
    "date": "DATE",
}
_UNKNOWN_TOKENS: Final[dict[str, str]] = {
    kind: f"<{tag}:UNKNOWN>" for kind, tag in _TYPE_TAGS.items()
}


class StockNetPseudonymizationError(ValueError):
    """Base class for fail-closed pseudonymization errors."""


class AliasAmbiguityError(StockNetPseudonymizationError):
    """Raised when one company alias or ticker surface names two securities."""


class PseudonymizationCollisionError(StockNetPseudonymizationError):
    """Raised when two fitted entities receive the same opaque identifier."""


class UnknownOpaqueIdentifierError(StockNetPseudonymizationError):
    """Raised when private restoration is requested for an unknown ID."""


class RawIdentifierLeakageError(StockNetPseudonymizationError):
    """Raised when a public payload still contains an identifier or date."""


@dataclass(frozen=True, slots=True)
class RawIdentifierFinding:
    """One raw value found by the recursive public-payload scanner."""

    path: str
    kind: str
    value: str

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "kind": self.kind, "value": self.value}


@dataclass(frozen=True, slots=True)
class StockNetPseudonymizationProvenance:
    """Public-safe provenance for one fitted origin.

    Neither ``secret`` nor the surface-to-identifier mapping is a field of
    this object.  The two digests permit an audit to bind a result to the
    private fit without exposing anything needed to reverse it.
    """

    contract: str
    version: str
    origin_id: str
    salt_id: str
    mapping_digest: str
    train_fit_digest: str
    fit_split: str
    unknown_policy: str
    counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": self.contract,
            "version": self.version,
            "origin_id": self.origin_id,
            "salt_id": self.salt_id,
            "mapping_digest": self.mapping_digest,
            "train_fit_digest": self.train_fit_digest,
            "fit_split": self.fit_split,
            "unknown_policy": self.unknown_policy,
            "counts": dict(sorted(self.counts.items())),
        }

    # A common spelling in manifests and tests.
    as_dict = to_dict

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __call__(self) -> dict[str, Any]:
        """Permit ``provenance`` to be consumed as a property or a getter."""

        return self.to_dict()


def _canonical_json(value: Any) -> str:
    """Canonical JSON used only for private digest computation."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
        default=lambda item: repr(item),
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _short_digest(value: Any, *, length: int = 16) -> str:
    return _sha256(value)[:length]


def _clean_trailing_url_punctuation(value: str) -> tuple[str, str]:
    """Split punctuation attached to a URL from the URL itself."""

    candidate = value
    trailing: list[str] = []
    while candidate and candidate[-1] in ".,!?;:":
        trailing.append(candidate[-1])
        candidate = candidate[:-1]
    # Remove balanced sentence-closing punctuation, but preserve an unmatched
    # closing parenthesis that is part of a URL path.
    while candidate and candidate[-1] in ")]}":
        opener = {')': '(', ']': '[', '}': '{'}[candidate[-1]]
        if candidate.count(candidate[-1]) > candidate.count(opener):
            trailing.append(candidate[-1])
            candidate = candidate[:-1]
        else:
            break
    return candidate, "".join(reversed(trailing))


def _normalize_url(value: str) -> str:
    value, _ = _clean_trailing_url_punctuation(str(value).strip())
    if value.lower().startswith("www."):
        value = "https://" + value
    try:
        parsed = urlsplit(value)
    except ValueError:
        return value.casefold()
    if not parsed.scheme or not parsed.netloc:
        return value.casefold()
    # Host names and schemes are case-insensitive.  Keep path/query content
    # because two distinct tweet links may be distinct entities.
    host = parsed.netloc.casefold()
    return urlunsplit((parsed.scheme.casefold(), host, parsed.path, parsed.query, parsed.fragment))


def _normalize_username(value: str) -> str:
    return str(value).strip().lstrip("@").casefold()


def _normalize_ticker(value: str) -> str:
    text = str(value).strip()
    if text.startswith("$"):
        text = text[1:]
    return text.upper()


def _normalize_alias(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def _normalize_absolute_date(value: str) -> str | None:
    """Parse a date without relying on the unavailable Python 3.12 API."""

    text = str(value).strip()
    text = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", text, flags=re.IGNORECASE)
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%m-%d-%Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    for fmt in ("%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y"):
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def _looks_like_ticker(value: str) -> bool:
    text = str(value).strip().lstrip("$")
    return bool(_TICKER_RE.fullmatch(text)) and len(text) <= 12


def _is_probable_ticker_key(value: str) -> bool:
    """Distinguish a conventional all-caps ticker key from ``Apple``."""

    text = str(value).strip().lstrip("$")
    return bool(_TICKER_RE.fullmatch(text)) and (
        text.upper() == text or any(character in text for character in ".-")
    )


def _iter_strings(value: Any, *, path: str = "payload") -> Iterable[tuple[str, str, str | None]]:
    """Yield ``(text, path, mapping-key-hint)`` leaves from a payload."""

    if isinstance(value, str):
        yield value, path, None
        return
    if isinstance(value, datetime):
        yield value.date().isoformat(), path, None
        return
    if isinstance(value, date):
        yield value.isoformat(), path, None
        return
    if isinstance(value, Mapping):
        for key, nested in value.items():
            key_text = str(key)
            hint = key_text.strip().casefold()
            if isinstance(nested, str):
                yield nested, f"{path}.{key_text}", hint
            else:
                yield from _iter_strings(nested, path=f"{path}.{key_text}")
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
        for index, nested in enumerate(value):
            yield from _iter_strings(nested, path=f"{path}[{index}]")
        return
    # Dataclass-like provider objects are accepted without taking a dependency
    # on a particular schema.  Never inspect arbitrary objects with a broad
    # ``__dict__`` walk: SDK objects may contain credentials or lazy handles.
    if hasattr(value, "to_dict") and callable(value.to_dict):
        try:
            converted = value.to_dict()
        except Exception as exc:  # noqa: BLE001 - never fit from a partial record.
            raise StockNetPseudonymizationError(
                f"could not inspect {type(value).__name__}.to_dict() while fitting"
            ) from exc
        yield from _iter_strings(converted, path=path)


def _mapping_add(
    mapping: dict[str, str],
    surface: str,
    canonical: str,
    *,
    kind: str = "ticker",
) -> None:
    key = _normalize_alias(surface)
    if not key:
        return
    existing = mapping.get(key)
    if existing is not None and existing != canonical:
        raise AliasAmbiguityError(
            f"ambiguous {kind} surface {surface!r}: {existing!r} versus {canonical!r}"
        )
    mapping[key] = canonical


def _parse_lexicon(
    lexicon: Mapping[str, Any] | Sequence[str] | None,
    *,
    source: str,
) -> tuple[dict[str, str], dict[str, tuple[str, ...]]]:
    """Parse common ticker/company-lexicon shapes.

    The first return value maps confirmed bare surfaces to canonical tickers.
    The second retains the canonical-to-surfaces view solely for counts and
    deterministic replacement construction.
    """

    surface_to_ticker: dict[str, str] = {}
    ticker_to_surfaces: dict[str, set[str]] = {}

    def add(ticker_value: str, surface_values: Iterable[Any]) -> None:
        ticker = _normalize_ticker(ticker_value)
        if not ticker or not _looks_like_ticker(ticker):
            raise ValueError(f"{source} contains invalid ticker {ticker_value!r}")
        surfaces = {ticker}
        for surface in surface_values:
            if isinstance(surface, Mapping):
                for nested_key in ("alias", "name", "company", "surface", "value"):
                    if nested_key in surface:
                        surfaces.add(str(surface[nested_key]))
            elif isinstance(surface, Sequence) and not isinstance(surface, (str, bytes, bytearray)):
                surfaces.update(str(item) for item in surface)
            else:
                surfaces.add(str(surface))
        bucket = ticker_to_surfaces.setdefault(ticker, set())
        for surface in surfaces:
            normalized = _normalize_alias(surface)
            if normalized.startswith("$"):
                normalized = normalized[1:]
            if not normalized:
                continue
            _mapping_add(surface_to_ticker, normalized, ticker, kind="ticker/company alias")
            bucket.add(normalized)

    if lexicon is None:
        return {}, {}
    if isinstance(lexicon, Mapping):
        for raw_key, raw_value in lexicon.items():
            key = str(raw_key).strip()
            if isinstance(raw_value, Mapping):
                nested_aliases: list[Any] = []
                for nested_key in ("aliases", "alias", "company", "company_name", "name", "surfaces"):
                    if nested_key in raw_value:
                        nested = raw_value[nested_key]
                        if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes, bytearray)):
                            nested_aliases.extend(nested)
                        else:
                            nested_aliases.append(nested)
                add(key, nested_aliases)
            elif _is_probable_ticker_key(key):
                values = (
                    list(raw_value)
                    if isinstance(raw_value, Sequence) and not isinstance(raw_value, (str, bytes, bytearray))
                    else [raw_value]
                )
                add(key, values)
            elif isinstance(raw_value, str) and _looks_like_ticker(raw_value):
                # Alias-to-ticker shape, e.g. {"Apple Inc.": "AAPL"}.
                add(raw_value, [key])
            elif isinstance(raw_value, Sequence) and not isinstance(raw_value, (str, bytes, bytearray)):
                # A nested alias-to-ticker shape is only unambiguous when the
                # key itself is a ticker; reject it instead of guessing.
                raise ValueError(f"{source} entry {key!r} does not identify a ticker")
            else:
                raise ValueError(f"{source} entry {key!r} does not identify a ticker")
    elif isinstance(lexicon, Sequence) and not isinstance(lexicon, (str, bytes, bytearray)):
        for item in lexicon:
            text = str(item).strip()
            if not _looks_like_ticker(text):
                raise ValueError(f"{source} contains invalid ticker {item!r}")
            add(text, [])
    else:
        raise TypeError(f"{source} must be a mapping, sequence, or None")

    return surface_to_ticker, {
        ticker: tuple(sorted(surfaces)) for ticker, surfaces in sorted(ticker_to_surfaces.items())
    }


class StockNetOriginPseudonymizer:
    """Fit and apply one origin-scoped StockNet pseudonymization map.

    Parameters
    ----------
    origin_id:
        Stable origin identifier.  It is included in every HMAC input, so two
        rolling origins cannot share opaque IDs even with the same secret.
    secret:
        Private HMAC key.  It is retained only in memory and is deliberately
        absent from every public serialization method.
    ticker_lexicon / company_aliases:
        Optional confirmed ticker/company surfaces.  Bare words are replaced
        only when these lexicons (or a train cashtag) confirm their ticker role.
    """

    contract: ClassVar[str] = CONTRACT
    version: ClassVar[str] = CONTRACT_VERSION
    fit_split: ClassVar[str] = FIT_SPLIT
    unknown_policy: ClassVar[str] = UNKNOWN_POLICY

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
        unknown_policy: str = UNKNOWN_POLICY,
        hmac_digest_chars: int = 24,
    ) -> None:
        if origin_id is None:
            origin_id = origin
        elif origin is not None and str(origin) != str(origin_id):
            raise ValueError("origin and origin_id disagree")
        if origin_id is None or not str(origin_id).strip():
            raise ValueError("origin_id is required")
        self.origin_id = str(origin_id).strip()
        supplied_secrets = [
            value
            for value in (secret, salt, hmac_key, origin_salt)
            if value is not None
        ]
        if len(supplied_secrets) > 1:
            normalized_secrets = {
                value.encode("utf-8") if isinstance(value, str) else bytes(value)
                for value in supplied_secrets
            }
            if len(normalized_secrets) != 1:
                raise ValueError("secret, salt, hmac_key, and origin_salt disagree")
        if secret is None:
            secret = salt if salt is not None else hmac_key if hmac_key is not None else origin_salt
        elif salt is not None:
            secret_bytes_for_compare = (
                secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
            )
            salt_bytes_for_compare = (
                salt.encode("utf-8") if isinstance(salt, str) else bytes(salt)
            )
            if secret_bytes_for_compare != salt_bytes_for_compare:
                raise ValueError("secret and salt disagree")
        if secret is None:
            raise ValueError("a private secret is required")
        if isinstance(secret, str):
            secret_bytes = secret.encode("utf-8")
        else:
            secret_bytes = bytes(secret)
        if not secret_bytes:
            raise ValueError("secret must not be empty")
        self._secret = secret_bytes
        if unknown_policy != UNKNOWN_POLICY:
            raise ValueError("only the fixed unknown policy is supported")
        self.unknown_policy = UNKNOWN_POLICY
        try:
            digest_chars = int(hmac_digest_chars)
        except (TypeError, ValueError) as exc:
            raise ValueError("hmac_digest_chars must be an integer") from exc
        if not 1 <= digest_chars <= 64:
            raise ValueError("hmac_digest_chars must be between 1 and 64")
        self._hmac_digest_chars = digest_chars
        self.salt_id = str(salt_id) if salt_id is not None else f"salt-{_short_digest(self.origin_id)}"
        # ``salt_id`` and ``origin_id`` are public labels. Reject accidental
        # use of the actual secret as either label before it can enter a
        # provenance receipt or object repr.
        public_labels = json.dumps(
            {"origin_id": self.origin_id, "salt_id": self.salt_id},
            sort_keys=True,
        ).encode("utf-8")
        if secret_bytes and secret_bytes in public_labels:
            raise ValueError("origin_id and salt_id must not contain the private secret")
        secret_hex = secret_bytes.hex().encode("ascii")
        if len(secret_hex) >= 16 and secret_hex in public_labels:
            raise ValueError("origin_id and salt_id must not contain the private secret")

        if ticker_lexicon is None:
            ticker_lexicon = ticker_aliases if ticker_aliases is not None else lexicon
        if company_aliases is None:
            company_aliases = aliases
        self._lexicon_surfaces, self._lexicon_by_ticker = _parse_lexicon(
            ticker_lexicon, source="ticker_lexicon"
        )
        alias_surfaces, aliases_by_ticker = _parse_lexicon(
            company_aliases, source="company_aliases"
        )
        for surface, ticker in alias_surfaces.items():
            _mapping_add(self._lexicon_surfaces, surface, ticker, kind="company alias")
        combined: dict[str, set[str]] = {
            ticker: set(surfaces) for ticker, surfaces in self._lexicon_by_ticker.items()
        }
        for ticker, surfaces in aliases_by_ticker.items():
            combined.setdefault(ticker, set()).update(surfaces)
        self._lexicon_by_ticker = {
            ticker: tuple(sorted(surfaces)) for ticker, surfaces in sorted(combined.items())
        }

        self._recognition_surfaces: dict[str, str] = dict(self._lexicon_surfaces)
        # Keep compiled ticker patterns on this origin-scoped object. This
        # avoids recompiling hundreds of surfaces for every text leaf while
        # keeping private aliases out of a process-global cache.
        self._surface_pattern_cache: dict[str, re.Pattern[str]] = {}
        self._ticker_expression_surfaces: tuple[str, ...] | None = None
        self._ticker_expression: re.Pattern[str] | None = None
        self._fitted_values: dict[str, set[str]] = {
            "ticker": set(),
            "username": set(),
            "url": set(),
            "date": set(),
        }
        self._surface_to_identity: dict[tuple[str, str], tuple[str, str]] = {}
        self._token_to_identity: dict[str, tuple[str, str]] = {}
        self._identity_to_token: dict[tuple[str, str], str] = {}
        self._mapping_digest = ""
        self._train_fit_digest = ""
        self._counts: Counter[str] = Counter()
        self._fitted = False

    # ------------------------------------------------------------------ safety

    def __repr__(self) -> str:
        status = "fitted" if self._fitted else "unfitted"
        return (
            f"{type(self).__name__}(origin_id={self.origin_id!r}, "
            f"salt_id={self.salt_id!r}, status={status!r})"
        )

    def __getstate__(self) -> dict[str, Any]:
        raise TypeError(
            "StockNetOriginPseudonymizer contains a private secret and raw mapping; "
            "use provenance() for public serialization"
        )

    def __reduce__(self) -> Any:
        raise TypeError(
            "StockNetOriginPseudonymizer with a private secret is not serializable"
        )

    @property
    def secret(self) -> None:
        """Never expose the HMAC key through the object API."""

        return None

    @property
    def mapping(self) -> None:
        """Never expose the raw surface-to-entity mapping publicly."""

        return None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def provenance(self) -> StockNetPseudonymizationProvenance:
        if not self._fitted:
            raise StockNetPseudonymizationError("fit the pseudonymizer before reading provenance")
        return StockNetPseudonymizationProvenance(
            contract=CONTRACT,
            version=CONTRACT_VERSION,
            origin_id=self.origin_id,
            salt_id=self.salt_id,
            mapping_digest=self._mapping_digest,
            train_fit_digest=self._train_fit_digest,
            fit_split=FIT_SPLIT,
            unknown_policy=UNKNOWN_POLICY,
            counts=dict(self._counts),
        )

    @property
    def public_provenance(self) -> dict[str, Any]:
        return self.provenance.to_dict()

    @property
    def mapping_digest(self) -> str:
        return self.provenance.mapping_digest

    @property
    def train_fit_digest(self) -> str:
        return self.provenance.train_fit_digest

    @property
    def counts(self) -> dict[str, int]:
        return dict(self.provenance.counts)

    def to_dict(self) -> dict[str, Any]:
        """Return only public-safe provenance (never secret or raw mapping)."""

        return self.provenance.to_dict()

    to_public_dict = to_dict
    provenance_dict = to_dict
    to_public_provenance = to_dict

    def to_json(self) -> str:
        return _canonical_json(self.to_dict())

    serialize = to_json

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
        *,
        secret: str | bytes | bytearray,
        ticker_lexicon: Mapping[str, Any] | Sequence[str] | None = None,
        company_aliases: Mapping[str, Any] | Sequence[str] | None = None,
    ) -> "StockNetOriginPseudonymizer":
        """Reject public-only state rather than silently losing the mapping.

        A public provenance record intentionally cannot reconstruct a fit.  The
        caller must refit from the private training rows.  This explicit error
        is safer than constructing an object that turns every value into an
        unknown marker while appearing valid.
        """

        if not isinstance(payload, Mapping):
            raise TypeError("public pseudonymization state must be a mapping")
        if payload.get("contract") != CONTRACT or payload.get("version") != CONTRACT_VERSION:
            raise ValueError("unsupported StockNet pseudonymization contract")
        raise StockNetPseudonymizationError(
            "public provenance omits the private raw mapping; refit from train rows"
        )

    @classmethod
    def from_json(cls, payload: str, **kwargs: Any) -> "StockNetOriginPseudonymizer":
        return cls.from_dict(json.loads(payload), **kwargs)

    # --------------------------------------------------------------- fitting

    @staticmethod
    def _record_split(value: Any) -> str | None:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                if str(key).strip().casefold() in _SPLIT_KEYS and isinstance(nested, str):
                    return nested.strip().casefold()
                found = StockNetOriginPseudonymizer._record_split(nested)
                if found is not None:
                    return found
        elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            for nested in value:
                found = StockNetOriginPseudonymizer._record_split(nested)
                if found is not None:
                    return found
        return None

    def _register_recognition_ticker(self, ticker: str) -> str:
        canonical = _normalize_ticker(ticker)
        if not canonical or not _looks_like_ticker(canonical):
            raise ValueError(f"invalid ticker {ticker!r}")
        _mapping_add(self._recognition_surfaces, canonical, canonical, kind="ticker")
        return canonical

    def _bind_surface(self, kind: str, surface: str, canonical: str) -> None:
        key = (kind, canonical)
        normalized = {
            "ticker": _normalize_ticker,
            "username": _normalize_username,
            "url": _normalize_url,
            "date": lambda value: _normalize_absolute_date(value) or str(value).strip(),
        }[kind](surface)
        existing = self._surface_to_identity.get((kind, normalized))
        identity = (kind, canonical)
        if existing is not None and existing != identity:
            raise AliasAmbiguityError(
                f"surface {surface!r} maps to both {existing[1]!r} and {canonical!r}"
            )
        self._surface_to_identity[(kind, normalized)] = identity

    def _hmac_digest(self, kind: str, canonical: str) -> str:
        message = f"{CONTRACT}|{self.origin_id}|{kind}|{canonical}".encode("utf-8")
        return hmac.new(self._secret, message, hashlib.sha256).hexdigest()

    def _opaque_token(self, kind: str, canonical: str) -> str:
        if kind not in _TYPE_TAGS:
            raise ValueError(f"unknown pseudonymization kind {kind!r}")
        identity = (kind, canonical)
        existing_token = self._identity_to_token.get(identity)
        if existing_token is not None:
            return existing_token
        digest = str(self._hmac_digest(kind, canonical)).lower()
        if not digest or any(char not in _HEX for char in digest):
            raise PseudonymizationCollisionError("HMAC implementation returned an invalid digest")
        token = f"<{_TYPE_TAGS[kind]}:{digest[:self._hmac_digest_chars]}>"
        previous = self._token_to_identity.get(token)
        if previous is not None and previous != identity:
            raise PseudonymizationCollisionError(
                f"opaque identifier collision for {token}: {previous!r} versus {identity!r}"
            )
        self._token_to_identity[token] = identity
        self._identity_to_token[identity] = token
        return token

    def _fit_identity(self, kind: str, canonical: str) -> str:
        canonical = str(canonical)
        self._fitted_values[kind].add(canonical)
        return self._opaque_token(kind, canonical)

    def _fit_text_entities(self, text: str) -> list[tuple[str, str, str]]:
        """Extract and fit train text, returning identities for fit counts."""

        identities: list[tuple[str, str, str]] = []
        # URLs first so dates and usernames embedded in a link are not fit as
        # separate entities merely because the URL happened to be in training.
        for match in _URL_RE.finditer(text):
            raw, _ = _clean_trailing_url_punctuation(match.group(0))
            canonical = _normalize_url(raw)
            self._bind_surface("url", raw, canonical)
            self._fit_identity("url", canonical)
            identities.append(("url", canonical, raw))
        for match in _DATE_RE.finditer(text):
            raw = match.group(0)
            canonical = _normalize_absolute_date(raw)
            if canonical is None:
                continue
            self._bind_surface("date", raw, canonical)
            self._fit_identity("date", canonical)
            identities.append(("date", canonical, raw))
        for match in _CASHTAG_RE.finditer(text):
            raw = match.group(0)
            canonical = self._register_recognition_ticker(raw)
            self._bind_surface("ticker", raw, canonical)
            self._fit_identity("ticker", canonical)
            identities.append(("ticker", canonical, raw))
        for match in _USERNAME_RE.finditer(text):
            raw = match.group(0)
            canonical = _normalize_username(raw)
            self._bind_surface("username", raw, canonical)
            self._fit_identity("username", canonical)
            identities.append(("username", canonical, raw))

        # Confirmed company aliases/bare tickers are searched after cashtags,
        # because a train cashtag can itself establish a bare ticker surface.
        for surface, ticker in sorted(self._recognition_surfaces.items(), key=lambda item: (-len(item[0]), item[0])):
            if not surface or surface.startswith("$"):
                continue
            pattern = self._pattern_for_surface(surface)
            for match in pattern.finditer(text):
                canonical = self._register_recognition_ticker(ticker)
                self._bind_surface("ticker", match.group(0), canonical)
                self._fit_identity("ticker", canonical)
                identities.append(("ticker", canonical, match.group(0)))
        return identities

    def _fit_record(self, record: Any, *, index: int) -> tuple[list[tuple[str, str, str]], list[str]]:
        split = self._record_split(record)
        if split is not None and split != FIT_SPLIT:
            raise StockNetPseudonymizationError(
                f"training fit received a record from split {split!r}"
            )
        identities: list[tuple[str, str, str]] = []
        digest_leaves: list[str] = []

        # Explicit ticker fields carry semantics even when the record has no
        # cashtag.  Alias fields are bound to that ticker only when the record
        # supplies one; this catches ambiguity in a train-only metadata table.
        ticker_values: list[str] = []
        alias_values: list[str] = []
        for text, _path, hint in _iter_strings(record, path=f"train[{index}]"):
            digest_leaves.append(text)
            if hint in _TICKER_KEYS:
                for candidate in re.split(r"[,;|]", text):
                    candidate = candidate.strip()
                    if candidate:
                        ticker_values.append(candidate)
            if hint in _ALIAS_KEYS:
                alias_values.append(text)
            identities.extend(self._fit_text_entities(text))
        for raw_ticker in ticker_values:
            canonical = self._register_recognition_ticker(raw_ticker)
            self._bind_surface("ticker", raw_ticker, canonical)
            self._fit_identity("ticker", canonical)
            identities.append(("ticker", canonical, raw_ticker))
            for alias in alias_values:
                # A metadata alias that is just a generic field name is not
                # enough to make an ordinary word a ticker; only bind aliases
                # that are present in the caller's explicit lexicon or that
                # appear next to an explicit ticker value.
                if alias.strip() and not _looks_like_ticker(alias):
                    _mapping_add(self._recognition_surfaces, alias, canonical, kind="company alias")
                    self._bind_surface("ticker", alias, canonical)
                    self._fit_identity("ticker", canonical)
                    identities.append(("ticker", canonical, alias))
        return identities, digest_leaves

    def fit(
        self,
        train_records: Iterable[Any],
        *,
        split: str = FIT_SPLIT,
        fit_split: str | None = None,
        validation_records: Iterable[Any] | None = None,
        val_records: Iterable[Any] | None = None,
        test_records: Iterable[Any] | None = None,
    ) -> "StockNetOriginPseudonymizer":
        """Fit solely from training records.

        ``validation_records``/``val_records``/``test_records`` are accepted
        as an explicit guardrail for callers that pass a complete split bundle;
        they are intentionally ignored and never iterated.  This avoids a
        tempting but invalid vocabulary refit while keeping the boundary easy
        to call from a split-aware pipeline.
        """

        requested_split = fit_split if fit_split is not None else split
        if requested_split != FIT_SPLIT:
            raise StockNetPseudonymizationError("StockNet pseudonymization must fit on split='train'")
        del validation_records, val_records, test_records
        records = list(train_records)
        if not records:
            raise ValueError("training pseudonymization fit requires at least one record")
        # Fit is a one-shot operation.  Re-fitting in place would make the
        # provenance ambiguous and can accidentally mix origins/split bundles.
        if self._fitted:
            raise StockNetPseudonymizationError("pseudonymizer is already fitted")

        fit_digests: list[str] = []
        identity_counter: Counter[str] = Counter()
        for index, record in enumerate(records):
            identities, leaves = self._fit_record(record, index=index)
            fit_digests.append(_sha256(sorted(leaves)))
            for kind, _canonical, _surface in identities:
                identity_counter[kind] += 1

        # Materialize tokens in canonical order as a deterministic collision
        # check even if a value appeared only through a metadata path.
        for kind in sorted(self._fitted_values):
            for canonical in sorted(self._fitted_values[kind]):
                self._opaque_token(kind, canonical)
        mapping_items = [
            {
                "kind": kind,
                "canonical_digest": _sha256(canonical),
                "token": self._identity_to_token[(kind, canonical)],
            }
            for kind in sorted(self._fitted_values)
            for canonical in sorted(self._fitted_values[kind])
        ]
        self._mapping_digest = _sha256(mapping_items)
        self._train_fit_digest = _sha256(sorted(fit_digests))
        self._counts = Counter(
            {
                "train_records": len(records),
                "train_text_leaves": sum(1 for record in records for _ in _iter_strings(record)),
                "fitted_tickers": len(self._fitted_values["ticker"]),
                "fitted_usernames": len(self._fitted_values["username"]),
                "fitted_urls": len(self._fitted_values["url"]),
                "fitted_dates": len(self._fitted_values["date"]),
                "recognized_ticker_surfaces": len(self._recognition_surfaces),
                "fitted_identity_occurrences": sum(identity_counter.values()),
            }
        )
        self._fitted = True
        return self

    @classmethod
    def fit_train(
        cls,
        train_records: Iterable[Any],
        *,
        origin_id: str | None = None,
        origin: str | None = None,
        secret: str | bytes | bytearray | None = None,
        salt: str | bytes | bytearray | None = None,
        salt_id: str | None = None,
        ticker_lexicon: Mapping[str, Any] | Sequence[str] | None = None,
        company_aliases: Mapping[str, Any] | Sequence[str] | None = None,
        **kwargs: Any,
    ) -> "StockNetOriginPseudonymizer":
        instance = cls(
            origin_id,
            secret,
            origin=origin,
            salt=salt,
            salt_id=salt_id,
            ticker_lexicon=ticker_lexicon,
            company_aliases=company_aliases,
            **kwargs,
        )
        return instance.fit(train_records)

    from_train = fit_train

    # -------------------------------------------------------------- transform

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise StockNetPseudonymizationError("fit the pseudonymizer before transforming text")

    def _token_for_surface(self, kind: str, raw: str, canonical: str) -> str:
        if canonical in self._fitted_values[kind]:
            return self._opaque_token(kind, canonical)
        return _UNKNOWN_TOKENS[kind]

    def _pattern_for_surface(self, surface: str) -> re.Pattern[str]:
        pattern = self._surface_pattern_cache.get(surface)
        if pattern is None:
            pattern = re.compile(
                rf"(?<![A-Za-z0-9_]){re.escape(surface)}(?![A-Za-z0-9_])",
                flags=re.IGNORECASE,
            )
            self._surface_pattern_cache[surface] = pattern
        return pattern

    def _confirmed_ticker_expression(
        self, surfaces: tuple[str, ...]
    ) -> re.Pattern[str]:
        if self._ticker_expression is None or self._ticker_expression_surfaces != surfaces:
            self._ticker_expression = re.compile(
                rf"(?<![A-Za-z0-9_])(?:{'|'.join(re.escape(surface) for surface in surfaces)})(?![A-Za-z0-9_])",
                flags=re.IGNORECASE,
            )
            self._ticker_expression_surfaces = surfaces
        return self._ticker_expression

    def _replace_urls(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            raw, suffix = _clean_trailing_url_punctuation(match.group(0))
            canonical = _normalize_url(raw)
            return self._token_for_surface("url", raw, canonical) + suffix

        return _URL_RE.sub(replace, text)

    def _replace_dates(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            raw = match.group(0)
            canonical = _normalize_absolute_date(raw)
            if canonical is None:
                return raw
            return self._token_for_surface("date", raw, canonical)

        return _DATE_RE.sub(replace, text)

    def _replace_cashtags(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            raw = match.group(0)
            canonical = _normalize_ticker(raw)
            return self._token_for_surface("ticker", raw, canonical)

        return _CASHTAG_RE.sub(replace, text)

    def _replace_usernames(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            raw = match.group(0)
            canonical = _normalize_username(raw)
            return self._token_for_surface("username", raw, canonical)

        return _USERNAME_RE.sub(replace, text)

    def _replace_confirmed_tickers(self, text: str) -> str:
        surfaces = [surface for surface in self._recognition_surfaces if surface and not surface.startswith("$")]
        if not surfaces:
            return text
        # Use one expression so overlapping aliases are resolved longest first.
        surfaces.sort(key=lambda surface: (-len(surface), surface))
        expression = self._confirmed_ticker_expression(tuple(surfaces))

        def replace(match: re.Match[str]) -> str:
            raw = match.group(0)
            # A confirmed alias such as ``url`` must not rewrite the
            # structural type tag in a token produced by an earlier pass.
            before = text.rfind("<", 0, match.start())
            after = text.rfind(">", 0, match.start())
            if before > after:
                return raw
            surface_key = _normalize_alias(raw)
            ticker = self._recognition_surfaces.get(surface_key)
            if ticker is None:
                # Mapping keys are casefolded, but aliases containing unusual
                # punctuation may normalize differently after a match.
                ticker = self._recognition_surfaces.get(_normalize_ticker(raw))
            if ticker is None:
                return raw
            return self._token_for_surface("ticker", raw, ticker)

        return expression.sub(replace, text)

    def transform_text(self, text: str, *, split: str | None = None) -> str:
        """Replace identifiers in one text string using the frozen fit."""

        self._require_fitted()
        if not isinstance(text, str):
            raise TypeError("transform_text expects a string")
        if split is not None and str(split).strip().casefold() not in SUPPORTED_SPLITS:
            raise ValueError(f"unsupported split {split!r}")
        transformed = self._replace_urls(text)
        transformed = self._replace_dates(transformed)
        transformed = self._replace_cashtags(transformed)
        transformed = self._replace_usernames(transformed)
        transformed = self._replace_confirmed_tickers(transformed)
        # Replacements above can expose a token boundary before a cashtag
        # that was embedded next to a confirmed bare ticker in the source
        # (for example, ``AAPL$MSFT``). Scrub cashtags after all boundary-
        # changing substitutions so the final text is safe to publish.
        transformed = self._replace_cashtags(transformed)
        return transformed

    transform = transform_text
    apply = transform_text
    pseudonymize_text = transform_text

    def transform_payload(self, payload: Any, *, split: str | None = None) -> Any:
        """Recursively transform text leaves while preserving numeric targets.

        Numbers, booleans, and ``None`` are returned unchanged.  This is
        deliberate: labels, prices, returns, and other numerical context stay
        in the caller's private record and are never converted to text merely
        to satisfy the public text boundary.
        """

        self._require_fitted()
        if isinstance(payload, str):
            return self.transform_text(payload, split=split)
        if isinstance(payload, datetime):
            canonical = payload.date().isoformat()
            return self._token_for_surface("date", payload.isoformat(), canonical)
        if isinstance(payload, date):
            canonical = payload.isoformat()
            return self._token_for_surface("date", canonical, canonical)
        if isinstance(payload, Mapping):
            transformed: dict[Any, Any] = {}
            for key, value in payload.items():
                # Keys can carry free-form entity values just like string
                # leaves (for example, a ticker-keyed mapping). Preserve the
                # schema only when the key is already safe. Transforming the
                # complete key also lets the recursive scanner verify that
                # the public copy contains no raw values in either position.
                if isinstance(key, (str, date, datetime)):
                    public_key = self.transform_payload(key, split=split)
                else:
                    public_key = key
                if public_key in transformed:
                    raise RawIdentifierLeakageError(
                        "pseudonymization caused a mapping-key collision"
                    )
                transformed[public_key] = self.transform_payload(value, split=split)
            return transformed
        if isinstance(payload, list):
            return [self.transform_payload(value, split=split) for value in payload]
        if isinstance(payload, tuple):
            return tuple(self.transform_payload(value, split=split) for value in payload)
        if isinstance(payload, set):
            return {self.transform_payload(value, split=split) for value in payload}
        # Keep arbitrary numeric/scalar context untouched.  For dataclass-like
        # objects, transform a copied dict only when the object explicitly
        # advertises that operation.
        if hasattr(payload, "to_dict") and callable(payload.to_dict):
            try:
                converted = payload.to_dict()
            except Exception as exc:  # noqa: BLE001 - do not pass through opaque objects.
                raise StockNetPseudonymizationError(
                    f"could not inspect {type(payload).__name__}.to_dict() while transforming"
                ) from exc
            return self.transform_payload(converted, split=split)
        return payload

    transform_record = transform_payload
    pseudonymize_payload = transform_payload

    # --------------------------------------------------------- private restore

    def opaque_id(
        self,
        kind: str,
        raw_value: str | None = None,
        *,
        strict: bool = False,
    ) -> str:
        """Return the fitted opaque ID for one raw value.

        ``strict=True`` raises for an unseen value; the default follows the
        public fixed unknown policy.
        """

        self._require_fitted()
        if raw_value is None:
            raw_value = kind
            text = str(raw_value)
            if text.startswith("$") or _looks_like_ticker(text):
                kind = "ticker"
            elif text.startswith("@"):
                kind = "username"
            elif _URL_RE.fullmatch(text):
                kind = "url"
            elif _normalize_absolute_date(text) is not None:
                kind = "date"
            else:
                raise ValueError("raw_value is required when kind cannot be inferred")
        kind = str(kind).casefold()
        if kind not in _TYPE_TAGS:
            raise ValueError(f"unknown identifier kind {kind!r}")
        normalizer = {
            "ticker": _normalize_ticker,
            "username": _normalize_username,
            "url": _normalize_url,
            "date": lambda value: _normalize_absolute_date(value) or str(value).strip(),
        }[kind]
        canonical = normalizer(raw_value)
        if canonical in self._fitted_values[kind]:
            return self._opaque_token(kind, canonical)
        if strict:
            raise UnknownOpaqueIdentifierError(f"unseen {kind} value cannot be restored")
        return _UNKNOWN_TOKENS[kind]

    id_for = opaque_id

    def restore_opaque_id(self, token: str, *, strict: bool = True) -> str:
        """Restore a model-visible ID to a private canonical value.

        The returned canonical value is intentionally available only through
        this private method; it is never inserted into public provenance.
        Unknown markers have no reversible value and raise in strict mode.
        """

        self._require_fitted()
        if token in _UNKNOWN_TOKENS.values():
            if strict:
                raise UnknownOpaqueIdentifierError(f"{token} has no private value")
            return token
        identity = self._token_to_identity.get(str(token))
        if identity is None:
            raise UnknownOpaqueIdentifierError(f"unknown opaque identifier {token!r}")
        return identity[1]

    restore_id = restore_opaque_id

    def restore_opaque_ids(self, tokens: Iterable[str], *, strict: bool = True) -> list[str]:
        return [self.restore_opaque_id(token, strict=strict) for token in tokens]

    def restore_text(self, text: str, *, strict: bool = True) -> str:
        """Restore known opaque tokens in private process memory."""

        self._require_fitted()
        token_re = re.compile(r"<(?:TICKER|USERNAME|URL|DATE):[A-Za-z0-9]+>")

        def replace(match: re.Match[str]) -> str:
            token = match.group(0)
            identity = self._token_to_identity.get(token)
            if identity is None:
                if strict:
                    raise UnknownOpaqueIdentifierError(f"unknown opaque identifier {token!r}")
                return token
            kind, canonical = identity
            if kind == "username":
                return "@" + canonical
            return canonical

        return token_re.sub(replace, text)

    restore_transformed_text = restore_text

    def restore_payload(self, payload: Any, *, strict: bool = True) -> Any:
        """Restore opaque IDs in a private payload after output validation."""

        if isinstance(payload, str):
            return self.restore_text(payload, strict=strict)
        if isinstance(payload, Mapping):
            return {
                key: self.restore_payload(value, strict=strict)
                for key, value in payload.items()
            }
        if isinstance(payload, list):
            return [self.restore_payload(value, strict=strict) for value in payload]
        if isinstance(payload, tuple):
            return tuple(self.restore_payload(value, strict=strict) for value in payload)
        return payload

    def private_mapping_digest(self) -> str:
        self._require_fitted()
        return self._mapping_digest

    # -------------------------------------------------------------- scanning

    def scan_payload(self, payload: Any, *, raise_on_violation: bool = True) -> list[RawIdentifierFinding]:
        return scan_payload_for_raw_identifiers(
            payload,
            pseudonymizer=self,
            raise_on_violation=raise_on_violation,
        )

    def assert_payload_safe(self, payload: Any) -> None:
        self.scan_payload(payload, raise_on_violation=True)


# Friendly aliases used by callers that prefer “pseudonymization” to the
# shorter “pseudonymizer” noun.
StockNetPseudonymizer = StockNetOriginPseudonymizer
StockNetPseudonymization = StockNetOriginPseudonymizer
OriginScopedStockNetPseudonymizer = StockNetOriginPseudonymizer


def fit_stocknet_pseudonymizer(
    train_records: Iterable[Any],
    *,
    origin_id: str | None = None,
    origin: str | None = None,
    secret: str | bytes | bytearray | None = None,
    salt: str | bytes | bytearray | None = None,
    salt_id: str | None = None,
    ticker_lexicon: Mapping[str, Any] | Sequence[str] | None = None,
    company_aliases: Mapping[str, Any] | Sequence[str] | None = None,
    **kwargs: Any,
) -> StockNetOriginPseudonymizer:
    return StockNetOriginPseudonymizer.fit_train(
        train_records,
        origin_id=origin_id,
        origin=origin,
        secret=secret,
        salt=salt,
        salt_id=salt_id,
        ticker_lexicon=ticker_lexicon,
        company_aliases=company_aliases,
        **kwargs,
    )


fit_origin_pseudonymizer = fit_stocknet_pseudonymizer
fit_stocknet_origin_pseudonymizer = fit_stocknet_pseudonymizer


def _scan_text(
    text: str,
    *,
    path: str,
    pseudonymizer: StockNetOriginPseudonymizer | None,
) -> list[RawIdentifierFinding]:
    findings: list[RawIdentifierFinding] = []

    def add(kind: str, raw: str) -> None:
        findings.append(RawIdentifierFinding(path=path, kind=kind, value=raw))

    def is_json_schema_key(match: re.Match[str]) -> bool:
        """Recognize the JSON Schema metadata key, not a cashtag.

        The serialized direct-prompt schema contains the object key
        ``"$schema"``.  The generic cashtag expression correctly treats
        ``$schema`` in prose or a JSON value as ticker-like, but treating the
        exact structural key as a ticker creates a false privacy finding.
        Require JSON object-key boundaries so this exception cannot hide a
        ``$schema`` value or a cashtag in ordinary prompt text.
        """

        if match.group(0) != "$schema":
            return False
        start, end = match.span()
        if start == 0 or text[start - 1] != '"' or end >= len(text) or text[end] != '"':
            return False
        prefix = start - 2
        while prefix >= 0 and text[prefix].isspace():
            prefix -= 1
        if prefix < 0 or text[prefix] not in "{,":
            return False
        suffix = end + 1
        while suffix < len(text) and text[suffix].isspace():
            suffix += 1
        return suffix < len(text) and text[suffix] == ":"

    # Public opaque markers are safe; raw generic patterns are not.  Search
    # each pattern independently because scanner input may be an original text
    # and need not be transformed in replacement order.
    for match in _URL_RE.finditer(text):
        add("url", match.group(0))
    for match in _CASHTAG_RE.finditer(text):
        if is_json_schema_key(match):
            continue
        add("ticker", match.group(0))
    for match in _USERNAME_RE.finditer(text):
        add("username", match.group(0))
    for match in _DATE_RE.finditer(text):
        if _normalize_absolute_date(match.group(0)) is not None:
            add("date", match.group(0))
    if pseudonymizer is not None:
        surfaces = set(pseudonymizer._recognition_surfaces)
        # Contract v2 removes multi-issuer bare names from the specific
        # recognizer, but still tracks them privately so a failed or mutated
        # public view cannot pass the raw-identifier scan.
        surfaces.update(getattr(pseudonymizer, "_ambiguous_aliases", ()))
        for surface in surfaces:
            if not surface or surface.startswith("$"):
                continue
            pattern = pseudonymizer._pattern_for_surface(surface)
            for match in pattern.finditer(text):
                # Avoid reporting the visible type tag itself as a raw ticker.
                before = text.rfind("<", 0, match.start())
                after = text.rfind(">", 0, match.start())
                if before > after:
                    continue
                add("ticker", match.group(0))
    return findings


def scan_payload_for_raw_identifiers(
    payload: Any,
    *,
    pseudonymizer: StockNetOriginPseudonymizer | None = None,
    raise_on_violation: bool = True,
) -> list[RawIdentifierFinding]:
    """Recursively scan a payload and reject raw IDs, URLs, and dates.

    Numeric values are never inspected as text.  This keeps private numerical
    targets and context valid while ensuring every string leaf is checked.
    """

    findings: list[RawIdentifierFinding] = []

    def walk(value: Any, path: str) -> None:
        if isinstance(value, str):
            findings.extend(_scan_text(value, path=path, pseudonymizer=pseudonymizer))
            return
        if isinstance(value, datetime):
            findings.append(
                RawIdentifierFinding(path=path, kind="date", value=value.isoformat())
            )
            return
        if isinstance(value, date):
            findings.append(
                RawIdentifierFinding(path=path, kind="date", value=value.isoformat())
            )
            return
        if isinstance(value, Mapping):
            for key, nested in value.items():
                # Mapping keys are schema labels in provider payloads.  Scan
                # only non-structural keys when they themselves look like raw
                # values; this catches dictionaries keyed by URLs/usernames.
                key_text = str(key)
                if key_text not in _SPLIT_KEYS:
                    findings.extend(
                        _scan_text(key_text, path=f"{path}.<key>", pseudonymizer=pseudonymizer)
                    )
                walk(nested, f"{path}.{key_text}")
            return
        if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray, str)):
            for index, nested in enumerate(value):
                walk(nested, f"{path}[{index}]")
            return
        if hasattr(value, "to_dict") and callable(value.to_dict):
            try:
                walk(value.to_dict(), path)
            except Exception:  # noqa: BLE001 - fail closed below.
                findings.append(RawIdentifierFinding(path=path, kind="opaque", value=type(value).__name__))

    walk(payload, "payload")
    if findings and raise_on_violation:
        summary = "; ".join(f"{item.path}:{item.kind}" for item in findings[:8])
        raise RawIdentifierLeakageError(f"raw identifier leakage detected ({summary})")
    return findings


def assert_no_raw_identifiers(
    payload: Any,
    *,
    pseudonymizer: StockNetOriginPseudonymizer | None = None,
) -> None:
    scan_payload_for_raw_identifiers(
        payload,
        pseudonymizer=pseudonymizer,
        raise_on_violation=True,
    )


assert_public_payload_safe = assert_no_raw_identifiers
scan_public_payload = scan_payload_for_raw_identifiers


class OpaqueOrdinalRouter:
    """Private routing table for model-visible ``t0``, ``t1``, ... IDs.

    Only the count and digest are serializable.  Real target/join IDs remain in
    the caller's private process and can be restored after output validation.
    """

    def __init__(self, real_ids: Sequence[Any]) -> None:
        values = tuple(str(value) for value in real_ids)
        if not values:
            raise ValueError("ordinal routing requires at least one target")
        if any(not value for value in values):
            raise ValueError("ordinal routing IDs must be non-empty")
        if len(set(values)) != len(values):
            raise ValueError("ordinal routing IDs must be unique")
        self._real_ids = values
        self._digest = _sha256(values)

    @property
    def ordinals(self) -> tuple[str, ...]:
        return tuple(f"t{index}" for index in range(len(self._real_ids)))

    def to_ordinal(self, real_id: Any) -> str:
        value = str(real_id)
        try:
            index = self._real_ids.index(value)
        except ValueError as exc:
            raise UnknownOpaqueIdentifierError(f"unknown routing ID {value!r}") from exc
        return f"t{index}"

    route = to_ordinal

    def restore(self, ordinal: str) -> str:
        text = str(ordinal)
        if not re.fullmatch(r"t(?:0|[1-9][0-9]*)", text):
            raise UnknownOpaqueIdentifierError(f"invalid target ordinal {ordinal!r}")
        index = int(text[1:])
        if index >= len(self._real_ids):
            raise UnknownOpaqueIdentifierError(f"unknown target ordinal {ordinal!r}")
        return self._real_ids[index]

    restore_ordinal = restore

    def restore_many(self, ordinals: Iterable[str]) -> list[str]:
        return [self.restore(ordinal) for ordinal in ordinals]

    restore_ids = restore_many

    def route_ids(self, values: Iterable[Any]) -> list[str]:
        return [self.to_ordinal(value) for value in values]

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": CONTRACT,
            "router": "opaque_target_ordinals_v1",
            "count": len(self._real_ids),
            "routing_digest": self._digest,
        }

    @property
    def real_ids(self) -> None:
        return None


def build_ordinal_router(real_ids: Sequence[Any]) -> OpaqueOrdinalRouter:
    return OpaqueOrdinalRouter(real_ids)


def opaque_target_ordinals(real_ids: Sequence[Any]) -> list[str]:
    return list(OpaqueOrdinalRouter(real_ids).ordinals)


def restore_target_ordinals(ordinals: Sequence[str], real_ids: Sequence[Any]) -> list[str]:
    router = OpaqueOrdinalRouter(real_ids)
    return router.restore_many(ordinals)


__all__ = [
    "AliasAmbiguityError",
    "CONTRACT",
    "CONTRACT_ID",
    "CONTRACT_VERSION",
    "FIT_SPLIT",
    "OpaqueOrdinalRouter",
    "OriginScopedStockNetPseudonymizer",
    "PseudonymizationCollisionError",
    "RawIdentifierFinding",
    "RawIdentifierLeakageError",
    "STOCKNET_PSEUDONYMIZATION_CONTRACT",
    "STOCKNET_PSEUDONYMIZATION_VERSION",
    "StockNetOriginPseudonymizer",
    "StockNetPseudonymization",
    "StockNetPseudonymizationError",
    "StockNetPseudonymizationProvenance",
    "StockNetPseudonymizer",
    "UnknownOpaqueIdentifierError",
    "UNKNOWN_POLICY",
    "assert_no_raw_identifiers",
    "assert_public_payload_safe",
    "build_ordinal_router",
    "fit_stocknet_pseudonymizer",
    "fit_origin_pseudonymizer",
    "fit_stocknet_origin_pseudonymizer",
    "opaque_target_ordinals",
    "restore_target_ordinals",
    "scan_payload_for_raw_identifiers",
    "scan_public_payload",
]
