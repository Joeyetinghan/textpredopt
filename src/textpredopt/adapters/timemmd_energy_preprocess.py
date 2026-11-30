"""Preprocessing helpers for the Time-MMD Energy gasoline-price domain.

The upstream corpus pairs a weekly U.S. retail gasoline price series with short
factual sentences that are attributed to a ``(start_date, end_date)`` window.
Nothing records when a sentence was written, and many sentences describe an
observation that falls *after* their own window. These helpers implement the two
pieces of preprocessing that follow from that: reading the two source shapes,
and recovering every explicit calendar date a sentence mentions so the adapter
can anchor on the latest one instead of trusting the window.
"""

from __future__ import annotations

import csv
import math
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable

from textpredopt.compat import dataclass

#: Short, stable SKU identifiers for the nine price series, keyed by a lowercase
#: substring of the upstream column header. ``OT`` is the national average and is
#: matched on the exact header instead of a substring.
SERIES_ID_BY_HEADER_KEYWORD: tuple[tuple[str, str], ...] = (
    ("new england", "new_england"),
    ("central atlantic", "central_atlantic"),
    ("lower atlantic", "lower_atlantic"),
    ("east coast", "east_coast"),
    ("midwest", "midwest"),
    ("gulf coast", "gulf_coast"),
    ("rocky mountain", "rocky_mountain"),
    ("west coast", "west_coast"),
)

#: Header of the national-average column in ``numerical/Energy/Energy.csv``.
NATIONAL_COLUMN = "OT"

#: SKU identifier assigned to :data:`NATIONAL_COLUMN`.
NATIONAL_SERIES_ID = "us_national"

_MONTH_NUMBERS: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}

_MONTH_ALTERNATION = "|".join(
    sorted(_MONTH_NUMBERS, key=len, reverse=True)
)
_MONTH = rf"(?:{_MONTH_ALTERNATION})\.?"
_ORDINAL = r"(?:st|nd|rd|th)?"

# Ordered by specificity. Earlier patterns win: once a span is consumed, later
# patterns may not reuse it, so "December 26, 2011" never also parses as the
# year-less "December 26".
_MONTH_DAY_YEAR = re.compile(
    rf"\b({_MONTH})\s+(\d{{1,2}}){_ORDINAL}\s*,?\s*(\d{{4}})\b", re.IGNORECASE
)
_DAY_MONTH_YEAR = re.compile(
    rf"\b(\d{{1,2}}){_ORDINAL}\s+({_MONTH})\s*,?\s*(\d{{4}})\b", re.IGNORECASE
)
_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_NUMERIC_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")
# A month and day with no year. The negative lookaheads keep "February 1980"
# from parsing as "February 19", which is the dominant false positive in the
# search corpus.
_MONTH_DAY = re.compile(
    rf"\b({_MONTH})\s+(\d{{1,2}}){_ORDINAL}(?!\s*,?\s*\d)(?!\d)", re.IGNORECASE
)
# A bare day of month. Only accepted after an explicit temporal preposition, so
# "the 40th President" and "the 5th largest supplier" are not read as dates.
_ORDINAL_DAY = re.compile(
    r"\b(?:on|as of|through|by|until|since|dated)\s+the\s+(\d{1,2})(?:st|nd|rd|th)\b",
    re.IGNORECASE,
)

#: Two-digit years at or above this value are read as 19xx, below it as 20xx.
_TWO_DIGIT_YEAR_PIVOT = 70


def parse_date(value: str | None) -> date | None:
    """Parse an ISO date or datetime string into a date, or return ``None``."""

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def _month_number(token: str) -> int | None:
    return _MONTH_NUMBERS.get(token.strip().rstrip(".").lower())


def _safe_date(year: int, month: int | None, day: int) -> date | None:
    if month is None:
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _nearest_year(month: int, day: int, reference: date) -> date | None:
    """Resolve a year-less month/day to the calendar year nearest ``reference``."""

    best: date | None = None
    for year in (reference.year - 1, reference.year, reference.year + 1):
        candidate = _safe_date(year, month, day)
        if candidate is None:
            continue
        if best is None or abs((candidate - reference).days) < abs(
            (best - reference).days
        ):
            best = candidate
    return best


def _resolve_ordinal_day(day: int, window_start: date, window_end: date) -> date | None:
    """Resolve a bare day of month against an unambiguous single-month window.

    A window that straddles two months leaves the month ambiguous, so the
    mention is ignored rather than guessed. Within a single-month window a day
    that falls well before the window is read as the following month, which is
    how "prices rose by the 3rd" reads at the end of a month.
    """

    if window_start.month != window_end.month or window_start.year != window_end.year:
        return None
    candidate = _safe_date(window_end.year, window_end.month, day)
    if candidate is None:
        return None
    if (window_end - candidate).days > 15:
        month = window_end.month % 12 + 1
        year = window_end.year + (1 if window_end.month == 12 else 0)
        return _safe_date(year, month, day)
    return candidate


def extract_mentioned_dates(
    text: str, *, window_start: date, window_end: date
) -> list[date]:
    """Return every explicit calendar date mentioned in one fact, sorted.

    Recognized forms are ISO ``YYYY-MM-DD``; ``Month D, YYYY`` and its
    abbreviated and ordinal spellings; ``D Month YYYY``; ``M/D/YY``; a year-less
    ``Month D`` resolved to the calendar year nearest ``window_end``; and a bare
    day of month, which is resolved only when ``window_start`` and ``window_end``
    share one month. Bare month-and-year mentions such as "February 1980" carry
    no day and are deliberately not treated as explicit dates.
    """

    found: list[date] = []
    consumed: list[tuple[int, int]] = []

    def claim(start: int, end: int) -> bool:
        if any(start < used_end and used_start < end for used_start, used_end in consumed):
            return False
        consumed.append((start, end))
        return True

    for match in _ISO.finditer(text):
        parsed = _safe_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if parsed is not None and claim(match.start(), match.end()):
            found.append(parsed)
    for match in _MONTH_DAY_YEAR.finditer(text):
        parsed = _safe_date(
            int(match.group(3)), _month_number(match.group(1)), int(match.group(2))
        )
        if parsed is not None and claim(match.start(), match.end()):
            found.append(parsed)
    for match in _DAY_MONTH_YEAR.finditer(text):
        parsed = _safe_date(
            int(match.group(3)), _month_number(match.group(2)), int(match.group(1))
        )
        if parsed is not None and claim(match.start(), match.end()):
            found.append(parsed)
    for match in _NUMERIC_SLASH.finditer(text):
        raw_year = int(match.group(3))
        if raw_year < 100:
            raw_year += 1900 if raw_year >= _TWO_DIGIT_YEAR_PIVOT else 2000
        parsed = _safe_date(raw_year, int(match.group(1)), int(match.group(2)))
        if parsed is not None and claim(match.start(), match.end()):
            found.append(parsed)
    for match in _MONTH_DAY.finditer(text):
        month = _month_number(match.group(1))
        parsed = (
            None
            if month is None
            else _nearest_year(month, int(match.group(2)), window_end)
        )
        if parsed is not None and claim(match.start(), match.end()):
            found.append(parsed)
    for match in _ORDINAL_DAY.finditer(text):
        parsed = _resolve_ordinal_day(
            int(match.group(1)), window_start=window_start, window_end=window_end
        )
        if parsed is not None and claim(match.start(), match.end()):
            found.append(parsed)
    return sorted(found)


def latest_mentioned_date(
    text: str, *, window_start: date, window_end: date
) -> date | None:
    """Return the latest explicit date a fact mentions, or ``None``."""

    mentioned = extract_mentioned_dates(
        text, window_start=window_start, window_end=window_end
    )
    return mentioned[-1] if mentioned else None


@dataclass(slots=True)
class PriceSeries:
    """The weekly nine-series price panel, ordered by observation date."""

    dates: list[date]
    series_ids: list[str]
    prices: dict[str, list[float]]

    def index_at_or_before(self, day: date) -> int | None:
        """Return the latest row index observed at or before ``day``."""

        low, high = 0, len(self.dates)
        while low < high:
            middle = (low + high) // 2
            if self.dates[middle] <= day:
                low = middle + 1
            else:
                high = middle
        return low - 1 if low > 0 else None

    def price_at(self, series_id: str, index: int) -> float:
        """Return one series value at one row index."""

        return self.prices[series_id][index]


@dataclass(slots=True)
class FactRow:
    """One textual fact with its declared window and its source file."""

    source: str
    source_file: str
    row_index: int
    window_start: date
    window_end: date
    text: str


def series_id_for_header(header: str) -> str | None:
    """Map an upstream numeric column header to a short SKU identifier."""

    if header.strip() == NATIONAL_COLUMN:
        return NATIONAL_SERIES_ID
    lowered = header.lower()
    for keyword, series_id in SERIES_ID_BY_HEADER_KEYWORD:
        if keyword in lowered:
            return series_id
    return None


def load_price_series(path: str | Path) -> PriceSeries:
    """Load ``numerical/Energy/Energy.csv`` into an ordered nine-series panel."""

    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in price series file: {source}")
    headers = [name for name in rows[0] if name not in {"date", "start_date", "end_date"}]
    mapping: dict[str, str] = {}
    for header in headers:
        series_id = series_id_for_header(header)
        if series_id is None:
            raise ValueError(f"Unrecognized price column in {source}: {header!r}")
        if series_id in mapping.values():
            raise ValueError(f"Duplicate price series {series_id!r} in {source}")
        mapping[header] = series_id
    series_ids = [mapping[header] for header in headers]
    dates: list[date] = []
    prices: dict[str, list[float]] = {series_id: [] for series_id in series_ids}
    for row in rows:
        observed = parse_date(row.get("date") or row.get("start_date"))
        if observed is None:
            raise ValueError(f"Unparseable date in {source}: {row.get('date')!r}")
        values = {}
        for header, series_id in mapping.items():
            raw = (row.get(header) or "").strip()
            if not raw:
                break
            try:
                values[series_id] = float(raw)
            except ValueError as exc:
                raise ValueError(f"Unparseable price in {source}: {raw!r}") from exc
        if len(values) != len(mapping):
            # A partially observed week cannot price nine coupled decisions.
            continue
        dates.append(observed)
        for series_id, value in values.items():
            prices[series_id].append(value)
    if dates != sorted(dates):
        order = sorted(range(len(dates)), key=lambda index: dates[index])
        dates = [dates[index] for index in order]
        prices = {
            series_id: [values[index] for index in order]
            for series_id, values in prices.items()
        }
    return PriceSeries(dates=dates, series_ids=series_ids, prices=prices)


def load_facts(path: str | Path, *, source: str, source_file: str) -> list[FactRow]:
    """Load one textual Energy CSV, discarding the model-generated ``preds``.

    ``preds`` holds forecast text produced by a language model, not an observed
    fact. It is never read here, so it cannot reach an instance.
    """

    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    facts: list[FactRow] = []
    for index, row in enumerate(rows):
        text = (row.get("fact") or "").strip()
        window_start = parse_date(row.get("start_date"))
        window_end = parse_date(row.get("end_date"))
        if not text or window_start is None or window_end is None:
            continue
        facts.append(
            FactRow(
                source=source,
                source_file=source_file,
                row_index=index,
                window_start=window_start,
                window_end=window_end,
                text=text,
            )
        )
    return facts


def holding_cost(price: float, holding_cost_rate: float) -> float:
    """Return the per-unit weekly carry cost of pre-buying at ``price``."""

    return float(holding_cost_rate) * float(price)


def realized_risk_event(
    *, price_at_anchor: float, price_at_target: float, holding_cost_per_unit: float
) -> int:
    """Return ``1`` when next week's price rises by more than the carry cost."""

    return int(
        float(price_at_target) - float(price_at_anchor) > float(holding_cost_per_unit)
    )


def expected_rise_magnitude(
    changes: Iterable[float],
    holding_costs: Iterable[float],
    *,
    floor: float,
) -> float:
    """Calibrate the mean week-over-week rise, conditional on the rise event.

    ``changes`` and ``holding_costs`` are paired training-window observations.
    The mean is taken over the weeks where the rise exceeded that week's carry
    cost, which is exactly the event the decision is scored on. When no training
    week triggered the event the calibration falls back to ``floor`` so the
    resulting loss stays strictly above the residual loss.
    """

    exceedances = [
        float(change)
        for change, cost in zip(changes, holding_costs)
        if float(change) > float(cost)
    ]
    if not exceedances:
        return float(floor)
    return max(float(floor), sum(exceedances) / len(exceedances))


def make_act_wait_costs(
    *,
    consumption_units: float,
    holding_cost_per_unit: float,
    expected_rise: float,
    residual_loss_fraction: float,
    money_decimals: int = 3,
) -> dict[str, float]:
    """Build the act/wait cost parameters for one series at one anchor.

    Acting means pre-buying next week's ``consumption_units`` at the anchor
    price and carrying them, so its deterministic cost is the carry cost.
    Waiting is free unless the risk event fires, in which case the extra outlay
    is the consumption times the calibrated rise magnitude. Costs are rounded to
    ``money_decimals`` so the exact integer-scaled knapsack solver can represent
    them at its default cost precision.
    """

    patch_cost = round(float(consumption_units) * float(holding_cost_per_unit), money_decimals)
    loss = round(float(consumption_units) * float(expected_rise), money_decimals)
    residual = round(float(residual_loss_fraction) * loss, money_decimals)
    costs = {
        "patch_cost": patch_cost,
        "wait_cost": 0.0,
        "loss_if_exploited": loss,
        "residual_loss_if_patched": residual,
    }
    if not all(math.isfinite(value) for value in costs.values()):
        raise ValueError("Act/wait costs must be finite")
    if costs["patch_cost"] <= 0.0:
        raise ValueError(
            "patch_cost must be positive; raise consumption_units or "
            "holding_cost_rate so the carry cost survives rounding"
        )
    if costs["loss_if_exploited"] <= costs["residual_loss_if_patched"]:
        raise ValueError("loss_if_exploited must exceed residual_loss_if_patched")
    return costs


def calendar_features(anchor: date) -> dict[str, Any]:
    """Return the anchor-time calendar covariates shared by all nine series."""

    return {
        "week_of_year": int(anchor.isocalendar()[1]),
        "month": int(anchor.month),
        "is_summer_driving_season": 5 <= anchor.month <= 9,
    }


def week_window(start: date) -> tuple[date, date]:
    """Return the inclusive seven-day window a weekly observation covers."""

    return start, start + timedelta(days=6)
