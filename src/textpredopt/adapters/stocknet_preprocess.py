"""Preprocessing helpers for the StockNet tweets-and-prices corpus.

StockNet pairs daily Yahoo Finance OHLCV bars with the tweets that mentioned
each ticker's cashtag on the same day. These helpers do the three things the
adapter needs and nothing else: read the two upstream file shapes, resolve the
decision anchor in real time so no tweet written after it can reach an
instance, and turn a next-day return into the cost parameters the shipped
``budget_knapsack`` and ``threshold_act_wait`` structures consume.

Two facts about the upstream files drive the code below.

*Prices need adjusting.* ``price/raw/<TICKER>.csv`` carries both ``Close`` and
``Adj Close``. The snapshot's ``Close`` is already split-adjusted by the vendor
but not dividend-adjusted, so a return computed from it drops by the dividend on
every ex-date: 528 ticker-days across 74 of the 88 tickers differ from the
adjusted return by more than 10 basis points, against a daily return standard
deviation near 1.3%. Every return here is computed from ``Adj Close``.

*Tweet files are not a clock.* ``tweet/raw/<TICKER>/<date>`` groups tweets into
day files, but the boundary is not UTC midnight: the file named ``2014-01-02``
holds tweets stamped from 2014-01-01T23:17Z onward. The filename is therefore
treated as a hint about which files to open and never as a timestamp. Every
tweet is filtered on its own parsed ``created_at``, which Twitter records with
an explicit UTC offset.
"""

from __future__ import annotations

import csv
import html
import json
import math
import re
from bisect import bisect_right
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence
from zoneinfo import ZoneInfo

from textpredopt.compat import dataclass, field

#: Exchange the corpus trades on. NYSE and NASDAQ both close at 16:00 local
#: time, and both observe US daylight saving, so one zone serves all 88 tickers.
EXCHANGE_TIMEZONE = ZoneInfo("America/New_York")

#: Regular-session close. Early closes (the day after Thanksgiving, Christmas
#: Eve) end at 13:00 local instead; the adapter still anchors at 16:00, which
#: only widens the text window by the three hours after an early close. Those
#: hours are still strictly before the target day opens, so they cannot carry
#: information about the label.
EXCHANGE_CLOSE_LOCAL = time(16, 0)

#: ``created_at`` format Twitter's v1.1 API emitted, as stored by StockNet.
TWITTER_TIMESTAMP_FORMAT = "%a %b %d %H:%M:%S %z %Y"

#: Sector of each of the 88 target tickers.
#:
#: Copied from ``StockTable`` in the pinned StockNet checkout, which the
#: upstream README describes as a facsimile of the appendix table of Xu and
#: Cohen (ACL 2018). The sector names are normalized to lowercase identifiers;
#: ``basic_materials`` corrects the upstream spelling "Basic Matierials". The
#: mapping is data, not a judgement: it is exactly the stratification the
#: source paper sampled its universe with (all 8 Conglomerates names, plus the
#: 10 largest by market capitalization in each of the other 8 sectors).
SECTOR_BY_TICKER: dict[str, str] = {
    "AAPL": "consumer_goods",
    "ABB": "industrial_goods",
    "ABBV": "healthcare",
    "AEP": "utilities",
    "AGFS": "conglomerates",
    "AMGN": "healthcare",
    "AMZN": "services",
    "BA": "industrial_goods",
    "BABA": "services",
    "BAC": "financial",
    "BBL": "basic_materials",
    "BCH": "financial",
    "BHP": "basic_materials",
    "BP": "basic_materials",
    "BRK-A": "financial",
    "BSAC": "financial",
    "BUD": "consumer_goods",
    "C": "financial",
    "CAT": "industrial_goods",
    "CELG": "healthcare",
    "CHL": "technology",
    "CHTR": "services",
    "CMCSA": "services",
    "CODI": "conglomerates",
    "CSCO": "technology",
    "CVX": "basic_materials",
    "D": "utilities",
    "DHR": "industrial_goods",
    "DIS": "services",
    "DUK": "utilities",
    "EXC": "utilities",
    "FB": "technology",
    "GD": "industrial_goods",
    "GE": "industrial_goods",
    "GMRE": "conglomerates",
    "GOOG": "technology",
    "HD": "services",
    "HON": "industrial_goods",
    "HRG": "conglomerates",
    "HSBC": "financial",
    "IEP": "conglomerates",
    "INTC": "technology",
    "JNJ": "healthcare",
    "JPM": "financial",
    "KO": "consumer_goods",
    "LMT": "industrial_goods",
    "MA": "financial",
    "MCD": "services",
    "MDT": "healthcare",
    "MMM": "industrial_goods",
    "MO": "consumer_goods",
    "MRK": "healthcare",
    "MSFT": "technology",
    "NEE": "utilities",
    "NGG": "utilities",
    "NVS": "healthcare",
    "ORCL": "technology",
    "PCG": "utilities",
    "PCLN": "services",
    "PEP": "consumer_goods",
    "PFE": "healthcare",
    "PG": "consumer_goods",
    "PICO": "conglomerates",
    "PM": "consumer_goods",
    "PPL": "utilities",
    "PTR": "basic_materials",
    "RDS-B": "basic_materials",
    "REX": "conglomerates",
    "SLB": "basic_materials",
    "SNP": "basic_materials",
    "SNY": "healthcare",
    "SO": "utilities",
    "SPLP": "conglomerates",
    "SRE": "utilities",
    "T": "technology",
    "TM": "consumer_goods",
    "TOT": "basic_materials",
    "TSM": "technology",
    "UL": "consumer_goods",
    "UN": "consumer_goods",
    "UNH": "healthcare",
    "UPS": "services",
    "UTX": "industrial_goods",
    "V": "financial",
    "VZ": "technology",
    "WFC": "financial",
    "WMT": "services",
    "XOM": "basic_materials",
}

#: The nine sector labels :data:`SECTOR_BY_TICKER` uses.
SECTORS: tuple[str, ...] = tuple(sorted(set(SECTOR_BY_TICKER.values())))

#: Weekday names used as a categorical covariate. A trading day is never a
#: weekend, so only five values ever appear.
WEEKDAY_NAMES: tuple[str, ...] = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)

#: Midpoint of the ``[0, 1]`` summary domain both shipped structures clamp
#: their uncertainty summary into. See :func:`centered_return`.
RETURN_CENTER = 0.5

_WHITESPACE = re.compile(r"\s+")


def parse_iso_date(value: str | None) -> date | None:
    """Parse an ISO ``YYYY-MM-DD`` string, or return ``None`` when empty."""

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return date.fromisoformat(text[:10])


def market_close_utc(day: date) -> datetime:
    """Return the UTC instant of the 16:00 exchange close on ``day``.

    Daylight saving moves that instant between 20:00Z and 21:00Z, which is why
    the conversion goes through the exchange's zone rather than a fixed offset.
    """

    local = datetime.combine(day, EXCHANGE_CLOSE_LOCAL, tzinfo=EXCHANGE_TIMEZONE)
    return local.astimezone(timezone.utc)


def parse_tweet_timestamp(value: str) -> datetime:
    """Parse one Twitter ``created_at`` string into an aware UTC datetime."""

    parsed = datetime.strptime(str(value).strip(), TWITTER_TIMESTAMP_FORMAT)
    return parsed.astimezone(timezone.utc)


def normalize_tweet_text(text: str) -> str:
    """Return tweet text with HTML entities resolved and whitespace collapsed.

    StockNet stores the API payload verbatim, so ``&amp;`` and ``&gt;`` appear
    as entities and newlines survive inside the 140-character body. Nothing
    else is rewritten: cashtags, hashtags, @-mentions and t.co links stay, both
    because the stock-movement literature reads this text as posted and because
    dropping them would be an untested preprocessing choice inside a benchmark
    whose subject is the text representation.
    """

    return _WHITESPACE.sub(" ", html.unescape(str(text))).strip()


@dataclass(slots=True)
class PriceBar:
    """One daily bar, adjusted close included."""

    day: date
    close: float
    adjusted_close: float
    volume: float


@dataclass(slots=True)
class PriceHistory:
    """One ticker's ordered daily bars, with index lookups."""

    ticker: str
    bars: list[PriceBar]
    index_by_day: dict[date, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.index_by_day = {bar.day: index for index, bar in enumerate(self.bars)}

    @property
    def days(self) -> list[date]:
        """Return the ordered trading days this history covers."""

        return [bar.day for bar in self.bars]

    def index_of(self, day: date) -> int | None:
        """Return the row index of an exact trading day, or ``None``."""

        return self.index_by_day.get(day)

    def adjusted_return(self, index: int, lag: int) -> float | None:
        """Return the ``lag``-day adjusted return ending at ``index``."""

        if lag <= 0 or index - lag < 0:
            return None
        start = self.bars[index - lag].adjusted_close
        if start <= 0.0:
            return None
        return self.bars[index].adjusted_close / start - 1.0

    def daily_log_returns(self, index: int, window: int) -> list[float] | None:
        """Return ``window`` daily log returns ending at ``index``."""

        if window <= 1 or index - window < 0:
            return None
        values: list[float] = []
        for offset in range(window):
            later = self.bars[index - offset].adjusted_close
            earlier = self.bars[index - offset - 1].adjusted_close
            if later <= 0.0 or earlier <= 0.0:
                return None
            values.append(math.log(later / earlier))
        return values

    def realized_volatility(self, index: int, window: int) -> float | None:
        """Return the sample standard deviation of daily log returns."""

        values = self.daily_log_returns(index, window)
        if values is None:
            return None
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        return math.sqrt(max(variance, 0.0))

    def volume_zscore(self, index: int, window: int) -> float | None:
        """Return the standardized trading volume of the bar at ``index``.

        The mean and standard deviation are taken over the ``window`` bars
        ending at ``index`` inclusive, so every input is observable at the
        anchor close. A window with no volume dispersion returns ``0.0``
        instead of dividing by zero.
        """

        if window <= 1 or index - window + 1 < 0:
            return None
        values = [bar.volume for bar in self.bars[index - window + 1 : index + 1]]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        deviation = math.sqrt(max(variance, 0.0))
        if deviation <= 0.0:
            return 0.0
        return (values[-1] - mean) / deviation


def load_price_history(path: str | Path, *, ticker: str) -> PriceHistory:
    """Load one ``price/raw/<TICKER>.csv`` into an ordered bar list.

    Rows with an unparseable date or a non-positive adjusted close are dropped
    rather than repaired: a bar the adapter cannot price is a bar it cannot
    build a decision on.
    """

    source = Path(path)
    bars: list[PriceBar] = []
    with source.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                day = parse_iso_date(row.get("Date"))
                adjusted = float(row["Adj Close"])
                close = float(row["Close"])
                volume = float(row["Volume"])
            except (KeyError, TypeError, ValueError):
                continue
            if day is None or adjusted <= 0.0 or close <= 0.0:
                continue
            bars.append(
                PriceBar(
                    day=day, close=close, adjusted_close=adjusted, volume=volume
                )
            )
    if not bars:
        raise ValueError(f"No usable price rows in {source}")
    bars.sort(key=lambda bar: bar.day)
    return PriceHistory(ticker=ticker, bars=bars)


@dataclass(slots=True)
class Tweet:
    """One tweet, reduced to the three fields an instance carries."""

    tweet_id: str
    created_at: datetime
    text: str


def load_tweets_for_day_file(path: str | Path) -> list[Tweet]:
    """Load one ``tweet/raw/<TICKER>/<date>`` JSON-lines file.

    Malformed lines and tweets with no usable text are skipped. Everything the
    upstream payload carries beyond ``id``, ``created_at`` and ``text`` --
    author profile, follower counts, entities, geolocation -- is dropped here
    and never reaches an instance.
    """

    source = Path(path)
    tweets: list[Tweet] = []
    with source.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
                created_at = parse_tweet_timestamp(payload["created_at"])
                text = normalize_tweet_text(payload["text"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
            if not text:
                continue
            tweet_id = str(payload.get("id_str") or payload.get("id") or "")
            if not tweet_id:
                continue
            tweets.append(Tweet(tweet_id=tweet_id, created_at=created_at, text=text))
    return tweets


def load_ticker_tweets(
    tweet_dir: str | Path,
    ticker: str,
    *,
    first_day: date | None = None,
    last_day: date | None = None,
) -> list[Tweet]:
    """Load one ticker's day files into a single time-ordered, deduplicated list.

    ``first_day`` and ``last_day`` bound which *files* are opened, not which
    tweets are kept; because the upstream file boundary is neither UTC nor
    exchange-local midnight, a file may hold tweets stamped a day either side
    of its own name. Callers window on :func:`tweets_in_window`, which reads
    the parsed timestamps, so a wider file span can never widen a window.
    """

    directory = Path(tweet_dir) / str(ticker)
    if not directory.is_dir():
        return []
    seen: set[str] = set()
    tweets: list[Tweet] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        try:
            named_day = date.fromisoformat(path.name)
        except ValueError:
            continue
        if first_day is not None and named_day < first_day - timedelta(days=1):
            continue
        if last_day is not None and named_day > last_day + timedelta(days=1):
            continue
        for tweet in load_tweets_for_day_file(path):
            if tweet.tweet_id in seen:
                continue
            seen.add(tweet.tweet_id)
            tweets.append(tweet)
    tweets.sort(key=lambda tweet: (tweet.created_at, tweet.tweet_id))
    return tweets


def tweets_in_window(
    tweets: Sequence[Tweet], *, window_start: datetime, window_end: datetime
) -> list[Tweet]:
    """Return the tweets stamped in ``(window_start, window_end]``.

    The bound is half-open at the start and closed at the end, so a tweet
    posted exactly at the anchor close is admitted and one posted a second
    later is not. ``tweets`` must be sorted by ``created_at``.
    """

    if window_end <= window_start:
        raise ValueError("window_end must be after window_start")
    stamps = [tweet.created_at for tweet in tweets]
    low = bisect_right(stamps, window_start)
    high = bisect_right(stamps, window_end)
    return list(tweets[low:high])


def load_tweets_in_window(
    tweet_dir: str | Path,
    ticker: str,
    *,
    window_start: datetime,
    window_end: datetime,
) -> list[Tweet]:
    """Return one ticker's tweets in ``(window_start, window_end]``, in time order."""

    return tweets_in_window(
        load_ticker_tweets(
            tweet_dir,
            ticker,
            first_day=window_start.date() - timedelta(days=1),
            last_day=window_end.date() + timedelta(days=1),
        ),
        window_start=window_start,
        window_end=window_end,
    )


def cap_tweets(
    tweets: Sequence[Tweet], *, max_count: int, max_characters: int
) -> list[Tweet]:
    """Trim a tweet window to the declared count and character caps.

    Both caps drop the oldest tweets first, so what survives is the text
    closest to the anchor. The result stays in chronological order.
    """

    if max_count <= 0 or max_characters <= 0:
        raise ValueError("Tweet caps must be positive")
    kept = list(tweets)[-int(max_count) :]
    total = sum(len(tweet.text) for tweet in kept)
    while len(kept) > 1 and total > int(max_characters):
        total -= len(kept[0].text)
        kept = kept[1:]
    return kept


def centered_return(realized_return: float) -> float:
    """Map a next-day return into the ``[0, 1]`` summary domain.

    Both shipped structures read their uncertainty summary as an event
    probability and clamp it into ``[0, 1]``: ``budget_knapsack`` through
    ``expected_loss_avoided`` and ``threshold_act_wait`` through
    ``choose_action``. A raw return would be truncated at both ends of that
    domain -- every loss collapsing onto 0 and destroying the ranking the
    knapsack needs -- so the cell carries ``0.5 + r`` instead. The map is
    affine and strictly increasing, so it preserves every ordering the
    optimizers take, and the cost parameters in :func:`make_portfolio_costs`
    subtract the 0.5 back out, leaving the realized objective exactly
    ``position_size * (r - transaction_cost_rate)``.

    Returns outside ``(-0.5, 0.5)`` would leave the domain. None occur in this
    corpus; the adapter counts any that do and the count is written into the
    dataset manifest.
    """

    return RETURN_CENTER + float(realized_return)


def make_portfolio_costs(
    *,
    position_size: float,
    transaction_cost_rate: float,
    money_decimals: int = 3,
) -> dict[str, float]:
    """Build the shared act/wait and knapsack cost parameters for one position.

    Writing ``q`` for ``position_size``, ``k`` for ``transaction_cost_rate``
    and ``c = 0.5 + r`` for the realized centered return, the four parameters
    below make the structures' own arithmetic read as portfolio accounting:

    * entering costs ``patch_cost = q * (1 + k)`` -- the capital committed plus
      its round-trip fee -- and that is the quantity the daily capital budget
      constrains in ``budget_knapsack``;
    * ``wait_cost + c * loss_if_exploited = 0.5q + (0.5 + r) q = q (1 + r)`` is
      the position's value at the next close, so the net realized objective of
      holding is ``q (1 + r) - q (1 + k) = q (r - k)``: the position's profit
      and loss after fees, negative exactly when the stock falls by less than
      the fee;
    * the knapsack's solve value ``clamp(c) * (loss - residual) = (0.5 + r) q``
      is affine and increasing in the predicted return, so ranking by it is
      ranking by predicted return times position size;
    * ``threshold_act_wait`` derives its threshold as
      ``(patch_cost - wait_cost) / (loss - residual) = 0.5 + k``, so it enters
      exactly when the predicted return exceeds the transaction cost.

    ``residual_loss_if_patched`` is zero because a held position has no
    outcome-dependent cost beyond its own return; the fee is already charged
    unconditionally in ``patch_cost``.
    """

    quantity = float(position_size)
    rate = float(transaction_cost_rate)
    if not math.isfinite(quantity) or quantity <= 0.0:
        raise ValueError("position_size must be finite and positive")
    if not math.isfinite(rate) or rate < 0.0:
        raise ValueError("transaction_cost_rate must be finite and non-negative")
    costs = {
        "patch_cost": round(quantity * (1.0 + rate), money_decimals),
        "wait_cost": round(RETURN_CENTER * quantity, money_decimals),
        "loss_if_exploited": round(quantity, money_decimals),
        "residual_loss_if_patched": 0.0,
    }
    if costs["patch_cost"] <= 0.0:
        raise ValueError("patch_cost must be positive")
    if costs["loss_if_exploited"] <= costs["residual_loss_if_patched"]:
        raise ValueError("loss_if_exploited must exceed residual_loss_if_patched")
    return costs


def realized_position_value(
    *, position_size: float, transaction_cost_rate: float, realized_return: float
) -> float:
    """Return the profit of holding one position, net of its round-trip fee.

    This is the closed form of what ``BudgetKnapsackStructure`` and
    ``ThresholdActWaitStructure`` compute from
    :func:`make_portfolio_costs`; the tests assert the two agree.
    """

    return float(position_size) * (
        float(realized_return) - float(transaction_cost_rate)
    )


def add_months(day: date, months: int) -> date:
    """Return ``day`` shifted by whole calendar months, clamped to month end."""

    month_index = day.month - 1 + int(months)
    year = day.year + month_index // 12
    month = month_index % 12 + 1
    last_day = [
        31,
        29 if (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)) else 28,
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ][month - 1]
    return date(year, month, min(day.day, last_day))


def highest_trailing_volatility_window(
    *,
    candidate_days: Sequence[date],
    volatility_by_day: dict[date, float],
    window_months: int,
    window_end_limit: date,
) -> tuple[date, date]:
    """Choose the regime window by volatility observed before it opens.

    ``volatility_by_day[d]`` must be a cross-sectional volatility statistic
    computed from bars strictly before ``d``. The window that starts at the
    ``d`` maximizing it is therefore selected without reading a single price
    from inside the window, which is what makes the split definition
    pre-anchor. Ties take the earliest start, so the choice is deterministic.

    Returns the inclusive start and exclusive end of the window.
    """

    if window_months <= 0:
        raise ValueError("window_months must be positive")
    eligible = [
        day
        for day in candidate_days
        if day in volatility_by_day and add_months(day, window_months) <= window_end_limit
    ]
    if not eligible:
        raise ValueError("No candidate start day leaves room for the regime window")
    best = max(eligible, key=lambda day: (volatility_by_day[day], -day.toordinal()))
    return best, add_months(best, window_months)


def cross_sectional_mean(values: Iterable[float]) -> float | None:
    """Return the mean of a non-empty iterable of finite floats."""

    collected = [float(value) for value in values if math.isfinite(float(value))]
    if not collected:
        return None
    return sum(collected) / len(collected)


def instance_identifier(ticker: str, target_day: date) -> str:
    """Return the stable identifier of one (ticker, trading day) instance."""

    return f"stocknet::{ticker}::{target_day.isoformat()}"


def sector_of(ticker: str) -> str:
    """Return a ticker's sector, or ``unknown`` when it is off the table."""

    return SECTOR_BY_TICKER.get(str(ticker).upper(), "unknown")


def weekday_name(day: date) -> str:
    """Return the lowercase weekday name of ``day``."""

    return WEEKDAY_NAMES[day.weekday()]


def document_metadata(tweet: Tweet, *, ticker: str, anchor: datetime) -> dict[str, Any]:
    """Return the metadata one tweet document carries into an instance."""

    return {
        "source": "stocknet_tweet",
        "ticker": str(ticker),
        "created_at_utc": tweet.created_at.isoformat(),
        "anchor_utc": anchor.isoformat(),
        "text_provenance": "as_of_anchor",
    }
