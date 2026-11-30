"""StockNet social-media-informed portfolio-selection provider.

One instance is one ticker on one target trading day ``t``. The anchor is the
exchange close on the previous trading day ``t-1``. A long-only investor
reads the tweets posted in the 24 hours ending at that close and decides how
much of the stock to hold into ``t``. The instance is scored on the realized
return net of a declared transaction cost.

The primary and public formulation is
``portfolio_formulation="continuous_mean_variance"``. It builds a long-only
mean-variance CVXPY portfolio. The target is the next trading day's excess
return over a declared cash rate. Each instance carries a pre-anchor sample
covariance row and the full covariance matrix, built from up to
``covariance_lookback_days`` days of returns strictly before the anchor
close, and a previous portfolio weight. Both are attached per coupled
trading day: the set of assets anchored on the same target day, so the
optimizer solves that day's assets jointly instead of one at a time.

``portfolio_formulation="legacy_binary"`` keeps the archived binary knapsack
behaviour: the centered return ``c = 0.5 + r``, the cost parameters from
:func:`textpredopt.adapters.stocknet_preprocess.make_portfolio_costs`, and coupling by a
daily capital budget instead of by covariance. This formulation exists only
to reproduce the archived StockNet cell. It is not part of the public cell.

The anchor date is kept in ``optimization_metadata``. It is deliberately
excluded from ``structured_covariates.context`` because ``test_ood_style``
is a ticker hold-out that overlaps the training period in time. A per-date
coefficient fitted on the in-sample tickers' same-day labels would encode
the market's realized return on the target day, and applying it to a
held-out name anchored on that date is a look-ahead. The other real cells in
this repository carry the anchor date as a feature safely, because their
splits never share a date.

Every tweet's timing is checked against the anchor close. Each tweet
carries its own ``created_at`` timestamp with a UTC offset, and a tweet is
admitted only when that timestamp falls at or before the anchor close. See
``tasks/stocknet_portfolio/datasheet.md`` for the construction, licensing and
pretraining-exposure statements.
"""

from __future__ import annotations

import random
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import numpy as np

from textpredopt.adapters.base import BaseProvider
from textpredopt.adapters.stocknet_preprocess import (
    SECTOR_BY_TICKER,
    PriceHistory,
    Tweet,
    cap_tweets,
    centered_return,
    cross_sectional_mean,
    document_metadata,
    highest_trailing_volatility_window,
    instance_identifier,
    load_price_history,
    load_ticker_tweets,
    make_portfolio_costs,
    market_close_utc,
    normalize_tweet_text,
    parse_iso_date,
    sector_of,
    tweets_in_window,
    weekday_name,
)
from textpredopt.compat import dataclass, field
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.harness.schemas import Instance, TextDocument

#: Provenance states this provider may declare for its tweet documents.
#:
#: ``as_of_anchor`` is the only one it uses and the only one it can defend:
#: every tweet carries its own authoring timestamp, and the window filter is a
#: strict comparison against the anchor close. ``anchor_reconstructed`` is
#: reserved for a corpus whose text had to be rebuilt as of the anchor; setting
#: it here would claim a reconstruction that did not happen.
TEXT_PROVENANCE_VALUES = frozenset({"as_of_anchor"})

#: Meaning of each frozen split name for this cell.
#:
#: ``test_ood_style`` is a held-out sector rather than a later period, so it
#: carries the in-distribution semantic; ``test_ood_regime`` is a high-
#: volatility window carved out of the evaluation period and is the one split
#: whose price behaviour is deliberately unlike training.
DEFAULT_SPLIT_SEMANTICS: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "test_id": "test_id",
    "test_ood_style": "test_id",
    "test_ood_regime": "test_future",
}

#: Largest calendar gap tolerated between the anchor bar and the target bar.
#: A weekend plus a Monday holiday is four days; anything longer is a halt or a
#: data gap, and calling that a "next-day" return would misstate the horizon.
MAX_TARGET_GAP_DAYS = 5
PAPER_EARLY_CLOSES = frozenset({
    date(2014, 7, 3), date(2014, 11, 28), date(2014, 12, 24),
    date(2015, 11, 27), date(2015, 12, 24),
})


def _covariance_from_rows(rows: list[list[float]], ridge: float) -> np.ndarray:
    """Return a finite PSD sample covariance for aligned return rows.

    This small adapter-local helper deliberately does not import the decision
    structure. Materializing data must remain usable when an optimizer is not
    installed, and keeping the estimator here also makes the as-of cutoff a
    property of the data layer rather than of a solve-time implementation.
    """

    matrix = np.asarray(rows, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 1:
        raise ValueError("At least two aligned return rows are required")
    covariance = np.atleast_2d(np.cov(matrix, rowvar=False, ddof=1))
    covariance = (covariance + covariance.T) / 2.0
    covariance += float(ridge) * np.eye(covariance.shape[0])
    return covariance


@dataclass(slots=True)
class _Candidate:
    """One eligible (ticker, trading day) decision before sampling."""

    ticker: str
    anchor_day: date
    target_day: date
    anchor_close_utc: datetime
    realized_return: float
    covariates: dict[str, Any]
    tweets: list[Tweet]
    covariance_assets: list[str] = field(default_factory=list)
    covariance_row: list[float] = field(default_factory=list)
    covariance_matrix: list[list[float]] = field(default_factory=list)
    covariance_observations: int = 0
    covariance_start_date: str = ""
    covariance_end_date: str = ""
    previous_weights: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class StockNetPortfolioProvider(BaseProvider):
    """Build (ticker, trading day) portfolio instances from StockNet."""

    dataset_id: str
    price_dir: str
    tweet_dir: str

    split_semantics: dict[str, str] = field(default_factory=dict)

    tickers: list[str] | None = None
    holdout_sector: str = "healthcare"

    min_target_date: str = "2014-01-01"
    train_end_date: str = "2015-07-31"
    val_end_date: str = "2015-09-30"
    label_observation_date: str = "2016-01-01"

    regime_window_months: int = 2
    min_val_trading_days: int = 10

    lookback_days: int = 20
    text_window_hours: int = 24
    max_tweets_per_instance: int = 20
    max_text_characters: int = 3000

    position_size: float = 1000.0
    transaction_cost_rate: float = 0.0010
    budget_fraction: float = 0.25

    portfolio_formulation: str = "legacy_binary"
    cash_rate_daily: float = 0.0
    risk_aversion: float = 5.0
    position_limit: float = 0.10
    turnover_cost: float = 0.0010
    covariance_lookback_days: int = 60
    covariance_ridge: float = 1e-8
    enable_regime_split: bool = True

    sampling_blocks: int = 5
    sampling_salt: str = "v1"

    label_type: str = "next_day_close_to_close_return"
    text_provenance: str = "as_of_anchor"
    paper_clock: bool = False

    _metadata: dict[str, Any] = field(default_factory=dict, repr=False)
    _candidates: dict[str, list[_Candidate]] | None = field(default=None, repr=False)

    # ---------------------------------------------------------------- loading

    def _resolved_tickers(self) -> list[str]:
        if self.tickers is not None:
            return sorted({str(ticker).upper() for ticker in self.tickers})
        directory = Path(self.price_dir)
        available = {path.stem.upper() for path in directory.glob("*.csv")}
        return sorted(available & set(SECTOR_BY_TICKER))

    def _price_histories(self, tickers: list[str]) -> dict[str, PriceHistory]:
        histories: dict[str, PriceHistory] = {}
        for ticker in tickers:
            path = Path(self.price_dir) / f"{ticker}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing StockNet price file: {path}")
            histories[ticker] = load_price_history(path, ticker=ticker)
        return histories

    # ------------------------------------------------------------- candidates

    def _covariates(self, history: PriceHistory, anchor_index: int) -> dict[str, Any] | None:
        """Return the anchor-time covariates, or ``None`` when history is short."""

        window = int(self.lookback_days)
        return_lags = {}
        for lag in (1, 5, window):
            value = history.adjusted_return(anchor_index, lag)
            if value is None:
                return None
            return_lags[f"return_lag_{lag}"] = float(value)
        volatility = history.realized_volatility(anchor_index, window)
        volume_z = history.volume_zscore(anchor_index, window)
        if volatility is None or volume_z is None:
            return None
        return {
            "sku_id": history.ticker,
            "sector": sector_of(history.ticker),
            **return_lags,
            f"realized_volatility_{window}": float(volatility),
            f"volume_zscore_{window}": float(volume_z),
        }

    def _candidates_for_ticker(
        self,
        history: PriceHistory,
        *,
        first_target: date,
        last_target: date,
        assign_split: Callable[[str, date], str],
        counters: dict[str, dict[str, int]],
    ) -> list[tuple[str, _Candidate]]:
        """Return this ticker's eligible instances, tagged with their split.

        Every candidate is assigned to a split *before* its text is looked at,
        so the zero-tweet exclusions can be counted per split rather than only
        in total.
        """

        window_hours = timedelta(hours=int(self.text_window_hours))
        tweets = load_ticker_tweets(
            self.tweet_dir,
            history.ticker,
            first_day=first_target - timedelta(days=3),
            last_day=last_target,
        )
        if self.paper_clock:
            # The published builder normalized both IDs and text again before capping.
            normalized = []
            seen_ids: set[str] = set()
            for tweet in tweets:
                tweet_id = tweet.tweet_id.strip()
                text = normalize_tweet_text(tweet.text)
                if not tweet_id or not text or tweet_id in seen_ids:
                    continue
                seen_ids.add(tweet_id)
                normalized.append(Tweet(tweet_id, tweet.created_at, text))
            tweets = sorted(normalized, key=lambda tweet: (tweet.created_at, tweet.tweet_id))
        rows: list[tuple[str, _Candidate]] = []
        for target_index in range(1, len(history.bars)):
            target_bar = history.bars[target_index]
            if not first_target <= target_bar.day <= last_target:
                continue
            split = assign_split(history.ticker, target_bar.day)
            anchor_bar = history.bars[target_index - 1]
            if (target_bar.day - anchor_bar.day).days > MAX_TARGET_GAP_DAYS:
                counters[split]["dropped_target_gap"] += 1
                continue
            covariates = self._covariates(history, target_index - 1)
            if covariates is None:
                counters[split]["dropped_short_history"] += 1
                continue
            if self.paper_clock and anchor_bar.day.year not in (2014, 2015):
                continue
            anchor = market_close_utc(anchor_bar.day)
            if self.paper_clock and anchor_bar.day in PAPER_EARLY_CLOSES:
                anchor -= timedelta(hours=3)
            window = tweets_in_window(
                tweets, window_start=anchor - window_hours, window_end=anchor
            )
            counters[split]["eligible_before_text"] += 1
            if not window:
                counters[split]["dropped_no_tweets"] += 1
                continue
            rows.append(
                (
                    split,
                    _Candidate(
                        ticker=history.ticker,
                        anchor_day=anchor_bar.day,
                        target_day=target_bar.day,
                        anchor_close_utc=anchor,
                        realized_return=(
                            target_bar.adjusted_close / anchor_bar.adjusted_close - 1.0
                        ),
                        covariates=covariates,
                        tweets=cap_tweets(
                            window,
                            max_count=int(self.max_tweets_per_instance),
                            max_characters=int(self.max_text_characters),
                        ),
                    ),
                )
            )
        return rows

    # ------------------------------------------------------------ regime window

    def _regime_window(
        self,
        histories: dict[str, PriceHistory],
        in_sample: list[str],
        *,
        val_start: date,
        val_end: date,
        last_target: date,
    ) -> tuple[date, date]:
        """Pick the highest-volatility window using only pre-window prices.

        Two constraints bound the search. The window must **open inside the
        validation period**, which keeps all four temporal splits contiguous:
        validation runs from its start to the window, the window follows, and
        ``test_id`` is whatever remains of the evaluation period after it. A
        window opening in the middle of the test period would instead leave
        ``test_id`` in two pieces straddling it, and split integrity could no
        longer order the two by date. The window must also close inside the
        evaluation period, so no candidate runs past the last observed label.

        The first ``min_val_trading_days`` of the validation period are excluded
        as candidate starts so that validation keeps a usable block for
        hyperparameter selection.

        Each remaining candidate is scored by the cross-sectional mean of
        trailing realized volatility measured on the bars strictly before it,
        so no price from inside the window enters its own selection.
        """

        market_days = sorted(
            {
                bar.day
                for ticker in in_sample
                for bar in histories[ticker].bars
                if val_start <= bar.day <= val_end
            }
        )
        if len(market_days) <= int(self.min_val_trading_days):
            raise ValueError(
                "Too few validation trading days to carve a regime window; "
                "widen the validation period or lower min_val_trading_days"
            )
        candidates = market_days[int(self.min_val_trading_days) :]
        volatility_by_day: dict[date, float] = {}
        for day in candidates:
            values = []
            for ticker in in_sample:
                history = histories[ticker]
                index = history.index_of(day)
                if index is None or index < 1:
                    continue
                measured = history.realized_volatility(index - 1, int(self.lookback_days))
                if measured is not None:
                    values.append(measured)
            mean = cross_sectional_mean(values)
            if mean is not None:
                volatility_by_day[day] = mean
        return highest_trailing_volatility_window(
            candidate_days=candidates,
            volatility_by_day=volatility_by_day,
            window_months=int(self.regime_window_months),
            window_end_limit=last_target + timedelta(days=1),
        )

    # ----------------------------------------------------------------- splits

    def _attach_covariance_rows(
        self,
        by_split: dict[str, list[_Candidate]],
        histories: dict[str, PriceHistory],
    ) -> None:
        """Attach a pre-anchor covariance row to every asset-day instance."""

        lookback = int(self.covariance_lookback_days)
        if lookback < 2:
            raise ValueError("covariance_lookback_days must be at least two")
        for rows in by_split.values():
            by_day: dict[tuple[date, date], list[_Candidate]] = {}
            for candidate in rows:
                # The target day normally identifies the anchor uniquely. Keep
                # the anchor in the key as well: a ticker with a missing bar
                # must never borrow a covariance matrix from a different
                # decision origin.
                by_day.setdefault(
                    (candidate.target_day, candidate.anchor_day), []
                ).append(candidate)
            for candidates in by_day.values():
                assets = sorted(candidate.ticker for candidate in candidates)
                return_by_asset: dict[str, dict[date, float]] = {}
                for asset in assets:
                    history = histories[asset]
                    anchor = candidates[0].anchor_day
                    values: dict[date, float] = {}
                    for index in range(1, len(history.bars)):
                        bar = history.bars[index]
                        # The covariance is an as-of-origin input.  Exclude
                        # the bar on the anchor date itself so that the last
                        # observation ends strictly before the exchange close
                        # at which the decision is made.  In particular, a
                        # mutation of the anchor-day price cannot change this
                        # matrix.
                        if bar.day >= anchor:
                            break
                        previous = history.bars[index - 1]
                        values[bar.day] = (
                            bar.adjusted_close / previous.adjusted_close - 1.0
                        )
                    return_by_asset[asset] = values
                shared_days = sorted(
                    set.intersection(
                        *(set(return_by_asset[asset]) for asset in assets)
                    )
                )[-lookback:]
                if len(shared_days) < 2:
                    raise ValueError(
                        f"Too little aligned price history before {candidates[0].anchor_day}"
                    )
                matrix = [
                    [return_by_asset[asset][day] for asset in assets]
                    for day in shared_days
                ]
                covariance = _covariance_from_rows(matrix, float(self.covariance_ridge))
                asset_index = {asset: index for index, asset in enumerate(assets)}
                for candidate in candidates:
                    candidate.covariance_assets = list(assets)
                    candidate.covariance_row = covariance[
                        asset_index[candidate.ticker]
                    ].tolist()
                    candidate.covariance_matrix = covariance.tolist()
                    candidate.covariance_observations = len(shared_days)
                    candidate.covariance_start_date = shared_days[0].isoformat()
                    candidate.covariance_end_date = shared_days[-1].isoformat()
                    candidate.previous_weights = {
                        asset: 1.0 / len(assets) for asset in assets
                    }

    def _build_candidates(self) -> dict[str, list[_Candidate]]:
        if self._candidates is not None:
            return self._candidates
        if self.text_provenance not in TEXT_PROVENANCE_VALUES:
            raise ValueError(
                f"text_provenance must be one of {sorted(TEXT_PROVENANCE_VALUES)}"
            )
        if self.portfolio_formulation not in {
            "legacy_binary",
            "continuous_mean_variance",
        }:
            raise ValueError(
                "portfolio_formulation must be 'legacy_binary' or "
                "'continuous_mean_variance'"
            )
        # next_day_close_to_close_return is accepted here only as a
        # compatibility alias for next_day_excess_return.
        if self.portfolio_formulation == "continuous_mean_variance" and self.label_type not in {
            "next_day_close_to_close_return",
            "next_day_excess_return",
        }:
            raise ValueError(
                "continuous_mean_variance requires label_type="
                "'next_day_excess_return'"
            )
        if not isinstance(self.covariance_lookback_days, int) or int(
            self.covariance_lookback_days
        ) < 2:
            raise ValueError("covariance_lookback_days must be at least two")
        if not math.isfinite(float(self.cash_rate_daily)):
            raise ValueError("cash_rate_daily must be finite")
        if not math.isfinite(float(self.covariance_ridge)) or float(
            self.covariance_ridge
        ) < 0.0:
            raise ValueError("covariance_ridge must be finite and non-negative")
        tickers = self._resolved_tickers()
        if not tickers:
            raise ValueError(f"No StockNet price files found under {self.price_dir}")
        histories = self._price_histories(tickers)
        first_target = parse_iso_date(self.min_target_date)
        last_target = parse_iso_date(self.label_observation_date)
        train_end = parse_iso_date(self.train_end_date)
        val_end = parse_iso_date(self.val_end_date)
        if first_target is None or last_target is None or train_end is None or val_end is None:
            raise ValueError("Split boundary dates must all be ISO dates")
        if not first_target <= train_end < val_end < last_target:
            raise ValueError("Split boundary dates must be strictly increasing")
        holdout = str(self.holdout_sector).strip().lower()
        holdout_tickers = {
            ticker for ticker in tickers if sector_of(ticker) == holdout
        } if holdout else set()
        if holdout and not holdout_tickers:
            raise ValueError(f"holdout_sector {self.holdout_sector!r} matches no ticker")
        in_sample = [ticker for ticker in tickers if ticker not in holdout_tickers]
        if not in_sample:
            raise ValueError("Holding out that sector leaves no in-sample tickers")

        val_start = train_end + timedelta(days=1)
        if self.enable_regime_split:
            regime_start, regime_end = self._regime_window(
                histories,
                in_sample,
                val_start=val_start,
                val_end=val_end,
                last_target=last_target,
            )
        else:
            regime_start = last_target + timedelta(days=1)
            regime_end = regime_start

        def assign_split(ticker: str, target_day: date) -> str:
            if ticker in holdout_tickers:
                return "test_ood_style"
            if target_day <= train_end:
                return "train"
            if regime_start <= target_day < regime_end:
                return "test_ood_regime"
            if target_day <= val_end:
                return "val"
            return "test_id"

        counters: dict[str, dict[str, int]] = {
            split: {
                "eligible_before_text": 0,
                "dropped_no_tweets": 0,
                "dropped_short_history": 0,
                "dropped_target_gap": 0,
            }
            for split in VALID_SPLITS
        }
        by_split: dict[str, list[_Candidate]] = {split: [] for split in VALID_SPLITS}
        for ticker in tickers:
            for split, candidate in self._candidates_for_ticker(
                histories[ticker],
                first_target=first_target,
                last_target=last_target,
                assign_split=assign_split,
                counters=counters,
            ):
                by_split[split].append(candidate)
        for rows in by_split.values():
            rows.sort(key=lambda row: (row.target_day, row.ticker))
        if self.portfolio_formulation == "continuous_mean_variance":
            self._attach_covariance_rows(by_split, histories)
        self._candidates = by_split
        eligible_total = sum(
            counters[split]["eligible_before_text"] for split in VALID_SPLITS
        )
        excluded_total = sum(
            counters[split]["dropped_no_tweets"] for split in VALID_SPLITS
        )
        self._metadata = {
            "tickers": len(tickers),
            "holdout_sector": holdout,
            "holdout_tickers": sorted(holdout_tickers),
            "in_sample_tickers": len(in_sample),
            "regime_window": {
                "start": regime_start.isoformat(),
                "end_exclusive": regime_end.isoformat(),
                "rule": (
                    "The contiguous window of "
                    f"{int(self.regime_window_months)} calendar months whose start "
                    "day maximizes the cross-sectional mean of "
                    f"{int(self.lookback_days)}-day trailing realized volatility "
                    "measured on bars strictly before that day, over the "
                    "validation period's trading days after the first "
                    f"{int(self.min_val_trading_days)}. Opening the window "
                    "inside validation keeps all four temporal splits "
                    "contiguous and chronologically ordered."
                ),
            },
            "candidate_counts_by_split": {
                split: dict(values) for split, values in counters.items()
            },
            "zero_tweet_exclusion_rate": (
                excluded_total / eligible_total if eligible_total else None
            ),
            "zero_tweet_exclusion_rate_by_split": {
                split: (
                    counters[split]["dropped_no_tweets"]
                    / counters[split]["eligible_before_text"]
                    if counters[split]["eligible_before_text"]
                    else None
                )
                for split in VALID_SPLITS
            },
            "eligible_by_split": {split: len(rows) for split, rows in by_split.items()},
            "position_size": float(self.position_size),
            "transaction_cost_rate": float(self.transaction_cost_rate),
            "text_provenance": self.text_provenance,
            "returns_outside_summary_domain": sum(
                1
                for rows in by_split.values()
                for row in rows
                if abs(row.realized_return) >= 0.5
            ),
        }
        return by_split

    def _sample(self, rows: list[_Candidate], *, split: str, seed: int) -> list[_Candidate]:
        """Take one seed's disjoint block of a split's eligible trading days.

        The unit sampled is the trading day, not the instance, for two reasons.
        The first is the decision itself: the day is the coupling group the
        capital budget applies to, so thinning a day would replace "hold the
        best quarter of today's candidate book" with "hold the best quarter of
        a random fifth of it". The second is replication. The split's distinct
        trading days are permuted once with a fixed, seed-independent stream
        and cut into ``sampling_blocks`` equal blocks; seed ``s`` takes block
        ``s mod sampling_blocks``, so no two of the first ``sampling_blocks``
        seeds share a single instance. That is what makes a paired bootstrap
        over the seeds a bootstrap over independent replications rather than
        over one dataset counted several times, which is the defect retraction
        R1 records and check B10 measures. It also bounds how many independent
        seeds exist: past ``sampling_blocks`` the blocks repeat exactly.

        ``sampling_blocks`` of one, or a split with fewer days than blocks,
        returns the whole pool.
        """

        blocks = int(self.sampling_blocks)
        if blocks <= 1:
            return list(rows)
        days = sorted({row.target_day for row in rows})
        if len(days) < blocks:
            return list(rows)
        order = list(days)
        random.Random(f"{self.dataset_id}:{split}:{self.sampling_salt}").shuffle(order)
        per_block = len(days) // blocks
        offset = (int(seed) % blocks) * per_block
        chosen = set(order[offset : offset + per_block])
        return [row for row in rows if row.target_day in chosen]

    # -------------------------------------------------------------- assembly

    def _split_semantic(self, split: str) -> str:
        return str(self.split_semantics.get(split, DEFAULT_SPLIT_SEMANTICS[split]))

    def _text_documents(self, candidate: _Candidate) -> list[TextDocument]:
        return [
            TextDocument(
                doc_id=f"tweet-{tweet.tweet_id}",
                doc_type="tweet",
                text=tweet.text,
                metadata=document_metadata(
                    tweet,
                    ticker=candidate.ticker,
                    anchor=candidate.anchor_close_utc,
                ),
            )
            for tweet in candidate.tweets
        ]

    def _instance(self, candidate: _Candidate, split: str) -> Instance:
        continuous = self.portfolio_formulation == "continuous_mean_variance"
        costs = (
            make_portfolio_costs(
                position_size=float(self.position_size),
                transaction_cost_rate=float(self.transaction_cost_rate),
            )
            if not continuous
            else None
        )
        excess_return = float(candidate.realized_return) - float(self.cash_rate_daily)
        outcome = excess_return if continuous else centered_return(candidate.realized_return)
        label_type = str(self.label_type)
        if continuous and label_type == "next_day_close_to_close_return":
            # next_day_close_to_close_return is a compatibility alias for
            # next_day_excess_return here. Keep the legacy default
            # backwards-compatible while making a continuous instance
            # self-describing: the model target is the return in excess of
            # the declared cash rate.
            label_type = "next_day_excess_return"
        context: dict[str, Any] = {
            "task_type": "stocknet_portfolio",
            "horizon_days": 1,
            "label_type": label_type,
            "label_observation_date": self.label_observation_date,
            "num_text_docs": len(candidate.tweets),
            "target_weekday": weekday_name(candidate.target_day),
            "split_semantic": self._split_semantic(split),
        }
        if not continuous:
            context.update(
                {
                    "position_size": float(self.position_size),
                    "transaction_cost_rate": float(self.transaction_cost_rate),
                }
            )
        target = {
            "sku_id": candidate.ticker,
            "realized_demand": float(outcome),
            "realized_risk_event": float(outcome),
            # In the continuous cell the model target itself is the excess
            # return. Preserve the raw close-to-close quantity under an
            # explicitly named diagnostic field rather than overloading the
            # target field with a legacy binary-cell convention.
            "realized_return": float(
                excess_return if continuous else candidate.realized_return
            ),
            "label_type": label_type,
            "anchor_date": candidate.anchor_day.isoformat(),
            "target_date": candidate.target_day.isoformat(),
            "oracle_quantiles": {
                "q10": float(outcome),
                "q50": float(outcome),
                "q90": float(outcome),
            },
        }
        if continuous:
            target["close_to_close_return"] = float(candidate.realized_return)
        return Instance(
            instance_id=instance_identifier(candidate.ticker, candidate.target_day),
            split=split,
            text_docs=self._text_documents(candidate),
            structured_covariates={"context": context, "skus": [candidate.covariates]},
            semantic_targets_optional=None,
            uncertainty_targets={"sku_targets": [target]},
            optimization_metadata=self._optimization_metadata(
                candidate, continuous=continuous, costs=costs
            ),
        )

    def _optimization_metadata(
        self,
        candidate: _Candidate,
        *,
        continuous: bool,
        costs: dict[str, float] | None,
    ) -> dict[str, Any]:
        """Build structure parameters without relabeling legacy cost fields."""

        metadata: dict[str, Any] = {
            "optimizer_type": (
                "mean_variance_portfolio" if continuous else "budget_knapsack"
            ),
            "text_provenance": self.text_provenance,
            "coupling_key": candidate.target_day.isoformat(),
            "trading_day": candidate.target_day.isoformat(),
            "anchor_date": candidate.anchor_day.isoformat(),
            "target_date": candidate.target_day.isoformat(),
            "anchor_utc": candidate.anchor_close_utc.isoformat(),
        }
        if continuous:
            metadata.update(
                {
                    "cash_rate_daily": float(self.cash_rate_daily),
                    "risk_aversion": float(self.risk_aversion),
                    "position_limit": float(self.position_limit),
                    "turnover_cost": float(self.turnover_cost),
                    "previous_weight": 1.0 / len(candidate.covariance_assets),
                    "previous_weights": candidate.previous_weights,
                    # ``assets`` is the structure-facing spelling; the
                    # explicit alias makes alignment auditable in JSON.
                    "assets": candidate.covariance_assets,
                    "covariance_assets": candidate.covariance_assets,
                    "covariance_row": candidate.covariance_row,
                    "covariance": candidate.covariance_matrix,
                    "covariance_matrix": candidate.covariance_matrix,
                    "covariance_observations": candidate.covariance_observations,
                    "covariance_start_date": candidate.covariance_start_date,
                    "covariance_end_date": candidate.covariance_end_date,
                    "covariance_lookback_days": int(self.covariance_lookback_days),
                    "covariance_ridge": float(self.covariance_ridge),
                }
            )
        else:
            assert costs is not None
            metadata.update(
                {
                    "budget_fraction": float(self.budget_fraction),
                    "sku_params": [{"sku_id": candidate.ticker, **costs}],
                }
            )
        return metadata

    # ------------------------------------------------------------------ build

    def build(self, split: str, seed: int) -> list[Instance]:
        self.validate_split(split)
        return self.build_all(seed)[split]

    def build_all(self, seed: int) -> dict[str, list[Instance]]:
        by_split = self._build_candidates()
        output: dict[str, list[Instance]] = {}
        selected_counts: dict[str, int] = {}
        for split in VALID_SPLITS:
            sampled = self._sample(by_split[split], split=split, seed=int(seed))
            output[split] = [self._instance(row, split) for row in sampled]
            selected_counts[split] = len(sampled)
        self._metadata["selected_by_split"] = selected_counts
        self._metadata["selected_instances"] = sum(selected_counts.values())
        self._metadata["sampling_seed"] = int(seed)
        self._metadata["sampling_blocks"] = int(self.sampling_blocks)
        self._metadata["trading_days_by_split"] = {
            split: len({instance.optimization_metadata["coupling_key"] for instance in rows})
            for split, rows in output.items()
        }
        return output

    def build_metadata(self) -> dict[str, Any]:
        """Return the construction counts the dataset manifest records."""

        if not self._metadata:
            self._build_candidates()
        return dict(self._metadata)
