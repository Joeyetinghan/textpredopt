# Datasheet: StockNet Portfolio (continuous formulation)

See [Input data](../../docs/DATA.md#stock-stocknet) for pseudonymized staging
and the [paper pipeline](../../docs/PIPELINE.md) for evaluation. The task uses
`src/textpredopt/adapters/stocknet.py`,
`src/textpredopt/structures/mean_variance_portfolio.py`, and
`scripts/materialize_stocknet_rolling.py`.

## Summary

StockNet Portfolio is a real-data benchmark task for a text-informed,
one-day-ahead portfolio decision. A decision test period contains a coupled set of
assets observed at the previous exchange close. The model sees tweets posted in
the preceding 24 hours and predicts next-day excess returns. A CVXPY optimizer
then chooses continuous long-only weights for the portfolio.

This public task supersedes the historical binary knapsack definition.
The historical definition is outside the public task registry.

## Source and data handling

| field | value |
| --- | --- |
| upstream repository | `https://github.com/yumoxu/stocknet-dataset` |
| pinned commit | `330708b5ddc359961078bef469f43f48992fd6e4` |
| paper | Yumo Xu and Shay B. Cohen, *Stock Movement Prediction from Tweets and Historical Prices*, ACL 2018, ACL Anthology P18-1183 |
| source data | Yahoo Finance daily bars and Twitter posts collected by cashtag |

The staging script copies the raw price and tweet trees and available upstream
documentation and records file and tree digests. It verifies the staged files
against Git blobs when the checkout matches the requested commit. For a
different or unidentified checkout, it warns and records
`matches_pin: false`. The materializer and evaluation consume staged data through
`${TEXTPREDOPT_DATA}`. The offline tests load price and post fixtures from
`tests/fixtures/stocknet`.

The rolling build config `configs/dataset/stocknet_portfolio_rolling_build.yaml` declares 14 tickers.
`AAPL`, `ABBV`, `AMGN`, `BAC`, `CVX`, `DIS`, `INTC`, `JNJ`, `JPM`, `MRK`,
`MSFT`, `ORCL`, `PFE`, and `XOM`. This is a configured benchmark universe,
not a claim that all 88 source names are evaluated in this task.

## Licensing

See [Data licenses and source rights](../../docs/DATA_LICENSES.md) for source terms, attribution requirements, and dated checks.

## Decision and objective

For one target day, let `mu_hat` be predicted next-day excess returns, `Sigma`
the covariance matrix estimated from pre-anchor price history, `w_prev` the
declared previous portfolio, and `u` the position limit. The optimizer solves

```text
max_w  mu_hat' w - lambda w' Sigma w - kappa ||w - w_prev||_1
subject to sum(w) = 1 and 0 <= w_i <= u_i
```

The registered configuration sets `cash_rate_daily = 0.0001`,
`risk_aversion = 5.0`, `position_limit = 0.20`, `turnover_cost = 0.001`,
`covariance_lookback_days = 60`, and `covariance_ridge = 1e-8`. The previous
portfolio is equal weight over the coupled assets. These are declared
modelling choices. The solver prefers CLARABEL and supports deterministic
open-source fallbacks.

The target stored by the continuous adapter is

```text
next_day_excess_return = adjusted_close(t) / adjusted_close(t-1) - 1 - cash_rate_daily
```

The realized score is the same objective with observed excess returns in place
of `mu_hat`. The hindsight reference solves the identical constrained problem with
those observed returns. Regret is the reference realized objective less the
achieved realized objective. Equal weight, previous portfolio, and minimum
variance are explicit trivial policies, scored with the same realized objective.

The anchor is the previous exchange close at 16:00 in
`America/New_York` (13:00 for scheduled early closes in the paper build).
The adapter applies timezone rules and uses parsed `created_at` timestamps to
include posts in `(anchor - 24 hours, anchor]`. Text provenance is
`as_of_anchor`. The
adjusted closes reflect the adjustments in the downloaded price snapshot.
Evaluation uses the next day's adjusted close to compute realized excess returns.

## Temporal protocol and leakage controls

The paper assigns the first and last eligible trading dates from January through
May 2014 to period selectors 13 to 22. The historical schedule uses consecutive dates. Each
paper test date uses a 20-session training window followed by a five-session
validation window. Windows can overlap across test dates. After eligibility
filtering, the first three periods contain training rows on 4, 14, and 15 dates,
and the remaining seven contain rows on 20 dates each. Each validation split
contains rows on five dates. The `test_id` split contains the selected target date.
Eligibility requires at least 10 rows from distinct tickers, a common prior
price-bar anchor, 60 aligned return observations before that anchor, and
rows in both history windows. The calendar-only schedule uses the first ten
dates from the set of first and last eligible dates in each month. The
materializer records period selectors `s13` through `s22` and their
boundaries in its top-level manifest.

One target date forms one coupled group of all assets with usable text.
`optimization_metadata.coupling_key` is the target date. The runner emits
one decision and realized objective per group and retains per-asset records
for alignment.

For each coupled test period, covariance uses at most 60 aligned daily adjusted
returns with observation dates strictly before the anchor. The matrix, asset
order, covariance cutoff dates, observation count, and previous weights are
recorded in optimization metadata. Each instance also carries its covariance
row and previous weight. The decision runner and the gate share
`structures/portfolio_inputs.py`, which checks the stored row and matrix and
the scalar and mapped previous weights for agreement. Conformance B6 independently rejects any
covariance ending on or after its anchor; B8 re-solves the reference and checks
constraints, objective recomputation, and trivial-policy dominance, and it
independently re-solves the same convex program a second time to confirm the
reference attains its optimum rather than merely dominating the trivial floors.

## Representation and pretraining audit

The paper's Stock Pred and Dec methods receive tweet text and structured inputs.
The historical conformance experiment uses
`stocknet_llm_json_ollama_qwen25_3b`. Its prompt contains the post bodies and
the bounded JSON schema only; ticker, company, sector, date, anchor, prices,
and the target are not supplied by prompt scaffolding. The schema does not ask
for a return or label. A shuffled control,
`shuffled_stocknet_llm_json_ollama_qwen25_3b`, wraps the same extractor and
permutes text within each split. It is reported as a descriptive method. The gate
does not audit it: the permutation stays inside a split, so it keeps
period-level information and can hand a training row a post written after that
row's anchor. See the retired-checks section of
[`CONFORMANCE.md`](../../docs/CONFORMANCE.md).

The 2014--2016 corpus predates the served model. The declared
`entity_date_probe_stocknet_llm_json_ollama_qwen25_3b` receives only the ticker
and anchor date, with no post text, and uses the same wrapped model and schema.
Conformance B11 compares it with `structured_only`; a diagnostic that significantly
beats the reference invalidates the text claim.

The feature builder withholds `context.split_semantic` and date-valued context
fields from model inputs. Anchor and target dates remain in optimization and
target metadata for auditing, not in predictor features. The linear predictor
and the Direct prompt also use the target weekday and the 20-session realized
volatility. The boosted predictor's feature policy drops every field whose name
starts with `realized_` or `target_`, so it uses neither.
Structured inputs are the ticker, sector, tweet count, lagged adjusted returns
(1, 5 and 20 sessions), and the 20-session trading-volume z-score, plus the
extractor's bounded features.

## Known limitations

- The evaluated universe is a configured 14-name subset of StockNet's broader
  source universe.
- Tweet-bearing instances are not a random sample: coverage, cashtags, links,
  spam, and quoted prices reflect the original collection process.
- Adjusted close data and the declared 10-basis-point-style turnover coefficient
  do not model all market frictions, fills, impact, or taxes.
- The previous portfolio convention is equal weight at each coupled test period; it
  is an explicit benchmark input, not a live account history.
- The covariance estimator is a finite-window sample covariance with a small
  ridge and is not a claim about a true return distribution.
- The hosted LLM may have seen the historical corpus during pretraining. The
  entity/date-only diagnostic is an audit gate, not a proof that all memorization has
  been excluded.
- This is a benchmark protocol, not an investment recommendation or a live
  trading strategy. A gating `FAIL` or `ERROR` blocks conformance admission.
  B7 reports its floor comparison as an informational check.
