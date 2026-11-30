# Datasheet: TimeMMD Energy

## Summary

TimeMMD Energy is a real-data diagnostic task for weekly fuel pre-buy
decisions. One instance contains the national U.S. retail gasoline price and
eight PADD regional series at one anchor week. For each series, the model
predicts whether the next weekly price rises by more than one week of carrying
cost. The optimizer chooses ACT, which pre-buys the next week's consumption,
or WAIT, which buys at the next observed price.

The [paper build](../../docs/DATA.md#fuel-timemmd-energy) uses ten chronological 63-week
test periods and 263 main test weeks. The historical diagnostic and conformance
experiment below uses ten test periods with 13 test weeks each.

## Source and construction

| field | value |
| --- | --- |
| upstream repository | `https://github.com/AdityaLab/Time-MMD` |
| pinned commit | `00281e2d86058286d5548b15a7670e8eda57ef62` |
| numerical file | `numerical/Energy/Energy.csv` |
| text files | `textual/Energy/Energy_report.csv`, `textual/Energy/Energy_search.csv` |
| staged root | `${TEXTPREDOPT_DATA}/timemmd` |

The numerical file contains 1,622 weekly rows from 1993-04-05 through
2024-04-29. It has the national average and eight regional retail gasoline
price series and no gaps or missing values. The numerical column `OT` is
the national average in dollars per gallon. `date` equals `start_date`, and each
row also carries the covered week's `end_date`. The nine SKU names are
`us_national`, `east_coast`, `new_england`, `central_atlantic`,
`lower_atlantic`, `midwest`, `gulf_coast`, `rocky_mountain`, and
`west_coast`.

The textual CSVs use `,start_date,end_date,fact,preds`. The search file has
2,314 records from 1979-12-31 through 2024-04-29. The report file has 354 from
2011-07-25 through 2024-04-22, drawn from EIA Weekly Petroleum Status Reports
and Annual Energy Outlooks. Time-MMD used an LLM during preprocessing to write `fact`, partly
by summarizing source material. The adapter uses this retrospective text under
its declared reporting window. The source provides no publication timestamp
for each fact. The adapter excludes the generated forecasts in `preds`.

The staging script records the upstream commit, license finding, and file
hashes. Source data and materialized instance JSONL remain outside the
repository. Runtime paths use `${TEXTPREDOPT_DATA}`. To stage from a local
checkout, pass its path to the downloader with `--source-dir`. A checkout
at the requested commit must match the Git blobs. For a different or
unidentified checkout, the downloader warns and records `matches_pin: false`.
The underlying gasoline prices come from the [U.S. Energy Information Administration](https://www.eia.gov/petroleum/gasdiesel/).

## Licensing

See [Data licenses and source rights](../../docs/DATA_LICENSES.md) for source terms, attribution requirements, and dated checks.

## Decision and objective

For price series `i`, let `p_i,t` be the price known at the anchor and let
`p_i,t+1` be the next weekly price. The one-week carrying cost per unit is
`h_i,t = 0.005 * p_i,t`. The realized event is

```text
realized_risk_event_i,t = 1[p_i,t+1 - p_i,t > h_i,t]
```

ACT pays the modeled carrying cost for 1,000 units. WAIT is exposed to a
training-window estimate of the conditional rise magnitude. The residual loss
after ACT is 5 percent of that estimated rise loss. The rise magnitude is
calibrated separately for each series using only the 156 training weeks at the
current test period. The `threshold_act_wait` structure solves the nine binary
series decisions independently within an instance.

## Structure mapping

The registered rolling-origin task uses `threshold_act_wait` to solve each
series independently. Each SKU's entry in
`optimization_metadata.sku_params` is:

| field | value |
| --- | --- |
| `patch_cost` | `h * q`, the deterministic carry cost of acting |
| `wait_cost` | `0.0` |
| `loss_if_exploited` | `q * E[p_{t+1} - p_t \| rise event]`, calibrated on the training window |
| `residual_loss_if_patched` | `residual_loss_fraction * loss_if_exploited` (default 0.05) |

The calibration is a single per-series scalar computed from the training split's
anchor weeks only and then applied to every split, so no evaluation-window
outcome reaches a cost parameter. `residual_loss_if_patched` represents the
exposure that survives acting: pre-buying covers one week of consumption, so a
sustained rise still repriced the weeks after the target.

### Binary cost limitations

The cost of waiting is linear in the price change, `q * (p_{t+1} - p_t)`,
and is negative when prices fall. The benchmark assigns two possible costs,
zero when the rise does not exceed carry and one calibrated constant when it does.

1. Magnitude is discarded. A one-cent exceedance and a fifty-cent exceedance
   receive the same penalty, so the surrogate over-penalizes marginal rises and
   under-penalizes shocks.
2. The gain from waiting through a price *fall* is normalized away. All policies
   are evaluated under the same surrogate. Regret is in units of this cost.
3. `residual_loss_if_patched` has no first-principles value here. It is a modeled
   quantity that only shifts the decision threshold.

The default carrying rate is about 30% annualized. The rise event occurs
in about 35% of adjacent observations in the full national series. Consumption
weights can be changed in the configuration.

## Historical anchoring rule

Time-MMD assigns each fact to a `(start_date, end_date)` window, but nothing
records when the fact was written, and report facts routinely describe an
observation that falls **after** their own window. Consider a fictional report
with a window of 2011-12-19 to 2011-12-23:

> A fictional fuel depot posted a price of $4.73 per gallon on December 26, 2011.

The date reference reveals the target week's price at the original anchor.
In the corpus, 351 of 354 report facts mention a date after their window end,
349 exactly three days later.

The adapter therefore anchors on mentioned dates rather than on the window:

1. Parse calendar dates in the supported formats. Recognized forms are ISO
   `YYYY-MM-DD`; `Month D, YYYY` with abbreviations and ordinal suffixes
   (`December 26, 2011`, `Feb. 13, 2012`); `D Month YYYY`; `M/D/YY`; a year-less
   `Month D` (`Dec. 26`), resolved to the calendar year nearest the window end;
   and a bare day of month (`on the 14th`), resolved only when the window's start
   and end fall in the same month and only after an explicit temporal preposition
   (`on`, `as of`, `through`, `by`, `until`, `since`, `dated`).
2. A fact whose latest mentioned date is more than `max_lookahead_days` (default
   7) after its window end is **dropped**, not re-anchored, and counted. The
   count reaches the dataset manifest as
   `provider_metadata.facts_dropped_beyond_max_lookahead`.
3. The instance anchor is `max(week end, fact window end, latest mentioned date)`
   over all kept facts assigned to that week.
4. The anchor week is the last price row observed at or before the anchor. The
   target is the **first price observation strictly after the anchor**, which is
   the next weekly row. Structured covariates use only rows at or before the
   anchor week.

In the example, the anchor moves to the price row dated 2011-12-26, the week
the fact describes. The target becomes the row dated 2012-01-02.

Facts whose base week collapses onto the same anchor week are merged into one
instance, so an anchor week never produces two instances with the same target.

Two forms are deliberately **not** treated as dates. A bare month and year
("February 1980") names no day. The parser also ignores bare ordinals without
a temporal preposition, including ranks such as “the 40th President”.

## Provenance state

Text documents carry `text_provenance: "as_of_declared_window"`, and the B5
feature-provenance check gained a matching third timing state. It sits between
`as_of_anchor` and `as_of_snapshot`:

* `as_of_anchor` asserts the input was observable at the anchor and passes.
* `as_of_snapshot` admits the input came from a post-anchor snapshot and always
  fails.
* `as_of_declared_window` says the upstream dataset assigns the text to a date
  window but records no authoring time, so anchor timing is unverifiable in
  either direction. The rule must carry a non-empty `declaration`. B5 then
  returns `DECLARED`: the gate does not fail, but the declaration is stored in
  the check `value`, printed under the report table, and raised to the report's
  summary status.

The Energy fact files supply window dates and no authoring timestamps. Some
facts contain post-window information. The `max_lookahead_days` limit applies
to recognized dates. Undated or unrecognized references can still carry later
information.

## Historical 13-week rolling-origin cell

The materializer enumerates all 1,615 eligible anchor weeks and selects the ten
most recent non-overlapping 13-week test blocks. It assigns them to seeds 13
through 22 in chronological order. Each block is rebuilt with the immediately
preceding 182 weeks, split into 156 training and 26 validation weeks. Each
test period's label observation cutoff is the target date of its final test week.

| seed | training anchors | validation anchors | test anchors | national positives |
| ---: | --- | --- | --- | ---: |
| 13 | 2018-05-13..2021-05-02 | 2021-05-09..2021-10-31 | 2021-11-07..2022-01-30 | 2 |
| 14 | 2018-08-12..2021-08-01 | 2021-08-08..2022-01-30 | 2022-02-06..2022-05-01 | 8 |
| 15 | 2018-11-11..2021-10-31 | 2021-11-07..2022-05-01 | 2022-05-08..2022-07-31 | 6 |
| 16 | 2019-02-10..2022-01-30 | 2022-02-06..2022-07-31 | 2022-08-07..2022-10-30 | 3 |
| 17 | 2019-05-12..2022-05-01 | 2022-05-08..2022-10-30 | 2022-11-06..2023-01-29 | 6 |
| 18 | 2019-08-11..2022-07-31 | 2022-08-07..2023-01-29 | 2023-02-05..2023-04-30 | 5 |
| 19 | 2019-11-10..2022-10-30 | 2022-11-06..2023-04-30 | 2023-05-07..2023-07-30 | 5 |
| 20 | 2020-02-09..2023-01-29 | 2023-02-05..2023-07-30 | 2023-08-06..2023-10-29 | 4 |
| 21 | 2020-05-10..2023-04-30 | 2023-05-07..2023-10-29 | 2023-11-05..2024-01-28 | 2 |
| 22 | 2020-08-09..2023-07-30 | 2023-08-06..2024-01-28 | 2024-02-04..2024-04-28 | 10 |

The materializer rejects gaps in source calendar weeks across the selected
history and test blocks. It checks `anchor_week_start`, retained in audit
metadata, because text can move the decision anchor within its source week.
It also validates exact split counts, distinct instance ids within
each test period, strict anchor ordering, and disjoint test instances across
test periods. It also verifies that training targets are observed by the first
validation anchor and validation targets by the first test anchor.

Materialize the historical rolling task before extraction and training:

```bash
PYTHONPATH=src:. python scripts/materialize_timemmd_rolling.py \
  --dataset-config configs/dataset/timemmd_energy_rolling_build.yaml \
  --output-dir "${TEXTPREDOPT_DATA:-./data}/timemmd/timemmd_energy_rolling" \
  --seed-start 13 \
  --origins 10 \
  --evidence-json artifacts/timemmd_energy_rolling/materialization_audit.json
```

The materializer keeps `anchor_week_start` in `optimization_metadata` so the
source-week date remains available to the temporal audit without entering the
shared model feature table. The evidence file records the materializer and
dataset-config hashes, split boundaries, calibration values, and integrity
flags for every origin.

Verify the historical staged splits against their pins.

```bash
python scripts/verify_input_hashes.py tasks/timemmd_energy/rolling-inputs.sha256.json \
  --root "${TEXTPREDOPT_DATA:-./data}/timemmd/timemmd_energy_rolling"
```

The standalone experiment uses `configs/dataset/timemmd_energy_rolling.yaml`
and `configs/experiment/timemmd_energy_rolling_multiseed.yaml`.

## Historical text timing and model inputs

The materialized documents retain
`text_provenance: as_of_declared_window`. The runtime dataset config omits a
provenance override. Conformance B5 applies the declared-window timing to the
LLM extraction features and to `context.num_text_docs`, because the number of
assigned facts has the same unverifiable availability. Price lags, calendar
features, and carrying-cost features are observed at the anchor.

The per-test period `label_observation_date` remains in instance audit metadata and
the raw context. The feature builder excludes string-valued context fields
ending in `_date`, so this cutoff is not a model input. The rolling materializer
moves the source-week date `anchor_week_start` into optimization metadata;
otherwise its different suffix would leave a date-valued predictor feature.
Thus no ISO calendar date enters the predictor. Numeric month, week-of-year,
and summer-season indicators remain seasonal covariates. The feature builder
also excludes `split_semantic`. The entity/date diagnostic deliberately retains its
anchor date in the extraction prompt.

The rolling configuration omits `context.anchor_week_start=` from feature
provenance because the predictor receives no feature for that field.

## Historical evaluation protocol

The experiment compares four methods on `test_id`: `structured_only`, the
Time-MMD bounded JSON LLM extractor, its within-split shuffled-text control,
and an entity/date-only leakage diagnostic. All methods use the same quantile predictor,
the same fixed regularization path, and the same threshold optimizer. The
experiment does not change the extraction prompt, served model, predictor
selection path, or optimizer across test periods.

The entity/date diagnostic uses the same served model and schema as the text method but
receives only the nine series identifiers and the anchor date. B11 compares it
with `structured_only`. The shuffled method permutes complete text bundles within
each split and shares cache identities with the real text extractor because
the cache keys depend on document content and extractor identity rather than
the instance id, split, or seed.

## Archived fixed-split v1: Splits

Splits are contiguous, non-overlapping, chronologically ordered blocks of anchor
weeks, sized in the dataset config. **Nothing here holds out a style.** All five
blocks run in sequence -- train 1993-05-02..2010-08-15, val ..2013-06-30,
`test_id` ..2016-05-15, `test_ood_style` ..2019-03-31, `test_ood_regime`
..2023-01-29 -- so `test_ood_style` is simply the fourth window and both shifted
splits carry `test_future` semantics. `test_id` is not in-distribution either:
it begins three years after training ends. A `test_id` against
`test_ood_regime` contrast on this cell is near-future against far-future, not
in-distribution against shifted. Each instance records its own semantic in
`structured_covariates.context.split_semantic`, and check `B6` fails a cell
whose declared semantic contradicts its anchor dates.
`label_observation_date` is pinned in the config and drops any anchor week whose
target week falls after it.

### Build the fixed-split dataset

This archived v1 task uses the `configured` selection strategy, which writes
the provider's own contiguous chronological blocks unchanged.

```bash
python scripts/materialize_cyberactwait_dataset.py \
  --dataset-config configs/dataset/timemmd_energy_build.yaml \
  --output-dir "${TEXTPREDOPT_DATA:-./data}/timemmd/timemmd_energy" \
  --selection-strategy configured \
  --seed 13
```

The build recipe is `configs/dataset/timemmd_energy_build.yaml`; the runtime
config that reads the materialized JSONL splits is
`configs/dataset/timemmd_energy.yaml`.

Run the offline tests, which use the synthetic fixtures under
`tests/fixtures/timemmd/` and need no staged data:

```bash
python -m pytest \
  tests/test_timemmd_rolling.py \
  tests/test_timemmd_llm_json.py \
  tests/test_timemmd_dates.py \
  tests/test_timemmd_provider.py \
  tests/test_timemmd_smoke_pipeline.py \
  tests/test_download_timemmd_data.py \
  -q
```

## Known limitations

- Each test period has a limited number of weekly decision events, especially
  for estimating tail behavior.
- Test blocks do not share instances, but adjacent weekly outcomes can be
  serially dependent and the rolling training histories overlap. Paired
  bootstrap intervals are diagnostic summaries and do not establish
  population-valid uncertainty under temporal dependence.
- Text availability at the anchor is unverifiable because the source provides
  date windows without authoring timestamps.
- Search facts vary in relevance. About 94% of nonempty search facts lack a
  supported date and contribute their window end to the anchoring rule.
- The report and search sources change in density and style over time, so a
  temporal shift also changes text composition. Report facts begin in 2011.
  After 2012, odd years have one or two report rows and complete even years have 51.
- Consumption is fixed at 1,000 units for every series rather than estimated
  from regional demand.
- The carrying rate, residual loss, and binary event objective are benchmark
  modeling choices.
- Prices are weekly EIA retail averages rather than executable transaction
  prices.
- The served model may have seen historical EIA material during pretraining.
  The entity/date diagnostic tests one memorization channel but cannot rule out all
  pretraining exposure.
- A historical manifest's `positives` count covers the first SKU (the national
  series) only.
