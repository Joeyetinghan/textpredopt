# Datasheet: Amazon Assortment (MNL, rolling test periods)

See [the paper pipeline](../../docs/PIPELINE.md) for evaluation.

## Summary

Amazon Assortment is a real-data benchmark task for a cardinality-constrained
product-assortment decision under a multinomial-logit (MNL) choice model with
an outside option. One decision event is one product family in one target
quarter. The candidate set contains the family's retained eligible products.
The decision can choose at most `K` products from the candidate set.
A customer arriving at the offered set either picks one product or leaves,
with probabilities given by the MNL formula over the offered products'
attraction weights. Evaluation runs on ten quarterly rolling test periods,
`2018Q1` through `2020Q2`.

The build uses the `Appliances` category of Amazon Reviews 2023.

## Source and data handling

| field | value |
| --- | --- |
| dataset | Amazon Reviews 2023, McAuley Lab |
| home | `https://amazon-reviews-2023.github.io/` |
| mirror | Hugging Face `McAuley-Lab/Amazon-Reviews-2023` |
| paper | Hou, Li, He, Yan, Chen and McAuley, *Bridging Language and Items for Retrieval and Recommendation*, arXiv:2403.03952, 2024 |
| category | `Appliances` |
| credentials | none; both files are plain HTTPS downloads |

`scripts/download_amazon_reviews_data.py` stages
`${TEXTPREDOPT_DATA}/amazon_reviews/raw/Appliances.jsonl.gz` and
`meta_Appliances.jsonl.gz`, and records each URL, byte count and SHA-256 in a
manifest. The downloader enforces the two Appliances SHA-256 pins on download and reuse.
It checks response length and range and keeps short transfers as `<name>.part`
for the next run. For other categories, recorded hashes describe the downloaded
bytes. The downloader refreshes the manifest on each run.
The verification command in [the data guide](../../docs/DATA.md#retail-amazon-reviews-2023-appliances)
returns a nonzero status on a checksum mismatch. The paper staging command
writes the ten test periods under
`${TEXTPREDOPT_DATA:-./data}/amazon_assortment_rolling/`.

## Licensing

See [Data licenses and source rights](../../docs/DATA_LICENSES.md) for source terms, attribution requirements, and dated checks.

## The instance and the demand proxy

One instance is one `(item, target quarter)` pair, unchanged from the
archived tasks. Review timestamps are Unix milliseconds in UTC, and quarter
indices use `year * 4 + (month - 1) // 3`.

* **Anchor**, the first calendar day of the target quarter.
* **Text**, the item's verified-purchase reviews timestamped in the prior
  quarter, oldest first, title then body. Every review timestamped at or
  after the anchor is excluded.
* **Structured covariates** include four quarters of lagged verified-review counts,
  the prior quarter's mean rating and five-star and low-star shares, the
  review count and mean rating to date, and listing age in quarters. These
  features use reviews timestamped before the anchor. Prior-quarter reviews
  carry their 2023 snapshot helpful-vote counts, which
  can include votes cast after the decision date. The paper’s fitted predictors
  and Direct forecasts receive the mean of those counts. B5 records a `FAIL`
  for their snapshot timing.
* **Linear predictor context** is limited to `quarter_of_year`,
  `horizon_quarters`, `demand_scale`, and `num_text_docs` for all of the
  paper's linear methods, including Pred and Dec. Boosted fits use the
  task-eligible feature policy.
* **Eligibility**, at least one text-bearing verified review in the prior
  quarter, and a first verified review at least four quarters before the
  target.

The item's verified-purchase review count in the target quarter, divided
by `demand_scale = 100`, proxies the product's attraction weight.

```text
realized_demand (attraction weight) = verified reviews in target quarter / 100
```

The MNL formula computes choice shares from the attraction weights for each
[candidate assortment](#the-mnl-assortment-decision).

The target also records the unscaled count as `realized_verified_reviews`.
Document metadata retains the review's rating and helpful-vote count.

### Biases in the review-count proxy

* **Review propensity is not constant.** The fraction of buyers who review
  varies by item, by price, by how memorable the product is, and over time.
  A cross-item comparison of the proxy is a comparison of purchases *times*
  an item-specific propensity.
* **It is lagged.** A review is written days to months after the purchase,
  so a quarter's count mixes purchases from that quarter and the previous
  one.
* **It is censored.** An item that sells without being reviewed contributes
  nothing to the proxy.
* **It is a survivor count.** The corpus is a single crawl. Reviews removed
  before the crawl, by the reviewer or in a fake-review purge, are absent
  from both the proxy and the lagged covariates.
* **Unverified reviews are dropped**, which removes some genuine purchases
  along with the promotional and fake reviews it is meant to remove.

Anything this task measures is a statement about predicting a review-count
proxy for a product's relative popularity. It is not evidence about
dollar-optimal assortment planning.

### Economics: declared, not measured

`price` and `categories` come from the 2023 metadata crawl and are not
observable at a 2018-2020 anchor, so neither reaches a model input. `price`
scales the objective identically for every method; `categories` defines the
product family a group is built from. A missing listed price is filled with
a declared fallback of `$30.91`, and every price is winsorized into
`[$5, $500]`. Both adjustments are declared in the build config and recorded
per instance as `price_imputed`. Their incidence falls as the rolling window
moves forward, because later test periods draw more of their instances from
items with an established listing: across the ten test periods' own manifests
(`provider_metadata.price_imputed` / `instances`), the imputed share ranges
from 42.0% on the earliest test period (s13, 2018Q1) to 31.9% on the latest (s22,
2020Q2), and the winsorized share rises from 3.2% to 5.3% over the same
range.

`margin_rate = 0.30` is a declared gross margin rate, not a measurement of
this or any retailer's actual margin.

## The MNL assortment decision

### Groups

A **family** is the first three levels of an item's metadata category path.
At two levels, 71,321 of 94,327 items fall under
`Appliances > Parts & Accessories`. Three levels give 46 families and
26 to 28 usable families per quarter. An item whose metadata names no
category joins no family.

Within a family and a target quarter, a candidate is an item passing the
shared eligibility rule above. A family with fewer than `min_group_size = 9`
eligible candidates is dropped, not solved. A family with more than
`max_group_size = 30` keeps the 30 most-reviewed candidates in the quarter
before the anchor, ties broken by item id.

**How much the cap removes, measured on test period s22 (2020Q2)**
(`s22/manifest.json`, `provider_metadata.split_pools.test_id`): 9,784
item-quarters passed eligibility; 217 belonged to no family; 36 sat in a
family too small to decide; and the 30-product cap set aside 8,803 more. Only
728 reached the decision. Each family's candidate set contains up to 30 of its
most-reviewed eligible listings. Each period's manifest records
`candidates_eligible`, `candidates_dropped_by_cap`,
`candidates_dropped_with_small_group`, and `items_without_group_key`.

### Cardinality

```text
K = min(n, max(cardinality_floor, ceil(cardinality_fraction * n)))
  = min(n, max(3, ceil(0.20 * n)))
```

With `min_group_size = 9` and these constants, `K` is 3 to 6 across every
admissible group and satisfies `3K <= n`. The median group has 30 candidates
and `K = 6`.

### The objective

The contribution one sale of product `i` earns is `revenue * margin_rate`.
**`revenue` is the listed price**, and the `mnl_assortment` structure applies
`margin_rate` once, on top of it. An earlier version of the provider wrote
`price * margin_rate` into `revenue` directly, which meant the margin was
applied twice, producing a coefficient of 0.09 of the listed price
(`0.30 * 0.30`). The released calculation uses 0.30. The change scales
revenue and regret while preserving the objective's maximizers.

### How candidate assortments are evaluated

The available records identify products and reviews. They do not record which
products customers could choose among at the same time. The evaluator applies
the same MNL formula to each candidate assortment, using target-quarter
verified-review counts as attraction proxies. The model assumes proportional
substitution among the remaining choices when a product is removed
(independence of irrelevant alternatives) and treats the product family as
a closed choice set. The biases of the review-count proxy carry through to the
attraction weights.

### Measured on test period s13 (2018Q1, the earliest test period)

Across the 27 groups and 711 test instances of `s13`'s `test_id` split:

* **The attraction weights are small and often zero.** The realized weight
  (verified reviews divided by 100) has a median of 0.07 across all 711
  candidates, and 14.6% are exactly zero.
* **The outside option dominates.** Under the reference's own optimal shelf for
  each group, the outside option (the customer buying nothing from the
  offered set) takes a median 61% of the choice share, ranging from 23% to
  93% across the 27 groups.
* **Reference advantage over the floors.** In 7 of the 27 groups, the best
  of `top_k_revenue`, `top_k_popularity`, and `random_k` earns the same expected
  revenue as the reference. Across the 27 groups, the reference advantage
  has a median of 0.50 revenue units and a maximum of 20.0.

These four figures come from running the task's own solver
(`solve_mnl_assortment` and the three trivial policies in
`src/textpredopt/structures/mnl_assortment.py`) against the realized
attraction weights in the staged `s13` instances; they are not carried in
`manifest.json` and are reported here as a construction-time diagnostic, not
as an evaluation result. The random floor uses its default seed of zero.

### What each instance carries

| key | scope | meaning |
| --- | --- | --- |
| `optimizer_type` | group | `mnl_assortment` |
| `coupling_key` | group | `<family>@<target quarter>`; one value is one decision event |
| `assortment_group` | group | the product family |
| `target_quarter` | group | the quarter being decided |
| `anchor_date` | group | first day of the target quarter, the moment the decision is taken |
| `target_date` | group | first day after the target quarter, when its label is complete |
| `assets` | group | All retained candidate `sku_id`s, in ascending order. |
| `group_size` | group | `n`, the number of candidates |
| `cardinality` | group | `K`, how many may be offered |
| `cardinality_fraction`, `cardinality_floor` | group | the rule that produced `K` |
| `margin_rate` | group | declared gross margin, `0.30` |
| `demand_scale` | group | the attraction scale, `100` |
| `sku_id` | product | `<parent ASIN>@<target quarter>` |
| `unit_price` | product | listed price, winsorized into `[5, 500]`, imputed at `30.91` |
| `price_imputed` | product | whether that price was imputed |
| `revenue` | product | the listed price, `unit_price`; the structure applies `margin_rate` itself |
| `prior_attraction` | product | verified reviews in the quarter before the anchor, over `demand_scale` |
| `prior_attraction_reviews` | product | the same count, unscaled |
| `text_provenance` | product | `as_of_declared_window`, unchanged |

The materializer adds `rolling_origin_index`, `rolling_origin_count`,
`rolling_origin_target_quarter` and the four `rolling_train_*` /
`rolling_validation_*` boundary dates to every row it writes.

`prior_attraction` is the same number as the `history_demand_lag_1` covariate.
It is repeated in the optimization metadata because the structure reads it
there; the model gains nothing from the repetition.
The paper's Pred and Dec prompts include the family's candidate count, offer
limit, margin rate, and demand scale. The metadata category path and listed
price stay outside the predictor's `context` and `skus`.

## Rolling test periods

Ten consecutive quarterly test periods, `2018Q1` through `2020Q2`. Test period `t`
gets `test_id` from quarter `t`, `val` from quarter `t-1`, and `train` from
the eight quarters `t-9` through `t-2`. Test period `i` is written to `s{13+i}`.
The two out-of-distribution splits (`test_ood_style`, `test_ood_regime`) are
written empty: one test period is one chronological block and makes no style or
regime claim of its own.

What the pinned `Appliances` corpus produces, read from
`amazon_assortment_rolling/manifest.json` and each test period's own
`manifest.json`:

| test period | seed | anchor | train window | val | groups | dropped | test rows | group size (min/med/max) | K (min/med/max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2018Q1 | 13 | 2018-01-01 | 2015Q4..2017Q3 | 2017Q4 | 27 | 9 | 711 | 9 / 30 / 30 | 3 / 6 / 6 |
| 2018Q2 | 14 | 2018-04-01 | 2016Q1..2017Q4 | 2018Q1 | 27 | 11 | 713 | 11 / 30 / 30 | 3 / 6 / 6 |
| 2018Q3 | 15 | 2018-07-01 | 2016Q2..2018Q1 | 2018Q2 | 27 | 11 | 703 | 9 / 30 / 30 | 3 / 6 / 6 |
| 2018Q4 | 16 | 2018-10-01 | 2016Q3..2018Q2 | 2018Q3 | 26 | 12 | 705 | 13 / 30 / 30 | 3 / 6 / 6 |
| 2019Q1 | 17 | 2019-01-01 | 2016Q4..2018Q3 | 2018Q4 | 26 | 13 | 714 | 13 / 30 / 30 | 3 / 6 / 6 |
| 2019Q2 | 18 | 2019-04-01 | 2017Q1..2018Q4 | 2019Q1 | 28 | 9 | 733 | 10 / 30 / 30 | 3 / 6 / 6 |
| 2019Q3 | 19 | 2019-07-01 | 2017Q2..2019Q1 | 2019Q2 | 27 | 12 | 733 | 9 / 30 / 30 | 3 / 6 / 6 |
| 2019Q4 | 20 | 2019-10-01 | 2017Q3..2019Q2 | 2019Q3 | 27 | 13 | 738 | 9 / 30 / 30 | 3 / 6 / 6 |
| 2020Q1 | 21 | 2020-01-01 | 2017Q4..2019Q3 | 2019Q4 | 26 | 9 | 732 | 13 / 30 / 30 | 3 / 6 / 6 |
| 2020Q2 | 22 | 2020-04-01 | 2018Q1..2019Q4 | 2020Q1 | 27 | 10 | 728 | 11 / 30 / 30 | 3 / 6 / 6 |

`dropped` counts families with fewer than nine eligible candidates that
quarter. Ten test periods total 70,132 materialized instances, of which 7,210
test instances are distinct. Each tested `(item, quarter)` occurs in one
test block, and the training histories of adjacent test periods
overlap by seven quarters (`manifest.json`, `total_instances` and
`distinct_test_instances`).

The ten configured test quarters contain 26 to 28 usable families each. The
first test period's eight-quarter training history starts in 2015Q4. The
last two test periods straddle the COVID demand break in 2020Q1. Each origin
uses its own trailing training history, with a label cutoff at the end of its
test quarter. The staged build used about 838 MB. Each origin has 5,358 to
5,750 training rows across 208 to 215 groups, 691 to 738 validation rows, and
703 to 738 test rows.

The materializer reads the two files once and shares the count panel and the
metadata index across origins; each origin then makes its own second pass for
review text. It writes `s13` .. `s22`, each with `instances/*.jsonl`,
`instances_all.jsonl` and a `manifest.json` recording the origin's windows, its
group counts, its dropped groups, the cardinality rule and an integrity audit.
Manifests record paths under the data root as `${TEXTPREDOPT_DATA}/...`.

`configs/dataset/amazon_assortment_rolling.yaml` is the runtime config. It reads
the materialized instances through the `materialized_instances` provider with
`{seed}` directories, and declares `test_id` as `test_future`, which is what a
rolling origin is.

One thing to know before reusing the build config elsewhere: the checked-in
file has no `split_windows`, because a rolling origin's windows are a function
of the calendar fields and which origin is being built, not a fixed fact of
the category. `scripts/materialize_amazon_rolling.py` computes each origin's
windows and writes them into a per-origin copy of the config before building
from it. The harness provider factory in
`src/textpredopt/harness/providers.py` passes every MNL field through,
including `assortment_formulation`, so `build_provider` builds the same
coupled cell the materializer does once it is handed one origin's windows; the
materializer remains the entry point for turning the checked-in build config
into the ten origins' instances.

## Known limitations

- **The label is a proxy, not sales.** The limitations above apply when interpreting these scores.
- **Substitution follows the MNL model.** The review records do not reveal
  how purchases would change when the assortment changes.
- **The attraction scale leaves most simulated demand on the table.** Median
  realized weight 0.07 on test period s13, with 14.6% of candidates at exactly
  zero, and a median 61% outside-option share even under the reference's own
  shelf.
- **The 30-candidate cap truncates hard.** On 2020Q2, the cap sets aside
  8,803 of 9,784 eligible item-quarters; the offer set is a family's most-
  reviewed listings, not its whole eligible tail.
- **Stylized economics.** `margin_rate = 0.30` is a declared constant, prices
  are a later-year snapshot, and 32-42% of prices are imputed depending on the
  test period.
- **One category.** Nothing here establishes that a finding transfers to
  another Amazon category, let alone another retailer.
- **Intended use.** Offline method evaluation over ten quarterly test periods.

## Historical fixed-split experiments

Three constructions read the Amazon Reviews 2023 `Appliances` category:

| task | structure | decision | status |
| --- | --- | --- | --- |
| `amazon_reviews_replenishment` | `newsvendor_capacitated` | how many units to order for the coming quarter, under a per-item cap | archived, failed the gate |
| `amazon_reviews_assortment` | `budget_knapsack` | which items to keep carrying, under a shelf budget for the whole split | archived, failed the gate |
| `amazon_assortment_rolling` | `mnl_assortment` | choose at most `K` products from the candidate set for the coming quarter | public, with a B5 `FAIL` for snapshot helpful-vote counts |

The two archived tasks share one instance set and one set of predictions over
a fixed forecast window. The [MNL assortment task](#the-mnl-assortment-decision)
uses rolling quarterly periods and groups each product family into one decision.

### Why the label is normalized

`budget_knapsack` treats its per-item summary as a probability and clamps it
into `[0, 1]`. A raw quarterly count would clamp to 1 for each item with a
positive verified-review count, erasing differences among those counts. Dividing by a
declared `demand_scale` keeps the two structures on one prediction target:

```text
realized_demand      = count / 100            # newsvendor optimizes this
realized_risk_event  = min(1, count / 100)    # knapsack pays out on this
```

### The two archived objectives

Let `p` be the item's declared unit price, `m = 0.30` the declared gross margin
rate, `s = 0.25` the declared salvage rate, `c = 0.20` the declared shelf-cost
rate and `S = 100` the demand scale.

**Replenishment** is the capacitated newsvendor with one item per instance:

```text
sell_price    = p * S
unit_cost     = (1 - m) * p * S = 0.70 * p * S
salvage_value = s * p * S       = 0.25 * p * S
capacity      = max(1, 2 * mean(previous four quarterly review counts)) / 100
```

The optimal demand fractile is
`(sell_price - unit_cost) / (sell_price - salvage_value) = 0.4`.
With scenario weights `(0.25, 0.50, 0.25)`, the order is `min(q50, capacity)`.

**Assortment** is the budget knapsack over every instance in a split. The
structure's fields are named for the vulnerability cell it was written for; here
they read:

```text
patch_cost                = c * p            # quarterly shelf charge
loss_if_exploited         = m * p * S        # gross margin at full-scale demand
wait_cost                 = 0                # not carrying an item costs nothing
residual_loss_if_patched  = 0                # a carried item earns its margin in full
```

For each carried item, the optimizer uses
`clip(q50, 0, 1) * loss_if_exploited - patch_cost`. Its realized contribution is
`min(1, count / 100) * loss_if_exploited - patch_cost`, where `count` is the
target-quarter verified-review count. The budget is 10% of the cost of carrying
every item in the split.

**The oracle is perfect foresight.** All three `oracle_quantiles` are the
realized demand, floored at `1e-6` because the sample-average-approximation
oracle parameterizes a lognormal and needs positive quantiles.

### Archived feature policy

`price` and `categories` come from the 2023 metadata crawl and are not
observable at a 2016-2020 anchor, so **no metadata field reaches a model
input**. `price` scales the objective, identically for every arm; `categories`
defines the held-out style family. The snapshot's `average_rating` and
`rating_number` are never read at all: their anchor-time values are
reconstructed from pre-anchor reviews instead, because the snapshot values are
2023 totals and would be direct label leakage.

The rendered review text contains the title and body. Each review's star
rating and helpful-vote count are stored in document metadata, and their
aggregates are structured inputs.

### Archived splits

These are the archived cells' splits. The MNL cell replaces them with ten
rolling origins, one per seed directory; see [Rolling test periods](#rolling-test-periods).

| split | semantic | target quarters |
| --- | --- | --- |
| `train` | train | 2016Q1 .. 2018Q4 |
| `val` | validation | 2019Q1 .. 2019Q2 |
| `test_id` | test_id | 2019Q3 .. 2019Q4 |
| `test_ood_style` | test_id | 2019Q3 .. 2019Q4, held-out family only |
| `test_ood_regime` | test_future | 2020Q2 .. 2020Q4 |

`test_ood_style` is `Small Appliance Parts & Accessories > Coffee & Espresso
Machine Parts & Accessories`, held out of every other split. It shares the
`test_id` window on purpose, so the family change is not confounded with a time
change. B6 leaves it out of the chronological ordering, which
covers the four dated blocks.

`test_ood_regime` is the COVID demand regime. 2020Q1 is skipped because the
break falls inside it.

Each split samples its configured size from its eligible pool without
replacement, stratified to preserve the pool's nonzero-demand share, under a
seed derived by hashing `(run seed, dataset, split)`. Seeds 13-17 are
materialized, 6,400 instances each.

### Running the archived cells

Stage the raw files using the [retail staging instructions](../../docs/DATA.md#retail-amazon-reviews-2023-appliances).

Materialize one seed (repeat for 14-17):

```bash
PYTHONPATH=src:. python scripts/materialize_cyberactwait_dataset.py \
  --dataset-config configs/dataset/amazon_reviews_replenishment_build.yaml \
  --output-dir "${TEXTPREDOPT_DATA:-./data}/amazon_reviews/amazon_reviews_replenishment_s13" \
  --selection-strategy configured \
  --seed 13
```

Two passes over the review file take about 20 seconds. The `positives` column
that script prints counts instances at or above the demand scale, not instances
with nonzero demand: it truncates a fractional event to an integer. The honest
per-split statistics are in the manifest's `provider_metadata`.

The archived configurations can be inspected or replayed directly, but they are
not listed by the public registry:

```bash
(
  set -e
  PYTHONPATH=src:. python -m textpredopt.experiments.run_full \
    --config configs/experiment/amazon_reviews_replenishment_structured.yaml
  PYTHONPATH=src:. python -m textpredopt.experiments.run_full \
    --config configs/experiment/amazon_reviews_assortment.yaml
)
```

### The LLM arm

`amazon_llm_json` is the semantic counterpart to `tfidf`:
`src/textpredopt/representations/amazon_llm_json.py` asks a served model
for nine bounded fields plus a confidence, over the item's prior-quarter
reviews. The module docstring justifies every field against the structured
baseline and records the fields that were considered and rejected.
