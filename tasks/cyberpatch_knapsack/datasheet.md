# Datasheet: CyberPatch (budget knapsack)

## Summary

Patch Prioritization makes one decision at the end of each calendar month
over newly published CVEs. The paper excludes CVEs already listed in CISA
KEV at month end and predicts a new listing within the next 180 days. The
solver spends up to 1% of the cohort's total remediation cost. Model
selection uses pooled forward-fold Brier loss.

The historical `cyberpatch_knapsack_rolling_multiseed` experiment is a
real-data benchmark for a vulnerability-patching
decision under a shared budget. One instance is one CVE at one anchor date;
the anchor is the day NVD records the CVE as published, the text is that
CVE's English NVD description as it stood at that anchor, and the label is
whether CISA adds the CVE to its Known Exploited Vulnerabilities catalogue
within 180 days of publication. The decision, scored through the
`budget_knapsack` structure, is which CVEs to patch now under one shared
monthly remediation budget.

The builder replays NVD change history for the description, CVSS, and CWE.
It selects the latest available EPSS row dated at or before publication.
The experiment uses ten disjoint monthly rolling test periods.
See [As-of-anchor reconstruction](#as-of-anchor-reconstruction) and
[Rolling test periods and the decision structure](#rolling-test-periods-and-the-decision-structure).

## Stage the paper protocol

Run from the root after installing the package. `TEXTPREDOPT_DATA` defaults to
`./data`. `NVD_API_KEY` is optional and raises the NVD request limit.

```bash
export TEXTPREDOPT_DATA="${TEXTPREDOPT_DATA:-./data}"
(
  set -e
  python scripts/download_cyberpatch_data.py \
    --output-dir "$TEXTPREDOPT_DATA/cyberpatch" \
    --start-date 2023-12-01 --end-date 2026-03-04 --nvd-record-limit 200000
  python scripts/materialize_cyberpatch_monthly.py
)
```

The crawl starts at the first full month with publication-time history. Its end
includes February 2026, the last test month. The downloader clips the bound to
the KEV observation date minus 180 days, and the builder requires full coverage
through the last test month and an uncapped crawl. Use a fresh data directory for
a new crawl. Reruns verify completed source files whose SHA-256 is recorded in
the staging manifest. Before the first manifest exists, an interrupted crawl
resumes from saved source files and readable NVD page checkpoints. The downloader
keeps short responses as `.part` files and retries the requests.

The builder writes `cyberpatch_monthly` under the data root, with separate
`decision-inputs-v1` and `decision-labels-v1` directories and hashes in
`execution-manifest-v5.json`. Use `--source` and `--output` for other locations.
The nine test cohorts run from June 2025 through February 2026. Each has a
13-month training window from T−18 through T−6, with five forward validation
folds and a final training run on the first 12 months. See the [evaluation guide](../../docs/PIPELINE.md).

## Source and data handling

The downloader stages NVD CVE records, NVD change history, the CISA KEV
catalogue, and FIRST EPSS scores. The builder uses NVD change history to
reconstruct fields as of each publication date.

| source | endpoint | what it contributes |
| --- | --- | --- |
| NVD CVE API 2.0 | `https://services.nvd.nist.gov/rest/json/cves/2.0` | the CVE identifier, the publication timestamp that becomes the anchor, and (via the change history below) the description, CVSS vector and CWE id as they stood at that anchor |
| NVD CVE Change History API 2.0 | `https://services.nvd.nist.gov/rest/json/cvehistory/2.0` | recorded change events for each CVE, with timestamps and field-level details where provided; this is what the as-of reconstruction replays |
| CISA KEV | `https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json`, falling back to the `cisagov/kev-data` GitHub mirror | `dateAdded` per CVE, which is the only thing the label is computed from |
| FIRST EPSS | `https://api.first.org/data/v1/epss` | `epss_at_anchor` and `epss_percentile_at_anchor`, chosen from the latest available row at or before the CVE’s publication date |

`scripts/download_cyberpatch_data.py` writes fixed local snapshots under
`${TEXTPREDOPT_DATA}/cyberpatch/` and a `manifest.json` beside them carrying a
SHA-256 digest and a licence finding per file, so a later run does not fetch
live data on the fly. The
materialized rolling test periods used for this datasheet are staged under
`${TEXTPREDOPT_DATA}/cyberpatch/cyberpatch_knapsack_rolling/`; neither the raw
snapshots nor the materialized instances, which carry NVD description text,
are committed to this repository.

Deliberate exclusions, enforced in the provider: NVD reference lists and CPE
affected-product metadata never become features, because a reference added
after publication can name the exploitation that produces the label; the NVD
KEV enrichment fields `cisaExploitAdd`, `cisaActionDue` and
`cisaRequiredAction` are the label under another name and are never read as
inputs.

## Licensing

See [Data licenses and source rights](../../docs/DATA_LICENSES.md) for source terms, attribution requirements, and dated checks.

## The label and its known biases

```text
realized_risk_event = 1  iff  anchor_date < KEV dateAdded <= anchor_date + 180 days
```

`realized_demand` is the same number as a float, and the three
`oracle_quantiles` are all equal to it.

KEV is a catalogue CISA maintains under a binding operational directive.
The label captures listings that meet the catalogue's criteria within the
180-day horizon.

* **Exploitation no one observed, or observed but not listed, is absent.**
  Listing requires a CVE id, evidence of active exploitation, and clear
  remediation guidance; a vulnerability failing the third is exploited and
  unlabelled.
* **The catalogue is skewed toward the federal attack surface** it exists to
  protect, so widely deployed enterprise and government software is
  over-represented relative to its share of published CVEs.
* **`dateAdded` is a listing date, not an attack date.** A CVE exploited early
  and listed late can still fall outside its 180-day window and score as a
  negative.
* **The horizon censors.** A CVE whose 180-day window ends after the declared
  `label_observation_date` (2026-08-31 in the staged build) is dropped rather
  than scored.

Everything this task measures is a statement about predicting a KEV listing.
It is not evidence about predicting exploitation, and it is not a patching
policy.

## As-of-anchor reconstruction

The paper monthly builder requires a `New CVE Received` baseline and a
publication-time description for each retained record. It excludes records
rejected at publication, pseudonymizes CVE IDs, and scrubs literal
identifiers from descriptions. Missing CVSS uses a base score of `0.0`,
unknown vector components, and `missing_cvss=true`. Missing CWE uses
`cwe_id=unknown` and `has_cwe=false`. The KEV observation date bounds label
maturity. EPSS is staged for the historical variant.

This cell declares reconstructed provenance for conformance check B5. A crawled NVD record does not satisfy that: the CNA
may revise the description after publication, sometimes to add exploitation
language after the fact, and NVD analysts attach the CVSS vector and CWE
mapping days to months later. A single crawl cannot tell a value that was
there on publication day from one added afterwards, which is why the archived
tasks declared `as_of_snapshot` timing and failed the check.

`src/textpredopt/adapters/nvd_kev_history.py` rebuilds the record instead of trusting the
crawl. The reconstruction applies recorded change events with `created <= cutoff`.
By default the cutoff is the record’s publication timestamp. Missing CVSS
is represented by a zero score, `unknown` categories and `missing_cvss`.
Absent CWE is represented separately. `text_provenance` is declared `anchor_reconstructed` on every
instance, and the provider refuses that declaration unless
`as_of_reconstruction: true` is also set.

**Measured on 126 CVEs published 2024-03-01**, each
reconstructed at its own publication timestamp and compared with the record
NVD served on 2026-09-03: 47.6% (60 of 126) have a CVSS metric today that did
not exist at the anchor, 42.1% (53 of 126) have a different CWE mapping,
2.4% (3 of 126) have a different description, and 1.6% (2 of 126) have both a
present-at-anchor and a present-today CVSS score that differ.

**Measured on the staged corpus itself**, the same comparison over all
100,131 eligible candidates the build considered (`manifest.json`,
`provider_metadata`):

| what differs between the anchor and the 2026-09 crawl | CVEs | share of 100,131 eligible candidates |
| --- | ---: | ---: |
| a CVSS value exists today that did not exist at the anchor | 51,168 | 51.1% |
| the CWE mapping differs | 31,894 | 31.9% |
| the description differs | 13,511 | 13.5% |
| no CVSS is recoverable at the anchor | 38,339 | 38.3% |
| no CWE is recoverable at the anchor | 32,437 | 32.4% |

The replay found that about half of the CVSS values and a third of the CWE
mappings in the crawl differed from the fields available on publication day.

**The configured corpus starts on 2023-12-01.** The build config sets
`min_publish_date` to that date. The provider drops a CVE when its history
is missing or its replay yields no description.

**The builder recomputes CVSS base scores from vectors.** The implementation
supports CVSS v3.1, v3.0, and v2.0. It reproduced the recorded scores for all
209 v3.1 and v2.0 metric blocks in the September 2026 NVD crawl for CVEs
published on 2024-03-01. The tests in `tests/test_cyber_asof_reconstruction.py`
check representative vectors against expected base scores. A record whose
only as-of metric is v4.0 uses the missing-CVSS indicators and sentinels.

**Descriptions that name exploitation.** The rolling build flags phrases such
as `in the wild`, `actively exploited`, and `known to be exploited`. The
`exploitation_naming` manifest entry counts **43 of 28,435 distinct instances
(0.15%)** across all ten test periods and all splits, once per CVE. The builder
keeps these descriptions when they were available at publication.

Per-test period occurrence counts on each test period's own `test_id` split (not
distinct-corpus counts, since training windows overlap between test periods):

| test period (seed) | month | test_id positives | test_id rate | exploitation-naming descriptions in test_id |
| --- | --- | ---: | ---: | ---: |
| s13 | 2025-05 | 13 / 512 | 2.54% | 4 |
| s14 | 2025-06 | 10 / 512 | 1.95% | 0 |
| s15 | 2025-07 | 9 / 512 | 1.76% | 3 |
| s16 | 2025-08 | 8 / 512 | 1.56% | 1 |
| s17 | 2025-09 | 11 / 512 | 2.15% | 0 |
| s18 | 2025-10 | 7 / 512 | 1.37% | 4 |
| s19 | 2025-11 | 8 / 512 | 1.56% | 0 |
| s20 | 2025-12 | 14 / 512 | 2.73% | 1 |
| s21 | 2026-01 | 9 / 512 | 1.76% | 0 |
| s22 | 2026-02 | 13 / 512 | 2.54% | 0 |

## Rolling test periods and the decision structure

The historical rolling build needs its own input layout. Stage it after
completing the download in the [paper protocol](#stage-the-paper-protocol).

```bash
python scripts/materialize_cyberpatch_rolling.py \
  --dataset-config configs/dataset/cyberpatch_knapsack_rolling_build.yaml \
  --output-dir "${TEXTPREDOPT_DATA:-./data}/cyberpatch/cyberpatch_knapsack_rolling" \
  --seed-start 13 --origins 10
```

Its experiment configuration is
[`cyberpatch_knapsack_rolling_multiseed.yaml`](../../configs/experiment/cyberpatch_knapsack_rolling_multiseed.yaml).

The historical evaluator also needs the local extraction cache.

`scripts/materialize_cyberpatch_rolling.py` writes ten monthly rolling
test periods, one per seed directory `s13`..`s22`. One test period is one calendar
month:

```text
origin k        CVEs published in calendar month M(k)   -> test_id
validation      the 1 month before M(k)                 -> val
training        the 12 months before that                -> train
```

Each test period's `test_id` split holds 512 candidate CVEs (`train` holds 2,560,
`val` holds 512), selected as every positive in the month plus sampled
negatives, because the natural KEV rate (about 0.3%) is too sparse for a
shared monthly budget to bind. Test period `k` is written to `s{13+k}`, and test period
`s13`, the earliest, is calendar month 2025-05.

| test period (seed) | month | anchor date range |
| --- | --- | --- |
| s13 | 2025-05 | 2025-05-01 .. 2025-05-31 |
| s14 | 2025-06 | 2025-06-01 .. 2025-06-30 |
| s15 | 2025-07 | 2025-07-01 .. 2025-07-31 |
| s16 | 2025-08 | 2025-08-01 .. 2025-08-31 |
| s17 | 2025-09 | 2025-09-01 .. 2025-09-30 |
| s18 | 2025-10 | 2025-10-01 .. 2025-10-31 |
| s19 | 2025-11 | 2025-11-01 .. 2025-11-30 |
| s20 | 2025-12 | 2025-12-01 .. 2025-12-31 |
| s21 | 2026-01 | 2026-01-01 .. 2026-01-31 |
| s22 | 2026-02 | 2026-02-01 .. 2026-02-28 |

**Every CVE in a test period's `test_id` split shares one `coupling_key`, the
test period's own month string** (verified directly against the staged instance
files: all 512 instances of `s13/instances/test_id.jsonl` carry
`coupling_key = "2025-05"`, and none carries any other value). That means an
test period is not 512 independent decisions; it is **one pooled monthly patch
decision** over 512 candidate CVEs competing for one shared budget. Ten
test periods therefore give **ten decision events for the whole task**, not 5,120.

Say plainly what that costs: ten paired observations is low statistical
power. It is the same shape as the StockNet tasks, whose ten rolling test periods
are also ten coupled decision events rather than hundreds of independent
ones, and any evaluation of this task should report intervals that reflect
the ten paired monthly results.

**The `test_id` distinct-instance fraction is 1.0 by construction.** The
test periods are disjoint calendar months and a CVE has exactly one publication
date, so no CVE can appear in more than one test period's `test_id` split. The
top-level manifest confirms this directly:
`seed_independence.distinct_instance_fraction = 1.0` over the 5,120 drawn
`test_id` instances across all ten test periods.

### The cost model

`wait_cost` is 0 everywhere. The other three parameters come from the CVSS
score, attack vector and attack complexity at the anchor:

```text
loss_if_exploited        = base_loss * (0.5 + cvss_base_score / 10) * vector_multiplier
patch_cost               = base_patch_cost * complexity_multiplier
residual_loss_if_patched = residual_loss_fraction * loss_if_exploited
```

`base_loss = 100.0`, `base_patch_cost = 15.0` and
`residual_loss_fraction = 0.05` are declared constants in the build config,
not estimates of any organisation's patching cost or breach loss. The units
are arbitrary. At the reference patch cost of 15, a maximally severe network
vulnerability costs 187.50 if exploited. The `budget_knapsack` structure couples every
CVE in one test period's `test_id` split through `budget_fraction = 0.10`
(`configs/optimizer/cyberpatch_budget_knapsack.yaml`): the plan may spend at
most 10% of the cost of patching every CVE in the coupling group.

## Known limitations

- **The label is a listing, not an event.** See above; the limitations above apply when interpreting these scores.
- **Ten decision events for the whole task.** All 512 CVEs in an test period share
  one coupling key. Paired intervals use the monthly results.
- **The rolling build starts at 2023-12-01.** Earlier publications fall
  outside its configured window.
- **The as-of reconstruction is only as complete as NVD's change history.** A
  field NVD changed without recording an event would not be caught, and
  nothing here verifies the history's own completeness.
- **CVSS v4.0 is not scored.** A record whose only anchor-time metric is
  v4.0 uses the missing-CVSS indicators and sentinels.
- **Each test period's block is enriched.** Every positive in the month is taken
  plus sampled negatives, at a prevalence far above the natural ~0.3% KEV
  rate. No absolute cost or regret figure from this task describes the real
  CVE stream.
- **Fitting labels can run past the test period's decision date.** Training and
  validation rows are censored at each test period's own 180-day horizon, not at
  the test period's decision date, so some fitted labels were not observable when
  the test period's decision is made. Each test period's manifest measures the
  fraction under `rolling_integrity.fitting_label_lookahead_fraction`.
- **The cost model is stylized.** `base_loss`, `base_patch_cost` and
  `residual_loss_fraction` are declared constants, not estimates of any
  organisation's numbers, and the decision turns entirely on their ratio.
- **EPSS coverage depends on publication-time availability.** The builder
  uses a score only when its date is on or before the anchor.
- **One patching horizon.** 180 days only. Nothing here says anything about a
  30-day or a two-year horizon, where the base rate and the achievable skill
  both differ.
- **This benchmark is for offline method evaluation, not production
  patching**. Ten monthly decision events give limited power, and adjacent
  periods and overlapping training windows need not be statistically independent.
