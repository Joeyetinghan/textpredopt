# Paper tables and figures

These scripts build the main results table and the statistical tables and
figures listed below from your evaluation outputs. The Inventory control runs
separately and writes its own per-seed CSV. See the [data licenses guide](../../docs/DATA_LICENSES.md)
for the bundled regression fixtures and the [run records guide](../../docs/PIPELINE.md#local-run-records)
for locally generated outputs.

## Reproduce the paper

1. Stage the inputs with the [data guide](../../docs/DATA.md). It records which input snapshots the public scripts can rebuild.
2. Generate per-unit results with the [pipeline guide](../../docs/PIPELINE.md). Predictors select by validation prediction loss by default. Selection by validation regret is an ablation.
3. Build the tables and figures from the combined CSV as described in [Build the listed tables and figures](#build-the-listed-tables-and-figures).

Exact reproduction requires the paper's input snapshots and model replies. The [reporting rules](../../docs/PIPELINE.md#reporting-results) fix the test periods and describe how to report incomplete coverage.

## Input

The main results table and statistical outputs use `per_unit.csv`, with one
row per task, predictor, method and evaluation unit.

| column | meaning |
| --- | --- |
| task | `inventory`, `assortment`, `patching`, `portfolio`, `fuel` |
| predictor | `linear`, `boosted`, or `direct` (the language model's own forecast) |
| method | `No-text`, `TF-IDF`, `Granite-Emb`, `EmbeddingGemma`, and `Gemma-E2B`, `Gemma-E4B`, `Gemma-31B`, `GPT-6-Luna` with suffix `-Pred`, `-Dec` or `-Direct` |
| unit | Generator seed 7–38 for Inventory, test-quarter selector 13–22 for Retail, year-month `2025-06` through `2026-02` for Patch, test-date index 1–10 for Stock, or 63-week window index 1–10 for Fuel. A Fuel row aggregates that window's main test weeks. |
| loss | three-quantile pinball for Inventory, median pinball for Retail/Stock, Brier for Fuel/Patch |
| regret | test regret in task units |
| regret_hashed | Inventory No-text regret evaluated with hashed identifiers |
| mae, pinball3 | mean absolute error of the median forecast and three-quantile pinball loss. The collector computes Retail and Stock headline loss as `mae / 2`. |
| usable_count, invalid_reply_count | test instances with a usable reply and test instances with a missing or invalid reply, before expanding any fallback groups |
| fallback_count, neutral_feature_count | test instances that use No-text forecasts or neutral features, respectively |
| validation_invalid_reply_count | invalid validation replies seen during predictor selection |
| selection_rule, dataset_revision, config_revision, model_revision | validation rule, input version, task config digest, and model or vector version |
| vector_revision | digest of the precomputed embedding vector files when a store is used |
| serving_profile | how the model was served (`default` for the public backends, `ollama-4bit`, `codex-cli`); always written by the evaluator, inferred for legacy files only when absent or blank |

For Retail and Stock, the CSV reader and collector reject supplied `loss` values
that differ from `mae / 2` by more than a relative tolerance of `1e-9`.

Inventory units sort by generator seed. Units for the four real-data tasks sort
chronologically. The collector rejects duplicate observations and mixed provenance. Datasets, task configs and selection rules
must agree within each task. Direct retains its fixed fallback rule. LLM model revisions must agree across uses of
the same model within one serving profile. Embedding methods require one encoder revision across tasks, or
one common store when encoder metadata is missing. Legacy inputs can carry a `gate` column, and the scripts skip rows rejected by older evaluators.

Build it from an evaluation-output directory laid out as `results/<model>/<task>/<method-key>-<unit>.json`, where each
file has a `rows` list. For Retail and Stock, each passing row needs `mae`, the mean absolute error of the committed
median forecasts against the test labels. Add `mae` to older driver files, or omit those files from the input directory
and pass the evaluator's complete `per_unit.csv` with `--extra-csv`. For the supplemental full-pinball table, put the
driver's three-quantile `predictive` value in `pinball3`.

Feature baselines live under `features` with file prefixes `notext`, `tfidf`, `granite`, `embgemma`. Use one
`--extra-csv` option per supplemental CSV. After running the [README usage example](../../README.md#usage),
collect its CSV with the following command. The first argument is the directory to scan for JSON results.

```bash
work="${TEXTPREDOPT_DATA:-./data}/quickstart"
PYTHONPATH=src python scripts/paper/per_unit.py collect "$work" "$work/collected.csv" --extra-csv "$work/per_unit.csv"
```

## Build the quickstart table

```bash
work="${TEXTPREDOPT_DATA:-./data}/quickstart"
PYTHONPATH=src python scripts/paper/main_results_table.py "$work/collected.csv" "$work/paper"
```

The quickstart table shows dashes for methods that lack full test-period coverage.

Install the `paper` extra from the repository root. It requires Matplotlib
3.8.4, the first release with wheels built against NumPy 2.
[Matplotlib 3.8.4 release](https://github.com/matplotlib/matplotlib/releases/tag/v3.8.4)

```bash
python -m pip install -e '.[paper]'
```

## Build the listed tables and figures

Place the complete collected CSV at `output/per_unit.csv` and run:

```bash
PYTHONPATH=src python scripts/paper/build_all.py output/per_unit.csv output/paper
```

The figures require Matplotlib. The forest plot needs complete linear No-text
coverage for every task and nonzero regret for each baseline used as a
denominator. The predictor-pair figure needs at least one complete text-method
pair with matching nonzero baselines. Supply full coverage for both families
on every task to populate all published panels.
The first argument can also be an evaluation-output directory. In the paired tests a method missing
a required unit enters the Holm correction with p = 1. For Inventory, each method with all 32 seeds
requires a complete No-text comparator. The paper scripts use `regret_hashed` for boosted
methods other than TF-IDF and for linear Gemma-E4B, Gemma-31B, and GPT-6-Luna Pred and Dec.
The four Inventory Direct intervals in the forest plot use linear No-text `regret_hashed`
over each method's published seeds. Gemma-31B-Direct covers 31 seeds (seed 12 is excluded),
and the other three Direct methods cover all 32. The remaining Inventory paired comparisons
use `regret`. Archived CSVs can use the comparator names documented in [`paired_stats.py`](paired_stats.py).

| script | output |
| --- | --- |
| `paired_stats.py PER_UNIT OUT_DIR` | `appendix_stats.tex`, `dec_vs_pred.tex`, `single_family_m11.csv` |
| `median_loss_table.py PER_UNIT OUT_DIR` | `appendix_median_loss.tex` |
| `main_results_table.py PER_UNIT OUT_DIR` | `main_results.tex` |
| `forest_plot.py PER_UNIT OUT_DIR` | `forest_regret.pdf`, `forest_regret.png`, `forest_regret_values.json` |
| `loss_regret_figure.py PER_UNIT OUT_DIR` | `loss_regret_structure.pdf`, `loss_regret_structure_values.json` |
| `predictor_pair_figure.py PER_UNIT OUT_DIR` | `predictor_pair.pdf`, `predictor_pair_values.json` |

## Statistics

* Paired differences subtract No-text with the same predictor for text-feature
  methods and linear No-text for Direct, per evaluation unit.
* Interval: 95% percentile bootstrap, 10,000 resamples, seed 20261030. Circular blocks of length 3 over
  test periods; independent resampling over seeds on Inventory.
* p-value: sign-flip test, exact for 20 units or fewer, otherwise 100,000 random flips.
* Holm correction over eleven methods per task and predictor: TF-IDF, Granite-Emb, EmbeddingGemma, and
  Gemma-E2B, Gemma-E4B, Gemma-31B, GPT-6-Luna each with Pred and Dec. The Gemma-E2B Dec minus Pred contrast
  is descriptive and outside the family.

## Inventory positive control

The Inventory ground-truth extraction is a rule-based reader of the two briefs
(`src/textpredopt/representations/inventory_parsed.py`). It returns ten ground-truth features (demand level,
trend, volatility, event type, four category effects, supply risk, and a confidence field fixed at 0), or 23
fields when 13 more indicators are added (brief presence, conflict flags, alternative codes, conflict counts,
and binned supply risk and category effects). Both variants go through the same linear and boosted predictors as
the language-model extractions. The shuffle control applies five fixed permutations
to the 23-field records within each seed and split. A permutation can leave an
event paired with its own record. Each command generates its inputs from the seed, selects on
validation, commits the forecasts, and only then reads the test outcomes. The boosted predictor needs the
`boosted` extra (scikit-learn).

```bash
(
  set -e
  PYTHONPATH=src python scripts/paper/inventory_control.py --cohort primary --shuffle --output output/inventory-primary.csv
  PYTHONPATH=src python scripts/paper/inventory_control.py --cohort confirmation --output output/inventory-confirmation.csv
)
```

The primary cohort is seeds 7 to 38. The confirmation cohort is the 32 seeds listed in
[docs/DATA.md](../../docs/DATA.md#additional-inventory-confirmation-seeds). Use `--seeds 7` for a single seed and
`--predictors linear` to skip the boosted predictor. The CSV has one row per seed, predictor, and method
(`No-text`, `Parsed-10`, `Parsed-23`, and with `--shuffle` also `Shuffle-0` to `Shuffle-4` and `Shuffle-mean`) with
the test pinball loss and event-weighted regret. The differences in the shuffle table are means over seeds of these
columns. The intervals and the sign-flip tests are not rebuilt here.

The control adds the public decision inputs (capacity, price, unit cost, and salvage value) to the predictor
features, which the No-text row of this CSV includes. On seed 7 with the linear predictor the regret values are
64.507 (No-text), 70.111 (Parsed-10), 69.077 (Parsed-23), and 65.079 (mean of the five shuffles), and on
confirmation seed 997093 they are 57.547, 62.131, and 63.374. They equal the archived runs to rounding.

## Not included

The Inventory extraction-accuracy figure compares stored language-model extractions with the parser output
above. The parser is included, but the stored extractions of the Gemma and GPT-6-Luna runs are not, so the figure is
not rebuilt. The output-validity and fallback table is also not rebuilt by these scripts.

## Tests

```
python -m pytest tests/paper -q
```
