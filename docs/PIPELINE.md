# Run the paper pipeline

## How the pipeline works

1. **Build** reads the staged inputs and writes a JSONL request bundle. Pred and Dec use the same fixed extraction schema. Pred receives the documents and task-specific structured context and asks for information that helps predict the outcome. Dec also receives decision context. Direct asks for the forecast itself. None of these prompts receives the realized outcome.
2. **Run** sends the bundle to local vLLM or OpenAI Batch and writes a JSONL reply file. No-text, TF-IDF, Granite-Emb, and EmbeddingGemma skip this stage.
3. **Evaluate** trains linear or boosted predictors, selects settings on validation data, and retrains on the training data. Direct uses each valid model forecast and fills failed instances with the linear No-text forecast. On Retail Assortment, Gemma-E2B-Direct and Gemma-E4B-Direct replace only the products with an invalid reply. The other Direct models replace every forecast in an affected product family. On monthly Patch Prioritization, it uses the No-text probability for that item in the same month. Evaluation saves each set of test forecasts before opening test labels, then evaluates the whole period, including periods with zero usable Direct replies. See the [paper CSV guide](../scripts/paper/README.md#input) for the output columns and unit identifiers.

Direct prompts and reply schemas depend on the model and task. Gemma-E2B-Direct
uses the decision-aware prompt for Inventory. For Patch, it returns one
probability per item. Other Direct models return three quantiles per item, and
evaluation uses their median as the probability. Trained predictors receive
the structured features specified by each task and predictor configuration.

The public runner supports vLLM and OpenAI Batch. The published Gemma-E2B-Direct
results for Inventory, Fuel, and Patch used a 4-bit Ollama build. The published
GPT-6-Luna-Direct result for Fuel used the Codex CLI. Runs through the public
backends are new evaluations of those four results. The published GPT-6-Luna-Direct
Inventory result used OpenAI Batch.
On staged Fuel paper inputs, both trained predictor families use the paper predictor settings and training seed 0. They default to validation prediction loss. `--selection validation_regret` changes the trained-model selection, while the Direct fallback always uses validation prediction loss.
Stock Portfolio uses training seed 13 for all ten dates.
For Fuel Direct, every backend rejects replies over 65,536 bytes or with repeated JSON keys. The vLLM backend makes one more attempt after an invalid Gemma-E2B output and records it with `attempt` 2. Terminal HTTP and transport failures go straight to fallback.
The paper collector checks model revisions within each serving profile, so these
published results (profiles `ollama-4bit` and `codex-cli`) can sit in one
`per_unit.csv` with vLLM and OpenAI Batch results. The evaluator
always writes `serving_profile` (`default` for the public backends); the collector
infers the historical profiles only for legacy rows whose `serving_profile` is
absent or blank.

The harness registry uses the same evaluator and defaults to both paper predictor
families, which requires the `boosted` extra. After staging Inventory, this runs one
registered period with the linear predictor:

```bash
python -m textpredopt.harness run demandshift_inventory_v2 --seeds 7 --predictors linear
```

The harness writes to `output/<task>.csv` by default. Its paper runs require
validation prediction loss.

Retail Assortment's linear predictor, including the Direct fallback, uses 400
epochs, learning rate 0.05, and a training-maximum output cap. Its six L2
candidates range from `5e-6` to `0.5`. Boosted Retail uses 100 boosting rounds
per quantile and applies the training-maximum cap only to No-text.

Use the staging instructions and seed ranges in [Input data](DATA.md). The CLI reads from `TEXTPREDOPT_DATA` (default `./data`). Use `--instances` to point to a custom seed directory containing `train.jsonl`, `val.jsonl`, and `test_id.jsonl`. The public rolling builds have different snapshot and period coverage for some tasks.

## Paper input options

- Fuel Purchase Timing reads the [staged paper inputs](DATA.md#fuel-timemmd-energy) by default. Use `--embargoed-fuel` to point to another set of period directories. With `--instances`, Fuel uses the generic split reader and the period seed instead of the paper reader and its stored forecast settings. For archived manifests with external labels, `--label-root` resolves their relative label paths.
- Patch Prioritization uses forward validation and calibration by default. Put `execution-manifest-v5.json`, `decision-inputs-v1/` and `decision-labels-v1/` in `TEXTPREDOPT_DATA/cyberpatch_monthly`, or pass that directory with `--monthly-patch`. Use `--instances` for a custom single-validation-split run.
- `--portfolio-origins` takes the directory containing `target-free-manifest.json`, `target-free-origins/` and, for evaluation, `private-labels/`.

Start with the [Inventory Planning usage example](../README.md#usage). See the [reporting rules](#reporting-results) for selection and evaluation. To compare regret-based selection, run `evaluate --selection validation_regret` and write its evaluation results to a separate file.

To combine runs for the main table, use the [paper CSV collector](../scripts/paper/README.md#input) and pass each evaluation CSV with a separate `--extra-csv` option. Use `--dataset-revision` at evaluation time if separate custom split directories belong to one versioned dataset. For staged Inventory, Retail, and Stock, the revision covers split paths relative to the build root and their file digests. With `--portfolio-origins`, Stock hashes the archived origin inputs and labels. Monthly Patch and embargoed Fuel use input and label digests recorded in their manifests. A standalone split directory uses the three split filenames and their digests. Build timestamps and local root paths are outside the digest.

Pred and Dec use neutral features for invalid validation replies during selection. Test handling follows the archived evaluators. Patch (monthly or `--instances`), Stock, and boosted Fuel use neutral test features. Inventory and linear Fuel substitute the matched No-text forecast at the failed instance. Linear and boosted Retail substitute it for the affected group.

For Inventory, `evaluate` gives the linear and boosted predictors the public decision inputs (capacity, sell price, unit cost, and salvage value). The instance identifiers that seed the 200-scenario regret reference follow each published run. [Input data](DATA.md) lists them. Build requests and Pred, Dec, and Direct replies use the unmodified inputs.

## Model requests and other predictors

Use `python -m textpredopt.pipeline models` to list the model keys and local model settings. The following commands reuse the staged Inventory Planning inputs with a Gemma vLLM server. The endpoint defaults to `http://localhost:8000/v1`. Set `TEXTPREDOPT_VLLM_URL` to use another address. Start the server with the displayed revision and context settings for the chosen model.

vLLM resolves the model identity from each response. It preserves a reported
checkpoint SHA or revision-bearing model ID and raises an error when a reported
SHA differs from the configured SHA. The configured SHA comes from
`TEXTPREDOPT_VLLM_MODEL_REVISION` when set, or the pipeline's Gemma configuration
by default. When the server echoes the requested alias or omits `model`, vLLM
uses that SHA and marks `served_model_source` as `configured`. For a Fuel retry,
vLLM checks both attempts for conflicting identities and records the second attempt's identity. A terminal
transport failure carries no serving identity. Evaluation labels a revision
inferred from configuration as `expected` and reports an unresolved revision
when both the serving identity and configured revision are unavailable.

```bash
(
  set -e
  work="${TEXTPREDOPT_DATA:-./data}/inventory-example"
  python -m textpredopt.pipeline build --task demandshift --seeds 7 \
    --methods pred dec direct --model gemma_e2b --output "$work/requests.jsonl"
  python -m textpredopt.pipeline run "$work/requests.jsonl" \
    --backend vllm --output "$work/replies.jsonl"
  python -m textpredopt.pipeline evaluate --task demandshift --seeds 7 \
    --methods pred dec direct --predictors linear --model gemma_e2b \
    --requests "$work/requests.jsonl" --replies "$work/replies.jsonl" \
    --output "$work/model_per_unit.csv"
)
```

For OpenAI Batch, install the `openai-batch` extra and set `OPENAI_API_KEY` in
the environment. The SDK added the `OpenAI` client in 1.0.0, the Batch resource
in 1.18.0, and the `/v1/responses` Batch endpoint in 1.66.5. [Client source](https://github.com/openai/openai-python/blob/v1.0.0/src/openai/_client.py), [Batch release](https://github.com/openai/openai-python/releases/tag/v1.18.0), [Responses Batch source](https://github.com/openai/openai-python/blob/v1.66.5/src/openai/resources/batches.py)

A single Patch test month also needs requests for its training
months. Build the full request bundle once and split it into a new directory.
Each part preserves the request IDs and period memberships and meets both upload
limits (50,000 requests and 200 MB).

```bash
work="${TEXTPREDOPT_DATA:-./data}/patch-batch-example"
(
  set -e
  python -m textpredopt.pipeline build --task cyberpatch --seeds 13 \
    --methods pred --model gpt6_luna --output "$work/requests.jsonl"
  python -m textpredopt.pipeline split-batch "$work/requests.jsonl" --output-dir "$work/parts"
)
```

Submit the parts once they are ready. After a confirmed rejection, repeat this
block to resume. Existing nonempty receipts identify parts already submitted.
If submission may have succeeded before the receipt was saved, check the provider’s batch list for the matching `bundle_sha256` and save its batch ID before resuming.

```bash
(
  set -e
  for part in "$work"/parts/part-*.jsonl; do
    receipt="${part%.jsonl}.id"
    if [ -s "$receipt" ]; then continue; fi
    batch_id=$(python -m textpredopt.pipeline run "$part" --backend openai-batch)
    test -n "$batch_id"
    printf '%s\n' "$batch_id" > "$receipt"
  done
)
```

After all batches finish, collect each one with its own input file and saved
batch ID. Combine the replies and evaluate against the original bundle.

```bash
(
  set -e
  mkdir -p "$work/replies"
  for part in "$work"/parts/part-*.jsonl; do
    batch_id=$(cat "${part%.jsonl}.id")
    test -n "$batch_id"
    python -m textpredopt.pipeline run "$part" --backend openai-batch \
      --batch-id "$batch_id" --output "$work/replies/${part##*/}"
  done
  cat "$work"/replies/part-*.jsonl > "$work/replies.jsonl"
  python -m textpredopt.pipeline evaluate --task cyberpatch --seeds 13 \
    --methods pred --predictors linear --model gpt6_luna --requests "$work/requests.jsonl" \
    --replies "$work/replies.jsonl" --output "$work/per_unit.csv"
)
```

For boosted predictors, use the `boosted` extra and add `boosted` to `--predictors`.
For Granite-Emb or EmbeddingGemma, select `granite` or `embgemma` and install
the `paper-embeddings` extra. Set `HF_TOKEN` in the environment if the encoder
requires authenticated access. Live encoding loads the checkpoints that
produced the paper's vectors (Granite-Emb `2ab6fa8e`, EmbeddingGemma
`57c266a7`; full SHAs in `pipeline/embeddings.py`) and records the checkpoint
as the model identity. Use `--vectors` to reuse a directory containing
`<method>/vectors.npy` and `<method>/index.csv`. An optional
`<method>/manifest.json` records the encoder's `model` and full checkpoint
`revision`. Use a fresh `--work` directory
when a change would overwrite a previously saved forecast.

- Sentence Transformers 2.3.0 added the `revision`, `token`, and
  `trust_remote_code` constructor arguments. Version 2.4.0 added the `prompt`
  argument to `encode`. EmbeddingGemma also uses Dense layers stored in
  safetensors, which 3.1.0 can load. Version 3.1.1 permits NumPy 2.
  [Constructor release](https://github.com/huggingface/sentence-transformers/releases/tag/v2.3.0), [Prompt release](https://github.com/huggingface/sentence-transformers/releases/tag/v2.4.0), [Dense loader](https://github.com/huggingface/sentence-transformers/blob/v3.1.0/sentence_transformers/models/Dense.py), [3.1.1 package metadata](https://pypi.org/project/sentence-transformers/3.1.1/#metadata)
- Transformers 4.48.0 added ModernBERT, which Granite-Emb uses. The 4.57 series
  added bidirectional Gemma 3 attention, which EmbeddingGemma uses. The floor is
  4.57.1 because 4.57.0 was yanked. Transformers 4.57.1 requires Tokenizers 0.22.0
  or later within its declared range. [ModernBERT release](https://github.com/huggingface/transformers/releases/tag/v4.48.0), [Gemma 3 implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/gemma3/modeling_gemma3.py), [Yanked release](https://pypi.org/project/transformers/4.57.0/), [Transformers dependency table](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/dependency_versions_table.py)
- The paper encoders convert PyTorch tensors to NumPy arrays. PyTorch 2.4.1
  provides NumPy 2-compatible wheels, including the Windows wheels affected
  in 2.4.0. EmbeddingGemma raises the floor to PyTorch 2.6 because Transformers
  requires it to build Gemma 3's bidirectional attention masks.
  [PyTorch wheel compatibility](https://github.com/pytorch/pytorch/issues/131668), [Transformers mask implementation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/masking_utils.py)

The separate `local-embeddings` extra covers the pinned local BGE backend.
It uses PyTorch 2.0 or later for Python 3.11 support and reads tensors as Python
lists. Transformers 4.27.0 added its `use_safetensors` argument. Tokenizers
0.13.2 added Python 3.11 wheels for the local tokenizer reader.
[PyTorch 2.0 wheels](https://pypi.org/project/torch/2.0.0/#files), [Transformers model loader](https://github.com/huggingface/transformers/blob/v4.27.0/src/transformers/modeling_utils.py), [Tokenizers changelog](https://github.com/huggingface/tokenizers/blob/v0.13.2/bindings/python/CHANGELOG.md)

## Reporting results

1. Train representations and predictors on training data. Choose settings on validation data and retrain with training data. Keep test labels, later documents, and decisions based on realized outcomes out of every training run and prompt. The evaluator commits test forecasts before opening their labels.
2. Use the [paper CSV unit identifiers](../scripts/paper/README.md#input). The Inventory selector is a generator seed (7–38). The other selectors choose rolling periods (13–22 for Retail, Fuel and Stock, and 13–21 for monthly Patch). Keep the prescribed selectors and the evaluator's fitting seeds fixed across methods. Report the input version, method, model revision, predictor family, and any deviations.
3. Keep the candidate grids fixed. Linear models try six L2 values from `5e-6` to `5e-1` in decade steps. Boosted trees try 7, 15, or 31 leaves, each with L2 of 0 or 1, in that order. Choose the first candidate among exact ties.
4. Select by mean pinball loss over the 10th, 50th, and 90th percentiles for Inventory Planning, Retail Assortment, and Stock Portfolio. Use Brier loss for Fuel Purchase Timing. For monthly Patch Prioritization, pool the squared probability errors across the five forward validation folds. Calibrate the winner on its out-of-fold forecasts. `--selection validation_regret` runs a separate ablation. For monthly Patch Prioritization, the regret ablation treats scores within `1e-9` of the best mean monthly regret as tied. It then keeps candidates within `1e-12` of the best pooled log loss in that set and chooses the smallest L2 value, followed by candidate ID.
5. Report both test prediction loss and regret over all prescribed periods. Use No-text with the same predictor for text-feature methods and linear No-text for Direct, over the corresponding periods. The CSV's `loss` column follows the main table, which reports median pinball loss for Retail Assortment and Stock Portfolio. Keep `mae` and `pinball3` for the appendix comparison. For the published Gemma-31B-Direct Inventory row, average loss and regret over seeds 7 to 38 excluding 12 (31/32). Require every one of those 31 seeds. Report a new evaluation over all 32 seeds separately. Disclose missing periods and fallback counts. The [paper scripts](../scripts/paper/README.md) document the archived Inventory comparators, paired intervals and multiple-comparison correction.

## Historical standalone protocol

The standalone harness has its own split names, representation controls, tuning rules, and conformance checks.

### Frozen splits

```text
train  val  test_id  test_ood_style  test_ood_regime
```

`VALID_SPLITS` in `src/textpredopt/harness/dataset_versioning.py` is the
authority; `ensure_split` rejects anything else. For the synthetic tasks the
two shifted splits mean:

- `test_ood_style`: the same latent world rendered with changed templates and
  rhetoric.
- `test_ood_regime`: held-out latent regime and event combinations.

A real-data task reuses the names and declares what they mean for it in
`split_semantics`. **The name is not the meaning, and the declaration is
checked.** The archived Amazon designs hold out a product family inside the
`test_id` window and the archived legacy StockNet designs hold out a sector
across all dates. The archived Time-MMD design instead uses a
fourth chronological block and declares it `test_future`. These examples remain
protocol cautions, not public benchmark claims.

`B6` checks that any other split declared `test_id` overlaps the observed
`test_id` date range.

### What a seed means

For a generated task, the seed selects a data realization: `build(split, seed)`
must return instances whose content is independent across seeds, so that an
interval taken over ten seeds is taken over ten replications. DemandShift
preserves split sizes and instance IDs across seeds while generating new
content. B10 checks the declared distinct-instance fraction across seeds and
returns `SKIP` when the cell omits `seed_independence`. Rolling real-data
periods select distinct test windows and can reuse training observations.

A third case exists: a real-data task whose eligible instances outnumber what
its extraction budget can process. There the seed selects **which** real
instances a replication uses, so split membership does vary with the seed while
the content behind an instance id does not. Such a task must partition rather
than resample. The archived legacy StockNet designs cut eligible trading days
into disjoint blocks; the rebuilt archived continuous StockNet design assigns
one distinct chronological test period to each seed. B10 measures either
construction from rebuilt instance content.

### Pretraining leakage

A task whose corpus predates an LLM extractor's training cutoff cannot use a
held-out split to rule out the model recalling the realized outcome for one
entity and date instead of reading the text: the split is held out from this
benchmark, not from the model's pretraining. `entity_date_probe_<id>`
(`src/textpredopt/representations/entity_date_probe.py`) wraps the LLM
extractor and renders a prompt naming only the instance's entity identifier(s)
and decision anchor date -- no document text -- reusing the wrapped
extractor's schema, model, and parse/validate path. B11 in the conformance
gate compares that method against `structured_only` (or a declared
`reference_arm`) on every split both were evaluated on: if the entity and date
alone significantly beat the reference method, the wrapped extractor's real-text
result on that task is void for that model, however good it looks. A task
whose declared `corpus_period` lies entirely after every declared extractor's
training cutoff needs no diagnostic and reports `DECLARED`; a task that declares no
`pretraining_leakage` section reports `SKIP`, naming that any LLM result on it
is unaudited for leakage.

### Record schemas

The schemas in `src/textpredopt/harness/schemas.py` describe the records
written as JSON or JSONL.

**TextDocument**, `doc_id`, `text`, `doc_type`, `metadata`

**Instance**, `instance_id`, `split`, `text_docs`, `structured_covariates`,
`semantic_targets_optional` (`None` where no gold semantics exist),
`uncertainty_targets`, `optimization_metadata`

**ExtractionRecord**, `instance_id`, `extractor_id`, `representation_kind`,
`schema_version`, `features`, `raw_output_optional`, `parse_ok`, `cache_key`

**PredictionRecord**, `instance_id`, `sku_id`, `predictor_id`, `quantiles`,
`split`, `seed`

**DecisionRecord**, `instance_id`, `optimizer_id`, `orders_by_sku`,
`objective_value`, `realized_profit`, `regret`

`DecisionRecord` keeps its inventory field names on every structure, so a
binary act/wait task writes `orders_by_sku[entity_id] = 1.0` for act and
reports `realized_profit` as negative realized cost.

#### Semantic extraction schema

Where a task has gold semantics, the extractor fills a fixed two-level wrapper:
a generic outer shape, task-specific fields inside it. For DemandShift-Inventory
(`schema_version: demandshift_inventory_v1`):

```json
{
  "global_state": {
    "demand_regime": 0,
    "trend_score": 0,
    "volatility_regime": "medium",
    "event_type": "none"
  },
  "group_or_item_effects": {
    "cat_1": 0.0,
    "cat_2": 0.0,
    "cat_3": 0.0,
    "cat_4": 0.0
  },
  "risk_signals": {"supply_risk": 0.0},
  "confidence": 0.0
}
```

Enums: `volatility_regime` is `low`/`medium`/`high`; `event_type` is
`none`/`festival`/`weather`/`competitor_launch`/`supply_disruption`. The same
schema validates the synthetic semantic targets and any hosted structured
extraction, so a model's output is checked against the generator's own contract.
The schema is frozen per task rather than proposed by a model: schema design and
schema filling are two problems, and only the second is being measured.

### Provider contract

```text
BaseProvider.build(split: str, seed: int) -> list[Instance]
```

`src/textpredopt/adapters/base.py` defines the interface.
`build_provider` in `src/textpredopt/harness/providers.py` resolves a
dataset config's `provider` field through `PROVIDERS`. A task's adapter lives
in `src/textpredopt/adapters/`. The registry names it alongside the structure.

### Decision structure contract

`DecisionStructure` in `src/textpredopt/structures/base.py` requires five
methods: `solve`, `oracle`, `trivial_policy`, `realized_objective`, and
`normalize_metric` (trivial is zero, reference is one, `None` when the anchors
coincide). The historical inventory task uses `newsvendor_capacitated`.
Implemented exploratory structures also include `threshold_act_wait`,
`budget_knapsack`, `mean_variance_portfolio`, and `mnl_assortment`, a
cardinality-constrained assortment under a multinomial-logit choice model whose
objective is not separable across items.

`oracle_semantic` supplies gold semantic fields to the predictor for the
extraction control. The task defines the reference decision used to compute
regret. See the [Inventory decision reference](../tasks/demandshift_inventory_v2/datasheet.md#decision-structure)
and the [conformance checks](CONFORMANCE.md#checks-the-gate-recomputes).

### Methods a task runs

- `structured_only`, the no-text floor.
- a sparse text method (`tfidf`).
- a shuffled-text control over the same method, reported as a descriptive method. No
  check reads it; see the retired-checks section of [`CONFORMANCE.md`](CONFORMANCE.md).
- a semantic method where the domain supports one: `regex_lexicon`,
  `cyber_lexicon`, `llm_json`, or `cli_json`.
- `oracle_semantic` and `noisy25` where gold semantics exist. Archived tasks
  without a gold semantic target (Time-MMD Energy and StockNet)
  run neither and say so.
- optionally a dense embedding method (`embeddings`).
- an entity-and-date diagnostic (`entity_date_probe`) over any LLM extractor method on
  a task whose corpus can predate the model's training cutoff, which is what
  B11 measures against `structured_only`.

The historical model-class sweep resolves arm names to YAML files in its
extractor directory.

### Hyperparameter and prompt policy

- **Prompts are untuned.** A prompt states the task, the input, and the output
  schema. It must not name a baseline policy, suggest a method, or describe what
  a good answer looks like. Run `python scripts/render_prompts.py` to print the
  prompts for the standalone extractor configs.
- **One extractor model, one schema, deterministic decoding and content-keyed
  caching** per method. Read mode replays cached replies and fails on a miss.
  Read-write mode calls the provider for missing replies.
- The paper selects predictor settings on validation data and refits on
  training data. The generic harness supports a train-plus-validation refit
  when configured.
- Prediction loss averages prediction rows. The decision-regret selection
  criterion uses decision-event keys in the fitted harness so larger groups
  do not receive more weight solely from having more rows.
- TF-IDF is frozen at `ngram_range (1, 2)`; embeddings are frozen and
  concatenated, never finetuned.

### Metrics

**Extraction**, parse success rate; field accuracy or MAE against gold
semantics where they exist; correlation with the overlapping latent fields.

**Prediction**, pinball loss, MAE, RMSE.

**Calibration**, interval coverage, interval width, interval score.

**Decision**, realized objective (profit or negative cost), regret against the
reference decision, and structure-specific feasibility, such as capacity
utilization for the newsvendor or spend against budget for the knapsack.

For finite objectives and a defined `normalize_metric`, normalized regret is
`1 - normalize_metric`. The trivial policy has value one and the reference has
value zero. Tied anchors yield `None`. Portfolio and MNL also return `None`
for anchor gaps of at most `1e-12`.

The decision-metric helper weights events equally when given event keys. On
a coupled structure this can differ from the row mean when events contain
different numbers of items.

### Run naming and artifact roots

```text
{dataset}.{extractor}.{predictor}.{optimizer}.{split}.{seed}
```

```text
artifacts/runs  artifacts/extractions  artifacts/predictions
artifacts/decisions  artifacts/summaries
```

Those five roots are per-run output and are git-ignored. A committed artifact is
a report a task cites, and the registry content-hashes it.

### Hosted API policy

- The standalone hosted backends take credentials from the environment.
  `GEMINI_API_KEY`, `OPENAI_API_KEY`, and `ANTHROPIC_API_KEY` are unset by
  default and required for their respective APIs. The vLLM and
  OpenAI-compatible clients accept `VLLM_API_KEY` and
  `OPENAI_COMPATIBLE_API_KEY`, respectively, and never read `OPENAI_API_KEY`.
  Both credentials can be unset for an unauthenticated local server.
  The `cli_json` backend uses an already-authenticated `claude` or `codex` CLI.
- Hosted calls are excluded from the default tests and from CI.
- A local `.env` in the working directory can supply unset variables to the
  standalone hosted client.
- The standalone CLI extractor appends run records under `artifacts/runs/`
  by default. See [Local run records](#local-run-records).

| Standalone environment setting | Default |
| --- | --- |
| `HOSTED_API_TIMEOUT_SECONDS` | 30 seconds, unless configured per extractor |
| `HOSTED_API_MIN_INTERVAL_SECONDS` | Unset. When set, it raises the configured minimum interval. |
| `HOSTED_API_RETRY_BASE_SECONDS`, `HOSTED_API_RETRY_MAX_SECONDS` | 2 and 300 seconds, unless configured per extractor |
| `ANTHROPIC_BASE_URL`, `ANTHROPIC_VERSION` | `https://api.anthropic.com/v1` and `2023-06-01` |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` for OpenAI |
| `VLLM_BASE_URL` | `http://127.0.0.1:8000/v1` |
| `OPENAI_COMPATIBLE_BASE_URL` | The supplied `OPENAI_BASE_URL`, or `http://127.0.0.1:8000/v1` |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` |
| `OLLAMA_EMBED_TRUNCATE`, `OLLAMA_ALLOW_SCHEMA_FALLBACK` | Disabled unless configured per extractor |
| `OPENAI_COMPATIBLE_SUPPORTS_DIMENSIONS`, `VLLM_SUPPORTS_JSON_SCHEMA` | Disabled unless configured per extractor |

### Local run records

LLM extraction call records under `artifacts/runs/` connect locally computed values to the prompts and replies that produced them. Run `python scripts/index_runs.py` from the repository root to summarize available records in `output/run-index.md`. Both locations are git-ignored.

See the [data licenses guide](DATA_LICENSES.md) for the archived Inventory regression fixtures.

#### Record format

Each JSONL line records the prompt, raw model output, parse status, retry count, latency, provider, model, and resolved model identifier when the backend reports one. Preserve the task, dataset, schema, experiment, predictor, optimizer, representation, seed, test period, split, selection criterion, prompt version or hash, and cache mode alongside the record.

CLI-backed providers record the local client version when a served model version is unavailable. Describe results from those records as CLI-backed. Read-only extraction-cache mode fails on a missing entry and makes no provider call.
