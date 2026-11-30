# DemandShift-Inventory v2 datasheet

Each synthetic market period contains generated briefs, SKU covariates, gold
semantic variables, demand quantiles, realized demand, and item economics for a
one-step, shared-capacity inventory decision. This version keeps the v1
decision structure and its critical-ratio and capacity objective cells.

## Generation contract

- `generation_version` is `v2`; v1 remains the default for configs that omit
  it.
- Demand remains lognormal. Its standard deviation depends on the independently
  sampled spread multiplier, the volatility regime, and supply risk.
- Level documents carry regime, trend, event, and category claims. Risk
  documents carry volatility and supply claims. Instance-level document
  dropout and cross-document contradictions are recorded in claim-error
  metadata.
- Text is rendered by a role-typed paraphrase layer
  (`src/textpredopt/generation/text_v2.py`): each claim draws one of
  several anchored narrative sentences instead of v1's fixed phrase bank.
  Anchors are ordinary content words embedded in prose; no sentence names a
  latent bin or emits a canonical signal tag. The paraphrase layer runs for
  every v2 instance, with no consistency or paraphrase probability parameter.
- `test_ood_style` substitutes anchor families and draws from a held-out
  phrase bank; its content n-grams are disjoint from the ID pool after
  stopword removal.

## Decision structure

For each market period, the system receives two kinds of information:

- market briefs in `text_docs`, which describe demand regime, trends, events,
  category shifts, and supply risk;
- SKU-level structured covariates such as price, cost, promotions, and lagged
  sales.

The extractor converts the briefs into features. A quantile predictor then
estimates demand `q10`, `q50`, and `q90` for each of eight SKUs. Those
quantiles become a three-scenario demand distribution, and
`newsvendor_capacitated` selects continuous order quantities that share one
capacity constraint. Evaluation reports realized profit and regret relative to
the decision reference.

The decision reference recovers the generating demand law from the gold quantiles, draws
200 scenarios per SKU, and optimizes expected profit over those scenarios.

## Split sizes

The default split is 512 training, 128 validation, 128 `test_id`, 128
`test_ood_style`, and 128 `test_ood_regime` instances, each covering eight
SKUs (`configs/dataset/demandshift_inventory_v2.yaml`), versus v1's
64/16/16/16/16. The effective text sample size at the default split is 512
training instances, not the 4,096 prediction rows they expand into;
`conformance.json`'s `effective_text_sample_size.tuned_regularization_path`
records the regularization comparison that supports treating them as instances
rather than as 4,096 independent text examples. The historical sample-size
control `configs/experiment/main_id_medium_v1.yaml` uses the v1 text and
demand generators with the v2 split sizes.

## Evaluation protocol

The paper pipeline uses seeds 7 through 38 and selects predictors on validation
prediction loss. Run the [quickstart](../../README.md#usage) for one seed
or [stage the full schedule](../../docs/DATA.md#inventory-demandshift)
for the [paper pipeline](../../docs/PIPELINE.md).

## Known limitations

- The latent market world is wholly synthetic, as in v1; no claim here
  concerns naturally occurring language or real retail data.
- Resample market brief instances when measuring uncertainty about text.
  Resampling individual SKU rows overstates independent text evidence.
- `oracle_semantic` supplies gold semantic fields directly to the predictor.
  It is a synthetic ceiling on how much a perfect extractor could recover
  from this generator, not an achievable extractor or a deployable method.
- `regex_lexicon` on v2 measures only whether the v1 phrase bank recurs; it
  is not evidence that arbitrary regex extractors would fail against the v2
  generator.

## Read the conformance output

The gate prints one row per check. Gating checks must pass; a `#` suffix marks
an informational diagnostic that does not decide admission, and `PASS*` is a
pass with a diagnostic warning. B9 verifies the declared regularization path,
checks that each instance carries its own documents, and checks that training
documents stay out of validation.

| Check | What it establishes | Declaration to edit |
| --- | --- | --- |
| A1 | A named, cited human decision-maker owns the decision | `decision_maker` |
| A2 | Evaluation meets the seed or origin count and decision-event minimum | `evaluation_mass`, `evaluation` |
| A3 | Reference decisions vary and beat declared trivial policies | `non_degenerate_decision` |
| B5 | Observed model features match a timing declaration | `feature_provenance` |
| B6 | Splits do not overlap and temporal tasks are time ordered | `temporal`, `split_integrity` |
| B7 | Informational comparison of the evaluated method against trivial and source baselines | `evaluation` |
| B8 | Scenario convergence meets the declared tolerances | `oracle_ceiling` |
| B9 | Prediction rows, text instances and document groups are distinguished, and no document reaches `val` from `train` | `effective_text_sample_size` |
| B10 | The seeds the report averages over contribute distinct instances | `seed_independence` |
| B11 | An entity-and-date-only diagnostic does not beat the reference method | `pretraining_leakage` |

`conformance.json` is machine-readable evidence rather than a narrative. The
matching explanations and field-level editing guidance live in
[conformance.schema.md](conformance.schema.md).

## Extend this task

Change the component that owns the claim, then update its matching conformance
declaration and regenerate the evidence it references:

- Change generated briefs, latent variables, or split sizes in
  `configs/dataset/demandshift_inventory_v2.yaml` and the synthetic adapter.
- Change the decision formulation in
  `src/textpredopt/structures/newsvendor_capacitated.py`.
- Change a submitted representation in `src/textpredopt/representations/`
  and add its extractor configuration in `configs/extractor/`.
- Change the evaluated methods or report location in `conformance.json` under
  `evaluation`.
- Change a declaration only when the underlying evaluation protocol changes;
  use `conformance.schema.md` to keep it aligned with the gate.

After changing registered files, update the registry's `content` list if needed
and regenerate the hashes with `python -m textpredopt.harness registry --update-hashes`. Then run the [conformance checks](../../docs/CONFORMANCE.md)
and the test suite.

## Source rights

See [Data licenses and source rights](../../docs/DATA_LICENSES.md) for the distinction between repository licensing and third-party content rights.
