# DemandShift-Inventory conformance declarations

`conformance.json` deliberately stays valid JSON so the gate can load it
without a YAML parser or comment-stripping step. This companion describes every
top-level declaration and tells a maintainer what evidence the corresponding
check expects. Keep field names and value types synchronized with the gate in
`src/textpredopt/conformance/checks.py`.

## Common declarations

- `schema_version`: the conformance declaration format. Keep the current
  `textpredopt_conformance_v1` value unless the gate format changes.
- `temporal`: `true` only when instances have time anchors that must be ordered
  across splits. It selects `rolling_origins` rather than `seeds` for A2 and
  makes B6 require temporal split metadata.
- `decision_maker`: A1 requires nonempty `justification` and `citation`.
  State who uses the decision and cite a source that establishes the decision
  context; do not name a model as the decision-maker.
- `evaluation_mass`: A2 requires `kind` to be `seeds` for a non-temporal cell
  or `rolling_origins` for a temporal cell, plus a positive
  `minimum_decision_events_per_origin`. The report must contain at least ten
  seed or origin groups and meet the declared per-group event minimum.

## Admission declarations

- `non_degenerate_decision`: A3 needs `evaluation_seeds`, `split`, and
  `trivial_policies`; newsvendor additionally needs a positive
  `oracle_scenario_count`. The gate independently verifies more than one oracle
  action signature and a positive paired advantage over every trivial policy.
  The unit is one decision event, which on a coupled structure is the group
  that shares a solve rather than the instance: a portfolio day, or a budget
  knapsack's coupling group. A cell that couples its whole evaluation split
  under one budget therefore has one event per seed and cannot show more than
  one action signature unless it declares more than one seed. The knapsack's
  floors are `always_wait`, `always_act` and `random_under_budget`; the random
  floor is drawn once per group from the evaluation seed, so A3, B7 and B8 all
  score the same draw.
- `evaluation`: shared evidence for A2, B7, B9, B10, and B11. Set
  `multiseed_report`, `evaluated_arm`, and `split` to report entries that align
  by seed and instance. List the trivial policies to report against and every
  source baseline as `{ "name": ..., "arm": ... }`. B7 always reports the
  paired intervals for these comparisons, but it is a diagnostic outcome rather
  than a publication gate; a negative or inconclusive interval does not make an
  otherwise conforming diagnostic cell inadmissible.
- `evaluation.shuffled_text_arm`, `evaluation.text_signal_probe` and
  `evaluation.surface_text_probe` are retired. They fed the former A4 and A4b
  checks, which no longer exist. No check reads them, and the public
  cells no longer declare them. A cell may still run a shuffled-text arm and
  report it; the gate treats it as an ordinary arm.

A3 depends on the oracle and the trivial policies rather than on any extractor
arm, so no declared text arm enters it.

## Required multiseed report provenance

`schema_version` is `textpredopt_multiseed_v2`. A report at the earlier
`textpredopt_multiseed_v1`, or at the current version without `arm_provenance`,
is rejected on load with `report predates provenance recording`, and every
check that reads the report reports `ERROR`. Such a report never yields `PASS`:
it names its arms but records nothing that ties a name to an extractor, so a
paired contrast cannot be told apart from two arrays that happen to share a
naming convention. Regenerate it with the command in the repository README
before editing any declaration that depends on it.

`arm_provenance` maps every arm in `results` to what produced it:

- `extractor`: the extractor type the arm ran, for example `tfidf` or
  `shuffled_text`.
- `extractor_id`: the arm's own identifier, matching its key in `results`.
- `identity`: every configured option except `extractor_id` and the nested
  `wrapped_extractor` -- extractor type, schema version, model, prompt version,
  and every decoding option. Two arms share an identity when they are the same
  extractor configured the same way, whatever they are named.
- `wrapped_extractor`: `null` except on a `shuffled_text` arm, where it records
  the wrapped `extractor`, `extractor_id`, and `identity`.
- `shuffle_seed`: `null` except on a `shuffled_text` arm, where it is the
  configured permutation seed.
- `seeds`: the seeds the arm ran.
- `splits`: one record per evaluated split, each with `instance_counts` (the
  per-seed instance count, aligned with `per_instance_regret`),
  `instance_id_digest` (`sha256:` over the ordered instance ids the arm scored,
  seed by seed), and, on a `shuffled_text` arm, `shuffled_within_split` and
  `split_permutation_seed` recording which split each permutation was drawn
  within.

  `instance_id_digest` proves index alignment between two arms, not that two
  seeds saw different data: instance ids are seed-invariant by construction, so
  the digest is identical whether the seeds are independent replications or ten
  copies of one. B10 therefore reads `seeds` and `instance_counts` from this
  record and rebuilds the instances to compare their content.

B11 verifies, on every split it audits, that the probe arm and the reference
arm record the same `seeds` and the same `instance_counts`; that both record
the same `instance_id_digest`, so the per-instance arrays it differences are
index-aligned to the same instances in the same order; and that each arm's
`per_instance_regret` has the shape its own provenance claims. It further
requires the probe arm to record the `entity_date_probe` extractor type and to
wrap a model named in `pretraining_leakage.extractor_cutoffs`. Any mismatch is
an `ERROR` naming it, never a `FAIL`, because an unverifiable pairing is
missing evidence rather than a measured result.

The report loader validates the shape of these fields only. Whether two arms
actually form the pair a check needs is the gate's judgement, so a forged
pairing loads and is then reported as an unauditable contrast.

## Check statuses

- `PASS` and `FAIL` are measurements: the declared contrast ran and its 95%
  interval either did or did not clear the threshold.
- `ERROR` means the declared measurement could not be taken at all -- the
  multiseed report, an audited arm, or the split is missing, the report
  predates provenance recording, or an arm pairing is inconsistent in name or
  in recorded provenance. A check reports `ERROR` rather than `FAIL` in those
  cases so that missing evidence is never read as a measured negative. An
  `ERROR` still blocks the gate.
- `SKIP` records that an optional or unsupported measurement was not taken and
  always carries a reason.
- `DECLARED` sits between `PASS` and `FAIL`: it records that the gate could
  not verify a measurement but the cell explicitly declared why, so the
  limitation is visible rather than silently passed. It never blocks the
  gate. B5 returns it for valid declared-window provenance. B11 also returns
  it when the corpus begins after the latest declared cutoff month.
- A check may be informational. `B7` is reported with `"gating": false` in the
  JSON artifact and `#` in the table, and the overall gate status ignores it.
  It is the only informational check; every other check gates.

## Per-cell conformance declarations

- `feature_provenance`: B5 reads the actual assembled feature names. Declare
  `interactions` exactly as used by the predictor and one rule per feature:
  either `{ "feature": "exact.name", "timing": ... }` or
  `{ "prefix": "feature.prefix=", "timing": ... }`. Every observed feature must
  match a rule. `timing` takes one of three states:
  - `as_of_anchor`: the feature was observable at the decision anchor. It
    passes.
  - `as_of_snapshot`: the feature comes from a snapshot taken after the anchor.
    It always fails, whatever the feature name claims.
  - `as_of_declared_window`: an upstream corpus assigns the text to a date
    window but records no authoring time, so anchor timing cannot be verified
    either way. The rule must also carry a non-empty `declaration` stating what
    is and is not known; an empty declaration is malformed and fails. B5 then
    returns `DECLARED`, which does not block the gate but is printed with the
    declaration text and stored in the check `value`.

  `evaluated_extractor` identifies the extractor config used to discover those
  features.
- `non_degenerate_decision.evaluation_seeds` and
  `oracle_ceiling.evaluation_seeds` also set what B5 and B6 cover. Both checks
  attempt to rebuild the named seeds and audit the realizations that load. If
  none load, they use the base realization when available. B6 reports
  `origins_audited` and the recorded covariance cutoffs for audited portfolio origins.
- `split_integrity`: B6 needs no fields for non-temporal cells. Temporal cells
  must provide `ordered_splits` and `anchor_date_feature`; the gate rejects
  duplicate instance IDs and requires each declared split's dates to precede
  the next split.
- `oracle_ceiling`: what B8 needs depends on how the structure's oracle is
  obtained. A sampled oracle declares the sample: newsvendor needs at least
  three ascending positive `scenario_counts`, one `target_scenario_count`
  among them, `evaluation_seeds`, `split`, and a positive
  `relative_convergence_tolerance`, and the gate independently checks that the
  target SAA oracle beats the discretized oracle and that the final two
  scenario counts converge. An exactly solved oracle declares its tolerances
  instead, and this now covers three exact structures --
  `mean_variance_portfolio`, `budget_knapsack` and `mnl_assortment` -- which
  need `evaluation_seeds`, `split`, a positive `feasibility_tolerance` and a
  positive `objective_tolerance`. The gate rebuilds every coupled decision
  event to check that the oracle is feasible, that its objective recomputes
  from its own plan, that it beats every mandatory floor, and that it is
  optimal: `maximum_attainable_realized_shortfall` measures the gap between
  the declared oracle's realized objective and the true best attainable
  realized objective, established independently for each structure (below),
  and it is gated against the same `objective_tolerance` -- a shortfall above
  tolerance fails B8, because feasibility, objective recomputation, and floor
  dominance alone cannot tell an optimal oracle from one that merely ties or
  narrowly beats every floor. This field is mandatory for every exact
  structure; there is no fallback that treats a missing value as zero.

  For the knapsack, feasible means the actions are binary and the total patch
  cost fits the declared budget fraction. The objective is net value under the
  realized labels. The gate rebuilds item net values and solves a surrogate
  problem with the same budget to check the declared oracle’s realized value.

  For the continuous portfolio, feasible means the weights sum to one and
  respect the box bounds, and the objective is recomputed from the declared
  weights under the realized returns rather than trusted from the solver's own
  report. The audit calls the shared portfolio solver with realized returns to check the
  declared oracle’s attainable value within the objective tolerance.

  For the MNL assortment, feasible means the plan offers at most `cardinality`
  products and every offered product is a member of the group's declared
  candidate list, and the objective is recomputed as expected revenue under
  the realized attraction weights rather than trusted from the exact solver's
  own root-finding iteration. Because that solver is exact by construction,
  the true best attainable realized objective is established by exhaustively
  enumerating every feasible assortment (size 0 through `cardinality`) rather
  than by re-running the solver; a group whose feasible-subset count exceeds
  `MNL_EXHAUSTIVE_ENUMERATION_BUDGET` fails B8 with that count and the budget
  named, rather than silently passing.

  `negative_regret_diagnostic_arms` names report arms whose negative-regret
  fractions are recorded as diagnostics, and applies to every structure.
- `effective_text_sample_size`: B9 counts unique text-bearing instances in
  `split` and compares them with prediction rows. Whenever rows exceed
  instances at all, declare `tuned_regularization_path` with `parameter` and at
  least two `values`; the report must show that all declared values were
  evaluated on `evaluation.split` for `evaluation.evaluated_arm`. That arm is
  listed in `audited_arms` and reported under `regularization_path_by_arm`.

  B9 attempts to rebuild the seeds in the evaluated arm’s provenance. If one
  fails to load, it uses base instances when available. It groups instances
  by a digest of their document bundles. `document_units` reports the following
  counts per split, pooled over the audited seeds. It counts instances, distinct
  document groups and groups covering more than one instance, and records the
  largest group. `selection_split_sharing` reports what `val` shares with
  `train`: `shared_document_ids` counts upstream document ids that appear on
  both sides, and `instances_with_train_content` counts selection instances
  whose text repeats training text under a different id.

  The check fails on a shared document id, because that is a split defect. It
  does not fail on shared content under different ids, because an upstream
  corpus may repost the same text and no split can prevent it; the count is
  reported instead. It also does not fail when one document group covers
  several instances, because B7 and B11 resample document groups rather than
  instances, which is what `gate_contrasts_use_document_groups` records.

  B9 returns `PASS` or `FAIL` only. Its `failures` list names each offending
  count, so a failure states what has to change.
- `seed_independence`: B10 measures the fraction of distinct instance contents across the seeds in a
  multiseed report. Declare `split` (the split whose intervals
  are reported) and `minimum_distinct_instance_fraction`, the fraction of
  `seeds x per-seed instances` that the pooled seeds must contribute as
  distinct instance content. The gate reads the audited seeds and per-seed
  instance counts from `arm_provenance[evaluated_arm].splits[split]`, rebuilds
  that split under each recorded seed, digests each instance's documents,
  covariates, and targets, and counts the distinct digests.

  A report that carries no `arm_provenance`, names fewer than two seeds, or
  records no per-seed instance counts on the declared split is an `ERROR`, not
  a `PASS`: an unmeasurable replication claim is missing evidence, not evidence
  of independence. A rebuilt split whose size disagrees with the recorded
  `instance_counts` is also an `ERROR`, because the report then does not
  describe the data the gate can materialize.

  B9 and B10 answer different questions and neither substitutes for the other.
  B9 measures the text unit inside one seed: rows against instances, and
  instances against document groups. B10 measures whether the seeds themselves
  are distinct draws. Declare `minimum_distinct_instance_fraction` below
  1.0 only to absorb chance collisions in a finite surface bank; a value that
  tolerates systematic reuse defeats the check.

  A cell that declares no `seed_independence` section at all reports `SKIP`
  with that field named. Declare it for generated replications or rolling real-data
  origins when the protocol requires a content-distinctness threshold.

## Field ownership

The declarations are not a substitute for evidence. Dataset construction owns
`temporal`, split metadata, and the effective text count; the structure owns
trivial policies and oracle protocol; the representation/predictor pipeline
owns feature provenance; and the multiseed report owns outcome comparisons.
If an owner changes, regenerate the report before editing the declaration.
