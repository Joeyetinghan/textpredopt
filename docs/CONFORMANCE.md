# Conformance merge gate

The gate reads the multiseed report that each registered cell names in its
`tasks/<cell>/conformance.json`. Generate that report first. For
`demandshift_inventory_v2` the command is:

```bash
python -m textpredopt.harness.multiseed \
    --config configs/experiment/validation_multiseed_v2.yaml \
    --output-dir artifacts/validation_multiseed_v2_llm
```

It needs the staged DemandShift inputs and the extraction caches of the extractors
listed in the config. Then run the complete gate for the cell from the repository root:

```bash
python -m textpredopt.conformance demandshift_inventory_v2
```

The command prints ten check results, writes
`artifacts/conformance/<cell>.json`, and exits with status 1 if any check
that gates admission returns `FAIL` or `ERROR`. B7 (evaluated-arm performance against
trivial and source baselines) is informational: it retains its measured
`PASS`/`FAIL` outcome with `gating: false`, and the CLI marks it with `#`, but
it never changes the report exit status. Use
`--json PATH` to select a CI artifact path or `--no-json` to suppress the file.
Generate report evidence locally from staged inputs and, where required, extraction
caches. A `SKIP` includes its reason.

Full admission needs staged inputs and generated evidence, including a multiseed
report for checks that compare runs. Ordinary CI runs
the conformance tests on committed fixtures (`tests/test_conformance.py` and the
structure-specific `tests/test_*_conformance.py` files). Use the command above
after staging inputs and generating the evidence to run full admission locally.

The `cyberpatch_knapsack` registry entry checks the historical rolling protocol (ten
origins, 10% budget), as its `protocol_note` field states. The paper's monthly Patch
Prioritization evaluation uses a per-month capacity and is covered by the paper
evaluator, not by this entry's conformance check.

The Python interface is:

```python
from textpredopt.conformance import run_admission, run_conformance

admission = run_admission("demandshift_inventory_v2")  # A1--A3
validity = run_conformance("demandshift_inventory_v2")  # B5--B11
```

Each registered cell declares its evidence contract in
`tasks/<cell>/conformance.json`, and the registry content hash covers that declaration. The declaration identifies
the decision-maker, citation, evaluation unit and evaluated arm. Other
declarations cover feature provenance, baselines and the applicable oracle,
regularization, seed-replication and pretraining checks.

## Retired checks: A4 and A4b

The gate used to carry two more checks. A4 measured the evaluated text arm
against a shuffled-text control and required the paired shuffled-minus-real
regret interval to lie wholly above zero. A4b measured the same contrast for a TF-IDF
surface probe and reported it without gating. Both are retired and the gate no
longer computes either.

The shuffled control reassigns document bundles within a split. It preserves
the collection of bundles when there are at least two instances and can
attach a document written after the recipient’s decision anchor. A singleton
split raises an error. Experiments that configure shuffled arms report them
as descriptive comparisons.
`evaluation.shuffled_text_arm`, `evaluation.text_signal_probe` and
`evaluation.surface_text_probe` are no longer read by any check; the public
cells no longer declare them.

`B5` and `B6` attempt to rebuild the seeds listed under
`non_degenerate_decision` and `oracle_ceiling`. They audit the realizations
that load successfully and use the base realization if none load and base
instances are available. B6 reports which origins it audited and the
covariance cutoff for each audited portfolio origin with cutoff metadata.

`B6` checks that each instance ID appears in one split at most and that
temporal tasks have ordered, non-overlapping anchor ranges in `ordered_splits`.
It compares `split_semantics` with those ranges. A split declared `test_id`
must overlap the observed `test_id` window.

## B9: the text sample size the report is entitled to

B9 attempts to rebuild the seeds recorded in the evaluated arm’s provenance.
If one cannot be rebuilt, the document audit falls back to the base realization
when available. It groups each audited split’s instances by a digest of their
document bundle and reports the seeds it audited.

The first measurement counts instances sharing a document group. The gate’s
paired contrasts use document groups where their labels align with the
contrast units. B9 records that grouped contrast support is enabled and
allows shared groups under that setting.

The second measurement checks whether any document identity appears in both
`train` and `val`. B9 uses the upstream ID when one is available. For row-local
IDs, it uses the source window and a digest of the document text after
normalizing Unicode and whitespace. For Stock, the decision anchor date in
`optimization_metadata.anchor_date` identifies the 24-hour window ending at the
anchor close. Inventory generates documents for each decision instance, so its
window is identified by `instance_id`.

A shared identity fails B9. B9 also counts distinct normalized texts per seed
that appear in both splits under different identities and reports the count and
fraction of validation instances carrying at least one such text. These
matches, such as a Stock repost in another day's window, are informational.

The third measurement is prediction rows per text instance. When the ratio
exceeds one, B9 requires a verified `tuned_regularization_path` for the
evaluated arm.

Feature provenance rules use either an exact `feature` or a `prefix` and one of
`as_of_anchor`, `as_of_snapshot`, or `as_of_declared_window`. The gate
enumerates actual model inputs, fails unmatched features, and fails any
snapshot-marked rule. Use prefix rules for feature families
such as a TF--IDF vocabulary.

`as_of_declared_window` is for upstream corpora that assign text to a date
window without recording when the text was authored. Such a rule must carry a
non-empty `declaration`. B5 then returns `DECLARED`: the gate does not fail, but
the declaration is printed under the table, stored in the check `value`, and
raised to the report's summary status so it cannot be skimmed past. A cell whose
timing is verifiable must still use `as_of_anchor`.

## Checks the gate recomputes

A3 recomputes the task-specific reference checks from the staged instances.
B8 checks scenario convergence for Inventory and recomputes the hindsight
solution for portfolio, knapsack, and assortment. B8 skips the per-item
threshold structure. B7 pairs the method's regret from the multiseed report
with the gate's own baseline evaluation. B7 reports baseline regret minus
the method's regret.
With a common reference, the difference equals the arm's realized profit
advantage or its realized cost saving, according to the task objective. The
three coupled structures record regret at different levels. B7 checks and
counts the shared group regret once per portfolio day or assortment shelf.
For a knapsack group, B7 sums the regret allocated to the instances that own
its items.

The gate does this for five decision structures.

- `newsvendor_capacitated`: A3 and B8 evaluate expected profit under the
  DemandShift lognormal law recovered from each instance's gold quantiles.
  B7 evaluates the sampled reference and trivial policies on realized demand.
- `threshold_act_wait` evaluates each item on its held-out realized event.
- `mean_variance_portfolio` evaluates each coupled trading day.
- `budget_knapsack` evaluates each coupled budget group.
- `mnl_assortment` evaluates each coupled product-family shelf.

The three coupled structures build their parameters through one canonical
builder each -- `structures/portfolio_inputs.py`,
`structures/knapsack_inputs.py` and `structures/assortment_inputs.py` -- which
the gate calls to assemble each group. The portfolio and assortment builders
check agreement of shared inputs. The knapsack builder collects per-item
parameters and reads the budget fraction from the optimizer configuration.

A3 and B7 cover all five structures. For portfolio, knapsack, and assortment,
B8 checks the reference solution's feasibility, objective and advantage over
each required baseline. The registered Fuel task uses `threshold_act_wait` and
receives `SKIP` for B8. Its reference is a per-item threshold, and B7 evaluates
its realized cost directly.

The exact-structure checks accept feasibility, objective recomputation, and
floor comparisons within their declared tolerances. A feasible,
objective-consistent oracle can match or beat the floors and still be
suboptimal. B8 additionally requires `maximum_attainable_realized_shortfall`,
the recomputed optimum minus the oracle’s realized objective, floored at zero.

The check fails whenever this shortfall exceeds the same
`oracle_ceiling.objective_tolerance` that already gates the
objective-recomputation term. A structure whose evidence claims
`exact_structure_audit` without this field fails outright (loudly, not with a
silent pass) -- there is no fallback that treats a missing shortfall as zero.

- For the **knapsack**, the oracle maximizes net value, which includes
  avoided exploit loss and saved wait cost, less patch cost. B8 recomputes
  those item values in a surrogate problem and calls the same dynamic
  program with the same budget. This checks the value independently of the
  oracle method. A shortfall above the objective tolerance fails B8.
- For the **continuous portfolio**, the problem is a convex program (a
  concave quadratic-plus-L1 objective over a simplex intersected with box
  bounds), so the true best attainable realized objective is established by
  re-solving the identical convex program independently of
  `MeanVariancePortfolioStructure.oracle` -- calling
  `solve_mean_variance_portfolio` directly rather than through that method.
  The feasible region is convex and the maximized objective is concave. A
  feasible portfolio attaining the recomputed optimum is globally optimal up
  to the stated tolerance. The audit compares the oracle method with a direct
  call to the shared CVXPY/CLARABEL solver. See the certificate note in
  `structures/mean_variance_portfolio.py` for the scope and tolerance.
- For the **MNL assortment**, the solver is exact by construction (Newton's
  iteration on a fixed point, cited in `structures/mnl_assortment.py`), so
  re-running it would restate the algorithm being certified rather than check
  it. Instead the true best attainable realized objective is established by
  exhaustively enumerating every feasible assortment of size 0 through
  `cardinality` -- not every subset of the candidates, which is exponential
  -- and scoring each with a from-scratch reimplementation of the revenue
  ratio, sharing no code with the solver's Newton iteration. This is affordable
  for the only registered domain (Amazon assortments cap at 30 candidates and
  a cardinality of 6, giving 768,212 feasible subsets). A group whose feasible-subset
  count exceeds `MNL_EXHAUSTIVE_ENUMERATION_BUDGET` (2,000,000, chosen to leave
  roughly 2.6x headroom over that documented worst case) makes B8 fail with the
  exact count and the budget named, rather than silently passing or
  substituting an untested heuristic bound.

Any other structure must supply explicit in-memory measurements or add its own
independent evaluator. A3, B7 and B8 otherwise return `SKIP` naming the
structure they could not score.
