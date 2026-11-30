# Add a task

Define the feasible actions, objective, prediction target, decision-time inputs
and label maturity. Use the [instance format](INSTANCE_CONTRACT.md) to stage
fixed train, validation and test periods. Reuse `MaterializedPeriod` for standard
JSONL splits.

Register the task ID in `SCHEMAS` in [configuration.py](../src/textpredopt/pipeline/configuration.py).
Add a [packaged config](../src/textpredopt/pipeline/configs) with the task
version, optimizer, predictor, validation rule, predictor families and explicit
`methods` map. Add the default input location in
[periods.py](../src/textpredopt/pipeline/periods.py). For a new decision
structure, add the implementation under
[`structures/`](../src/textpredopt/structures/), its evaluation dispatch in
[`prediction/selection.py`](../src/textpredopt/prediction/selection.py),
and a template in [`harness/scaffold.py`](../src/textpredopt/harness/scaffold.py)
to make the structure available to the contributor scaffold.

Add the task entry to the [harness registry](../configs/textpredopt-core-0.1.0.yaml).
Set `pipeline_task` to the pipeline ID and `seeds` to its default periods. Keep
the config in `content`, alongside the task's declarations and implementation.
The `experiment` and `adapter` fields describe the standalone conformance
protocol. Refresh the registry hash after editing these files. See
[Contributing](../.github/CONTRIBUTING.md) for declarations and checks.

## A second Fuel Purchase Timing dataset

1. Copy `timemmd.json` to `fuel_demo.json` and keep `task_version: 1`,
   `predictor.output_task: timemmd_energy`, and the threshold act/wait optimizer.
   Set `predictor_families` to `["linear"]` and `methods` to
   `{"notext": "structured_only", "tfidf": "tfidf"}`.
2. Add `"fuel_demo": "fuel_purchase_timing"` to `SCHEMAS` and
   `"fuel_demo": ("fuel_demo_rolling", "fuel_demo")` to `ROLLING_INPUTS`.
   Stage the first period in `fuel_demo_rolling/s13/instances` under
   `TEXTPREDOPT_DATA` (default `./data`).
3. Add registry entry `fuel_demo` with `pipeline_task: fuel_demo`, `seeds: [13]`,
   and the path to `fuel_demo.json` in `content`. For this example, reuse the Fuel
   conformance experiment, adapter and structure. For an independent dataset,
   supply matching conformance declarations and document its source and split
   schedule.
4. Refresh the registry and run the two supported pairs.

```bash
python -m textpredopt.harness registry --update-hashes
python -m textpredopt.harness run fuel_demo --output output/fuel_demo.csv
```

Check that the decisions are feasible, regret is evaluated, and model-facing rows
hide outcomes. Register model-based methods separately when their schema and
forecast source are ready. Direct also requires a matched No-text fallback.
