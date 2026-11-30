# Contributing

## Set up

```bash
(
  set -e
  python -m pip install -e . pytest
  python -m pytest tests -q
  python -m textpredopt.harness list
)
```

Run data-building, registry and conformance commands from the repository root. From another directory, pass `--registry` with the path to `configs/textpredopt-core-0.1.0.yaml`.

## Add a task

Follow [Add a task](../docs/ADD_TASK.md) to register a paper-pipeline task.
For a standalone experiment, generate a conformance scaffold:

```bash
(
  set -e
  python -m textpredopt.harness scaffold my_task \
    --structure newsvendor_capacitated --adapter my_task_provider
  python -m pytest tests/test_my_task_provider.py -q
  python -m textpredopt.conformance my_task
)
```

The scaffold writes the three declaration files under `tasks/my_task/`, a dataset config, an experiment config, an adapter stub under `src/textpredopt/adapters/` and a provider test. Register the provider with one entry in `PROVIDERS` in `src/textpredopt/harness/providers.py` (the scaffold prints the line). The scaffold leaves placeholders for evidence such as the decision-maker justification and source citation. The conformance report identifies missing declarations and measurements. `docs/CONFORMANCE.md` describes the ten checks.

## Before opening a pull request

- `python -m pytest tests -q` passes.
- Generate each changed task's local report evidence and run the
  [conformance checks](../docs/CONFORMANCE.md).
- `python -m textpredopt.harness registry --update-hashes` leaves the registry unchanged, or the changed hashes are part of the pull request.
- `python scripts/render_prompts.py --check` passes if you changed a prompt.
- `python scripts/check_release_references.py` verifies local references in the
  source checkout. Add `--inventory` to include generated paths and external
  links in the report.
- Files contain no absolute paths, credentials or personal data.

## Data

Tasks read inputs staged locally by scripts under `scripts/`. Keep extraction
caches, trained-model predictions, and evaluation reports local. Document the input
source, license, and redistribution status in the datasheet and the [data licenses guide](../docs/DATA_LICENSES.md).

## Review

Report paired intervals for any comparison between representations. A task's documented design and its tests are reviewed together.

## Optional model-asset tests

Set `TEXTPREDOPT_MODEL_ASSET_TESTS=1` to test a locally staged BGE-small
encoder. Set `TEXTPREDOPT_BGE_CONFIG` to the local extractor config, which
defaults to `data/model-assets/embeddings_bge_small_local_cpu.yaml` and must point
to the staged model directory and manifest. Run `pytest -q tests/test_local_bge_cpu.py`.
