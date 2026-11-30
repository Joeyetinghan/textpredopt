# Add a method

A feature method returns text features for a predictor. Use the
[extractor interface](../src/textpredopt/representations/interface.py) and
train learned preprocessing on training data. Keep the predictor, optimizer and
splits fixed when comparing methods.

The TF-IDF example below reuses an existing extractor and evaluator dispatch.
To add a new feature method, register its extractor factory in `build_extractor`
in [representations/base.py](../src/textpredopt/representations/base.py).
Register the method label in [pipeline/configuration.py](../src/textpredopt/pipeline/configuration.py)
and declare the method and extractor settings in each supported task's config.
For a new method kind, extend `method_kind` and the evaluator dispatch in
[`pipeline/evaluate.py`](../src/textpredopt/pipeline/evaluate.py) and
[`pipeline/forecast.py`](../src/textpredopt/pipeline/forecast.py).
For monthly Patch, also register or reuse the method's fold evaluation in
`_MonthlyFeatures.fold` in [pipeline/patching.py](../src/textpredopt/pipeline/patching.py).

The paired tests in `scripts/paper/paired_stats.py` and the paper tables
enumerate the published methods. The evaluator writes `tfidf_unigrams` results
to the comparison CSV below. Analyze those results separately from the paper
tables.

Register the model and request body in `pipeline/configuration.py` and `pipeline/build.py`. For a new backend, implement request execution and reply normalization, then add the `--backend` choice and dispatch in `pipeline/__main__.py::_run`.

## TF-IDF unigrams on Inventory Planning

1. Copy the `tfidf` entry in [demandshift.json](../src/textpredopt/pipeline/configs/demandshift.json)
   to `tfidf_unigrams`. Set `extractor_id` to `tfidf_unigrams` and
   `ngram_range` to `[1, 1]`.
2. Add `"tfidf_unigrams": "TF-IDF unigrams"` to `FEATURE_METHODS` in
   [configuration.py](../src/textpredopt/pipeline/configuration.py).
   Add `"tfidf_unigrams": "tfidf"` to Inventory Planning's `methods` map.
   The existing TF-IDF branch uses that entry's extractor settings. Other
   tasks raise an error until their own config declares support.
3. Stage seed 7 with the [README usage example](../README.md#usage),
   refresh the config hash, then run the comparison.

```bash
(
  set -e
  python -m textpredopt.harness registry --update-hashes
  python -m textpredopt.pipeline evaluate --task demandshift --seeds 7 \
    --methods notext tfidf_unigrams --output output/inventory_unigrams.csv
)
```

Check that test inputs hide outcomes. Follow the
[reporting rules](PIPELINE.md#reporting-results) for a full comparison.
