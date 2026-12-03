<h1 align="center">TextPredOpt</h1>

<p align="center"><b>A testbed for predict-then-optimize with text</b></p>

<p align="center">Paper: <a href="https://arxiv.org/abs/2612.02419">arXiv:2612.02419</a></p>

<p align="center">
  <a href="https://github.com/Joeyetinghan/textpredopt/actions/workflows/conformance.yml"><img alt="Tests" src="https://github.com/Joeyetinghan/textpredopt/actions/workflows/conformance.yml/badge.svg?branch=main"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-blue.svg?style=flat-square">
</p>

<p align="center">
  <a href="#installation">Installation</a> |
  <a href="#usage">Usage</a> |
  <a href="#tasks">Tasks</a> |
  <a href="#documentation">Documentation</a> |
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img width="95%" src="docs/images/pipeline.png" alt="Text and structured covariates become forecast inputs, a predictor produces a forecast, the task optimizer makes a decision, and the evaluator reports prediction loss and regret.">
</p>

## Overview

TextPredOpt measures how text changes downstream decisions. Each task pairs structured covariates and time-stamped documents with a decision problem. A text method turns the documents into forecast inputs, a predictor produces a forecast, and the task optimizer makes the decision. The evaluator reports prediction loss and regret against the task's reference decision: a hindsight optimum on the real-data tasks, and the optimum over 200 scenarios from the generating demand law on Inventory Planning.

The package contains:

1. **Task builders** that rebuild each task's inputs from public sources and split them into training, validation and test periods.
2. **Text methods**: TF-IDF, text embeddings, LLM extraction into a typed schema (prediction-only or decision-aware), and direct LLM forecasts. Each is compared with a No-text baseline that uses the covariates only.
3. **Predictors and optimizers**: linear and boosted forecasters, and one optimizer per task.
4. **One evaluator** that writes prediction loss and regret for every method and test period to a CSV file.

## Installation

From the repository root, install the package with:

```bash
python -m pip install -e .
```

TextPredOpt needs Python 3.11 or later. Install extras as needed, for example `python -m pip install -e ".[boosted]"`.

| Extra | Adds |
| --- | --- |
| `boosted` | boosted predictors (scikit-learn) |
| `local-embeddings` | local encoding of long documents (PyTorch, Transformers) |
| `paper-embeddings` | the paper's embedding models (Sentence Transformers) |
| `openai-batch` | OpenAI Batch API client for hosted LLM requests |
| `paper` | figure rendering (Matplotlib) |
| `dev` | tests and package builds |

## Usage

The Inventory Planning generator builds a task period locally, with no download. This example builds generator seed 7 and compares No-text with TF-IDF under the linear predictor. Run it from the repository root.

```bash
export TEXTPREDOPT_DATA=./data
python scripts/materialize_demandshift_inputs.py --seed-start 7 --seed-count 1
```

```python
from textpredopt.harness.config import data_root
from textpredopt.pipeline.evaluate import evaluate
from textpredopt.pipeline.periods import open_period

period = open_period("demandshift", seed=7)
output = data_root() / "quickstart" / "per_unit.csv"
evaluate([period], methods=("notext", "tfidf"), families=("linear",),
         output=output, work=output.with_suffix(".work"))
```

Each row of `per_unit.csv` reports one method on one test period:

| method | loss | regret |
| --- | ---: | ---: |
| No-text | 2.807 | 64.69 |
| TF-IDF | 3.277 | 78.16 |

The other tasks use the same calls once their inputs are staged. The [data guide](docs/DATA.md) stages the inputs, and the [pipeline guide](docs/PIPELINE.md) runs LLM extraction and direct forecasts.

## Tasks

| Task | ID | Forecast used by the optimizer | Test periods | Data |
| --- | --- | --- | --- | --- |
| Inventory Planning | `demandshift` | Demand quantiles (10%, 50%, 90%) | 32 generator seeds, 7–38 | [guide](tasks/demandshift_inventory_v2/datasheet.md) |
| Fuel Purchase Timing | `timemmd` | Probability the price rises by more than the 0.5% carrying cost | 10 rolling blocks | [guide](tasks/timemmd_energy/datasheet.md) |
| Retail Assortment | `amazon` | Median next-quarter verified-review count, divided by 100, used as MNL attraction | 10 quarters, 2018 Q1–2020 Q2 | [guide](tasks/amazon_assortment/datasheet.md) |
| Patch Prioritization | `cyberpatch` | Probability of a KEV listing within 180 days after the publication month ends | 9 months, June 2025–February 2026 | [guide](tasks/cyberpatch_knapsack/datasheet.md) |
| Stock Portfolio | `stocknet` | Median next-day excess return | 10 rolling test dates | [guide](tasks/stocknet_portfolio/datasheet.md) |

## Documentation

| Guide | Contents |
| --- | --- |
| [Data](docs/DATA.md) | Sources, licences and rebuilding each task's inputs |
| [Pipeline](docs/PIPELINE.md) | Building model requests, running models and evaluating |
| [Reporting rules](docs/PIPELINE.md#reporting-results) | Test periods, predictor selection and incomplete coverage |
| [Add a task](docs/ADD_TASK.md) and [add a method](docs/ADD_METHOD.md) | Extending the benchmark |
| [Conformance](docs/CONFORMANCE.md) | Checks a new task must pass |
| [Paper tables and figures](scripts/paper/README.md) | Reproducing the paper's tables and figures |
| [Contributing](.github/CONTRIBUTING.md) | Development setup and pull requests |

## Citation

```bibtex
@misc{ye2026textpredopt,
  author = {Ye, Tinghan and Van Hentenryck, Pascal},
  title = {{TextPredOpt}: A Testbed for {LLM} Predict-then-Optimize with Textual Information},
  year = {2026},
  month = nov,
  eprint = {2612.02419},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2612.02419},
  note = {Preprint}
}
```

Software citation metadata is in [CITATION.cff](CITATION.cff).
