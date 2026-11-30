# The instance contract

An adapter's `build(split, seed)` returns `Instance` objects. This guide
documents the shared fields and provides examples for the structures below.
`tests/test_instance_contract.py` runs those examples.

The dataclass is `Instance` in `src/textpredopt/harness/schemas.py`. It
validates the common envelope. The input builders and solvers validate their
structure-specific fields.

## The seven fields

| Field | Type | Required |
|---|---|---|
| `instance_id` | non-empty string | yes; unique within a split |
| `split` | one of `train`, `val`, `test_id`, `test_ood_style`, `test_ood_regime` | yes |
| `text_docs` | non-empty list of `TextDocument` | yes |
| `structured_covariates` | object | yes |
| `semantic_targets_optional` | object or `null` | no; only DemandShift uses it |
| `uncertainty_targets` | object | yes in the dataclass and its serialized form. Label-free views use `{}`. |
| `optimization_metadata` | object | yes |

A `TextDocument` needs `doc_id`, `text` and `doc_type`, all non-empty strings,
plus an optional `metadata` object. `text_docs` may not be empty: a task with no
text is not a text-informed decision problem.

## What every structure requires

Prediction is shared by every task, so three keys are required whatever the
decision structure. They are read by
`src/textpredopt/prediction/features.py` and
`src/textpredopt/structures/scenarios.py`.

`structured_covariates.skus` contains one row per decision unit, keyed by
`sku_id`. `structured_covariates.context` holds shared instance fields. The
predictor configuration determines which fields enter the feature matrix. For
tasks using `task_eligible_feature_policy.py`, the policy filters field names
before encoding eligible numeric values and registered categorical fields.

Labeled instances carry one `uncertainty_targets.sku_targets` entry per SKU. The
task defines its outcome and any reference forecast fields. Monthly Patch labels
use `sku_id` and `realized_risk_event` after the evaluator joins the separately
stored events by SKU. The decision-input files omit outcomes.

**`optimization_metadata.optimizer_type`**, the structure this instance is
built for. It is documentation rather than dispatch, since the experiment's
optimizer config selects the solver, but a mismatch between the two is a bug
worth being able to see.

## Temporal tasks

A task whose splits are separated in time carries two more keys:

- The decision anchor as an ISO date string. Set
  `split_integrity.anchor_date_feature` in the conformance declaration to
  the field that carries it, such as `structured_covariates.context.anchor_date`
  or `optimization_metadata.anchor_date`. B6 uses the declared anchor to
  check split boundaries. B5 checks timing from the feature provenance declaration.
- `structured_covariates.context.split_semantic`, a string that must equal the
  value the dataset config's `split_semantics` declares for that split. B6 fails
  the task when the two disagree: a split named `test_ood_style` that is really
  a later time block must say `test_future`, not `test_id`.

The standard fitted feature builder excludes `split_semantic` and
string-valued context keys ending in `_date`. The task-eligible feature
policy uses its own field rules.

The legacy StockNet sector-holdout configuration keeps `anchor_date` in
`optimization_metadata` because held-out tickers can share dates with training
tickers. A date coefficient fitted to the training tickers' same-day labels
can encode that day's realized market move. The paper's rolling configuration
uses chronological train, validation, and test windows, with an empty
`test_ood_style` split.

## `newsvendor_capacitated`

Order continuous quantities for several SKUs against one shared capacity.
Implemented in `src/textpredopt/structures/newsvendor_capacitated.py`.

| Location | Key | Meaning |
|---|---|---|
| `optimization_metadata` | `capacity` | number; total units the instance may order |
| `optimization_metadata` | `sku_params` | list of objects, one per SKU |
| `sku_params[]` | `sku_id` | matches the covariate and target entries |
| `sku_params[]` | `sell_price` | revenue per unit sold |
| `sku_params[]` | `unit_cost` | cost per unit ordered |
| `sku_params[]` | `salvage_value` | recovery per unsold unit |
| `sku_targets[]` | `realized_demand` | realized demand |
| `sku_targets[]` | `oracle_quantiles` | `q10`, `q50`, `q90` of the true demand law |

<!-- example: newsvendor_capacitated -->
```json
{
  "instance_id": "example_newsvendor::test_id::000",
  "split": "test_id",
  "text_docs": [
    {
      "doc_id": "example-newsvendor-note",
      "doc_type": "market_note",
      "text": "Regional demand held steady through the quarter.",
      "metadata": {"anchor_date": "2020-05-05"}
    }
  ],
  "structured_covariates": {
    "context": {
      "task_type": "retail_replenishment",
      "anchor_date": "2020-05-05",
      "split_semantic": "test_id",
      "horizon_days": 7
    },
    "skus": [{"sku_id": "sku_000", "category": "cat_1", "base_demand": 12.0}]
  },
  "semantic_targets_optional": null,
  "uncertainty_targets": {
    "sku_targets": [
      {
        "sku_id": "sku_000",
        "realized_demand": 12.0,
        "oracle_quantiles": {"q10": 10.0, "q50": 12.0, "q90": 14.0}
      }
    ]
  },
  "optimization_metadata": {
    "optimizer_type": "newsvendor_capacitated",
    "capacity": 12.0,
    "sku_params": [
      {
        "sku_id": "sku_000",
        "sell_price": 10.0,
        "unit_cost": 6.0,
        "salvage_value": 2.0
      }
    ]
  }
}
```

## `threshold_act_wait`

Decide independently, per item, whether to act now or wait. Implemented in
`src/textpredopt/structures/threshold_act_wait.py`.

| Location | Key | Meaning |
|---|---|---|
| `optimization_metadata` | `sku_params` | list of objects, one per item |
| `sku_params[]` | `sku_id` | matches the covariate and target entries |
| `sku_params[]` | `patch_cost` | cost of acting |
| `sku_params[]` | `wait_cost` | cost of waiting; optional, defaults to `0.0` |
| `sku_params[]` | `loss_if_exploited` | loss when the event happens and you waited |
| `sku_params[]` | `residual_loss_if_patched` | loss when the event happens and you acted |
| `sku_targets[]` | `realized_risk_event` | the realized binary event, `0.0` or `1.0` |
| `sku_targets[]` | `realized_demand` | the same number; the shared feature table reads this name |

The default act-wait threshold is derived from the cost parameters. With no
threshold override, the solver waits whenever `loss_if_exploited` is at most
`residual_loss_if_patched`. A3 checks for degenerate decisions.

<!-- example: threshold_act_wait -->
```json
{
  "instance_id": "example_act_wait::test_id::000",
  "split": "test_id",
  "text_docs": [
    {
      "doc_id": "example-act-wait-note",
      "doc_type": "advisory",
      "text": "Remote code execution reported against the default configuration.",
      "metadata": {"anchor_date": "2021-03-01"}
    }
  ],
  "structured_covariates": {
    "context": {
      "task_type": "vulnerability_triage",
      "anchor_date": "2021-03-01",
      "split_semantic": "test_id",
      "horizon_days": 180
    },
    "skus": [{"sku_id": "item_000", "severity_score": 9.8}]
  },
  "semantic_targets_optional": null,
  "uncertainty_targets": {
    "sku_targets": [
      {
        "sku_id": "item_000",
        "realized_demand": 1.0,
        "realized_risk_event": 1.0,
        "oracle_quantiles": {"q10": 1.0, "q50": 1.0, "q90": 1.0}
      }
    ]
  },
  "optimization_metadata": {
    "optimizer_type": "threshold_act_wait",
    "sku_params": [
      {
        "sku_id": "item_000",
        "patch_cost": 15.0,
        "wait_cost": 0.0,
        "loss_if_exploited": 100.0,
        "residual_loss_if_patched": 5.0
      }
    ]
  }
}
```

## `budget_knapsack`

Choose which items to act on under one shared budget. Implemented in
`src/textpredopt/structures/budget_knapsack.py`. The item parameters are
the act-wait parameters, with two additions.

| Location | Key | Meaning |
|---|---|---|
| `optimization_metadata` | `coupling_key` | string naming the set of instances that share one budget |
| `sku_params[]` | `patch_cost` | must be finite and strictly positive |
| optimizer config | `budget_fraction` | fraction of the all-item patch cost the plan may spend |
| optimizer config | `cost_precision` | integer scaling for exact costs; defaults to `1000` |

`budget_fraction` is read from the experiment's optimizer config, not from the
instance, because it is a property of the policy being evaluated rather than of
the data. `coupling_key` is read from the instance, because which items compete
for one budget is a property of the data. Naming no coupling key in the
optimizer config pools the whole split into one knapsack. A task whose budget
resets each period must name the key carrying that period, or hindsight moves
budget across time.

<!-- example: budget_knapsack -->
```json
{
  "instance_id": "example_knapsack::test_id::000",
  "split": "test_id",
  "text_docs": [
    {
      "doc_id": "example-knapsack-note",
      "doc_type": "advisory",
      "text": "Proof-of-concept exploit code published to a public repository.",
      "metadata": {"anchor_date": "2021-03-01"}
    }
  ],
  "structured_covariates": {
    "context": {
      "task_type": "vulnerability_triage",
      "anchor_date": "2021-03-01",
      "split_semantic": "test_id",
      "horizon_days": 180
    },
    "skus": [{"sku_id": "item_000", "severity_score": 9.8}]
  },
  "semantic_targets_optional": null,
  "uncertainty_targets": {
    "sku_targets": [
      {
        "sku_id": "item_000",
        "realized_demand": 1.0,
        "realized_risk_event": 1.0,
        "oracle_quantiles": {"q10": 1.0, "q50": 1.0, "q90": 1.0}
      }
    ]
  },
  "optimization_metadata": {
    "optimizer_type": "budget_knapsack",
    "coupling_key": "2021-03-01",
    "sku_params": [
      {
        "sku_id": "item_000",
        "patch_cost": 12.0,
        "wait_cost": 0.0,
        "loss_if_exploited": 100.0,
        "residual_loss_if_patched": 5.0
      }
    ]
  }
}
```

## `mean_variance_portfolio`

Choose continuous long-only weights over a coupled set of assets. Implemented in
`src/textpredopt/structures/mean_variance_portfolio.py`. The portfolio
reads asset and group fields directly from `optimization_metadata`. The
portfolio and MNL assortment both build their inputs without `sku_params`.

One instance is one asset on one decision date, and it must carry exactly one
entry in `sku_targets`. The instances sharing a `coupling_key` are assembled
into one portfolio by
`src/textpredopt/prediction/selection.py::_portfolio_group_parameters`.

| Location | Key | Meaning |
|---|---|---|
| `optimization_metadata` | `coupling_key` | string; the instances solved as one portfolio |
| `optimization_metadata` | `assets` | list of every asset identifier in the group, in a fixed order |
| `optimization_metadata` | `covariance` | full symmetric PSD matrix aligned with `assets` |
| `optimization_metadata` | `covariance_assets` | the asset order the covariance rows use |
| `optimization_metadata` | `covariance_row` | this asset's row, when the full matrix is not carried |
| `optimization_metadata` | `previous_weights` | mapping asset to its weight before this decision; sums to one |
| `optimization_metadata` | `position_limit` | upper bound per weight, in `(0, 1]`; `position_limit * len(assets)` must be at least one |
| `optimization_metadata` | `risk_aversion` | the `lambda` multiplying the variance term |
| `optimization_metadata` | `turnover_cost` | the `kappa` multiplying the L1 distance from `previous_weights` |
| `sku_targets[]` | `realized_demand` | the realized return, signed |

Supply either the full `covariance` on every instance or one `covariance_row`
per asset plus `covariance_assets`. The group assembler accepts both.
`position_limit`, `risk_aversion` and `turnover_cost` may instead be declared on
the optimizer config, which takes precedence over the instance.

<!-- example: mean_variance_portfolio -->
```json
{
  "instance_id": "example_portfolio::test_id::2020-05-05::asset_a",
  "split": "test_id",
  "text_docs": [
    {
      "doc_id": "example-portfolio-note",
      "doc_type": "social_post",
      "text": "Traders discussing the upcoming earnings call for asset_a.",
      "metadata": {"created_at": "2020-05-04T20:00:00+00:00"}
    }
  ],
  "structured_covariates": {
    "context": {
      "task_type": "daily_portfolio",
      "split_semantic": "test_id",
      "horizon_days": 1
    },
    "skus": [{"sku_id": "asset_a", "trailing_return": 0.002}]
  },
  "semantic_targets_optional": null,
  "uncertainty_targets": {
    "sku_targets": [
      {
        "sku_id": "asset_a",
        "realized_demand": 0.003,
        "realized_return": 0.003,
        "oracle_quantiles": {"q10": 0.003, "q50": 0.003, "q90": 0.003}
      }
    ]
  },
  "optimization_metadata": {
    "optimizer_type": "mean_variance_portfolio",
    "anchor_date": "2020-05-04",
    "coupling_key": "2020-05-05",
    "assets": ["asset_a", "asset_b"],
    "covariance_assets": ["asset_a", "asset_b"],
    "covariance": [[0.0004, 0.0001], [0.0001, 0.0005]],
    "covariance_row": [0.0004, 0.0001],
    "previous_weights": {"asset_a": 0.5, "asset_b": 0.5},
    "previous_weight": 0.5,
    "position_limit": 0.8,
    "risk_aversion": 5.0,
    "turnover_cost": 0.001
  }
}
```

## `mnl_assortment`

Choose which of a group's candidate products to offer, at most `cardinality` of
them, when a customer picks among what is offered under a multinomial-logit
choice model with an outside option. Implemented in
`src/textpredopt/structures/mnl_assortment.py`. Like the portfolio, this
structure does not use `sku_params`.

One instance is one candidate product in one decision period, and it must carry
exactly one entry in `sku_targets`. The instances sharing a `coupling_key` are
assembled into one assortment problem by
`src/textpredopt/structures/assortment_inputs.py::assortment_group_parameters`,
which requires the group to hold exactly one instance per product listed in
`assets`.

| Location | Key | Meaning |
|---|---|---|
| `optimization_metadata` | `coupling_key` | string; the instances competing for one shelf |
| `optimization_metadata` | `assets` | every candidate product in the group, in a fixed order; identical on every instance in the group |
| `optimization_metadata` | `cardinality` | whole number in `[1, len(assets)]`; how many products may be offered; identical on every instance |
| `optimization_metadata` | `margin_rate` | share of listed revenue kept per sale, in `(0, 1]`; identical on every instance |
| `optimization_metadata` | `revenue` | this product's listed revenue per sale, nonnegative |
| `optimization_metadata` | `prior_attraction` | this product's previous-period attraction proxy, nonnegative; the `top_k_popularity` floor ranks on it |
| `sku_targets[]` | `realized_demand` | this product's realized MNL attraction weight, nonnegative |

The contribution one sale earns is `revenue * margin_rate`, so `revenue` is the
listed price and not a figure with the margin already taken out. A provider that
applies the margin before writing `revenue` takes it twice. That mistake does not
change which assortment is chosen, because scaling every product's coefficient by
one constant leaves the arg-max unchanged, so it surfaces only as revenue and
regret reported smaller than they are. `assets`,
`cardinality` and `margin_rate` describe the decision event rather than the
product, and every instance in the group restates them. The assembler raises
when two instances disagree, because a group whose rows disagree about how many
shelf slots exist is not one decision event. The optimizer config carries the optimizer name, its ID and `coupling_key`.
The assembler rejects config keys reserved for instance-owned assortment inputs.

**What the predictor is asked for.** The uncertain quantity is the product's
MNL attraction weight, not its sales and not its choice share. That weight is
what the predictor forecasts and what `realized_demand` carries. Choice shares
follow from the weights rather than being predicted: for whichever assortment
is offered, the share of customers picking product `i` is
`v_i / (1 + sum over the offered products of v_j)`.

For Retail Assortment, the source does not record which products customers
could choose among at the same time. The evaluator applies the same MNL formula
to each candidate assortment, using target-quarter verified-review counts as
attraction proxies. A task adopting this structure must describe the source of
its attraction weights in its datasheet.

Attraction weights are clipped to a small positive floor before every solve, so
a predictor whose point forecast of a nonnegative quantity comes back at or
below zero still leaves the choice probabilities well defined. The clip is
applied to predicted and realized weights alike.

<!-- example: mnl_assortment -->
```json
{
  "instance_id": "example_assortment::test_id::2021-06-01::product_000",
  "split": "test_id",
  "text_docs": [
    {
      "doc_id": "example-assortment-review",
      "doc_type": "customer_review",
      "text": "Arrived quickly and the fit runs true to size.",
      "metadata": {"anchor_date": "2021-06-01"}
    }
  ],
  "structured_covariates": {
    "context": {
      "task_type": "category_assortment",
      "anchor_date": "2021-06-01",
      "split_semantic": "test_id",
      "horizon_days": 30
    },
    "skus": [{"sku_id": "product_000", "prior_attraction": 0.40}]
  },
  "semantic_targets_optional": null,
  "uncertainty_targets": {
    "sku_targets": [
      {
        "sku_id": "product_000",
        "realized_demand": 0.55,
        "oracle_quantiles": {"q10": 0.30, "q50": 0.55, "q90": 0.80}
      }
    ]
  },
  "optimization_metadata": {
    "optimizer_type": "mnl_assortment",
    "coupling_key": "electronics::2021-06-01",
    "assets": ["product_000", "product_001", "product_002"],
    "cardinality": 2,
    "margin_rate": 0.30,
    "revenue": 24.0,
    "prior_attraction": 0.40
  }
}
```

## Adding a structure

A new structure implements the five methods of `DecisionStructure` in
`src/textpredopt/structures/base.py` and documents its keys here, in a
section of the same shape, with an example the contract test picks up. It also
needs a template in `src/textpredopt/harness/scaffold.py` so the scaffold
can generate valid placeholder data for it.
