"""The one place a provider name is bound to the adapter that implements it.

A dataset config's ``provider`` field is a key of :data:`PROVIDERS`. Registering
a new domain means adding one entry here and nothing else: the harness, the
conformance gate and the multi-seed runner all reach a provider through
:func:`build_provider`.

The registry's ``adapter`` field carries the same name. A task cell declares the
provider it runs through, and :func:`check_cell_adapter` refuses a registry entry
whose ``adapter`` disagrees with the ``provider`` in the dataset config its
experiment points at. The two names are one fact recorded twice, so the registry
listing states which adapter produced a cell's instances without opening its
configs.

Whether the name is *registered* is checked where it is used, in
:func:`build_provider`, and not when the registry loads. A freshly scaffolded
cell names a provider whose factory entry does not exist yet; that is a to-do
the gate reports beside the unfilled declarations, not a load failure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from textpredopt.adapters.amazon_reviews import AmazonReviewsProvider
from textpredopt.adapters.base import BaseProvider
from textpredopt.adapters.nvd_kev import CyberActWaitProvider
from textpredopt.adapters.stocknet import StockNetPortfolioProvider
from textpredopt.adapters.synthetic_latent import SyntheticLatentProvider
from textpredopt.adapters.timemmd_energy import TimeMMDEnergyProvider
from textpredopt.data.materialized_provider import MaterializedInstanceProvider
from textpredopt.data.real_provider_stub import RealTextProviderStub
from textpredopt.data.stocknet_pseudonymized_provider import (
    provider_from_config as _stocknet_pseudonymized_materialized,
)
from textpredopt.harness.config import load_config, resolve_relative_path

#: A dataset config, already expanded by :func:`load_config`.
DatasetConfig = dict[str, Any]

#: A factory that turns one dataset config into a provider.
ProviderFactory = Callable[[DatasetConfig], BaseProvider]

#: Repository-relative path of this module, quoted in errors and documentation
#: so a contributor is told which file to edit rather than which module to find.
PROVIDER_REGISTRY_FILE = "src/textpredopt/harness/providers.py"


def _synthetic_latent(dataset_config: DatasetConfig) -> BaseProvider:
    """Build the synthetic latent-world provider behind the DemandShift cells."""

    return SyntheticLatentProvider(
        dataset_id=dataset_config["dataset_id"],
        split_sizes=dict(dataset_config["split_sizes"]),
        season_week=int(dataset_config["season_week"]),
        region=str(dataset_config["region"]),
        num_skus_per_category=int(dataset_config["num_skus_per_category"]),
        text_reliability_range=tuple(
            float(value)
            for value in dataset_config.get("text_reliability_range", [0.60, 0.98])
        ),
        capacity_multiplier=float(dataset_config.get("capacity_multiplier", 0.58)),
        generation_version=str(dataset_config.get("generation_version", "v1")),
        p_drop=float(dataset_config.get("p_drop", 0.0)),
        p_contradict=float(dataset_config.get("p_contradict", 0.0)),
    )


def _real_text_stub(dataset_config: DatasetConfig) -> BaseProvider:
    """Build the one-instance stub used by schema and plumbing tests."""

    return RealTextProviderStub(dataset_id=dataset_config["dataset_id"])


def _materialized_instances(dataset_config: DatasetConfig) -> BaseProvider:
    """Read instances a preprocessing script already wrote to JSONL splits."""

    return MaterializedInstanceProvider(
        dataset_id=dataset_config["dataset_id"],
        instances_dir=dataset_config["instances_dir"],
        source_manifest=dataset_config.get("source_manifest"),
        text_provenance=dataset_config.get("text_provenance"),
    )


def _cyber_act_wait(dataset_config: DatasetConfig) -> BaseProvider:
    """Build NVD/KEV vulnerability instances for the act-wait structure."""

    return CyberActWaitProvider(
        dataset_id=dataset_config["dataset_id"],
        nvd_path=dataset_config["nvd_path"],
        kev_path=dataset_config.get("kev_path"),
        epss_path=dataset_config.get("epss_path"),
        split_sizes=dict(dataset_config["split_sizes"]),
        label_type=str(dataset_config.get("label_type", "kev_within_horizon")),
        horizon_days=int(dataset_config.get("horizon_days", 180)),
        anchor_policy=str(dataset_config.get("anchor_policy", "published_date")),
        include_epss=bool(dataset_config.get("include_epss", True)),
        include_cvss=bool(dataset_config.get("include_cvss", True)),
        text_provenance=str(
            dataset_config.get("text_provenance", "snapshot_approximation")
        ),
        dataset_snapshot_date=dataset_config.get("dataset_snapshot_date"),
        label_observation_date=dataset_config.get("label_observation_date"),
        allow_censored_negatives=bool(
            dataset_config.get("allow_censored_negatives", False)
        ),
        min_publish_date=dataset_config.get("min_publish_date"),
        max_publish_date=dataset_config.get("max_publish_date"),
        base_loss=float(dataset_config.get("base_loss", 100.0)),
        base_patch_cost=float(dataset_config.get("base_patch_cost", 15.0)),
        residual_loss_fraction=float(dataset_config.get("residual_loss_fraction", 0.05)),
        max_records=dataset_config.get("max_records"),
        include_already_kev=bool(dataset_config.get("include_already_kev", False)),
        change_history_path=dataset_config.get("change_history_path"),
        as_of_reconstruction=bool(dataset_config.get("as_of_reconstruction", False)),
        anchor_cutoff_policy=str(
            dataset_config.get("anchor_cutoff_policy", "published_timestamp")
        ),
    )


def _amazon_reviews(dataset_config: DatasetConfig) -> BaseProvider:
    """Build Amazon review instances for the newsvendor, knapsack or MNL cell.

    ``assortment_formulation`` selects which decision structure the built
    instances serve; ``"sku_costs"`` is the default per-item mode the
    newsvendor and knapsack cells read, and ``"mnl"`` is the coupled
    cardinality-constrained assortment mode. The MNL mode sizes each split by
    its groups rather than by ``split_sizes``, so a build config for it
    declares no ``split_sizes`` at all, and the per-origin ``split_windows`` a
    rolling-origin build needs are computed by
    :mod:`scripts.materialize_amazon_rolling` rather than stored in the
    checked-in build config, so both default to empty here.
    """

    return AmazonReviewsProvider(
        dataset_id=dataset_config["dataset_id"],
        reviews_path=dataset_config["reviews_path"],
        meta_path=dataset_config["meta_path"],
        split_windows={
            str(split): [str(window[0]), str(window[1])]
            for split, window in dict(dataset_config.get("split_windows", {})).items()
        },
        split_sizes=dict(dataset_config.get("split_sizes", {})),
        split_semantics=dict(dataset_config.get("split_semantics", {})),
        category=str(dataset_config.get("category", "Appliances")),
        held_out_subcategory=str(dataset_config.get("held_out_subcategory", "")),
        style_split=str(dataset_config.get("style_split", "test_ood_style")),
        label_type=str(
            dataset_config.get("label_type", "verified_review_count_next_quarter")
        ),
        label_observation_date=dataset_config.get("label_observation_date"),
        lookback_quarters=int(dataset_config.get("lookback_quarters", 4)),
        min_prior_reviews=int(dataset_config.get("min_prior_reviews", 1)),
        assortment_formulation=str(
            dataset_config.get("assortment_formulation", "sku_costs")
        ),
        group_subcategory_depth=int(dataset_config.get("group_subcategory_depth", 3)),
        min_group_size=int(dataset_config.get("min_group_size", 9)),
        max_group_size=int(dataset_config.get("max_group_size", 30)),
        cardinality_fraction=float(dataset_config.get("cardinality_fraction", 0.20)),
        cardinality_floor=int(dataset_config.get("cardinality_floor", 3)),
        max_reviews_per_instance=int(
            dataset_config.get("max_reviews_per_instance", 12)
        ),
        max_review_chars=int(dataset_config.get("max_review_chars", 1200)),
        max_total_text_chars=int(dataset_config.get("max_total_text_chars", 6000)),
        demand_scale=float(dataset_config.get("demand_scale", 100.0)),
        margin_rate=float(dataset_config.get("margin_rate", 0.30)),
        salvage_rate=float(dataset_config.get("salvage_rate", 0.25)),
        shelf_cost_rate=float(dataset_config.get("shelf_cost_rate", 0.20)),
        capacity_multiplier=float(dataset_config.get("capacity_multiplier", 2.0)),
        capacity_floor_units=float(dataset_config.get("capacity_floor_units", 1.0)),
        fallback_price=float(dataset_config.get("fallback_price", 30.91)),
        min_price=float(dataset_config.get("min_price", 5.0)),
        max_price=float(dataset_config.get("max_price", 500.0)),
        text_provenance=str(dataset_config.get("text_provenance", "as_of_anchor")),
    )


def _timemmd_energy(dataset_config: DatasetConfig) -> BaseProvider:
    """Build Time-MMD energy instances for the act-wait structure."""

    return TimeMMDEnergyProvider(
        dataset_id=dataset_config["dataset_id"],
        prices_path=dataset_config["prices_path"],
        report_path=dataset_config.get("report_path"),
        search_path=dataset_config.get("search_path"),
        split_sizes=dict(dataset_config["split_sizes"]),
        split_semantics=dict(dataset_config.get("split_semantics", {})),
        label_type=str(
            dataset_config.get("label_type", "weekly_price_rise_above_holding_cost")
        ),
        label_observation_date=dataset_config.get("label_observation_date"),
        lookback_weeks=int(dataset_config.get("lookback_weeks", 4)),
        max_lookahead_days=int(dataset_config.get("max_lookahead_days", 7)),
        holding_cost_rate=float(dataset_config.get("holding_cost_rate", 0.005)),
        consumption_units=float(dataset_config.get("consumption_units", 1000.0)),
        residual_loss_fraction=float(dataset_config.get("residual_loss_fraction", 0.05)),
        storage_budget_fraction=float(
            dataset_config.get("storage_budget_fraction", 0.30)
        ),
        text_provenance=str(
            dataset_config.get("text_provenance", "as_of_declared_window")
        ),
        min_anchor_date=dataset_config.get("min_anchor_date"),
        max_anchor_date=dataset_config.get("max_anchor_date"),
        max_instances=dataset_config.get("max_instances"),
    )


def _stocknet_portfolio(dataset_config: DatasetConfig) -> BaseProvider:
    """Build StockNet tweet-and-price instances for a portfolio decision."""

    return StockNetPortfolioProvider(
        dataset_id=dataset_config["dataset_id"],
        price_dir=dataset_config["price_dir"],
        tweet_dir=dataset_config["tweet_dir"],
        split_semantics=dict(dataset_config.get("split_semantics", {})),
        tickers=dataset_config.get("tickers"),
        holdout_sector=str(dataset_config.get("holdout_sector", "healthcare")),
        min_target_date=str(dataset_config.get("min_target_date", "2014-01-01")),
        train_end_date=str(dataset_config.get("train_end_date", "2015-07-31")),
        val_end_date=str(dataset_config.get("val_end_date", "2015-09-30")),
        label_observation_date=str(
            dataset_config.get("label_observation_date", "2016-01-01")
        ),
        regime_window_months=int(dataset_config.get("regime_window_months", 2)),
        min_val_trading_days=int(dataset_config.get("min_val_trading_days", 10)),
        lookback_days=int(dataset_config.get("lookback_days", 20)),
        text_window_hours=int(dataset_config.get("text_window_hours", 24)),
        max_tweets_per_instance=int(dataset_config.get("max_tweets_per_instance", 20)),
        max_text_characters=int(dataset_config.get("max_text_characters", 3000)),
        position_size=float(dataset_config.get("position_size", 1000.0)),
        transaction_cost_rate=float(dataset_config.get("transaction_cost_rate", 0.0010)),
        budget_fraction=float(dataset_config.get("budget_fraction", 0.25)),
        portfolio_formulation=str(
            dataset_config.get("portfolio_formulation", "legacy_binary")
        ),
        cash_rate_daily=float(dataset_config.get("cash_rate_daily", 0.0)),
        risk_aversion=float(dataset_config.get("risk_aversion", 5.0)),
        position_limit=float(dataset_config.get("position_limit", 0.10)),
        turnover_cost=float(dataset_config.get("turnover_cost", 0.0010)),
        covariance_lookback_days=int(dataset_config.get("covariance_lookback_days", 60)),
        covariance_ridge=float(dataset_config.get("covariance_ridge", 1e-8)),
        enable_regime_split=bool(dataset_config.get("enable_regime_split", True)),
        sampling_blocks=int(dataset_config.get("sampling_blocks", 5)),
        sampling_salt=str(dataset_config.get("sampling_salt", "v1")),
        label_type=str(
            dataset_config.get("label_type", "next_day_close_to_close_return")
        ),
        text_provenance=str(dataset_config.get("text_provenance", "as_of_anchor")),
    )


#: Every provider name the harness can build, by the name a dataset config uses.
#: Add one entry to register a new domain. Keep the keys sorted.
PROVIDERS: dict[str, ProviderFactory] = {
    "amazon_reviews": _amazon_reviews,
    "cyber_act_wait": _cyber_act_wait,
    "materialized_instances": _materialized_instances,
    "real_text_stub": _real_text_stub,
    "stocknet_portfolio": _stocknet_portfolio,
    "stocknet_pseudonymized_materialized_instances": _stocknet_pseudonymized_materialized,
    "synthetic_latent": _synthetic_latent,
    "timemmd_energy": _timemmd_energy,
}


def provider_names() -> list[str]:
    """Return every registered provider name in sorted order."""

    return sorted(PROVIDERS)


def build_provider(dataset_config: DatasetConfig) -> BaseProvider:
    """Build the provider a dataset config's ``provider`` field names."""

    provider_name = dataset_config["provider"]
    factory = PROVIDERS.get(str(provider_name))
    if factory is None:
        raise ValueError(
            f"Unsupported provider: {provider_name!r}. A dataset config's "
            f"'provider' field must be a key of the PROVIDERS mapping in "
            f"{PROVIDER_REGISTRY_FILE}, and a task cell's registry 'adapter' "
            f"field must carry the same name. Registered providers: "
            f"{', '.join(provider_names())}. To add one, write a BaseProvider "
            f"subclass under src/textpredopt/adapters/ whose build(split, seed) returns "
            f"Instance objects (see src/textpredopt/adapters/base.py, "
            f"textpredopt.harness.schemas.Instance and "
            f"docs/INSTANCE_CONTRACT.md), then add one entry to PROVIDERS in "
            f"{PROVIDER_REGISTRY_FILE} mapping {provider_name!r} to a factory "
            f"that constructs it from the config."
        )
    return factory(dataset_config)


def dataset_provider_name(experiment_path: Path) -> str | None:
    """Return the provider an experiment config's dataset selects.

    ``None`` means the question could not be asked: the experiment config, or
    the dataset config it points at, is absent or unreadable. Cells whose
    configs are missing are already reported by the conformance gate, and a
    registry load is not the place to duplicate that.
    """

    if not experiment_path.is_file():
        return None
    try:
        experiment = load_config(experiment_path)
        dataset_path = resolve_relative_path(experiment_path, experiment["dataset"])
        if not dataset_path.is_file():
            return None
        dataset = load_config(dataset_path)
    except (OSError, KeyError, TypeError, ValueError):
        # ValueError covers the JSON parse failure load_config re-raises.
        return None
    provider = dataset.get("provider")
    return None if provider is None else str(provider)


def check_cell_adapter(
    *, cell_name: str, adapter: str, experiment_path: Path
) -> None:
    """Raise when a cell's ``adapter`` disagrees with its dataset's provider."""

    declared = dataset_provider_name(experiment_path)
    if declared is None or declared == adapter:
        return
    raise ValueError(
        f"Task cell {cell_name!r} declares adapter {adapter!r} but its dataset "
        f"config selects provider {declared!r}. The two must name the same key "
        f"of the PROVIDERS mapping in {PROVIDER_REGISTRY_FILE}."
    )
