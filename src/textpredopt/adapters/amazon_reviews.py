"""Amazon Reviews 2023 quarterly assortment-and-replenishment provider.

One instance is one ``(item, target quarter)`` pair from a single Amazon
category. The anchor is the first day of the target quarter; the text is the
item's verified-purchase reviews whose own timestamps fall in the quarter
immediately before it; and the label is the item's verified-purchase review
count in the target quarter, expressed as a fraction of a declared demand
scale.

**The label is a declared proxy, not sales.** Amazon publishes no unit sales.
Counting verified-purchase reviews counts a biased, lagged and censored subset
of purchases: review propensity varies by item, by price, by category and over
time, a review is written days to months after the purchase, and an item that
sells without being reviewed contributes nothing. ``tasks/*/datasheet.md``
states the biases in full. Nothing in this module presents the label as sales.

``assortment_formulation`` selects what the instances are built for.

``"sku_costs"`` is the per-item mode. Two decision structures read those
instances: the capacitated newsvendor reads ``realized_demand`` and the
newsvendor prices in ``sku_params``; the budget knapsack reads
``realized_risk_event`` -- the same demand clipped into ``[0, 1]``, because that
structure treats its outcome as a probability -- and the shelf-cost fields in
the same mapping. Both consume one set of predictions, so the demand label is
normalized once here rather than twice downstream.

``"mnl"`` is the coupled mode. One decision event is a product family in a
target quarter, the decision offers ``cardinality`` of its candidates under a
multinomial-logit choice model, and the label is read as the product's
attraction weight rather than as an order quantity. Instances are still one per
``(item, target quarter)``, because the prediction task does not change; what
changes is that every instance of one family-quarter repeats the group's offer
set, its cap and its coupling key, so the structure can rebuild the whole
decision from any of them. Nothing about a group depends on a label: membership
and the cap are settled from pre-anchor review counts and declared constants.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Callable

from textpredopt.adapters.amazon_reviews_preprocess import (
    Candidate,
    CountPanel,
    ItemMetadata,
    ReviewRow,
    assortment_costs,
    build_count_panel,
    eligible_candidates,
    mnl_assortment_groups,
    mnl_revenue,
    newsvendor_costs,
    open_jsonl,
    parse_date,
    quarter_label,
    quarter_range,
    quarter_start,
    rating_features,
    read_metadata_index,
    read_review,
    select_review_window,
    stratified_sample,
    subcategory_key,
    winsorized_price,
)
from textpredopt.adapters.base import BaseProvider
from textpredopt.compat import dataclass, field
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.harness.schemas import Instance, TextDocument

#: Provenance states this provider may declare for its text documents.
#:
#: ``as_of_declared_window`` is the accurate state, and it is the only one this
#: cell accepts. Every review carries its own interaction timestamp and the
#: builder keeps only reviews timestamped inside the quarter before the anchor,
#: so a kept review demonstrably *existed* at the anchor -- which is more than
#: the Time-MMD cell can say. What cannot be verified is that its **text** is
#: the text that existed then: the corpus is a 2023 crawl, a reviewer may edit
#: a posted review without changing its timestamp, and reviews are removed from
#: the site after the fact. The corpus records no edit flag and no revision
#: history, so the exposure is bounded in count but not in content, which is
#: exactly the residual ``as_of_declared_window`` names. ``as_of_anchor`` is
#: rejected rather than silently accepted, so a config cannot make the stronger
#: claim without changing this file.
TEXT_PROVENANCE_VALUES = frozenset({"as_of_declared_window"})

#: Default meaning of each frozen split name for this temporal cell.
DEFAULT_SPLIT_SEMANTICS: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "test_id": "test_id",
    "test_ood_style": "test_id",
    "test_ood_regime": "test_future",
}

#: Floor on the oracle's demand quantiles, in scaled demand units.
#:
#: The oracle is perfect foresight: its three quantiles are all the realized
#: demand, so the sample-average-approximation oracle draws a point mass. That
#: evaluator parameterizes a lognormal and needs strictly positive quantiles,
#: which a quarter of no sales does not provide. The floor is small enough that
#: the oracle's order for a zero-demand quarter is zero to six decimal places.
ORACLE_QUANTILE_FLOOR = 1e-6

#: Formulations this provider can build instances for.
#:
#: ``sku_costs`` is the per-item mode the newsvendor and knapsack cells read.
#: ``mnl`` is the coupled cardinality-constrained assortment mode. The value is
#: checked rather than defaulted, so a misspelled config fails instead of
#: quietly building the other decision problem.
ASSORTMENT_FORMULATIONS = frozenset({"sku_costs", "mnl"})


def _iso(value: date) -> str:
    return value.isoformat()


def _sku_id(item_id: str, quarter: int) -> str:
    """Return the decision-unit identifier for one ``(item, quarter)`` pair."""

    return f"{item_id}@{quarter_label(quarter)}"


@dataclass(frozen=True, slots=True)
class _GroupPlan:
    """The coupled-group facts every instance of one group repeats verbatim."""

    group_key: str
    quarter: int
    assets: tuple[str, ...]
    cardinality: int


@dataclass(slots=True)
class _Assembled:
    """Everything the second pass collects for one sampled instance."""

    candidate: Candidate
    prior_reviews: list[ReviewRow] = field(default_factory=list)
    reviews_to_anchor: int = 0
    rating_sum_to_anchor: float = 0.0


@dataclass(slots=True)
class AmazonReviewsProvider(BaseProvider):
    """Build quarterly item-demand instances from one Amazon category."""

    dataset_id: str
    reviews_path: str
    meta_path: str

    split_windows: dict[str, list[str]] = field(default_factory=dict)
    split_sizes: dict[str, int] = field(default_factory=dict)
    split_semantics: dict[str, str] = field(default_factory=dict)

    category: str = "Appliances"
    held_out_subcategory: str = ""
    style_split: str = "test_ood_style"

    label_type: str = "verified_review_count_next_quarter"
    label_observation_date: str | None = None

    lookback_quarters: int = 4
    min_prior_reviews: int = 1

    assortment_formulation: str = "sku_costs"
    group_subcategory_depth: int = 3
    min_group_size: int = 9
    max_group_size: int = 30
    cardinality_fraction: float = 0.20
    cardinality_floor: int = 3

    max_reviews_per_instance: int = 12
    max_review_chars: int = 1200
    max_total_text_chars: int = 6000

    demand_scale: float = 100.0
    margin_rate: float = 0.30
    salvage_rate: float = 0.25
    shelf_cost_rate: float = 0.20
    capacity_multiplier: float = 2.0
    capacity_floor_units: float = 1.0

    fallback_price: float = 30.91
    min_price: float = 5.0
    max_price: float = 500.0

    text_provenance: str = "as_of_declared_window"

    _panel: CountPanel | None = field(default=None, repr=False)
    _metadata_index: dict[str, ItemMetadata] | None = field(default=None, repr=False)
    _metadata: dict[str, Any] = field(default_factory=dict, repr=False)
    _cache: dict[int, dict[str, list[Instance]]] = field(
        default_factory=dict, repr=False
    )

    # ------------------------------------------------------------- interface

    def build(self, split: str, seed: int) -> list[Instance]:
        self.validate_split(split)
        return self.build_all(seed)[split]

    def build_all(self, seed: int) -> dict[str, list[Instance]]:
        key = int(seed)
        if key not in self._cache:
            self._cache[key] = self._build_all_splits(key)
        return self._cache[key]

    def build_metadata(self) -> dict[str, Any]:
        """Return counts describing the most recent build.

        The materializer copies this into the dataset manifest verbatim, so it
        carries the numbers the split files cannot show: how many candidates
        each window offered, how many prices were imputed or winsorized, and how
        often a text or price cap bound.
        """

        if not self._metadata:
            raise RuntimeError("build_all must run before build_metadata")
        return dict(self._metadata)

    # --------------------------------------------------------------- loading

    def preload_corpus(
        self, panel: CountPanel, metadata_index: dict[str, ItemMetadata]
    ) -> None:
        """Install an already-read corpus instead of reading the files again.

        The rolling materializer builds one provider per origin over the same
        two files. The count panel and the metadata index depend on the files
        alone, not on any window, so reading them once and handing the same
        objects to every origin is the same data and about a minute of I/O
        cheaper per origin. Nothing else is shared: each origin still collects
        its own review text and builds its own instances.
        """

        self._panel = panel
        self._metadata_index = metadata_index

    def _panel_data(self) -> CountPanel:
        if self._panel is None:
            self._panel = build_count_panel(self.reviews_path)
        return self._panel

    def _metadata_data(self) -> dict[str, ItemMetadata]:
        if self._metadata_index is None:
            self._metadata_index = read_metadata_index(self.meta_path)
        return self._metadata_index

    def _subcategory(self, item_id: str) -> str:
        row = self._metadata_data().get(item_id)
        return "" if row is None else subcategory_key(row.categories)

    def _group_key(self, item_id: str) -> str:
        """Return the product family one item's assortment group is drawn from.

        The depth is separate from the held-out-family depth on purpose. The
        style hold-out needs a family large enough to fill a split; a coupled
        assortment needs families small enough that offering a fraction of one
        is a decision. An item whose metadata names no category has no family
        and joins no group; the counts say how many were dropped that way.
        """

        row = self._metadata_data().get(item_id)
        if row is None:
            return ""
        return subcategory_key(row.categories, depth=int(self.group_subcategory_depth))

    def _item_filter(self, split: str) -> Callable[[str], bool] | None:
        """Return the held-out-family filter this split needs.

        The style split is exactly one product family and every other split is
        everything but that family, so an item never crosses between them. An
        item whose metadata names no category is treated as outside the held-out
        family: the family membership is asserted, never assumed.
        """

        family = str(self.held_out_subcategory).strip()
        if not family:
            return None
        if split == str(self.style_split):
            return lambda item_id: self._subcategory(item_id) == family
        return lambda item_id: self._subcategory(item_id) != family

    # --------------------------------------------------------------- sampling

    def _window_quarters(self, split: str) -> list[int]:
        window = self.split_windows.get(split)
        if not isinstance(window, (list, tuple)) or len(window) != 2:
            raise ValueError(
                f"split_windows[{split!r}] must be a [first_quarter, last_quarter] pair"
            )
        quarters = quarter_range(str(window[0]), str(window[1]))
        observed_through = parse_date(self.label_observation_date)
        if observed_through is not None:
            quarters = [
                quarter
                for quarter in quarters
                if quarter_start(quarter + 1) <= observed_through
            ]
        if not quarters:
            raise ValueError(
                f"No target quarter in split {split!r} closes on or before "
                f"label_observation_date {self.label_observation_date!r}"
            )
        return quarters

    def _select(self, seed: int) -> tuple[dict[str, list[Candidate]], dict[str, Any]]:
        panel = self._panel_data()
        selected: dict[str, list[Candidate]] = {}
        pool_counts: dict[str, dict[str, Any]] = {}
        for split in VALID_SPLITS:
            size = int(self.split_sizes.get(split, 0))
            if size <= 0:
                selected[split] = []
                continue
            candidates = eligible_candidates(
                panel,
                quarters=self._window_quarters(split),
                lookback_quarters=self.lookback_quarters,
                min_prior_reviews=self.min_prior_reviews,
                item_filter=self._item_filter(split),
            )
            rows = stratified_sample(
                candidates, size=size, seed=seed, label=f"{self.dataset_id}:{split}"
            )
            selected[split] = rows
            positives = sum(1 for row in candidates if row.demand_units > 0)
            pool_counts[split] = {
                "eligible_candidates": len(candidates),
                "eligible_nonzero_demand": positives,
                "eligible_nonzero_share": (
                    positives / len(candidates) if candidates else None
                ),
                "selected": len(rows),
                "selected_nonzero_demand": sum(
                    1 for row in rows if row.demand_units > 0
                ),
                "distinct_items_selected": len({row.item_id for row in rows}),
                "quarters": [quarter_label(q) for q in self._window_quarters(split)],
            }
        return selected, pool_counts

    def _select_groups(
        self,
    ) -> tuple[
        dict[str, list[Candidate]],
        dict[str, Any],
        dict[tuple[str, int], _GroupPlan],
    ]:
        """Return the coupled assortment groups of every configured split.

        A split is built when ``split_windows`` names a window for it, and it
        holds every group that window offers. There is no sampling: the offer
        set of a family-quarter is the decision event, and drawing a subset of
        it would evaluate a decision the category manager never faces. That is
        also why the seed does not appear here: in this mode a replication is a
        different origin rather than a different draw.
        """

        panel = self._panel_data()
        selected: dict[str, list[Candidate]] = {split: [] for split in VALID_SPLITS}
        pool_counts: dict[str, Any] = {}
        plans: dict[tuple[str, int], _GroupPlan] = {}
        declared_sizes = {
            split: int(size)
            for split, size in self.split_sizes.items()
            if int(size) > 0
        }
        if declared_sizes:
            raise ValueError(
                "assortment_formulation='mnl' sizes each split by its groups, so "
                f"split_sizes must be empty; got {sorted(declared_sizes)}"
            )
        for split in VALID_SPLITS:
            window = self.split_windows.get(split)
            if not window:
                continue
            groups, counts = mnl_assortment_groups(
                panel,
                quarters=self._window_quarters(split),
                lookback_quarters=self.lookback_quarters,
                min_prior_reviews=self.min_prior_reviews,
                group_key=self._group_key,
                min_group_size=self.min_group_size,
                max_group_size=self.max_group_size,
                cardinality_fraction=self.cardinality_fraction,
                cardinality_floor=self.cardinality_floor,
                item_filter=self._item_filter(split),
            )
            if not groups:
                raise ValueError(
                    f"Split {split!r} has no assortment group with at least "
                    f"{int(self.min_group_size)} candidates in "
                    f"{[str(part) for part in window]}"
                )
            rows: list[Candidate] = []
            for group in groups:
                plan = _GroupPlan(
                    group_key=group.group_key,
                    quarter=group.quarter,
                    assets=tuple(
                        _sku_id(candidate.item_id, candidate.quarter)
                        for candidate in group.candidates
                    ),
                    cardinality=group.cardinality,
                )
                for candidate in group.candidates:
                    key = (candidate.item_id, candidate.quarter)
                    if key in plans:
                        raise ValueError(
                            "One (item, quarter) belongs to two assortment "
                            f"groups: {key}"
                        )
                    plans[key] = plan
                    rows.append(candidate)
            rows.sort(key=lambda candidate: (candidate.quarter, candidate.item_id))
            selected[split] = rows
            pool_counts[split] = {
                **counts,
                "groups": len(groups),
                "selected": len(rows),
                "selected_nonzero_demand": sum(
                    1 for row in rows if row.demand_units > 0
                ),
                "distinct_items_selected": len({row.item_id for row in rows}),
            }
        return selected, pool_counts, plans

    # ----------------------------------------------------------- second pass

    def _collect(
        self, selected: dict[str, list[Candidate]]
    ) -> dict[tuple[str, int], _Assembled]:
        """Read the review file once more, for the sampled instances only."""

        assembled: dict[tuple[str, int], _Assembled] = {
            (candidate.item_id, candidate.quarter): _Assembled(candidate=candidate)
            for rows in selected.values()
            for candidate in rows
        }
        wanted: dict[str, list[int]] = {}
        for item_id, quarter in assembled:
            wanted.setdefault(item_id, []).append(quarter)
        for payload in open_jsonl(self.reviews_path):
            item_id = payload.get("parent_asin")
            if item_id not in wanted:
                continue
            row = read_review(payload)
            if row is None:
                continue
            for target in wanted[row.item_id]:
                if row.quarter >= target:
                    continue
                record = assembled[(row.item_id, target)]
                record.reviews_to_anchor += 1
                record.rating_sum_to_anchor += row.rating
                if row.quarter == target - 1:
                    record.prior_reviews.append(row)
        return assembled

    # -------------------------------------------------------------- assembly

    def _build_all_splits(self, seed: int) -> dict[str, list[Instance]]:
        if self.text_provenance not in TEXT_PROVENANCE_VALUES:
            raise ValueError(
                "text_provenance must be one of " f"{sorted(TEXT_PROVENANCE_VALUES)}"
            )
        if int(self.lookback_quarters) < 1:
            raise ValueError("lookback_quarters must be at least 1")
        if str(self.assortment_formulation) not in ASSORTMENT_FORMULATIONS:
            raise ValueError(
                "assortment_formulation must be one of "
                f"{sorted(ASSORTMENT_FORMULATIONS)}, got "
                f"{self.assortment_formulation!r}"
            )
        coupled = str(self.assortment_formulation) == "mnl"
        panel = self._panel_data()
        plans: dict[tuple[str, int], _GroupPlan] = {}
        if coupled:
            selected, pool_counts, plans = self._select_groups()
        else:
            selected, pool_counts = self._select(seed)
        assembled = self._collect(selected)
        counters = {
            "price_imputed": 0,
            "price_winsorized": 0,
            "text_capped": 0,
            "demand_above_scale": 0,
            "instances": 0,
        }
        output: dict[str, list[Instance]] = {}
        for split in VALID_SPLITS:
            rows = []
            for candidate in selected[split]:
                record = assembled[(candidate.item_id, candidate.quarter)]
                rows.append(
                    self._instance(
                        panel,
                        record,
                        split,
                        counters,
                        plans.get((candidate.item_id, candidate.quarter)),
                    )
                )
            output[split] = rows
        self._metadata = {
            "category": str(self.category),
            "assortment_formulation": str(self.assortment_formulation),
            "seed": int(seed),
            "held_out_subcategory": str(self.held_out_subcategory),
            "reviews_read": panel.reviews_read,
            "reviews_verified": panel.reviews_verified,
            "items_with_verified_reviews": len(panel.first_quarter),
            "split_pools": pool_counts,
            "demand_scale": float(self.demand_scale),
            "text_caps": {
                "max_reviews_per_instance": int(self.max_reviews_per_instance),
                "max_review_chars": int(self.max_review_chars),
                "max_total_text_chars": int(self.max_total_text_chars),
            },
            "economics": {
                "margin_rate": float(self.margin_rate),
                "fallback_price": float(self.fallback_price),
                "price_bounds": [float(self.min_price), float(self.max_price)],
                # The newsvendor and knapsack rates price a per-item decision.
                # The MNL cell offers products rather than ordering units, so
                # recording them there would record constants nothing reads.
                **(
                    {}
                    if coupled
                    else {
                        "salvage_rate": float(self.salvage_rate),
                        "shelf_cost_rate": float(self.shelf_cost_rate),
                        "capacity_multiplier": float(self.capacity_multiplier),
                    }
                ),
            },
            **counters,
            "assortment_groups": (
                {
                    "group_subcategory_depth": int(self.group_subcategory_depth),
                    "min_group_size": int(self.min_group_size),
                    "max_group_size": int(self.max_group_size),
                    "cardinality_fraction": float(self.cardinality_fraction),
                    "cardinality_floor": int(self.cardinality_floor),
                    "cardinality_rule": (
                        "K = min(n, max(cardinality_floor, "
                        "ceil(cardinality_fraction * n)))"
                    ),
                    "membership_rule": (
                        "Eligible candidates of one product family in one target "
                        "quarter; a family with fewer than min_group_size is "
                        "dropped, and one with more than max_group_size keeps the "
                        "most reviewed in the quarter before the anchor."
                    ),
                    "groups_by_split": {
                        split: int(counts.get("groups_kept", 0))
                        for split, counts in pool_counts.items()
                    },
                    "groups_dropped_by_split": {
                        split: int(counts.get("groups_dropped_below_min_size", 0))
                        for split, counts in pool_counts.items()
                    },
                }
                if coupled
                else None
            ),
            "text_provenance": self.text_provenance,
            "label_type": self.label_type,
            "label_observation_date": self.label_observation_date,
        }
        return output

    def _split_semantic(self, split: str) -> str:
        return str(self.split_semantics.get(split, DEFAULT_SPLIT_SEMANTICS[split]))

    def _lagged_demand(self, panel: CountPanel, candidate: Candidate) -> list[int]:
        return [
            panel.demand(candidate.item_id, candidate.quarter - offset)
            for offset in range(1, int(self.lookback_quarters) + 1)
        ]

    def _text_documents(
        self, record: _Assembled, texts: list[str], kept: list[ReviewRow], anchor: date
    ) -> list[TextDocument]:
        documents: list[TextDocument] = []
        for index, (row, text) in enumerate(zip(kept, texts)):
            documents.append(
                TextDocument(
                    doc_id=(
                        f"{record.candidate.item_id}-"
                        f"{quarter_label(record.candidate.quarter - 1)}-{index}"
                    ),
                    doc_type="customer_review",
                    text=text,
                    metadata={
                        "source": "amazon_reviews_2023",
                        "review_quarter": quarter_label(record.candidate.quarter - 1),
                        "rating": float(row.rating),
                        "helpful_vote": int(row.helpful_vote),
                        "anchor_date": _iso(anchor),
                        "text_provenance": self.text_provenance,
                    },
                )
            )
        return documents

    def _instance(
        self,
        panel: CountPanel,
        record: _Assembled,
        split: str,
        counters: dict[str, int],
        plan: _GroupPlan | None = None,
    ) -> Instance:
        candidate = record.candidate
        anchor = quarter_start(candidate.quarter)
        kept, texts, capped = select_review_window(
            record.prior_reviews,
            max_reviews=self.max_reviews_per_instance,
            max_review_chars=self.max_review_chars,
            max_total_chars=self.max_total_text_chars,
        )
        if not texts:
            raise ValueError(
                "Every instance must carry at least one prior-quarter review: "
                f"{candidate.item_id} at {quarter_label(candidate.quarter)}"
            )
        counters["text_capped"] += int(capped)
        counters["instances"] += 1
        metadata_row = self._metadata_data().get(candidate.item_id)
        price, imputed, winsorized = winsorized_price(
            None if metadata_row is None else metadata_row.price,
            fallback=self.fallback_price,
            minimum=self.min_price,
            maximum=self.max_price,
        )
        counters["price_imputed"] += int(imputed)
        counters["price_winsorized"] += int(winsorized)

        lagged = self._lagged_demand(panel, candidate)
        prior_features = rating_features(record.prior_reviews)
        scale = float(self.demand_scale)
        demand = float(candidate.demand_units) / scale
        counters["demand_above_scale"] += int(demand > 1.0)
        sku_id = _sku_id(candidate.item_id, candidate.quarter)
        context: dict[str, Any] = {
            "task_type": "amazon_reviews_quarterly_demand",
            "anchor_date": _iso(anchor),
            "target_quarter": quarter_label(candidate.quarter),
            "quarter_of_year": candidate.quarter % 4 + 1,
            "horizon_quarters": 1,
            "label_type": self.label_type,
            "label_observation_date": self.label_observation_date,
            "demand_scale": scale,
            "num_text_docs": len(texts),
            "split_semantic": self._split_semantic(split),
        }
        covariates: dict[str, Any] = {
            "sku_id": sku_id,
            "history_listing_age_quarters": float(
                candidate.quarter - panel.first_quarter[candidate.item_id]
            ),
            "history_reviews_to_anchor": float(record.reviews_to_anchor),
            "history_mean_rating_to_anchor": (
                record.rating_sum_to_anchor / record.reviews_to_anchor
                if record.reviews_to_anchor
                else 0.0
            ),
            "history_prior_quarter_reviews": float(lagged[0]),
            "history_prior_year_reviews": float(sum(lagged)),
            "history_prior_quarter_mean_rating": prior_features["mean_rating"],
            "history_prior_quarter_share_five_star": prior_features["share_five_star"],
            "history_prior_quarter_share_low_star": prior_features["share_low_star"],
            "history_prior_quarter_mean_helpful_votes": prior_features[
                "mean_helpful_votes"
            ],
        }
        for offset, value in enumerate(lagged, start=1):
            covariates[f"history_demand_lag_{offset}"] = float(value) / scale
        target = {
            "sku_id": sku_id,
            "realized_demand": demand,
            "realized_verified_reviews": int(candidate.demand_units),
            "realized_risk_event": min(1.0, demand),
            "label_type": self.label_type,
            "target_quarter": quarter_label(candidate.quarter),
            "target_start": _iso(anchor),
            "target_end": _iso(quarter_start(candidate.quarter + 1)),
            "oracle_quantiles": {
                name: max(demand, ORACLE_QUANTILE_FLOOR)
                for name in ("q10", "q50", "q90")
            },
        }
        if plan is None:
            metadata = self._sku_cost_metadata(
                sku_id=sku_id,
                price=price,
                imputed=imputed,
                lagged=lagged,
                scale=scale,
            )
        else:
            metadata = self._mnl_metadata(
                plan,
                sku_id=sku_id,
                price=price,
                imputed=imputed,
                prior_reviews=lagged[0],
                anchor=anchor,
                scale=scale,
            )
        return Instance(
            instance_id=(
                f"amazon_reviews::{candidate.item_id}::"
                f"{quarter_label(candidate.quarter)}"
            ),
            split=split,
            text_docs=self._text_documents(record, texts, kept, anchor),
            structured_covariates={"context": context, "skus": [covariates]},
            semantic_targets_optional=None,
            uncertainty_targets={"sku_targets": [target]},
            optimization_metadata=metadata,
        )

    def _sku_cost_metadata(
        self,
        *,
        sku_id: str,
        price: float,
        imputed: bool,
        lagged: list[int],
        scale: float,
    ) -> dict[str, Any]:
        """Return the per-item newsvendor and knapsack parameters."""

        capacity = (
            max(
                sum(lagged) / len(lagged) * float(self.capacity_multiplier),
                float(self.capacity_floor_units),
            )
            / scale
        )
        parameters = {
            "sku_id": sku_id,
            "unit_price": price,
            "price_imputed": bool(imputed),
            **newsvendor_costs(
                unit_price=price,
                margin_rate=self.margin_rate,
                salvage_rate=self.salvage_rate,
                demand_scale=scale,
            ),
            **assortment_costs(
                unit_price=price,
                margin_rate=self.margin_rate,
                shelf_cost_rate=self.shelf_cost_rate,
                demand_scale=scale,
            ),
        }
        return {
            "optimizer_type": "newsvendor_capacitated",
            "text_provenance": self.text_provenance,
            "capacity": capacity,
            "sku_params": [parameters],
        }

    def _mnl_metadata(
        self,
        plan: _GroupPlan,
        *,
        sku_id: str,
        price: float,
        imputed: bool,
        prior_reviews: int,
        anchor: date,
        scale: float,
    ) -> dict[str, Any]:
        """Return one instance's share of a coupled assortment decision.

        Everything above ``sku_id`` describes the group and is byte-identical on
        every instance of it, so the structure can rebuild the decision from any
        one member and a validator can check that no member disagrees. Below it
        are the two per-product numbers the objective needs: ``revenue`` is the
        listed price a unit of choice share sells for, not the margin it
        earns -- the structure applies ``margin_rate`` itself, once, so
        applying it here too would take it twice -- and ``prior_attraction`` is
        the pre-anchor popularity the attraction floor is built from. It is the
        same quantity as the ``history_demand_lag_1`` covariate; it is repeated
        here because the structure reads it here, and the model gains nothing
        from the copy.
        """

        return {
            "optimizer_type": "mnl_assortment",
            "text_provenance": self.text_provenance,
            "coupling_key": f"{plan.group_key}@{quarter_label(plan.quarter)}",
            "assortment_group": plan.group_key,
            "target_quarter": quarter_label(plan.quarter),
            "anchor_date": _iso(anchor),
            "target_date": _iso(quarter_start(plan.quarter + 1)),
            "assets": list(plan.assets),
            "group_size": len(plan.assets),
            "cardinality": int(plan.cardinality),
            "cardinality_fraction": float(self.cardinality_fraction),
            "cardinality_floor": int(self.cardinality_floor),
            "margin_rate": float(self.margin_rate),
            "demand_scale": float(scale),
            "sku_id": sku_id,
            "unit_price": float(price),
            "price_imputed": bool(imputed),
            "revenue": mnl_revenue(unit_price=price),
            "prior_attraction": float(prior_reviews) / float(scale),
            "prior_attraction_reviews": int(prior_reviews),
        }
