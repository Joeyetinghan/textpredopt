"""Time-MMD Energy pre-buy-versus-wait provider.

One instance is one anchor week of the U.S. retail gasoline price panel. Nine
coupled series (the national average plus the eight PADD regional series) each
carry a binary decision: pre-buy next week's consumption now and pay carry, or
wait and pay next week's uncertain price. The realized risk event is that next
week's price rises by more than the carry cost.

Text comes from the Time-MMD Energy report and search corpora. Upstream assigns
each fact to a ``(start_date, end_date)`` window but records no authoring time,
and report facts routinely quote a price observed *after* their own window. The
adapter therefore anchors on mentioned dates rather than on the window alone;
see ``tasks/timemmd_energy/datasheet.md`` for the rule and its limits.
"""

from __future__ import annotations

from datetime import date, timedelta
from statistics import fmean, pstdev
from typing import Any

from textpredopt.adapters.base import BaseProvider
from textpredopt.adapters.timemmd_energy_preprocess import (
    NATIONAL_SERIES_ID,
    FactRow,
    PriceSeries,
    calendar_features,
    expected_rise_magnitude,
    holding_cost,
    latest_mentioned_date,
    load_facts,
    load_price_series,
    make_act_wait_costs,
    parse_date,
    realized_risk_event,
    week_window,
)
from textpredopt.compat import dataclass, field
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.harness.schemas import Instance, TextDocument

#: Provenance states this provider may declare for its text documents.
#:
#: ``as_of_declared_window`` is the only honest state for Time-MMD: the window
#: assignment is published, the authoring time is not recorded anywhere, and
#: some facts contain post-window information. ``anchor_reconstructed`` is
#: reserved for a corpus whose text was independently reconstructed as of the
#: anchor; setting it does not perform that reconstruction.
TEXT_PROVENANCE_VALUES = frozenset({"as_of_declared_window", "anchor_reconstructed"})

#: Default meaning of each frozen split name for this temporal cell.
DEFAULT_SPLIT_SEMANTICS: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "test_id": "test_id",
    "test_ood_style": "test_id",
    "test_ood_regime": "test_future",
}

#: Lower bound on the calibrated rise magnitude, in dollars per gallon. It keeps
#: ``loss_if_exploited`` strictly above the residual loss when a training window
#: happens to contain no qualifying rise.
MINIMUM_EXPECTED_RISE = 0.001


def _date_to_iso(value: date | None) -> str | None:
    return value.isoformat() if value is not None else None


@dataclass(slots=True)
class _AnchorWeek:
    """One candidate instance: an anchor week and the facts visible at it."""

    row_index: int
    anchor_date: date
    facts: list[tuple[FactRow, date | None]]


@dataclass(slots=True)
class TimeMMDEnergyProvider(BaseProvider):
    """Build weekly pre-buy/wait instances from the Time-MMD Energy files."""

    dataset_id: str
    prices_path: str
    report_path: str | None = None
    search_path: str | None = None

    split_sizes: dict[str, int] = field(default_factory=dict)
    split_semantics: dict[str, str] = field(default_factory=dict)

    label_type: str = "weekly_price_rise_above_holding_cost"
    label_observation_date: str | None = None

    lookback_weeks: int = 4
    max_lookahead_days: int = 7

    holding_cost_rate: float = 0.005
    consumption_units: float = 1000.0
    residual_loss_fraction: float = 0.05
    storage_budget_fraction: float = 0.30

    text_provenance: str = "as_of_declared_window"

    min_anchor_date: str | None = None
    max_anchor_date: str | None = None
    max_instances: int | None = None

    _metadata: dict[str, Any] = field(default_factory=dict, repr=False)

    def build(self, split: str, seed: int) -> list[Instance]:
        del seed
        self.validate_split(split)
        return self._build_all_splits()[split]

    def build_all(self, seed: int) -> dict[str, list[Instance]]:
        del seed
        return self._build_all_splits()

    def build_metadata(self) -> dict[str, Any]:
        """Return counts describing the most recent build.

        Includes how many facts were dropped by the lookahead rule, which the
        materializer records in the dataset manifest.
        """

        if not self._metadata:
            self._build_all_splits()
        return dict(self._metadata)

    # ---------------------------------------------------------------- loading

    def _load_facts(self) -> list[FactRow]:
        facts: list[FactRow] = []
        if self.report_path:
            facts.extend(
                load_facts(
                    self.report_path,
                    source="timemmd_energy_report",
                    source_file="textual/Energy/Energy_report.csv",
                )
            )
        if self.search_path:
            facts.extend(
                load_facts(
                    self.search_path,
                    source="timemmd_energy_search",
                    source_file="textual/Energy/Energy_search.csv",
                )
            )
        return facts

    # ------------------------------------------------------------- anchoring

    def _anchor_weeks(
        self, prices: PriceSeries, facts: list[FactRow]
    ) -> tuple[list[_AnchorWeek], dict[str, int]]:
        """Assign facts to anchor weeks, applying the mentioned-date rule."""

        dropped_lookahead = 0
        unassigned = 0
        by_row: dict[int, _AnchorWeek] = {}
        for fact in sorted(
            facts, key=lambda item: (item.window_start, item.source, item.row_index)
        ):
            base_index = prices.index_at_or_before(fact.window_start)
            if base_index is None or (
                fact.window_start - prices.dates[base_index]
            ) > timedelta(days=6):
                unassigned += 1
                continue
            latest = latest_mentioned_date(
                fact.text,
                window_start=fact.window_start,
                window_end=fact.window_end,
            )
            if (
                latest is not None
                and (latest - fact.window_end).days > int(self.max_lookahead_days)
            ):
                dropped_lookahead += 1
                continue
            _, base_week_end = week_window(prices.dates[base_index])
            anchor = max(base_week_end, fact.window_end)
            if latest is not None:
                anchor = max(anchor, latest)
            anchor_index = prices.index_at_or_before(anchor)
            if anchor_index is None:
                unassigned += 1
                continue
            week = by_row.get(anchor_index)
            if week is None:
                week = _AnchorWeek(row_index=anchor_index, anchor_date=anchor, facts=[])
                by_row[anchor_index] = week
            week.anchor_date = max(week.anchor_date, anchor)
            week.facts.append((fact, latest))
        weeks = [by_row[index] for index in sorted(by_row)]
        counts = {
            "facts_read": len(facts),
            "facts_dropped_beyond_max_lookahead": dropped_lookahead,
            "facts_outside_price_coverage": unassigned,
            "facts_assigned": sum(len(week.facts) for week in weeks),
            "anchor_weeks": len(weeks),
        }
        return weeks, counts

    def _eligible_weeks(
        self, prices: PriceSeries, weeks: list[_AnchorWeek]
    ) -> tuple[list[_AnchorWeek], dict[str, int]]:
        """Keep the anchor weeks with full history, a target, and an in-range date."""

        observed_through = parse_date(self.label_observation_date)
        minimum = parse_date(self.min_anchor_date)
        maximum = parse_date(self.max_anchor_date)
        lookback = int(self.lookback_weeks)
        eligible: list[_AnchorWeek] = []
        without_history = 0
        without_target = 0
        outside_range = 0
        for week in weeks:
            if week.row_index < lookback - 1:
                without_history += 1
                continue
            target_index = week.row_index + 1
            if target_index >= len(prices.dates):
                without_target += 1
                continue
            if observed_through is not None and prices.dates[target_index] > observed_through:
                without_target += 1
                continue
            if minimum is not None and week.anchor_date < minimum:
                outside_range += 1
                continue
            if maximum is not None and week.anchor_date > maximum:
                outside_range += 1
                continue
            eligible.append(week)
        if self.max_instances is not None:
            eligible = eligible[: int(self.max_instances)]
        counts = {
            "weeks_without_full_lookback": without_history,
            "weeks_without_observed_target": without_target,
            "weeks_outside_anchor_range": outside_range,
            "eligible_instances": len(eligible),
        }
        return eligible, counts

    # ----------------------------------------------------------- calibration

    def _calibrate(
        self, prices: PriceSeries, weeks: list[_AnchorWeek]
    ) -> dict[str, float]:
        """Calibrate the per-series rise magnitude on the training weeks only."""

        calibration: dict[str, float] = {}
        for series_id in prices.series_ids:
            values = prices.prices[series_id]
            changes = []
            costs = []
            for week in weeks:
                anchor_price = values[week.row_index]
                changes.append(values[week.row_index + 1] - anchor_price)
                costs.append(holding_cost(anchor_price, self.holding_cost_rate))
            calibration[series_id] = expected_rise_magnitude(
                changes, costs, floor=MINIMUM_EXPECTED_RISE
            )
        return calibration

    # -------------------------------------------------------------- assembly

    def _build_all_splits(self) -> dict[str, list[Instance]]:
        if self.text_provenance not in TEXT_PROVENANCE_VALUES:
            raise ValueError(
                "text_provenance must be one of "
                f"{sorted(TEXT_PROVENANCE_VALUES)}"
            )
        if int(self.lookback_weeks) < 2:
            raise ValueError("lookback_weeks must be at least 2")
        prices = load_price_series(self.prices_path)
        facts = self._load_facts()
        if not facts:
            raise ValueError(
                "No usable facts were loaded; set report_path or search_path"
            )
        weeks, fact_counts = self._anchor_weeks(prices, facts)
        eligible, week_counts = self._eligible_weeks(prices, weeks)

        blocks: dict[str, list[_AnchorWeek]] = {split: [] for split in VALID_SPLITS}
        cursor = 0
        for split in VALID_SPLITS:
            size = int(self.split_sizes.get(split, 0))
            blocks[split] = eligible[cursor : cursor + size]
            cursor += size
        if not blocks["train"]:
            raise ValueError(
                "The train split is empty; lower split_sizes or widen the anchor range"
            )
        calibration = self._calibrate(prices, blocks["train"])

        output: dict[str, list[Instance]] = {
            split: [
                self._instance(prices, week, split, calibration)
                for week in split_weeks
            ]
            for split, split_weeks in blocks.items()
        }
        self._metadata = {
            **fact_counts,
            **week_counts,
            "selected_instances": sum(len(rows) for rows in output.values()),
            "expected_rise_by_series": {
                series_id: round(value, 6)
                for series_id, value in sorted(calibration.items())
            },
            "calibration_window": {
                "split": "train",
                "first_anchor_date": _date_to_iso(
                    blocks["train"][0].anchor_date if blocks["train"] else None
                ),
                "last_anchor_date": _date_to_iso(
                    blocks["train"][-1].anchor_date if blocks["train"] else None
                ),
            },
            "max_lookahead_days": int(self.max_lookahead_days),
            "text_provenance": self.text_provenance,
        }
        return output

    def _split_semantic(self, split: str) -> str:
        return str(
            self.split_semantics.get(split, DEFAULT_SPLIT_SEMANTICS[split])
        )

    def _sku_covariates(
        self, prices: PriceSeries, series_id: str, row_index: int
    ) -> dict[str, Any]:
        values = prices.prices[series_id]
        lookback = int(self.lookback_weeks)
        window = [values[row_index - offset] for offset in range(lookback)]
        anchor_price = window[0]
        covariates: dict[str, Any] = {
            "sku_id": series_id,
            "price": anchor_price,
            "price_mean": fmean(window),
            "price_std": pstdev(window) if len(window) > 1 else 0.0,
            "holding_cost": holding_cost(anchor_price, self.holding_cost_rate),
            "consumption_units": float(self.consumption_units),
            "spread_vs_national": anchor_price
            - prices.price_at(NATIONAL_SERIES_ID, row_index),
        }
        for offset in range(lookback):
            covariates[f"price_lag_{offset}"] = window[offset]
        for offset in range(1, lookback):
            previous = window[offset]
            covariates[f"return_lag_{offset}"] = (
                (window[offset - 1] - previous) / previous if previous else 0.0
            )
        return covariates

    def _text_documents(self, week: _AnchorWeek) -> list[TextDocument]:
        documents: list[TextDocument] = []
        for fact, latest in week.facts:
            documents.append(
                TextDocument(
                    doc_id=f"{fact.source}-{fact.window_start.isoformat()}-{fact.row_index}",
                    doc_type="market_fact",
                    text=fact.text,
                    metadata={
                        "source": fact.source,
                        "source_file": fact.source_file,
                        "window_start_date": fact.window_start.isoformat(),
                        "window_end_date": fact.window_end.isoformat(),
                        "latest_mentioned_date": _date_to_iso(latest),
                        "anchor_date": week.anchor_date.isoformat(),
                        "text_provenance": self.text_provenance,
                    },
                )
            )
        return documents

    def _instance(
        self,
        prices: PriceSeries,
        week: _AnchorWeek,
        split: str,
        calibration: dict[str, float],
    ) -> Instance:
        row_index = week.row_index
        target_index = row_index + 1
        anchor_iso = week.anchor_date.isoformat()
        context: dict[str, Any] = {
            "task_type": "timemmd_energy_act_wait",
            "anchor_date": anchor_iso,
            "anchor_week_start": prices.dates[row_index].isoformat(),
            "horizon_weeks": 1,
            "label_type": self.label_type,
            "label_observation_date": self.label_observation_date,
            "holding_cost_rate": float(self.holding_cost_rate),
            "num_text_docs": len(week.facts),
            "split_semantic": self._split_semantic(split),
            **calendar_features(week.anchor_date),
        }
        skus: list[dict[str, Any]] = []
        targets: list[dict[str, Any]] = []
        parameters: list[dict[str, Any]] = []
        for series_id in prices.series_ids:
            anchor_price = prices.price_at(series_id, row_index)
            target_price = prices.price_at(series_id, target_index)
            carry = holding_cost(anchor_price, self.holding_cost_rate)
            event = realized_risk_event(
                price_at_anchor=anchor_price,
                price_at_target=target_price,
                holding_cost_per_unit=carry,
            )
            skus.append(self._sku_covariates(prices, series_id, row_index))
            targets.append(
                {
                    "sku_id": series_id,
                    "realized_demand": float(event),
                    "realized_risk_event": int(event),
                    "label_type": self.label_type,
                    "target_start": anchor_iso,
                    "target_end": prices.dates[target_index].isoformat(),
                    "price_at_anchor": anchor_price,
                    "price_at_target": target_price,
                    "price_change": target_price - anchor_price,
                    "holding_cost": carry,
                    "oracle_quantiles": {
                        "q10": float(event),
                        "q50": float(event),
                        "q90": float(event),
                    },
                }
            )
            costs = make_act_wait_costs(
                consumption_units=float(self.consumption_units),
                holding_cost_per_unit=carry,
                expected_rise=calibration[series_id],
                residual_loss_fraction=float(self.residual_loss_fraction),
            )
            parameters.append({"sku_id": series_id, **costs})
        return Instance(
            instance_id=f"timemmd_energy::{prices.dates[row_index].isoformat()}",
            split=split,
            text_docs=self._text_documents(week),
            structured_covariates={"context": context, "skus": skus},
            semantic_targets_optional=None,
            uncertainty_targets={"sku_targets": targets},
            optimization_metadata={
                "optimizer_type": "threshold_act_wait",
                "text_provenance": self.text_provenance,
                "budget_fraction": float(self.storage_budget_fraction),
                "sku_params": parameters,
            },
        )
