"""Parsing and panel construction for the Amazon Reviews 2023 cells.

The upstream corpus is two gzipped JSON-lines files per category: one review
per line, and one item-metadata record per line. Nothing here reads a network
or a snapshot-dated field into a model input; the provider in
``src/textpredopt/adapters/amazon_reviews.py`` composes these helpers into instances.

Two ideas carry most of the weight:

*Quarters.* One instance is one ``(item, target quarter)`` pair, and its anchor
is the first instant of that quarter. A quarter is addressed by an integer
index ``year * 4 + (month - 1) // 3`` so that arithmetic on adjacent quarters is
ordinary integer arithmetic, and printed as ``2019Q3``.

*Two passes.* The first pass counts verified-purchase reviews per
``(item, quarter)`` for the whole corpus, which is what eligibility and the
demand label need. Only after the seed-dependent sample is drawn does the second
pass collect review text and rating aggregates, and it collects them only for
the sampled instances. That keeps peak memory to the count panel plus the text
of at most a few thousand instances.

*Groups.* The multinomial-logit assortment cell does not decide one item at a
time. :func:`mnl_assortment_groups` collects the eligible candidates of one
product family in one target quarter into a coupled offer set, and
:func:`mnl_cardinality` says how many of them may be offered. Both are settled
before any label is read.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import random
from collections.abc import Callable, Iterator, Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from textpredopt.compat import dataclass, field

#: Number of quarters in a year, spelled out where the index arithmetic uses it.
QUARTERS_PER_YEAR = 4


def quarter_index(year: int, quarter: int) -> int:
    """Return the integer index of calendar ``quarter`` (1-4) in ``year``."""

    if not 1 <= int(quarter) <= QUARTERS_PER_YEAR:
        raise ValueError(f"quarter must be in 1..4, got {quarter!r}")
    return int(year) * QUARTERS_PER_YEAR + int(quarter) - 1


def quarter_label(index: int) -> str:
    """Return the ``2019Q3`` form of a quarter index."""

    year, offset = divmod(int(index), QUARTERS_PER_YEAR)
    return f"{year}Q{offset + 1}"


def parse_quarter_label(label: str) -> int:
    """Return the quarter index named by a ``2019Q3`` label."""

    text = str(label).strip().upper()
    if "Q" not in text:
        raise ValueError(f"Quarter label must look like 2019Q3, got {label!r}")
    year_text, quarter_text = text.split("Q", 1)
    return quarter_index(int(year_text), int(quarter_text))


def quarter_range(first: str, last: str) -> list[int]:
    """Return every quarter index from ``first`` to ``last`` inclusive."""

    start = parse_quarter_label(first)
    end = parse_quarter_label(last)
    if end < start:
        raise ValueError(f"Quarter window is reversed: {first}..{last}")
    return list(range(start, end + 1))


def quarter_start(index: int) -> date:
    """Return the first calendar day of a quarter index."""

    year, offset = divmod(int(index), QUARTERS_PER_YEAR)
    return date(year, offset * 3 + 1, 1)


def quarter_of_timestamp(milliseconds: int) -> int:
    """Return the quarter index a review timestamp falls in.

    Upstream records the interaction time as milliseconds since the Unix epoch
    and does not record a timezone. It is read as UTC, which is stated in the
    datasheet: a review within hours of a quarter boundary could be assigned to
    the neighbouring quarter under a different reading, and no field in the
    corpus resolves that.
    """

    moment = datetime.fromtimestamp(int(milliseconds) / 1000.0, tz=timezone.utc)
    return quarter_index(moment.year, (moment.month - 1) // 3 + 1)


def parse_date(value: str | None) -> date | None:
    """Return an ISO date, or ``None`` when the value is absent."""

    return None if value is None else date.fromisoformat(str(value))


def open_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield every JSON object in a ``.jsonl`` or ``.jsonl.gz`` file.

    Both suffixes are supported so that the committed test fixtures can stay
    plain text while the staged corpus stays gzipped.
    """

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Amazon Reviews file not found: {file_path}")
    opener = gzip.open if file_path.suffix == ".gz" else open
    with opener(file_path, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                yield payload


@dataclass(slots=True)
class ReviewRow:
    """One verified-purchase review, reduced to the fields this cell reads."""

    item_id: str
    timestamp_ms: int
    quarter: int
    rating: float
    helpful_vote: int
    title: str
    text: str


def read_review(payload: dict[str, Any]) -> ReviewRow | None:
    """Return the reduced review row, or ``None`` when the record is unusable.

    Unverified reviews are dropped here rather than downstream: the declared
    demand proxy counts verified-purchase reviews only, so an unverified review
    is neither a unit of demand nor evidence a manager would weight the same
    way.
    """

    if not payload.get("verified_purchase"):
        return None
    item_id = payload.get("parent_asin")
    timestamp = payload.get("timestamp")
    if not isinstance(item_id, str) or not item_id:
        return None
    if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool):
        return None
    rating = payload.get("rating")
    return ReviewRow(
        item_id=item_id,
        timestamp_ms=int(timestamp),
        quarter=quarter_of_timestamp(int(timestamp)),
        rating=float(rating) if isinstance(rating, (int, float)) else 0.0,
        helpful_vote=(
            int(payload["helpful_vote"])
            if isinstance(payload.get("helpful_vote"), (int, float))
            else 0
        ),
        title=str(payload.get("title") or "").strip(),
        text=str(payload.get("text") or "").strip(),
    )


@dataclass(slots=True)
class ItemMetadata:
    """The item-metadata fields this cell reads, and what each is used for.

    ``categories`` selects the held-out style sub-category and ``price`` scales
    the objective. Neither becomes a model input: both come from the 2023
    metadata crawl, so neither is observable at a 2016-2020 anchor.
    """

    item_id: str
    price: float | None
    categories: tuple[str, ...]


def read_metadata(payload: dict[str, Any]) -> ItemMetadata | None:
    """Return the reduced metadata row, or ``None`` without a parent id."""

    item_id = payload.get("parent_asin")
    if not isinstance(item_id, str) or not item_id:
        return None
    raw_price = payload.get("price")
    price: float | None
    try:
        price = float(raw_price)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        price = None
    if price is not None and (not math.isfinite(price) or price <= 0.0):
        price = None
    raw_categories = payload.get("categories")
    categories = (
        tuple(str(value) for value in raw_categories)
        if isinstance(raw_categories, list)
        else ()
    )
    return ItemMetadata(item_id=item_id, price=price, categories=categories)


def subcategory_key(categories: Sequence[str], depth: int = 2) -> str:
    """Return the ``A > B`` family key an item belongs to, or an empty string."""

    trimmed = [str(value) for value in categories[:depth] if str(value)]
    return " > ".join(trimmed)


@dataclass(slots=True)
class CountPanel:
    """Verified-review counts per ``(item, quarter)`` for the whole corpus.

    ``verified`` is the demand proxy. ``with_text`` counts the subset carrying
    non-empty review text, and eligibility uses it: an instance whose prior
    quarter has no readable review would have no text document at all, and the
    benchmark's instance schema forbids that.
    """

    verified: dict[str, dict[int, int]] = field(default_factory=dict)
    with_text: dict[str, dict[int, int]] = field(default_factory=dict)
    first_quarter: dict[str, int] = field(default_factory=dict)
    reviews_read: int = 0
    reviews_verified: int = 0

    def add(self, row: ReviewRow) -> None:
        """Fold one verified review into the panel."""

        self.reviews_verified += 1
        counts = self.verified.setdefault(row.item_id, {})
        counts[row.quarter] = counts.get(row.quarter, 0) + 1
        if row.text:
            texts = self.with_text.setdefault(row.item_id, {})
            texts[row.quarter] = texts.get(row.quarter, 0) + 1
        previous = self.first_quarter.get(row.item_id)
        if previous is None or row.quarter < previous:
            self.first_quarter[row.item_id] = row.quarter

    def demand(self, item_id: str, quarter: int) -> int:
        """Return the verified-review count for one item-quarter cell."""

        return self.verified.get(item_id, {}).get(int(quarter), 0)

    def text_bearing(self, item_id: str, quarter: int) -> int:
        """Return how many of those reviews carry non-empty text."""

        return self.with_text.get(item_id, {}).get(int(quarter), 0)


def build_count_panel(reviews_path: str | Path) -> CountPanel:
    """Read the review file once and return the verified-count panel."""

    panel = CountPanel()
    for payload in open_jsonl(reviews_path):
        panel.reviews_read += 1
        row = read_review(payload)
        if row is not None:
            panel.add(row)
    return panel


def read_metadata_index(meta_path: str | Path) -> dict[str, ItemMetadata]:
    """Read the metadata file once, keyed by parent ASIN."""

    index: dict[str, ItemMetadata] = {}
    for payload in open_jsonl(meta_path):
        row = read_metadata(payload)
        if row is not None:
            index[row.item_id] = row
    return index


@dataclass(frozen=True, slots=True)
class Candidate:
    """One eligible ``(item, target quarter)`` pair and its realized demand."""

    item_id: str
    quarter: int
    demand_units: int


def eligible_candidates(
    panel: CountPanel,
    *,
    quarters: Sequence[int],
    lookback_quarters: int,
    min_prior_reviews: int,
    item_filter: Callable[[str], bool] | None = None,
) -> list[Candidate]:
    """Return every eligible instance in ``quarters``, sorted deterministically.

    An item-quarter is eligible when the item carries at least
    ``min_prior_reviews`` text-bearing verified reviews in the immediately prior
    quarter, and when its first verified review is at least
    ``lookback_quarters`` quarters before the target, so that the lagged demand
    covariates describe a listing that already existed.
    """

    lookback = int(lookback_quarters)
    minimum = int(min_prior_reviews)
    output: list[Candidate] = []
    for quarter in quarters:
        target = int(quarter)
        for item_id, first in panel.first_quarter.items():
            if first > target - lookback:
                continue
            if panel.text_bearing(item_id, target - 1) < minimum:
                continue
            if item_filter is not None and not item_filter(item_id):
                continue
            output.append(
                Candidate(
                    item_id=item_id,
                    quarter=target,
                    demand_units=panel.demand(item_id, target),
                )
            )
    output.sort(key=lambda candidate: (candidate.quarter, candidate.item_id))
    return output


def derived_seed(seed: int, label: str) -> int:
    """Return a stable 63-bit seed for one ``(run seed, split)`` pair.

    Derived by hashing rather than by ``seed + offset`` so that two splits, or
    two adjacent run seeds, never share a sampling stream. Independent streams keep replications distinct.
    """

    digest = hashlib.sha256(f"{int(seed)}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def stratified_sample(
    candidates: Sequence[Candidate], *, size: int, seed: int, label: str
) -> list[Candidate]:
    """Sample ``size`` candidates, preserving the pool's nonzero-demand share.

    The pool is split into zero-demand and nonzero-demand strata and each is
    sampled in proportion, so a seed changes which instances appear without
    changing how often the decision faces a quarter of no sales. Sampling is
    without replacement and the result is re-sorted, so instance order does not
    leak the draw order.
    """

    requested = int(size)
    if requested <= 0:
        return []
    if requested > len(candidates):
        raise ValueError(
            f"Split {label!r} needs {requested} instances but only "
            f"{len(candidates)} candidates are eligible"
        )
    positives = [item for item in candidates if item.demand_units > 0]
    zeros = [item for item in candidates if item.demand_units == 0]
    positive_target = int(round(requested * len(positives) / len(candidates)))
    positive_target = max(0, min(len(positives), positive_target))
    zero_target = requested - positive_target
    if zero_target > len(zeros):
        zero_target = len(zeros)
        positive_target = requested - zero_target
    rng = random.Random(derived_seed(seed, label))
    selected = rng.sample(positives, positive_target) + rng.sample(zeros, zero_target)
    selected.sort(key=lambda candidate: (candidate.quarter, candidate.item_id))
    return selected


def winsorized_price(
    price: float | None, *, fallback: float, minimum: float, maximum: float
) -> tuple[float, bool, bool]:
    """Return a usable unit price with its fallback and winsorization flags.

    Roughly half of the metadata rows carry no price at all, and the listed
    prices run from a few dollars to several thousand. Both are handled by
    declaration rather than silently: the caller records how often each branch
    fired in the build manifest.

    The result is rounded to whole cents. Every listed price in the staged
    category already is, so this changes no staged value, but the knapsack
    structure converts its shelf costs to exact integers at a precision of
    1/1000 and rejects a cost it cannot represent; a currency rounded to cents
    can always be represented.
    """

    imputed = price is None
    value = float(fallback if price is None else price)
    clipped = value < float(minimum) or value > float(maximum)
    value = max(float(minimum), min(float(maximum), value))
    return round(value, 2), imputed, clipped


def clip_review_text(title: str, text: str, *, max_chars: int) -> str:
    """Return one review rendered as ``title`` then body, clipped to length."""

    parts = [part for part in (title.strip(), text.strip()) if part]
    joined = "\n".join(parts)
    if max_chars > 0 and len(joined) > max_chars:
        joined = joined[:max_chars].rstrip()
    return joined


def select_review_window(
    reviews: Sequence[ReviewRow],
    *,
    max_reviews: int,
    max_review_chars: int,
    max_total_chars: int,
) -> tuple[list[ReviewRow], list[str], bool]:
    """Return the capped prior-quarter reviews, their texts, and a cap flag.

    When a quarter carries more reviews than the cap allows, the most recent
    ones are kept: that is what a manager reading the listing at the anchor sees
    first, and it is deterministic. The total-character cap then trims from the
    oldest kept review forward, so the newest review is never the one dropped.
    """

    ordered = sorted(
        [row for row in reviews if row.text or row.title],
        key=lambda row: (row.timestamp_ms, row.item_id),
    )
    capped = len(ordered) > int(max_reviews)
    kept = ordered[-int(max_reviews) :] if max_reviews > 0 else []
    texts = [
        clip_review_text(row.title, row.text, max_chars=int(max_review_chars))
        for row in kept
    ]
    if max_total_chars > 0:
        total = sum(len(text) for text in texts)
        while len(kept) > 1 and total > int(max_total_chars):
            total -= len(texts[0])
            kept = kept[1:]
            texts = texts[1:]
            capped = True
        if texts and len(texts[0]) > int(max_total_chars):
            texts[0] = texts[0][: int(max_total_chars)].rstrip()
            capped = True
    return kept, texts, capped


def rating_features(reviews: Sequence[ReviewRow]) -> dict[str, float]:
    """Return the rating aggregates one quarter of reviews supports."""

    if not reviews:
        return {
            "mean_rating": 0.0,
            "share_five_star": 0.0,
            "share_low_star": 0.0,
            "mean_helpful_votes": 0.0,
        }
    count = float(len(reviews))
    return {
        "mean_rating": sum(row.rating for row in reviews) / count,
        "share_five_star": sum(1.0 for row in reviews if row.rating >= 4.5) / count,
        "share_low_star": sum(1.0 for row in reviews if row.rating <= 2.0) / count,
        "mean_helpful_votes": sum(row.helpful_vote for row in reviews) / count,
    }


def newsvendor_costs(
    *,
    unit_price: float,
    margin_rate: float,
    salvage_rate: float,
    demand_scale: float,
) -> dict[str, float]:
    """Return the per-instance newsvendor prices, per unit of scaled demand.

    The decision variable is measured in units of ``demand_scale`` sales, so
    every price is the per-sale price multiplied by that scale and the resulting
    objective is in dollars. ``margin_rate`` is the declared gross margin and
    ``salvage_rate`` the declared fraction of retail recovered on unsold stock;
    both are stated constants, not measurements, and the datasheet says so.
    """

    scale = float(demand_scale)
    price = float(unit_price)
    return {
        "sell_price": price * scale,
        "unit_cost": price * (1.0 - float(margin_rate)) * scale,
        "salvage_value": price * float(salvage_rate) * scale,
    }


def assortment_costs(
    *,
    unit_price: float,
    margin_rate: float,
    shelf_cost_rate: float,
    demand_scale: float,
) -> dict[str, float]:
    """Return the per-instance assortment-knapsack parameters.

    The shared knapsack structure names its fields for the vulnerability cell it
    was written for. Here ``patch_cost`` is the quarterly shelf cost of carrying
    one item, ``loss_if_exploited`` is the gross margin earned at full scale
    demand, ``wait_cost`` is zero because not carrying an item costs nothing,
    and ``residual_loss_if_patched`` is zero because a carried item earns its
    margin in full. The structure's realized objective then reads
    ``demand_share * margin_at_scale - shelf_cost`` for every carried item,
    which is the assortment payoff this cell intends.
    """

    price = float(unit_price)
    return {
        "patch_cost": price * float(shelf_cost_rate),
        "wait_cost": 0.0,
        "loss_if_exploited": price * float(margin_rate) * float(demand_scale),
        "residual_loss_if_patched": 0.0,
    }


# ------------------------------------------------------------ MNL assortment


@dataclass(frozen=True, slots=True)
class MnlAssortmentGroup:
    """One coupled assortment decision: a product family in a target quarter.

    ``candidates`` is the offer set the decision chooses from, in ascending
    item order, and ``cardinality`` is how many of them may be offered. Both are
    fixed before any label is read: membership and the cap depend only on
    pre-anchor review counts and on the declared rule.
    """

    group_key: str
    quarter: int
    candidates: tuple[Candidate, ...]
    cardinality: int
    eligible_before_cap: int

    @property
    def size(self) -> int:
        """Return how many candidates the decision chooses from."""

        return len(self.candidates)


def mnl_cardinality(group_size: int, *, fraction: float, floor: int) -> int:
    """Return how many products one group of ``group_size`` may offer.

    The rule is a declared fraction of the offer set with a declared floor,
    ``K = max(floor, ceil(fraction * n))``, capped at ``n``. It is stated as a
    fraction rather than a constant because a shelf's capacity scales with the
    family it serves, and it is declared in the dataset config rather than
    chosen per group, so no group's cap depends on what happened in its quarter.
    """

    size = int(group_size)
    if size < 1:
        raise ValueError(f"An assortment group needs at least one candidate, got {size}")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"cardinality_fraction must be in (0, 1], got {fraction!r}")
    if int(floor) < 1:
        raise ValueError(f"cardinality_floor must be at least 1, got {floor!r}")
    return min(size, max(int(floor), math.ceil(float(fraction) * size)))


def mnl_revenue(*, unit_price: float) -> float:
    """Return the listed revenue one sale of this product earns.

    `docs/INSTANCE_CONTRACT.md` makes the structure apply `margin_rate`, so the
    instance carries the listed price here and the margin separately. Applying
    the margin in both places would take it twice and understate every reported
    revenue and regret by that factor, without changing which assortment is
    chosen, because scaling every product's coefficient by one constant leaves
    the arg-max assortment unchanged.
    """

    return round(float(unit_price), 6)


def mnl_assortment_groups(
    panel: CountPanel,
    *,
    quarters: Sequence[int],
    lookback_quarters: int,
    min_prior_reviews: int,
    group_key: Callable[[str], str],
    min_group_size: int,
    max_group_size: int,
    cardinality_fraction: float,
    cardinality_floor: int,
    item_filter: Callable[[str], bool] | None = None,
) -> tuple[list[MnlAssortmentGroup], dict[str, Any]]:
    """Return the coupled assortment groups in ``quarters``, with their counts.

    A group is one product family in one target quarter. Its members are the
    eligible candidates of that family -- the same eligibility
    :func:`eligible_candidates` applies -- and a family with fewer than
    ``min_group_size`` of them is dropped rather than solved, because choosing
    a few products out of four or five leaves almost nothing to choose. A family
    with more than ``max_group_size`` keeps the most reviewed ones in the
    quarter before the anchor, ties broken by item id: the cap needs some rule
    to resolve it, and the pre-anchor review count is observable at the anchor
    while the label is not.

    The returned counts are what the build manifest records, including how many
    groups each rule dropped, so a change in the construction is visible without
    re-reading the instances.
    """

    minimum_size = int(min_group_size)
    maximum_size = int(max_group_size)
    if minimum_size < 1 or maximum_size < minimum_size:
        raise ValueError(
            "Require 1 <= min_group_size <= max_group_size, got "
            f"{min_group_size!r} and {max_group_size!r}"
        )
    lookback = int(lookback_quarters)
    minimum_prior = int(min_prior_reviews)
    groups: list[MnlAssortmentGroup] = []
    counts = {
        "groups_considered": 0,
        "groups_kept": 0,
        "groups_dropped_below_min_size": 0,
        "groups_truncated_to_max_size": 0,
        "candidates_eligible": 0,
        "candidates_dropped_with_small_group": 0,
        "candidates_dropped_by_cap": 0,
        "candidates_kept": 0,
        "items_without_group_key": 0,
    }
    for quarter in quarters:
        target = int(quarter)
        by_family: dict[str, list[tuple[int, str]]] = {}
        for item_id, first in panel.first_quarter.items():
            if first > target - lookback:
                continue
            if panel.text_bearing(item_id, target - 1) < minimum_prior:
                continue
            if item_filter is not None and not item_filter(item_id):
                continue
            counts["candidates_eligible"] += 1
            family = str(group_key(item_id))
            if not family:
                counts["items_without_group_key"] += 1
                continue
            by_family.setdefault(family, []).append(
                (panel.demand(item_id, target - 1), item_id)
            )
        for family in sorted(by_family):
            members = by_family[family]
            counts["groups_considered"] += 1
            if len(members) < minimum_size:
                counts["groups_dropped_below_min_size"] += 1
                counts["candidates_dropped_with_small_group"] += len(members)
                continue
            members.sort(key=lambda row: (-row[0], row[1]))
            if len(members) > maximum_size:
                counts["groups_truncated_to_max_size"] += 1
                counts["candidates_dropped_by_cap"] += len(members) - maximum_size
            kept = sorted(item_id for _, item_id in members[:maximum_size])
            counts["groups_kept"] += 1
            counts["candidates_kept"] += len(kept)
            groups.append(
                MnlAssortmentGroup(
                    group_key=family,
                    quarter=target,
                    candidates=tuple(
                        Candidate(
                            item_id=item_id,
                            quarter=target,
                            demand_units=panel.demand(item_id, target),
                        )
                        for item_id in kept
                    ),
                    cardinality=mnl_cardinality(
                        len(kept),
                        fraction=cardinality_fraction,
                        floor=cardinality_floor,
                    ),
                    eligible_before_cap=len(members),
                )
            )
    sizes = sorted(group.size for group in groups)
    cardinalities = sorted(group.cardinality for group in groups)
    counts.update(
        {
            "quarters": [quarter_label(int(quarter)) for quarter in quarters],
            "group_size_min": sizes[0] if sizes else None,
            "group_size_median": _median_int(sizes),
            "group_size_max": sizes[-1] if sizes else None,
            "cardinality_min": cardinalities[0] if cardinalities else None,
            "cardinality_median": _median_int(cardinalities),
            "cardinality_max": cardinalities[-1] if cardinalities else None,
            "cardinality_fraction": float(cardinality_fraction),
            "cardinality_floor": int(cardinality_floor),
            "min_group_size": minimum_size,
            "max_group_size": maximum_size,
        }
    )
    return groups, counts


def _median_int(values: Sequence[int]) -> int | None:
    """Return the lower median of a sorted sequence, or ``None`` when empty."""

    if not values:
        return None
    return int(values[(len(values) - 1) // 2])
