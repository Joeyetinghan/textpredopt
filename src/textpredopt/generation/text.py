"""Natural-language rendering for the synthetic market documents."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from textpredopt.benchmark.schemas import TextDocument
from textpredopt.compat import dataclass
from textpredopt.generation.world import LatentState

CATEGORY_DISPLAY_NAMES = {
    "cat_1": "beverages",
    "cat_2": "snacks",
    "cat_3": "household",
    "cat_4": "personal care",
}

ID_SOURCE_TYPES = ("retail_memo", "analyst_note", "planner_summary", "supplier_bulletin")
OOD_SOURCE_TYPES = ("bullet_digest", "transcript_fragment", "vendor_email", "ops_chat")

TIME_REFERENCES = (
    "early-week reads",
    "midweek channel checks",
    "weekend sell-through",
    "recent store commentary",
)
ID_HEDGES = (
    "The read is useful, but it is not perfectly clean across every banner.",
    "Not every store saw the same move, especially away from promoted locations.",
    "The broader signal is intact, even though a few local anecdotes are noisier.",
)
CONTRADICTIONS = (
    "A few operators still described the week as flatter than the main channel read.",
    "Some suburban accounts said the move was less pronounced outside the top stores.",
    "A small set of merchants saw less follow-through after the initial lift.",
)
VOLATILITY_TO_INDEX = {"low": 0, "medium": 1, "high": 2}
INDEX_TO_VOLATILITY = ("low", "medium", "high")


@dataclass(frozen=True, slots=True)
class DocumentPlan:
    source_type: str
    mentioned_categories: tuple[str, ...]
    mention_regime: bool
    mention_trend: bool
    mention_event: bool
    mention_supply: bool
    doc_reliability: float


@dataclass(frozen=True, slots=True)
class DocumentView:
    mentioned_categories: tuple[str, ...]
    demand_regime: int | None
    trend_score: int | None
    volatility_regime: str
    event_type: str | None
    supply_risk: float | None
    category_shifts: dict[str, float]
    footer_sentence: str
    claim_total: int
    corrupted_claims: int
    omitted_claims: int
    contradicted_claims: int


def _category_label(category: str) -> str:
    return CATEGORY_DISPLAY_NAMES[category]


def _join_labels(labels: list[str]) -> str:
    if not labels:
        return ""
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return f"{', '.join(labels[:-1])}, and {labels[-1]}"


def _demand_phrase(score: int) -> str:
    return {
        -2: "sell-through stepped down sharply",
        -1: "traffic softened a bit",
        0: "demand was broadly steady",
        1: "traffic improved modestly",
        2: "traffic accelerated materially",
    }[score]


def _trend_phrase(score: int) -> str:
    return {
        -1: "momentum faded as the week progressed",
        0: "the pattern stayed roughly flat through the week",
        1: "momentum improved into the weekend",
    }[score]


def _volatility_phrase(regime: str) -> str:
    return {
        "low": "store-to-store variation stayed contained",
        "medium": "read-through was uneven across banners",
        "high": "channel dispersion widened and day-to-day moves were noisy",
    }[regime]


def _event_phrase(event_type: str) -> str:
    return {
        "none": "no single external catalyst dominated the week",
        "festival": "festival traffic supported impulse-heavy baskets",
        "weather": "weather disruptions distorted trip timing",
        "competitor_launch": "the recent competitor launch pressured value-seeking trips",
        "supply_disruption": "supplier delays fed into uneven shelf positions",
    }[event_type]


def _supply_phrase(risk: float) -> str:
    if risk >= 0.60:
        return "Replenishment was visibly strained, with several late arrivals still unresolved."
    if risk >= 0.40:
        return "Fill rates were patchy in a few lanes and replenishment was not fully settled."
    if risk >= 0.20:
        return "Lead times were manageable, though a few replenishment windows slipped."
    return "Replenishment was mostly on time and inbound flow looked stable."


def _shift_phrase(category: str, shift: float, rng: np.random.Generator) -> str:
    label = _category_label(category)
    copula = "were" if label.endswith("s") else "was"
    if shift >= 0.35:
        options = (
            f"{label.capitalize()} ran well ahead of baseline.",
            f"{label.capitalize()} outperformed plan by a clear margin.",
        )
    elif shift >= 0.15:
        options = (
            f"{label.capitalize()} tracked ahead of plan.",
            f"{label.capitalize()} {copula} firmer than baseline.",
        )
    elif shift >= 0.03:
        options = (
            f"{label.capitalize()} looked slightly firmer than usual.",
            f"{label.capitalize()} leaned modestly positive versus baseline.",
        )
    elif shift > -0.03:
        options = (
            f"{label.capitalize()} stayed close to baseline.",
            f"{label.capitalize()} {copula} roughly in line with plan.",
        )
    elif shift > -0.15:
        options = (
            f"{label.capitalize()} {copula} a touch softer than plan.",
            f"{label.capitalize()} trailed baseline slightly.",
        )
    elif shift > -0.35:
        options = (
            f"{label.capitalize()} {copula} below plan.",
            f"{label.capitalize()} ran softer than expected.",
        )
    else:
        options = (
            f"{label.capitalize()} lagged badly versus baseline.",
            f"{label.capitalize()} underperformed plan by a clear margin.",
        )
    return str(rng.choice(options))


def _grouped_category_sentence(categories: tuple[str, ...]) -> str:
    labels = [_category_label(category) for category in categories]
    return f"The clearest movement showed up in {_join_labels(labels)}."


def _claim_error_rate(plan: DocumentPlan) -> float:
    return float(np.clip(1.0 - plan.doc_reliability, 0.0, 1.0))


def _record_claim(
    stats: dict[str, int],
    *,
    corrupted: bool,
    omitted: bool = False,
    contradicted: bool = False,
) -> None:
    stats["claim_total"] += 1
    if corrupted:
        stats["corrupted_claims"] += 1
    if omitted:
        stats["omitted_claims"] += 1
    if contradicted:
        stats["contradicted_claims"] += 1


def _claim_changed(original: object, observed: object) -> bool:
    if isinstance(original, float) and isinstance(observed, float):
        return abs(original - observed) > 1e-6
    return original != observed


def _corrupt_regime(value: int, error_rate: float, rng: np.random.Generator) -> int:
    observed = int(value)
    if observed != 0 and rng.random() < 0.60 * error_rate:
        observed = int(np.clip(observed - int(np.sign(observed)), -2, 2))
    if rng.random() < 0.18 * error_rate:
        if observed == 0:
            observed = int(rng.choice(np.array([-1, 1])))
        else:
            observed = int(np.clip(-observed, -2, 2))
    return observed


def _corrupt_trend(value: int, error_rate: float, rng: np.random.Generator) -> int:
    observed = int(value)
    if observed != 0 and rng.random() < 0.55 * error_rate:
        observed = 0
    if rng.random() < 0.15 * error_rate:
        if observed == 0:
            observed = int(rng.choice(np.array([-1, 1])))
        else:
            observed = -observed
    return int(np.clip(observed, -1, 1))


def _corrupt_volatility(value: str, error_rate: float, rng: np.random.Generator) -> str:
    index = VOLATILITY_TO_INDEX[value]
    if index != 1 and rng.random() < 0.60 * error_rate:
        index = 1
    if rng.random() < 0.15 * error_rate:
        choices = [0, 1, 2]
        choices.remove(index)
        index = int(rng.choice(np.asarray(choices)))
    return INDEX_TO_VOLATILITY[index]


def _corrupt_event(value: str, error_rate: float, rng: np.random.Generator) -> str:
    if value == "none":
        if rng.random() < 0.25 * error_rate:
            return str(rng.choice(np.asarray([item for item in ("festival", "weather", "competitor_launch", "supply_disruption")])))
        return value
    if rng.random() < 0.45 * error_rate:
        return str(
            rng.choice(
                np.asarray(
                    ["none", *[item for item in ("festival", "weather", "competitor_launch", "supply_disruption") if item != value]]
                )
            )
        )
    return value


def _corrupt_supply(value: float, error_rate: float, rng: np.random.Generator) -> float:
    if rng.random() >= 0.55 * error_rate:
        return float(value)
    observed = float(np.clip(value + rng.normal(0.0, 0.28 * error_rate), 0.0, 1.0))
    if rng.random() < 0.25 * error_rate:
        observed = float(np.clip(0.65 * observed + 0.35 * rng.uniform(0.05, 0.85), 0.0, 1.0))
    return observed


def _corrupt_category_shift(value: float, error_rate: float, rng: np.random.Generator) -> float:
    if rng.random() >= 0.60 * error_rate:
        return float(value)
    observed = float(value * (1.0 - 0.50 * error_rate) + rng.normal(0.0, 0.12 * error_rate))
    if rng.random() < 0.12 * error_rate and abs(value) > 0.08:
        observed = float(-0.60 * observed)
    return float(np.clip(observed, -0.55, 0.55))


def _observe_optional_claim(
    value: object,
    *,
    error_rate: float,
    rng: np.random.Generator,
    corrupt_fn,
    omit_probability: float,
    contradiction_probability: float,
) -> tuple[object | None, bool, bool, bool]:
    if rng.random() < omit_probability:
        return None, True, True, False
    observed = corrupt_fn(value, error_rate, rng)
    corrupted = _claim_changed(value, observed)
    contradicted = corrupted and (rng.random() < contradiction_probability)
    return observed, corrupted, False, contradicted


def _footer_sentence(stats: dict[str, int], rng: np.random.Generator) -> str:
    if stats["contradicted_claims"] > 0:
        return str(rng.choice(CONTRADICTIONS))
    if stats["corrupted_claims"] > 0:
        return str(rng.choice(ID_HEDGES))
    return ""


def _document_view(plan: DocumentPlan, latent: LatentState, rng: np.random.Generator) -> DocumentView:
    error_rate = _claim_error_rate(plan)
    stats = {
        "claim_total": 0,
        "corrupted_claims": 0,
        "omitted_claims": 0,
        "contradicted_claims": 0,
    }
    demand_regime: int | None = None
    trend_score: int | None = None
    event_type: str | None = None
    supply_risk: float | None = None
    category_shifts: dict[str, float] = {}

    if plan.mention_regime:
        demand_regime, corrupted, omitted, contradicted = _observe_optional_claim(
            latent.demand_regime,
            error_rate=error_rate,
            rng=rng,
            corrupt_fn=_corrupt_regime,
            omit_probability=0.30 * error_rate,
            contradiction_probability=0.45 * error_rate,
        )
        _record_claim(stats, corrupted=corrupted, omitted=omitted, contradicted=contradicted)
    if plan.mention_trend:
        trend_score, corrupted, omitted, contradicted = _observe_optional_claim(
            latent.trend_score,
            error_rate=error_rate,
            rng=rng,
            corrupt_fn=_corrupt_trend,
            omit_probability=0.30 * error_rate,
            contradiction_probability=0.40 * error_rate,
        )
        _record_claim(stats, corrupted=corrupted, omitted=omitted, contradicted=contradicted)

    volatility_regime = _corrupt_volatility(latent.volatility_regime, error_rate, rng)
    _record_claim(
        stats,
        corrupted=_claim_changed(latent.volatility_regime, volatility_regime),
        omitted=False,
        contradicted=False,
    )

    if plan.mention_event:
        event_type, corrupted, omitted, contradicted = _observe_optional_claim(
            latent.event_type,
            error_rate=error_rate,
            rng=rng,
            corrupt_fn=_corrupt_event,
            omit_probability=0.25 * error_rate,
            contradiction_probability=0.30 * error_rate,
        )
        _record_claim(stats, corrupted=corrupted, omitted=omitted, contradicted=contradicted)

    if plan.mention_supply:
        supply_risk, corrupted, omitted, contradicted = _observe_optional_claim(
            latent.supply_risk,
            error_rate=error_rate,
            rng=rng,
            corrupt_fn=_corrupt_supply,
            omit_probability=0.25 * error_rate,
            contradiction_probability=0.25 * error_rate,
        )
        _record_claim(stats, corrupted=corrupted, omitted=omitted, contradicted=contradicted)

    for category in plan.mentioned_categories:
        observed, corrupted, omitted, contradicted = _observe_optional_claim(
            latent.category_shifts[category],
            error_rate=error_rate,
            rng=rng,
            corrupt_fn=_corrupt_category_shift,
            omit_probability=0.22 * error_rate,
            contradiction_probability=0.30 * error_rate,
        )
        _record_claim(stats, corrupted=corrupted, omitted=omitted, contradicted=contradicted)
        if observed is not None:
            category_shifts[category] = float(observed)

    return DocumentView(
        mentioned_categories=plan.mentioned_categories,
        demand_regime=int(demand_regime) if demand_regime is not None else None,
        trend_score=int(trend_score) if trend_score is not None else None,
        volatility_regime=volatility_regime,
        event_type=str(event_type) if event_type is not None else None,
        supply_risk=float(supply_risk) if supply_risk is not None else None,
        category_shifts=category_shifts,
        footer_sentence=_footer_sentence(stats, rng),
        claim_total=stats["claim_total"],
        corrupted_claims=stats["corrupted_claims"],
        omitted_claims=stats["omitted_claims"],
        contradicted_claims=stats["contradicted_claims"],
    )


def _render_retail_memo(
    plan: DocumentPlan,
    view: DocumentView,
    rng: np.random.Generator,
    season_week: int,
    region: str,
) -> str:
    visible_categories = tuple(category for category in plan.mentioned_categories if category in view.category_shifts)
    lines = [f"Regional retail memo, week {season_week} in {region}:"]
    if view.demand_regime is not None and view.trend_score is not None:
        lines.append(f"{_demand_phrase(view.demand_regime)} and {_trend_phrase(view.trend_score)}.")
    elif view.demand_regime is not None:
        lines.append(f"{_demand_phrase(view.demand_regime)}.")
    elif view.trend_score is not None:
        lines.append(f"{_trend_phrase(view.trend_score)}.")
    lines.append(f"{_volatility_phrase(view.volatility_regime)}.")
    if view.event_type is not None:
        lines.append(f"{_event_phrase(view.event_type)}.")
    if visible_categories:
        lines.append(_grouped_category_sentence(visible_categories))
    for category in visible_categories[:2]:
        lines.append(_shift_phrase(category, view.category_shifts[category], rng))
    if view.supply_risk is not None:
        lines.append(_supply_phrase(view.supply_risk))
    if view.footer_sentence:
        lines.append(view.footer_sentence)
    return " ".join(lines)


def _render_analyst_note(
    plan: DocumentPlan,
    view: DocumentView,
    rng: np.random.Generator,
    season_week: int,
    region: str,
) -> str:
    del season_week, region
    visible_categories = tuple(category for category in plan.mentioned_categories if category in view.category_shifts)
    lines = [f"Category analyst note from {rng.choice(TIME_REFERENCES)}:"]
    if view.event_type is not None:
        lines.append(f"{_event_phrase(view.event_type)}.")
    if view.demand_regime is not None:
        lines.append(f"Net read: {_demand_phrase(view.demand_regime)}.")
    for category in visible_categories:
        lines.append(_shift_phrase(category, view.category_shifts[category], rng))
    if view.trend_score is not None:
        lines.append(f"Across channels, {_trend_phrase(view.trend_score)}.")
    if view.footer_sentence:
        lines.append(view.footer_sentence)
    return " ".join(lines)


def _render_planner_summary(
    plan: DocumentPlan,
    view: DocumentView,
    rng: np.random.Generator,
    season_week: int,
    region: str,
) -> str:
    del region
    visible_categories = tuple(category for category in plan.mentioned_categories if category in view.category_shifts)
    lines = [f"Planner summary for week {season_week}:"]
    if view.demand_regime is not None:
        lines.append(f"Working view is that {_demand_phrase(view.demand_regime)}.")
    if view.trend_score is not None:
        lines.append(f"{_trend_phrase(view.trend_score)}.")
    lines.append(f"{_volatility_phrase(view.volatility_regime)}.")
    if view.event_type is not None:
        lines.append(f"{_event_phrase(view.event_type)}.")
    for category in visible_categories:
        lines.append(_shift_phrase(category, view.category_shifts[category], rng))
    if view.supply_risk is not None:
        lines.append(_supply_phrase(view.supply_risk))
    if view.footer_sentence:
        lines.append(view.footer_sentence)
    return " ".join(lines)


def _render_supplier_bulletin(
    plan: DocumentPlan,
    view: DocumentView,
    rng: np.random.Generator,
    season_week: int,
    region: str,
) -> str:
    del season_week, region
    visible_categories = tuple(category for category in plan.mentioned_categories if category in view.category_shifts)
    lines = ["Supplier bulletin:"]
    if view.supply_risk is not None:
        lines.append(_supply_phrase(view.supply_risk))
    if view.event_type in {"supply_disruption", "weather"}:
        lines.append(f"{_event_phrase(view.event_type)}.")
    for category in visible_categories:
        label = _category_label(category)
        if view.category_shifts[category] >= 0.10:
            lines.append(f"Availability remained tight where {label} demand ran ahead of plan.")
        elif view.category_shifts[category] <= -0.10:
            lines.append(f"{label.capitalize()} availability looked more comfortable as sell-through softened.")
        else:
            lines.append(f"{label.capitalize()} replenishment was closer to normal than the more volatile lines.")
    if view.footer_sentence:
        lines.append(view.footer_sentence)
    return " ".join(lines)


def _render_bullet_digest(
    plan: DocumentPlan,
    view: DocumentView,
    rng: np.random.Generator,
    season_week: int,
    region: str,
) -> str:
    del season_week, region
    visible_categories = tuple(category for category in plan.mentioned_categories if category in view.category_shifts)
    lines = ["Channel digest"]
    if view.demand_regime is not None:
        lines.append(f"- {_demand_phrase(view.demand_regime)}; {_volatility_phrase(view.volatility_regime)}.")
    else:
        lines.append(f"- {_volatility_phrase(view.volatility_regime)}.")
    if view.event_type is not None:
        lines.append(f"- {_event_phrase(view.event_type)}.")
    for category in visible_categories:
        lines.append(f"- {_shift_phrase(category, view.category_shifts[category], rng)}")
    if view.supply_risk is not None:
        lines.append(f"- {_supply_phrase(view.supply_risk)}")
    if view.footer_sentence:
        lines.append(f"- {view.footer_sentence}")
    return "\n".join(lines)


def _render_transcript_fragment(
    plan: DocumentPlan,
    view: DocumentView,
    rng: np.random.Generator,
    season_week: int,
    region: str,
) -> str:
    del season_week, region
    visible_categories = tuple(category for category in plan.mentioned_categories if category in view.category_shifts)
    lines = []
    if view.demand_regime is not None and view.trend_score is not None:
        lines.append(f"Merchant: {_demand_phrase(view.demand_regime)}, and {_trend_phrase(view.trend_score)}.")
    elif view.demand_regime is not None:
        lines.append(f"Merchant: {_demand_phrase(view.demand_regime)}.")
    elif view.trend_score is not None:
        lines.append(f"Merchant: {_trend_phrase(view.trend_score)}.")
    if view.event_type is not None:
        lines.append(f"Analyst: {_event_phrase(view.event_type)}.")
    for category in visible_categories:
        lines.append(f"Ops: {_shift_phrase(category, view.category_shifts[category], rng)}")
    if view.supply_risk is not None:
        lines.append(f"Planner: {_supply_phrase(view.supply_risk)}")
    if view.footer_sentence:
        lines.append(f"Merchant: {view.footer_sentence}")
    return " ".join(lines)


def _render_vendor_email(
    plan: DocumentPlan,
    view: DocumentView,
    rng: np.random.Generator,
    season_week: int,
    region: str,
) -> str:
    del season_week, region
    visible_categories = tuple(category for category in plan.mentioned_categories if category in view.category_shifts)
    lines = [
        "Subject: weekly channel pulse",
        "Team,",
        (
            f"{_demand_phrase(view.demand_regime)} and {_volatility_phrase(view.volatility_regime)}."
            if view.demand_regime is not None
            else f"{_volatility_phrase(view.volatility_regime)}."
        ),
    ]
    if view.event_type is not None:
        lines.append(f"{_event_phrase(view.event_type)}.")
    for category in visible_categories:
        lines.append(_shift_phrase(category, view.category_shifts[category], rng))
    if view.supply_risk is not None:
        lines.append(_supply_phrase(view.supply_risk))
    if view.footer_sentence:
        lines.append(view.footer_sentence)
    lines.append("Regards, field planning")
    return "\n".join(lines)


def _render_ops_chat(
    plan: DocumentPlan,
    view: DocumentView,
    rng: np.random.Generator,
    season_week: int,
    region: str,
) -> str:
    del season_week, region
    visible_categories = tuple(category for category in plan.mentioned_categories if category in view.category_shifts)
    lines = [f"ops_lead: {_volatility_phrase(view.volatility_regime)}."]
    if view.demand_regime is not None:
        lines.append(f"merchant: {_demand_phrase(view.demand_regime)}.")
    if view.event_type is not None:
        lines.append(f"planning: {_event_phrase(view.event_type)}.")
    for category in visible_categories:
        lines.append(f"merchant: {_shift_phrase(category, view.category_shifts[category], rng)}")
    if view.supply_risk is not None:
        lines.append(f"ops_lead: {_supply_phrase(view.supply_risk)}")
    if view.footer_sentence:
        lines.append(f"merchant: {view.footer_sentence}")
    return "\n".join(lines)


RENDERERS = {
    "retail_memo": _render_retail_memo,
    "analyst_note": _render_analyst_note,
    "planner_summary": _render_planner_summary,
    "supplier_bulletin": _render_supplier_bulletin,
    "bullet_digest": _render_bullet_digest,
    "transcript_fragment": _render_transcript_fragment,
    "vendor_email": _render_vendor_email,
    "ops_chat": _render_ops_chat,
}


def _document_plan(
    split: str,
    latent: LatentState,
    rng: np.random.Generator,
    categories: tuple[str, ...],
) -> list[DocumentPlan]:
    source_pool = OOD_SOURCE_TYPES if split == "test_ood_style" else ID_SOURCE_TYPES
    num_docs = 2
    if latent.supply_risk >= 0.35 or rng.random() < 0.45:
        num_docs += 1
    sources = list(rng.permutation(source_pool))[:num_docs]
    plans: list[DocumentPlan] = []
    for source_type in sources:
        shuffled_categories = list(rng.permutation(categories))
        num_categories = 1 if source_type == "supplier_bulletin" else min(len(categories), 2 + int(rng.random() < 0.35))
        mentioned_categories = tuple(shuffled_categories[:num_categories])
        mention_regime = source_type not in {"supplier_bulletin"} and (rng.random() < 0.85)
        mention_trend = source_type in {"retail_memo", "planner_summary", "transcript_fragment"} or (rng.random() < 0.45)
        mention_event = source_type != "supplier_bulletin" or latent.event_type in {"supply_disruption", "weather"}
        mention_supply = source_type in {"supplier_bulletin", "planner_summary", "vendor_email", "ops_chat"} or latent.supply_risk >= 0.50
        doc_reliability = float(np.clip(latent.text_reliability + rng.normal(0.0, 0.08), 0.45, 0.99))
        plans.append(
            DocumentPlan(
                source_type=source_type,
                mentioned_categories=mentioned_categories,
                mention_regime=mention_regime,
                mention_trend=mention_trend,
                mention_event=mention_event,
                mention_supply=mention_supply,
                doc_reliability=doc_reliability,
            )
        )
    return plans


def render_market_documents(
    instance_id: str,
    split: str,
    latent: LatentState,
    rng: np.random.Generator,
    categories: Iterable[str],
    season_week: int,
    region: str,
) -> list[TextDocument]:
    unique_categories = tuple(dict.fromkeys(categories))
    documents: list[TextDocument] = []
    for doc_index, plan in enumerate(_document_plan(split, latent, rng, unique_categories)):
        renderer = RENDERERS[plan.source_type]
        view = _document_view(plan, latent, rng)
        text = renderer(
            plan,
            view,
            rng,
            season_week=season_week,
            region=region,
        )
        documents.append(
            TextDocument(
                doc_id=f"{instance_id}-doc-{doc_index}",
                text=text.strip(),
                doc_type=plan.source_type,
                metadata={
                    "split": split,
                    "style_key": latent.style_key,
                    "source_type": plan.source_type,
                    "source_reliability": round(plan.doc_reliability, 3),
                    "instance_reliability": round(latent.text_reliability, 3),
                    "mentioned_categories": list(plan.mentioned_categories),
                    "claim_total": view.claim_total,
                    "corrupted_claims": view.corrupted_claims,
                    "omitted_claims": view.omitted_claims,
                    "contradicted_claims": view.contradicted_claims,
                    "claim_error_rate": round(
                        float(view.corrupted_claims) / float(view.claim_total) if view.claim_total else 0.0,
                        3,
                    ),
                },
            )
        )
    return documents


def render_market_brief(
    instance_id: str,
    split: str,
    latent: LatentState,
    rng: np.random.Generator,
    categories: Iterable[str],
    season_week: int = 0,
    region: str = "metro",
) -> TextDocument:
    """Compatibility wrapper for older single-document call sites."""

    return render_market_documents(
        instance_id=instance_id,
        split=split,
        latent=latent,
        rng=rng,
        categories=categories,
        season_week=season_week,
        region=region,
    )[0]
