"""Role-typed, paraphrastic text rendering for DemandShift v2."""

from __future__ import annotations

import re
from typing import Any, Iterable

import numpy as np

from textpredopt.benchmark.schemas import TextDocument
from textpredopt.compat import dataclass
from textpredopt.generation.text import (
    _claim_changed,
    _corrupt_category_shift,
    _corrupt_event,
    _corrupt_regime,
    _corrupt_supply,
    _corrupt_trend,
    _corrupt_volatility,
)
from textpredopt.generation.world import LatentState

_TOKEN_PATTERN = re.compile(r"[a-z]+")

ID_CATEGORY_NAMES = {
    "cat_1": "drinks aisle",
    "cat_2": "snack shelf",
    "cat_3": "home-goods section",
    "cat_4": "care range",
}
OOD_CATEGORY_NAMES = {
    "cat_1": "refreshment bay",
    "cat_2": "nibbles rack",
    "cat_3": "domestic assortment",
    "cat_4": "grooming line",
}

ID_DEMAND = {
    -2: (
        "Receipts landed at the bottom of the recent corridor.",
        "The cautious plan still proved far too ambitious.",
        "Few periods this quarter have cleared a lower tally.",
        "The counter finished roughly two bands under neutral.",
        "Even allowing for noise, the week's take was distinctly poor.",
    ),
    -1: (
        "It was not the strongest week we've had.",
        "The counter gave back a little ground.",
        "Receipts missed the middle of their usual corridor by a narrow amount.",
        "The read leaned down without turning into a rout.",
        "A mildly disappointing take replaced the earlier neutral expectation.",
    ),
    0: (
        "The counter ended near the middle of its recent corridor.",
        "Receipts offered little reason to revise the neutral case.",
        "Neither side of the baseline argument won the week.",
        "The take stayed within about one point of its ordinary band.",
        "After rounding, the result looked essentially unchanged.",
    ),
    1: (
        "The counter edged into the upper half of its corridor.",
        "Receipts supplied a modest upside surprise.",
        "The week was better, though hardly the strongest on record.",
        "The take cleared neutral by roughly one band.",
        "A gentle improvement survived the noisier channel checks.",
    ),
    2: (
        "The counter reached the top of the recent corridor.",
        "Even the ambitious plan turned out to be conservative.",
        "Few periods this quarter have produced a larger tally.",
        "The take finished about two bands over neutral.",
        "After allowing for noise, the week's result remained exceptional.",
    ),
}

OOD_DEMAND = {
    -2: (
        "Bookings occupied the cellar of the customary envelope.",
        "A defensive forecast nevertheless overshot reality decisively.",
        "Scarcely any recent interval posted a thinner haul.",
        "The ledger closed two rungs beneath equilibrium.",
        "Seasonal caveats could not disguise an acute shortfall.",
    ),
    -1: (
        "This was some distance from a banner interval.",
        "The ledger surrendered a modest notch.",
        "Bookings undershot the envelope's midpoint by a slim margin.",
        "The balance tilted south but avoided collapse.",
        "A small letdown displaced the prior balanced forecast.",
    ),
    0: (
        "The ledger settled around the envelope's centre.",
        "Bookings furnished scant cause to alter the balanced case.",
        "Neither camp prevailed in the benchmark debate.",
        "The haul dwelt amid a hairbreadth of customary bounds.",
        "On balance, the outcome was effectively motionless.",
    ),
    1: (
        "The ledger crept into the envelope's loftier half.",
        "Bookings delivered a restrained favourable surprise.",
        "The interval improved, although it set no records.",
        "The haul rose a single rung above equilibrium.",
        "A measured advance endured the patchier field checks.",
    ),
    2: (
        "The ledger touched the ceiling of the customary envelope.",
        "An aggressive forecast nevertheless understated reality decisively.",
        "Scarcely any recent interval posted a richer haul.",
        "The balance closed two rungs above equilibrium.",
        "Seasonal caveats could not disguise an extraordinary surplus.",
    ),
}

ID_TREND = {
    -1: (
        "Later readings lost altitude.",
        "The closing checks were weaker than the opening ones.",
        "Each successive look shaved a little from the early mark.",
        "What began acceptably did not last through the final sessions.",
        "The path pointed downward by the close.",
    ),
    0: (
        "Later readings remained level with the opening ones.",
        "Successive checks traced a nearly horizontal path.",
        "The first and final sessions were separated by very little.",
        "There was no durable direction inside the period.",
        "The closing mark resembled the early mark.",
    ),
    1: (
        "Later readings gained altitude.",
        "The closing checks were stronger than the opening ones.",
        "Each successive look added a little to the early mark.",
        "A quiet start gathered force through the final sessions.",
        "The path pointed upward by the close.",
    ),
}

OOD_TREND = {
    -1: (
        "Terminal observations shed elevation.",
        "The last soundings trailed their initial counterparts.",
        "Every fresh pulse trimmed the starting marker.",
        "An adequate launch unravelled before the concluding window.",
        "The trajectory faced downhill at expiry.",
    ),
    0: (
        "Terminal observations matched their initial counterparts.",
        "Fresh soundings drew an almost planar trajectory.",
        "The launch and concluding windows stood scarcely apart.",
        "No persistent bearing emerged within the interval.",
        "The expiry marker mirrored its starting position.",
    ),
    1: (
        "Terminal observations acquired elevation.",
        "The last soundings exceeded their initial counterparts.",
        "Every fresh pulse augmented the starting marker.",
        "A muted launch accumulated impetus before the concluding window.",
        "The trajectory faced uphill at expiry.",
    ),
}

ID_VOLATILITY = {
    "low": (
        "Most readings fit inside a narrow ribbon.",
        "The outer marks sat only a short distance apart.",
        "Variation rarely escaped a compact interval.",
        "A single estimate represented the channels reasonably well.",
        "The range covered roughly one to three points.",
    ),
    "medium": (
        "Readings occupied a noticeable but manageable ribbon.",
        "The outer marks were separated without becoming extreme.",
        "Variation moved beyond compact territory in several checks.",
        "A single estimate hid some meaningful channel differences.",
        "The range covered roughly four to eight points.",
    ),
    "high": (
        "Readings spilled across a very broad ribbon.",
        "The outer marks sat an exceptional distance apart.",
        "Variation repeatedly escaped the normal interval.",
        "A single estimate badly obscured the channel differences.",
        "The range stretched from about nine to fifteen points.",
    ),
}

OOD_VOLATILITY = {
    "low": (
        "Nearly every sounding nestled within a slim sleeve.",
        "The boundary observations stood close together.",
        "Scatter seldom breached a confined span.",
        "One projection summarized the outlets adequately.",
        "The amplitude measured only a couple of ticks.",
    ),
    "medium": (
        "Soundings filled a visible yet tolerable sleeve.",
        "The boundary observations diverged without reaching extremes.",
        "Scatter crossed confined territory during several probes.",
        "One projection concealed material outlet differences.",
        "The amplitude measured a mid-single-digit handful of ticks.",
    ),
    "high": (
        "Soundings overflowed an unusually expansive sleeve.",
        "The boundary observations stood dramatically apart.",
        "Scatter repeatedly breached the customary span.",
        "One projection grossly concealed the outlet differences.",
        "The amplitude reached a low-teens cluster of ticks.",
    ),
}

ID_EVENT = {
    "none": (
        "No outside story earned the lead attribution.",
        "The calendar supplied no convincing explanation.",
        "Ordinary trading conditions were the simplest account.",
        "Investigators found no dominant external trigger.",
        "The move lacked a clear catalyst.",
    ),
    "festival": (
        "Celebration-related visits altered the basket mix.",
        "A local observance pulled extra shoppers toward impulse items.",
        "Holiday gatherings left a visible signature in receipts.",
        "Festive occasions supplied the most plausible catalyst.",
        "Calendar celebrations helped explain the unusual take.",
    ),
    "weather": (
        "Storm conditions rearranged when customers made trips.",
        "Temperature swings changed the timing of visits.",
        "Poor skies, rather than preference, distorted the daily pattern.",
        "A weather front supplied the most plausible catalyst.",
        "Travel conditions helped explain the unusual take.",
    ),
    "competitor_launch": (
        "A rival's new offer redirected comparison shoppers.",
        "The neighbouring launch changed how value seekers browsed.",
        "Fresh competition left a visible signature in receipts.",
        "A competing introduction supplied the most plausible catalyst.",
        "Another banner's debut helped explain the unusual take.",
    ),
    "supply_disruption": (
        "Late inbound loads altered what customers could find.",
        "Missing deliveries changed the timing of purchases.",
        "Shelf gaps, rather than preference, distorted the daily pattern.",
        "An inbound interruption supplied the most plausible catalyst.",
        "Delivery trouble helped explain the unusual take.",
    ),
}

OOD_EVENT = {
    "none": (
        "No exogenous narrative merited primary attribution.",
        "The almanac offered no credible account.",
        "Routine commerce remained the parsimonious diagnosis.",
        "Reviewers uncovered no commanding outside impetus.",
        "The displacement had no identifiable spur.",
    ),
    "festival": (
        "Ceremonial footfall reshaped purchase composition.",
        "A civic feast drew incremental patrons toward treats.",
        "Commemorative gatherings imprinted the bookings.",
        "Public revelry furnished the likeliest impetus.",
        "Community rites accounted for the anomalous haul.",
    ),
    "weather": (
        "Gales rescheduled household journeys.",
        "Thermal oscillations shifted visit cadence.",
        "Inclement skies, not taste, warped the intraday profile.",
        "An atmospheric system furnished the likeliest impetus.",
        "Transit hazards accounted for the anomalous haul.",
    ),
    "competitor_launch": (
        "A challenger's novelty diverted bargain hunters.",
        "The adjacent premiere reshaped browsing among economizers.",
        "New rivalry imprinted the bookings.",
        "A competing unveiling furnished the likeliest impetus.",
        "Another marque's arrival accounted for the anomalous haul.",
    ),
    "supply_disruption": (
        "Tardy consignments restricted shopper access.",
        "Absent freight shifted purchase cadence.",
        "Rack voids, not taste, warped the intraday profile.",
        "A logistics rupture furnished the likeliest impetus.",
        "Freight trouble accounted for the anomalous haul.",
    ),
}

ID_CATEGORY = {
    -3: (
        "{category} finished between thirty-five and fifty points below its marker.",
        "{category} was among the weakest parts of the basket.",
        "The marker for {category} proved much too optimistic.",
        "{category} missed even the bottom edge of its expected corridor.",
        "A pronounced shortfall remained in {category} after rounding.",
    ),
    -2: (
        "{category} finished between fifteen and thirty points below its marker.",
        "{category} sat on the softer side of the basket.",
        "The marker for {category} proved moderately optimistic.",
        "{category} occupied the lower part of its expected corridor.",
        "A meaningful shortfall remained in {category} after rounding.",
    ),
    -1: (
        "{category} finished between three and fourteen points below its marker.",
        "{category} was a little weaker than its neighbours.",
        "The marker for {category} proved slightly optimistic.",
        "{category} hovered just under its expected corridor.",
        "A small shortfall remained in {category} after rounding.",
    ),
    0: (
        "{category} finished within two points of its marker.",
        "{category} differed little from its neighbours.",
        "The marker for {category} needed no material revision.",
        "{category} remained inside its expected corridor.",
        "Rounding erased the small deviation in {category}.",
    ),
    1: (
        "{category} finished between three and fourteen points above its marker.",
        "{category} was a little stronger than its neighbours.",
        "The marker for {category} proved slightly conservative.",
        "{category} hovered just over its expected corridor.",
        "A small surplus remained in {category} after rounding.",
    ),
    2: (
        "{category} finished between fifteen and thirty points above its marker.",
        "{category} sat on the firmer side of the basket.",
        "The marker for {category} proved moderately conservative.",
        "{category} occupied the upper part of its expected corridor.",
        "A meaningful surplus remained in {category} after rounding.",
    ),
    3: (
        "{category} finished between thirty-five and fifty points above its marker.",
        "{category} was among the strongest parts of the basket.",
        "The marker for {category} proved much too conservative.",
        "{category} cleared even the top edge of its expected corridor.",
        "A pronounced surplus remained in {category} after rounding.",
    ),
}

OOD_CATEGORY = {
    -3: (
        "{category} closed a high-thirties-to-fifties margin beneath its yardstick.",
        "{category} ranked among the basket's frailest components.",
        "The yardstick for {category} was egregiously bullish.",
        "{category} fell outside the floor of its projected envelope.",
        "A severe deficit persisted in {category} after normalization.",
    ),
    -2: (
        "{category} closed a mid-teens-to-thirties margin beneath its yardstick.",
        "{category} inhabited the basket's more fragile flank.",
        "The yardstick for {category} was appreciably bullish.",
        "{category} resided in the lower zone of its projected envelope.",
        "A consequential deficit persisted in {category} after normalization.",
    ),
    -1: (
        "{category} closed a low-single-to-low-teens margin beneath its yardstick.",
        "{category} lagged adjacent components narrowly.",
        "The yardstick for {category} was marginally bullish.",
        "{category} hovered barely under its projected envelope.",
        "A minor deficit persisted in {category} after normalization.",
    ),
    0: (
        "{category} closed a hairbreadth from its yardstick.",
        "{category} scarcely differed from adjacent components.",
        "The yardstick for {category} required no substantive amendment.",
        "{category} stayed enclosed by its projected envelope.",
        "Normalization erased the tiny deviation in {category}.",
    ),
    1: (
        "{category} closed a low-single-to-low-teens margin atop its yardstick.",
        "{category} led adjacent components narrowly.",
        "The yardstick for {category} was marginally bearish.",
        "{category} hovered barely over its projected envelope.",
        "A minor excess persisted in {category} after normalization.",
    ),
    2: (
        "{category} closed a mid-teens-to-thirties margin atop its yardstick.",
        "{category} inhabited the basket's more robust flank.",
        "The yardstick for {category} was appreciably bearish.",
        "{category} resided in the upper zone of its projected envelope.",
        "A consequential excess persisted in {category} after normalization.",
    ),
    3: (
        "{category} closed a high-thirties-to-fifties margin atop its yardstick.",
        "{category} ranked among the basket's stoutest components.",
        "The yardstick for {category} was egregiously bearish.",
        "{category} exceeded the ceiling of its projected envelope.",
        "A severe excess persisted in {category} after normalization.",
    ),
}

ID_SUPPLY = {
    0: (
        "Inbound timing stayed inside a one-to-two-day window.",
        "Almost every expected load arrived without intervention.",
        "The receiving desk had ample room for ordinary variation.",
        "Only isolated lanes needed attention.",
        "Late-load exposure remained in the bottom range.",
    ),
    1: (
        "Inbound timing wandered into a two-to-four-day window.",
        "A small minority of expected loads needed intervention.",
        "The receiving desk had less room than usual.",
        "Several lanes deserved attention without creating alarm.",
        "Late-load exposure sat in the lower-middle range.",
    ),
    2: (
        "Inbound timing wandered into a four-to-seven-day window.",
        "A noticeable minority of expected loads needed intervention.",
        "The receiving desk was operating with limited room.",
        "Multiple lanes created a credible concern.",
        "Late-load exposure sat in the upper-middle range.",
    ),
    3: (
        "Inbound timing stretched beyond a seven-day window.",
        "Many expected loads still needed intervention.",
        "The receiving desk had almost no room for another miss.",
        "Problems across several lanes created an urgent concern.",
        "Late-load exposure remained in the top range.",
    ),
}

OOD_SUPPLY = {
    0: (
        "Freight cadence held within a couple-of-sunrises aperture.",
        "Virtually every scheduled consignment landed unaided.",
        "The intake team retained generous tolerance for random scatter.",
        "Merely sporadic routes warranted scrutiny.",
        "Tardiness hazard occupied the lowest bracket.",
    ),
    1: (
        "Freight cadence drifted into a several-sunrises aperture.",
        "A slender subset of scheduled consignments required escalation.",
        "The intake team retained diminished tolerance.",
        "A handful of routes warranted scrutiny without panic.",
        "Tardiness hazard nestled in the lower-central bracket.",
    ),
    2: (
        "Freight cadence drifted toward a weeklong aperture.",
        "A visible subset of scheduled consignments required escalation.",
        "The intake team operated with scant tolerance.",
        "Numerous routes generated legitimate unease.",
        "Tardiness hazard nestled in the upper-central bracket.",
    ),
    3: (
        "Freight cadence extended past a weeklong aperture.",
        "A multitude of scheduled consignments required escalation.",
        "The intake team retained virtually zero tolerance for another failure.",
        "Trouble across numerous routes generated immediate unease.",
        "Tardiness hazard occupied the highest bracket.",
    ),
}

ID_DISTRACTORS = (
    "The photo attachment used last month's shelf layout.",
    "One manager joined the call from a noisy loading area.",
    "The reporting cutoff moved by an hour for a software update.",
    "A formatting change made the appendix longer than usual.",
    "Two locations submitted their notes in reverse order.",
    "The colour coding follows the finance team's old convention.",
    "A routine audit is scheduled after the current reporting cycle.",
    "The dashboard screenshot omitted the navigation panel.",
)

OOD_DISTRACTORS = (
    "An archived diagram depicted the prior fixture arrangement.",
    "One supervisor dialled in beside a humming depot gate.",
    "A platform upgrade shifted the filing deadline by sixty minutes.",
    "Revised typography expanded the supplementary pages.",
    "A pair of branches delivered annotations backwards.",
    "Hue labels follow an obsolete accounting custom.",
    "A standard inspection will occur after this publication cycle.",
    "The portal capture excluded its sidebar controls.",
)

ID_HEADERS = {
    "level": ("Commercial level brief", "Demand desk reading", "Trading level note"),
    "risk": ("Dispersion and supply brief", "Risk desk reading", "Uncertainty note"),
}
OOD_HEADERS = {
    "level": ("Volume dispatch", "Booking ledger extract", "Flow assessment"),
    "risk": ("Variability wire", "Freight hazard extract", "Scatter assessment"),
}

_OOD_LEXICAL_SUBSTITUTIONS = {
    "account": "rationale",
    "attribution": "ascription",
    "banner": "marque",
    "basket": "bundle",
    "case": "thesis",
    "checks": "probes",
    "close": "termination",
    "competing": "rivalrous",
    "credible": "tenable",
    "cycle": "cadence",
    "deviation": "divergence",
    "differed": "diverged",
    "differences": "discrepancies",
    "distance": "separation",
    "erased": "effaced",
    "fresh": "novel",
    "gatherings": "assemblies",
    "half": "moiety",
    "hovered": "lingered",
    "interval": "epoch",
    "landed": "alighted",
    "last": "terminal",
    "launch": "onset",
    "lower": "inferior",
    "marker": "gauge",
    "material": "consequential",
    "modest": "restrained",
    "new": "novel",
    "occupied": "inhabited",
    "offered": "furnished",
    "one": "solitary",
    "outside": "externally",
    "reached": "attained",
    "recent": "latest",
    "remained": "persisted",
    "repeatedly": "recurrently",
    "routine": "quotidian",
    "scheduled": "programmed",
    "shortfall": "undersupply",
    "single": "solitary",
    "skies": "firmament",
    "small": "slight",
    "stayed": "abided",
    "surplus": "overage",
    "surprise": "astonishment",
    "team": "crew",
    "territory": "domain",
    "toward": "unto",
    "trouble": "adversity",
    "two": "dual",
    "upper": "superior",
    "visible": "perceptible",
    "window": "aperture",
    "within": "amid",
}


@dataclass(slots=True)
class _RenderedRole:
    role: str
    source_type: str
    sentences: list[str]
    claim_total: int = 0
    corrupted_claims: int = 0
    omitted_claims: int = 0
    contradicted_claims: int = 0

    def record(
        self,
        *,
        corrupted: bool,
        omitted: bool = False,
        contradicted: bool = False,
    ) -> None:
        self.claim_total += 1
        self.corrupted_claims += int(corrupted)
        self.omitted_claims += int(omitted)
        self.contradicted_claims += int(contradicted)


def _choice(options: tuple[str, ...], rng: np.random.Generator) -> str:
    return str(rng.choice(np.asarray(options)))


def _heldout_phrase(phrase: str) -> str:
    def replace_token(match: re.Match[str]) -> str:
        token = match.group(0)
        replacement = _OOD_LEXICAL_SUBSTITUTIONS.get(token.lower(), token)
        return replacement.capitalize() if token[:1].isupper() else replacement

    return re.sub(r"[A-Za-z]+", replace_token, phrase)


def _heldout_bank(value: Any) -> Any:
    if isinstance(value, str):
        return _heldout_phrase(value)
    if isinstance(value, tuple):
        return tuple(_heldout_bank(item) for item in value)
    if isinstance(value, dict):
        return {key: _heldout_bank(item) for key, item in value.items()}
    return value


def _observe(
    role: _RenderedRole,
    value: object,
    corrupt_fn,
    error_rate: float,
    rng: np.random.Generator,
) -> object:
    observed = corrupt_fn(value, error_rate, rng)
    role.record(corrupted=_claim_changed(value, observed))
    return observed


def _category_bin(value: float) -> int:
    if value <= -0.35:
        return -3
    if value <= -0.15:
        return -2
    if value <= -0.03:
        return -1
    if value < 0.03:
        return 0
    if value < 0.15:
        return 1
    if value < 0.35:
        return 2
    return 3


def _supply_bin(value: float) -> int:
    if value < 0.20:
        return 0
    if value < 0.40:
        return 1
    if value < 0.60:
        return 2
    return 3


def _surface_banks(style: str) -> tuple[dict[str, object], dict[str, str]]:
    if style == "ood_style":
        raw_banks = {
            "demand": OOD_DEMAND,
            "trend": OOD_TREND,
            "volatility": OOD_VOLATILITY,
            "event": OOD_EVENT,
            "category": OOD_CATEGORY,
            "supply": OOD_SUPPLY,
            "distractors": OOD_DISTRACTORS,
            "headers": OOD_HEADERS,
        }
        return _heldout_bank(raw_banks), _heldout_bank(OOD_CATEGORY_NAMES)
    return (
        {
            "demand": ID_DEMAND,
            "trend": ID_TREND,
            "volatility": ID_VOLATILITY,
            "event": ID_EVENT,
            "category": ID_CATEGORY,
            "supply": ID_SUPPLY,
            "distractors": ID_DISTRACTORS,
            "headers": ID_HEADERS,
        },
        ID_CATEGORY_NAMES,
    )


def _render_level(
    latent: LatentState,
    categories: tuple[str, ...],
    banks: dict[str, object],
    category_names: dict[str, str],
    rng: np.random.Generator,
) -> _RenderedRole:
    headers = banks["headers"]
    role = _RenderedRole(
        role="level", source_type="level_brief", sentences=[_choice(headers["level"], rng)]
    )
    error_rate = float(np.clip(1.0 - latent.text_reliability, 0.0, 1.0))
    demand = int(_observe(role, latent.demand_regime, _corrupt_regime, error_rate, rng))
    trend = int(_observe(role, latent.trend_score, _corrupt_trend, error_rate, rng))
    event = str(_observe(role, latent.event_type, _corrupt_event, error_rate, rng))
    role.sentences.extend(
        [
            _choice(banks["demand"][demand], rng),
            _choice(banks["trend"][trend], rng),
            _choice(banks["event"][event], rng),
        ]
    )
    for category in categories:
        observed = float(
            _observe(
                role,
                latent.category_shifts[category],
                _corrupt_category_shift,
                error_rate,
                rng,
            )
        )
        phrase = _choice(banks["category"][_category_bin(observed)], rng)
        role.sentences.append(phrase.format(category=category_names[category]))
    return role


def _render_risk(
    latent: LatentState,
    banks: dict[str, object],
    rng: np.random.Generator,
) -> _RenderedRole:
    headers = banks["headers"]
    role = _RenderedRole(
        role="risk", source_type="risk_brief", sentences=[_choice(headers["risk"], rng)]
    )
    error_rate = float(np.clip(1.0 - latent.text_reliability, 0.0, 1.0))
    volatility = str(
        _observe(
            role,
            latent.volatility_regime,
            _corrupt_volatility,
            error_rate,
            rng,
        )
    )
    supply = float(
        _observe(role, latent.supply_risk, _corrupt_supply, error_rate, rng)
    )
    role.sentences.extend(
        [
            _choice(banks["volatility"][volatility], rng),
            _choice(banks["supply"][_supply_bin(supply)], rng),
        ]
    )
    return role


def _add_cross_document_contradictions(
    roles: dict[str, _RenderedRole],
    latent: LatentState,
    banks: dict[str, object],
    rng: np.random.Generator,
    p_contradict: float,
) -> None:
    if set(roles) != {"level", "risk"}:
        return
    if rng.random() < p_contradict:
        contrary_demand = -latent.demand_regime
        if contrary_demand == latent.demand_regime:
            contrary_demand = int(rng.choice(np.asarray([-1, 1])))
        roles["risk"].sentences.append(
            _choice(banks["demand"][contrary_demand], rng)
        )
        roles["risk"].record(corrupted=True, contradicted=True)
    if rng.random() < p_contradict:
        alternatives = [item for item in ("low", "medium", "high") if item != latent.volatility_regime]
        contrary_volatility = str(rng.choice(np.asarray(alternatives)))
        roles["level"].sentences.append(
            _choice(banks["volatility"][contrary_volatility], rng)
        )
        roles["level"].record(corrupted=True, contradicted=True)


def _add_distractors(
    role: _RenderedRole, banks: dict[str, object], rng: np.random.Generator
) -> None:
    count = int(rng.integers(1, 4))
    distractors = tuple(str(item) for item in banks["distractors"])
    chosen = list(rng.choice(np.asarray(distractors), size=count, replace=False))
    body = role.sentences[1:] + [str(item) for item in chosen]
    role.sentences[1:] = [str(item) for item in rng.permutation(body)]


def _record_dropped_role(
    survivor: _RenderedRole, role: str, category_count: int
) -> None:
    dropped_claims = category_count + 3 if role == "level" else 2
    survivor.claim_total += dropped_claims
    survivor.corrupted_claims += dropped_claims
    survivor.omitted_claims += dropped_claims


def render_market_documents_v2(
    instance_id: str,
    split: str,
    latent: LatentState,
    rng: np.random.Generator,
    categories: Iterable[str],
    season_week: int,
    region: str,
    *,
    p_drop: float,
    p_contradict: float,
) -> list[TextDocument]:
    """Render v2 level/risk documents with dropout and cross-document conflicts."""

    del season_week, region
    if not 0.0 <= p_drop <= 1.0 or not 0.0 <= p_contradict <= 1.0:
        raise ValueError("p_drop and p_contradict must be between 0 and 1")
    unique_categories = tuple(dict.fromkeys(categories))
    banks, category_names = _surface_banks(latent.style_key)
    keep = {role: bool(rng.random() >= p_drop) for role in ("level", "risk")}
    if not any(keep.values()):
        keep[str(rng.choice(np.asarray(["level", "risk"])))] = True

    roles: dict[str, _RenderedRole] = {}
    if keep["level"]:
        roles["level"] = _render_level(
            latent, unique_categories, banks, category_names, rng
        )
    if keep["risk"]:
        roles["risk"] = _render_risk(latent, banks, rng)
    _add_cross_document_contradictions(
        roles, latent, banks, rng, p_contradict
    )

    dropped_roles = [role for role, retained in keep.items() if not retained]
    if dropped_roles:
        survivor = roles[next(iter(roles))]
        for dropped_role in dropped_roles:
            _record_dropped_role(survivor, dropped_role, len(unique_categories))

    documents: list[TextDocument] = []
    output_index = 0
    for doc_index, role_name in enumerate(("level", "risk")):
        if role_name not in roles:
            continue
        role = roles[role_name]
        _add_distractors(role, banks, rng)
        documents.append(
            TextDocument(
                doc_id=f"{instance_id}-doc-{doc_index}",
                text=" ".join(role.sentences).strip(),
                doc_type=role.role,
                metadata={
                    "split": split,
                    "style_key": latent.style_key,
                    "source_type": role.source_type,
                    "document_role": role.role,
                    "source_reliability": round(latent.text_reliability, 3),
                    "instance_reliability": round(latent.text_reliability, 3),
                    "mentioned_categories": (
                        list(unique_categories) if role.role == "level" else []
                    ),
                    "dropped_roles": dropped_roles if output_index == 0 else [],
                    "claim_total": role.claim_total,
                    "corrupted_claims": role.corrupted_claims,
                    "omitted_claims": role.omitted_claims,
                    "contradicted_claims": role.contradicted_claims,
                    "claim_error_rate": round(
                        role.corrupted_claims / role.claim_total
                        if role.claim_total
                        else 0.0,
                        3,
                    ),
                },
            )
        )
        output_index += 1
    return documents


def surface_realizations(style: str) -> tuple[str, ...]:
    """Return the semantic phrase pool used by one v2 surface style."""

    banks, category_names = _surface_banks(style)
    phrases: list[str] = []
    for key in ("demand", "trend", "volatility", "event", "category", "supply"):
        mapping = banks[key]
        for options in mapping.values():
            phrases.extend(str(item) for item in options)
    phrases.extend(str(item) for item in banks["distractors"])
    for options in banks["headers"].values():
        phrases.extend(str(item) for item in options)
    phrases.extend(category_names.values())
    return tuple(phrases)


def content_ngrams(style: str, n: int = 1) -> set[tuple[str, ...]]:
    """Return content-token n-grams for auditing ID/OOD bank disjointness."""

    if n <= 0:
        raise ValueError("n must be positive")
    stopwords = {
        "a",
        "about",
        "above",
        "across",
        "after",
        "almost",
        "among",
        "an",
        "and",
        "another",
        "apart",
        "as",
        "at",
        "be",
        "before",
        "below",
        "between",
        "but",
        "by",
        "could",
        "did",
        "for",
        "from",
        "every",
        "had",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "neither",
        "nearly",
        "no",
        "not",
        "of",
        "on",
        "only",
        "or",
        "out",
        "over",
        "some",
        "several",
        "than",
        "that",
        "the",
        "their",
        "this",
        "through",
        "to",
        "under",
        "was",
        "we",
        "were",
        "with",
        "without",
        "s",
    }
    grams: set[tuple[str, ...]] = set()
    for phrase in surface_realizations(style):
        tokens = [
            token
            for token in _TOKEN_PATTERN.findall(phrase.lower())
            if token not in stopwords and token != "category"
        ]
        grams.update(
            tuple(tokens[index : index + n])
            for index in range(max(0, len(tokens) - n + 1))
        )
    return grams
