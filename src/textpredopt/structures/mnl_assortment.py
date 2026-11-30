"""Cardinality-constrained assortment optimization under an MNL choice model.

One decision event offers an assortment ``S`` of at most ``K`` products chosen
from ``N`` candidates. A customer choosing under a multinomial-logit model
picks product ``i in S`` with probability ``v_i / (1 + sum_{j in S} v_j)``,
where ``v_i > 0`` is the product's attraction weight and the ``1`` is the
outside option, the customer buying nothing. The decision maximizes expected
revenue

.. math::

   R(S) = \\frac{\\sum_{i \\in S} r_i v_i}{1 + \\sum_{i \\in S} v_i},

where ``r_i`` is the listed revenue of product ``i`` times the declared margin rate.

The predictor supplies attraction weights, and the formula gives the choice
shares for each assortment. In Retail Assortment, the source does not record
which products customers could choose among at the same time. The evaluator
applies the MNL formula to each candidate assortment, using target-quarter
verified-review counts as attraction proxies. The constraint counts shelf
slots, and adding a product changes every other product's choice share through
the shared denominator. A greedy pass over ``r_i v_i`` can miss the optimum.

Solving is exact and polynomial. ``R(S) >= z`` holds exactly when
``sum_{i in S} v_i (r_i - z) >= z``, so

.. math::

   g(z) = \\max_{|S| \\le K} \\sum_{i \\in S} v_i (r_i - z) - z

is continuous and strictly decreasing, its unique root is the optimal expected
revenue, and a set attaining the maximum at that root is an optimal assortment.
Evaluating ``g`` at one ``z`` is a sort: keep the at most ``K`` products with
the largest strictly positive ``v_i (r_i - z)``. :func:`solve_mnl_assortment`
drives ``z`` to the root by Newton's iteration on ``g``, which for a ratio of
linear functions is Dinkelbach's method. It is exact rather than approximate:
each step replaces ``z`` by the revenue of an actual feasible assortment, the
sequence increases strictly, and it stops at a set whose own revenue is the
root, so no bisection tolerance enters the answer.

This is the fixed-point characterization behind the ``StaticMNL`` algorithm of
Rusmevichientong, Shen and Shmoys, "Dynamic assortment optimization with a
multinomial logit choice model and capacity constraint", Operations Research
58(6):1666-1680, 2010, which enumerates the same family of candidate sets by
walking the arrangement of the lines ``z -> v_i (r_i - z)`` instead.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from textpredopt.compat import dataclass
from textpredopt.structures.base import DecisionStructure

MINIMUM_ATTRACTION = 1e-9
"""Positive floor every attraction weight is clipped to.

An MNL attraction weight is positive by construction, but a quantile predictor
can return a small or negative point forecast. Clipping keeps the choice
probabilities well defined and the denominator strictly above one, and it is
applied to predicted and realized weights alike so the achieved decision and
the oracle are scored on the same numbers.
"""

MAXIMUM_NEWTON_ITERATIONS = 1000
"""Guard on the root-finding loop.

Newton's iteration on ``g`` visits a strictly increasing sequence of attainable
revenues, so it cannot cycle and terminates after finitely many steps; in
practice it converges in a handful. The cap turns a hypothetical
floating-point pathology into a raised error instead of a hang.
"""


@dataclass(slots=True)
class MnlAssortmentSolution:
    """One feasible assortment and the expected revenue it was chosen for.

    ``actions`` carries one entry per candidate product, ``1.0`` when the
    product is offered and ``0.0`` when it is not, so a decision record can
    write the whole shelf and not only its selected half.
    """

    actions: dict[str, float]
    objective_value: float
    cardinality: int

    @property
    def assortment(self) -> tuple[str, ...]:
        """Return the offered products, in the candidate order."""

        return tuple(
            product for product, offered in self.actions.items() if offered >= 0.5
        )


def _as_finite_float(value: Any, name: str) -> float:
    """Return ``value`` as a finite float or raise naming the field."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be a finite number")
    return converted


def _parameter(parameters: Mapping[str, Any], name: str, *aliases: str) -> Any:
    """Read one parameter, accepting the documented aliases for its name."""

    if name in parameters:
        return parameters[name]
    for alias in aliases:
        if alias in parameters:
            return parameters[alias]
    raise ValueError(f"Missing assortment parameter {name!r}")


def _aligned_vector(value: Any, products: list[str], name: str) -> np.ndarray:
    """Convert a per-product mapping or aligned sequence to a finite vector."""

    if isinstance(value, Mapping):
        if set(value) != set(products):
            raise ValueError(f"{name} must cover exactly every candidate product")
        raw = [value[product] for product in products]
    elif isinstance(value, np.ndarray):
        if value.ndim != 1 or len(value) != len(products):
            raise ValueError(f"{name} must have one value per candidate product")
        raw = value.tolist()
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) != len(products):
            raise ValueError(f"{name} must have one value per candidate product")
        raw = list(value)
    else:
        raise ValueError(f"{name} must be a mapping or an aligned sequence")
    return np.asarray([_as_finite_float(item, name) for item in raw], dtype=float)


def _product_list(parameters: Mapping[str, Any]) -> list[str]:
    """Return the candidate products of one decision event, in order."""

    raw = _parameter(parameters, "assets", "candidate_assets", "products")
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise ValueError("assets must be a non-empty sequence of identifiers")
    products = [str(product) for product in raw]
    if not products or len(set(products)) != len(products):
        raise ValueError("assets must be a non-empty list of unique identifiers")
    return products


def _validated_parameters(
    parameters: Mapping[str, Any],
) -> tuple[list[str], np.ndarray, int, np.ndarray]:
    """Validate one decision event's declared parameters.

    Returns the candidate products, the per-sale contribution ``r_i`` after the
    margin rate is applied, the cardinality limit and the prior attraction
    proxy the popularity floor ranks on.
    """

    if not isinstance(parameters, Mapping):
        raise ValueError("Assortment parameters must be a mapping")
    products = _product_list(parameters)

    revenues = _aligned_vector(
        _parameter(parameters, "revenues", "revenue"), products, "revenues"
    )
    if np.any(revenues < 0.0):
        raise ValueError("revenues must be nonnegative")
    margin_rate = _as_finite_float(
        _parameter(parameters, "margin_rate", "margin"), "margin_rate"
    )
    if not 0.0 < margin_rate <= 1.0:
        raise ValueError("margin_rate must be in (0, 1]")

    raw_cardinality = _parameter(parameters, "cardinality", "K", "assortment_size")
    if isinstance(raw_cardinality, bool):
        raise ValueError("cardinality must be a whole number")
    cardinality_value = _as_finite_float(raw_cardinality, "cardinality")
    cardinality = int(round(cardinality_value))
    if abs(cardinality_value - cardinality) > 0.0:
        raise ValueError("cardinality must be a whole number")
    if not 1 <= cardinality <= len(products):
        raise ValueError("cardinality must be in [1, number of candidate products]")

    priors = _aligned_vector(
        _parameter(parameters, "prior_attractions", "prior_attraction"),
        products,
        "prior_attractions",
    )
    if np.any(priors < 0.0):
        raise ValueError("prior_attractions must be nonnegative")
    return products, margin_rate * revenues, cardinality, priors


def attraction_vector(
    attractions: Mapping[str, float], products: Sequence[str], name: str
) -> np.ndarray:
    """Return the clipped, strictly positive attraction weights in order.

    Every weight below :data:`MINIMUM_ATTRACTION` is raised to it, which is the
    documented behaviour for a predictor whose point forecast of a nonnegative
    quantity comes back at or below zero.
    """

    vector = _aligned_vector(attractions, list(products), name)
    return np.maximum(vector, MINIMUM_ATTRACTION)


def _normalized_revenue(
    contributions: np.ndarray, weights: np.ndarray, selected: np.ndarray
) -> float:
    """Return ``R(S)`` for the products at ``selected``, without overflow.

    ``sum(r_i v_i) / (1 + sum(v_i))`` is a weighted average of the selected
    ``r_i`` -- the weights ``v_i / (1 + sum(v_j))`` sum to at most one, with
    the remainder going to the outside option's implicit ``r = 0`` -- but
    forming ``sum(r_i v_i)`` and ``sum(v_i)`` as separate sums overflows to
    ``inf`` once an attraction weight approaches the top of the float64
    range, and ``inf / inf`` is ``NaN`` rather than the finite revenue the
    model implies. Dividing every weight, and the outside option's implicit
    weight of one, by their maximum first keeps every term at most one before
    it is summed, so the result stays finite for any finite input weight.
    """

    if selected.size == 0:
        return 0.0
    selected_weights = weights[selected]
    scale = float(max(float(np.max(selected_weights)), 1.0))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("MNL attraction weights must be finite and positive")
    scaled_weights = selected_weights / scale
    denominator = 1.0 / scale + float(scaled_weights.sum())
    if not math.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("MNL choice-probability denominator is not finite and positive")
    probabilities = scaled_weights / denominator
    revenue = float((probabilities * contributions[selected]).sum())
    if not math.isfinite(revenue):
        raise ValueError("MNL expected revenue is not finite")
    return revenue


def expected_revenue(
    decision: MnlAssortmentSolution | Mapping[str, float] | Sequence[str],
    attractions: Mapping[str, float],
    parameters: Mapping[str, Any],
) -> float:
    """Evaluate ``R(S)`` for one feasible assortment at the given weights."""

    products, contributions, cardinality, _ = _validated_parameters(parameters)
    selected = _selected_indices(decision, products, cardinality)
    weights = attraction_vector(attractions, products, "attraction weights")
    return _normalized_revenue(contributions, weights, selected)


def _selected_indices(
    decision: MnlAssortmentSolution | Mapping[str, float] | Sequence[str],
    products: list[str],
    cardinality: int,
) -> np.ndarray:
    """Return the offered products' indices after checking feasibility."""

    if isinstance(decision, MnlAssortmentSolution):
        actions: Any = decision.actions
    else:
        actions = decision
    index = {product: position for position, product in enumerate(products)}
    if isinstance(actions, Mapping):
        if set(actions) != set(products):
            raise ValueError("An assortment must be stated for every candidate product")
        chosen = []
        for product in products:
            value = _as_finite_float(actions[product], "assortment indicator")
            if value not in (0.0, 1.0):
                raise ValueError("Assortment indicators must be 0.0 or 1.0")
            if value == 1.0:
                chosen.append(index[product])
    elif isinstance(actions, Sequence) and not isinstance(
        actions, (str, bytes, bytearray)
    ):
        names = [str(product) for product in actions]
        if len(set(names)) != len(names):
            raise ValueError("An assortment must not repeat a product")
        unknown = [name for name in names if name not in index]
        if unknown:
            raise ValueError(f"Assortment names non-candidate products: {sorted(unknown)}")
        chosen = sorted(index[name] for name in names)
    else:
        raise ValueError("An assortment must be a mapping or a sequence of products")
    if len(chosen) > cardinality:
        raise ValueError("An assortment must hold at most `cardinality` products")
    return np.asarray(chosen, dtype=int)


def _best_set_at(values: np.ndarray, cardinality: int) -> np.ndarray:
    """Return the at most ``K`` largest strictly positive entries' indices.

    This is the inner maximization of ``g``. Ties are broken by candidate
    order, so one instance always yields one assortment.
    """

    positive = np.flatnonzero(values > 0.0)
    if positive.size <= cardinality:
        return positive
    order = np.lexsort((positive, -values[positive]))
    return np.sort(positive[order[:cardinality]])


def solve_mnl_assortment(
    attractions: Mapping[str, float], parameters: Mapping[str, Any]
) -> MnlAssortmentSolution:
    """Return the exact revenue-maximizing assortment of at most ``K`` products.

    ``attractions`` maps every candidate product to its MNL attraction weight.
    The solve is Newton's iteration on ``g``: from the current revenue ``z``
    take the at most ``K`` products with the largest positive
    ``v_i (r_i - z)``, and move ``z`` to that assortment's own revenue. The
    empty assortment earns zero and is the answer only when no product's
    contribution is positive.
    """

    products, contributions, cardinality, _ = _validated_parameters(parameters)
    weights = attraction_vector(attractions, products, "attraction weights")
    # Ranking v_i * (r_i - z) is unaffected by dividing every weight by a
    # common positive constant first, and doing so keeps the ranking score
    # from overflowing for the same extreme weights _normalized_revenue
    # guards against below.
    ranking_scale = float(max(float(np.max(weights)), 1.0))
    if not math.isfinite(ranking_scale) or ranking_scale <= 0.0:
        raise ValueError("MNL attraction weights must be finite and positive")
    ranking_weights = weights / ranking_scale
    selected = np.empty(0, dtype=int)
    value = 0.0
    for _ in range(MAXIMUM_NEWTON_ITERATIONS):
        candidate = _best_set_at(ranking_weights * (contributions - value), cardinality)
        if candidate.size == 0:
            break
        candidate_value = _normalized_revenue(contributions, weights, candidate)
        if candidate_value <= value:
            break
        selected = candidate
        value = candidate_value
    else:
        raise RuntimeError(
            "MNL assortment root finding did not converge within "
            f"{MAXIMUM_NEWTON_ITERATIONS} iterations"
        )
    offered = set(int(position) for position in selected.tolist())
    actions = {
        product: (1.0 if position in offered else 0.0)
        for position, product in enumerate(products)
    }
    return MnlAssortmentSolution(
        actions=actions, objective_value=float(value), cardinality=cardinality
    )


def brute_force_mnl_assortment(
    attractions: Mapping[str, float], parameters: Mapping[str, Any]
) -> MnlAssortmentSolution:
    """Return the optimal assortment by enumerating every feasible subset.

    Exponential in the number of candidates and intended only as the reference
    :mod:`tests.test_mnl_assortment` checks :func:`solve_mnl_assortment`
    against. Nothing in the harness calls it.
    """

    products, contributions, cardinality, _ = _validated_parameters(parameters)
    if len(products) > 20:
        raise ValueError("Refusing to enumerate more than 20 candidate products")
    weights = attraction_vector(attractions, products, "attraction weights")
    best_value = 0.0
    best: tuple[int, ...] = ()
    for mask in range(1 << len(products)):
        chosen = tuple(
            position for position in range(len(products)) if mask >> position & 1
        )
        if len(chosen) > cardinality:
            continue
        index = np.asarray(chosen, dtype=int)
        value = _normalized_revenue(contributions, weights, index)
        if value > best_value:
            best_value = value
            best = chosen
    actions = {
        product: (1.0 if position in set(best) else 0.0)
        for position, product in enumerate(products)
    }
    return MnlAssortmentSolution(
        actions=actions, objective_value=float(best_value), cardinality=cardinality
    )


def _rank(scores: np.ndarray, cardinality: int) -> np.ndarray:
    """Return the ``K`` highest-scoring indices, ties broken by candidate order."""

    positions = np.arange(len(scores))
    order = np.lexsort((positions, -scores))
    return np.sort(order[:cardinality]).astype(int)


class MnlAssortmentStructure(
    DecisionStructure[float, MnlAssortmentSolution, float]
):
    """Cardinality-constrained assortment under a multinomial-logit demand.

    Summaries map every candidate product to its attraction weight. Parameters
    carry ``assets``, ``revenues``, ``margin_rate``, ``cardinality`` and
    ``prior_attractions``; ``trivial_policy`` names the floor to build and
    ``random_seed`` makes the random floor reproducible.
    """

    structure_id = "mnl_assortment"

    def solve(
        self,
        predicted_summaries: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> MnlAssortmentSolution:
        """Return the exact assortment for the predicted attraction weights."""

        return solve_mnl_assortment(predicted_summaries, instance_parameters)

    def oracle(
        self,
        oracle_summaries: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> MnlAssortmentSolution:
        """Solve the identical problem with the realized attraction weights."""

        return solve_mnl_assortment(oracle_summaries, instance_parameters)

    def trivial_policy(
        self, instance_parameters: Mapping[str, Any]
    ) -> MnlAssortmentSolution:
        """Return one declared no-information assortment of exactly ``K``.

        ``top_k_revenue`` offers the highest-contribution products, ignoring
        how likely anyone is to buy them. ``top_k_popularity`` offers the
        products with the largest prior-period attraction, ignoring price.
        ``random_k`` draws ``K`` candidates from a seeded generator.
        """

        products, contributions, cardinality, priors = _validated_parameters(
            instance_parameters
        )
        policy = str(instance_parameters.get("trivial_policy", "top_k_revenue"))
        if policy == "top_k_revenue":
            ranked = _rank(contributions, cardinality)
        elif policy == "top_k_popularity":
            ranked = _rank(priors, cardinality)
        elif policy in {"random_k", "random_assortment"}:
            generator = np.random.default_rng(
                int(instance_parameters.get("random_seed", 0))
            )
            ranked = np.sort(
                generator.permutation(len(products))[:cardinality]
            ).astype(int)
        else:
            raise ValueError(f"Unknown assortment trivial policy: {policy!r}")
        offered = set(int(position) for position in ranked.tolist())
        actions = {
            product: (1.0 if position in offered else 0.0)
            for position, product in enumerate(products)
        }
        return MnlAssortmentSolution(
            actions=actions, objective_value=0.0, cardinality=cardinality
        )

    def trivial_policies(
        self, instance_parameters: Mapping[str, Any]
    ) -> dict[str, MnlAssortmentSolution]:
        """Return every mandatory no-information floor by its stable name."""

        return {
            policy: self.trivial_policy(
                {**dict(instance_parameters), "trivial_policy": policy}
            )
            for policy in ("top_k_revenue", "top_k_popularity", "random_k")
        }

    def realized_objective(
        self,
        decision: MnlAssortmentSolution,
        realized_outcomes: Mapping[str, float],
        instance_parameters: Mapping[str, Any],
    ) -> float:
        """Return expected revenue at the realized attraction weights."""

        return expected_revenue(decision, realized_outcomes, instance_parameters)

    def normalize_metric(
        self,
        *,
        achieved_value: float,
        oracle_value: float,
        trivial_value: float,
    ) -> float | None:
        """Scale a maximization objective to trivial=0 and oracle=1."""

        values = (float(achieved_value), float(oracle_value), float(trivial_value))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Metric anchors and achieved value must be finite")
        span = values[1] - values[2]
        if abs(span) <= 1e-12:
            return None
        return (values[0] - values[2]) / span


STRUCTURE = MnlAssortmentStructure()
