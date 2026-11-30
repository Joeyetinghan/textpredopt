"""The evidence-driven admission and per-cell conformance checks."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from datetime import date
from statistics import NormalDist
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from textpredopt.conformance.cell import ConformanceCell
from textpredopt.conformance.model import CheckResult, CheckStatus
from textpredopt.conformance.placeholders import SCAFFOLD_SENTINEL
from textpredopt.conformance.statistics import (
    PairedInterval,
    paired_bootstrap_interval,
    paired_differences,
)
from textpredopt.conformance.text_units import (
    aligned_unit_labels,
    cross_split_sharing,
    report_unit_labels,
    split_document_summary,
)
from textpredopt.harness.schemas import Instance
from textpredopt.prediction.features import build_feature_table
from textpredopt.representations import build_extractor
from textpredopt.representations.cache import (
    CACHED_EXTRACTOR_TYPES,
    open_extraction_cache,
)
from textpredopt.structures.budget_knapsack import (
    TRIVIAL_POLICY_NAMES as KNAPSACK_TRIVIAL_POLICY_NAMES,
)
from textpredopt.structures.budget_knapsack import (
    BudgetKnapsackSolution,
    BudgetKnapsackStructure,
    net_value_if_patched,
    solve_budget_knapsack,
)
from textpredopt.structures.assortment_inputs import (
    assortment_group_parameters,
    assortment_realized_attractions,
)
from textpredopt.structures.knapsack_inputs import knapsack_group_inputs
from textpredopt.structures.mnl_assortment import (
    MnlAssortmentSolution,
    MnlAssortmentStructure,
    attraction_vector,
    expected_revenue,
)
from textpredopt.structures.newsvendor_capacitated import (
    NewsvendorSolution,
    realized_profit,
)
from textpredopt.structures.newsvendor_oracle import (
    discretized_oracle_solution,
    saa_oracle_solution,
)
from textpredopt.structures.scenarios import (
    coupled_instance_groups,
    realized_demand_by_instance,
    sku_params,
)
from textpredopt.structures.portfolio_inputs import (
    portfolio_group_parameters,
    portfolio_realized_returns,
)
from textpredopt.structures.mean_variance_portfolio import (
    MeanVariancePortfolioStructure,
    portfolio_objective,
    solve_mean_variance_portfolio,
)
from textpredopt.structures.threshold_act_wait import (
    oracle_action_for_realization,
    realized_cost_for_action,
)

BOOTSTRAP_SAMPLES = 5000
"""Resamples drawn for every paired bootstrap interval a check reports."""

DOCUMENT_GROUPED_CONTRASTS = True
"""Whether the gate's own paired text contrasts resample document groups.

B7 and B11 pass each observation's document group into the paired bootstrap,
so an instance-level inference unit that is coarser than the document unit no
longer understates the interval. B9 reads this constant rather than assuming
it, so the two cannot drift apart silently.
"""

INDEPENDENTLY_EVALUATED_STRUCTURES = frozenset(
    {
        "budget_knapsack",
        "mean_variance_portfolio",
        "mnl_assortment",
        "newsvendor_capacitated",
        "threshold_act_wait",
    }
)
"""Structures whose A3 and B7 evidence the gate rebuilds for itself.

Every other structure has to supply in-memory measurements, and A3 and B7
report ``SKIP`` with the structure named when it does not. B8 covers a smaller
set: it needs a hindsight oracle whose feasibility and objective it can
recompute, which the threshold structure's per-item cut point does not have.
"""

NON_GATING_CHECKS = frozenset({"B7"})
"""Checks that are reported for the record but never decide admission.

``B7`` reports the evaluated arm's advantage over trivial and source
baselines. It stays an auditable diagnostic and is not a publication gate.
"""

NORMAL = NormalDist()
Z10 = NORMAL.inv_cdf(0.10)
Z90 = NORMAL.inv_cdf(0.90)

_SCAFFOLD_FIELDS: dict[str, tuple[str, ...]] = {
    "A1": ("decision_maker.justification", "decision_maker.citation"),
    "A2": (
        "temporal",
        "evaluation_mass.kind",
        "evaluation_mass.minimum_decision_events_per_origin",
    ),
    "A3": (
        "non_degenerate_decision.evaluation_seeds",
        "non_degenerate_decision.split",
        "non_degenerate_decision.oracle_scenario_count",
        "non_degenerate_decision.trivial_policies",
    ),
    "B5": (
        "feature_provenance.evaluated_extractor",
        "feature_provenance.interactions",
        "feature_provenance.features",
    ),
    "B6": ("split_integrity",),
    "B7": ("evaluation.trivial_policies", "evaluation.source_baselines"),
    "B8": (
        "oracle_ceiling.evaluation_seeds",
        "oracle_ceiling.split",
        "oracle_ceiling.scenario_counts",
        "oracle_ceiling.target_scenario_count",
        "oracle_ceiling.relative_convergence_tolerance",
        "oracle_ceiling.negative_regret_diagnostic_arms",
    ),
    "B9": (
        "evaluation.split",
        "effective_text_sample_size.split",
        "effective_text_sample_size.tuned_regularization_path.parameter",
        "effective_text_sample_size.tuned_regularization_path.values",
    ),
    "B10": (
        "evaluation.multiseed_report",
        "evaluation.evaluated_arm",
        "seed_independence.split",
        "seed_independence.minimum_distinct_instance_fraction",
    ),
    "B11": (
        "pretraining_leakage.probe_arm",
        "pretraining_leakage.corpus_period",
        "pretraining_leakage.extractor_cutoffs",
    ),
}


class UnsupportedEvaluator(RuntimeError):
    """Raised when no independent evaluator exists for a declared structure."""


class UnauditableContrast(ValueError):
    """Raised when a declared arm contrast cannot be measured as declared."""


class MissingReportEvidence(UnauditableContrast):
    """Raised when the multiseed report lacks an arm, split, or file to audit."""


def _pass(
    check_id: str,
    title: str,
    explanation: str,
    value: Any,
    *,
    warning: bool = False,
    gating: bool = True,
) -> CheckResult:
    return CheckResult(
        check_id,
        title,
        CheckStatus.PASS,
        explanation,
        value,
        warning=warning,
        gating=gating,
    )


def _fail(
    check_id: str,
    title: str,
    explanation: str,
    value: Any,
    *,
    gating: bool = True,
) -> CheckResult:
    return CheckResult(
        check_id, title, CheckStatus.FAIL, explanation, value, gating=gating
    )


def _error(
    check_id: str, title: str, explanation: str, value: Any, reason: str
) -> CheckResult:
    """Report that the declared measurement could not be taken at all."""

    return CheckResult(
        check_id, title, CheckStatus.ERROR, explanation, value, reason=reason
    )


def _skip(
    check_id: str,
    title: str,
    explanation: str,
    value: Any,
    reason: str,
    *,
    gating: bool = True,
) -> CheckResult:
    return CheckResult(
        check_id,
        title,
        CheckStatus.SKIP,
        explanation,
        value,
        reason=reason,
        gating=gating,
    )


def _declared(
    check_id: str, title: str, explanation: str, value: Any, reason: str
) -> CheckResult:
    return CheckResult(
        check_id, title, CheckStatus.DECLARED, explanation, value, reason=reason
    )


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _nested_declaration(payload: Mapping[str, Any], dotted_name: str) -> Any:
    """Return a nested declaration or ``None`` when its path is absent."""

    value: Any = payload
    for part in dotted_name.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def _contains_scaffold_sentinel(value: Any) -> bool:
    """Return whether a declaration still contains a scaffold placeholder."""

    if value == SCAFFOLD_SENTINEL:
        return True
    if isinstance(value, Mapping):
        return any(_contains_scaffold_sentinel(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_scaffold_sentinel(item) for item in value)
    return False


def _scaffold_failure(
    check_id: str, title: str, cell: ConformanceCell
) -> CheckResult | None:
    """Return an actionable failure when a scaffold field remains unfilled."""

    fields = [
        field
        for field in _SCAFFOLD_FIELDS[check_id]
        if _contains_scaffold_sentinel(_nested_declaration(cell.datasheet, field))
    ]
    if not fields:
        return None
    target = f"tasks/{cell.name}/conformance.json"
    joined = ", ".join(fields)
    return _fail(
        check_id,
        title,
        f"{check_id} FAIL: set {joined} in {target}; replace "
        f"{SCAFFOLD_SENTINEL!r} with measured evidence.",
        {"file": target, "fields": fields, "placeholder": SCAFFOLD_SENTINEL},
        gating=check_id not in NON_GATING_CHECKS,
    )


def _evaluation(cell: ConformanceCell) -> Mapping[str, Any]:
    return _mapping(cell.datasheet.get("evaluation"))


def _require_report(cell: ConformanceCell) -> None:
    """Raise the reason a report is unusable, preferring the recorded one."""

    if cell.multiseed_report is not None:
        return
    report_issue = next(
        (
            issue
            for issue in cell.load_issues
            if issue.startswith("Could not load multiseed report")
        ),
        None,
    )
    raise MissingReportEvidence(report_issue or "A multiseed report is required")


def _arm_result(
    cell: ConformanceCell, arm: str, split: str
) -> Mapping[str, Any]:
    _require_report(cell)
    try:
        result = cell.multiseed_report["results"][arm][split]
    except KeyError as exc:
        raise MissingReportEvidence(
            f"Missing report result for {arm}/{split}"
        ) from exc
    if not isinstance(result, Mapping):
        raise ValueError(f"Report result for {arm}/{split} must be an object")
    return result


def _arm_provenance(cell: ConformanceCell, arm: str) -> Mapping[str, Any]:
    """Return what the report records about the configuration behind one arm."""

    _require_report(cell)
    assert cell.multiseed_report is not None
    provenance = cell.multiseed_report.get("arm_provenance")
    if not isinstance(provenance, Mapping):
        raise MissingReportEvidence(
            "The report predates provenance recording: it carries no "
            "arm_provenance, so no arm can be tied to an extractor "
            "configuration"
        )
    entry = provenance.get(arm)
    if not isinstance(entry, Mapping):
        raise MissingReportEvidence(f"Missing arm provenance for {arm}")
    return entry


def _split_provenance(
    entry: Mapping[str, Any], arm: str, split: str
) -> Mapping[str, Any]:
    """Return the per-split provenance record of one arm."""

    record = _mapping(entry.get("splits")).get(split)
    if not isinstance(record, Mapping):
        raise MissingReportEvidence(f"Missing arm provenance for {arm}/{split}")
    return record


def _identity_mismatches(
    expected: Mapping[str, Any], observed: Mapping[str, Any]
) -> list[str]:
    """Name every configuration option two extractor identities disagree on."""

    return sorted(
        f"{key}={expected.get(key)!r} vs {observed.get(key)!r}"
        for key in set(expected) | set(observed)
        if expected.get(key) != observed.get(key)
    )


def _arrays_match_provenance(
    arm: str,
    split: str,
    result: Mapping[str, Any],
    seeds: Sequence[int],
    instance_counts: Sequence[int],
) -> None:
    """Tie an arm's recorded provenance to the arrays the gate bootstraps."""

    per_instance = result.get("per_instance_regret")
    if not isinstance(per_instance, list):
        raise UnauditableContrast(
            f"arm {arm!r} has no per_instance_regret array on split {split!r}"
        )
    if len(per_instance) != len(seeds):
        raise UnauditableContrast(
            f"arm {arm!r} reports {len(seeds)} seeds but {len(per_instance)} "
            f"per-instance regret groups on split {split!r}"
        )
    observed = [len(group) for group in per_instance]
    if observed != list(instance_counts):
        raise UnauditableContrast(
            f"arm {arm!r} records instance counts {list(instance_counts)} on split "
            f"{split!r} but its per-instance regret groups are sized {observed}"
        )


def _verify_paired_alignment(
    cell: ConformanceCell,
    left: str,
    right: str,
    split: str,
    *,
    left_result: Mapping[str, Any],
    right_result: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any], list[int], list[int], str]:
    """Verify two arms ran the same seeds, index-aligned to the same instances.

    Loading two arrays by name proves nothing about how they relate, so every
    paired contrast the gate takes -- currently a leakage probe against its
    reference arm (B11) -- first confirms from the report's own recorded
    provenance that both arms ran the same seeds over the same, identically
    ordered instances on the audited split. A caller layers whatever
    relationship is specific to its own pair, such as a leakage probe's
    wrapped model, on top of this shared alignment. Every mismatch raises
    :class:`UnauditableContrast` naming it, so the gate errors instead of
    reporting a contrast it cannot stand behind.

    Returns the two arms' provenance entries, their shared seeds and
    per-seed instance counts, and the instance id digest they agree on.
    """

    left_entry = _arm_provenance(cell, left)
    right_entry = _arm_provenance(cell, right)
    left_seeds = left_entry.get("seeds")
    right_seeds = right_entry.get("seeds")
    if not isinstance(left_seeds, list) or not left_seeds:
        raise UnauditableContrast(f"arm {left!r} records no seeds")
    if left_seeds != right_seeds:
        raise UnauditableContrast(
            f"arm {left!r} ran seeds {left_seeds} but arm {right!r} ran "
            f"{right_seeds}"
        )
    left_split = _split_provenance(left_entry, left, split)
    right_split = _split_provenance(right_entry, right, split)
    left_counts = left_split.get("instance_counts")
    right_counts = right_split.get("instance_counts")
    if not isinstance(left_counts, list) or not left_counts:
        raise UnauditableContrast(
            f"arm {left!r} records no instance counts on split {split!r}"
        )
    if left_counts != right_counts:
        raise UnauditableContrast(
            f"arm {left!r} scored {left_counts} instances per seed on split "
            f"{split!r} but arm {right!r} scored {right_counts}"
        )
    left_digest = left_split.get("instance_id_digest")
    right_digest = right_split.get("instance_id_digest")
    if not isinstance(left_digest, str) or not left_digest:
        raise UnauditableContrast(
            f"arm {left!r} records no instance id digest on split {split!r}"
        )
    if left_digest != right_digest:
        raise UnauditableContrast(
            f"arm {left!r} and arm {right!r} are not index-aligned on split "
            f"{split!r}: instance id digests {left_digest} and {right_digest} "
            "differ"
        )
    _arrays_match_provenance(left, split, left_result, left_seeds, left_counts)
    _arrays_match_provenance(right, split, right_result, right_seeds, right_counts)
    return left_entry, right_entry, list(left_seeds), list(left_counts), left_digest


def check_real_decision_maker(cell: ConformanceCell) -> CheckResult:
    check_id = "A1"
    title = "Real decision-maker"
    declaration = _mapping(cell.datasheet.get("decision_maker"))
    justification = declaration.get("justification")
    citation = declaration.get("citation")
    valid_justification = isinstance(justification, str) and bool(justification.strip())
    valid_citation = isinstance(citation, str) and bool(citation.strip())
    value = {
        "justification_characters": len(justification.strip())
        if isinstance(justification, str)
        else 0,
        "citation": citation if valid_citation else None,
    }
    explanation = (
        "Measured whether the datasheet declares a non-empty human "
        "decision-maker justification and citation."
    )
    if valid_justification and valid_citation:
        return _pass(check_id, title, explanation, value)
    return _fail(check_id, title, explanation, value)


def check_evaluation_mass(cell: ConformanceCell) -> CheckResult:
    check_id = "A2"
    title = "Enough evaluation mass"
    declaration = _mapping(cell.datasheet.get("evaluation_mass"))
    temporal = bool(cell.datasheet.get("temporal", False))
    required_kind = "rolling_origins" if temporal else "seeds"
    kind = declaration.get("kind")
    declared_minimum = declaration.get("minimum_decision_events_per_origin")
    decision_event_key = declaration.get("decision_event_key")
    explanation = (
        "Measured independent rolling origins/seeds and the smallest paired "
        "decision-event count in the declared evaluation arm."
    )
    if kind != required_kind or not isinstance(declared_minimum, int) or declared_minimum <= 0:
        return _fail(
            check_id,
            title,
            explanation,
            {
                "required_kind": required_kind,
                "declared_kind": kind,
                "declared_minimum_events": declared_minimum,
            },
        )
    measured = _mapping(cell.measurements.get("evaluation_mass"))
    if measured:
        count = measured.get("count")
        event_counts = measured.get("decision_events_per_origin")
    else:
        evaluation = _evaluation(cell)
        arm = evaluation.get("evaluated_arm")
        split = evaluation.get("split")
        try:
            if not isinstance(arm, str) or not isinstance(split, str):
                raise ValueError("evaluated_arm and split must be declared")
            result = _arm_result(cell, arm, split)
            per_instance = result["per_instance_regret"]
            if not isinstance(per_instance, list):
                raise ValueError("per_instance_regret must be grouped by seed/origin")
            report_seeds = cell.multiseed_report.get("seeds", [])  # type: ignore[union-attr]
            if decision_event_key is None:
                event_counts = [len(group) for group in per_instance]
            else:
                if not isinstance(decision_event_key, str) or not decision_event_key:
                    raise ValueError("decision_event_key must be a non-empty dotted path")
                event_counts = []
                for seed, regrets in zip(report_seeds, per_instance):
                    instances = cell.instances_for_seed(int(seed)).get(split, [])
                    if len(instances) != len(regrets):
                        raise ValueError(
                            f"seed/origin {seed} has {len(instances)} instances but "
                            f"{len(regrets)} recorded regrets"
                        )
                    event_counts.append(
                        len(
                            {
                                json.dumps(
                                    _nested_value(instance.to_dict(), decision_event_key),
                                    sort_keys=True,
                                    default=str,
                                )
                                for instance in instances
                            }
                        )
                    )
            count = len(report_seeds)
            if count != len(event_counts):
                raise ValueError("seed/origin count does not match grouped results")
        except (KeyError, TypeError, ValueError) as exc:
            return _fail(check_id, title, explanation, {"error": str(exc)})
    if not isinstance(count, int) or not isinstance(event_counts, list) or not event_counts:
        return _fail(
            check_id,
            title,
            explanation,
            {"count": count, "decision_events_per_origin": event_counts},
        )
    try:
        actual_minimum = min(int(value) for value in event_counts)
    except (TypeError, ValueError):
        return _fail(
            check_id, title, explanation, {"invalid_event_counts": event_counts}
        )
    value = {
        "kind": kind,
        "count": count,
        "threshold": 10,
        "minimum_decision_events": actual_minimum,
        "declared_minimum_decision_events": declared_minimum,
        "decision_event_key": decision_event_key,
    }
    if count >= 10 and actual_minimum >= declared_minimum:
        return _pass(check_id, title, explanation, value)
    return _fail(check_id, title, explanation, value)


def _expected_lognormal_profit(
    instance: Instance, solution: NewsvendorSolution
) -> float:
    parameters = sku_params(instance)
    targets = {
        str(target["sku_id"]): target
        for target in instance.uncertainty_targets.get("sku_targets", [])
    }
    if set(targets) != set(parameters) or set(solution.orders) != set(parameters):
        raise ValueError("Independent evaluator requires every SKU target and decision")
    total = 0.0
    for sku_id, quantity_raw in solution.orders.items():
        quantity = float(quantity_raw)
        quantiles = targets[sku_id].get("oracle_quantiles", {})
        q10 = float(quantiles["q10"])
        q50 = float(quantiles["q50"])
        q90 = float(quantiles["q90"])
        if not all(math.isfinite(value) and value > 0.0 for value in (q10, q50, q90)):
            raise ValueError("Analytic lognormal evaluation needs positive finite quantiles")
        if q10 > q50 or q50 > q90:
            raise ValueError("Analytic lognormal evaluation needs ordered quantiles")
        mu = math.log(q50)
        sigma = (math.log(q90) - math.log(q10)) / (Z90 - Z10)
        if quantity <= 0.0:
            expected_sold = 0.0
        elif sigma <= 1e-14:
            expected_sold = min(quantity, math.exp(mu))
        else:
            log_quantity = math.log(quantity)
            truncated_mean = math.exp(mu + 0.5 * sigma**2) * NORMAL.cdf(
                (log_quantity - mu - sigma**2) / sigma
            )
            expected_sold = truncated_mean + quantity * (
                1.0 - NORMAL.cdf((log_quantity - mu) / sigma)
            )
        item = parameters[sku_id]
        total += (
            float(item["sell_price"]) * expected_sold
            + float(item["salvage_value"]) * (quantity - expected_sold)
            - float(item["unit_cost"]) * quantity
        )
    return float(total)


def _newsvendor_trivial(instance: Instance, policy: str) -> NewsvendorSolution:
    parameters = sku_params(instance)
    if policy == "zero_order":
        orders = {sku_id: 0.0 for sku_id in parameters}
    elif policy == "equal_capacity":
        per_sku = float(instance.optimization_metadata["capacity"]) / len(parameters)
        orders = {sku_id: per_sku for sku_id in parameters}
    else:
        raise UnsupportedEvaluator(f"Unknown newsvendor trivial policy {policy!r}")
    return NewsvendorSolution(orders=orders, objective_value=float("nan"))


def _saa_solution(
    cell: ConformanceCell,
    instance: Instance,
    *,
    scenario_count: int,
    seed: int,
) -> NewsvendorSolution:
    key = (int(seed), instance.instance_id, int(scenario_count))
    cached = cell._solution_cache.get(key)
    if cached is None:
        cached = saa_oracle_solution(
            instance, n_scenarios=int(scenario_count), seed=int(seed)
        )
        cell._solution_cache[key] = cached
    return cached


def _act_wait_costs(
    instance: Instance, policy: str
) -> tuple[tuple[float, ...], float, float]:
    """Return oracle actions, oracle cost, and one trivial policy's cost."""

    parameters = sku_params(instance)
    targets = {
        str(target["sku_id"]): float(target["realized_risk_event"])
        for target in instance.uncertainty_targets.get("sku_targets", [])
    }
    if set(parameters) != set(targets):
        raise ValueError("Act/wait evaluator requires every item target")
    oracle_actions: list[float] = []
    oracle_total = 0.0
    trivial_total = 0.0
    for item_id in sorted(parameters):
        item = parameters[item_id]
        realized_event = targets[item_id]
        kwargs = {
            "patch_cost": float(item["patch_cost"]),
            "wait_cost": float(item.get("wait_cost", 0.0)),
            "loss_if_exploited": float(item["loss_if_exploited"]),
            "residual_loss_if_patched": float(
                item["residual_loss_if_patched"]
            ),
        }
        oracle_action = oracle_action_for_realization(
            realized_event=realized_event, **kwargs
        )
        if policy == "always_wait":
            trivial_action = 0.0
        elif policy == "always_act":
            trivial_action = 1.0
        else:
            raise UnsupportedEvaluator(f"Unknown act/wait trivial policy {policy!r}")
        oracle_actions.append(oracle_action)
        oracle_total += realized_cost_for_action(
            action=oracle_action, realized_event=realized_event, **kwargs
        )
        trivial_total += realized_cost_for_action(
            action=trivial_action, realized_event=realized_event, **kwargs
        )
    return tuple(oracle_actions), float(oracle_total), float(trivial_total)


def _portfolio_group_inputs(
    instances: Sequence[Instance],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Rebuild one portfolio day's realized returns and fixed parameters.

    The parameters come from
    :func:`textpredopt.structures.portfolio_inputs.portfolio_group_parameters`,
    the same builder the decision runner uses, so this evaluator audits the
    inputs the runner consumed rather than a second reading of them. That
    builder raises when the stored row, matrix, scalar and map representations
    of a day disagree, so a malformed day fails here instead of being scored.
    """

    if not instances:
        raise ValueError("A portfolio decision group cannot be empty")
    parameters = portfolio_group_parameters(instances)
    realized = portfolio_realized_returns(instances)
    if set(realized) != set(parameters["assets"]):
        raise ValueError("Portfolio group does not contain every covariance asset")
    parameters["covariance"] = np.asarray(parameters["covariance"]).tolist()
    return realized, parameters


def _knapsack_group_inputs(
    instances: Sequence[Instance], optimizer_config: Mapping[str, Any] | None
) -> tuple[dict[str, float], dict[str, Any]]:
    """Rebuild one coupled knapsack group's realized events and parameters.

    The assembly lives in
    :func:`textpredopt.structures.knapsack_inputs.knapsack_group_inputs`,
    which raises when an item is claimed twice, when a realized event is
    missing or is not an indicator, or when two stored copies of the budget
    fraction disagree. A malformed group therefore fails the gate rather than
    being scored.
    """

    inputs = knapsack_group_inputs(instances, optimizer_config)
    return dict(inputs.realized_events), inputs.structure_parameters()


def _knapsack_coupling_key(cell: ConformanceCell) -> str | None:
    """Return the metadata key the runner couples this cell's budget on.

    ``budget_knapsack`` reads ``coupling_key`` from the optimizer config and
    treats an absent or null key as "the whole split shares one budget", so
    the gate reads it from the same place. A cell that also declares
    ``evaluation_mass.decision_event_key`` is claiming that the same key names
    its decision event, and a disagreement between the two would let A2 count
    events the solve never separated, so it raises here instead.
    """

    declared_event_key = _mapping(cell.datasheet.get("evaluation_mass")).get(
        "decision_event_key"
    )
    declared = (
        declared_event_key.strip().split(".")[-1]
        if isinstance(declared_event_key, str) and declared_event_key.strip()
        else None
    )
    if cell.optimizer_config is None:
        return declared
    configured = cell.optimizer_config.get("coupling_key")
    runner_key = None if configured is None else str(configured)
    if declared is not None and declared != runner_key:
        raise ValueError(
            f"The cell declares decision_event_key {declared!r} but its "
            f"optimizer couples the knapsack budget on {runner_key!r}"
        )
    return runner_key


def _mnl_group_inputs(
    group: Sequence[Instance], optimizer_config: Mapping[str, Any] | None
) -> tuple[dict[str, float], dict[str, Any]]:
    """Rebuild one coupled MNL assortment group's realized weights and parameters.

    The assembly lives in
    :func:`textpredopt.structures.assortment_inputs.assortment_group_parameters`,
    the same builder the decision runner uses, so this evaluator audits the
    inputs the runner consumed rather than a second reading of them. That
    builder raises when a group's restated candidate list, cardinality or
    margin rate disagree between instances, or when the group's instances do
    not cover its declared candidate list exactly.
    """

    parameters = assortment_group_parameters(group, optimizer_config)
    realized = assortment_realized_attractions(group)
    if set(realized) != set(parameters["assets"]):
        raise ValueError(
            "Assortment group does not carry a realized attraction for "
            "every candidate product"
        )
    return realized, parameters


def _mnl_coupling_key(cell: ConformanceCell) -> str | None:
    """Return the metadata field the runner couples one assortment group on.

    ``mnl_assortment`` reads ``coupling_key`` from the optimizer config
    exactly as the continuous portfolio does: an absent key defaults to the
    literal field ``"coupling_key"``, and an explicit ``null`` couples the
    whole split into one group. A cell that also declares
    ``evaluation_mass.decision_event_key`` is claiming that dotted path names
    the same field, and a disagreement would let A2 count decision events the
    solve never separated, so it raises here instead of silently preferring
    one of the two.
    """

    declared_event_key = _mapping(cell.datasheet.get("evaluation_mass")).get(
        "decision_event_key"
    )
    declared = (
        declared_event_key.strip().split(".")[-1]
        if isinstance(declared_event_key, str) and declared_event_key.strip()
        else None
    )
    if cell.optimizer_config is None:
        return declared if declared is not None else "coupling_key"
    configured = cell.optimizer_config.get("coupling_key", "coupling_key")
    runner_key = None if configured is None else str(configured)
    if declared is not None and declared != runner_key:
        raise ValueError(
            f"The cell declares decision_event_key {declared!r} but its "
            f"optimizer couples the assortment on {runner_key!r}"
        )
    return runner_key


def _mnl_feasibility_violation(
    solution: MnlAssortmentSolution, parameters: Mapping[str, Any]
) -> float:
    """Return how far an assortment sits outside its cap and candidate set.

    The cardinality is recomputed here from the declared parameter rather than
    read off the solution's own ``cardinality`` field, so a solver that reports
    a cap of its own convenience cannot certify itself. Every product the plan
    decides is checked against the declared candidate list first, so a plan
    naming a product outside it fails loudly rather than being counted as
    zero offered.
    """

    products = {str(product) for product in parameters["assets"]}
    if set(solution.actions) != products:
        raise ValueError(
            "An assortment plan must decide every candidate product, and no "
            "other"
        )
    cardinality = int(round(float(parameters["cardinality"])))
    offered = 0
    integrality = 0.0
    for value in solution.actions.values():
        numeric = float(value)
        integrality = max(integrality, min(abs(numeric), abs(numeric - 1.0)))
        if numeric >= 0.5:
            offered += 1
    return float(max(max(0.0, offered - cardinality), integrality))


def _knapsack_trivial(
    policy: str, parameters: Mapping[str, Any], seed: int
) -> BudgetKnapsackSolution:
    """Return one declared knapsack floor under a fixed random draw.

    ``random_under_budget`` fills the budget from a permutation of the group's
    items. Seeding it with the evaluation seed makes A3, B7 and B8 score the
    same draw for the same group.
    """

    if policy not in KNAPSACK_TRIVIAL_POLICY_NAMES:
        raise UnsupportedEvaluator(f"Unknown knapsack trivial policy {policy!r}")
    return BudgetKnapsackStructure().trivial_policy(
        {**dict(parameters), "trivial_policy": policy, "random_seed": int(seed)}
    )


def _knapsack_feasibility_violation(
    solution: BudgetKnapsackSolution, parameters: Mapping[str, Any]
) -> float:
    """Return how far a patch plan sits outside the budget and the 0-1 set.

    The budget is recomputed here from the declared fraction and the group's
    total patch cost rather than read off the solution, so a solver that
    reports a budget of its own convenience cannot certify itself.
    """

    items = _mapping(parameters["sku_params"])
    if set(solution.actions) != set(items):
        raise ValueError("A knapsack plan must decide every item in its group")
    budget = float(parameters["budget_fraction"]) * sum(
        float(item["patch_cost"]) for item in items.values()
    )
    spent = 0.0
    integrality = 0.0
    for item_id, action in solution.actions.items():
        value = float(action)
        integrality = max(integrality, abs(value - round(value)))
        if value >= 0.5:
            spent += float(items[item_id]["patch_cost"])
    return float(
        max(
            max(0.0, spent - budget),
            integrality,
            abs(spent - float(solution.patch_cost)),
        )
    )


def _knapsack_attainable_realized_objective(
    realized: Mapping[str, float], parameters: Mapping[str, Any]
) -> float:
    """Return the largest realized objective the budget could have bought.

    This recomputes the true budget-feasible optimum by a second, independent
    route rather than by calling :meth:`BudgetKnapsackStructure.oracle`
    directly, so a future regression in the declared oracle -- for example a
    reversion to ranking by gross avoided loss instead of net value -- shows
    up here as a shortfall rather than being invisible because both sides of
    the comparison share the same bug.

    Each item's already-fully-netted realized contribution (the same
    quantity :func:`net_value_if_patched` computes from the realized event)
    is folded into a per-item ``loss_if_exploited`` and floored at zero, since
    a negative contribution can never help a maximizer and floors compare
    exactly to omitting the item. ``wait_cost`` is set equal to ``patch_cost``
    so that :func:`solve_budget_knapsack`'s own net-value formula -- which
    would otherwise subtract the patch cost a second time, once here and once
    inside the solver -- adds it back and leaves the pre-netted value intact.
    ``residual_loss_if_patched`` is zero because the residual term is already
    folded into the pre-netted value too.
    """

    items = _mapping(parameters["sku_params"])
    net_surrogate: dict[str, dict[str, Any]] = {}
    for item_id, item in items.items():
        event = float(realized[item_id])
        net = (
            float(item.get("wait_cost", 0.0))
            + event * float(item["loss_if_exploited"])
            - float(item["patch_cost"])
            - event * float(item["residual_loss_if_patched"])
        )
        patch_cost = float(item["patch_cost"])
        net_surrogate[item_id] = {
            "patch_cost": patch_cost,
            "wait_cost": patch_cost,
            "loss_if_exploited": max(net, 0.0),
            "residual_loss_if_patched": 0.0,
        }
    solution = solve_budget_knapsack(
        sku_params=net_surrogate,
        predicted_probabilities={item_id: 1.0 for item_id in net_surrogate},
        budget_fraction=float(parameters["budget_fraction"]),
        cost_precision=int(parameters["cost_precision"]),
    )
    return float(solution.objective_value)


def _portfolio_attainable_realized_objective(
    realized: Mapping[str, float], parameters: Mapping[str, Any]
) -> float:
    """Return the largest realized objective the convex program can attain.

    Solves the identical convex program a second time, on the realized
    returns, by calling :func:`solve_mean_variance_portfolio` directly rather
    than through :meth:`MeanVariancePortfolioStructure.oracle`. The problem is
    a concave maximization over a convex feasible region (a simplex
    intersected with box bounds), so any two feasible points that attain the
    program's optimal value are both globally optimal -- there is no local
    optimum for a corrupted or short-circuited oracle path to land on instead.
    Calling the solver again independently of ``oracle`` therefore catches a
    future regression in that method (for example, one that stops calling the
    solver at all) even though it shares the same CVXPY/CLARABEL solve the
    declared oracle itself uses, and it cannot catch a defect inside that
    shared solve. See the certificate note in
    :mod:`textpredopt.structures.mean_variance_portfolio` for what this
    does and does not establish.
    """

    solution = solve_mean_variance_portfolio(realized, parameters)
    return portfolio_objective(solution.weights, realized, parameters)


def _decision_evidence(cell: ConformanceCell) -> Mapping[str, Any]:
    supplied = _mapping(cell.measurements.get("non_degenerate_decision"))
    if supplied:
        return supplied
    if cell.structure not in INDEPENDENTLY_EVALUATED_STRUCTURES:
        raise UnsupportedEvaluator(
            f"No independent non-degeneracy evaluator for {cell.structure!r}"
        )
    declaration = _mapping(cell.datasheet.get("non_degenerate_decision"))
    seeds = declaration.get("evaluation_seeds")
    split = declaration.get("split")
    scenario_count = declaration.get("oracle_scenario_count")
    policies = declaration.get("trivial_policies")
    if (
        not isinstance(seeds, list)
        or not seeds
        or not isinstance(split, str)
        or not isinstance(policies, list)
        or not policies
    ):
        raise ValueError("Incomplete non_degenerate_decision declaration")
    if cell.structure == "newsvendor_capacitated" and (
        not isinstance(scenario_count, int) or scenario_count <= 0
    ):
        raise ValueError("A positive oracle_scenario_count is required")
    actions: list[Any] = []
    margins: dict[str, list[list[float]]] = {
        str(policy): [] for policy in policies
    }
    for seed_raw in seeds:
        seed = int(seed_raw)
        instances = cell.instances_for_seed(seed).get(split, [])
        if not instances:
            raise ValueError(f"No instances for {split} at seed {seed}")
        seed_margins = {str(policy): [] for policy in policies}
        if cell.structure == "mean_variance_portfolio":
            coupling_key = str(
                _mapping(cell.datasheet.get("evaluation_mass")).get(
                    "decision_event_key", "optimization_metadata.coupling_key"
                )
            ).split(".")[-1]
            groups = coupled_instance_groups(instances, coupling_key)
        elif cell.structure == "budget_knapsack":
            groups = coupled_instance_groups(instances, _knapsack_coupling_key(cell))
        elif cell.structure == "mnl_assortment":
            groups = coupled_instance_groups(instances, _mnl_coupling_key(cell))
        else:
            groups = [[instance] for instance in instances]
        for group in groups:
            instance = group[0]
            if cell.structure == "newsvendor_capacitated":
                oracle = _saa_solution(
                    cell, instance, scenario_count=scenario_count, seed=seed
                )
                actions.append(
                    tuple(
                        sorted(
                            sku_id
                            for sku_id, value in oracle.orders.items()
                            if value > 1e-9
                        )
                    )
                )
                oracle_value = _expected_lognormal_profit(instance, oracle)
                for policy in policies:
                    trivial = _newsvendor_trivial(instance, str(policy))
                    seed_margins[str(policy)].append(
                        oracle_value
                        - _expected_lognormal_profit(instance, trivial)
                    )
            elif cell.structure == "threshold_act_wait":
                first_actions: tuple[float, ...] | None = None
                for policy in policies:
                    oracle_actions, oracle_cost, trivial_cost = _act_wait_costs(
                        instance, str(policy)
                    )
                    first_actions = oracle_actions
                    seed_margins[str(policy)].append(trivial_cost - oracle_cost)
                if first_actions is None:
                    raise ValueError("At least one act/wait trivial policy is required")
                actions.append(first_actions)
            elif cell.structure == "budget_knapsack":
                structure = BudgetKnapsackStructure()
                realized, parameters = _knapsack_group_inputs(
                    group, cell.optimizer_config
                )
                oracle = structure.oracle(realized, parameters)
                actions.append(
                    tuple(
                        sorted(
                            item_id
                            for item_id, value in oracle.actions.items()
                            if float(value) >= 0.5
                        )
                    )
                )
                oracle_value = structure.realized_objective(
                    oracle, realized, parameters
                )
                for policy in policies:
                    trivial = _knapsack_trivial(str(policy), parameters, seed)
                    seed_margins[str(policy)].append(
                        oracle_value
                        - structure.realized_objective(trivial, realized, parameters)
                    )
            elif cell.structure == "mnl_assortment":
                structure = MnlAssortmentStructure()
                realized, parameters = _mnl_group_inputs(group, cell.optimizer_config)
                oracle = structure.oracle(realized, parameters)
                actions.append(tuple(sorted(oracle.assortment)))
                oracle_value = structure.realized_objective(
                    oracle, realized, parameters
                )
                available = structure.trivial_policies(
                    {**parameters, "random_seed": seed}
                )
                for policy in policies:
                    name = str(policy)
                    if name not in available:
                        raise UnsupportedEvaluator(
                            f"Unknown assortment trivial policy {name!r}"
                        )
                    trivial_value = structure.realized_objective(
                        available[name], realized, parameters
                    )
                    seed_margins[name].append(oracle_value - trivial_value)
            else:
                structure = MeanVariancePortfolioStructure()
                realized, parameters = _portfolio_group_inputs(group)
                oracle = structure.oracle(realized, parameters)
                actions.append(
                    tuple(round(float(oracle.weights[asset]), 8) for asset in parameters["assets"])
                )
                oracle_value = structure.realized_objective(
                    oracle, realized, parameters
                )
                available = structure.trivial_policies(parameters)
                for policy in policies:
                    name = str(policy)
                    if name not in available:
                        raise UnsupportedEvaluator(
                            f"Unknown portfolio trivial policy {name!r}"
                        )
                    trivial_value = structure.realized_objective(
                        available[name], realized, parameters
                    )
                    seed_margins[name].append(oracle_value - trivial_value)
        for policy in policies:
            margins[str(policy)].append(seed_margins[str(policy)])
    return {"oracle_actions": actions, "trivial_policy_margins": margins}


def check_non_degenerate_decision(cell: ConformanceCell) -> CheckResult:
    check_id = "A3"
    title = "Non-degenerate decision"
    explanation = (
        "Measured distinct oracle action signatures and paired independent-objective "
        "advantages over every declared trivial policy."
    )
    try:
        evidence = _decision_evidence(cell)
        actions = evidence.get("oracle_actions")
        margins = evidence.get("trivial_policy_margins")
        if not isinstance(actions, list) or not actions:
            raise ValueError("oracle_actions must be a non-empty list")
        if not isinstance(margins, Mapping) or not margins:
            raise ValueError("At least one trivial policy is required")
        unique_actions = len(
            {json.dumps(action, sort_keys=True, default=str) for action in actions}
        )
        intervals = {
            str(policy): paired_bootstrap_interval(
                values, n_bootstrap=BOOTSTRAP_SAMPLES, seed=3100 + index
            )
            for index, (policy, values) in enumerate(sorted(margins.items()))
        }
    except UnsupportedEvaluator as exc:
        return _skip(check_id, title, explanation, None, str(exc))
    except (KeyError, TypeError, ValueError) as exc:
        return _fail(check_id, title, explanation, {"error": str(exc)})
    value = {
        "oracle_instances": len(actions),
        "distinct_action_signatures": unique_actions,
        "trivial_policy_advantages": {
            policy: interval.to_dict() for policy, interval in intervals.items()
        },
    }
    passes = unique_actions > 1 and all(
        interval.excludes_zero_above for interval in intervals.values()
    )
    return (
        _pass(check_id, title, explanation, value)
        if passes
        else _fail(check_id, title, explanation, value)
    )


def _declared_arm(cell: ConformanceCell, *names: str) -> str | None:
    """Return the first non-empty declared arm id among ``names``."""

    evaluation = _evaluation(cell)
    for name in names:
        value = evaluation.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def declared_realizations(cell: ConformanceCell) -> dict[int | None, dict[str, list[Instance]]]:
    """Return every data realization the cell declares, keyed by its seed.

    A cell that declares ten rolling origins is making a claim about ten
    realizations, not about whichever one the experiment config happens to
    build first. B5 and B6 read this so their verdicts cover every origin the
    cell stands behind. The base realization is returned under ``None`` when a
    cell declares no seeds at all, which keeps a purely in-memory fixture
    auditable.
    """

    seeds: set[int] = set()
    for section in ("non_degenerate_decision", "oracle_ceiling"):
        declared = _mapping(cell.datasheet.get(section)).get("evaluation_seeds")
        if isinstance(declared, list):
            seeds.update(
                int(value)
                for value in declared
                if isinstance(value, int) and not isinstance(value, bool)
            )
    realizations: dict[int | None, dict[str, list[Instance]]] = {}
    for seed in sorted(seeds):
        try:
            realizations[seed] = cell.instances_for_seed(seed)
        except (KeyError, RuntimeError, TypeError):
            continue
    if not realizations and cell.instances_by_split:
        realizations[None] = cell.instances_by_split
    return realizations


def _observed_feature_names(cell: ConformanceCell) -> list[str]:
    supplied = cell.measurements.get("feature_names")
    if isinstance(supplied, list):
        return sorted({str(name) for name in supplied})
    realizations = declared_realizations(cell)
    if not realizations:
        raise ValueError("No instances are available for feature discovery")
    if cell.evaluated_extractor_config is None:
        raise ValueError("No evaluated extractor config is available")
    extractor_type = str(cell.evaluated_extractor_config.get("extractor", ""))
    cache_store = (
        open_extraction_cache("read", None)
        if extractor_type in CACHED_EXTRACTOR_TYPES
        else None
    )
    feature_section = _mapping(cell.datasheet.get("feature_provenance"))
    observed: set[str] = set()
    for instances_by_split in realizations.values():
        train = instances_by_split.get("train", [])
        if not train:
            raise ValueError("Feature discovery requires a non-empty train split")
        extractor = build_extractor(
            cell.evaluated_extractor_config, cache_store=cache_store
        )
        extractor.fit(train)
        all_instances = [
            instance
            for split_instances in instances_by_split.values()
            for instance in split_instances
        ]
        extractions = extractor.extract_all(all_instances)
        table, _ = build_feature_table(
            all_instances,
            extractions,
            interactions=bool(feature_section.get("interactions", False)),
        )
        observed.update(table.feature_names)
    return sorted(observed)


#: Timing states a B5 feature-provenance rule may declare.
#:
#: ``as_of_anchor`` asserts the feature was observable at the decision anchor
#: and passes. ``as_of_snapshot`` admits the feature came from a snapshot taken
#: after the anchor and always fails. ``as_of_declared_window`` covers upstream
#: corpora that assign text to a date window without recording when the text was
#: authored: the assignment is declared, the authoring time is unverifiable, and
#: the cell must say so in ``declaration``. It neither passes silently nor fails.
FEATURE_TIMINGS = ("as_of_anchor", "as_of_snapshot", "as_of_declared_window")


def check_feature_provenance(cell: ConformanceCell) -> CheckResult:
    check_id = "B5"
    title = "No snapshot-derived features"
    explanation = (
        "Enumerated actual model-input features and matched each to an exact or "
        "prefix provenance declaration, rejecting snapshot timing and recording "
        "declared-window timing."
    )
    section = _mapping(cell.datasheet.get("feature_provenance"))
    manifest = section.get("features")
    if not isinstance(manifest, list) or not manifest:
        return _fail(check_id, title, explanation, {"manifest_entries": 0})
    malformed: list[int] = []
    snapshot_entries: list[str] = []
    declared_entries: list[dict[str, str]] = []
    declarations_by_pattern: dict[str, str] = {}
    rules: list[tuple[str, str, str]] = []
    for index, raw_entry in enumerate(manifest):
        entry = _mapping(raw_entry)
        exact = entry.get("feature")
        prefix = entry.get("prefix")
        timing = entry.get("timing")
        declaration = entry.get("declaration")
        names_one_pattern = (
            isinstance(exact, str) and exact and prefix is None
        ) or (isinstance(prefix, str) and prefix and exact is None)
        # A declared-window rule is only meaningful with the declaration text it
        # asks a reader to accept, so an empty declaration is malformed.
        declaration_ok = timing != "as_of_declared_window" or (
            isinstance(declaration, str) and declaration.strip()
        )
        if names_one_pattern and timing in FEATURE_TIMINGS and declaration_ok:
            kind = "exact" if exact is not None else "prefix"
            pattern = str(exact if exact is not None else prefix)
            rules.append((kind, pattern, str(timing)))
            if timing == "as_of_snapshot":
                snapshot_entries.append(pattern)
            elif timing == "as_of_declared_window":
                text = str(declaration).strip()
                declared_entries.append({"pattern": pattern, "declaration": text})
                declarations_by_pattern[pattern] = text
        else:
            malformed.append(index)
    try:
        observed = _observed_feature_names(cell)
    except (TypeError, ValueError, RuntimeError) as exc:
        return _fail(
            check_id,
            title,
            explanation,
            {"error": str(exc), "snapshot_entries": snapshot_entries},
        )
    missing = []
    observed_snapshot = []
    observed_declared = []
    for feature in observed:
        matching = [
            (pattern, timing)
            for kind, pattern, timing in rules
            if (feature == pattern if kind == "exact" else feature.startswith(pattern))
        ]
        if not matching:
            missing.append(feature)
            continue
        if any(timing == "as_of_snapshot" for _pattern, timing in matching):
            observed_snapshot.append(feature)
        if any(timing == "as_of_declared_window" for _pattern, timing in matching):
            observed_declared.append(feature)
    value = {
        "observed_feature_count": len(observed),
        "manifest_rule_count": len(rules),
        "missing_features": missing,
        "snapshot_manifest_entries": snapshot_entries,
        "observed_snapshot_features": observed_snapshot,
        "declared_window_entries": declared_entries,
        "observed_declared_window_features": observed_declared,
        "malformed_manifest_entries": malformed,
    }
    if missing or snapshot_entries or malformed:
        return _fail(check_id, title, explanation, value)
    if declared_entries:
        return _declared(
            check_id,
            title,
            explanation,
            value,
            "; ".join(
                f"{entry['pattern']}: {entry['declaration']}"
                for entry in declared_entries
            ),
        )
    return _pass(check_id, title, explanation, value)


def _nested_value(payload: Mapping[str, Any], dotted_name: str) -> Any:
    value: Any = payload
    for part in dotted_name.split("."):
        if not isinstance(value, Mapping) or part not in value:
            raise KeyError(dotted_name)
        value = value[part]
    return value


#: Split semantics that assert a split shares the in-distribution evaluation
#: window rather than following it in time.
IN_DISTRIBUTION_SEMANTIC = "test_id"


def _mislabelled_split_semantics(
    cell: ConformanceCell,
    instances_by_split: Mapping[str, list[Instance]] | None = None,
) -> list[dict[str, Any]]:
    """Return splits whose declared semantic contradicts their anchor dates.

    A cell declares, per split, what kind of evaluation it is: ``test_id`` for
    the in-distribution window, ``test_future`` for a later one.  A split
    claiming ``test_id`` semantics has to actually sit in the ``test_id``
    window; if its anchors fall wholly after it, the split is a further time
    shift wearing an in-distribution name, and every contrast reported on it
    means something other than what its name says.

    This is exactly the contradiction the two declarations can already express
    on their own -- a split named in ``split_integrity.ordered_splits`` after
    ``test_id`` is being declared a later block -- so the check reads them
    against each other rather than trusting either.
    """

    if instances_by_split is None:
        instances_by_split = cell.instances_by_split
    config = cell.dataset_config or {}
    semantics = _mapping(config.get("split_semantics"))
    if not semantics:
        return []
    anchor_feature = _mapping(cell.datasheet.get("split_integrity")).get(
        "anchor_date_feature"
    )

    def window(split: str) -> tuple[date, date] | None:
        instances = instances_by_split.get(split) or []
        dates = []
        for instance in instances:
            try:
                dates.append(
                    date.fromisoformat(
                        str(_nested_value(instance.to_dict(), anchor_feature))
                    )
                )
            except (KeyError, TypeError, ValueError):
                return None
        return (min(dates), max(dates)) if dates else None

    offenders: list[dict[str, Any]] = []

    # The config declares a semantic; the materializer stamps one into every
    # instance. Correcting only the config leaves the data asserting the
    # opposite, which is how this went unnoticed the first time.
    for split, instances in instances_by_split.items():
        declared = semantics.get(split)
        stamped: set[str | None] = set()
        for instance in instances:
            context = instance.structured_covariates.get("context")
            value = context.get("split_semantic") if isinstance(context, Mapping) else None
            stamped.add(None if value is None else str(value))
        if declared is None or not instances:
            continue
        # A missing stamp is not a pass. A split where some instances declare a
        # semantic and others declare none cannot be audited at all, and
        # skipping it is how a partially regenerated split would slip through.
        if stamped != {str(declared)}:
            offenders.append(
                {
                    "split": str(split),
                    "declared_semantic": str(declared),
                    "stamped_semantics": sorted(
                        "<missing>" if value is None else value for value in stamped
                    ),
                    "reason": (
                        "the materialized instances carry a different semantic than "
                        "the dataset config declares; regenerate the split or fix "
                        "the declaration so the two agree"
                    ),
                }
            )
    # The window comparison needs a `test_id` split to compare against and an
    # anchor feature to read; the stamp comparison above needs neither, so it
    # runs for every cell.
    if not isinstance(anchor_feature, str) or not anchor_feature:
        return offenders
    if IN_DISTRIBUTION_SEMANTIC not in instances_by_split:
        return offenders
    reference = window(IN_DISTRIBUTION_SEMANTIC)
    if reference is None:
        return offenders
    for split, declared in semantics.items():
        if split == IN_DISTRIBUTION_SEMANTIC or declared != IN_DISTRIBUTION_SEMANTIC:
            continue
        observed = window(str(split))
        if observed is None:
            continue
        if observed[0] > reference[1] or observed[1] < reference[0]:
            offenders.append(
                {
                    "split": str(split),
                    "declared_semantic": IN_DISTRIBUTION_SEMANTIC,
                    "anchor_range": [observed[0].isoformat(), observed[1].isoformat()],
                    "test_id_range": [reference[0].isoformat(), reference[1].isoformat()],
                    "reason": (
                        "anchors do not overlap the test_id window, so this split "
                        "is a further time shift rather than an in-distribution one"
                    ),
                }
            )
    return offenders


def _portfolio_history_violations(
    cell: ConformanceCell,
    instances_by_split: Mapping[str, list[Instance]] | None = None,
) -> list[dict[str, str]]:
    """Return portfolio covariance windows that are not strictly pre-anchor."""

    if cell.structure != "mean_variance_portfolio":
        return []
    if instances_by_split is None:
        instances_by_split = cell.instances_by_split
    offenders: list[dict[str, str]] = []
    for split, instances in instances_by_split.items():
        for instance in instances:
            metadata = instance.optimization_metadata
            try:
                covariance_end = date.fromisoformat(str(metadata["covariance_end_date"]))
                anchor = date.fromisoformat(str(metadata["anchor_date"]))
                target = date.fromisoformat(str(metadata["target_date"]))
                observations = int(metadata["covariance_observations"])
            except (KeyError, TypeError, ValueError) as exc:
                offenders.append(
                    {
                        "split": split,
                        "instance_id": instance.instance_id,
                        "reason": f"invalid covariance provenance: {exc}",
                    }
                )
                continue
            if observations < 2 or covariance_end >= anchor or anchor >= target:
                offenders.append(
                    {
                        "split": split,
                        "instance_id": instance.instance_id,
                        "covariance_end_date": covariance_end.isoformat(),
                        "anchor_date": anchor.isoformat(),
                        "target_date": target.isoformat(),
                        "reason": (
                            "covariance must use at least two observations ending "
                            "strictly before the pre-target anchor"
                        ),
                    }
                )
    return offenders


def _covariance_cutoff(instances_by_split: Mapping[str, list[Instance]]) -> dict[str, Any]:
    """Return how far one origin's covariance windows close before their anchors.

    The rule is per instance: each decision's covariance window must end before
    that decision's own anchor. Comparing the origin's latest window end with
    its earliest anchor would compare two different decisions and read as a
    violation on any origin that spans more than a day, so the margin reported
    here is the smallest gap any single instance shows.
    """

    ends: list[date] = []
    anchors: list[date] = []
    margins: list[int] = []
    for instances in instances_by_split.values():
        for instance in instances:
            metadata = instance.optimization_metadata
            try:
                end = date.fromisoformat(str(metadata["covariance_end_date"]))
                anchor = date.fromisoformat(str(metadata["anchor_date"]))
            except (KeyError, TypeError, ValueError):
                continue
            ends.append(end)
            anchors.append(anchor)
            margins.append((anchor - end).days)
    if not margins:
        return {}
    return {
        "instances": len(margins),
        "covariance_end_dates": [min(ends).isoformat(), max(ends).isoformat()],
        "anchor_dates": [min(anchors).isoformat(), max(anchors).isoformat()],
        "minimum_anchor_minus_covariance_end_days": min(margins),
        "strictly_pre_anchor": min(margins) > 0,
    }


def _split_integrity_for_realization(
    cell: ConformanceCell, instances_by_split: Mapping[str, list[Instance]]
) -> dict[str, Any]:
    """Measure one data realization's split integrity."""

    id_sets = {
        split: {instance.instance_id for instance in instances}
        for split, instances in instances_by_split.items()
    }
    duplicate_ids = sorted(
        {
            instance_id
            for left_index, left in enumerate(id_sets)
            for right in list(id_sets)[left_index + 1 :]
            for instance_id in id_sets[left] & id_sets[right]
        }
    )
    temporal = bool(cell.datasheet.get("temporal", False))
    ranges: dict[str, Any] = {}
    ordering_ok = True
    error: str | None = None
    if temporal:
        declaration = _mapping(cell.datasheet.get("split_integrity"))
        ordered_splits = declaration.get("ordered_splits")
        anchor_feature = declaration.get("anchor_date_feature")
        if not isinstance(ordered_splits, list) or len(ordered_splits) < 2:
            error = "Temporal cells must declare at least two ordered_splits"
        elif not isinstance(anchor_feature, str) or not anchor_feature:
            error = "Temporal cells must declare anchor_date_feature"
        else:
            parsed_ranges: dict[str, tuple[date, date]] = {}
            try:
                for split in ordered_splits:
                    instances = instances_by_split[str(split)]
                    dates = [
                        date.fromisoformat(
                            str(_nested_value(instance.to_dict(), anchor_feature))
                        )
                        for instance in instances
                    ]
                    if not dates:
                        raise ValueError(f"Temporal split {split} is empty")
                    parsed_ranges[str(split)] = (min(dates), max(dates))
                    ranges[str(split)] = [min(dates).isoformat(), max(dates).isoformat()]
                ordering_ok = all(
                    parsed_ranges[str(left)][1] < parsed_ranges[str(right)][0]
                    for left, right in zip(ordered_splits[:-1], ordered_splits[1:])
                )
            except (KeyError, TypeError, ValueError) as exc:
                error = str(exc)
                ordering_ok = False
    else:
        ranges = {"anchor_dates": "not applicable (non-temporal cell)"}
    return {
        "split_sizes": {
            split: len(instances) for split, instances in instances_by_split.items()
        },
        "duplicate_instance_ids": duplicate_ids,
        "anchor_date_ranges": ranges,
        "ordered": ordering_ok if temporal else None,
        "mislabelled_split_semantics": _mislabelled_split_semantics(
            cell, instances_by_split
        ),
        "portfolio_history_violations": _portfolio_history_violations(
            cell, instances_by_split
        ),
        "covariance_cutoff": _covariance_cutoff(instances_by_split),
        "error": error,
    }


def check_split_integrity(cell: ConformanceCell) -> CheckResult:
    check_id = "B6"
    title = "Split integrity"
    explanation = (
        "Measured cross-split instance-id overlap and, for temporal cells, "
        "ordered non-overlapping anchor-date ranges, on every data realization "
        "the cell declares rather than on the first one built."
    )
    realizations = declared_realizations(cell)
    if not realizations:
        return _fail(
            check_id,
            title,
            explanation,
            {"error": "No materialized instances are available"},
        )
    by_origin = {
        ("base" if seed is None else str(seed)): _split_integrity_for_realization(
            cell, instances_by_split
        )
        for seed, instances_by_split in realizations.items()
    }
    duplicate_ids = sorted(
        {
            instance_id
            for record in by_origin.values()
            for instance_id in record["duplicate_instance_ids"]
        }
    )
    mislabelled = [
        offender
        for record in by_origin.values()
        for offender in record["mislabelled_split_semantics"]
    ]
    portfolio_history_violations = [
        offender
        for record in by_origin.values()
        for offender in record["portfolio_history_violations"]
    ]
    errors = {
        origin: record["error"]
        for origin, record in by_origin.items()
        if record["error"] is not None
    }
    ordering_flags = [record["ordered"] for record in by_origin.values()]
    ordering_ok = all(flag is not False for flag in ordering_flags)
    first = next(iter(by_origin.values()))
    value = {
        "origins_audited": len(by_origin),
        "audited_origins": sorted(by_origin),
        "split_sizes": first["split_sizes"],
        "duplicate_instance_ids": duplicate_ids,
        "anchor_date_ranges": first["anchor_date_ranges"],
        "anchor_date_ranges_by_origin": {
            origin: record["anchor_date_ranges"] for origin, record in by_origin.items()
        },
        "ordered": ordering_ok if bool(cell.datasheet.get("temporal", False)) else None,
        "mislabelled_split_semantics": mislabelled,
        "portfolio_history_violations": portfolio_history_violations,
        "covariance_cutoff_by_origin": {
            origin: record["covariance_cutoff"]
            for origin, record in by_origin.items()
            if record["covariance_cutoff"]
        },
    }
    if errors:
        value["error"] = "; ".join(
            f"{origin}: {message}" for origin, message in sorted(errors.items())
        )
    passes = (
        not duplicate_ids
        and not errors
        and ordering_ok
        and not mislabelled
        and not portfolio_history_violations
    )
    return (
        _pass(check_id, title, explanation, value)
        if passes
        else _fail(check_id, title, explanation, value)
    )


def _newsvendor_realized_value(
    instance: Instance, solution: NewsvendorSolution
) -> float:
    parameters = sku_params(instance)
    realized = realized_demand_by_instance(instance)
    return float(
        sum(
            realized_profit(
                quantity,
                realized_demand=realized[sku_id],
                sell_price=float(parameters[sku_id]["sell_price"]),
                unit_cost=float(parameters[sku_id]["unit_cost"]),
                salvage_value=float(parameters[sku_id]["salvage_value"]),
            )
            for sku_id, quantity in solution.orders.items()
        )
    )


def _document_unit_labels(
    cell: ConformanceCell,
    result: Mapping[str, Any],
    split: str,
    seeds: Sequence[int],
    observation_counts: Sequence[int],
) -> list[list[str]] | None:
    """Return the document group of every observation a contrast will resample.

    A report written after this field existed carries the groups itself. An
    older report does not, so the instances are rebuilt under the same seeds
    and the groups are recomputed from their text. Either way the caller gets
    one label per observation, or ``None`` when the observations are not
    instances and no per-observation group exists.
    """

    recorded = report_unit_labels(result, observation_counts)
    if recorded is not None:
        return recorded
    return aligned_unit_labels(cell, split, seeds, observation_counts)


def _floor_evidence(cell: ConformanceCell) -> Mapping[str, Any]:
    supplied = _mapping(cell.measurements.get("beats_floors"))
    if supplied:
        return supplied
    evaluation = _evaluation(cell)
    arm = evaluation.get("evaluated_arm")
    split = evaluation.get("split")
    trivial_policies = evaluation.get("trivial_policies")
    source_baselines = evaluation.get("source_baselines", [])
    if (
        not isinstance(arm, str)
        or not isinstance(split, str)
        or not isinstance(trivial_policies, list)
        or not trivial_policies
        or not isinstance(source_baselines, list)
    ):
        raise ValueError("Incomplete evaluated-arm floor declaration")
    arm_result = _arm_result(cell, arm, split)
    arm_regrets = arm_result["per_instance_regret"]
    if not isinstance(arm_regrets, list):
        raise ValueError("Evaluated-arm regret must be grouped")
    seeds = cell.multiseed_report.get("seeds", []) if cell.multiseed_report else []
    if len(seeds) != len(arm_regrets):
        raise ValueError("Evaluated-arm seed groups do not align with report seeds")
    margins: dict[str, Any] = {}
    if cell.structure not in INDEPENDENTLY_EVALUATED_STRUCTURES:
        raise UnsupportedEvaluator(
            f"No realized trivial-policy evaluator for {cell.structure!r}"
        )
    scenario_count_raw = _mapping(
        cell.datasheet.get("non_degenerate_decision")
    ).get("oracle_scenario_count", 0)
    scenario_count = (
        int(scenario_count_raw) if scenario_count_raw is not None else 0
    )
    if cell.structure == "newsvendor_capacitated" and scenario_count <= 0:
        raise ValueError("oracle_scenario_count must be declared")
    for policy_raw in trivial_policies:
        policy = str(policy_raw)
        policy_groups: list[list[float]] = []
        for seed_raw, seed_arm_regrets in zip(seeds, arm_regrets):
            seed = int(seed_raw)
            instances = cell.instances_for_seed(seed).get(split, [])
            if len(instances) != len(seed_arm_regrets):
                raise ValueError(f"Instance alignment failed for seed {seed}")
            group = []
            if cell.structure == "mean_variance_portfolio":
                coupling_key = str(
                    _mapping(cell.datasheet.get("evaluation_mass")).get(
                        "decision_event_key", "optimization_metadata.coupling_key"
                    )
                ).split(".")[-1]
                instance_groups = coupled_instance_groups(instances, coupling_key)
                regret_by_id = {
                    instance.instance_id: float(regret)
                    for instance, regret in zip(instances, seed_arm_regrets)
                }
                structure = MeanVariancePortfolioStructure()
                for portfolio_instances in instance_groups:
                    recorded = [
                        regret_by_id[instance.instance_id]
                        for instance in portfolio_instances
                    ]
                    if not np.allclose(recorded, recorded[0], atol=1e-9, rtol=0.0):
                        raise ValueError(
                            "A portfolio day's instance records must carry one "
                            "shared group regret"
                        )
                    realized, parameters = _portfolio_group_inputs(portfolio_instances)
                    oracle = structure.oracle(realized, parameters)
                    available = structure.trivial_policies(parameters)
                    if policy not in available:
                        raise UnsupportedEvaluator(
                            f"Unknown portfolio trivial policy {policy!r}"
                        )
                    oracle_value = structure.realized_objective(
                        oracle, realized, parameters
                    )
                    trivial_value = structure.realized_objective(
                        available[policy], realized, parameters
                    )
                    trivial_regret = oracle_value - trivial_value
                    group.append(float(trivial_regret - recorded[0]))
                policy_groups.append(group)
                continue
            if cell.structure == "budget_knapsack":
                structure = BudgetKnapsackStructure()
                regret_by_id = {
                    instance.instance_id: float(regret)
                    for instance, regret in zip(instances, seed_arm_regrets)
                }
                if len(regret_by_id) != len(instances):
                    raise ValueError(
                        f"Duplicate instance id on split {split!r} at seed {seed}"
                    )
                for knapsack_instances in coupled_instance_groups(
                    instances, _knapsack_coupling_key(cell)
                ):
                    # The runner attributes one coupled solve's regret across
                    # the instances that own its items, and the realized
                    # objective is a plain sum over items, so the group's regret
                    # is the sum of its instances' recorded regrets.
                    arm_regret = sum(
                        regret_by_id[instance.instance_id]
                        for instance in knapsack_instances
                    )
                    realized, parameters = _knapsack_group_inputs(
                        knapsack_instances, cell.optimizer_config
                    )
                    oracle = structure.oracle(realized, parameters)
                    oracle_value = structure.realized_objective(
                        oracle, realized, parameters
                    )
                    trivial_value = structure.realized_objective(
                        _knapsack_trivial(policy, parameters, seed),
                        realized,
                        parameters,
                    )
                    group.append(float((oracle_value - trivial_value) - arm_regret))
                policy_groups.append(group)
                continue
            if cell.structure == "mnl_assortment":
                regret_by_id = {
                    instance.instance_id: float(regret)
                    for instance, regret in zip(instances, seed_arm_regrets)
                }
                structure = MnlAssortmentStructure()
                for assortment_instances in coupled_instance_groups(
                    instances, _mnl_coupling_key(cell)
                ):
                    # The runner repeats one coupled solve's regret on every
                    # instance of its group, the way the portfolio does, so the
                    # group's regret is any one of its instances' recorded
                    # regrets and not their sum.
                    recorded = [
                        regret_by_id[instance.instance_id]
                        for instance in assortment_instances
                    ]
                    if not np.allclose(recorded, recorded[0], atol=1e-9, rtol=0.0):
                        raise ValueError(
                            "An assortment group's instance records must "
                            "carry one shared group regret"
                        )
                    realized, parameters = _mnl_group_inputs(
                        assortment_instances, cell.optimizer_config
                    )
                    oracle = structure.oracle(realized, parameters)
                    available = structure.trivial_policies(
                        {**parameters, "random_seed": seed}
                    )
                    if policy not in available:
                        raise UnsupportedEvaluator(
                            f"Unknown assortment trivial policy {policy!r}"
                        )
                    oracle_value = structure.realized_objective(
                        oracle, realized, parameters
                    )
                    trivial_value = structure.realized_objective(
                        available[policy], realized, parameters
                    )
                    trivial_regret = oracle_value - trivial_value
                    group.append(float(trivial_regret - recorded[0]))
                policy_groups.append(group)
                continue
            for instance, arm_regret in zip(instances, seed_arm_regrets):
                if cell.structure == "newsvendor_capacitated":
                    oracle = _saa_solution(
                        cell, instance, scenario_count=scenario_count, seed=seed
                    )
                    trivial = _newsvendor_trivial(instance, policy)
                    trivial_regret = _newsvendor_realized_value(
                        instance, oracle
                    ) - _newsvendor_realized_value(instance, trivial)
                else:
                    _, oracle_cost, trivial_cost = _act_wait_costs(
                        instance, policy
                    )
                    trivial_regret = trivial_cost - oracle_cost
                group.append(float(trivial_regret - float(arm_regret)))
            policy_groups.append(group)
        margins[f"trivial:{policy}"] = policy_groups
    for baseline_raw in source_baselines:
        baseline = _mapping(baseline_raw)
        name = baseline.get("name")
        baseline_arm = baseline.get("arm")
        if not isinstance(name, str) or not isinstance(baseline_arm, str):
            raise ValueError("Each source baseline needs name and arm")
        baseline_regrets = _arm_result(cell, baseline_arm, split)[
            "per_instance_regret"
        ]
        margins[f"source:{name}"] = paired_differences(
            baseline_regrets, arm_regrets
        )
    instance_counts = [len(group) for group in arm_regrets]
    instance_labels = _document_unit_labels(
        cell, arm_result, split, [int(value) for value in seeds], instance_counts
    )
    unit_labels: dict[str, Any] = {}
    for name, policy_groups in margins.items():
        aligned = instance_labels is not None and all(
            len(group) == len(labels)
            for group, labels in zip(policy_groups, instance_labels)
        )
        unit_labels[name] = instance_labels if aligned else None
    return {
        "paired_advantages": margins,
        "source_baseline_count": len(source_baselines),
        "unit_labels": unit_labels,
    }


def check_beats_floors(cell: ConformanceCell) -> CheckResult:
    check_id = "B7"
    title = "Baseline dominance (informational)"
    explanation = (
        "Measured paired held-out objective advantage of the evaluated arm over "
        "every declared trivial policy and source-paper baseline; informational "
        "only, so this comparison never decides publication eligibility."
    )
    try:
        evidence = _floor_evidence(cell)
        margins = evidence.get("paired_advantages")
        if not isinstance(margins, Mapping) or not margins:
            raise ValueError("At least one evaluated-arm floor is required")
        declared_labels = _mapping(evidence.get("unit_labels"))
        intervals = {
            str(name): paired_bootstrap_interval(
                values,
                unit_labels=declared_labels.get(name),
                n_bootstrap=BOOTSTRAP_SAMPLES,
                seed=7000 + index,
            )
            for index, (name, values) in enumerate(sorted(margins.items()))
        }
    except UnsupportedEvaluator as exc:
        return _skip(check_id, title, explanation, None, str(exc), gating=False)
    except (KeyError, TypeError, ValueError) as exc:
        return _fail(check_id, title, explanation, {"error": str(exc)}, gating=False)
    value = {
        "paired_advantages": {
            name: interval.to_dict() for name, interval in intervals.items()
        },
        "source_baselines_declared": int(evidence.get("source_baseline_count", 0)),
        "document_grouped": {
            name: declared_labels.get(name) is not None for name in intervals
        },
    }
    passes = all(interval.excludes_zero_above for interval in intervals.values())
    return (
        _pass(check_id, title, explanation, value, gating=False)
        if passes
        else _fail(check_id, title, explanation, value, gating=False)
    )


def _exact_ceiling_declaration(
    declaration: Mapping[str, Any], structure: str
) -> tuple[list[Any], str, float, float]:
    """Return the seeds, split and tolerances an exact ceiling audit needs."""

    seeds = declaration.get("evaluation_seeds")
    split = declaration.get("split")
    feasibility_tolerance = declaration.get("feasibility_tolerance")
    objective_tolerance = declaration.get("objective_tolerance")
    if (
        not isinstance(seeds, list)
        or not seeds
        or not isinstance(split, str)
        or isinstance(feasibility_tolerance, bool)
        or not isinstance(feasibility_tolerance, (int, float))
        or isinstance(objective_tolerance, bool)
        or not isinstance(objective_tolerance, (int, float))
        or float(feasibility_tolerance) <= 0.0
        or float(objective_tolerance) <= 0.0
    ):
        raise ValueError(
            f"The {structure} oracle_ceiling requires evaluation_seeds, split, "
            "and positive feasibility/objective tolerances"
        )
    return (
        list(seeds),
        split,
        float(feasibility_tolerance),
        float(objective_tolerance),
    )


def _negative_regret_diagnostics(
    cell: ConformanceCell, declaration: Mapping[str, Any], split: str
) -> dict[str, float]:
    """Return the recorded negative-regret fraction of every declared arm."""

    diagnostics: dict[str, float] = {}
    declared = declaration.get("negative_regret_diagnostic_arms", [])
    if not isinstance(declared, list):
        raise ValueError("negative_regret_diagnostic_arms must be a list of arms")
    for arm_raw in declared:
        arm = str(arm_raw)
        diagnostics[arm] = float(
            _arm_result(cell, arm, split)["negative_regret_fraction"]
        )
    return diagnostics


def _knapsack_ceiling_evidence(cell: ConformanceCell) -> Mapping[str, Any]:
    """Audit the knapsack hindsight oracle group by group.

    Every coupled group's oracle is checked for budget feasibility and 0-1
    actions, its gross objective is recomputed from its own plan rather than
    read off the dynamic program's value table, and its realized objective is
    compared with every mandatory floor. The largest gap to the attainable
    realized objective is reported beside those, because the solver's
    spend-the-budget tie rule can put the declared ceiling below the
    attainable one.
    """

    declaration = _mapping(cell.datasheet.get("oracle_ceiling"))
    seeds, split, feasibility_tolerance, objective_tolerance = (
        _exact_ceiling_declaration(declaration, "budget_knapsack")
    )
    structure = BudgetKnapsackStructure()
    coupling_key = _knapsack_coupling_key(cell)
    feasibility_violations: list[float] = []
    objective_errors: list[float] = []
    dominance_margins: list[float] = []
    ceiling_slacks: list[float] = []
    decisions = 0
    for seed_raw in seeds:
        seed = int(seed_raw)
        instances = cell.instances_for_seed(seed).get(split, [])
        if not instances:
            raise ValueError(
                f"No knapsack oracle-ceiling instances for {split}, seed {seed}"
            )
        for group in coupled_instance_groups(instances, coupling_key):
            realized, parameters = _knapsack_group_inputs(
                group, cell.optimizer_config
            )
            oracle = structure.oracle(realized, parameters)
            feasibility_violations.append(
                _knapsack_feasibility_violation(oracle, parameters)
            )
            items = _mapping(parameters["sku_params"])
            recomputed = sum(
                net_value_if_patched(realized[item_id], items[item_id])
                for item_id, action in oracle.actions.items()
                if float(action) >= 0.5
            )
            objective_errors.append(
                abs(float(recomputed) - float(oracle.objective_value))
            )
            oracle_value = structure.realized_objective(oracle, realized, parameters)
            trivial_values = [
                structure.realized_objective(solution, realized, parameters)
                for solution in structure.trivial_policies(
                    {**parameters, "random_seed": seed}
                ).values()
            ]
            dominance_margins.append(oracle_value - max(trivial_values))
            ceiling_slacks.append(
                _knapsack_attainable_realized_objective(realized, parameters)
                - oracle_value
            )
            decisions += 1
    return {
        "exact_structure_audit": True,
        "decision_events": decisions,
        "maximum_feasibility_violation": max(feasibility_violations),
        "maximum_objective_recomputation_error": max(objective_errors),
        "minimum_oracle_advantage_over_trivial": min(dominance_margins),
        "maximum_attainable_realized_shortfall": max(ceiling_slacks),
        "feasibility_tolerance": feasibility_tolerance,
        "objective_tolerance": objective_tolerance,
        "negative_realized_regret_fraction": _negative_regret_diagnostics(
            cell, declaration, split
        ),
        "independent_evaluator": (
            "direct budget, integrality, objective and trivial-policy dominance "
            "audit of the realized-label knapsack oracle, with the attainable "
            "realized objective recomputed under the same budget"
        ),
    }


def _portfolio_ceiling_evidence(cell: ConformanceCell) -> Mapping[str, Any]:
    """Audit the continuous portfolio hindsight oracle group by group.

    Every coupled group's oracle is checked for simplex and box feasibility,
    its objective is recomputed through
    :func:`textpredopt.structures.mean_variance_portfolio.portfolio_objective`
    rather than trusted from the declared solution, and its realized objective
    is compared with every mandatory floor. The true best attainable realized
    objective is established by
    :func:`_portfolio_attainable_realized_objective`, which re-solves the same
    convex program independently of
    :meth:`MeanVariancePortfolioStructure.oracle`; see that function's
    docstring, and the certificate note in
    :mod:`textpredopt.structures.mean_variance_portfolio`, for exactly
    what this does and does not establish.
    """

    declaration = _mapping(cell.datasheet.get("oracle_ceiling"))
    seeds, split, feasibility_tolerance, objective_tolerance = (
        _exact_ceiling_declaration(declaration, "mean_variance_portfolio")
    )
    structure = MeanVariancePortfolioStructure()
    feasibility_violations: list[float] = []
    objective_errors: list[float] = []
    dominance_margins: list[float] = []
    ceiling_slacks: list[float] = []
    decisions = 0
    coupling_key = str(
        _mapping(cell.datasheet.get("evaluation_mass")).get(
            "decision_event_key", "optimization_metadata.coupling_key"
        )
    ).split(".")[-1]
    for seed_raw in seeds:
        instances = cell.instances_for_seed(int(seed_raw)).get(split, [])
        if not instances:
            raise ValueError(
                f"No portfolio oracle-ceiling instances for {split}, seed {seed_raw}"
            )
        for group in coupled_instance_groups(instances, coupling_key):
            realized, parameters = _portfolio_group_inputs(group)
            oracle = structure.oracle(realized, parameters)
            assets = list(parameters["assets"])
            weights = np.asarray([oracle.weights[asset] for asset in assets], dtype=float)
            cap = float(parameters["position_limit"])
            feasibility_violations.append(
                max(
                    abs(float(weights.sum()) - 1.0),
                    max(0.0, -float(weights.min())),
                    max(0.0, float(weights.max()) - cap),
                )
            )
            recomputed = portfolio_objective(oracle.weights, realized, parameters)
            objective_errors.append(abs(recomputed - oracle.objective_value))
            trivial_values = [
                structure.realized_objective(solution, realized, parameters)
                for solution in structure.trivial_policies(parameters).values()
            ]
            dominance_margins.append(recomputed - max(trivial_values))
            attainable = _portfolio_attainable_realized_objective(realized, parameters)
            ceiling_slacks.append(attainable - recomputed)
            decisions += 1
    return {
        "exact_structure_audit": True,
        "decision_events": decisions,
        "maximum_feasibility_violation": max(feasibility_violations),
        "maximum_objective_recomputation_error": max(objective_errors),
        "minimum_oracle_advantage_over_trivial": min(dominance_margins),
        "maximum_attainable_realized_shortfall": max(ceiling_slacks),
        "feasibility_tolerance": feasibility_tolerance,
        "objective_tolerance": objective_tolerance,
        "certificate_diagnostics": {
            "portfolio_certificate_method": "independent_convex_resolve",
        },
        "negative_realized_regret_fraction": _negative_regret_diagnostics(
            cell, declaration, split
        ),
        "independent_evaluator": (
            "direct constraint, objective, and trivial-policy dominance audit "
            "of the realized-return CVXPY oracle, with the attainable realized "
            "objective established by an independent re-solve of the same "
            "convex program"
        ),
    }


MNL_EXHAUSTIVE_ENUMERATION_BUDGET = 2_000_000
"""Largest total feasible-subset count B8's MNL optimality certificate enumerates.

``mnl_assortment`` is solved exactly by Newton's iteration on a fixed point
(the citation is in ``structures/mnl_assortment.py``'s module docstring), so
re-running that solver on the same inputs would restate the algorithm being
certified rather than check it independently. Instead this certificate
enumerates every feasible assortment of size 0 through ``cardinality``
directly -- not every subset of the ``N`` candidates, which is exponential
and infeasible even at moderate ``N`` -- and scores each one with the ratio
formula :mod:`textpredopt.structures.mnl_assortment` uses, reimplemented
from scratch here so no code is shared with the solver's Newton iteration or
its ``_best_set_at`` greedy step.

The only registered ``mnl_assortment`` domain (Amazon product-family
assortments; see ``tasks/amazon_assortment/datasheet.md``) caps a group at 30 candidates and
a cardinality of 6, giving ``sum_{k=0}^{6} C(30, k) = 768,212`` feasible
subsets, which a vectorized enumeration scores in a fraction of a second. The
budget below leaves roughly 2.6x headroom over that documented worst case. A
group whose feasible-subset count exceeds the budget makes B8 fail with the
exact count and the budget named in the error, rather than silently accepting
the declared oracle or substituting an untested heuristic bound: no
Dinkelbach-independent bound tight enough to gate on was found during this
work, and reporting a loose one (for example, bounding revenue by the largest
candidate's own contribution) would pass almost any oracle and defeat the
point of the check. If a future domain needs a larger ``K`` or ``N``, raise
this budget deliberately and re-measure the affordability, rather than
weakening what the check enforces.
"""


def _mnl_bounded_optimum(
    weights: np.ndarray, contributions: np.ndarray, cardinality: int
) -> tuple[float, int]:
    """Return the best expected revenue over every feasible assortment.

    Enumerates every assortment of size 0 through ``cardinality`` (not every
    subset of the ``len(weights)`` candidates) and scores each with the same
    scale-guarded ratio
    :func:`textpredopt.structures.mnl_assortment.expected_revenue`
    computes, reimplemented here rather than called, so this certificate
    shares no code with the production solver. Returns the best revenue found
    and how many feasible subsets were scored, including the empty one.
    Raises :class:`ValueError` naming the count and the budget when the group
    is too large to enumerate exhaustively; see
    :data:`MNL_EXHAUSTIVE_ENUMERATION_BUDGET`.
    """

    candidates = len(weights)
    largest_offer = min(int(cardinality), candidates)
    total_subsets = sum(math.comb(candidates, size) for size in range(largest_offer + 1))
    if total_subsets > MNL_EXHAUSTIVE_ENUMERATION_BUDGET:
        raise ValueError(
            f"MNL assortment group of {candidates} candidates and cardinality "
            f"{largest_offer} has {total_subsets} feasible subsets, above the "
            f"{MNL_EXHAUSTIVE_ENUMERATION_BUDGET}-subset exhaustive-enumeration "
            "budget B8's optimality certificate enforces; no certificate is "
            "computed for this group"
        )
    best_revenue = 0.0  # the empty assortment is always feasible and scores zero
    subsets_checked = 1
    for size in range(1, largest_offer + 1):
        subsets = np.fromiter(
            itertools.chain.from_iterable(itertools.combinations(range(candidates), size)),
            dtype=np.int64,
        ).reshape(-1, size)
        offered_weights = weights[subsets]
        offered_contributions = contributions[subsets]
        scale = np.maximum(offered_weights.max(axis=1), 1.0)
        scaled_weights = offered_weights / scale[:, None]
        denominator = 1.0 / scale + scaled_weights.sum(axis=1)
        probabilities = scaled_weights / denominator[:, None]
        revenue = (probabilities * offered_contributions).sum(axis=1)
        best_revenue = max(best_revenue, float(revenue.max()))
        subsets_checked += int(subsets.shape[0])
    return best_revenue, subsets_checked


def _mnl_attainable_realized_objective(
    realized: Mapping[str, float], parameters: Mapping[str, Any]
) -> tuple[float, int]:
    """Return the true best realized revenue and how many subsets it took.

    Rebuilds the per-sale contributions and the realized attraction weights
    from the same canonical ``parameters``/``realized`` pair the declared
    oracle was scored on, then hands them to :func:`_mnl_bounded_optimum`.
    """

    products = [str(product) for product in parameters["assets"]]
    revenues = _mapping(parameters["revenues"])
    margin_rate = float(parameters["margin_rate"])
    contributions = np.asarray(
        [margin_rate * float(revenues[product]) for product in products],
        dtype=float,
    )
    weights = attraction_vector(realized, products, "attraction weights")
    cardinality = int(round(float(parameters["cardinality"])))
    return _mnl_bounded_optimum(weights, contributions, cardinality)


def _mnl_ceiling_evidence(cell: ConformanceCell) -> Mapping[str, Any]:
    """Audit the MNL assortment hindsight oracle group by group.

    Every coupled group's oracle is checked for cardinality feasibility and
    candidate-set membership, its expected revenue is recomputed through
    :func:`textpredopt.structures.mnl_assortment.expected_revenue`
    rather than trusted from the Newton iteration's own bookkeeping, and its
    realized objective is compared with every mandatory floor. Because the
    solver is exact by construction, its own re-derivation of the assortment
    cannot serve as an independent optimality check; instead every group's
    true best realized revenue is established by exhaustively enumerating its
    feasible assortments (see :func:`_mnl_bounded_optimum`) and reported as
    ``maximum_attainable_realized_shortfall``.
    """

    declaration = _mapping(cell.datasheet.get("oracle_ceiling"))
    seeds, split, feasibility_tolerance, objective_tolerance = (
        _exact_ceiling_declaration(declaration, "mnl_assortment")
    )
    structure = MnlAssortmentStructure()
    coupling_key = _mnl_coupling_key(cell)
    feasibility_violations: list[float] = []
    objective_errors: list[float] = []
    dominance_margins: list[float] = []
    ceiling_slacks: list[float] = []
    subsets_enumerated: list[int] = []
    decisions = 0
    for seed_raw in seeds:
        seed = int(seed_raw)
        instances = cell.instances_for_seed(seed).get(split, [])
        if not instances:
            raise ValueError(
                f"No assortment oracle-ceiling instances for {split}, seed {seed}"
            )
        for group in coupled_instance_groups(instances, coupling_key):
            realized, parameters = _mnl_group_inputs(group, cell.optimizer_config)
            oracle = structure.oracle(realized, parameters)
            feasibility_violations.append(
                _mnl_feasibility_violation(oracle, parameters)
            )
            recomputed = expected_revenue(oracle, realized, parameters)
            objective_errors.append(
                abs(float(recomputed) - float(oracle.objective_value))
            )
            oracle_value = structure.realized_objective(oracle, realized, parameters)
            trivial_values = [
                structure.realized_objective(solution, realized, parameters)
                for solution in structure.trivial_policies(
                    {**parameters, "random_seed": seed}
                ).values()
            ]
            dominance_margins.append(oracle_value - max(trivial_values))
            attainable, subsets_checked = _mnl_attainable_realized_objective(
                realized, parameters
            )
            ceiling_slacks.append(attainable - oracle_value)
            subsets_enumerated.append(subsets_checked)
            decisions += 1
    return {
        "exact_structure_audit": True,
        "decision_events": decisions,
        "maximum_feasibility_violation": max(feasibility_violations),
        "maximum_objective_recomputation_error": max(objective_errors),
        "minimum_oracle_advantage_over_trivial": min(dominance_margins),
        "maximum_attainable_realized_shortfall": max(ceiling_slacks),
        "feasibility_tolerance": feasibility_tolerance,
        "objective_tolerance": objective_tolerance,
        "certificate_diagnostics": {
            "mnl_certificate_method": "exhaustive_feasible_subset_enumeration",
            "mnl_certificate_exhaustive_enumeration_budget": (
                MNL_EXHAUSTIVE_ENUMERATION_BUDGET
            ),
            "mnl_certificate_maximum_subsets_enumerated": max(subsets_enumerated),
        },
        "negative_realized_regret_fraction": _negative_regret_diagnostics(
            cell, declaration, split
        ),
        "independent_evaluator": (
            "direct cardinality, candidate-membership, objective and "
            "trivial-policy dominance audit of the realized-weight MNL "
            "assortment oracle, with the true optimum established by "
            "exhaustive enumeration of every feasible assortment"
        ),
    }


def _oracle_ceiling_evidence(cell: ConformanceCell) -> Mapping[str, Any]:
    """Return B8's audit evidence, preferring an independent evaluator.

    A structure with a coded independent evaluator always gets audited by it:
    a supplied ``measurements["oracle_ceiling"]`` cannot substitute for that
    audit, because a supplied measurement is exactly what an unaudited or
    adversarial report would use to claim a clean ceiling. Only a structure
    with no independent evaluator here falls back to a supplied measurement,
    and even then it must declare at least one decision event, so an empty or
    zero-event measurement cannot pass by claiming nothing was checked.
    """

    if cell.structure == "budget_knapsack":
        return _knapsack_ceiling_evidence(cell)
    if cell.structure == "mnl_assortment":
        return _mnl_ceiling_evidence(cell)
    if cell.structure == "mean_variance_portfolio":
        return _portfolio_ceiling_evidence(cell)
    if cell.structure == "newsvendor_capacitated":
        return _newsvendor_ceiling_evidence(cell)
    supplied = _mapping(cell.measurements.get("oracle_ceiling"))
    if supplied:
        events = supplied.get("decision_events")
        if (
            isinstance(events, bool)
            or not isinstance(events, (int, float))
            or int(events) < 1
        ):
            raise ValueError(
                "A supplied oracle_ceiling measurement needs at least one "
                "decision_events value of 1 or more"
            )
        return supplied
    raise UnsupportedEvaluator(
        f"No independent oracle-ceiling evaluator for {cell.structure!r}"
    )


def _newsvendor_ceiling_evidence(cell: ConformanceCell) -> Mapping[str, Any]:
    """Return B8's independent SAA-convergence audit for the newsvendor."""

    declaration = _mapping(cell.datasheet.get("oracle_ceiling"))
    counts = declaration.get("scenario_counts")
    target_count = declaration.get("target_scenario_count")
    seeds = declaration.get("evaluation_seeds")
    split = declaration.get("split")
    if (
        not isinstance(counts, list)
        or len(counts) < 3
        or any(not isinstance(count, int) or count <= 0 for count in counts)
        or counts != sorted(set(counts))
        or target_count not in counts
        or not isinstance(seeds, list)
        or not seeds
        or not isinstance(split, str)
    ):
        raise ValueError("Invalid oracle_ceiling scenario-count/seed declaration")
    saa_values: dict[str, list[list[float]]] = {str(count): [] for count in counts}
    discretized_values: list[list[float]] = []
    for seed_raw in seeds:
        seed = int(seed_raw)
        instances = cell.instances_for_seed(seed).get(split, [])
        if not instances:
            raise ValueError(f"No oracle-ceiling instances for {split}, seed {seed}")
        discrete_group = []
        count_groups = {str(count): [] for count in counts}
        for instance in instances:
            discrete_group.append(
                _expected_lognormal_profit(
                    instance,
                    discretized_oracle_solution(instance, (0.25, 0.50, 0.25)),
                )
            )
            for count in counts:
                solution = _saa_solution(
                    cell, instance, scenario_count=count, seed=seed
                )
                count_groups[str(count)].append(
                    _expected_lognormal_profit(instance, solution)
                )
        discretized_values.append(discrete_group)
        for count in counts:
            saa_values[str(count)].append(count_groups[str(count)])
    diagnostic_arms = declaration.get("negative_regret_diagnostic_arms", [])
    negative_fractions: dict[str, float] = {}
    evaluation = _evaluation(cell)
    report_split = str(evaluation.get("split", split))
    if isinstance(diagnostic_arms, list):
        for arm_raw in diagnostic_arms:
            arm = str(arm_raw)
            negative_fractions[arm] = float(
                _arm_result(cell, arm, report_split)["negative_regret_fraction"]
            )
    return {
        "scenario_counts": counts,
        "target_scenario_count": target_count,
        "discretized_expected_objective": discretized_values,
        "saa_expected_objective_by_count": saa_values,
        "relative_convergence_tolerance": declaration.get(
            "relative_convergence_tolerance"
        ),
        "negative_realized_regret_fraction": negative_fractions,
        "independent_evaluator": "analytic expectation under recovered lognormal law",
    }


def check_oracle_ceiling(cell: ConformanceCell) -> CheckResult:
    check_id = "B8"
    title = "Oracle ceiling valid"
    explanation = (
        "Independently audited the declared hindsight oracle's feasibility, "
        "objective, and structure-specific ceiling conditions."
    )
    try:
        evidence = _oracle_ceiling_evidence(cell)
        if evidence.get("exact_structure_audit"):
            feasibility = float(evidence["maximum_feasibility_violation"])
            objective_error = float(evidence["maximum_objective_recomputation_error"])
            dominance = float(evidence["minimum_oracle_advantage_over_trivial"])
            feasibility_tolerance = float(evidence["feasibility_tolerance"])
            objective_tolerance = float(evidence["objective_tolerance"])
            diagnostics = _mapping(evidence.get("negative_realized_regret_fraction"))
            # Every exact-structure audit must measure optimality, not merely
            # feasibility, objective recomputation, and floor dominance: a
            # feasible, objective-consistent, floor-dominating oracle can
            # still be suboptimal, because the floors it must beat are not
            # the true ceiling. There is no fallback to `None` here on
            # purpose -- a coded evaluator that omits this key, or a supplied
            # measurement that claims `exact_structure_audit` without one,
            # fails loudly (via the KeyError below) rather than passing
            # through an escape that was exactly how a suboptimal oracle used
            # to slip past this check.
            shortfall = float(evidence["maximum_attainable_realized_shortfall"])
            value = {
                "independent_evaluator": evidence.get("independent_evaluator"),
                "decision_events": int(evidence["decision_events"]),
                "maximum_feasibility_violation": feasibility,
                "maximum_objective_recomputation_error": objective_error,
                "minimum_oracle_advantage_over_trivial": dominance,
                "maximum_attainable_realized_shortfall": shortfall,
                "feasibility_tolerance": feasibility_tolerance,
                "objective_tolerance": objective_tolerance,
                "negative_realized_regret_fraction_diagnostic": dict(diagnostics),
            }
            certificate_diagnostics = evidence.get("certificate_diagnostics")
            if certificate_diagnostics is not None:
                value["certificate_diagnostics"] = dict(_mapping(certificate_diagnostics))
            passes = (
                feasibility <= feasibility_tolerance
                and objective_error <= objective_tolerance
                and dominance >= -objective_tolerance
                and shortfall <= objective_tolerance
                and all(float(fraction) <= 0.0 for fraction in diagnostics.values())
            )
            return (
                _pass(check_id, title, explanation, value)
                if passes
                else _fail(check_id, title, explanation, value)
            )
        counts = evidence["scenario_counts"]
        target = int(evidence["target_scenario_count"])
        discretized = evidence["discretized_expected_objective"]
        by_count = evidence["saa_expected_objective_by_count"]
        tolerance = float(evidence["relative_convergence_tolerance"])
        if not isinstance(counts, list) or len(counts) < 3 or tolerance <= 0.0:
            raise ValueError("At least three scenario counts and a positive tolerance are required")
        advantage = paired_bootstrap_interval(
            paired_differences(by_count[str(target)], discretized),
            n_bootstrap=BOOTSTRAP_SAMPLES,
            seed=8008,
        )
        previous = np.asarray(by_count[str(counts[-2])], dtype=float)
        final = np.asarray(by_count[str(counts[-1])], dtype=float)
        if previous.shape != final.shape or previous.size == 0:
            raise ValueError("Terminal scenario-count evaluations must align")
        relative_change = np.abs(final - previous) / np.maximum(1.0, np.abs(final))
        convergence_mean = float(np.mean(relative_change))
        convergence_max = float(np.max(relative_change))
    except UnsupportedEvaluator as exc:
        return _skip(check_id, title, explanation, None, str(exc))
    except (KeyError, TypeError, ValueError) as exc:
        return _fail(check_id, title, explanation, {"error": str(exc)})
    value = {
        "independent_evaluator": evidence.get("independent_evaluator"),
        "target_saa_minus_discretized": advantage.to_dict(),
        "terminal_counts": [counts[-2], counts[-1]],
        "terminal_mean_relative_change": convergence_mean,
        "terminal_max_relative_change": convergence_max,
        "declared_relative_tolerance": tolerance,
        "negative_realized_regret_fraction_diagnostic": evidence.get(
            "negative_realized_regret_fraction", {}
        ),
        "monotonicity_required": False,
    }
    passes = advantage.excludes_zero_above and convergence_mean <= tolerance
    return (
        _pass(check_id, title, explanation, value)
        if passes
        else _fail(check_id, title, explanation, value)
    )


def _regularization_path_verified(
    cell: ConformanceCell,
    arm: str,
    split: str,
    parameter: str,
    declared_values: Sequence[Any],
) -> tuple[bool, list[Any]]:
    if cell.multiseed_report is None:
        return False, []
    try:
        by_value = cell.multiseed_report["hyperparameter_sensitivity"][arm][
            "decision"
        ][parameter][split]
        actual = [entry["value"] for entry in by_value.values()]
    except (KeyError, TypeError, AttributeError):
        return False, []
    if len(actual) < 2:
        return False, actual
    if all(isinstance(value, (int, float)) for value in actual + list(declared_values)):
        verified = all(
            any(np.isclose(float(declared), float(value)) for value in actual)
            for declared in declared_values
        )
    else:
        verified = all(declared in actual for declared in declared_values)
    return bool(verified and len(declared_values) >= 2), actual


SELECTION_SPLIT = "val"
"""Split whose documents must not already have been seen during training."""


def _document_unit_audit(cell: ConformanceCell) -> dict[str, Any]:
    """Measure the document groups behind one cell's instances.

    Every seed the report records for the evaluated arm is rebuilt, so the
    answer covers the whole evaluation rather than one realization. Three
    quantities come out of it: how many instances share a document group, how
    many document identities cross the train/selection boundary, and how
    many selection instances repeat a training instance's document set.
    """

    seeds: list[int] = []
    arm = _declared_arm(cell, "evaluated_arm")
    if cell.multiseed_report is not None and arm is not None:
        try:
            recorded = _arm_provenance(cell, arm).get("seeds")
        except UnauditableContrast:
            recorded = None
        if isinstance(recorded, list):
            seeds = [int(value) for value in recorded]
    by_split: dict[str, dict[str, Any]] = {}
    selection: dict[str, Any] = {
        "split": SELECTION_SPLIT,
        "audited": False,
        "shared_document_ids": 0,
        "repeated_document_texts": 0,
        "instances_with_train_content": 0,
        "instances": 0,
    }
    realizations: list[dict[str, list[Any]]] = []
    if seeds:
        for seed in seeds:
            try:
                realizations.append(cell.instances_for_seed(seed))
            except (KeyError, RuntimeError, TypeError):
                realizations = []
                break
    if not realizations and cell.instances_by_split:
        seeds = []
        realizations = [cell.instances_by_split]
    for realization in realizations:
        for split, instances in realization.items():
            summary = split_document_summary(instances)
            recorded_split = by_split.setdefault(
                split,
                {
                    "instances": 0,
                    "document_groups": 0,
                    "groups_spanning_instances": 0,
                    "max_instances_per_group": 0,
                },
            )
            recorded_split["instances"] += summary["instances"]
            recorded_split["document_groups"] += summary["document_groups"]
            recorded_split["groups_spanning_instances"] += summary[
                "groups_spanning_instances"
            ]
            recorded_split["max_instances_per_group"] = max(
                recorded_split["max_instances_per_group"],
                summary["max_instances_per_group"],
            )
        train = realization.get("train")
        other = realization.get(SELECTION_SPLIT)
        if train and other:
            sharing = cross_split_sharing(train, other)
            selection["audited"] = True
            selection["instances"] += sharing["instances"]
            selection["shared_document_ids"] += sharing["shared_document_ids"]
            selection["repeated_document_texts"] += sharing["repeated_document_texts"]
            selection["instances_with_train_content"] += sharing[
                "instances_with_train_content"
            ]
    selection["fraction_with_train_content"] = (
        float(selection["instances_with_train_content"]) / float(selection["instances"])
        if selection["instances"]
        else 0.0
    )
    return {
        "audited_seeds": seeds,
        "pooled_over_audited_seeds": True,
        "by_split": by_split,
        "max_instances_per_group": max(
            (record["max_instances_per_group"] for record in by_split.values()),
            default=0,
        ),
        "selection_split_sharing": selection,
    }


def check_effective_text_sample_size(cell: ConformanceCell) -> CheckResult:
    """Audit text groups, train-to-validation reuse, and regularisation."""

    check_id = "B9"
    title = "Effective text sample size"
    explanation = (
        "Rebuilt every audited seed, grouped its instances by the content of "
        "the documents they carry, and measured three things: whether one "
        "document group covers more than one instance, what document identities "
        "and content the selection split shares with training, and, when a text instance "
        "expands into more than one prediction row, whether the declared "
        "regularisation path was tuned for the evaluated arm."
    )
    supplied = _mapping(cell.measurements.get("effective_text_sample_size"))
    declaration = _mapping(cell.datasheet.get("effective_text_sample_size"))
    split = str(declaration.get("split", "train"))
    if supplied:
        effective_n = supplied.get("effective_n")
        row_n = supplied.get("row_n")
    else:
        instances = cell.instances_by_split.get(split, [])
        effective_n = len(instances)
        row_n = sum(
            len(instance.structured_covariates.get("skus", []))
            for instance in instances
        )
    if (
        not isinstance(effective_n, int)
        or not isinstance(row_n, int)
        or effective_n <= 0
        or row_n < effective_n
    ):
        return _fail(
            check_id,
            title,
            explanation,
            {"effective_n": effective_n, "row_n": row_n},
        )
    ratio = float(row_n / effective_n)
    rows_exceed_instances = ratio > 1.0
    path = _mapping(declaration.get("tuned_regularization_path"))
    parameter = path.get("parameter")
    declared_values = path.get("values")
    verified = not rows_exceed_instances
    evaluated_arm = _declared_arm(cell, "evaluated_arm")
    audited_arms = [evaluated_arm] if evaluated_arm is not None else []
    by_arm: dict[str, Any] = {}
    if rows_exceed_instances:
        audited_split = _evaluation(cell).get("split")
        if (
            isinstance(parameter, str)
            and isinstance(declared_values, list)
            and audited_arms
            and isinstance(audited_split, str)
        ):
            for arm in audited_arms:
                arm_verified, observed = _regularization_path_verified(
                    cell, arm, str(audited_split), parameter, declared_values
                )
                by_arm[arm] = {
                    "verified": bool(arm_verified),
                    "observed_tuned_values": observed,
                }
            verified = all(entry["verified"] for entry in by_arm.values())
    audit = _document_unit_audit(cell)
    max_per_group = int(audit["max_instances_per_group"])
    sharing = _mapping(audit["selection_split_sharing"])
    shared_ids = int(sharing.get("shared_document_ids", 0))
    inference_unit_is_document_group = max_per_group <= 1
    shared_group_instances = sum(
        record["instances"] - record["document_groups"]
        for record in _mapping(audit["by_split"]).values()
    )
    failures: list[str] = []
    if not (inference_unit_is_document_group or DOCUMENT_GROUPED_CONTRASTS):
        failures.append(
            f"{shared_group_instances} instances share a document group with "
            "another instance and the gate's contrasts do not group by document"
        )
    if shared_ids:
        failures.append(
            f"{shared_ids} document identities appear in both 'train' and "
            f"{SELECTION_SPLIT!r}"
        )
    if not verified:
        failures.append(
            f"{ratio:.1f} prediction rows per text instance without a verified "
            f"tuned regularisation path for {evaluated_arm!r}"
        )
    value = {
        "effective_text_n": effective_n,
        "prediction_row_n": row_n,
        "rows_per_text_instance": ratio,
        "declared_split": split,
        "instances_per_document_group_max": max_per_group,
        "instances_sharing_a_document_group": shared_group_instances,
        "inference_unit_is_document_group": inference_unit_is_document_group,
        "gate_contrasts_use_document_groups": DOCUMENT_GROUPED_CONTRASTS,
        "selection_split_sharing": sharing,
        "document_units": {
            key: value
            for key, value in audit.items()
            if key != "selection_split_sharing"
        },
        "evaluated_arm": evaluated_arm,
        "audited_arms": audited_arms,
        "rows_exceed_instances": rows_exceed_instances,
        "regularization_parameter": parameter,
        "declared_regularization_values": declared_values,
        "regularization_path_by_arm": by_arm,
        "regularization_path_verified": verified,
        "failures": failures,
    }
    return (
        _pass(check_id, title, explanation, value)
        if not failures
        else _fail(check_id, title, explanation, value)
    )


def _instance_content_digest(instance: Instance) -> str:
    """Return a digest of everything in one instance that a run seed can change.

    Instance ids are deliberately seed-invariant, so they are excluded: two
    replications that differ only in their seed must differ in content, and it
    is the content that a paired bootstrap treats as an independent draw.
    """

    payload = {
        "text": [
            [str(document.doc_type), str(document.text)]
            for document in instance.text_docs
        ],
        "structured_covariates": instance.structured_covariates,
        "uncertainty_targets": instance.uncertainty_targets,
        "semantic_targets": instance.semantic_targets_optional,
        "optimization_metadata": instance.optimization_metadata,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), default=str
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _distinct_instances_across_seeds(
    cell: ConformanceCell,
    split: str,
    seeds: Sequence[int],
    instance_counts: Sequence[int],
) -> int:
    """Count the distinct instance content the recorded seeds contribute."""

    digests: set[str] = set()
    for seed, expected in zip(seeds, instance_counts):
        try:
            built = cell.instances_for_seed(int(seed))[split]
        except (KeyError, RuntimeError, TypeError) as exc:
            raise MissingReportEvidence(
                f"could not rebuild split {split!r} under seed {seed}: {exc}"
            ) from exc
        if len(built) != int(expected):
            raise UnauditableContrast(
                f"the report records {int(expected)} instances on split {split!r} "
                f"under seed {seed} but the cell rebuilds {len(built)}"
            )
        digests.update(_instance_content_digest(instance) for instance in built)
    return len(digests)


def check_seed_replication_independence(cell: ConformanceCell) -> CheckResult:
    check_id = "B10"
    title = "Independent seed replications"
    explanation = (
        "Rebuilt the audited split under every seed the report records for the "
        "evaluated arm and counted distinct instance content over the pooled "
        "seeds; replications that share instances are not independent, so an "
        "interval taken over them is narrower than the evidence supports. B9 "
        "measures text reuse inside one cell and cannot see this."
    )
    declaration = _mapping(cell.datasheet.get("seed_independence"))
    supplied = _mapping(cell.measurements.get("seed_independence"))
    if not declaration and not supplied:
        return _skip(
            check_id,
            title,
            explanation,
            {"declaration": None},
            "The cell declares no seed_independence section; declare "
            "seed_independence.split and "
            "seed_independence.minimum_distinct_instance_fraction for any cell "
            "whose instances are generated from the run seed.",
        )
    split = declaration.get("split")
    minimum = declaration.get("minimum_distinct_instance_fraction")
    arm: str | None = None
    attempted: dict[str, Any] = {
        "split": split,
        "minimum_distinct_instance_fraction": minimum,
    }
    try:
        if not isinstance(split, str) or not split.strip():
            raise ValueError("Declare seed_independence.split")
        split = split.strip()
        if isinstance(minimum, bool) or not isinstance(minimum, (int, float)):
            raise ValueError(
                "Declare a numeric "
                "seed_independence.minimum_distinct_instance_fraction"
            )
        minimum = float(minimum)
        if not 0.0 < minimum <= 1.0:
            raise ValueError(
                "seed_independence.minimum_distinct_instance_fraction must lie "
                "in (0, 1]"
            )
        if supplied:
            arm = supplied.get("arm")
            seeds = [int(value) for value in supplied["seeds"]]
            instance_counts = [int(value) for value in supplied["instances_per_seed"]]
            distinct = int(supplied["distinct_instances"])
        else:
            arm = _declared_arm(cell, "evaluated_arm")
            if arm is None:
                raise ValueError("Declare evaluation.evaluated_arm")
            entry = _arm_provenance(cell, arm)
            recorded_seeds = entry.get("seeds")
            if not isinstance(recorded_seeds, list) or len(recorded_seeds) < 2:
                raise MissingReportEvidence(
                    f"arm {arm!r} records fewer than two seeds, so its "
                    "replications cannot be compared"
                )
            seeds = [int(value) for value in recorded_seeds]
            record = _split_provenance(entry, arm, split)
            recorded_counts = record.get("instance_counts")
            if (
                not isinstance(recorded_counts, list)
                or len(recorded_counts) != len(seeds)
            ):
                raise MissingReportEvidence(
                    f"arm {arm!r} records no per-seed instance counts on split "
                    f"{split!r}"
                )
            instance_counts = [int(value) for value in recorded_counts]
            distinct = _distinct_instances_across_seeds(
                cell, split, seeds, instance_counts
            )
        attempted = {
            "arm": arm,
            "split": split,
            "minimum_distinct_instance_fraction": minimum,
        }
        expected = sum(instance_counts)
        if expected <= 0 or len(seeds) < 2:
            raise MissingReportEvidence(
                f"arm {arm!r} records {len(seeds)} seeds over {expected} "
                f"instances on split {split!r}, which cannot be audited"
            )
    except UnauditableContrast as exc:
        return _error(
            check_id, title, explanation, {**attempted, "error": str(exc)}, str(exc)
        )
    except (KeyError, TypeError, ValueError) as exc:
        return _fail(check_id, title, explanation, {**attempted, "error": str(exc)})
    fraction = float(distinct) / float(expected)
    value = {
        **attempted,
        "n_seeds": len(seeds),
        "instances_per_seed": instance_counts,
        "expected_distinct_instances": int(expected),
        "distinct_instances": int(distinct),
        "distinct_instance_fraction": fraction,
    }
    return (
        _pass(check_id, title, explanation, value)
        if fraction >= minimum
        else _fail(check_id, title, explanation, value)
    )


LEAKAGE_PROBE_EXTRACTOR = "entity_date_probe"
"""Extractor type a report must record for an arm to count as a leakage probe."""

DEFAULT_LEAKAGE_REFERENCE_ARM = "structured_only"
"""Reference arm a ``pretraining_leakage`` declaration uses when it names none."""


def _parse_extractor_cutoff(value: Any) -> int:
    """Return a declared ``"YYYY-MM"`` training cutoff as a comparable month index."""

    if not isinstance(value, str):
        raise ValueError(f"Extractor cutoff must be a 'YYYY-MM' string, got {value!r}")
    year_text, separator, month_text = value.partition("-")
    if separator != "-":
        raise ValueError(f"Extractor cutoff must be 'YYYY-MM', got {value!r}")
    try:
        year, month = int(year_text), int(month_text)
    except ValueError as exc:
        raise ValueError(f"Extractor cutoff must be 'YYYY-MM', got {value!r}") from exc
    if not 1 <= month <= 12:
        raise ValueError(f"Extractor cutoff month is out of range: {value!r}")
    return year * 12 + (month - 1)


def _parse_corpus_period(value: Any) -> tuple[date, date]:
    """Return a declared ``"start/end"`` ISO8601 corpus period as two dates."""

    if not isinstance(value, str) or "/" not in value:
        raise ValueError(
            f"corpus_period must be 'start-date/end-date' ISO8601, got {value!r}"
        )
    start_text, _, end_text = value.partition("/")
    start, end = date.fromisoformat(start_text), date.fromisoformat(end_text)
    if start > end:
        raise ValueError(f"corpus_period start is after its end: {value!r}")
    return start, end


def check_pretraining_leakage(cell: ConformanceCell) -> CheckResult:
    """Detect an LLM extractor recalling a memorised outcome instead of reading text.

    A cell declares ``pretraining_leakage`` with a ``probe_arm`` (an
    :mod:`textpredopt.representations.entity_date_probe` arm that wraps
    the cell's LLM extractor), a ``reference_arm`` (default
    ``"structured_only"``), the corpus's ``corpus_period`` (``"start/end"``
    ISO8601 dates), and ``extractor_cutoffs`` (a mapping of every declared
    extractor's model name to its training-data cutoff, ``"YYYY-MM"``).

    **The bar this check enforces is "the probe does not significantly beat
    the reference arm," not "the probe is no better than a trivial policy."**
    A trivial-policy bar would fail on ordinary, benign structure: an entity
    and a date alone can carry a base rate (a stock's long-run drift, a
    series' seasonal pattern) that beats always-wait or always-act with no
    memorised outcome involved, and cells would be disqualified for a signal
    that has nothing to do with reading a specific realised outcome from
    memory. ``structured_only`` is the right bar because it is *already* the
    counterfactual every real-text result on this cell is measured against:
    the benchmark's claim is "the text-reading arm beat structured_only," and
    that claim is exactly what a probe beating structured_only on entity and
    date alone -- with no text at all -- cancels out. ``structured_only``
    also already encodes every legitimate no-text signal available (price
    momentum, autocorrelation, calendar features): beating it using nothing
    but "which entity, which date" needs more than structure, which is the
    memorisation signature this check exists to catch.

    Semantics, evaluated on every split the report scores both arms on:

    * **PASS** -- on every evaluated split, the paired contrast
      ``probe_arm - reference_arm`` has a 95% CI that does not lie entirely
      below zero (the probe does not significantly beat the reference arm).
    * **FAIL** -- on any evaluated split, that CI lies entirely below zero:
      the entity-and-date-only arm significantly beats the reference arm, so
      memorised outcome knowledge is decision-useful on this cell and every
      LLM result on it using the declared extractor is void.
    * **DECLARED** -- the cell declares ``pretraining_leakage`` and
      ``corpus_period`` lies entirely after the latest declared extractor
      cutoff in ``extractor_cutoffs``: no probe is needed, and the
      declaration is recorded rather than measured.
    * **SKIP** -- the cell declares no ``pretraining_leakage`` section: any
      LLM result on the cell is unaudited for pretraining leakage.
    * **ERROR** -- the declaration is malformed, the declared probe arm is
      missing from the report, or its recorded provenance does not wrap the
      declared LLM extractor (wrong extractor type, or a wrapped model that
      is not among the declared ``extractor_cutoffs``).
    """

    check_id = "B11"
    title = "Pretraining-leakage probe"
    explanation = (
        "Compared an entity-and-date-only probe arm, which carries no "
        "document text, against the reference arm on every split both were "
        "evaluated on; a probe that significantly beats the reference arm "
        "without reading any text is reading a memorised outcome, not a "
        "signal in the corpus."
    )
    declaration = _mapping(cell.datasheet.get("pretraining_leakage"))
    if not declaration:
        return _skip(
            check_id,
            title,
            explanation,
            {"declaration": None},
            "The cell declares no pretraining_leakage section, so any LLM "
            "result on this cell is unaudited for pretraining leakage. "
            "Declare pretraining_leakage.probe_arm, .corpus_period and "
            ".extractor_cutoffs in tasks/<cell>/conformance.json once an "
            "entity_date_probe arm has been run for every LLM extractor the "
            "cell reports.",
        )
    probe_arm = declaration.get("probe_arm")
    reference_arm = declaration.get("reference_arm", DEFAULT_LEAKAGE_REFERENCE_ARM)
    corpus_period = declaration.get("corpus_period")
    extractor_cutoffs = declaration.get("extractor_cutoffs")
    attempted = {
        "probe_arm": probe_arm,
        "reference_arm": reference_arm,
        "corpus_period": corpus_period,
        "extractor_cutoffs": extractor_cutoffs,
    }
    if (
        not isinstance(probe_arm, str)
        or not probe_arm.strip()
        or not isinstance(reference_arm, str)
        or not reference_arm.strip()
    ):
        return _fail(
            check_id,
            title,
            explanation,
            {
                **attempted,
                "error": "pretraining_leakage.probe_arm and .reference_arm "
                "must be non-empty strings",
            },
        )
    try:
        start, _end = _parse_corpus_period(corpus_period)
        if not isinstance(extractor_cutoffs, Mapping) or not extractor_cutoffs:
            raise ValueError(
                "pretraining_leakage.extractor_cutoffs must be a non-empty "
                "mapping of model name to 'YYYY-MM'"
            )
        cutoff_months = {
            str(model): _parse_extractor_cutoff(cutoff)
            for model, cutoff in extractor_cutoffs.items()
        }
    except (TypeError, ValueError) as exc:
        return _fail(check_id, title, explanation, {**attempted, "error": str(exc)})
    latest_model = max(cutoff_months, key=lambda model: cutoff_months[model])
    corpus_start_month = start.year * 12 + (start.month - 1)
    if corpus_start_month > cutoff_months[latest_model]:
        return _declared(
            check_id,
            title,
            explanation,
            {
                **attempted,
                "latest_declared_cutoff": {latest_model: extractor_cutoffs[latest_model]},
            },
            f"corpus_period {corpus_period} lies entirely after the latest "
            f"declared extractor cutoff {latest_model}={extractor_cutoffs[latest_model]!r}; "
            "no leakage probe is needed.",
        )
    try:
        probe_entry = _arm_provenance(cell, probe_arm)
    except UnauditableContrast as exc:
        reason = (
            f"{exc}. Populate the extraction cache and add {probe_arm!r} to "
            "the cell's multiseed experiment config, then regenerate its "
            "report, for example: `python -m textpredopt.experiments.run_extract "
            f"--dataset DATASET_CONFIG --extractor configs/extractor/{probe_arm}.yaml "
            "--extraction-cache readwrite` "
            "followed by `python -m textpredopt.harness.multiseed "
            "--config EXPERIMENT_CONFIG "
            "--extraction-cache read`."
        )
        return _error(check_id, title, explanation, {**attempted, "error": reason}, reason)
    if probe_entry.get("extractor") != LEAKAGE_PROBE_EXTRACTOR:
        reason = (
            f"probe arm {probe_arm!r} records extractor type "
            f"{probe_entry.get('extractor')!r}, not {LEAKAGE_PROBE_EXTRACTOR!r}"
        )
        return _error(check_id, title, explanation, {**attempted, "error": reason}, reason)
    wrapped = probe_entry.get("wrapped_extractor")
    if not isinstance(wrapped, Mapping):
        reason = f"probe arm {probe_arm!r} records no wrapped_extractor identity"
        return _error(check_id, title, explanation, {**attempted, "error": reason}, reason)
    wrapped_model = str(_mapping(wrapped.get("identity")).get("model"))
    if wrapped_model not in cutoff_months:
        reason = (
            f"probe arm {probe_arm!r} wraps model {wrapped_model!r}, which is "
            "not among the declared extractor_cutoffs keys "
            f"{sorted(cutoff_months)}"
        )
        return _error(check_id, title, explanation, {**attempted, "error": reason}, reason)
    try:
        _require_report(cell)
        assert cell.multiseed_report is not None
        results = cell.multiseed_report["results"]
        probe_splits = results.get(probe_arm)
        reference_splits = results.get(reference_arm)
        if not isinstance(probe_splits, Mapping) or not isinstance(reference_splits, Mapping):
            raise MissingReportEvidence(
                f"Missing report results for {probe_arm!r} or {reference_arm!r}"
            )
        splits = sorted(set(probe_splits) & set(reference_splits))
        if not splits:
            raise MissingReportEvidence(
                f"{probe_arm!r} and {reference_arm!r} share no evaluated split"
            )
        intervals: dict[str, PairedInterval] = {}
        grouped: dict[str, bool] = {}
        for index, split in enumerate(splits):
            probe_result = _arm_result(cell, probe_arm, split)
            reference_result = _arm_result(cell, reference_arm, split)
            _, _, split_seeds, counts, _ = _verify_paired_alignment(
                cell,
                probe_arm,
                reference_arm,
                split,
                left_result=probe_result,
                right_result=reference_result,
            )
            labels = _document_unit_labels(
                cell, probe_result, split, split_seeds, counts
            )
            grouped[split] = labels is not None
            intervals[split] = paired_bootstrap_interval(
                paired_differences(
                    probe_result["per_instance_regret"],
                    reference_result["per_instance_regret"],
                ),
                unit_labels=labels,
                n_bootstrap=BOOTSTRAP_SAMPLES,
                seed=11000 + index,
            )
    except UnauditableContrast as exc:
        return _error(check_id, title, explanation, {**attempted, "error": str(exc)}, str(exc))
    except (KeyError, TypeError, ValueError) as exc:
        return _fail(check_id, title, explanation, {**attempted, "error": str(exc)})
    contaminated = sorted(
        split for split, interval in intervals.items() if interval.excludes_zero_below
    )
    value = {
        **attempted,
        "splits_evaluated": splits,
        "probe_minus_reference_by_split": {
            split: interval.to_dict() for split, interval in intervals.items()
        },
        "document_grouped_by_split": grouped,
        "contaminated_splits": contaminated,
    }
    return (
        _fail(check_id, title, explanation, value)
        if contaminated
        else _pass(check_id, title, explanation, value)
    )


def _guarded(
    function: Callable[[ConformanceCell], CheckResult], cell: ConformanceCell
) -> CheckResult:
    """Turn an unexpected inability to measure into an explicit failed gate."""

    check_id, title = {
        check_real_decision_maker: ("A1", "Real decision-maker"),
        check_evaluation_mass: ("A2", "Enough evaluation mass"),
        check_non_degenerate_decision: ("A3", "Non-degenerate decision"),
        check_feature_provenance: ("B5", "No snapshot-derived features"),
        check_split_integrity: ("B6", "Split integrity"),
        check_beats_floors: ("B7", "Baseline dominance (informational)"),
        check_oracle_ceiling: ("B8", "Oracle ceiling valid"),
        check_effective_text_sample_size: ("B9", "Effective text sample size"),
        check_seed_replication_independence: (
            "B10",
            "Independent seed replications",
        ),
        check_pretraining_leakage: ("B11", "Pretraining-leakage probe"),
    }[function]
    scaffold_failure = _scaffold_failure(check_id, title, cell)
    if scaffold_failure is not None:
        return scaffold_failure
    try:
        return function(cell)
    except Exception as exc:  # pragma: no cover - last-resort gate containment
        return _fail(
            check_id,
            title,
            "The check refused to guess after its declared measurement could not run.",
            {"error": f"{type(exc).__name__}: {exc}"},
            gating=check_id not in NON_GATING_CHECKS,
        )


def run_admission_checks(cell: ConformanceCell) -> list[CheckResult]:
    """Run the three domain-admission checks A1--A3."""

    return [
        _guarded(check, cell)
        for check in (
            check_real_decision_maker,
            check_evaluation_mass,
            check_non_degenerate_decision,
        )
    ]


def run_conformance_checks(cell: ConformanceCell) -> list[CheckResult]:
    """Run the seven per-cell validity checks B5--B11."""

    return [
        _guarded(check, cell)
        for check in (
            check_feature_provenance,
            check_split_integrity,
            check_beats_floors,
            check_oracle_ceiling,
            check_effective_text_sample_size,
            check_seed_replication_independence,
            check_pretraining_leakage,
        )
    ]
