"""Split an evaluation into declared subgroups defined by anchor-time covariates.

The benchmark's question is *when* text is decision-useful, not only whether it
is on average.  A cell can declare subgroups so every arm is scored twice: once
on the whole split, and once on the instances a covariate marks out -- days of
high realised volatility, say, where the news that text carries plausibly moves
a decision that price history alone would get wrong.

Three properties keep a subgroup honest, and this module enforces all three:

* **The covariate is as-of-anchor.**  It is read from the instance's structured
  covariates, which `B5` already audits for snapshot timing.  No outcome, and
  no field the decision could not see, can define a subgroup.
* **The threshold comes from training data.**  A quantile rule is evaluated on
  the seed's own training split and then applied unchanged to every evaluation
  split, so no evaluation instance helps decide which subgroup it lands in.
* **The membership is identical for every arm.**  Masks are computed once per
  (seed, split) from the instances, never from an arm's predictions or its
  extracted features, so a subgroup contrast compares arms rather than
  comparing each arm to a subset it chose for itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from textpredopt.harness.schemas import Instance

#: Rules a subgroup may use to turn a covariate into membership.
SUBGROUP_RULES = ("at_or_above_train_quantile", "below_train_quantile")

#: How a per-SKU covariate is reduced to one value per instance.
SUBGROUP_AGGREGATES = ("mean", "max", "min")


@dataclass(frozen=True)
class SubgroupSpec:
    """One declared subgroup: a covariate, an aggregate, and a threshold rule."""

    name: str
    covariate: str
    rule: str
    quantile: float
    aggregate: str = "mean"

    def describe(self) -> str:
        """Return a one-line human description of the membership rule."""

        side = "at or above" if self.rule == "at_or_above_train_quantile" else "below"
        return (
            f"instances whose {self.aggregate} `{self.covariate}` is {side} the "
            f"{self.quantile:g} quantile of the training split"
        )


def parse_subgroups(experiment: Mapping[str, Any]) -> list[SubgroupSpec]:
    """Return the subgroups an experiment config declares, validating each."""

    declared = experiment.get("subgroups") or []
    if not isinstance(declared, list):
        raise ValueError("experiment.subgroups must be a list")
    specs: list[SubgroupSpec] = []
    seen: set[str] = set()
    for entry in declared:
        if not isinstance(entry, Mapping):
            raise ValueError("Each subgroup must be a mapping")
        name = str(entry.get("name", "")).strip()
        covariate = str(entry.get("covariate", "")).strip()
        rule = str(entry.get("rule", "at_or_above_train_quantile"))
        aggregate = str(entry.get("aggregate", "mean"))
        if not name or not covariate:
            raise ValueError("A subgroup needs a name and a covariate")
        if name in seen:
            raise ValueError(f"Duplicate subgroup name: {name}")
        if rule not in SUBGROUP_RULES:
            raise ValueError(f"Unsupported subgroup rule {rule!r}; use {SUBGROUP_RULES}")
        if aggregate not in SUBGROUP_AGGREGATES:
            raise ValueError(
                f"Unsupported subgroup aggregate {aggregate!r}; use {SUBGROUP_AGGREGATES}"
            )
        quantile = float(entry.get("quantile", 0.5))
        if not 0.0 < quantile < 1.0:
            raise ValueError("A subgroup quantile must lie strictly between 0 and 1")
        seen.add(name)
        specs.append(SubgroupSpec(name, covariate, rule, quantile, aggregate))
    return specs


def instance_values(instances: Sequence[Instance], spec: SubgroupSpec) -> list[float]:
    """Return one covariate value per instance, aggregated across its SKUs.

    An instance missing the covariate on every SKU raises rather than silently
    landing outside the subgroup: a subgroup that quietly empties itself would
    report a contrast over no data.
    """

    values: list[float] = []
    for instance in instances:
        skus = instance.structured_covariates.get("skus")
        if not isinstance(skus, list) or not skus:
            raise ValueError(
                f"Instance {instance.instance_id} carries no skus for subgroup "
                f"{spec.name!r}"
            )
        present = [
            float(sku[spec.covariate])
            for sku in skus
            if isinstance(sku, Mapping) and isinstance(sku.get(spec.covariate), (int, float))
        ]
        if not present:
            raise ValueError(
                f"Covariate {spec.covariate!r} is absent from every sku of instance "
                f"{instance.instance_id}, so subgroup {spec.name!r} cannot be measured"
            )
        if spec.aggregate == "mean":
            values.append(float(np.mean(present)))
        elif spec.aggregate == "max":
            values.append(float(np.max(present)))
        else:
            values.append(float(np.min(present)))
    return values


def train_threshold(train_instances: Sequence[Instance], spec: SubgroupSpec) -> float:
    """Return the subgroup threshold, read from training instances only."""

    return float(np.quantile(instance_values(train_instances, spec), spec.quantile))


def membership(
    instances: Sequence[Instance], spec: SubgroupSpec, threshold: float
) -> list[bool]:
    """Return, per instance, whether it belongs to the subgroup."""

    values = instance_values(instances, spec)
    if spec.rule == "at_or_above_train_quantile":
        return [value >= threshold for value in values]
    return [value < threshold for value in values]


def masked_by_seed(
    per_seed_values: Sequence[Sequence[float]], per_seed_masks: Sequence[Sequence[bool]]
) -> list[list[float]]:
    """Return per-seed values keeping only the instances the mask selects."""

    if len(per_seed_values) != len(per_seed_masks):
        raise ValueError("Subgroup masks and per-seed values must cover the same seeds")
    selected: list[list[float]] = []
    for values, mask in zip(per_seed_values, per_seed_masks):
        if len(values) != len(mask):
            raise ValueError(
                "A subgroup mask must align with the instances its arm scored"
            )
        selected.append([value for value, keep in zip(values, mask) if keep])
    return selected


def counts(per_seed_masks: Iterable[Sequence[bool]]) -> dict[str, int]:
    """Return how many instances the subgroup holds, and how many it could."""

    inside = 0
    total = 0
    for mask in per_seed_masks:
        inside += sum(1 for keep in mask if keep)
        total += len(mask)
    return {"instances": inside, "instances_available": total}
