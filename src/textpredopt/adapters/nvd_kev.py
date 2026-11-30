"""NVD/KEV vulnerability prioritization provider.

Builds one instance per CVE at its publication anchor for the CyberPatch cell
and for the archived CyberActWait cells, which read the same three feeds. The
class name and the ``cyberactwait::`` instance-id prefix are unchanged from the
archived cells on purpose: instance ids key the persistent extraction cache, so
renaming them would silently invalidate every cached extraction.

Set ``as_of_reconstruction`` to rebuild every model input from the CVE change
history as it stood at the anchor rather than reading the crawled record. See
``src/textpredopt/adapters/nvd_kev_history.py`` and ``tasks/cyberpatch_knapsack/datasheet.md``.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

from textpredopt.adapters.base import BaseProvider
from textpredopt.adapters.nvd_kev_history import describes_exploitation, load_change_history
from textpredopt.adapters.nvd_kev_io import load_epss_scores, load_json, load_kev_records, load_nvd_records
from textpredopt.adapters.nvd_kev_preprocess import (
    ANCHOR_CUTOFF_POLICIES,
    choose_epss_from_index,
    compute_kev_label,
    index_epss_by_cve,
    make_act_wait_costs,
    normalize_nvd_vulnerability,
    normalize_nvd_vulnerability_as_of,
    parse_date,
)
from textpredopt.harness.dataset_versioning import VALID_SPLITS
from textpredopt.harness.schemas import Instance, TextDocument
from textpredopt.compat import dataclass, field

TEXT_PROVENANCE_VALUES = {"snapshot_approximation", "anchor_reconstructed"}


def _date_to_iso(value: date | None) -> str | None:
    return value.isoformat() if value is not None else None


@dataclass(slots=True)
class CyberActWaitProvider(BaseProvider):
    dataset_id: str
    nvd_path: str
    kev_path: str | None = None
    epss_path: str | None = None

    split_sizes: dict[str, int] = field(default_factory=dict)

    label_type: str = "kev_within_horizon"
    horizon_days: int = 180

    anchor_policy: str = "published_date"
    include_epss: bool = True
    include_cvss: bool = True
    text_provenance: str = "snapshot_approximation"

    dataset_snapshot_date: str | None = None
    label_observation_date: str | None = None
    allow_censored_negatives: bool = False

    min_publish_date: str | None = None
    max_publish_date: str | None = None

    base_loss: float = 100.0
    base_patch_cost: float = 15.0
    residual_loss_fraction: float = 0.05

    max_records: int | None = None
    include_already_kev: bool = False

    #: Path to the change-history file ``scripts/download_cyberpatch_data.py``
    #: stages next to ``nvd_recent.json``. Required when
    #: ``as_of_reconstruction`` is true.
    change_history_path: str | None = None
    #: Rebuild every model-input field from the CVE change history as it stood
    #: at the anchor, instead of reading the crawled record. Conformance check
    #: ``B5`` rejects the crawled timing; see ``tasks/cyberpatch_knapsack/datasheet.md``.
    as_of_reconstruction: bool = False
    anchor_cutoff_policy: str = "published_timestamp"

    _metadata: dict[str, Any] = field(default_factory=dict, repr=False)

    def build(self, split: str, seed: int) -> list[Instance]:
        """Return one split's instances. Selection here is seed-independent."""

        del seed
        self.validate_split(split)
        return self._build_all_splits()[split]

    def build_all(self, seed: int) -> dict[str, list[Instance]]:
        """Return every split's instances in one pass over the staged records."""

        del seed
        return self._build_all_splits()

    def _kev_release_date(self) -> date | None:
        """Return the release date of the staged KEV catalogue, if it states one."""

        if not self.kev_path:
            return None
        try:
            payload = load_json(self.kev_path)
        except FileNotFoundError:
            return None
        if not isinstance(payload, dict):
            return None
        return parse_date(payload.get("dateReleased"))

    def _label_observation_date(self, kev_by_cve: dict[str, dict[str, Any]]) -> date | None:
        released = self._kev_release_date()
        configured = parse_date(self.label_observation_date)
        if configured is not None:
            # KEV is append-only, so a configured observation date later than
            # the staged catalogue's release date silently reads every listing
            # made in between as "not yet known" and under-counts positives.
            if released is not None and configured > released:
                raise ValueError(
                    f"label_observation_date {configured.isoformat()} is later than the "
                    f"staged KEV catalogue's release date {released.isoformat()}; "
                    "restage the catalogue or lower the declared observation date"
                )
            return configured
        if released is not None:
            return released
        kev_dates = [
            parsed
            for record in kev_by_cve.values()
            for parsed in [parse_date(record.get("dateAdded") or record.get("kevDate"))]
            if parsed is not None
        ]
        if kev_dates:
            return max(kev_dates)
        return parse_date(self.dataset_snapshot_date)

    def _validate_provenance(self) -> None:
        """Reject a provenance declaration the construction does not deliver."""

        if self.text_provenance not in TEXT_PROVENANCE_VALUES:
            raise ValueError(
                "text_provenance must be 'snapshot_approximation' or "
                "'anchor_reconstructed'"
            )
        if self.anchor_cutoff_policy not in ANCHOR_CUTOFF_POLICIES:
            raise ValueError(
                f"anchor_cutoff_policy must be one of {ANCHOR_CUTOFF_POLICIES}: "
                f"{self.anchor_cutoff_policy!r}"
            )
        if self.as_of_reconstruction:
            if not self.change_history_path:
                raise ValueError(
                    "as_of_reconstruction requires change_history_path; stage it with "
                    "scripts/download_cyberpatch_data.py"
                )
            if self.text_provenance != "anchor_reconstructed":
                raise ValueError(
                    "as_of_reconstruction requires text_provenance="
                    "'anchor_reconstructed'"
                )
        elif self.text_provenance == "anchor_reconstructed":
            raise ValueError(
                "text_provenance='anchor_reconstructed' requires "
                "as_of_reconstruction=true; the flag alone reconstructs nothing"
            )

    def _build_all_splits(self) -> dict[str, list[Instance]]:
        self._validate_provenance()
        history = (
            load_change_history(self.change_history_path)
            if self.as_of_reconstruction and self.change_history_path
            else {}
        )
        counts = {
            "as_of_reconstruction": bool(self.as_of_reconstruction),
            "anchor_cutoff_policy": self.anchor_cutoff_policy,
            "source_records": 0,
            "eligible_candidates": 0,
            "dropped_no_description": 0,
            "dropped_rejected": 0,
            "dropped_no_change_history": 0,
            "description_differs_from_snapshot": 0,
            "cvss_differs_from_snapshot": 0,
            "cwe_differs_from_snapshot": 0,
            "missing_cvss_at_anchor": 0,
            "missing_cwe_at_anchor": 0,
            "exploitation_naming_descriptions": 0,
        }
        kev_by_cve = load_kev_records(self.kev_path) if self.kev_path else {}
        epss_by_date = (
            load_epss_scores(self.epss_path)
            if self.include_epss and self.epss_path and Path(self.epss_path).exists()
            else {}
        )
        epss_index = index_epss_by_cve(epss_by_date)
        label_observed_through = self._label_observation_date(kev_by_cve)
        min_date = parse_date(self.min_publish_date)
        max_date = parse_date(self.max_publish_date)
        candidates: list[dict[str, Any]] = []
        for raw in load_nvd_records(self.nvd_path):
            counts["source_records"] += 1
            if self.as_of_reconstruction:
                snapshot = normalize_nvd_vulnerability(raw)
                if snapshot["published_date"] is None:
                    continue
                events = history.get(snapshot["cve_id"], [])
                if not events:
                    counts["dropped_no_change_history"] += 1
                    continue
                normalized = normalize_nvd_vulnerability_as_of(
                    raw, events, policy=self.anchor_cutoff_policy
                )
            else:
                normalized = normalize_nvd_vulnerability(raw)
            if normalized["is_rejected"]:
                counts["dropped_rejected"] += 1
                continue
            if not normalized["description"]:
                counts["dropped_no_description"] += 1
                continue
            anchor_date = normalized["published_date"]
            if anchor_date is None:
                continue
            if self.anchor_policy != "published_date":
                raise ValueError(f"Unsupported anchor_policy: {self.anchor_policy}")
            if min_date is not None and anchor_date < min_date:
                continue
            if max_date is not None and anchor_date > max_date:
                continue
            target_end = anchor_date + timedelta(days=int(self.horizon_days))
            if (
                not self.allow_censored_negatives
                and label_observed_through is not None
                and target_end > label_observed_through
            ):
                continue
            label, kev_date = compute_kev_label(
                normalized["cve_id"],
                anchor_date,
                self.horizon_days,
                kev_by_cve,
                label_observed_through=label_observed_through,
            )
            parsed_kev_date = parse_date(kev_date)
            if (
                not self.include_already_kev
                and parsed_kev_date is not None
                and parsed_kev_date <= anchor_date
            ):
                continue
            normalized["anchor_date"] = anchor_date
            normalized["target_end"] = target_end
            normalized["label"] = label
            normalized["kev_date"] = kev_date
            normalized["label_observation_date"] = label_observed_through
            normalized["epss"] = choose_epss_from_index(
                normalized["cve_id"], anchor_date, epss_index
            )
            counts["eligible_candidates"] += 1
            if describes_exploitation(normalized["description"]):
                counts["exploitation_naming_descriptions"] += 1
            if normalized["missing_cvss"]:
                counts["missing_cvss_at_anchor"] += 1
            if normalized["cwe_id"] is None:
                counts["missing_cwe_at_anchor"] += 1
            differs = normalized.get("differs_from_snapshot") or {}
            for field_name in ("description", "cvss", "cwe"):
                if differs.get(field_name):
                    counts[f"{field_name}_differs_from_snapshot"] += 1
            candidates.append(normalized)

        candidates.sort(key=lambda item: (item["anchor_date"], item["cve_id"]))
        if self.max_records is not None:
            candidates = candidates[: int(self.max_records)]
        self._metadata = counts

        output: dict[str, list[Instance]] = {split: [] for split in VALID_SPLITS}
        cursor = 0
        for split in VALID_SPLITS:
            size = int(self.split_sizes.get(split, 0))
            rows = candidates[cursor : cursor + size]
            cursor += size
            output[split] = [self._instance_from_row(row, split) for row in rows]
        return output

    def _feature_as_of(
        self, row: dict[str, Any], epss: dict[str, Any]
    ) -> dict[str, Any]:
        """Return the as-of timestamp every emitted feature was derived from.

        This lives in ``optimization_metadata`` rather than in
        ``structured_covariates``. A timestamp placed among the covariates
        becomes a one-hot column in the predictor's feature matrix, which is
        not what carrying provenance means; keeping it out of the covariates is
        the same choice the StockNet provider makes for its anchor date.
        """

        return {
            "cutoff": row.get("as_of_cutoff"),
            "policy": row.get("as_of_policy", "snapshot"),
            "reconstructed": bool(self.as_of_reconstruction),
            "description": row.get("description_as_of"),
            "cvss": row.get("cvss_as_of"),
            "cvss_version": row.get("cvss_version"),
            "cwe": row.get("cwe_as_of"),
            "references": row.get("reference_as_of"),
            "reference_count": row.get("reference_count_as_of"),
            "epss": epss.get("epss_feature_date"),
            "differs_from_snapshot": row.get("differs_from_snapshot"),
        }

    def build_metadata(self) -> dict[str, Any]:
        """Return the construction counts a dataset manifest records."""

        if not self._metadata:
            self._build_all_splits()
        return dict(self._metadata)

    def _instance_from_row(self, row: dict[str, Any], split: str) -> Instance:
        cve_id = str(row["cve_id"])
        anchor_date: date = row["anchor_date"]
        target_end: date = row["target_end"]
        label = int(row["label"])
        epss = dict(row["epss"])
        cwe_id = row.get("cwe_id")
        costs = make_act_wait_costs(
            row,
            base_loss=self.base_loss,
            base_patch_cost=self.base_patch_cost,
            residual_loss_fraction=self.residual_loss_fraction,
            use_cvss=self.include_cvss,
        )
        context = {
            "task_type": "cyber_threshold_act_wait",
            "anchor_date": anchor_date.isoformat(),
            "horizon_days": int(self.horizon_days),
            "label_type": self.label_type,
            "label_observation_date": _date_to_iso(row.get("label_observation_date")),
        }
        if split == "test_ood_style":
            context["ood_style_fallback"] = True
        if split == "test_ood_regime":
            context["ood_regime_fallback"] = True
        sku = {
            "sku_id": cve_id,
            "cvss_base_score": float(row["cvss_base_score"]) if self.include_cvss else 0.0,
            "cvss_attack_vector": str(row["cvss_attack_vector"]) if self.include_cvss else "unknown",
            "cvss_attack_complexity": (
                str(row["cvss_attack_complexity"]) if self.include_cvss else "unknown"
            ),
            "cvss_privileges_required": (
                str(row["cvss_privileges_required"]) if self.include_cvss else "unknown"
            ),
            "cvss_user_interaction": (
                str(row["cvss_user_interaction"]) if self.include_cvss else "unknown"
            ),
            "cwe_id": cwe_id or "unknown",
            "has_cwe": cwe_id is not None,
            "published_age_days": 0.0,
            "epss_at_anchor": float(epss["epss_at_anchor"]) if self.include_epss else 0.0,
            "epss_percentile_at_anchor": (
                float(epss["epss_percentile_at_anchor"]) if self.include_epss else 0.0
            ),
            "epss_feature_date": epss["epss_feature_date"] if self.include_epss else None,
            "missing_epss": bool(epss["missing_epss"]) if self.include_epss else True,
            "missing_cvss": bool(row["missing_cvss"]) if self.include_cvss else True,
        }
        return Instance(
            instance_id=f"cyberactwait::{cve_id}::{anchor_date.isoformat()}",
            split=split,
            text_docs=[
                TextDocument(
                    doc_id=f"{cve_id}-nvd-description",
                    doc_type="cve_description",
                    text=str(row["description"]),
                    metadata={
                        "cve_id": cve_id,
                        "source": "nvd",
                        "published_date": anchor_date.isoformat(),
                        "anchor_date": anchor_date.isoformat(),
                        "text_provenance": self.text_provenance,
                        "text_as_of": row.get("description_as_of"),
                    },
                )
            ],
            structured_covariates={"context": context, "skus": [sku]},
            semantic_targets_optional=None,
            uncertainty_targets={
                "sku_targets": [
                    {
                        "sku_id": cve_id,
                        "realized_demand": float(label),
                        "realized_risk_event": int(label),
                        "label_type": self.label_type,
                        "kev_date": row["kev_date"],
                        "target_start": anchor_date.isoformat(),
                        "target_end": target_end.isoformat(),
                        "oracle_quantiles": {
                            "q10": float(label),
                            "q50": float(label),
                            "q90": float(label),
                        },
                    }
                ]
            },
            optimization_metadata={
                "optimizer_type": "threshold_act_wait",
                "text_provenance": self.text_provenance,
                "anchor_date": anchor_date.isoformat(),
                # The catalogue's own listing date, before any observation-date
                # censoring. A materializer that re-censors a prebuilt pool at
                # a later observation date needs the uncensored value; the
                # target's own kev_date is already censored.
                "kev_catalogue_date": row["kev_date"],
                "feature_as_of": self._feature_as_of(row, epss),
                "sku_params": [
                    {
                        "sku_id": cve_id,
                        "patch_cost": float(costs["patch_cost"]),
                        "wait_cost": float(costs["wait_cost"]),
                        "loss_if_exploited": float(costs["loss_if_exploited"]),
                        "residual_loss_if_patched": float(costs["residual_loss_if_patched"]),
                    }
                ],
            },
        )
