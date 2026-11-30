"""Run aggregation."""

from __future__ import annotations

from collections.abc import Sequence
import json
from typing import Any

from textpredopt.benchmark.schemas import DecisionRecord, ExtractionRecord, Instance, PredictionRecord
from textpredopt.eval.decision_metrics import evaluate_decisions
from textpredopt.eval.extraction_metrics import evaluate_extractions
from textpredopt.eval.prediction_metrics import evaluate_predictions


def _record_policy(record: PredictionRecord) -> dict[str, Any] | None:
    """Return a record's resolved output policy for either prediction branch."""

    policy = getattr(record, "output_policy", None)
    if policy is not None:
        if isinstance(policy, dict):
            return dict(policy)
        identity = getattr(policy, "identity", None)
        if callable(identity):
            resolved = identity()
            if isinstance(resolved, dict):
                return dict(resolved)
        raise ValueError("Prediction record output_policy must be a mapping")
    policy_id = getattr(record, "output_policy_id", None)
    if policy_id is not None:
        return {"policy_id": str(policy_id)}
    return None


def aggregate_run(
    *,
    run_id: str,
    instances: list[Instance],
    extractions: list[ExtractionRecord],
    predictions: list[PredictionRecord],
    decisions: list[DecisionRecord],
    predictor_metadata: dict[str, Any] | None = None,
    decision_event_keys: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Summarise one run, weighting each decision event equally when coupled."""

    prediction_metrics = evaluate_predictions(instances, predictions)
    if predictor_metadata:
        # Metrics establish the branch and its metric name.  Metadata may add
        # provenance, but cannot relabel a binary Brier group as quantile
        # pinball (or vice versa).
        metadata_kind = predictor_metadata.get("prediction_kind")
        if metadata_kind is not None and metadata_kind != prediction_metrics.get(
            "prediction_kind"
        ):
            raise ValueError("Predictor metadata prediction_kind disagrees with records")
        metadata_metric = predictor_metadata.get("metric")
        if metadata_metric is not None and metadata_metric != prediction_metrics.get(
            "metric"
        ):
            raise ValueError("Predictor metadata metric disagrees with records")
        for key, value in predictor_metadata.items():
            # Keep lossless record-derived metadata when an older artifact
            # omitted the field rather than replacing it with ``None``.
            if value is None and key in prediction_metrics:
                continue
            prediction_metrics[key] = value
    record_policies = [_record_policy(record) for record in predictions]
    policy_ids = {
        str(policy["policy_id"])
        for policy in record_policies
        if policy is not None and policy.get("policy_id") is not None
    }
    if policy_ids:
        if len(policy_ids) != 1 or any(
            policy is None for policy in record_policies
        ):
            raise ValueError(
                "One run cannot mix output-domain policies in prediction records"
            )
        # The run metadata is the authoritative full policy identity.  A
        # record-level policy id is only a consistency check; accepting it as
        # the complete metadata would make reports lossy and would allow an
        # artifact with a forged or stale policy id to pass through.
        policy = (
            predictor_metadata.get("output_policy")
            if predictor_metadata is not None
            else None
        )
        if policy is None:
            raise ValueError(
                "Output-domain prediction records require matching policy metadata"
            )
        if not isinstance(policy, dict) or policy.get("policy_id") != next(iter(policy_ids)):
            raise ValueError(
                "Output-domain prediction records require matching policy metadata"
            )
        full_record_policies = [
            record_policy
            for record_policy in record_policies
            if record_policy is not None and set(record_policy) != {"policy_id"}
        ]
        if full_record_policies:
            if len(full_record_policies) != len(record_policies):
                raise ValueError(
                    "Output-domain prediction records must retain full policy identity"
                )
            record_policy_keys = {
                json.dumps(value, sort_keys=True, separators=(",", ":"))
                for value in full_record_policies
            }
            metadata_policy_key = json.dumps(
                policy, sort_keys=True, separators=(",", ":")
            )
            if len(record_policy_keys) != 1 or metadata_policy_key not in record_policy_keys:
                raise ValueError(
                    "Output-domain prediction records require matching policy metadata"
                )
        projection_counts = [
            int(
                getattr(
                    record,
                    "probability_projection_count",
                    getattr(record, "projection_count", 0),
                )
            )
            for record in predictions
        ]
        prediction_metrics["output_domain_projection"] = {
            "policy": policy,
            "policy_id": next(iter(policy_ids)),
            "projected_record_count": int(sum(count > 0 for count in projection_counts)),
            "projected_value_count": int(sum(projection_counts)),
            "record_count": int(len(predictions)),
        }
    return {
        "run_id": run_id,
        "extraction": evaluate_extractions(instances, extractions),
        "prediction": prediction_metrics,
        "decision": evaluate_decisions(decisions, event_keys=decision_event_keys),
    }
