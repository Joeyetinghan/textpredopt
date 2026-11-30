"""Train-fitted pseudonymized views over materialized StockNet origins.

The provider keeps benchmark joins and scoring data private inside ``Instance``
objects while exposing a sanitized ``text_docs`` view to representations.  It
fits one map from the raw training split for each origin and reuses that map for
validation and every test split.  Only document text is transformed; source
document identifiers and metadata are removed from the public document view.

``materialize_stocknet_pseudonymized_view`` writes a sibling set of transformed
JSONL files.  It refuses to write into or over the raw source directory and
stores only safe provenance, never the HMAC secret or the reversible mapping.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from textpredopt.benchmark.io import read_jsonl, write_json, write_jsonl
from textpredopt.benchmark.registry import VALID_SPLITS
from textpredopt.benchmark.schemas import Instance, TextDocument
from textpredopt.data.materialized_provider import MaterializedInstanceProvider
from textpredopt.representations.stocknet_pseudonymization import (
    CONTRACT as STOCKNET_PSEUDONYMIZATION_CONTRACT_V1,
    RawIdentifierLeakageError,
    StockNetOriginPseudonymizer,
    fit_stocknet_pseudonymizer,
)
from textpredopt.representations.stocknet_pseudonymization_v2 import (
    CONTRACT as STOCKNET_PSEUDONYMIZATION_CONTRACT_V2,
    StockNetOriginPseudonymizerV2,
    fit_stocknet_pseudonymizer_v2,
)


def _training_records(instances: list[Instance]) -> list[dict[str, Any]]:
    """Build fit records from train text and its private train ticker joins.

    The ticker is read from anchor covariates rather than target records.  It
    is used only to fit the private origin map and never copied into the
    transformed public documents.
    """

    records: list[dict[str, Any]] = []
    for instance in instances:
        structured = instance.structured_covariates
        skus = structured.get("skus", []) if isinstance(structured, dict) else []
        ticker_values = [
            str(sku["sku_id"])
            for sku in skus
            if isinstance(sku, dict) and sku.get("sku_id") not in (None, "")
        ]
        if len(ticker_values) > 1:
            raise ValueError(
                "StockNet pseudonymized materialization expects one private ticker per instance"
            )
        for document in instance.text_docs:
            record: dict[str, Any] = {"split": "train", "text": document.text}
            if len(ticker_values) == 1:
                record["ticker"] = ticker_values[0]
            records.append(record)
    return records


def _public_document_copy(
    instance: Instance,
    pseudonymizer: StockNetOriginPseudonymizer | StockNetOriginPseudonymizerV2,
    *,
    split: str,
) -> list[TextDocument]:
    """Create model-facing docs without source IDs or source metadata."""

    provenance = pseudonymizer.public_provenance
    structured = instance.structured_covariates
    skus = structured.get("skus", []) if isinstance(structured, dict) else []
    ticker_values = [
        str(sku["sku_id"])
        for sku in skus
        if isinstance(sku, dict) and sku.get("sku_id") not in (None, "")
    ]
    if len(ticker_values) != 1:
        raise ValueError(
            "StockNet public documents require exactly one private ticker per instance"
        )
    # This stable opaque value lets direct prediction use the same entity
    # pseudonym as the tweet text without forwarding the private routing key.
    # The profile remains a separate origin-level object and contains no map.
    public_asset_id = pseudonymizer.opaque_id("ticker", ticker_values[0])
    profile = {
        key: provenance[key]
        for key in (
            "contract",
            "version",
            "origin_id",
            "salt_id",
            "mapping_digest",
            "train_fit_digest",
        )
    }
    documents = [
        TextDocument(
            # The source tweet ID can contain provider-specific identifiers.
            # Stable within-instance ordinals preserve document ordering while
            # keeping that private join field out of model-facing records.
            doc_id=f"document-{index:04d}",
            text=pseudonymizer.transform_text(document.text, split=split),
            doc_type=document.doc_type,
            metadata={
                "stocknet_pseudonymization_profile": dict(profile),
                "stocknet_public_asset_id": public_asset_id,
            },
        )
        for index, document in enumerate(instance.text_docs)
    ]
    public_payload = [document.to_dict() for document in documents]
    pseudonymizer.assert_payload_safe(public_payload)
    return documents


class StockNetPseudonymizedMaterializedProvider(MaterializedInstanceProvider):
    """Materialized StockNet provider with one private map per origin.

    ``secret`` must come from a private environment variable or local caller;
    the provider never writes it or the fitted map.  When constructed through
    the provider registry, the secret is read from
    ``STOCKNET_PSEUDONYMIZATION_SECRET`` (or the configured environment name).
    """

    def __init__(
        self,
        dataset_id: str,
        instances_dir: str,
        *,
        secret: str | bytes | bytearray,
        origin_id_template: str = "stocknet-origin-{seed}",
        salt_id: str | None = None,
        ticker_lexicon: Any = None,
        company_aliases: Any = None,
        source_manifest: str | None = None,
        text_provenance: str | None = None,
        pseudonymization_contract: str = STOCKNET_PSEUDONYMIZATION_CONTRACT_V1,
    ) -> None:
        super().__init__(
            dataset_id=dataset_id,
            instances_dir=instances_dir,
            source_manifest=source_manifest,
            text_provenance=text_provenance,
        )
        if not origin_id_template or "{seed}" not in origin_id_template:
            raise ValueError("origin_id_template must contain the literal {seed}")
        self._secret = secret
        self.origin_id_template = str(origin_id_template)
        self.salt_id = salt_id
        self.ticker_lexicon = ticker_lexicon
        self.company_aliases = company_aliases
        if pseudonymization_contract not in {
            STOCKNET_PSEUDONYMIZATION_CONTRACT_V1,
            STOCKNET_PSEUDONYMIZATION_CONTRACT_V2,
        }:
            raise ValueError("unsupported StockNet pseudonymization contract")
        self.pseudonymization_contract = pseudonymization_contract
        self._pseudonymizers: dict[
            int, StockNetOriginPseudonymizer | StockNetOriginPseudonymizerV2
        ] = {}

    def _origin_pseudonymizer(
        self, seed: int
    ) -> StockNetOriginPseudonymizer | StockNetOriginPseudonymizerV2:
        seed = int(seed)
        cached = self._pseudonymizers.get(seed)
        if cached is not None:
            return cached
        # Call the base implementation directly to avoid recursively applying
        # the public view while fitting.  This opens only train.jsonl.
        training = MaterializedInstanceProvider.build(self, "train", seed=seed)
        train_instances = [item for item in training if isinstance(item, Instance)]
        if not train_instances:
            raise ValueError(f"StockNet origin seed {seed} has no train instances")
        fit = (
            fit_stocknet_pseudonymizer_v2
            if self.pseudonymization_contract == STOCKNET_PSEUDONYMIZATION_CONTRACT_V2
            else fit_stocknet_pseudonymizer
        )
        pseudonymizer = fit(
            _training_records(train_instances),
            origin_id=self.origin_id_template.format(seed=seed),
            secret=self._secret,
            salt_id=self.salt_id,
            ticker_lexicon=self.ticker_lexicon,
            company_aliases=self.company_aliases,
        )
        self._pseudonymizers[seed] = pseudonymizer
        return pseudonymizer

    def provenance_for_seed(self, seed: int) -> dict[str, Any]:
        """Return safe public provenance for one fitted origin."""

        return self._origin_pseudonymizer(seed).public_provenance

    def build(self, split: str, seed: int) -> list[Instance]:
        self.validate_split(split)
        self._validate_source_manifest(seed)
        pseudonymizer = self._origin_pseudonymizer(seed)
        # MaterializedInstanceProvider prepares a fresh set of objects on every
        # read, so replacing only text_docs cannot mutate source JSONL or a
        # cached train record.
        instances = MaterializedInstanceProvider.build(self, split, seed=seed)
        rows = [item for item in instances if isinstance(item, Instance)]
        for instance in rows:
            instance.text_docs = _public_document_copy(
                instance, pseudonymizer, split=split
            )
        return rows


def _membership_digest(instances_by_split: dict[str, list[Instance]]) -> str:
    private_membership = {
        split: sorted(instance.instance_id for instance in rows)
        for split, rows in sorted(instances_by_split.items())
    }
    payload = json.dumps(
        private_membership,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def materialize_stocknet_pseudonymized_view(
    source_instances_dir: str | Path,
    output_instances_dir: str | Path,
    *,
    origin_id: str,
    secret: str | bytes | bytearray,
    salt_id: str | None = None,
    ticker_lexicon: Any = None,
    company_aliases: Any = None,
    seed: int = 0,
    pseudonymization_contract: str = STOCKNET_PSEUDONYMIZATION_CONTRACT_V1,
) -> dict[str, Any]:
    """Write a pseudonymized sibling view of one origin's split files.

    The source directory must already contain all benchmark split JSONL files.
    The output directory must be new and must not contain the source.  Private
    ``Instance`` joins, targets, structured covariates, and optimizer metadata
    are preserved to support local scoring; only the documents visible to text
    representations are replaced with sanitized copies.
    """

    source = Path(source_instances_dir).expanduser().resolve()
    destination = Path(output_instances_dir).expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"StockNet source instances directory not found: {source}")
    if source == destination or destination.is_relative_to(source) or source.is_relative_to(destination):
        raise ValueError("pseudonymized output must be a disjoint sibling of the raw source")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite pseudonymized output: {destination}")

    origin_template = (
        origin_id if "{seed}" in origin_id else f"{origin_id}-seed-{{seed}}"
    )
    provider = StockNetPseudonymizedMaterializedProvider(
        dataset_id="stocknet_portfolio_rolling",
        instances_dir=str(source),
        secret=secret,
        origin_id_template=origin_template,
        salt_id=salt_id,
        ticker_lexicon=ticker_lexicon,
        company_aliases=company_aliases,
        pseudonymization_contract=pseudonymization_contract,
    )

    source_by_split: dict[str, list[Instance]] = {}
    public_by_split: dict[str, list[Instance]] = {}
    for split in VALID_SPLITS:
        raw_path = source / f"{split}.jsonl"
        if not raw_path.is_file():
            raise FileNotFoundError(f"StockNet source split file not found: {raw_path}")
        source_rows = read_jsonl(raw_path, loader=Instance.from_dict)
        source_by_split[split] = [item for item in source_rows if isinstance(item, Instance)]
        public_by_split[split] = provider.build(split, seed=int(seed))
        raw_ids = [item.instance_id for item in source_by_split[split]]
        public_ids = [item.instance_id for item in public_by_split[split]]
        if raw_ids != public_ids:
            raise RawIdentifierLeakageError(
                f"StockNet pseudonymization changed {split} instance membership or ordering"
            )
        for raw, public in zip(source_by_split[split], public_by_split[split]):
            # These fields are private scoring data and must remain byte-for-
            # byte equivalent after the public text view is made.
            if (
                raw.split != public.split
                or raw.structured_covariates != public.structured_covariates
                or raw.semantic_targets_optional != public.semantic_targets_optional
                or raw.uncertainty_targets != public.uncertainty_targets
                or raw.optimization_metadata != public.optimization_metadata
            ):
                raise RawIdentifierLeakageError(
                    f"StockNet pseudonymization changed private fields in {split}"
                )

    pseudonymizer = provider._origin_pseudonymizer(int(seed))
    provenance: dict[str, Any] = {
        "materialization_contract": (
            "stocknet_pseudonymized_materialized_view_v2"
            if pseudonymization_contract == STOCKNET_PSEUDONYMIZATION_CONTRACT_V2
            else "stocknet_pseudonymized_materialized_view_v1"
        ),
        "pseudonymization": pseudonymizer.public_provenance,
        "split_counts": {
            split: len(public_by_split[split]) for split in VALID_SPLITS
        },
        "instance_membership_digest": _membership_digest(source_by_split),
        "document_policy": "text_only; source_doc_id_and_metadata_removed",
        "view_visibility": "private_scoring_view; benchmark_inputs_are_pseudonymized",
    }
    pseudonymizer.assert_payload_safe(provenance)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    for split in VALID_SPLITS:
        write_jsonl(public_by_split[split], destination / f"{split}.jsonl")
    manifest_path = destination / "stocknet_pseudonymization_provenance.json"
    write_json(provenance, manifest_path)
    return provenance


def provider_from_config(dataset_config: dict[str, Any]) -> StockNetPseudonymizedMaterializedProvider:
    """Create a registered provider from safe config and local env secret."""

    secret_env = str(
        dataset_config.get(
            "pseudonymization_secret_env", "STOCKNET_PSEUDONYMIZATION_SECRET"
        )
    )
    secret = os.environ.get(secret_env)
    if not secret:
        raise ValueError(
            f"StockNet pseudonymization requires private environment variable {secret_env}"
        )
    return StockNetPseudonymizedMaterializedProvider(
        dataset_id=dataset_config["dataset_id"],
        instances_dir=dataset_config["instances_dir"],
        source_manifest=dataset_config.get("source_manifest"),
        secret=secret,
        origin_id_template=str(
            dataset_config.get(
                "origin_id_template", "stocknet-origin-{seed}"
            )
        ),
        salt_id=dataset_config.get("pseudonymization_salt_id"),
        ticker_lexicon=dataset_config.get("ticker_lexicon"),
        company_aliases=dataset_config.get("company_aliases"),
        pseudonymization_contract=str(
            dataset_config.get(
                "pseudonymization_contract", STOCKNET_PSEUDONYMIZATION_CONTRACT_V1
            )
        ),
    )
