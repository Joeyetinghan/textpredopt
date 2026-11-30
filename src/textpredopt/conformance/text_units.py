"""Document-level resampling units for the text checks.

The report's inference unit is one regret per instance. That is the right unit
only when each instance carries its own documents. It is not the right unit
when two instances share a document: their errors are then correlated through
the text they share, and resampling instances independently counts one draw
twice.

This module names the unit the text actually varies over. Two instances belong
to the same document group when their document sets have identical content, so
the group is a property of the text rather than of an upstream identifier. An
instance with no documents is its own group, because sharing nothing is not
sharing something.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Sequence
from unicodedata import normalize

from textpredopt.harness.schemas import Instance, TextDocument

EMPTY_DOCUMENT_GROUP_PREFIX = "no-documents:"
"""Label prefix for an instance that carries no text at all."""


def document_group_label(instance: Instance) -> str:
    """Return a content digest of one instance's document set.

    Document ids are excluded. The same text reposted under a new id is the
    same text, and an extractor reading it produces the same features, so the
    dependence between two instances carrying it is real whatever the upstream
    ids say. An instance with no documents gets a label unique to itself.
    """

    texts = sorted(str(document.text) for document in instance.text_docs)
    if not texts:
        return f"{EMPTY_DOCUMENT_GROUP_PREFIX}{instance.instance_id}"
    digest = hashlib.sha256()
    for text in texts:
        digest.update(len(text).to_bytes(8, "big"))
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def _document_content_digest(document: TextDocument) -> str:
    """Hash document text after normalizing Unicode and whitespace."""

    text = " ".join(normalize("NFC", document.text).split())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _document_identity(
    instance: Instance, document: TextDocument, content_digest: str
) -> tuple[str, ...]:
    """Use the source ID or scope the text digest to its source window."""

    stock_ordinal = (
        "stocknet_pseudonymization_profile" in document.metadata
        and re.fullmatch(r"document-[0-9]{4,}", document.doc_id) is not None
    )
    if stock_ordinal:
        # One anchor close defines the paper's 24-hour tweet window.
        return ("stock", str(instance.optimization_metadata["anchor_date"]), content_digest)

    inventory_ordinal = (
        "split" in document.metadata
        and "source_type" in document.metadata
        and re.fullmatch(r".+-doc-[0-9]+", document.doc_id) is not None
    )
    if inventory_ordinal:
        # Inventory generates the documents for each decision instance.
        return ("inventory", instance.instance_id, content_digest)
    return ("upstream", document.doc_id)


def document_group_labels(instances: Sequence[Instance]) -> list[str]:
    """Return one document-group label per instance, in the given order."""

    return [document_group_label(instance) for instance in instances]


def labels_for_seed(cell: Any, seed: int, split: str) -> list[str]:
    """Return the document-group label of every instance of one seed's split.

    The instances are rebuilt through the same path B10 uses, so the labels
    come back in the order the multiseed report scored them and can be indexed
    against a ``per_instance_regret`` array directly.
    """

    return document_group_labels(cell.instances_for_seed(int(seed))[split])


def split_document_summary(instances: Sequence[Instance]) -> dict[str, Any]:
    """Summarise how many instances one split's document groups cover."""

    labels = document_group_labels(instances)
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    spanning = sum(1 for count in counts.values() if count > 1)
    return {
        "instances": len(labels),
        "document_groups": len(counts),
        "groups_spanning_instances": spanning,
        "max_instances_per_group": max(counts.values(), default=0),
    }


def cross_split_sharing(
    train: Sequence[Instance], other: Sequence[Instance]
) -> dict[str, Any]:
    """Count shared document identities, reposted texts, and rows with reposts.

    A repost matches the normalized text of a training document with a
    different identity. One matching document suffices to count the row.
    """

    train_ids: set[tuple[str, ...]] = set()
    train_content: dict[str, set[tuple[str, ...]]] = {}
    for instance in train:
        for document in instance.text_docs:
            digest = _document_content_digest(document)
            identity = _document_identity(instance, document, digest)
            train_ids.add(identity)
            train_content.setdefault(digest, set()).add(identity)
    shared_ids: set[tuple[str, ...]] = set()
    repeated_texts: set[str] = set()
    shared_content = 0
    for instance in other:
        has_repost = False
        for document in instance.text_docs:
            digest = _document_content_digest(document)
            identity = _document_identity(instance, document, digest)
            if identity in train_ids:
                shared_ids.add(identity)
            matching_ids = train_content.get(digest)
            if matching_ids and matching_ids != {identity}:
                repeated_texts.add(digest)
                has_repost = True
        shared_content += has_repost
    return {
        "instances": len(other),
        "shared_document_ids": len(shared_ids),
        "repeated_document_texts": len(repeated_texts),
        "instances_with_train_content": shared_content,
        "fraction_with_train_content": (
            float(shared_content) / float(len(other)) if other else 0.0
        ),
    }


def aligned_unit_labels(
    cell: Any,
    split: str,
    seeds: Sequence[int],
    observation_counts: Sequence[int],
) -> list[list[str]] | None:
    """Return per-seed document-group labels aligned to a report's arrays.

    Returns ``None`` when the rebuilt instances do not line up one-to-one with
    the array the caller is about to bootstrap. A cell whose reported unit is a
    coupling group rather than an instance is the ordinary case: there is no
    per-observation document group to hand back, so the caller resamples
    observations as before rather than inventing an alignment.
    """

    if len(seeds) != len(observation_counts):
        return None
    labels: list[list[str]] = []
    for seed, expected in zip(seeds, observation_counts):
        try:
            instances = cell.instances_for_seed(int(seed))[split]
        except (KeyError, RuntimeError, TypeError):
            return None
        if len(instances) != int(expected):
            return None
        labels.append(document_group_labels(instances))
    return labels


def report_unit_labels(
    result: Mapping[str, Any], observation_counts: Sequence[int]
) -> list[list[str]] | None:
    """Return the document groups a multiseed report recorded, when usable.

    Reports written before this field existed carry nothing, and the caller
    falls back to rebuilding the instances.
    """

    recorded = result.get("per_instance_document_group")
    if not isinstance(recorded, list) or len(recorded) != len(observation_counts):
        return None
    labels: list[list[str]] = []
    for group, expected in zip(recorded, observation_counts):
        if not isinstance(group, list) or len(group) != int(expected):
            return None
        labels.append([str(label) for label in group])
    return labels
