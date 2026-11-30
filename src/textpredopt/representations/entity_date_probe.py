"""Entity-and-date-only pretraining-leakage probe extractor.

Every LLM extractor in this benchmark is asked to read a document and turn it
into decision-relevant features. On a cell whose corpus predates the model's
training cutoff (StockNet tweets 2014--2016, Amazon reviews to 2023, Time-MMD
Energy reports to 2024), a model that appears to read the text may instead be
recalling the realized outcome for that entity and date from its pretraining
data -- the same failure mode a held-out test split cannot catch, because the
"leak" is not from this benchmark's own splits but from whatever the model saw
before it ever met this benchmark.

:class:`EntityDateProbeExtractor` isolates that failure mode by construction.
It wraps an existing LLM JSON extractor config (``llm_json``, ``cyber_llm_json``,
or ``timemmd_llm_json``) and reuses its schema, model, provider, decoding
options, and parse/validate path exactly, but renders a prompt that carries
only the instance's entity identifier(s) and decision anchor date -- for
example ``"Series: us_national. Week ending 2023-06-05."`` -- and never any
document text. Getting the entity and date is generic: the wrapping config
names the instance fields to read (``entity_fields``, ``anchor_field``), so no
cell-specific logic lives in this module. If this arm's decisions are no
better than the reference arm's, the wrapped extractor's real-text result on
the same cell has nothing to hide behind a memorized answer; if this arm beats
the reference arm, the wrapped extractor's real-text result is unaudited for
leakage no matter how good it looks. ``conformance/checks.py``'s B11
(:func:`textpredopt.conformance.checks.check_pretraining_leakage`)
performs that comparison against the multiseed report.

Compare :mod:`textpredopt.representations.timemmd_llm_json`, which
deliberately keeps calendar dates *out* of its prompt so a model past the
corpus cannot answer from a memorized date; this module deliberately puts the
entity and date *in* and the document text *out*, to measure exactly what a
model can do with only that memorizable half of the input.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from textpredopt.harness.schemas import Instance
from textpredopt.representations.cache import extraction_identity
from textpredopt.representations.hosted import create_hosted_client
from textpredopt.representations.interface import CachedHostedExtractor

#: Extractor type this probe records in its cache identity and arm provenance.
#: Prefixed rather than reused so a report can never mistake a probe arm for
#: the LLM extractor it wraps (see ``check_pretraining_leakage``'s audit).
ENTITY_DATE_PROBE_EXTRACTOR = "entity_date_probe"


def resolve_instance_field(payload: Mapping[str, Any], field_path: str) -> list[Any]:
    """Resolve one dotted field path against an instance's ``to_dict()`` payload.

    A path is a sequence of ``.``-separated segments read from nested mappings,
    exactly like the split-integrity check's ``anchor_date_feature``. A segment
    written ``name[]`` selects the list stored at ``name`` and continues
    resolving the rest of the path against every element, flattening the
    results into one list. That lets one declared path reach either a single
    scalar value (a ticker on a single-entity instance) or the same field
    repeated across a list of per-row records (``sku_id`` on every series row
    of a multi-series instance) without this module special-casing either
    shape. The return value is always a list, even for a plain scalar path, so
    a caller does not need to know which case it is in.
    """

    values: list[Any] = [payload]
    for segment in field_path.split("."):
        is_list = segment.endswith("[]")
        name = segment[:-2] if is_list else segment
        if not name:
            raise ValueError(f"Malformed field path segment in {field_path!r}")
        next_values: list[Any] = []
        for value in values:
            if not isinstance(value, Mapping) or name not in value:
                raise KeyError(
                    f"Field path {field_path!r} has no {name!r} in the instance payload"
                )
            resolved = value[name]
            if is_list:
                if not isinstance(resolved, list):
                    raise TypeError(
                        f"Field path {field_path!r} expected a list at {name!r}, "
                        f"got {type(resolved).__name__}"
                    )
                next_values.extend(resolved)
            else:
                next_values.append(resolved)
        values = next_values
    return values


def render_entity_date_probe_prompt(
    *,
    entity_lines: Sequence[str],
    anchor_line: str,
    json_schema: dict[str, Any],
    prompt_version: str,
) -> str:
    """Return the probe prompt: entity and date facts, a schema, no document.

    Kept at module level, exactly like the other extractors' render functions,
    so the cache-identity test can inspect the wording without constructing a
    full extractor.
    """

    schema_text = json.dumps(json_schema, sort_keys=True)
    facts = "\n".join([*entity_lines, anchor_line])
    return (
        "You are told only an entity identifier and a decision date. No "
        "document text and no other information is given. Return exactly one "
        "JSON object matching the schema below, filled in using only these "
        "facts; where the facts do not determine a field, use that field's "
        "neutral value. Do not include prose. "
        f"Prompt version: {prompt_version}. "
        f"Schema: {schema_text}\n\n"
        f"Facts:\n{facts}"
    )


class EntityDateProbeExtractor(CachedHostedExtractor):
    """Wrap an LLM JSON extractor, replacing its document text with entity+date.

    Every configured option except the prompt content is copied from the
    wrapped extractor: ``json_schema``, ``provider``, ``model``, ``temperature``,
    ``num_predict`` and the hosted-client retry/timeout options come from it,
    and :meth:`parse_output` delegates to it directly, so this arm's replies
    are validated by exactly the same rules as the real extractor's. Only the
    prompt differs, and only in content, not in delivery: this class still
    calls the same kind of hosted client, still asks for the same schema, and
    still runs through the same persistent extraction cache -- but under its
    own extractor identity, so a probe result can never be confused with, or
    silently reuse, the wrapped extractor's own cache entries.
    """

    representation_kind = ENTITY_DATE_PROBE_EXTRACTOR

    def __init__(
        self,
        *,
        extractor_id: str,
        schema_version: str,
        wrapped_extractor: CachedHostedExtractor,
        entity_fields: Sequence[Mapping[str, Any]],
        anchor_field: str,
        anchor_label: str = "Decision date",
        prompt_version: str = "v1",
        client: Any | None = None,
    ) -> None:
        if (
            not isinstance(wrapped_extractor, CachedHostedExtractor)
            or wrapped_extractor.json_schema is None
        ):
            raise ValueError(
                "entity_date_probe requires a wrapped LLM JSON extractor "
                "(llm_json, cyber_llm_json, or timemmd_llm_json), got "
                f"{type(wrapped_extractor).__name__}"
            )
        if not entity_fields:
            raise ValueError("entity_date_probe requires at least one entity field")
        if not anchor_field:
            raise ValueError("entity_date_probe requires a non-empty anchor_field")
        self.extractor_id = extractor_id
        self.schema_version = schema_version
        self.wrapped_extractor = wrapped_extractor
        self.entity_fields: tuple[tuple[str, str], ...] = tuple(
            (str(entry["label"]), str(entry["field"])) for entry in entity_fields
        )
        self.anchor_field = str(anchor_field)
        self.anchor_label = str(anchor_label)
        self.prompt_version = str(prompt_version)
        # Borrowed from the wrapped extractor: same model, same schema, same
        # call options, so the only difference measured is the prompt content.
        self.json_schema = wrapped_extractor.json_schema
        self.provider = wrapped_extractor.provider
        self.model = wrapped_extractor.model
        self.temperature = wrapped_extractor.temperature
        self.num_predict = wrapped_extractor.num_predict
        self.cache_store = wrapped_extractor.cache_store
        self.client = client

    def _client(self) -> Any:
        if self.client is None:
            self.client = create_hosted_client(
                self.provider,
                max_retries=self.wrapped_extractor.max_retries,
                timeout_seconds=self.wrapped_extractor.timeout_seconds,
                request_interval_seconds=self.wrapped_extractor.request_interval_seconds,
                retry_base_seconds=self.wrapped_extractor.retry_base_seconds,
                retry_max_seconds=self.wrapped_extractor.retry_max_seconds,
                num_predict=self.num_predict,
            )
        return self.client

    def _facts(self, instance: Instance) -> tuple[list[str], str]:
        """Return the rendered entity lines and anchor line for one instance."""

        payload = instance.to_dict()
        entity_lines = [
            f"{label}: {', '.join(str(value) for value in resolve_instance_field(payload, field))}."
            for label, field in self.entity_fields
        ]
        anchor_values = resolve_instance_field(payload, self.anchor_field)
        anchor_line = f"{self.anchor_label}: {', '.join(str(value) for value in anchor_values)}."
        return entity_lines, anchor_line

    def prompt_template(self) -> str:
        """Return the rendered prompt with a placeholder for every field value.

        The placeholder names the field path itself, so an edit to which field
        an entity or the anchor reads -- not just an edit to its wording --
        moves the cache identity, exactly as a real document edit would for a
        text-reading extractor.
        """

        return render_entity_date_probe_prompt(
            entity_lines=[
                f"{label}: <<{field}>>." for label, field in self.entity_fields
            ],
            anchor_line=f"{self.anchor_label}: <<{self.anchor_field}>>.",
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
        )

    def _prompt(self, instance: Instance) -> str:
        entity_lines, anchor_line = self._facts(instance)
        return render_entity_date_probe_prompt(
            entity_lines=entity_lines,
            anchor_line=anchor_line,
            json_schema=self.json_schema,
            prompt_version=self.prompt_version,
        )

    def cache_identity(self, instance: Instance) -> dict[str, Any]:
        entity_lines, anchor_line = self._facts(instance)
        return extraction_identity(
            extractor=f"{ENTITY_DATE_PROBE_EXTRACTOR}:{self.wrapped_extractor.representation_kind}",
            provider=self.provider,
            model=self.model,
            prompt_version=self.prompt_version,
            prompt_template=self.prompt_template(),
            schema=self.json_schema,
            schema_version=self.schema_version,
            temperature=self.temperature,
            num_predict=self.num_predict,
            documents=[*entity_lines, anchor_line],
        )

    def call_model(self, instance: Instance) -> Any:
        return self._client().extract_json(
            prompt=self._prompt(instance),
            schema=self.json_schema,
            model=self.model,
            temperature=self.temperature,
        )

    def parse_output(self, raw_output: Any) -> tuple[dict[str, Any], bool]:
        return self.wrapped_extractor.parse_output(raw_output)
