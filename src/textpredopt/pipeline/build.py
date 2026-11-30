"""Build strict JSON requests from test-period features. Run sends the JSONL.

Pred and Dec share each task's frozen extraction schema. Direct uses the forecast
schema that its prompt version defines. Fuel Direct has its own prompt and a
binary-event schema. GPT-6-Luna Direct requests drop the row-count and
identifier constraints that the Batch API does not accept.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from textpredopt.harness.schemas import Instance
from textpredopt.prediction.direct import (
    BINARY_PROBABILITY_TASKS,
    DirectLLMPredictor,
    direct_row_ids,
)
from textpredopt.representations.base import build_extractor
from textpredopt.representations.cache import CacheStore
from textpredopt.representations.frozen_schemas_v1 import (
    FROZEN_SCHEMA_TASKS, V2_SCHEMA_VERSION, load_frozen_schema, load_frozen_schema_v2,
)
from textpredopt.representations.interface import BaseExtractor
from textpredopt.representations.structured_decoding_v1 import VLLM_JSON_SCHEMA_V1, build_vllm_chat_body

from ._io import digest, json_text, write_jsonl
from .configuration import (
    DIRECT_PROMPT_VERSION, EXTRACTION_MODES, GEMMA_OUTPUT_TOKENS, METHOD_SPLITS, MODELS, SCHEMAS, config, method_kind,
)
from .periods import Period, prompt_view


FUEL_DIRECT_PROMPT_VERSION = "v1"
FUEL_DIRECT_PROMPT_SETTING = "evidence_neutral_v1"


class OfflineClient:
    """Reject any accidental model call during request building or evaluation."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"Offline pipeline attempted a model call: {name}")


def _frozen_schema(task: str, schema_version: str):
    """Return the pinned schema for the task: v1 by default, v2 only for Inventory when selected explicitly."""
    if schema_version == "v1":
        return load_frozen_schema(SCHEMAS[task])
    if schema_version == "v2" and task == "demandshift":
        return load_frozen_schema_v2(SCHEMAS[task])
    raise ValueError(f"schema_version {schema_version!r} is not available for {task}")


def extraction_engine(model: str, method: str, task: str, optimizer: Mapping[str, Any],
                      schema_version: str = "v1") -> BaseExtractor:
    """Construct the offline Pred or Dec renderer and response parser (v1 unless v2 is selected)."""
    schema_name = SCHEMAS[task]
    extractor_type = FROZEN_SCHEMA_TASKS[schema_name][1]
    mode = EXTRACTION_MODES[method]
    settings = config(f"{extractor_type}_{schema_name}_frozen_v1_{mode}")
    settings.update(model=MODELS[model], response_format=VLLM_JSON_SCHEMA_V1)
    _frozen_schema(task, schema_version)
    if schema_version == "v2":
        settings["schema_version"] = V2_SCHEMA_VERSION
    return build_extractor(settings, cache_store=CacheStore(mode="off"), client=OfflineClient(),
                           optimizer_config=dict(optimizer))


def direct_settings(model: str, task: str) -> dict[str, Any]:
    """Return the frozen Direct forecast prompt and parsing settings."""
    output_task = FROZEN_SCHEMA_TASKS[SCHEMAS[task]][0]
    settings = {
        "task": output_task,
        "predictor_id": f"direct-{model}-{task}",
        "provider": "vllm",
        "model": MODELS[model],
        "prompt_version": DIRECT_PROMPT_VERSION,
        "num_predict": GEMMA_OUTPUT_TOKENS,
        "supports_json_schema": True,
        "response_format": VLLM_JSON_SCHEMA_V1,
        "demonstrations": {"enabled": False, "max_examples": 0},
    }
    if task == "timemmd":
        settings["prompt_version"] = FUEL_DIRECT_PROMPT_VERSION
    if model == "gemma_e2b" and task in {"demandshift", "cyberpatch"}:
        settings.update(prompt_version="evidence_neutral_v1", information_contract="fitted_anchor_v1")
        if task == "demandshift":
            settings.update(schema_version="demandshift_inventory_direct_domain_v1",
                            output_policy={"policy_id": "shared_target_domain_v1", "target_contract": "nonnegative_demand"})
    if output_task in BINARY_PROBABILITY_TASKS and (task != "cyberpatch" or model == "gemma_e2b"):
        settings.update(
            prediction_kind="binary_probability",
            output_policy={"policy_id": "shared_target_domain_v1", "target_contract": "binary_event"},
        )
    return settings


def luna_direct_schema(task: str, schema: Mapping[str, Any]) -> dict[str, Any]:
    """Return the Direct schema that GPT-6-Luna receives in a Batch request.

    The Batch API rejects the root ``$schema`` and ``title`` and the row-count
    bounds. Retail, Patch, and Stock lose the row identifier enum as well,
    because it differs between requests. Inventory keeps its fixed identifier
    enum. The expected identifiers stay in the prompt and the evaluator checks
    the returned rows. Fuel also loses its three ``x-*`` annotations, the row
    ``minItems``, and the identifier ``minLength``, which strict mode rejects.
    The caller keeps the original schema for local validation.
    """
    if task == "timemmd":
        result = copy.deepcopy(dict(schema))
        for key in ("$schema", "title", *(key for key in result if key.startswith("x-"))):
            result.pop(key, None)
        rows = result["properties"]["predictions"]
        rows.pop("minItems", None)
        rows["items"]["properties"]["sku_id"].pop("minLength", None)
        return result
    result = copy.deepcopy(dict(schema))
    result.pop("$schema", None)
    result.pop("title", None)
    rows = result["properties"]["predictions"]
    rows.pop("minItems", None)
    rows.pop("maxItems", None)
    if task != "demandshift":
        rows["items"]["properties"]["sku_id"].pop("enum", None)
    return result


def _body(model: str, prompt: str, schema: dict[str, Any], name: str, temperature: float) -> dict[str, Any]:
    if model == "gpt6_luna":
        return {
            "model": MODELS[model], "input": [{"role": "user", "content": prompt}],
            "reasoning": {"effort": "low"}, "store": False,
            "text": {"format": {"type": "json_schema", "name": name, "schema": schema, "strict": True}},
        }
    return build_vllm_chat_body(model=MODELS[model], prompt=prompt, schema=schema, temperature=temperature,
                                max_tokens=GEMMA_OUTPUT_TOKENS, schema_name=name)


class RequestBuilder:
    """Reuse one offline renderer for a given task, method, and model."""

    def __init__(self, model: str, method: str, task: str, optimizer: Mapping[str, Any],
                 schema_version: str = "v1") -> None:
        """Load the frozen schema and construct the appropriate renderer.

        ``schema_version`` is ``"v1"`` (default, pinned) or ``"v2"`` (Inventory Pred and Dec only).
        """
        if schema_version != "v1" and method == "direct":
            raise ValueError("schema_version v2 applies to Pred and Dec only")
        self.schema_version = schema_version
        self.model = model
        self.method = method
        self.task = task
        self.prompt_mode = "decision_aware" if (model, task) == ("gemma_e2b", "demandshift") else "prediction_only"
        self.direct_optimizer = optimizer if model == "gemma_e2b" and task in {"demandshift", "cyberpatch"} else None
        self.direct = None
        self.extractor = None
        if method == "direct":
            self.direct = DirectLLMPredictor(direct_settings(model, task), client=OfflineClient(),
                                             cache_store=CacheStore(mode="off"), optimizer_config=self.direct_optimizer)
        else:
            self.extractor = extraction_engine(model, method, task, optimizer, schema_version)
            if self.extractor.json_schema != _frozen_schema(task, schema_version).json_schema():
                raise ValueError(f"{task}: extractor differs from the frozen schema")

    def request(self, instance: Instance) -> dict[str, Any]:
        """Render a model payload using text and decision-time inputs only."""
        # The original model-facing schema name predates the public task ID.
        schema_prefix = "cyber" if self.task == "cyberpatch" else self.task
        if self.direct is not None:
            if self.task == "timemmd":
                # The Fuel Direct prompt keeps the decision date and document count and
                # asks for one probability per series without per-request row constraints.
                prompt = self.direct.prompt_for(instance, prompt_mode=self.prompt_mode,
                                                prompt_setting_id=FUEL_DIRECT_PROMPT_SETTING)
                schema = self.direct.schema
            else:
                view = prompt_view(self.task, instance)
                prompt = self.direct.prompt_for(view, prompt_mode=self.prompt_mode)
                schema = self.direct._schema_for(view, self.direct.prompt_version)
            name, temperature = f"{schema_prefix}_direct_v1", 0.0
        else:
            extractor = self.extractor
            assert extractor is not None
            prompt, schema = extractor._prompt(prompt_view(self.task, instance)), extractor.json_schema
            name, temperature = f"{schema_prefix}_{self.method}_frozen_v1", extractor.temperature
        wire_schema = schema
        if self.model == "gpt6_luna" and self.method == "direct":
            wire_schema = luna_direct_schema(self.task, schema)
        body = _body(self.model, prompt, wire_schema, name, temperature)
        return {"id": digest(json_text(body).encode("utf-8")), "body": body, "schema": schema}


def build_requests(periods: Iterable[Period], *, model: str, methods: Iterable[str], output: Path,
                   schema_version: str = "v1") -> int:
    """Write requests and their split/period membership. Share identical rolling requests."""
    requests: dict[tuple[str, ...], dict[str, Any]] = {}
    methods = tuple(methods)
    builders: dict[tuple[str, str, str], RequestBuilder] = {}
    for period in periods:
        settings = config(period.task)
        dataset = getattr(period, "dataset", "")
        optimizer = settings["monthly_optimizer"] if dataset == "monthly" else settings["optimizer"]
        for method in methods:
            if method_kind(period.task, method) not in {"extraction", "direct"}:
                raise ValueError(f"{period.task}/{method} does not build model requests")
            key = period.task, method, dataset
            if key not in builders:
                builders[key] = RequestBuilder(model, method, period.task, optimizer,
                                               schema_version if method != "direct" else "v1")
            splits = getattr(period, "request_splits", METHOD_SPLITS)[method]
            fuel_direct = period.task == "timemmd" and method == "direct"
            for split in (("test_id",) if fuel_direct else splits):
                instances = period.direct_features() if fuel_direct and hasattr(period, "direct_features") \
                    else period.features(split)
                for instance in instances:
                    request = builders[key].request(instance)
                    member = [period.unit, split, instance.instance_id]
                    identity = [*key, request["id"]]
                    if period.task == "demandshift":
                        identity.extend(member)
                    request_key = tuple(identity)
                    request["id"] = digest(json_text(identity).encode("utf-8"))
                    row = requests.setdefault(request_key, {**request, "model": model, "task": period.task,
                                                            "method": method, "members": []})
                    if fuel_direct:
                        # Evaluation checks replies against these IDs, so the retry rule must too.
                        ids = direct_row_ids(instance)
                        if row.setdefault("expected_ids", ids) != ids:
                            raise ValueError("Shared Fuel Direct request has different expected series IDs")
                    if member not in row["members"]:
                        row["members"].append(member)
    write_jsonl(output, requests.values())
    return len(requests)
