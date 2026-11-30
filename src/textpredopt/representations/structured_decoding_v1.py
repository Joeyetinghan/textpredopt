"""Opt-in schema-constrained decoding for vLLM chat requests (``vllm_json_schema_v1``).

One helper builds the request body for every grid arm (Pred, Dec, Direct), so
all three send the same decoding settings and differ only in the schema and
prompt they pass.  The request body uses the following decoding settings.

* ``response_format`` is ``json_schema`` with ``strict`` true and the arm's own
  schema (the frozen extraction schema for Pred and Dec, the Direct output
  schema, narrowed per instance under ``direct_fix_v1``, for Direct);
* thinking is switched off through ``chat_template_kwargs``;
* temperature, top_p, top_k, n and max_tokens are explicit.

The mode is selected only by the config value ``response_format:
vllm_json_schema_v1``.  Without it, the hosted client sends exactly the bytes it
sent before.  The prompt is sent as written; unlike the default client path it
does not prepend a second copy of the schema.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

VLLM_JSON_SCHEMA_V1 = "vllm_json_schema_v1"
"""Value of the ``response_format`` config key that selects this decoding mode."""

DEFAULT_SCHEMA_NAME = "textpredopt_structured_v1"
DEFAULT_MAX_TOKENS = 1024


def is_vllm_json_schema_v1(response_format: str | None) -> bool:
    """Whether a ``response_format`` config value selects this decoding mode."""

    if response_format is None:
        return False
    return str(response_format).strip().lower().replace("-", "_") == VLLM_JSON_SCHEMA_V1


def decoding_identity(response_format: str | None) -> dict[str, Any]:
    """Identity fields for cache keys; empty unless the opt-in mode is on."""

    if is_vllm_json_schema_v1(response_format):
        return {"structured_decoding": VLLM_JSON_SCHEMA_V1}
    return {}


def build_vllm_chat_body(
    *,
    model: str,
    prompt: str,
    schema: Mapping[str, Any],
    temperature: float,
    max_tokens: int | None = None,
    schema_name: str = DEFAULT_SCHEMA_NAME,
) -> dict[str, Any]:
    """Return the chat-completions body for one strict schema-constrained call."""

    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(temperature),
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": DEFAULT_MAX_TOKENS if max_tokens is None else int(max_tokens),
        "n": 1,
        "stream": False,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": copy.deepcopy(dict(schema)),
                "strict": True,
            },
        },
        "chat_template_kwargs": {"enable_thinking": False},
    }


__all__ = [
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_SCHEMA_NAME",
    "VLLM_JSON_SCHEMA_V1",
    "build_vllm_chat_body",
    "decoding_identity",
    "is_vllm_json_schema_v1",
]
