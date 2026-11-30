"""Submit built GPT-6-Luna requests to OpenAI Batch and collect replies for evaluate."""

from __future__ import annotations

import io
import json
import os
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ._io import digest, json_text
from .configuration import MODELS
from .run import load_requests, normalize_reply

_ENDPOINT = "/v1/responses"
_WINDOW = "24h"
_MAX_REQUESTS = 50_000
_MAX_BYTES = 200_000_000
_TERMINAL = {"completed", "failed", "expired", "cancelled"}


def _client() -> Any:
    from openai import OpenAI

    return OpenAI(api_key=os.environ["OPENAI_API_KEY"], max_retries=0)


def _upload_line(request: dict[str, Any]) -> bytes:
    if request["body"]["model"] != MODELS["gpt6_luna"]:
        raise ValueError("OpenAI Batch requires a GPT-6-Luna request bundle")
    entry = {"custom_id": request["id"], "method": "POST", "url": _ENDPOINT, "body": request["body"]}
    return (json_text(entry) + "\n").encode("utf-8")


def _batch_input(requests: list[dict[str, Any]]) -> bytes:
    if len(requests) > _MAX_REQUESTS:
        raise ValueError("Batch exceeds 50,000 requests. Use split-batch first.")
    raw = b"".join(_upload_line(request) for request in requests)
    if len(raw) > _MAX_BYTES:
        raise ValueError("Batch exceeds 200 MB. Use split-batch first.")
    return raw


def split_batch(bundle: Path, output_dir: Path) -> int:
    """Split complete records under the request and byte limits of both JSONL formats."""
    if output_dir.exists():
        raise ValueError("Choose a new directory for the batch parts")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    parts = count = stored = uploaded = 0
    with TemporaryDirectory(dir=output_dir.parent) as temporary:
        stage = Path(temporary) / "parts"
        stage.mkdir()
        with bundle.open("rb") as source, ExitStack() as streams:
            for line in source:
                if not line.strip():
                    continue
                request = json.loads(line)
                request_id = request["id"]
                if request_id in seen:
                    raise ValueError(f"Duplicate request ID: {request_id}")
                seen.add(request_id)
                if not line.endswith(b"\n"):
                    line += b"\n"
                size = len(_upload_line(request))
                if max(len(line), size) > _MAX_BYTES:
                    raise ValueError(f"Request {request_id} exceeds the byte limit by itself")
                if not count or count == _MAX_REQUESTS or max(stored + len(line), uploaded + size) > _MAX_BYTES:
                    streams.close()
                    parts += 1
                    dest = streams.enter_context((stage / f"part-{parts:05d}.jsonl").open("wb"))
                    count = stored = uploaded = 0
                dest.write(line)
                count += 1
                stored += len(line)
                uploaded += size
        if not parts:
            raise ValueError("Request bundle is empty")
        stage.rename(output_dir)
    return parts


def submit_batch(bundle: Path, *, client: Any = None) -> str:
    """Upload the JSONL and return the batch ID for later collection."""
    raw = _batch_input(load_requests(bundle))
    expected = digest(raw)
    api = client if client is not None else _client()
    upload = api.files.create(file=("requests.jsonl", io.BytesIO(raw)), purpose="batch")
    batch = api.batches.create(input_file_id=upload.id, endpoint=_ENDPOINT, completion_window=_WINDOW,
                               metadata={"bundle_sha256": expected})
    return str(batch.id)


def _reply_text(entry: dict[str, Any], body: dict[str, Any]) -> tuple[str, str]:
    status_code = (entry.get("response") or {}).get("status_code")
    if status_code != 200:
        if isinstance(status_code, int):
            return "", f"http_{status_code}"
        return "", (entry.get("error") or {}).get("code") or "provider_error"
    status = body.get("status")
    if status != "completed":
        return "", status if isinstance(status, str) and status.isascii() and status else "missing_status"
    output = body.get("output")
    if not isinstance(output, list):
        return "", "missing_output"
    parts = [part for item in output if isinstance(item, dict) and item.get("type") == "message"
             and isinstance(item.get("content"), list) for part in item["content"] if isinstance(part, dict)]
    if any(part.get("type") == "refusal" for part in parts):
        return "", "refusal"
    return "".join(part["text"] for part in parts if part.get("type") == "output_text"
                   and isinstance(part.get("text"), str)), "stop"


class OpenAIBatchBackend:
    """Read output and error files from a previously submitted OpenAI batch."""

    def __init__(self, batch_id: str, *, client: Any = None) -> None:
        """Save the batch ID and a client, which can be supplied by a test."""
        self.batch_id = batch_id
        self.api = client if client is not None else _client()

    def replies(self, requests: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        """Collect a finished batch and preserve per-request failures."""
        batch = self.api.batches.retrieve(self.batch_id)
        if batch.metadata.get("bundle_sha256") != digest(_batch_input(requests)):
            raise ValueError("Batch does not belong to this request bundle")
        if batch.status not in _TERMINAL:
            raise ValueError(f"Batch {self.batch_id} is {batch.status}. Collect again when it finishes.")
        if not batch.output_file_id and not batch.error_file_id:
            raise ValueError(f"Batch {self.batch_id} ended with status {batch.status} and produced no replies")
        pending = {request["id"]: request for request in requests}
        for file_id in (batch.output_file_id, batch.error_file_id):
            if file_id is None:
                continue
            for line in self.api.files.content(file_id).text.split("\n"):
                if not line.strip():
                    continue
                entry = json.loads(line)
                request_id = entry["custom_id"]
                if request_id not in pending:
                    raise ValueError(f"Unexpected or duplicate batch reply ID: {request_id}")
                body = (entry.get("response") or {}).get("body")
                body = body if isinstance(body, dict) else {}
                text, finish = _reply_text(entry, body)
                served = body.get("model")
                yield normalize_reply(pending.pop(request_id), text, finish,
                                      served_model=served if isinstance(served, str) else None)
        for request_id in pending:
            yield {"id": request_id, "status": "missing_execution", "raw_output": None}
