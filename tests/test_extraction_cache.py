"""Offline checks for the persistent extraction cache and its sweep wiring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import textpredopt.representations.llm_json as llm_json_module
import textpredopt.representations.prompt_core as prompt_core
from textpredopt.experiments.run_extract import (
    list_cached_entries,
    precache_extractions,
)
from textpredopt.experiments.run_model_class_sweep import run_sweep
from textpredopt.harness.config import load_config
from textpredopt.harness.runner import build_provider, load_experiment_bundle
from textpredopt.harness.schemas import Instance, inventory_semantic_template
from textpredopt.representations.base import build_extractor
from textpredopt.representations.cache import (
    CACHED_EXTRACTOR_TYPES,
    CacheEntry,
    CacheStore,
    ExtractionCacheMiss,
    content_digest,
    default_extraction_cache_dir,
    extraction_cache_key,
    extraction_identity,
    open_extraction_cache,
    resolve_cache_mode,
    text_digest,
)
from textpredopt.representations.prompt_core import DOCUMENT_PLACEHOLDERS

TEMPLATE = Path("configs/experiment/full_llm_json_ollama_phi4.yaml")
LLM_ARM = "llm_json_ollama_qwen25_3b"
LLM_EXTRACTOR_CONFIG = Path(f"configs/extractor/{LLM_ARM}.yaml")
CACHED_EXTRACTOR_CONFIGS: dict[str, Path] = {
    "llm_json": LLM_EXTRACTOR_CONFIG,
    "cyber_llm_json": Path("configs/extractor/cyber_llm_json_ollama_qwen25_3b.yaml"),
    "timemmd_llm_json": Path(
        "configs/extractor/timemmd_llm_json_ollama_qwen25_3b.yaml"
    ),
    "amazon_llm_json": Path(
        "configs/extractor/amazon_llm_json_ollama_qwen25_3b.yaml"
    ),
    "stocknet_llm_json": Path(
        "configs/extractor/stocknet_llm_json_ollama_qwen25_3b.yaml"
    ),
    "embeddings": Path("configs/extractor/embeddings_ollama.yaml"),
    "entity_date_probe": Path(
        "configs/extractor/entity_date_probe_llm_json_ollama_qwen25_3b.yaml"
    ),
}
DATASET_OVERRIDES: dict[str, Any] = {
    "split_sizes": {
        "train": 6,
        "val": 3,
        "test_id": 2,
        "test_ood_style": 2,
        "test_ood_regime": 2,
    },
    "num_skus_per_category": 1,
}


class CountingHostedClient:
    """Hosted client stand-in that counts calls and never touches a network."""

    def __init__(self) -> None:
        self.extract_calls = 0
        self.embed_calls = 0

    def extract_json(
        self, *, prompt: str, schema: dict, model: str, temperature: float
    ) -> dict[str, Any]:
        del schema, model, temperature
        self.extract_calls += 1
        payload = inventory_semantic_template()
        payload["global_state"]["demand_regime"] = (len(prompt) % 5) - 2
        payload["group_or_item_effects"]["cat_1"] = float(len(prompt) % 3) / 3.0
        payload["confidence"] = 0.5
        return payload

    def embed(
        self, *, text: str, model: str, output_dimensionality: int | None = None
    ) -> list[float]:
        del model, output_dimensionality
        self.embed_calls += 1
        return [float(len(text) % 7), 0.5, 0.25]


def _identity(**overrides: Any) -> dict[str, Any]:
    base = {
        "extractor": "llm_json",
        "provider": "ollama",
        "model": "qwen2.5:3b",
        "prompt_version": "v1",
        "prompt_template": "Return one JSON object. Schema: {} <<document-1>>",
        "schema": {"type": "object"},
        "schema_version": "demandshift_inventory_v1",
        "temperature": 0.0,
        "num_predict": 1024,
        "documents": ["a market brief"],
    }
    base.update(overrides)
    return extraction_identity(**base)


def _instances(split: str = "train", seed: int = 7) -> list[Instance]:
    bundle = load_experiment_bundle(TEMPLATE)
    provider = build_provider({**bundle["dataset"], **DATASET_OVERRIDES})
    return provider.build(split, seed)


def _llm_extractor(cache_store: CacheStore, client: CountingHostedClient) -> Any:
    return build_extractor(
        load_config(LLM_EXTRACTOR_CONFIG), cache_store=cache_store, client=client
    )


def test_cache_key_is_content_addressed_and_stable() -> None:
    """Equal content hashes equally; every identity field changes the key."""

    assert extraction_cache_key(_identity()) == extraction_cache_key(_identity())
    # Key order in the source mapping must not matter.
    identity = _identity()
    reordered = dict(reversed(list(identity.items())))
    assert extraction_cache_key(reordered) == extraction_cache_key(identity)
    baseline = extraction_cache_key(_identity())
    for field, value in (
        ("documents", ["a different brief"]),
        ("model", "qwen2.5:7b"),
        ("prompt_version", "v2"),
        ("schema_version", "demandshift_inventory_v2"),
        ("temperature", 0.7),
        ("num_predict", 512),
        ("provider", "gemini"),
        ("extractor", "cyber_llm_json"),
        ("prompt_template", "Reply in French. Schema: {} <<document-1>>"),
        ("schema", {"type": "string"}),
    ):
        assert extraction_cache_key(_identity(**{field: value})) != baseline, field
    # The extractor's name is bookkeeping on the entry, never part of the key.
    assert "extractor_id" not in _identity()


def test_cache_entry_round_trips_through_disk(tmp_path: Path) -> None:
    """A stored entry comes back with its output, payload, flag, and timing."""

    cache = CacheStore(tmp_path, mode="readwrite")
    identity = _identity()
    key = extraction_cache_key(identity)
    entry = CacheEntry(
        key=key,
        extractor_ids=["llm"],
        identity=identity,
        raw_output={"confidence": 0.5},
        payload={"confidence": 0.5},
        parse_ok=True,
        elapsed_seconds=1.25,
    )
    cache.store_entry(entry)

    assert cache.entry_path(key) == tmp_path / key[:2] / f"{key}.json"
    loaded = cache.load_entry(key)
    assert loaded is not None
    assert loaded.extractor_ids == ["llm"]
    assert loaded.raw_output == {"confidence": 0.5}
    assert loaded.payload == {"confidence": 0.5}
    assert loaded.parse_ok is True
    assert loaded.elapsed_seconds == pytest.approx(1.25)
    assert loaded.identity == identity
    assert cache.stats.hits == 1
    assert cache.load_entry("0" * 64) is None
    assert cache.stats.misses == 1


def test_new_cache_entries_record_and_verify_payload_digest(tmp_path: Path) -> None:
    cache = CacheStore(tmp_path, mode="readwrite")
    identity = _identity()
    key = extraction_cache_key(identity)
    entry = CacheEntry(
        key=key,
        extractor_ids=["llm"],
        identity=identity,
        raw_output={"confidence": 0.5},
        payload={"confidence": 0.5},
        parse_ok=True,
        elapsed_seconds=0.1,
    )
    cache.store_entry(entry)
    written = json.loads(cache.entry_path(key).read_text(encoding="utf-8"))
    assert written["payload_sha256"] == entry.payload_sha256
    assert written["metadata"]["payload_integrity"] == "verified"
    assert cache.load_entry(key) is not None

    written["payload"]["confidence"] = 0.9
    cache.entry_path(key).write_text(json.dumps(written), encoding="utf-8")
    assert cache.load_entry(key) is None


def test_legacy_cache_entry_is_read_with_explicit_unverified_status(
    tmp_path: Path,
) -> None:
    identity = _identity()
    key = extraction_cache_key(identity)
    entry = CacheEntry(
        key=key,
        extractor_ids=["llm"],
        identity=identity,
        raw_output={"confidence": 0.5},
        payload={"confidence": 0.5},
        parse_ok=True,
        elapsed_seconds=0.1,
    ).to_dict()
    entry.pop("payload_sha256")
    entry["metadata"] = {}
    path = CacheStore(tmp_path).entry_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entry), encoding="utf-8")

    loaded = CacheStore(tmp_path, mode="read").load_entry(key)
    assert loaded is not None
    assert loaded.payload_integrity_status == "legacy_unverified"
    assert loaded.metadata["payload_integrity"] == "legacy_unverified"


def _plant_misplaced_entry(root: Path) -> tuple[str, str]:
    """Write one entry under a key that is not the key it records.

    Merging two exports, copying a shard, or hand-editing a cache can all do
    this. Return the key the file sits under and the key it records.
    """

    identity = _identity()
    recorded = extraction_cache_key(identity)
    requested = "0" * 63 + "1"
    entry = CacheEntry(
        key=recorded,
        extractor_ids=["llm"],
        identity=identity,
        raw_output={"confidence": 0.5},
        payload={"confidence": 0.5},
        parse_ok=True,
        elapsed_seconds=1.25,
    )
    path = CacheStore(root).entry_path(requested)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entry.to_dict(), sort_keys=True), encoding="utf-8")
    return requested, recorded


def test_a_misplaced_entry_is_a_miss_rather_than_another_arms_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The path is derived from the key, so a file elsewhere was not written here."""

    requested, recorded = _plant_misplaced_entry(tmp_path)
    cache = CacheStore(tmp_path, mode="read")

    assert cache.load_entry(requested) is None
    assert cache.stats.misses == 1
    assert cache.stats.hits == 0
    message = capsys.readouterr().err
    assert requested in message and recorded in message
    # Read mode never edits the cache it was handed, so the file survives.
    assert cache.entry_path(requested).exists()


def test_a_misplaced_entry_is_dropped_when_the_run_may_write(tmp_path: Path) -> None:
    """Mirrors the unreadable-entry branch: a writable run clears the poison."""

    requested, _ = _plant_misplaced_entry(tmp_path)
    cache = CacheStore(tmp_path, mode="readwrite")

    assert cache.load_entry(requested) is None
    assert not cache.entry_path(requested).exists()


def test_read_mode_treats_malformed_entry_as_a_miss(tmp_path: Path) -> None:
    identity = _identity()
    key = extraction_cache_key(identity)
    path = CacheStore(tmp_path).entry_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")

    cache = CacheStore(tmp_path, mode="read")
    assert not cache.has_entry(key)
    with pytest.raises(ExtractionCacheMiss):
        cache.require_cached("llm", [key])


def test_cache_rejects_entry_whose_identity_was_changed_under_the_same_key(
    tmp_path: Path,
) -> None:
    identity = _identity()
    key = extraction_cache_key(identity)
    entry = CacheEntry(
        key=key,
        extractor_ids=["llm"],
        identity=identity,
        raw_output={"confidence": 0.5},
        payload={"confidence": 0.5},
        parse_ok=True,
        elapsed_seconds=0.1,
    )
    payload = entry.to_dict()
    payload["identity"]["documents"] = ["tampered text"]
    path = CacheStore(tmp_path).entry_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")

    assert CacheStore(tmp_path, mode="read").load_entry(key) is None


def test_read_mode_never_calls_the_model_and_counts_the_misses(tmp_path: Path) -> None:
    """A partially filled cache fails with the extractor and the missing count."""

    instances = _instances()[:3]
    filler = CountingHostedClient()
    _llm_extractor(CacheStore(tmp_path, mode="readwrite"), filler).extract(instances[0])
    assert filler.extract_calls == 1

    guard = CountingHostedClient()
    extractor = _llm_extractor(CacheStore(tmp_path, mode="read"), guard)
    with pytest.raises(ExtractionCacheMiss) as raised:
        extractor.extract_all(instances)
    message = str(raised.value)
    assert LLM_ARM in message
    assert "2 of 3 documents" in message
    assert guard.extract_calls == 0


def test_readwrite_fills_the_cache_and_a_rerun_makes_no_calls(tmp_path: Path) -> None:
    """The second pass over the same documents is served entirely from disk."""

    instances = _instances()[:4]
    first_client = CountingHostedClient()
    first = _llm_extractor(
        CacheStore(tmp_path, mode="readwrite"), first_client
    ).extract_all(instances)
    assert first_client.extract_calls == 4

    second_client = CountingHostedClient()
    second = _llm_extractor(
        CacheStore(tmp_path, mode="readwrite"), second_client
    ).extract_all(instances)
    assert second_client.extract_calls == 0
    assert [record.to_dict() for record in second] == [
        record.to_dict() for record in first
    ]


def test_read_mode_serves_a_full_cache_without_a_client(tmp_path: Path) -> None:
    """With every document cached, no hosted client is ever constructed."""

    instances = _instances()[:3]
    _llm_extractor(
        CacheStore(tmp_path, mode="readwrite"), CountingHostedClient()
    ).extract_all(instances)
    extractor = build_extractor(
        load_config(LLM_EXTRACTOR_CONFIG), cache_store=CacheStore(tmp_path, mode="read")
    )
    records = extractor.extract_all(instances)
    assert len(records) == 3
    assert extractor.client is None


def test_default_cache_dir_and_mode_resolution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The default root follows TEXTPREDOPT_DATA; the mode follows the arms."""

    monkeypatch.setenv("TEXTPREDOPT_DATA", str(tmp_path))
    assert default_extraction_cache_dir() == tmp_path / "extraction_cache"
    assert open_extraction_cache("off") is None
    opened = open_extraction_cache("read")
    assert opened is not None and opened.root == tmp_path / "extraction_cache"

    structured = load_config(Path("configs/extractor/structured_only.yaml"))
    llm = load_config(LLM_EXTRACTOR_CONFIG)
    assert resolve_cache_mode(None, [structured]) == "off"
    assert resolve_cache_mode(None, [structured, llm]) == "read"
    assert resolve_cache_mode(None, [llm], default_when_cached="readwrite") == "readwrite"
    assert resolve_cache_mode("off", [llm]) == "off"


def test_default_store_reads_historical_responses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    historical_root = tmp_path / ".cache" / ("textpredopt" + "_bench")
    historical_root.mkdir(parents=True)
    (historical_root / "response.json").write_text('{"result": 7}', encoding="utf-8")

    assert CacheStore().get("response") == {"result": 7}


def test_lazy_cache_creates_no_directory_for_a_non_llm_arm(tmp_path: Path) -> None:
    """Building a non-LLM arm must not touch the extraction cache directory."""

    root = tmp_path / "extraction_cache"
    build_extractor(
        load_config(Path("configs/extractor/structured_only.yaml")),
        cache_store=CacheStore(root, mode="read"),
    )
    assert not root.exists()


def test_precache_reports_per_split_and_is_idempotent(tmp_path: Path) -> None:
    """Pre-extraction fills every split once, then reports pure hits."""

    dataset_config = {
        **load_experiment_bundle(TEMPLATE)["dataset"],
        **DATASET_OVERRIDES,
    }
    extractor_config = load_config(LLM_EXTRACTOR_CONFIG)
    splits = ("train", "val", "test_id")
    cache = CacheStore(tmp_path, mode="readwrite")

    def _run() -> dict[str, Any]:
        return precache_extractions(
            dataset_config=dataset_config,
            extractor_config=extractor_config,
            cache_store=cache,
            seeds=2,
            seed_start=7,
            splits=splits,
            progress=False,
        )

    original = llm_json_module.create_hosted_client
    llm_json_module.create_hosted_client = lambda *args, **kwargs: CountingHostedClient()
    try:
        first = _run()
        second = _run()
    finally:
        llm_json_module.create_hosted_client = original

    assert first["cache_root"] == str(tmp_path)
    documents = first["totals"]["documents"]
    assert [row["split"] for row in first["per_split"]] == list(splits) * 2
    assert documents == 2 * (6 + 3 + 2)
    assert first["totals"]["hits"] + first["totals"]["misses"] == documents
    assert first["totals"]["parse_ok"] == documents
    # Fewer misses than documents: the key is a content hash, so a brief that
    # two seeds happen to share is extracted once.
    assert 0 < first["totals"]["misses"] <= documents
    assert second["totals"]["hits"] == documents
    assert second["totals"]["misses"] == 0


def test_model_class_sweep_runs_from_a_prepopulated_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An LLM arm completes a sweep in read mode with no model access."""

    bundle = load_experiment_bundle(TEMPLATE)
    provider = build_provider({**bundle["dataset"], **DATASET_OVERRIDES})
    instances_by_split = provider.build_all(seed=7)
    client = CountingHostedClient()
    extractor = _llm_extractor(CacheStore(tmp_path, mode="readwrite"), client)
    for instances in instances_by_split.values():
        extractor.extract_all(instances)
    assert client.extract_calls > 0

    def _refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("read mode must not construct a hosted client")

    monkeypatch.setattr(llm_json_module, "create_hosted_client", _refuse)
    result = run_sweep(
        seeds=1,
        arms=("structured_only", "oracle_semantic", LLM_ARM),
        model_classes=("linear_raw",),
        splits=("test_id", "test_ood_style", "test_ood_regime"),
        template=TEMPLATE,
        reference="structured_only",
        search_spaces={"linear_raw": {"l2_penalty": [0.0], "log_target": [False]}},
        tfidf_max_features=(20,),
        dataset_overrides=DATASET_OVERRIDES,
        predictor_overrides={"epochs": 4},
        optimizer_overrides={"oracle_n_scenarios": 5},
        bootstrap_resamples=50,
        extraction_cache_mode="read",
        extraction_cache_dir=tmp_path,
    )

    assert result["extraction_cache_mode"] == "read"
    regret = result["model_classes"]["linear_raw"]["regret"][LLM_ARM]
    assert all(len(regret[split]) == 1 for split in result["splits"])


def _cached_extractor(name: str, cache_store: CacheStore) -> Any:
    """Build one cache-served extractor of type ``name`` with a stub client."""

    return build_extractor(
        load_config(CACHED_EXTRACTOR_CONFIGS[name]),
        cache_store=cache_store,
        client=CountingHostedClient(),
    )


def test_identity_pins_the_prompt_and_schema_each_extractor_sends(
    tmp_path: Path,
) -> None:
    """Every cache-served type hashes what it renders, not only its versions.

    The document the extractors are handed is beside the point here: what is
    under test is that the identity carries the rendered prompt and the schema
    object, so an edit to either moves the key without a version bump.
    """

    assert set(CACHED_EXTRACTOR_CONFIGS) == set(CACHED_EXTRACTOR_TYPES)
    instance = _instances()[0]
    for name in CACHED_EXTRACTOR_CONFIGS:
        extractor = _cached_extractor(name, CacheStore(tmp_path, mode="read"))
        identity = extractor.cache_identity(instance)
        template = extractor.prompt_template()
        assert identity["prompt_template_sha256"] == text_digest(template), name
        if name == "entity_date_probe":
            # This probe reads no document at all: its placeholders name the
            # configured entity/anchor field paths, not a document slot.
            assert not any(slot in template for slot in DOCUMENT_PLACEHOLDERS), name
        else:
            assert all(slot in template for slot in DOCUMENT_PLACEHOLDERS), name
        assert not any(doc.text in template for doc in instance.text_docs), name
        expected_schema = (
            None
            if extractor.json_schema is None
            else content_digest(dict(extractor.json_schema))
        )
        assert identity["schema_sha256"] == expected_schema, name
        assert "extractor_id" not in identity, name


def test_a_prompt_edit_without_a_version_bump_moves_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rewording the prompt must not serve entries the new prompt never made."""

    instance = _instances()[0]
    extractor = _llm_extractor(CacheStore(tmp_path, mode="read"), CountingHostedClient())
    before = extractor.cache_key(instance)
    unedited = prompt_core.render_inventory_json_prompt

    def _edited(**kwargs: Any) -> str:
        return "Answer in French. " + unedited(**kwargs)

    monkeypatch.setattr(prompt_core, "render_inventory_json_prompt", _edited)
    assert extractor.prompt_version == "v1"
    assert extractor.schema_version == "demandshift_inventory_v1"
    assert extractor.cache_key(instance) != before


def test_a_schema_edit_without_a_version_bump_moves_the_key(tmp_path: Path) -> None:
    """Editing the schema object must not serve entries built from the old one."""

    instance = _instances()[0]
    extractor = _llm_extractor(CacheStore(tmp_path, mode="read"), CountingHostedClient())
    before = extractor.cache_key(instance)
    extractor.json_schema = {**extractor.json_schema, "additionalProperties": True}
    assert extractor.schema_version == "demandshift_inventory_v1"
    assert extractor.cache_key(instance) != before


def test_two_extractor_ids_with_one_identity_share_one_entry(tmp_path: Path) -> None:
    """A renamed config reuses the entry instead of paying for the calls again."""

    instances = _instances()[:2]
    config = load_config(LLM_EXTRACTOR_CONFIG)
    alias = {**config, "extractor_id": f"{config['extractor_id']}_alias"}

    original_client = CountingHostedClient()
    build_extractor(
        config, cache_store=CacheStore(tmp_path, mode="readwrite"), client=original_client
    ).extract_all(instances)
    assert original_client.extract_calls == 2

    alias_client = CountingHostedClient()
    store = CacheStore(tmp_path, mode="readwrite")
    records = build_extractor(
        alias, cache_store=store, client=alias_client
    ).extract_all(instances)
    assert alias_client.extract_calls == 0

    key = records[0].cache_key
    assert store.entry_path(key) == tmp_path / key[:2] / f"{key}.json"
    entry = store.peek_entry(key)
    assert entry is not None
    assert entry.extractor_ids == [config["extractor_id"], alias["extractor_id"]]


def test_entries_stay_listable_per_extractor_id(tmp_path: Path) -> None:
    """Sharding by key alone must not cost operators the per-arm listing."""

    instances = _instances()[:2]
    store = CacheStore(tmp_path, mode="readwrite")
    extractor = _llm_extractor(store, CountingHostedClient())
    extractor.extract_all(instances)

    listing = list_cached_entries(extractor_id=LLM_ARM, cache_store=store)
    assert listing["cache_root"] == str(tmp_path)
    assert listing["count"] == 2
    assert sorted(listing["entries"]) == sorted(
        extractor.cache_key(instance) for instance in instances
    )
    assert list_cached_entries(extractor_id="unused_arm", cache_store=store)["count"] == 0
