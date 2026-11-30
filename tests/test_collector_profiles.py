"""Regression tests for serving-profile provenance, published selection labels, and removed audit modules."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("per_unit_under_test", ROOT / "scripts" / "paper" / "per_unit.py")
per_unit = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = per_unit
_spec.loader.exec_module(per_unit)


def _row(revision: str, profile: str = "") -> dict[str, str]:
    return {"dataset_revision": "d", "config_revision": "c", "selection_rule": "validation_loss",
            "model_revision": revision, "serving_profile": profile}


def test_direct_profiles_may_differ_in_revision() -> None:
    seen: dict[tuple[str, ...], str] = {}
    per_unit._check_provenance(seen, ("fuel", "direct", "Gemma-E2B-Direct"), _row("ollama-q4"))
    per_unit._check_provenance(seen, ("assortment", "direct", "Gemma-E2B-Direct"), _row("bf16-vllm"))
    per_unit._check_provenance(seen, ("fuel", "linear", "Gemma-E2B-Pred"), _row("bf16-vllm"))


def test_revision_change_within_profile_is_rejected() -> None:
    seen: dict[tuple[str, ...], str] = {}
    per_unit._check_provenance(seen, ("assortment", "direct", "Gemma-E2B-Direct"), _row("a"))
    with pytest.raises(ValueError, match="model_revision"):
        per_unit._check_provenance(seen, ("portfolio", "linear", "Gemma-E2B-Pred"), _row("b"))


@pytest.mark.parametrize("method", ["Granite-Emb", "EmbeddingGemma"])
def test_embedding_checkpoint_must_match_across_vector_stores(method: str) -> None:
    """Collection retains different vector digests for the same encoder checkpoint."""
    seen: dict[tuple[str, ...], str] = {}
    revision = f"encoder/model@{'a' * 40}"
    first = {**_row(revision), "vector_revision": "vectors-sha256:original"}
    extended = {**_row(revision), "vector_revision": "vectors-sha256:extended", "mae": 0.2, "regret": 1.0}
    per_unit._check_provenance(seen, ("fuel", "linear", method), first)
    per_unit._check_provenance(seen, ("portfolio", "linear", method), extended)
    assert per_unit._score_fields("portfolio", extended, 0.1)["vector_revision"] == extended["vector_revision"]
    with pytest.raises(ValueError, match="Mixed model_revision"):
        per_unit._check_provenance(seen, ("patching", "boosted", method), _row(f"encoder/model@{'b' * 40}", "other"))
    with pytest.raises(ValueError, match="Unresolved model_revision"):
        per_unit._check_provenance({}, ("fuel", "linear", method), _row("encoder/model@unresolved"))


def test_luna_fuel_direct_has_its_own_profile() -> None:
    seen: dict[tuple[str, ...], str] = {}
    per_unit._check_provenance(seen, ("fuel", "direct", "GPT-6-Luna-Direct"), _row("cli"))
    per_unit._check_provenance(seen, ("inventory", "direct", "GPT-6-Luna-Direct"), _row("batch"))


def test_explicit_profile_overrides_table() -> None:
    seen: dict[tuple[str, ...], str] = {}
    per_unit._check_provenance(seen, ("fuel", "direct", "Gemma-E2B-Direct"), _row("x", "custom"))
    per_unit._check_provenance(seen, ("assortment", "linear", "Gemma-E2B-Pred"), _row("y"))


def test_published_selection_labels_match_protocol() -> None:
    from textpredopt.prediction import predictor_check_v1 as pc
    assert pc.PUBLISHED_RULE["timemmd_energy"] == "P"
    assert pc.PUBLISHED_RULE["cyberpatch"] == "P"
    assert set(pc.PUBLISHED_RULE.values()) == {"P"}


@pytest.mark.parametrize("name", ["five_task_config_audit", "direct_coverage"])
def test_unshipped_config_audits_are_absent(name: str) -> None:
    assert not (ROOT / "src" / "textpredopt" / "harness" / f"{name}.py").exists()


def test_explicit_default_profile_beats_historical_inference() -> None:
    seen: dict[tuple[str, ...], str] = {}
    per_unit._check_provenance(seen, ("fuel", "direct", "Gemma-E2B-Direct"), _row("ollama-q4", "default"))
    with pytest.raises(ValueError, match="model_revision"):
        per_unit._check_provenance(seen, ("fuel", "direct", "Gemma-E2B-Direct"), _row("vllm-bf16", "default"))


def test_legacy_blank_profile_still_uses_published_table() -> None:
    seen: dict[tuple[str, ...], str] = {}
    per_unit._check_provenance(seen, ("fuel", "direct", "Gemma-E2B-Direct"), _row("ollama-q4"))
    per_unit._check_provenance(seen, ("fuel", "direct", "Gemma-E2B-Pred"), _row("vllm-bf16"))


def _write_direct(tmp_path: Path, rows: list[dict]) -> None:
    folder = tmp_path / "results" / "gemma_e4b" / "fuel"
    folder.mkdir(parents=True)
    (folder / "direct-13.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")


def _direct(family: str, regret: float, designated: bool, fallback: str = "linear") -> dict:
    return {"family": family, "regret": regret, "predictive": 0.1, "designated_for_table": designated,
            "notext_family": fallback}


def test_direct_selects_linear_fallback_over_designated_hgb(tmp_path: Path) -> None:
    _write_direct(tmp_path, [_direct("direct-vs-hgb", 1.0, True, "hgb"), _direct("direct-vs-linear", 2.0, False)])
    rows = per_unit.collect_results(tmp_path)
    assert [(r["predictor"], r["regret"]) for r in rows] == [("direct", 2.0)]


def test_direct_hgb_only_file_is_rejected(tmp_path: Path) -> None:
    _write_direct(tmp_path, [_direct("direct-vs-hgb", 1.0, True, "hgb")])
    with pytest.raises(ValueError, match="linear No-text fallback"):
        per_unit.collect_results(tmp_path)


def test_direct_ambiguous_linear_rows_are_rejected(tmp_path: Path) -> None:
    _write_direct(tmp_path, [_direct("direct-vs-linear", 1.0, True), _direct("direct", 2.0, False)])
    with pytest.raises(ValueError, match="Ambiguous Direct"):
        per_unit.collect_results(tmp_path)


def test_evaluator_writes_default_serving_profile() -> None:
    from textpredopt.pipeline import evaluate as ev
    assert ev.SERVING_PROFILE == "default" == per_unit.DEFAULT_SERVING_PROFILE


def test_mixed_profiles_within_one_group_are_rejected() -> None:
    seen: dict[tuple[str, ...], str] = {}
    key = ("inventory", "linear", "Gemma-E2B-Direct")
    per_unit._check_provenance(seen, key, _row("ollama-q4", "ollama-4bit"))
    with pytest.raises(ValueError, match="Mixed serving profiles"):
        per_unit._check_provenance(seen, key, _row("bf16-vllm", "default"))


def test_same_profile_across_units_of_one_group_is_accepted() -> None:
    seen: dict[tuple[str, ...], str] = {}
    key = ("inventory", "linear", "Gemma-E2B-Direct")
    per_unit._check_provenance(seen, key, _row("ollama-q4", "ollama-4bit"))
    per_unit._check_provenance(seen, key, _row("ollama-q4", "ollama-4bit"))
