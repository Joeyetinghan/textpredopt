"""Tests for the conformance gate and contributor-skill interface."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from textpredopt.conformance import (
    CheckResult,
    CheckStatus,
    ConformanceCell,
    ConformanceReport,
    run_admission,
    run_all,
)
from textpredopt.conformance.checks import (
    check_effective_text_sample_size,
    check_feature_provenance,
    check_pretraining_leakage,
    check_seed_replication_independence,
    run_conformance_checks,
)
from textpredopt.conformance.cli import main, render_table
from textpredopt.conformance.placeholders import SCAFFOLD_SENTINEL
from textpredopt.harness.cli import main as harness_main
from textpredopt.harness.multiseed_schema import (
    MultiSeedReport,
    build_multiseed_report,
)
from textpredopt.harness.schemas import Instance, TextDocument


def test_degenerate_synthetic_cell_fails_non_degenerate_decision_gate() -> None:
    cell = ConformanceCell(
        name="always_wait_synthetic",
        structure="synthetic_binary",
        adapter="in_memory",
        datasheet={
            "temporal": False,
            "decision_maker": {
                "justification": "A named analyst owns this decision.",
                "citation": "Synthetic protocol, section 1.",
            },
            "evaluation_mass": {
                "kind": "seeds",
                "minimum_decision_events_per_origin": 10,
            },
        },
        measurements={
            "evaluation_mass": {
                "count": 10,
                "decision_events_per_origin": [10] * 10,
            },
            "non_degenerate_decision": {
                "oracle_actions": ["wait"] * 100,
                "trivial_policy_margins": {
                    "always_wait": [[1.0] * 10 for _ in range(10)]
                },
            },
        },
    )

    report = run_admission(cell)
    by_id = {check.check_id: check for check in report.checks}
    assert [check.check_id for check in report.checks] == ["A1", "A2", "A3"]
    assert by_id["A1"].status is CheckStatus.PASS
    assert by_id["A2"].status is CheckStatus.PASS
    assert by_id["A3"].status is CheckStatus.FAIL
    assert by_id["A3"].value["distinct_action_signatures"] == 1
    assert report.exit_code == 1


def test_report_predating_provenance_recording_errors_instead_of_passing() -> None:
    """An old report is missing evidence, not evidence that text carries signal."""

    legacy = {
        "config": "legacy fixture",
        "seeds": [0],
        "reference_extractor": "structured_only",
        "bootstrap_samples": 32,
        "results": {},
        "ranking_agreement": {},
        "pairwise_ordering_flips": {},
        "selection": {},
        "hyperparameter_sensitivity": {},
    }
    with pytest.raises(ValueError, match="predates provenance recording"):
        MultiSeedReport.from_dict({"schema_version": "textpredopt_multiseed_v1", **legacy})
    with pytest.raises(ValueError, match="predates provenance recording"):
        build_multiseed_report(legacy)



def _sensitivity_report(tuned_arms: tuple[str, ...]) -> MultiSeedReport:
    """Build a report whose tuned regularisation path covers only some arms."""

    arms = ("tfidf", "oracle_semantic")
    return build_multiseed_report(
        {
            "config": "in-memory sensitivity fixture",
            "seeds": list(_PROBE_SEEDS),
            "reference_extractor": "structured_only",
            "bootstrap_samples": 32,
            "arm_provenance": {arm: _arm_provenance(arm) for arm in arms},
            "results": {arm: {_PROBE_SPLIT: _arm_result(1.0)} for arm in arms},
            "ranking_agreement": {},
            "pairwise_ordering_flips": {},
            "selection": {},
            "hyperparameter_sensitivity": {
                arm: {
                    "decision": {
                        "l2_penalty": {
                            _PROBE_SPLIT: {
                                "0.1": {"value": 0.1},
                                "1.0": {"value": 1.0},
                            }
                        }
                    }
                }
                for arm in tuned_arms
            },
        }
    )


def _sample_size_cell(tuned_arms: tuple[str, ...]) -> ConformanceCell:
    """Build a text-inflated cell whose evaluated arm B9 audits."""

    return ConformanceCell(
        name="effective_text_sample_size_probe",
        structure="synthetic_binary",
        adapter="in_memory",
        datasheet={
            "evaluation": {
                "evaluated_arm": "tfidf",
                "split": _PROBE_SPLIT,
            },
            "effective_text_sample_size": {
                "split": "train",
                "tuned_regularization_path": {
                    "parameter": "l2_penalty",
                    "values": [0.1, 1.0],
                },
            },
        },
        multiseed_report=_sensitivity_report(tuned_arms),
        measurements={"effective_text_sample_size": {"effective_n": 8, "row_n": 64}},
    )


def test_effective_sample_size_audits_the_evaluated_arm() -> None:
    """B9 verifies the regularisation path of the arm that was evaluated."""

    untuned = check_effective_text_sample_size(
        _sample_size_cell(("oracle_semantic",))
    )
    assert untuned.status is CheckStatus.FAIL
    assert untuned.value["audited_arms"] == ["tfidf"]
    assert untuned.value["regularization_path_by_arm"]["tfidf"]["verified"] is False

    tuned = check_effective_text_sample_size(_sample_size_cell(("tfidf",)))
    assert tuned.status is CheckStatus.PASS
    assert tuned.warning is False
    assert tuned.value["evaluated_arm"] == "tfidf"
    assert set(tuned.value["regularization_path_by_arm"]) == {"tfidf"}


def _replication_cell(
    declaration: dict[str, object] | None,
    measurement: dict[str, object] | None,
    *,
    report: MultiSeedReport | None = None,
) -> ConformanceCell:
    """Build the smallest cell B10 can read a replication claim from."""

    datasheet: dict[str, object] = {
        "temporal": False,
        "evaluation": {
            "multiseed_report": "artifacts/report.json",
            "evaluated_arm": "tfidf",
            "split": _PROBE_SPLIT,
        },
    }
    if declaration is not None:
        datasheet["seed_independence"] = declaration
    return ConformanceCell(
        name="replication_probe",
        structure="synthetic_binary",
        adapter="in_memory",
        datasheet=datasheet,
        multiseed_report=report,
        measurements=(
            {"seed_independence": measurement} if measurement is not None else {}
        ),
    )


def test_seed_replications_sharing_instances_fail_b10() -> None:
    """Ten seeds that pool to one split's worth of content are not ten draws."""

    declaration = {
        "split": _PROBE_SPLIT,
        "minimum_distinct_instance_fraction": 0.99,
    }
    correlated = check_seed_replication_independence(
        _replication_cell(
            declaration,
            {
                "arm": "tfidf",
                "seeds": list(_PROBE_SEEDS),
                "instances_per_seed": [128] * 10,
                "distinct_instances": 137,
            },
        )
    )

    assert correlated.status is CheckStatus.FAIL
    assert correlated.value["expected_distinct_instances"] == 1280
    assert correlated.value["distinct_instances"] == 137
    assert correlated.value["distinct_instance_fraction"] < 0.99

    independent = check_seed_replication_independence(
        _replication_cell(
            declaration,
            {
                "arm": "tfidf",
                "seeds": list(_PROBE_SEEDS),
                "instances_per_seed": [128] * 10,
                "distinct_instances": 1280,
            },
        )
    )

    assert independent.status is CheckStatus.PASS
    assert independent.value["distinct_instance_fraction"] == 1.0


def test_b10_errors_rather_than_passes_without_per_seed_provenance() -> None:
    """A report that cannot show the replications is missing evidence."""

    declaration = {
        "split": _PROBE_SPLIT,
        "minimum_distinct_instance_fraction": 0.99,
    }
    no_report = check_seed_replication_independence(
        _replication_cell(declaration, None)
    )

    assert no_report.status is CheckStatus.ERROR
    assert "report" in (no_report.reason or "")

    single_seed = check_seed_replication_independence(
        _replication_cell(
            declaration,
            None,
            report=_probe_report({"tfidf": {"seeds": [0]}}),
        )
    )

    assert single_seed.status is CheckStatus.ERROR
    assert "fewer than two seeds" in (single_seed.reason or "")


def test_b10_skips_only_when_the_cell_declares_no_replication_claim() -> None:
    """An absent declaration is recorded, never silently passed."""

    undeclared = check_seed_replication_independence(_replication_cell(None, None))

    assert undeclared.status is CheckStatus.SKIP
    assert "seed_independence" in (undeclared.reason or "")

    malformed = check_seed_replication_independence(
        _replication_cell({"split": _PROBE_SPLIT}, None)
    )

    assert malformed.status is CheckStatus.FAIL


_LEAKAGE_SEEDS = [0, 1, 2]
_LEAKAGE_SPLIT = "test_id"
_LEAKAGE_INSTANCE_COUNTS = [4, 4, 4]
_LEAKAGE_DIGEST = "sha256:" + "2b" * 32
_LEAKAGE_MODEL = "qwen2.5:3b"
_LEAKAGE_PROBE_ARM = "entity_date_probe_llm_json_ollama_qwen25_3b"
_LEAKAGE_REFERENCE_ARM = "structured_only"


def _leakage_split_provenance(
    *,
    instance_counts: list[int] | None = None,
    digest: str = _LEAKAGE_DIGEST,
) -> dict[str, object]:
    return {
        "instance_counts": list(_LEAKAGE_INSTANCE_COUNTS if instance_counts is None else instance_counts),
        "instance_id_digest": digest,
        "shuffled_within_split": None,
        "split_permutation_seed": None,
    }


def _leakage_provenance_entry(
    *,
    extractor: str,
    wrapped_extractor: dict[str, object] | None = None,
    seeds: list[int] | None = None,
    splits: dict[str, dict[str, object]] | None = None,
) -> dict[str, object]:
    return {
        "extractor": extractor,
        "extractor_id": extractor,
        "identity": {"extractor": extractor, "schema_version": "leakage_fixture_v1"},
        "wrapped_extractor": wrapped_extractor,
        "shuffle_seed": None,
        "seeds": list(_LEAKAGE_SEEDS if seeds is None else seeds),
        "splits": splits or {_LEAKAGE_SPLIT: _leakage_split_provenance()},
    }


def _leakage_arm_result(regret_by_seed: list[list[float]]) -> dict[str, object]:
    flat = [value for group in regret_by_seed for value in group]
    return {
        "mean_regret": sum(flat) / len(flat),
        "negative_regret_fraction": 0.0,
        "per_instance_regret": regret_by_seed,
    }


def _leakage_report(
    *,
    probe_provenance: dict[str, object] | None,
    probe_regret_by_split: dict[str, list[list[float]]],
    reference_regret_by_split: dict[str, list[list[float]]] | None = None,
    probe_arm: str = _LEAKAGE_PROBE_ARM,
    reference_arm: str = _LEAKAGE_REFERENCE_ARM,
) -> MultiSeedReport:
    """Build the smallest multiseed report B11 can audit a probe against."""

    reference_regret_by_split = reference_regret_by_split or {
        split: [[0.0] * len(group[0])] * len(group)
        for split, group in probe_regret_by_split.items()
    }
    provenance: dict[str, object] = {
        reference_arm: _leakage_provenance_entry(
            extractor=reference_arm,
            splits={
                split: _leakage_split_provenance() for split in reference_regret_by_split
            },
        )
    }
    if probe_provenance is not None:
        provenance[probe_arm] = probe_provenance
    return build_multiseed_report(
        {
            "config": "in-memory leakage fixture",
            "seeds": list(_LEAKAGE_SEEDS),
            "reference_extractor": reference_arm,
            "bootstrap_samples": 32,
            "arm_provenance": provenance,
            "results": {
                reference_arm: {
                    split: _leakage_arm_result(regret)
                    for split, regret in reference_regret_by_split.items()
                },
                **(
                    {
                        probe_arm: {
                            split: _leakage_arm_result(regret)
                            for split, regret in probe_regret_by_split.items()
                        }
                    }
                    if probe_provenance is not None
                    else {}
                ),
            },
            "ranking_agreement": {},
            "pairwise_ordering_flips": {},
            "selection": {},
            "hyperparameter_sensitivity": {},
        }
    )


def _leakage_cell(
    declaration: dict[str, object] | None,
    report: MultiSeedReport | None,
) -> ConformanceCell:
    datasheet: dict[str, object] = {"temporal": True}
    if declaration is not None:
        datasheet["pretraining_leakage"] = declaration
    return ConformanceCell(
        name="leakage_probe",
        structure="synthetic_binary",
        adapter="in_memory",
        datasheet=datasheet,
        multiseed_report=report,
    )


def _wrapping_provenance(model: str = _LEAKAGE_MODEL) -> dict[str, object]:
    """Return a probe arm's provenance, correctly wrapping an LLM extractor."""

    return _leakage_provenance_entry(
        extractor="entity_date_probe",
        wrapped_extractor={
            "extractor": "llm_json",
            "extractor_id": "llm_json_ollama_qwen25_3b_probed_internal",
            "identity": {"extractor": "llm_json", "model": model},
        },
    )


def test_pretraining_leakage_skips_without_a_declaration() -> None:
    """No declaration means no LLM result on the cell is audited."""

    result = check_pretraining_leakage(_leakage_cell(None, None))

    assert result.status is CheckStatus.SKIP
    assert "unaudited for pretraining leakage" in (result.reason or "")


def test_pretraining_leakage_is_declared_when_the_corpus_predates_every_cutoff() -> None:
    """A cell whose corpus is entirely post-cutoff needs no probe at all."""

    declaration = {
        "probe_arm": _LEAKAGE_PROBE_ARM,
        "corpus_period": "2024-01-01/2024-06-01",
        "extractor_cutoffs": {_LEAKAGE_MODEL: "2023-12"},
    }
    result = check_pretraining_leakage(_leakage_cell(declaration, None))

    assert result.status is CheckStatus.DECLARED
    assert "no leakage probe is needed" in (result.reason or "")
    assert result.value["corpus_period"] == "2024-01-01/2024-06-01"


def test_pretraining_leakage_errors_when_the_probe_arm_is_missing() -> None:
    """A declared probe the report never ran cannot be audited as a pass."""

    declaration = {
        "probe_arm": _LEAKAGE_PROBE_ARM,
        "corpus_period": "2014-01-01/2016-01-01",
        "extractor_cutoffs": {_LEAKAGE_MODEL: "2023-12"},
    }
    report = _leakage_report(
        probe_provenance=None,
        probe_regret_by_split={_LEAKAGE_SPLIT: [[5.0] * 4] * 3},
    )
    result = check_pretraining_leakage(_leakage_cell(declaration, report))

    assert result.status is CheckStatus.ERROR
    assert _LEAKAGE_PROBE_ARM in (result.reason or "")
    assert "run_extract" in (result.reason or "")


def test_pretraining_leakage_errors_when_the_probe_wraps_the_wrong_model() -> None:
    """A probe over an unlisted model has no declared cutoff to check it against."""

    declaration = {
        "probe_arm": _LEAKAGE_PROBE_ARM,
        "corpus_period": "2014-01-01/2016-01-01",
        "extractor_cutoffs": {_LEAKAGE_MODEL: "2023-12"},
    }
    report = _leakage_report(
        probe_provenance=_wrapping_provenance(model="llama3.1:8b"),
        probe_regret_by_split={_LEAKAGE_SPLIT: [[5.0] * 4] * 3},
    )
    result = check_pretraining_leakage(_leakage_cell(declaration, report))

    assert result.status is CheckStatus.ERROR
    assert "not among the declared extractor_cutoffs" in (result.reason or "")


def test_pretraining_leakage_passes_when_the_probe_does_not_beat_the_reference() -> None:
    """Entity and date alone doing no better than structured_only is clean."""

    declaration = {
        "probe_arm": _LEAKAGE_PROBE_ARM,
        "corpus_period": "2014-01-01/2016-01-01",
        "extractor_cutoffs": {_LEAKAGE_MODEL: "2023-12"},
    }
    report = _leakage_report(
        probe_provenance=_wrapping_provenance(),
        probe_regret_by_split={_LEAKAGE_SPLIT: [[5.0] * 4] * 3},
        reference_regret_by_split={_LEAKAGE_SPLIT: [[5.0] * 4] * 3},
    )
    result = check_pretraining_leakage(_leakage_cell(declaration, report))

    assert result.status is CheckStatus.PASS
    assert result.value["contaminated_splits"] == []
    interval = result.value["probe_minus_reference_by_split"][_LEAKAGE_SPLIT]
    assert interval["mean"] == 0.0


def test_pretraining_leakage_fails_when_the_probe_beats_the_reference() -> None:
    """Memorised entity and date alone beating structured_only voids the cell."""

    declaration = {
        "probe_arm": _LEAKAGE_PROBE_ARM,
        "corpus_period": "2014-01-01/2016-01-01",
        "extractor_cutoffs": {_LEAKAGE_MODEL: "2023-12"},
    }
    report = _leakage_report(
        probe_provenance=_wrapping_provenance(),
        probe_regret_by_split={_LEAKAGE_SPLIT: [[1.0] * 4] * 3},
        reference_regret_by_split={_LEAKAGE_SPLIT: [[10.0] * 4] * 3},
    )
    result = check_pretraining_leakage(_leakage_cell(declaration, report))

    assert result.status is CheckStatus.FAIL
    assert result.value["contaminated_splits"] == [_LEAKAGE_SPLIT]
    interval = result.value["probe_minus_reference_by_split"][_LEAKAGE_SPLIT]
    assert interval["ci_95"][1] < 0.0


def test_pretraining_leakage_runs_after_seed_independence_in_the_gate_ordering() -> None:
    """B11 is wired into the per-cell gate immediately after B10."""

    cell = _leakage_cell(None, None)
    check_ids = [check.check_id for check in run_conformance_checks(cell)]

    assert check_ids[-2:] == ["B10", "B11"]


def test_snapshot_derived_feature_is_rejected_even_when_name_claims_anchor() -> None:
    feature = "sku.has_public_exploit_ref_at_anchor"
    cell = ConformanceCell(
        name="snapshot_feature",
        structure="synthetic_binary",
        adapter="in_memory",
        datasheet={
            "feature_provenance": {
                "features": [
                    {"feature": feature, "timing": "as_of_snapshot"}
                ]
            }
        },
        measurements={"feature_names": [feature]},
    )

    result = check_feature_provenance(cell)
    assert result.status is CheckStatus.FAIL
    assert result.value["snapshot_manifest_entries"] == [feature]


def test_cli_writes_json_and_exits_nonzero_on_any_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = ConformanceReport(
        cell_name="failed_cell",
        scope="all",
        checks=(
            CheckResult(
                check_id="A3",
                title="Non-degenerate decision",
                status=CheckStatus.FAIL,
                explanation="Measured one oracle action signature.",
                value={"distinct_action_signatures": 1},
            ),
        ),
    )
    monkeypatch.setattr(
        "textpredopt.conformance.cli.resolve_cell",
        lambda cell, registry_path=None: cell,
    )
    monkeypatch.setattr(
        "textpredopt.conformance.cli.run_all", lambda cell: failed
    )
    json_path = tmp_path / "conformance.json"

    assert main(["failed_cell", "--json", str(json_path)]) == 1
    assert json.loads(json_path.read_text(encoding="utf-8"))["status"] == "FAIL"


def test_scaffolded_cell_has_actionable_failures_then_clean_gate_states(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exercise the contributor path from scaffold through filled declarations."""

    registry_directory = tmp_path / "registry"
    registry_directory.mkdir()
    registry_path = registry_directory / "textpredopt-core-0.1.0.yaml"
    registry_path.write_text(
        json.dumps({"registry_version": registry_path.stem, "tasks": []}),
        encoding="utf-8",
    )
    assert harness_main(
        [
            "--registry",
            str(registry_path),
            "scaffold",
            "example_domain",
            "--structure",
            "newsvendor_capacitated",
            "--adapter",
            "example_adapter",
        ]
    ) == 0
    task_directory = tmp_path / "tasks" / "example_domain"
    assert (task_directory / "README.md").is_file()
    assert (task_directory / "datasheet.md").is_file()
    assert (tmp_path / "src" / "textpredopt" / "adapters" / "example_domain.py").is_file()
    assert (tmp_path / "configs" / "dataset" / "example_domain.yaml").is_file()
    assert (tmp_path / "configs" / "experiment" / "example_domain.yaml").is_file()
    assert (tmp_path / "tests" / "test_example_domain_provider.py").is_file()
    conformance_path = task_directory / "conformance.json"
    scaffold = json.loads(conformance_path.read_text(encoding="utf-8"))
    assert scaffold["decision_maker"]["justification"] == SCAFFOLD_SENTINEL

    assert main(["--registry", str(registry_path), "example_domain", "--no-json"]) == 1
    output = capsys.readouterr().out
    assert all(
        check_id in output
        for check_id in ("A1", "A2", "A3", "B5", "B6", "B7", "B8", "B9", "B10", "B11")
    )
    assert "A1 FAIL: set decision_maker.justification" in output
    assert "tasks/example_domain/conformance.json" in output

    filled = _filled_scaffold_declarations(scaffold)
    conformance_path.write_text(json.dumps(filled, indent=2) + "\n", encoding="utf-8")
    cell = ConformanceCell(
        name="example_domain",
        structure="example_structure",
        adapter="example_adapter",
        datasheet=filled,
        instances_by_split={"train": [_minimal_instance()]},
        measurements={
            "evaluation_mass": {
                "count": 10,
                "decision_events_per_origin": [10] * 10,
            },
            "feature_names": ["context.anchor_feature"],
            "beats_floors": {
                "paired_advantages": {"trivial:baseline": [[1.0] * 10]},
                "source_baseline_count": 0,
            },
            "effective_text_sample_size": {"effective_n": 1, "row_n": 1},
            "seed_independence": {
                "arm": "real",
                "seeds": list(range(10)),
                "instances_per_seed": [1] * 10,
                "distinct_instances": 10,
            },
        },
    )
    report = run_all(cell)
    assert all(
        check.status in {CheckStatus.PASS, CheckStatus.SKIP} for check in report.checks
    )


_PROBE_SPLIT = "test_id"
_PROBE_SEEDS = list(range(10))
_PROBE_INSTANCE_COUNTS = [4] * 10
_PROBE_INSTANCE_DIGEST = "sha256:" + "1a" * 32
_PROBE_SCHEMA = "probe_fixture_v1"
_PROBE_IDENTITIES: dict[str, dict[str, object]] = {
    "structured_only": {
        "extractor": "structured_only",
        "schema_version": _PROBE_SCHEMA,
    },
    "tfidf": {
        "extractor": "tfidf",
        "schema_version": _PROBE_SCHEMA,
        "max_features": 5000,
    },
    "oracle_semantic": {
        "extractor": "oracle_semantic",
        "schema_version": _PROBE_SCHEMA,
    },
}


def _probe_report(
    provenance_overrides: dict[str, dict[str, object]] | None = None
) -> MultiSeedReport:
    """Build the smallest multi-arm report the per-cell checks can read.

    ``provenance_overrides`` forges one arm's recorded provenance so a test can
    submit a report whose arrays no longer match what they claim to be.
    """

    overrides = provenance_overrides or {}
    arms = {
        "structured_only": 4.0,
        "tfidf": 3.0,
        "oracle_semantic": 1.0,
    }
    return build_multiseed_report(
        {
            "config": "in-memory probe fixture",
            "seeds": list(_PROBE_SEEDS),
            "reference_extractor": "structured_only",
            "bootstrap_samples": 32,
            "arm_provenance": {
                arm: _arm_provenance(arm, **overrides.get(arm, {})) for arm in arms
            },
            "results": {
                arm: {_PROBE_SPLIT: _arm_result(regret)}
                for arm, regret in arms.items()
            },
            "ranking_agreement": {},
            "pairwise_ordering_flips": {},
            "selection": {},
            "hyperparameter_sensitivity": {},
        }
    )


def _arm_result(regret: float) -> dict[str, object]:
    """Return one report arm/split entry with ten paired seed groups."""

    return {
        "mean_regret": regret,
        "negative_regret_fraction": 0.0,
        "per_instance_regret": [[regret] * 4 for _ in range(10)],
    }


def _arm_provenance(
    arm: str,
    *,
    seeds: list[int] | None = None,
    instance_counts: list[int] | None = None,
    instance_id_digest: str = _PROBE_INSTANCE_DIGEST,
) -> dict[str, object]:
    """Record the extractor configuration behind one fixture arm."""

    split_record: dict[str, object] = {
        "instance_counts": list(
            _PROBE_INSTANCE_COUNTS if instance_counts is None else instance_counts
        ),
        "instance_id_digest": instance_id_digest,
        "shuffled_within_split": None,
        "split_permutation_seed": None,
    }
    return {
        "extractor": _PROBE_IDENTITIES[arm]["extractor"],
        "extractor_id": arm,
        "identity": dict(_PROBE_IDENTITIES[arm]),
        "wrapped_extractor": None,
        "shuffle_seed": None,
        "seeds": list(_PROBE_SEEDS if seeds is None else seeds),
        "splits": {_PROBE_SPLIT: split_record},
    }


def _filled_scaffold_declarations(scaffold: dict[str, object]) -> dict[str, object]:
    """Replace scaffold sentinels with a minimal complete declaration set."""

    filled = json.loads(json.dumps(scaffold))
    filled.update(
        {
            "temporal": False,
            "decision_maker": {"justification": "A planner decides.", "citation": "Source."},
            "evaluation_mass": {"kind": "seeds", "minimum_decision_events_per_origin": 10},
            "non_degenerate_decision": {
                "evaluation_seeds": [0],
                "split": "train",
                "oracle_scenario_count": 1,
                "trivial_policies": ["baseline"],
            },
            "evaluation": {
                "multiseed_report": "artifacts/report.json",
                "evaluated_arm": "real",
                "split": "train",
                "trivial_policies": ["baseline"],
                "source_baselines": [],
            },
            "feature_provenance": {
                "evaluated_extractor": "configs/extractor/example.yaml",
                "interactions": False,
                "features": [
                    {"feature": "context.anchor_feature", "timing": "as_of_anchor"}
                ],
            },
            "split_integrity": {},
            "oracle_ceiling": {
                "evaluation_seeds": [0],
                "split": "train",
                "scenario_counts": [1, 2, 3],
                "target_scenario_count": 2,
                "relative_convergence_tolerance": 0.1,
                "negative_regret_diagnostic_arms": [],
            },
            "effective_text_sample_size": {
                "split": "train",
                "tuned_regularization_path": {"parameter": "l2", "values": [0.1, 1.0]},
            },
            "seed_independence": {
                "split": "train",
                "minimum_distinct_instance_fraction": 0.99,
            },
        }
    )
    # This synthetic example cell runs no LLM extractor and wires no
    # multiseed report, so there is nothing for a leakage probe to audit;
    # removing the scaffolded section (rather than filling it with sentinels
    # a report could never back) lets B11 report its clean SKIP state.
    del filled["pretraining_leakage"]
    return filled


def _minimal_instance() -> Instance:
    """Build the minimal valid instance needed by the split-integrity check."""

    return Instance(
        instance_id="example-train-0",
        split="train",
        text_docs=[TextDocument(doc_id="document-0", text="brief", doc_type="brief")],
        structured_covariates={"skus": [{}]},
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )


def _provenance_cell(features: list[dict[str, object]], observed: list[str]) -> ConformanceCell:
    """Build the smallest cell B5 can measure feature provenance against."""

    return ConformanceCell(
        name="provenance_probe",
        structure="threshold_act_wait",
        adapter="in_memory",
        datasheet={"feature_provenance": {"features": features}},
        measurements={"feature_names": observed},
    )


def test_anchor_timed_feature_passes_b5() -> None:
    result = check_feature_provenance(
        _provenance_cell(
            [{"feature": "context.anchor_date", "timing": "as_of_anchor"}],
            ["context.anchor_date"],
        )
    )

    assert result.status is CheckStatus.PASS
    assert result.value["declared_window_entries"] == []
    assert result.reason is None


def test_declared_window_feature_reports_declared_without_failing_b5() -> None:
    """The third B5 state records an unverifiable declaration instead of guessing."""

    declaration = (
        "Time-MMD assigns each fact to a date window; no authoring time exists "
        "upstream and some facts contain post-window information."
    )
    result = check_feature_provenance(
        _provenance_cell(
            [
                {"feature": "context.anchor_date", "timing": "as_of_anchor"},
                {
                    "prefix": "extract::",
                    "timing": "as_of_declared_window",
                    "declaration": declaration,
                },
            ],
            ["context.anchor_date", "extract::tfidf::gasoline"],
        )
    )

    assert result.status is CheckStatus.DECLARED
    assert result.value["declared_window_entries"] == [
        {"pattern": "extract::", "declaration": declaration}
    ]
    assert result.value["observed_declared_window_features"] == [
        "extract::tfidf::gasoline"
    ]
    assert result.value["missing_features"] == []
    assert declaration in (result.reason or "")


def test_declared_window_rule_without_a_declaration_is_malformed() -> None:
    result = check_feature_provenance(
        _provenance_cell(
            [{"prefix": "extract::", "timing": "as_of_declared_window"}],
            ["extract::tfidf::gasoline"],
        )
    )

    assert result.status is CheckStatus.FAIL
    assert result.value["malformed_manifest_entries"] == [0]


def test_declared_check_colours_the_report_without_failing_the_gate() -> None:
    """A DECLARED row keeps exit code zero and is printed under the table."""

    declared = CheckResult(
        check_id="B5",
        title="No snapshot-derived features",
        status=CheckStatus.DECLARED,
        explanation="Matched every feature to a provenance declaration.",
        value={"declared_window_entries": [{"pattern": "extract::"}]},
        reason="extract::: authoring time is unverifiable upstream.",
    )
    report = ConformanceReport(
        cell_name="declared_cell", scope="all", checks=(declared,)
    )

    assert report.status is CheckStatus.DECLARED
    assert report.passed
    assert report.exit_code == 0
    rendered = render_table(report)
    assert "Gate: DECLARED" in rendered
    assert "DECLARED B5: extract::: authoring time is unverifiable upstream." in rendered
    assert report.to_dict()["status"] == "DECLARED"


def test_declared_result_requires_its_declaration_text() -> None:
    with pytest.raises(ValueError, match="declared check"):
        CheckResult(
            check_id="B5",
            title="No snapshot-derived features",
            status=CheckStatus.DECLARED,
            explanation="Matched every feature to a provenance declaration.",
            value={},
        )


def test_b6_fails_a_split_declared_in_distribution_that_is_a_later_window() -> None:
    """A split's name is not its meaning, and the declaration is audited.

    Two cells declared `test_ood_style` as carrying `test_id` semantics while
    also listing it in `split_integrity.ordered_splits` as a block *after*
    `test_id`. Both declarations cannot be true. Every contrast reported on
    such a split means something other than what its name says, so B6 refuses
    the cell rather than leaving the reader to notice.
    """

    from datetime import date

    from textpredopt.conformance.checks import _mislabelled_split_semantics

    def instance(instance_id: str, anchor: str, stamped: str) -> Instance:
        return Instance(
            instance_id=instance_id,
            split="test_id",
            text_docs=[TextDocument(doc_id="d", text="t", doc_type="note")],
            structured_covariates={
                "skus": [{"sku_id": "s"}],
                "context": {"anchor_date": anchor, "split_semantic": stamped},
            },
            semantic_targets_optional=None,
            uncertainty_targets={},
            optimization_metadata={},
        )

    cell = ConformanceCell(
        name="synthetic",
        structure="threshold_act_wait",
        adapter="none",
        datasheet={
            "temporal": True,
            "split_integrity": {
                "ordered_splits": ["test_id", "test_ood_style"],
                "anchor_date_feature": "structured_covariates.context.anchor_date",
            },
        },
        dataset_config={"split_semantics": {"test_id": "test_id", "test_ood_style": "test_id"}},
        instances_by_split={
            "test_id": [
                instance("a", "2024-01-01", "test_id"),
                instance("b", "2024-06-01", "test_id"),
            ],
            "test_ood_style": [
                instance("c", "2025-01-01", "test_id"),
                instance("d", "2025-06-01", "test_id"),
            ],
        },
    )

    offenders = _mislabelled_split_semantics(cell)

    assert len(offenders) == 1
    assert offenders[0]["split"] == "test_ood_style"
    assert offenders[0]["anchor_range"] == ["2025-01-01", "2025-06-01"]

    # Declaring it what it is -- a later window -- clears the check.
    # Declaring it what it is clears the window complaint, and regenerating the
    # split so its stamp agrees clears the stamp complaint.
    cell.dataset_config["split_semantics"]["test_ood_style"] = "test_future"
    cell.instances_by_split["test_ood_style"] = [
        instance("c", "2025-01-01", "test_future"),
        instance("d", "2025-06-01", "test_future"),
    ]
    assert _mislabelled_split_semantics(cell) == []


def test_b6_accepts_a_style_holdout_that_shares_the_in_distribution_window() -> None:
    """Amazon and StockNet hold out an entity inside the window; that is valid."""

    from textpredopt.conformance.checks import _mislabelled_split_semantics

    def instance(instance_id: str, anchor: str, stamped: str) -> Instance:
        return Instance(
            instance_id=instance_id,
            split="test_id",
            text_docs=[TextDocument(doc_id="d", text="t", doc_type="note")],
            structured_covariates={
                "skus": [{"sku_id": "s"}],
                "context": {"anchor_date": anchor, "split_semantic": stamped},
            },
            semantic_targets_optional=None,
            uncertainty_targets={},
            optimization_metadata={},
        )

    cell = ConformanceCell(
        name="synthetic",
        structure="threshold_act_wait",
        adapter="none",
        datasheet={
            "temporal": True,
            "split_integrity": {
                "ordered_splits": ["test_id"],
                "anchor_date_feature": "structured_covariates.context.anchor_date",
            },
        },
        dataset_config={"split_semantics": {"test_id": "test_id", "test_ood_style": "test_id"}},
        instances_by_split={
            "test_id": [
                instance("a", "2019-07-01", "test_id"),
                instance("b", "2019-10-01", "test_id"),
            ],
            "test_ood_style": [
                instance("c", "2019-07-01", "test_id"),
                instance("d", "2019-10-01", "test_id"),
            ],
        },
    )

    assert _mislabelled_split_semantics(cell) == []


def test_b6_fails_when_the_stamped_semantic_contradicts_the_declaration() -> None:
    """Correcting the config alone leaves the data asserting the opposite.

    The dataset config declares a semantic per split and the materializer
    stamps one into every instance. A first attempt at this fix changed only
    the config, so B6 passed while every materialized instance still claimed
    the split was in-distribution. The check reads both.
    """

    from textpredopt.conformance.checks import _mislabelled_split_semantics

    def instance(instance_id: str, anchor: str, stamped: str) -> Instance:
        return Instance(
            instance_id=instance_id,
            split="test_id",
            text_docs=[TextDocument(doc_id="d", text="t", doc_type="note")],
            structured_covariates={
                "skus": [{"sku_id": "s"}],
                "context": {"anchor_date": anchor, "split_semantic": stamped},
            },
            semantic_targets_optional=None,
            uncertainty_targets={},
            optimization_metadata={},
        )

    cell = ConformanceCell(
        name="synthetic",
        structure="threshold_act_wait",
        adapter="none",
        datasheet={
            "temporal": True,
            "split_integrity": {
                "ordered_splits": ["test_id", "test_ood_style"],
                "anchor_date_feature": "structured_covariates.context.anchor_date",
            },
        },
        dataset_config={
            "split_semantics": {"test_id": "test_id", "test_ood_style": "test_future"}
        },
        instances_by_split={
            "test_id": [instance("a", "2024-01-01", "test_id")],
            # Config says test_future; the data still says test_id.
            "test_ood_style": [instance("c", "2025-01-01", "test_id")],
        },
    )

    offenders = _mislabelled_split_semantics(cell)

    assert len(offenders) == 1
    assert offenders[0]["split"] == "test_ood_style"
    assert offenders[0]["declared_semantic"] == "test_future"
    assert offenders[0]["stamped_semantics"] == ["test_id"]

    # Regenerating the split so the stamp agrees clears the check.
    cell.instances_by_split["test_ood_style"] = [instance("c", "2025-01-01", "test_future")]
    assert _mislabelled_split_semantics(cell) == []


def test_paired_interval_reports_the_mean_its_bootstrap_estimates() -> None:
    """The point estimate must be the quantity the interval surrounds.

    The bootstrap resamples groups and then rows within them, so its estimand
    is the equal-weight mean over groups. Pooling rows instead weights a larger
    group more heavily, which puts the reported mean off the centre of its own
    interval on any cell whose groups differ in size -- both StockNet cells
    sample whole trading days, so their seeds hold 150 to 177 instances.
    """

    import numpy as np

    from textpredopt.conformance.statistics import paired_bootstrap_interval

    # Two groups of very different size and very different level.
    groups = [[10.0] * 90, [0.0] * 10]
    equal_weight = 5.0
    observation_weighted = 9.0

    interval = paired_bootstrap_interval(groups, n_bootstrap=2000, seed=0)

    assert interval.mean == pytest.approx(equal_weight)
    assert interval.mean != pytest.approx(observation_weighted)
    assert interval.lower <= interval.mean <= interval.upper
    assert interval.groups == 2
    assert interval.observations == 100


def test_paired_interval_is_unchanged_for_equal_sized_groups() -> None:
    """Equal groups make the two estimands identical, so nothing moves."""

    from textpredopt.conformance.statistics import paired_bootstrap_interval

    groups = [[1.0, 3.0], [5.0, 7.0]]

    assert paired_bootstrap_interval(groups, n_bootstrap=500, seed=0).mean == pytest.approx(4.0)


@pytest.mark.parametrize(
    "stamps, expected",
    [
        ((None, None), ["<missing>"]),
        (("test_future", None), ["<missing>", "test_future"]),
        (("test_future", "test_id"), ["test_future", "test_id"]),
    ],
    ids=["all missing", "partially stamped", "mixed values"],
)
def test_b6_rejects_missing_and_mixed_stamps(stamps: tuple, expected: list) -> None:
    """Skipping an unstamped split is how a half-regenerated one slips through."""

    from textpredopt.conformance.checks import _mislabelled_split_semantics

    def instance(instance_id: str, stamped: str | None) -> Instance:
        context: dict = {"anchor_date": "2025-01-01"}
        if stamped is not None:
            context["split_semantic"] = stamped
        return Instance(
            instance_id=instance_id,
            split="test_id",
            text_docs=[TextDocument(doc_id="d", text="t", doc_type="note")],
            structured_covariates={"skus": [{"sku_id": "s"}], "context": context},
            semantic_targets_optional=None,
            uncertainty_targets={},
            optimization_metadata={},
        )

    cell = ConformanceCell(
        name="synthetic",
        structure="threshold_act_wait",
        adapter="none",
        datasheet={
            "temporal": True,
            "split_integrity": {
                "ordered_splits": ["test_ood_style"],
                "anchor_date_feature": "structured_covariates.context.anchor_date",
            },
        },
        dataset_config={"split_semantics": {"test_ood_style": "test_future"}},
        instances_by_split={
            "test_ood_style": [instance(f"i{n}", s) for n, s in enumerate(stamps)]
        },
    )

    offenders = _mislabelled_split_semantics(cell)

    assert len(offenders) == 1
    assert offenders[0]["stamped_semantics"] == expected


def test_document_grouping_reduces_to_the_ungrouped_interval() -> None:
    """Singleton labels resample rows exactly as no labels do."""

    import numpy as np

    from textpredopt.conformance.statistics import paired_bootstrap_interval

    rng = np.random.default_rng(17)
    differences = [list(rng.normal(size=size)) for size in (6, 8, 5)]
    singleton = [[f"doc-{index}" for index in range(len(group))] for group in differences]

    ungrouped = paired_bootstrap_interval(differences, n_bootstrap=1000, seed=5)
    grouped = paired_bootstrap_interval(
        differences, unit_labels=singleton, n_bootstrap=1000, seed=5
    )

    assert grouped == ungrouped
    assert grouped.units == grouped.observations


def test_document_grouping_moves_an_interval_when_a_group_spans_instances() -> None:
    """Two instances built from one document are one draw, not two."""

    from textpredopt.conformance.statistics import paired_bootstrap_interval

    # Every seed holds one pair of instances that share a document and carry
    # the same large value, plus two instances that do not.
    differences = [[6.0, 6.0, 0.0, 0.0] for _ in range(8)]
    shared = [["shared", "shared", "own-a", "own-b"] for _ in range(8)]

    ungrouped = paired_bootstrap_interval(differences, n_bootstrap=4000, seed=9)
    grouped = paired_bootstrap_interval(
        differences, unit_labels=shared, n_bootstrap=4000, seed=9
    )

    assert grouped.observations == 32
    assert grouped.units == 24
    assert grouped.mean == pytest.approx(ungrouped.mean)
    assert grouped.upper - grouped.lower > ungrouped.upper - ungrouped.lower


def test_unit_labels_must_cover_every_observation() -> None:
    """A grouping that does not line up with the numbers is rejected."""

    from textpredopt.conformance.statistics import paired_bootstrap_interval

    with pytest.raises(ValueError, match="one unit label per observation"):
        paired_bootstrap_interval(
            [[1.0, 2.0]], unit_labels=[["a"]], n_bootstrap=10, seed=0
        )
    with pytest.raises(ValueError, match="cover every group"):
        paired_bootstrap_interval(
            [[1.0], [2.0]], unit_labels=[["a"]], n_bootstrap=10, seed=0
        )


def _text_instance(instance_id: str, split: str, texts: list[tuple[str, str]]) -> Instance:
    """Build an instance carrying the given (document id, text) pairs."""

    return Instance(
        instance_id=instance_id,
        split=split,
        text_docs=[
            TextDocument(doc_id=doc_id, text=text, doc_type="note")
            for doc_id, text in texts
        ],
        structured_covariates={"skus": [{"sku_id": "s"}]},
        semantic_targets_optional=None,
        uncertainty_targets={},
        optimization_metadata={},
    )


def test_document_group_label_reads_content_not_ids() -> None:
    """The same text under two ids is one group; no text is never shared."""

    from textpredopt.conformance.text_units import (
        document_group_label,
        split_document_summary,
    )

    first = _text_instance("a", "train", [("d1", "same text")])
    reposted = _text_instance("b", "train", [("d2", "same text")])
    other = _text_instance("c", "train", [("d3", "different text")])

    assert document_group_label(first) == document_group_label(reposted)
    assert document_group_label(first) != document_group_label(other)

    summary = split_document_summary([first, reposted, other])
    assert summary == {
        "instances": 3,
        "document_groups": 2,
        "groups_spanning_instances": 1,
        "max_instances_per_group": 2,
    }


def _b9_cell(train: list[Instance], selection: list[Instance]) -> ConformanceCell:
    """Build a one-row-per-instance cell B9 can audit end to end."""

    return ConformanceCell(
        name="document_unit_probe",
        structure="synthetic_binary",
        adapter="in_memory",
        datasheet={
            "evaluation": {"evaluated_arm": "tfidf", "split": _PROBE_SPLIT},
            "effective_text_sample_size": {
                "split": "train",
                "tuned_regularization_path": {
                    "parameter": "l2_penalty",
                    "values": [0.1, 1.0],
                },
            },
        },
        instances_by_split={"train": train, "val": selection},
    )


def test_b9_fails_when_a_document_id_reaches_the_selection_split() -> None:
    """A document on both sides of the train/val boundary is a split defect."""

    train = [_text_instance("t0", "train", [("d1", "alpha")])]
    leaked = [_text_instance("v0", "val", [("d1", "alpha")])]
    clean = [_text_instance("v0", "val", [("d2", "beta")])]

    failing = check_effective_text_sample_size(_b9_cell(train, leaked))
    passing = check_effective_text_sample_size(_b9_cell(train, clean))

    assert failing.status is CheckStatus.FAIL
    assert failing.value["selection_split_sharing"]["shared_document_ids"] == 1
    assert any("document identities appear in both" in text for text in failing.value["failures"])
    assert passing.status is CheckStatus.PASS
    assert passing.value["selection_split_sharing"]["shared_document_ids"] == 0


def test_b9_counts_a_repost_across_train_and_val_without_failing() -> None:
    """A repost is reported even when the rest of its row differs."""

    train = [_text_instance("t0", "train", [("d1", "alpha"), ("d2", "beta")])]
    repost = [_text_instance("v0", "val", [("d3", "alpha"), ("d4", "gamma")])]

    result = check_effective_text_sample_size(_b9_cell(train, repost))
    sharing = result.value["selection_split_sharing"]

    assert result.status is CheckStatus.PASS
    assert sharing["shared_document_ids"] == 0
    assert sharing["repeated_document_texts"] == 1
    assert sharing["instances_with_train_content"] == 1
    assert sharing["fraction_with_train_content"] == pytest.approx(1.0)


@pytest.mark.parametrize("kind", ("stock", "inventory"))
def test_b9_scopes_row_local_document_ids_to_the_source_window(kind: str) -> None:
    """The same normalized text fails B9 only when the window also matches."""

    def instance(split: str, window: str, position: int, text: str) -> Instance:
        if kind == "stock":
            instance_id = f"{split}-0"
            doc_id = f"document-{position:04d}"
            metadata = {"stocknet_pseudonymization_profile": {}}
        else:
            instance_id = f"inventory-{window}"
            doc_id = f"{instance_id}-doc-{position}"
            metadata = {"split": split, "source_type": "market_note"}
        row = _text_instance(instance_id, split, [(doc_id, text)])
        row.text_docs[0].metadata.update(metadata)
        if kind == "stock":
            row.optimization_metadata["anchor_date"] = window
        return row

    train = [instance("train", "2014-01-24", 0, "Café demand rises")]
    clean = [instance("val", "2014-01-24", 0, "Supply falls")]
    copied = [instance("val", "2014-01-24", 1, "Cafe\u0301 demand\n rises")]
    repost = [instance("val", "2014-01-30", 1, "Cafe\u0301 demand\n rises")]
    repost[0].text_docs.append(train[0].text_docs[0])

    passing = check_effective_text_sample_size(_b9_cell(train, clean))
    failing = check_effective_text_sample_size(_b9_cell(train, copied))
    reported = check_effective_text_sample_size(_b9_cell(train, repost))

    assert passing.status is CheckStatus.PASS
    assert passing.value["selection_split_sharing"]["shared_document_ids"] == 0
    assert passing.value["selection_split_sharing"]["instances_with_train_content"] == 0
    assert failing.status is CheckStatus.FAIL
    assert failing.value["selection_split_sharing"]["shared_document_ids"] == 1
    assert failing.value["selection_split_sharing"]["instances_with_train_content"] == 0
    assert reported.status is CheckStatus.PASS
    assert reported.value["selection_split_sharing"]["shared_document_ids"] == 0
    assert reported.value["selection_split_sharing"]["repeated_document_texts"] == 1
    assert reported.value["selection_split_sharing"]["instances_with_train_content"] == 1


@pytest.mark.parametrize("maximum", (1, 2, 4))
def test_b9_counts_document_groups_separately_from_rows(maximum: int) -> None:
    """Shared document content collapses to one group within a split."""
    train = [
        _text_instance(f"t{i}", "train", [(f"d{i}", "shared study text")])
        for i in range(maximum)
    ]
    val = [_text_instance("v0", "val", [("other", "validation text")])]
    result = check_effective_text_sample_size(_b9_cell(train, val))
    assert result.status is CheckStatus.PASS
    assert result.value["effective_text_n"] == maximum
    assert result.value["instances_per_document_group_max"] == maximum
    assert result.value["selection_split_sharing"]["shared_document_ids"] == 0


def test_two_level_bootstrap_ci_reduces_to_the_ungrouped_interval() -> None:
    """The harness bootstrap reduces exactly when every label is a singleton."""

    import numpy as np

    from textpredopt.harness.multiseed import two_level_bootstrap_ci

    rng = np.random.default_rng(2)
    method = [list(rng.normal(size=5)) for _ in range(4)]
    reference = [list(rng.normal(size=5)) for _ in range(4)]
    singleton = [[f"doc-{index}" for index in range(5)] for _ in range(4)]
    shared = [["shared", "shared", "a", "b", "c"] for _ in range(4)]

    ungrouped = two_level_bootstrap_ci(method, reference, n_bootstrap=800, seed=3)
    identical = two_level_bootstrap_ci(
        method, reference, unit_labels=singleton, n_bootstrap=800, seed=3
    )
    clustered = two_level_bootstrap_ci(
        method, reference, unit_labels=shared, n_bootstrap=800, seed=3
    )

    assert identical == ungrouped
    assert clustered != ungrouped


def test_multiseed_report_rejects_a_misaligned_document_group_field() -> None:
    """A recorded grouping must carry one label per scored instance."""

    from textpredopt.harness.multiseed_schema import build_multiseed_report

    def report(groups: object) -> None:
        build_multiseed_report(
            {
                "config": "in-memory document-group fixture",
                "seeds": [0],
                "reference_extractor": "structured_only",
                "bootstrap_samples": 8,
                "arm_provenance": {
                    "structured_only": _arm_provenance(
                        "structured_only", seeds=[0], instance_counts=[2]
                    )
                },
                "results": {
                    "structured_only": {
                        _PROBE_SPLIT: {
                            "mean_regret": 1.0,
                            "negative_regret_fraction": 0.0,
                            "per_instance_regret": [[1.0, 1.0]],
                            "per_instance_document_group": groups,
                        }
                    }
                },
                "ranking_agreement": {},
                "pairwise_ordering_flips": {},
                "selection": {},
                "hyperparameter_sensitivity": {},
            }
        )

    report([["a", "b"]])
    with pytest.raises(ValueError, match="per_instance_document_group"):
        report([["a"]])
    with pytest.raises(ValueError, match="per_instance_document_group"):
        report([["a", "b"], ["c", "d"]])
