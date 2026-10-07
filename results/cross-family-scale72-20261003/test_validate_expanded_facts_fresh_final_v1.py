from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import validate_expanded_facts_fresh_final_v1 as validator


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_unresolved_pins_refuse_before_evidence_read(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(validator.CPU_AUDIT_SHA256, next(iter(validator.CPU_AUDIT_SHA256)), None)
    called = False

    def lineage(_evidence: Path) -> Any:
        nonlocal called
        called = True
        raise AssertionError

    monkeypatch.setattr(validator, "verify_lineage", lineage)
    with pytest.raises(RuntimeError, match="unresolved fresh-final validation pins"):
        validator.audit(tmp_path)
    assert called is False


def projection_fixture() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, projection = [], []
    arms = (["native"] * 3 + ["dense"] * 3 + ["sparse"] * 3
            + ["split_native", "wrong_source", "wrong_native", "source_zero",
               "target_zero", "no_context"])
    for base in range(64):
        for bucket in validator.LENGTHS:
            case_id = f"case-{base:02d}-{bucket}"
            projection.append({
                "case_id": case_id, "bucket": bucket,
                "base_id_sha256": f"{base:064x}",
                "original_identity_sha256": f"{base + 100:064x}",
                "wrong_identity_sha256": f"{base + 200:064x}",
            })
            rows.extend({"case": case_id, "bucket": bucket, "arm": arm,
                         "gold": "a", "counterfactual_gold": "b"} for arm in arms)
    proof = {
        "case_projection": projection,
        "case_projection_sha256": validator.hash_json(projection),
        "case_count": 256, "unique_case_ids": 256, "unique_base_ids": 64,
        "unique_factual_identities": 128,
        "length_counts": {str(length): 64 for length in validator.LENGTHS},
        "each_base_occurs_once_per_length": True,
        "original_and_wrong_identity_stable_across_lengths": True,
        "all_final_identities_owned_by_test_split": True,
        "train_dev_warmup_identity_overlap": 0, "historical_exclusion_overlap": 0,
        "teacher_forcing_answer_eos_pairs_checked": 512,
    }
    return rows, proof


def test_safe_projection_reconstructs_64_shared_bases() -> None:
    rows, proof = projection_fixture()
    cases = validator.projected_cases(rows, proof)
    assert len(cases) == 256
    changed = json.loads(json.dumps(proof))
    changed["case_projection"][3]["original_identity_sha256"] = "f" * 64
    changed["case_projection_sha256"] = validator.hash_json(changed["case_projection"])
    with pytest.raises(RuntimeError, match="(cardinality|shared-base geometry) differs"):
        validator.projected_cases(rows, changed)


def lineage_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    evidence = tmp_path / "evidence"
    output = evidence / validator.OUTPUT_NAME
    rows = output / "final/rows.jsonl"
    rows.parent.mkdir(parents=True)
    rows.write_text("{}\n")
    write(output / "final/summary.json", {})
    write(output / "final/warmup-8k.json", {})
    write(output / "provenance.json", {
        "selected_checkpoint_sha256": validator.CHECKPOINT_SHA256,
        "verified_training": {
            "config_sha256": validator.CONFIG_SHA256,
            "train_done_sha256": validator.TRAIN_DONE_SHA256,
            "checkpoint_sha256": {"step-00512.pt": validator.CHECKPOINT_SHA256},
        },
    })
    artifacts = {name: validator.digest(path) for name, path in {
        "rows": rows, "summary": output / "final/summary.json",
        "warmup": output / "final/warmup-8k.json",
        "provenance": output / "provenance.json",
    }.items()}
    artifacts["final_data"] = "f" * 64
    write(output / "final/DONE.json", {
        "schema_version": "scale72-expanded-facts-fresh-final/v1", "status": "complete",
        "evaluation_completed": True, "checkpoint_sha256": validator.CHECKPOINT_SHA256,
        "raw_rows": 3840, "cases": 256, "artifact_sha256": artifacts,
    })
    write(evidence / f"{validator.OUTPUT_NAME}-final-supervisor.json",
          {"status": "complete", "retry_allowed": False})
    write(evidence / f"{validator.OUTPUT_NAME}-final-exit.json",
          {"exit_code": 0, "done_sha256": validator.digest(output / "final/DONE.json")})
    final_pins = {
        name: validator.digest(evidence / name) for name in validator.FINAL_ARTIFACT_SHA256}
    audit_source = evidence / "completed-expanded-facts-fresh-final-audit-src-v1"
    audit_script = audit_source / "run_completed_expanded_facts_fresh_final_audit_v1.py"
    audit_script.parent.mkdir(parents=True)
    audit_script.write_text("auditor")
    write(audit_source / "deployment-manifest.json", {
        "version": audit_source.name,
        "files": {audit_script.name: validator.digest(audit_script)},
    })
    reservation = output / "audits-v1/final-cpu-audit-RESERVED.json"
    write(reservation, {"status": "reserved"})
    audit_source_binding = {
        "source_version": audit_source.name,
        "source_manifest_sha256": validator.digest(audit_source / "deployment-manifest.json"),
        "auditor_sha256": validator.digest(audit_script),
    }
    proof = {
        "schema_version": "scale72-expanded-facts-fresh-final-cpu-audit/v1",
        "validation_passed": True, "cpu_only": True, "cuda_initialized": False,
        "campaign": validator.OUTPUT_NAME, "checkpoint_sha256": validator.CHECKPOINT_SHA256,
        "config_sha256": validator.CONFIG_SHA256, "train_done_sha256": validator.TRAIN_DONE_SHA256,
        "private_final_cases_exported": False, "private_token_arrays_exported": False,
        "native_split_no_context_initial_trace_verified": True,
        "raw_geometry_audit": {"arm_specific_cache_geometry_verified": True},
        "supervision_eos_id": 151643,
        "generated_terminal_eos_limitation": (
            "generated_ids omits the terminal EOS ID; the audit verifies the terminated flag "
            "and exact forward/cache trace geometry but cannot recover the omitted terminal ID"),
        "terminal_sha256": final_pins,
        "admission_proof_sha256": validator.ADMISSION_PROOF_SHA256,
        "source": audit_source_binding,
        "reservation_sha256": validator.digest(reservation),
        "final_data_sha256": "f" * 64,
        "decode_audit": {
            "rows": 3840, "cases": 256, "rows_per_case": 15,
            "rows_sha256": validator.digest(rows), "cases_sha256": "f" * 64,
            "all_answers_redecoded_exactly": True, "all_correctness_recomputed": True,
            "no_terminal_eos_ids_retained": True, "termination_trace_geometry_valid": True,
        },
    }
    proof_path = output / "audits-v1/final-cpu-audit.json"
    write(proof_path, proof)
    write(output / "audits-v1/DONE.json", {
        "status": "complete", "exit_code": 0, "proof_sha256": validator.digest(proof_path),
        "reservation_sha256": validator.digest(reservation), **audit_source_binding})
    manifest = evidence / "expanded-facts-fresh-final-src-v1/deployment-manifest.json"
    manifest.parent.mkdir(parents=True)
    shutil.copyfile(validator.HERE / "deployment-manifest-expanded-facts-fresh-final-v1.json",
                    manifest)
    monkeypatch.setattr(validator, "FINAL_ARTIFACT_SHA256", final_pins)
    monkeypatch.setattr(validator, "CPU_AUDIT_SHA256", {
        name: validator.digest(evidence / name) for name in validator.CPU_AUDIT_SHA256})
    return evidence


def test_lineage_refuses_any_retrieved_private_final_cases(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    evidence = lineage_fixture(tmp_path, monkeypatch)
    assert not (evidence / "expanded-facts-fresh-final-src-v1/evaluate_expanded_facts_fresh_final_v1.py").exists()
    assert not (evidence / "expanded-facts-fresh-final-src-v1/supervise_expanded_facts_fresh_final_v1.py").exists()
    validator.verify_lineage(evidence)
    write(evidence / validator.OUTPUT_NAME / "data/final.json", [{"private": True}])
    with pytest.raises(RuntimeError, match="private cases"):
        validator.verify_lineage(evidence)


def test_manifest_only_retrieval_binds_reviewed_local_sources(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    evidence = lineage_fixture(tmp_path, monkeypatch)
    local = tmp_path / "reviewed-local"
    local.mkdir()
    for name in ("evaluate_expanded_facts_fresh_final_v1.py",
                 "supervise_expanded_facts_fresh_final_v1.py"):
        shutil.copyfile(validator.HERE / name, local / name)
    (local / "evaluate_expanded_facts_fresh_final_v1.py").write_text("mutated local source\n")
    monkeypatch.setattr(validator, "HERE", local)
    with pytest.raises(RuntimeError, match="evidence differs from frozen pins"):
        validator.verify_lineage(evidence)


def test_transferred_final_manifest_mutation_is_rejected(
        monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    evidence = lineage_fixture(tmp_path, monkeypatch)
    write(evidence / "expanded-facts-fresh-final-src-v1/deployment-manifest.json",
          {"version": "expanded-facts-fresh-final-src-v1", "files": {}})
    with pytest.raises(RuntimeError, match="evidence differs from frozen pins"):
        validator.verify_lineage(evidence)


def test_raw_gate_mutation_is_rejected(monkeypatch: pytest.MonkeyPatch,
                                       tmp_path: Path) -> None:
    rows, proof = projection_fixture()
    gates = {f"gate_{index}": True for index in range(76)}
    gates.update({"sparse_8k_paired_savings_positive": True,
                  "dense_sparse_generated_token_eos_exact": True,
                  "all_timing_logits_finite": True})
    done = {"quality_gates": {**gates, "gate_0": False},
            "failed_quality_gates": ["gate_0"], "quality_passed": False}
    monkeypatch.setattr(validator, "require_pins", lambda: None)
    monkeypatch.setattr(validator, "verify_lineage", lambda evidence: ({"done": done}, proof))
    monkeypatch.setattr(validator, "jsonl", lambda path: rows)
    monkeypatch.setattr(validator, "read", lambda path: {"gates": {
        "dense_sparse_generated_token_eos_exact": True,
        "all_timing_logits_finite": True}})
    monkeypatch.setattr(validator, "digest", lambda path: "d" * 64)
    contract = SimpleNamespace(CHECKPOINT=None, check_rows=lambda *args, **kwargs: {})
    legacy = SimpleNamespace(
        contract=contract, _metrics=lambda *args, **kwargs: {},
        _require_summary=lambda *args, **kwargs: None,
        _acceptance_gates=lambda *args, **kwargs: gates,
    )
    monkeypatch.setattr(validator, "reviewed_contract", lambda: SimpleNamespace(legacy=legacy))
    with pytest.raises(RuntimeError, match="quality gates differ"):
        validator.audit(tmp_path)
