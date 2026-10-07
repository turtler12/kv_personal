from __future__ import annotations

import fcntl
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from test_run_completed_expanded_facts_audits_v1 import (
    audit,
    decode,
    legacy_fixtures,
    write,
    HERE,
    prepared_fixture,
    rebind,
)


def selection_fixture(root: Path) -> dict[str, Any]:
    development, checkpoints = root / "development", root / "checkpoints"
    development.mkdir()
    checkpoints.mkdir()
    candidates, hashes, products = [], {}, {}
    for step in decode.STEPS:
        checkpoint = checkpoints / f"step-{step:05d}.pt"
        checkpoint.write_bytes(f"synthetic-checkpoint-{step}".encode())
        hashes[checkpoint.name] = decode.digest(checkpoint)
        candidates.append(
            {
                "step": step,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": hashes[checkpoint.name],
            }
        )
        rows = [
            {
                "case": f"case-{index}",
                "arm": "mapped",
                "generated_ids": [1],
                "generated_tokens": [1],
                "terminated": True,
                "target_forward_lengths": [10, 1],
                "first_result_cache_tokens": 10,
                "final_cache_tokens": 11,
                "answer": "blue",
                "gold": "blue",
                "counterfactual_gold": "red",
                "correct": True,
                "counterfactual_correct": False,
            }
            for index in range(512)
        ]
        stem = f"selection-step-{step:05d}"
        rows_path, summary_path = (
            development / f"{stem}.jsonl",
            development / f"{stem}.summary.json",
        )
        rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        write(summary_path, {"rows": 512})
        products[str(step)] = {
            "rows": decode.digest(rows_path),
            "summary": decode.digest(summary_path),
        }
    return {
        "development": development,
        "checkpoint_dir": checkpoints,
        "selection": {"candidates": candidates},
        "terminal_ids": {99},
        "checkpoint_sha256": hashes,
        "terminal_products": products,
    }


def test_all_2560_selection_rows_use_expanded_five_checkpoint_cadence(tmp_path):
    inputs = selection_fixture(tmp_path)
    result = decode.audit_selection_products(legacy_fixtures.FakeTokenizer(), **inputs)
    assert result["checkpoints"] == 5 and result["total_rows"] == 2560
    assert set(result["terminal_selection_products_sha256"]) == {
        "0",
        "128",
        "256",
        "384",
        "512",
    }
    assert len(result["artifact_sha256"]) == 10


@pytest.mark.parametrize(
    "mutation",
    [
        "cadence",
        "terminal_product",
        "answer",
        "forward",
        "checkpoint",
        "row_count",
        "eos",
    ],
)
def test_selection_provenance_decode_and_geometry_refuse_mutations(tmp_path, mutation):
    inputs = selection_fixture(tmp_path)
    if mutation == "cadence":
        inputs["selection"]["candidates"][1]["step"] = 32
    elif mutation == "terminal_product":
        inputs["terminal_products"]["128"]["summary"] = "0" * 64
    elif mutation == "checkpoint":
        (inputs["checkpoint_dir"] / "step-00128.pt").write_bytes(b"changed")
    else:
        path = inputs["development"] / "selection-step-00128.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if mutation == "answer":
            rows[0]["answer"] = "red"
        elif mutation == "forward":
            rows[0]["target_forward_lengths"] = [10]
        elif mutation == "row_count":
            rows.pop()
        else:
            rows[0]["generated_ids"] = rows[0]["generated_tokens"] = [99]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        inputs["terminal_products"]["128"]["rows"] = decode.digest(path)
    with pytest.raises(ValueError):
        decode.audit_selection_products(legacy_fixtures.FakeTokenizer(), **inputs)


def test_all_paired_rows_still_require_exact_decode_and_eos_trace(tmp_path):
    rows, cases = legacy_fixtures.rows_fixture(tmp_path)
    proof = decode.audit_rows(
        legacy_fixtures.FakeTokenizer(),
        rows_path=rows,
        cases_path=cases,
        expected_stage="development",
        checkpoint_sha256="a" * 64,
        terminal_ids={99},
    )
    assert proof["rows"] == 3840 and proof["cases"] == 256


def lock_runtime(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "ROOT", root)
    monkeypatch.setattr(audit.sys, "executable", str(root / "runtime-v2/bin/python"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(audit, "require_evaluation_pin", lambda: None)
    original_digest = audit.digest
    monkeypatch.setattr(
        audit,
        "digest",
        lambda path: audit.MACHINE_SHA256
        if path == Path("/etc/machine-id")
        else original_digest(path),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)),
    )


def test_one_inherited_descriptor_is_held_across_both_audit_entrypoints(
    tmp_path, monkeypatch
):
    lock_runtime(tmp_path, monkeypatch)
    folder = tmp_path / audit.EVALUATION / "audits-v1"
    admission = {"evaluation": folder.parent, "development_receipt_sha256": "a" * 64}
    binding = {
        "source_version": audit.AUDIT_SOURCE,
        "source_manifest_sha256": "b" * 64,
        "audit_source_sha256": {},
    }
    monkeypatch.setattr(audit, "terminal_evaluation", lambda root: admission)
    monkeypatch.setattr(audit, "verify_audit_source", lambda root: binding)
    monkeypatch.setattr(decode, "_audit_helper", lambda root: audit)
    write(tmp_path / audit.TRAIN / "config.json", {"target": "/synthetic-local-model"})
    calls = []

    def tokenizer(path, **kwargs):
        assert path == "/synthetic-local-model" and kwargs == {"local_files_only": True}
        audit.require_cpu_admission(tmp_path)
        calls.append("tokenizer")
        return object()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer)),
    )

    def completed(root, admitted, source, reservation):
        assert admitted == admission and source == binding and reservation.exists()
        audit.require_cpu_admission(root)
        calls.append("completed")
        write(folder / "completed-cpu-audits.json", {"fixture": True})

    def decoded(root, tokenizer):
        audit.require_cpu_admission(root)
        calls.append("decoded")
        return {"fixture": True}

    monkeypatch.setattr(audit, "run_completed_audits", completed)
    monkeypatch.setattr(decode, "audit_completed", decoded)
    with (tmp_path / "h100-campaign.lock").open("a+") as inherited:
        fcntl.flock(inherited.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setenv("EXPANDED_FACTS_LOCK_FD", str(inherited.fileno()))
        audit.main(["--root", str(tmp_path)])
        decode.main(["--root", str(tmp_path)])
        assert os.environ["EXPANDED_FACTS_LOCK_FD"] == str(inherited.fileno())
        assert (
            audit.require_cpu_admission(tmp_path) == os.fstat(inherited.fileno()).st_ino
        )
        with pytest.raises(ValueError, match="already attempted"):
            audit.main(["--root", str(tmp_path)])
        with pytest.raises(FileExistsError, match="already attempted"):
            decode.main(["--root", str(tmp_path)])
    assert calls == ["completed", "tokenizer", "decoded"]
    proof = audit.read(folder / "generated-token-decode-audit.json")
    assert proof["attempt_reservation_sha256"] == audit.digest(
        folder / "generated-token-decode-audit-RESERVED.json"
    )


@pytest.mark.parametrize(
    "mutation", ["unheld", "wrong_inode", "cuda", "initialized", "machine", "runtime"]
)
def test_cpu_admission_checks_actual_host_runtime_and_held_inode(
    tmp_path, monkeypatch, mutation
):
    lock_runtime(tmp_path, monkeypatch)
    with (tmp_path / "h100-campaign.lock").open("a+") as lock:
        if mutation != "unheld":
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        monkeypatch.setenv("EXPANDED_FACTS_LOCK_FD", str(lock.fileno()))
        if mutation == "wrong_inode":
            (tmp_path / "h100-campaign.lock").unlink()
            (tmp_path / "h100-campaign.lock").touch()
        elif mutation == "cuda":
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
        elif mutation == "initialized":
            monkeypatch.setitem(
                sys.modules,
                "torch",
                SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: True)),
            )
        elif mutation == "machine":
            monkeypatch.setattr(audit, "MACHINE_SHA256", "1" * 64)
            monkeypatch.setattr(audit, "digest", lambda path: "2" * 64)
        elif mutation == "runtime":
            monkeypatch.setattr(audit.sys, "executable", "/wrong/python")
        with pytest.raises(ValueError):
            audit.require_cpu_admission(tmp_path)


def test_failures_are_exclusive_and_do_not_export_private_error_text(
    tmp_path, monkeypatch
):
    lock_runtime(tmp_path, monkeypatch)
    folder = tmp_path / audit.EVALUATION / "audits-v1"
    monkeypatch.setattr(
        audit,
        "terminal_evaluation",
        lambda root: {
            "evaluation": folder.parent,
            "development_receipt_sha256": "a" * 64,
        },
    )
    monkeypatch.setattr(audit, "verify_audit_source", lambda root: {})

    def fail(*args):
        raise ValueError("private-example-secret")

    monkeypatch.setattr(audit, "run_completed_audits", fail)
    with pytest.raises(ValueError, match="private-example-secret"):
        audit.main(["--root", str(tmp_path)])
    failure = audit.read(folder / "completed-cpu-audits-FAILED.json")
    assert (
        failure["error_type"] == "ValueError"
        and failure["error_sha256"]
        == hashlib.sha256(b"private-example-secret").hexdigest()
    )
    assert "private-example-secret" not in json.dumps(failure)
    with pytest.raises(ValueError, match="already attempted"):
        audit.main(["--root", str(tmp_path)])


def test_decode_source_manifest_and_no_bytecode_scope(tmp_path, monkeypatch):
    directory = tmp_path / decode.AUDIT_SOURCE
    directory.mkdir()
    for filename in decode.AUDIT_FILES:
        (directory / filename).write_bytes((HERE / filename).read_bytes())
    manifest = {
        "version": decode.AUDIT_SOURCE,
        "files": {
            filename: decode.digest(directory / filename)
            for filename in decode.AUDIT_FILES
        },
    }
    write(directory / "deployment-manifest.json", manifest)
    monkeypatch.setattr(
        decode,
        "__file__",
        str(directory / "run_completed_expanded_facts_decode_audit_v1.py"),
    )
    module = decode._audit_helper(tmp_path)
    assert module.unresolved_pins() == [] and not (directory / "__pycache__").exists()
    (directory / "unlisted.py").write_text("pass\n")
    with pytest.raises(ValueError, match="source differs"):
        decode._audit_helper(tmp_path)


@pytest.mark.parametrize(
    "status,exit_code",
    [
        ("development_rejected", 2),
        ("development_complete_independent_audit_pending", 0),
    ],
)
def test_actual_terminal_schema_accepts_both_scientific_outcomes(
    tmp_path, monkeypatch, status, exit_code
):
    monkeypatch.setattr(audit, "require_evaluation_pin", lambda: None)
    monkeypatch.setattr(audit, "verify_completed_pins", lambda root: None)
    monkeypatch.setattr(audit, "EVALUATION_MANIFEST_SHA256", "e" * 64)
    write(tmp_path / audit.EVALUATION / "development/DONE.json", {"fixture": True})
    completed = {
        "stage": "development",
        "exit_code": exit_code,
        "done_sha256": audit.digest(
            tmp_path / audit.EVALUATION / "development/DONE.json"
        ),
    }
    write(tmp_path / f"{audit.EVALUATION}-development-exit.json", completed)
    write(
        tmp_path / f"{audit.EVALUATION}-development-supervisor.json",
        {
            "status": status,
            "phase": "development",
            "campaign": audit.EVALUATION,
            "source_version": "expanded-facts-evaluation-src-v1",
            "evaluation_source_manifest_sha256": "e" * 64,
            "completed": [completed],
        },
    )
    assert audit.terminal_evaluation(tmp_path)["final_completed"] is False
    write(tmp_path / f"{audit.EVALUATION}-final-FAILED.json", {"failure": True})
    with pytest.raises(ValueError, match="final artifacts"):
        audit.terminal_evaluation(tmp_path)


def complete_fixture(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict[str, Any], Path]:
    config = prepared_fixture(root, monkeypatch)
    config.update(source="/synthetic-source", target="/synthetic-target")
    write(root / audit.TRAIN / "config.json", config)
    rebind(root)
    evaluation = root / audit.EVALUATION
    evaluation.mkdir()
    inputs = selection_fixture(evaluation)
    development = inputs["development"]
    checkpoints = root / audit.TRAIN / "train/checkpoints"
    inputs["checkpoint_dir"].rename(checkpoints)
    for candidate in inputs["selection"]["candidates"]:
        candidate["checkpoint"] = str(checkpoints / Path(candidate["checkpoint"]).name)
    selection = {
        **inputs["selection"]["candidates"][2],
        "candidates": inputs["selection"]["candidates"],
    }
    write(development / "selection.json", selection)
    write(development / "REJECTED.json", {"selection": selection})
    rows_path, cases_path = legacy_fixtures.rows_fixture(development)
    rows = decode.jsonl(rows_path)
    for row in rows:
        row["checkpoint_sha256"] = selection["checkpoint_sha256"]
    rows_path.unlink()
    (development / "paired-rows.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    cases_path.rename(development / "paired-cases.json")
    write(development / "DONE.json", {"fixture": True})
    write(evaluation / "provenance.json", {"fixture": True})
    write(
        root / audit.TRAIN / "train/DONE.json",
        {"checkpoint_sha256": inputs["checkpoint_sha256"]},
    )
    write(root / f"{audit.TRAIN}-supervisor.json", {"fixture": True})
    config = audit.read(root / audit.TRAIN / "config.json")
    preparation = audit.read(root / audit.TRAIN / "prepare/independent-audit.json")
    verified = {
        "train_done_sha256": audit.digest(root / audit.TRAIN / "train/DONE.json")
    }
    current = {
        "evaluation_source_manifest_sha256": "a" * 64,
        "training_source_manifest_sha256": audit.TRAINING_MANIFEST_SHA256,
        "production_source_manifest_sha256": audit.PRODUCTION_MANIFEST_SHA256,
        "evaluator_sha256": "b" * 64,
        "returned_provenance": verified,
        "training_preparation": preparation,
        "completed_training": verified,
    }
    receipt = {
        key: current[key]
        for key in (
            "evaluation_source_manifest_sha256",
            "training_source_manifest_sha256",
            "production_source_manifest_sha256",
            "evaluator_sha256",
        )
    }
    receipt.update(
        verified_training=verified,
        development_rejection={
            "selection_products_sha256": inputs["terminal_products"]
        },
    )
    admission = {
        "evaluation": evaluation,
        "status": "development_rejected",
        "development_receipt": receipt,
        "development_receipt_sha256": "c" * 64,
        "development_exit_sha256": "d" * 64,
        "final_completed": False,
        "final_receipt_sha256": None,
    }
    binding = {
        "source_version": audit.AUDIT_SOURCE,
        "source_manifest_sha256": "e" * 64,
        "audit_source_sha256": {name: "f" * 64 for name in audit.AUDIT_FILES},
    }
    monkeypatch.setattr(audit, "terminal_evaluation", lambda root: admission)
    monkeypatch.setattr(audit, "verify_audit_source", lambda root: binding)
    monkeypatch.setattr(audit, "verify_training_with_evaluator", lambda root: current)
    monkeypatch.setattr(
        audit,
        "tokenizer_audit",
        lambda root, admission, source, target: {
            "schema_version": "scale72-expanded-facts-development-tokenizer-audit/v1",
            "validation_passed": True,
            "paired_rows_sha256": audit.digest(development / "paired-rows.jsonl"),
            "cases_sha256": audit.digest(development / "paired-cases.json"),
            "inherited_token_geometry_policy": {},
        },
    )
    monkeypatch.setattr(decode, "_audit_helper", lambda root: audit)
    monkeypatch.setattr(
        decode,
        "model_bindings",
        lambda root, config: (Path("/synthetic-target"), {}, {99}),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(
                from_pretrained=lambda *args, **kwargs: legacy_fixtures.FakeTokenizer()
            )
        ),
    )
    reservation = evaluation / "audits-v1/completed-cpu-audits-RESERVED.json"
    write(reservation, {"fixture": True})
    audit.run_completed_audits(root, admission, binding, reservation)
    return audit.verify_expanded_preparation(root, config), evaluation / "audits-v1"


def test_both_phases_emit_identical_expanded_proof_and_all_prepared_artifacts(
    tmp_path, monkeypatch
):
    preparation, folder = complete_fixture(tmp_path, monkeypatch)
    decoded = decode.audit_completed(tmp_path, legacy_fixtures.FakeTokenizer())
    for name in (
        "development-tokenizer-audit.json",
        "checkpoint-hash-validation.json",
        "completed-cpu-audits.json",
    ):
        proof = audit.read(folder / name)
        assert proof["expanded_training_preparation_validation"] == preparation
        assert proof["source_version"] == audit.AUDIT_SOURCE
    assert decoded["expanded_training_preparation_validation"] == preparation
    assert decoded["selection_products"]["total_rows"] == 2560
    assert decoded["stages"]["development"]["rows"] == 3840
    assert decoded["final_data_bytes_read"] is False
    for key in (
        *audit.ARTIFACTS,
        "registry_sha256",
        "registry_done_sha256",
        "prepare_done_sha256",
        "preparation_audit_sha256",
    ):
        assert (
            decoded["artifact_sha256"][key.removesuffix("_sha256")] == preparation[key]
        )


@pytest.mark.parametrize(
    "mutation", ["failure", "source", "preparation", "checkpoint", "integer_boolean"]
)
def test_decode_rejects_changed_first_phase_proof(tmp_path, monkeypatch, mutation):
    _, folder = complete_fixture(tmp_path, monkeypatch)
    if mutation == "failure":
        write(folder / "completed-cpu-audits-FAILED.json", {"failed": True})
    else:
        path = folder / (
            "checkpoint-hash-validation.json"
            if mutation == "checkpoint"
            else "completed-cpu-audits.json"
        )
        proof = audit.read(path)
        if mutation == "source":
            proof["source_manifest_sha256"] = "0" * 64
        elif mutation == "preparation":
            proof["expanded_training_preparation_validation"]["schedule_rows"] = 128
        elif mutation == "integer_boolean":
            proof["expanded_training_preparation_validation"]["validation_passed"] = 1
        else:
            proof["checkpoint_payloads_transferred"] = True
        write(path, proof)
    with pytest.raises(ValueError):
        decode.audit_completed(tmp_path, legacy_fixtures.FakeTokenizer())
