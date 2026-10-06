from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
operate = ModuleType("operate_capture")
operate.ROOT = HERE / "capture-v1"  # type: ignore[attr-defined]
operate.REMOTE = Path("/remote/coverage/capture-v1")  # type: ignore[attr-defined]
operate.transport = lambda: None  # type: ignore[attr-defined]
sys.modules["operate_capture"] = operate
SPEC = importlib.util.spec_from_file_location(
    "coverage_capture_collect", HERE / "collect_capture_cohort_contract_v3.py"
)
assert SPEC is not None and SPEC.loader is not None
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def _patch(monkeypatch: pytest.MonkeyPatch, name: str, value: Any) -> None:
    monkeypatch.setattr(subject, name, value)
    if hasattr(subject.BASE, name):
        monkeypatch.setattr(subject.BASE, name, value)


def file_binding(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def test_actual_accepted_cohort_uses_corrected_deployed_field_contract() -> None:
    data = json.loads(subject.COHORT_DATA.read_text())
    accepted = json.loads(subject.COHORT_ACCEPTANCE.read_text())
    assert subject.cohort_contract_matches(data, accepted)
    subject.validate_frozen_donor_contract(data)
    old_contract = {
        **accepted,
        "unique_cases": accepted["validation_case_count"],
        "unique_articles": accepted["validation_article_count"],
        "order_sha256": data["validation_order_sha256"],
        "source_raw_bytes": accepted["projected_source_capture_raw_bytes"],
        "source_serialized_maximum": accepted["source_serialized_bytes_maximum"],
    }
    for key in (
        "validation_case_count",
        "validation_article_count",
        "projected_source_capture_raw_bytes",
        "source_serialized_bytes_maximum",
    ):
        old_contract.pop(key)
    assert not subject.cohort_contract_matches(data, old_contract)
    assert "fresh.get('validation_case_count')" in subject.REMOTE_CHECK
    assert "fresh.get('validation_article_count')" in subject.REMOTE_CHECK
    assert "fresh.get('unique_cases')" not in subject.REMOTE_CHECK
    assert "fresh.get('order_sha256')" not in subject.REMOTE_CHECK
    assert "fresh.get('wrong_source_donors_verified')" not in subject.REMOTE_CHECK
    assert "wrong_source_donors_verified" not in accepted

    hostile = json.loads(json.dumps(data))
    first = hostile["validation_ids"][0]
    hostile["wrong_source_ids"][first] = first
    with pytest.raises(RuntimeError, match="donor contract"):
        subject.validate_frozen_donor_contract(hostile)


def _run_exact_fresh_gate(
    remote: str, accepted: dict[str, Any], data: dict[str, Any]
) -> None:
    tree = ast.parse(remote)
    gate = next(
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and any(
            isinstance(item, ast.Constant)
            and item.value == "fresh DEV acceptance changed"
            for item in ast.walk(node)
        )
    )
    namespace = {
        "fresh": accepted,
        "data": data,
        "config": {"fresh_dev_cases": accepted["data"]},
        "same_content": subject.BASE.same_content_binding,
    }
    exec(
        compile(ast.Module(body=[gate], type_ignores=[]), "<fresh-gate>", "exec"),
        namespace,
    )


def test_actual_receipt_and_data_execute_exact_derived_deployed_gate() -> None:
    data = json.loads(subject.COHORT_DATA.read_text())
    accepted = json.loads(subject.COHORT_ACCEPTANCE.read_text())
    _run_exact_fresh_gate(subject.REMOTE_CHECK, accepted, data)
    with pytest.raises(RuntimeError, match="fresh DEV acceptance changed"):
        _run_exact_fresh_gate(subject.BASE.REMOTE_CHECK, accepted, data)

    v2_path = HERE / "collect_capture_cohort_contract_v2.py"
    v2_spec = importlib.util.spec_from_file_location("frozen_v2_for_gate", v2_path)
    assert v2_spec is not None and v2_spec.loader is not None
    v2 = importlib.util.module_from_spec(v2_spec)
    v2_spec.loader.exec_module(v2)
    with pytest.raises(RuntimeError, match="fresh DEV acceptance changed"):
        _run_exact_fresh_gate(v2.REMOTE_CHECK, accepted, data)


def test_independent_review_binds_exact_wrapper_derivation_and_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert subject.__file__ is not None
    wrapper = Path(subject.__file__).resolve()
    raw_by_path = {
        path: path.read_bytes()
        for path in (
            wrapper,
            subject.ORIGINAL,
            subject.ORIGINAL_TEST,
            subject.CONFIG,
            subject.COHORT_ACCEPTANCE,
            subject.COHORT_DATA,
            subject.ORIGINAL_ERROR,
            subject.PRIOR_WRAPPER,
            subject.PRIOR_TEST,
            subject.PRIOR_REVIEW,
            subject.PRIOR_CLAIM,
            subject.PRIOR_ERROR,
            subject.PREHASH_DIAGNOSTIC,
        )
    }
    review = {
        "schema": "qwen-granite-cache-supervision-source-capture-cohort-contract-v3-independent-review/v1",
        "verdict": "APPROVE_SOURCE_CAPTURE_COHORT_CONTRACT_V3_COLLECTOR",
        "approved": True,
        "reviewed_by": "synthetic-independent-review",
        "wrapper": subject._binding(wrapper, raw_by_path[wrapper]),
        "derived_remote": {
            "bytes": len(subject.DERIVED_REMOTE_RAW),
            "sha256": hashlib.sha256(subject.DERIVED_REMOTE_RAW).hexdigest(),
        },
        "original_collector": subject._binding(
            subject.ORIGINAL, raw_by_path[subject.ORIGINAL]
        ),
        "original_test": subject._binding(
            subject.ORIGINAL_TEST, raw_by_path[subject.ORIGINAL_TEST]
        ),
        "config": subject._binding(subject.CONFIG, raw_by_path[subject.CONFIG]),
        "cohort_acceptance": subject._binding(
            subject.COHORT_ACCEPTANCE, raw_by_path[subject.COHORT_ACCEPTANCE]
        ),
        "cohort_data": subject._binding(
            subject.COHORT_DATA, raw_by_path[subject.COHORT_DATA]
        ),
        "original_error": subject._binding(
            subject.ORIGINAL_ERROR, raw_by_path[subject.ORIGINAL_ERROR]
        ),
        "prior_wrapper": subject._binding(
            subject.PRIOR_WRAPPER, raw_by_path[subject.PRIOR_WRAPPER]
        ),
        "prior_test": subject._binding(
            subject.PRIOR_TEST, raw_by_path[subject.PRIOR_TEST]
        ),
        "prior_review": subject._binding(
            subject.PRIOR_REVIEW, raw_by_path[subject.PRIOR_REVIEW]
        ),
        "prior_claim": subject._binding(
            subject.PRIOR_CLAIM, raw_by_path[subject.PRIOR_CLAIM]
        ),
        "prior_error": subject._binding(
            subject.PRIOR_ERROR, raw_by_path[subject.PRIOR_ERROR]
        ),
        "prehash_diagnostic": subject._binding(
            subject.PREHASH_DIAGNOSTIC, raw_by_path[subject.PREHASH_DIAGNOSTIC]
        ),
        **subject.FLAGS,
    }
    review_path = tmp_path / "review.json"
    review_path.write_text(json.dumps(review, sort_keys=True) + "\n")
    monkeypatch.setattr(subject, "REVIEW", review_path)
    identities, config_raw, wrapper_sha, review_raw = subject._reviewed_inputs()
    assert identities[review_path][2] == len(review_raw)
    assert hashlib.sha256(config_raw).hexdigest() == review["config"]["sha256"]
    assert wrapper_sha == review["wrapper"]["sha256"]
    hostile = dict(review)
    hostile["derived_remote"] = dict(review["derived_remote"], sha256="0" * 64)
    review_path.write_text(json.dumps(hostile, sort_keys=True) + "\n")
    with pytest.raises(RuntimeError, match="independent cohort-contract review"):
        subject._reviewed_inputs()


def combined_manifest() -> tuple[dict[str, Any], list[str]]:
    ids = [f"case-{index:04d}" for index in range(64)]
    records = [
        {
            "case_id": case_id,
            "order_index": index,
            "provenance": "cache_supervision_fresh_dev_source_capture",
            "content_hash_computed_once_at_finalization": True,
        }
        for index, case_id in enumerate(ids)
    ]
    return (
        {
            "schema": "qwen-granite-cache-supervision-source-combined-manifest/v1",
            "records": records,
            "case_ids_sha256": subject.canonical(ids),
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "new_bytes": 1,
            "historical_files_rehashed": 0,
            "new_file_hashes_computed_once": 64,
            "source_model": {"alias": "qwen3"},
            "content_dtype": "float32",
            "source_only": True,
            "dev_continuation_or_target_forward_performed": False,
            "recipient_forward_performed": False,
            **subject.FLAGS,
        },
        ids,
    )


def test_all_new_manifest_has_no_historical_branch() -> None:
    combined, ids = combined_manifest()
    new = subject.validate_combined_manifest(combined, ids)
    assert len(new) == 64
    assert [row["case_id"] for row in new] == ids

    combined["records"][0]["provenance"] = "accepted_fit_reuse"
    with pytest.raises(ValueError, match="provenance"):
        subject.validate_combined_manifest(combined, ids)
    combined, ids = combined_manifest()
    combined["reused_cases"] = 1
    with pytest.raises(ValueError, match="manifest"):
        subject.validate_combined_manifest(combined, ids)


def test_upload_manifest_uses_code_v1_contract(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    remote = tmp_path / "capture-v1"
    code = remote / "code-v1"
    files = {
        name: {
            "path": str(code / name),
            "bytes": index + 1,
            "sha256": f"{index + 1:064x}",
        }
        for index, name in enumerate(sorted(subject.EXPECTED_INSTALLED))
    }
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(code),
        "contains_tensors": False,
        "files": files,
    }
    raw = (json.dumps(manifest, sort_keys=True) + "\n").encode()
    _patch(monkeypatch, "REMOTE", remote)
    installed = subject.validate_upload_manifest(raw)
    assert set(installed) == subject.EXPECTED_INSTALLED
    assert all(
        record["path"] == str(code / name) for name, record in manifest["files"].items()
    )

    legacy = dict(manifest)
    legacy["remote_directory"] = str(remote)
    with pytest.raises(ValueError, match="upload manifest contract changed"):
        subject.validate_upload_manifest(
            (json.dumps(legacy, sort_keys=True) + "\n").encode()
        )


def test_hashes_only_new_files_once_and_in_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    paths = []
    for index in range(6):
        path = tmp_path / f"{index:04d}.pt"
        path.write_bytes(bytes([index]) * (index + 1))
        paths.append(path)
    records = [{"file": file_binding(path)} for path in paths]
    original = subject.sha256
    calls: dict[Path, int] = {}

    def counted(path: Path) -> str:
        calls[path] = calls.get(path, 0) + 1
        return original(path)

    _patch(monkeypatch, "sha256", counted)
    observed = subject.hash_new_files(records)
    assert [row["path"] for row in observed] == [str(path) for path in paths]
    assert calls == {path: 1 for path in paths}
    with pytest.raises(ValueError, match="worker bound"):
        subject.hash_new_files(records, maximum_workers=5)


def test_source_trace_closes_flat_and_batched_digest_domains() -> None:
    consumed = [7, 8, 9]
    proof = {
        "consumed_input_ids": consumed,
        "input_ids_sha256": subject.canonical([consumed]),
    }
    trace = {"input_ids_sha256": subject.canonical([consumed])}
    subject.validate_source_trace_hashes(trace, proof, subject.canonical(consumed))
    with pytest.raises(ValueError, match="digest"):
        subject.validate_source_trace_hashes(
            trace,
            {**proof, "input_ids_sha256": subject.canonical(consumed)},
            subject.canonical(consumed),
        )
    with pytest.raises(ValueError, match="digest"):
        subject.validate_source_trace_hashes(trace, proof, "f" * 64)


def test_remote_checker_is_metadata_first_and_all_fresh() -> None:
    source = subject.REMOTE_CHECK
    compile(source, "<coverage-capture-remote-check>", "exec")
    assert "signal.alarm(900)" in source
    assert source.index("prehash-metadata-validated") < source.index(
        "executor=ThreadPoolExecutor(max_workers=4)"
    )
    assert "'new_tensor_files_rehashed':64" in source
    assert "'feasibility_evidence_bound':True" in source
    assert "training_endpoint" not in source
    assert "endpoint_path" not in source
    assert "new-tensor-hash-progress" in source
    assert "accepted_fit_reuse" not in source
    assert "fit_physical" not in source
    assert "cache_supervision_fresh_dev_source_capture" in source
    assert "fresh DEV bucket/quartile balance changed" in source
    assert "range(1,65)" in source
    assert "canonical([proof['consumed_input_ids']])" in source
    assert (
        "canonical(proof['consumed_input_ids'])!=expected_render['prefix_ids']['sha256']"
        in source
    )


def test_embedded_checker_binds_proposal_cohort_and_feasibility() -> None:
    source = subject.REMOTE_CHECK
    assert "qwen-granite-cache-supervision-proposal-independent-review/v1" in source
    assert "APPROVE_PROSPECTIVE_CACHE_SUPERVISION_PROPOSAL_ONLY" in source
    assert "qwen-granite-cache-supervision-cohort-independent-acceptance/v1" in source
    assert "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT" in source
    assert (
        "qwen-granite-cache-supervision-feasibility-independent-acceptance/v1" in source
    )
    assert "ACCEPT_VALID_CACHE_SUPERVISION_FEASIBILITY" in source
    assert (
        "PASS_CACHE_SUPERVISION_FEASIBILITY_OBJECTIVE_CONTRACT_V2_PHYSICAL_CLOSURE"
        in source
    )
    assert "d076b5458ab3405bc9a359aa62257442dcce85c325df8bf6887a64328a081c28" in source


def test_embedded_feasibility_validator_rejects_detached_evidence() -> None:
    tree = ast.parse(subject.REMOTE_CHECK)
    wanted = {"same_content", "validate_feasibility_evidence_remote"}
    nodes: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in nodes if isinstance(node, ast.FunctionDef)} == wanted
    namespace: dict[str, Any] = {}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "<feasibility>", "exec"),
        namespace,
    )
    config_binding = {
        "path": "/config",
        "bytes": 1,
        "sha256": "d076b5458ab3405bc9a359aa62257442dcce85c325df8bf6887a64328a081c28",
    }
    result_binding = {"path": "/result", "bytes": 2, "sha256": "a" * 64}
    physical_binding = {"path": "/physical", "bytes": 3, "sha256": "b" * 64}
    config = {
        "feasibility_config": config_binding,
        "feasibility_result": result_binding,
        "feasibility_physical_closure": physical_binding,
    }
    accepted = {
        "schema": "qwen-granite-cache-supervision-feasibility-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_CACHE_SUPERVISION_FEASIBILITY",
        "approved": True,
        "config_sha256": config_binding["sha256"],
        "config": config_binding,
        "result": result_binding,
        "physical_closure": physical_binding,
        "probes": 2,
        "forward_backward_passes": 4,
        "optimizer_steps": 2,
        "strict_zero_cleanups": 2,
    }
    result = {
        "schema": "qwen-granite-cache-supervision-feasibility-result/v1",
        "config_sha256": config_binding["sha256"],
        "probes": 2,
        "forward_backward_passes": 4,
        "optimizer_steps": 2,
        "endpoints_written": 0,
        "tensor_values_written": 0,
        "strict_zero_cleanups": 2,
    }
    physical = {
        "schema": "qwen-granite-cache-supervision-feasibility-objective-contract-v2-physical-closure/v1",
        "verdict": "PASS_CACHE_SUPERVISION_FEASIBILITY_OBJECTIVE_CONTRACT_V2_PHYSICAL_CLOSURE",
        "config_sha256": config_binding["sha256"],
        "result": result_binding,
        "prehash_metadata_validated": True,
        "probe_source_files_statted": 2,
        "checkpoint_files_statted": 2,
        "delegated_predecessor_validation_passed": True,
        "historical_tensor_files_rehashed": 0,
        "tensor_values_loaded": 0,
        "strict_zero_cleanup": True,
        "task_pids_absent": [101, 102],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "contains_tensors": False,
    }
    validate = namespace["validate_feasibility_evidence_remote"]
    validate(accepted, result, physical, config)
    for target, key, value in (
        (result, "config_sha256", "f" * 64),
        (physical, "result", {"path": "/other", "bytes": 2, "sha256": "c" * 64}),
        (result, "endpoints_written", 1),
        (result, "tensor_values_written", 1),
    ):
        previous = target[key]
        target[key] = value
        with pytest.raises(RuntimeError, match="feasibility acceptance"):
            validate(accepted, result, physical, config)
        target[key] = previous


def test_actual_nf_v2_acceptance_matches_embedded_contract() -> None:
    root = HERE.parent / "feasibility-objective-contract-v2"
    config_path = root / "protocol-gh200-v1.json"
    result_path = (
        root / "retrieved-feasibility-objective-contract-v2/run-v1/result.json"
    )
    physical_path = root / "feasibility-objective-contract-v2-physical-closure-v1.json"
    acceptance_path = root / "feasibility-independent-acceptance-v1.json"
    assert hashlib.sha256((HERE / "capture_phase.py").read_bytes()).hexdigest() == (
        "cac0f798620b2c279924cec121a6942739e04ecace53d44168f44df0a5dbaa36"
    )
    config = {
        "feasibility_config": file_binding(config_path),
        "feasibility_result": file_binding(result_path),
        "feasibility_physical_closure": file_binding(physical_path),
    }
    tree = ast.parse(subject.REMOTE_CHECK)
    nodes: list[ast.stmt] = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"same_content", "validate_feasibility_evidence_remote"}
    ]
    namespace: dict[str, Any] = {}
    exec(
        compile(ast.Module(body=nodes, type_ignores=[]), "<actual-nf>", "exec"),
        namespace,
    )
    namespace["validate_feasibility_evidence_remote"](
        json.loads(acceptance_path.read_text()),
        json.loads(result_path.read_text()),
        json.loads(physical_path.read_text()),
        config,
    )


def test_cuda_contract_is_exact() -> None:
    subject.validate_cuda_contract(subject.CUDA_CONTRACT)
    for key, value in (
        ("minimum_free_bytes", (50 << 30) - 1),
        ("minimum_host_available_bytes", (64 << 30) - 1),
        ("external_owner_baseline", [{"pid": 1, "used_bytes": 1}]),
        ("device", "cuda:1"),
    ):
        with pytest.raises(ValueError, match="CUDA contract"):
            subject.validate_cuda_contract({**subject.CUDA_CONTRACT, key: value})


def configure_root(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    _patch(monkeypatch, "ROOT", root)
    _patch(monkeypatch, "RAW_RESPONSE", root / "collector-response-v1.json")
    _patch(monkeypatch, "CLAIM", root / "collector-once.claim")
    _patch(monkeypatch, "DESTINATION", root / "retrieved-capture-v1")
    _patch(monkeypatch, "PHYSICAL", root / "capture-physical-closure-v1.json")
    _patch(monkeypatch, "ERROR", root / "collector-error-v1.json")
    _patch(monkeypatch, "LOCAL_ERROR", root / "collector-local-error-v1.json")
    monkeypatch.setattr(
        subject,
        "_reviewed_inputs",
        lambda: (
            {},
            (root / "upload-v1/protocol-gh200-v1.json").read_bytes(),
            "b" * 64,
            b"reviewed",
        ),
    )


def installed_inventory() -> dict[str, str]:
    return {
        name: hashlib.sha256(name.encode()).hexdigest()
        for name in subject.EXPECTED_INSTALLED
    }


def create_local_stage(root: Path) -> dict[str, str]:
    stage = root / "upload-v1"
    stage.mkdir()
    remote = subject.REMOTE / "code-v1"
    case_rows = [
        {
            "id": f"case-{index:02d}",
            "study_split": "candidate_validation",
            "article_sha256": f"{index:064x}",
            "render_checks": {
                "qwen3": {
                    "prefix_tokens": 1,
                    "prefix_ids": {"sha256": subject.canonical([index])},
                }
            },
        }
        for index in range(64)
    ]
    cases = {
        "schema": "qwen-granite-cache-supervision-cases/v1",
        "validation_cases": case_rows,
        "validation_ids": [row["id"] for row in case_rows],
        "validation_order_sha256": "0ba37cce17c4f5a03649ec98d314f234b4af6f6b077d622a2c4da457fb6448e2",
        "source_prefix_tokens_total": 25735,
    }
    payloads = {
        name: (HERE / "collect_capture_cohort_contract_v3.py").read_bytes()
        if name == "collect_capture_cohort_contract_v3.py"
        else (name + "\n").encode()
        for name in subject.EXPECTED_INSTALLED
        if name != "protocol-gh200-v1.json"
    }

    def remote_binding(name: str) -> dict[str, Any]:
        raw = payloads[name]
        return {
            "path": str(remote / name),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    payloads["fresh-dev-cases-v1.json"] = (json.dumps(cases) + "\n").encode()
    feasibility_config = remote_binding("feasibility-config.json")
    result = {
        "schema": "qwen-granite-cache-supervision-feasibility-result/v1",
        "config_sha256": feasibility_config["sha256"],
        "probes": 2,
        "forward_backward_passes": 4,
        "optimizer_steps": 2,
        "endpoints_written": 0,
        "tensor_values_written": 0,
        "strict_zero_cleanups": 2,
    }
    payloads["feasibility-result.json"] = (json.dumps(result) + "\n").encode()
    physical = {
        "schema": "qwen-granite-cache-supervision-feasibility-objective-contract-v2-physical-closure/v1",
        "verdict": "PASS_CACHE_SUPERVISION_FEASIBILITY_OBJECTIVE_CONTRACT_V2_PHYSICAL_CLOSURE",
        "config_sha256": feasibility_config["sha256"],
        "result": remote_binding("feasibility-result.json"),
    }
    payloads["feasibility-physical-closure-v1.json"] = (
        json.dumps(physical) + "\n"
    ).encode()
    acceptance = {
        "schema": "qwen-granite-cache-supervision-feasibility-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_CACHE_SUPERVISION_FEASIBILITY",
        "approved": True,
        "config_sha256": feasibility_config["sha256"],
        "config": feasibility_config,
        "result": remote_binding("feasibility-result.json"),
        "physical_closure": remote_binding("feasibility-physical-closure-v1.json"),
    }
    payloads["feasibility-independent-acceptance-v1.json"] = (
        json.dumps(acceptance) + "\n"
    ).encode()
    data_binding = remote_binding("fresh-dev-cases-v1.json")
    cohort_acceptance = {
        "schema": "qwen-granite-cache-supervision-cohort-independent-acceptance/v1",
        "verdict": "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT",
        "approved": True,
        "validation_case_count": 64,
        "validation_article_count": 64,
        "data": data_binding,
        **subject.FLAGS,
    }
    payloads["fresh-dev-independent-acceptance-v1.json"] = (
        json.dumps(cohort_acceptance) + "\n"
    ).encode()
    config = {
        "schema": "qwen-granite-cache-supervision-source-capture-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": {},
        "code": {
            "driver": remote_binding("capture_phase.py"),
            "launcher": remote_binding("launch_capture.py"),
        },
        "manifest": {"path": "/accepted/manifest.json", "bytes": 1, "sha256": "a" * 64},
        "proposal": remote_binding("PROPOSAL.md"),
        "proposal_review": remote_binding("proposal-independent-review-v1.json"),
        "feasibility_config": feasibility_config,
        "fresh_dev_cases": data_binding,
        "fresh_dev_acceptance": remote_binding(
            "fresh-dev-independent-acceptance-v1.json"
        ),
        "feasibility_acceptance": remote_binding(
            "feasibility-independent-acceptance-v1.json"
        ),
        "feasibility_result": remote_binding("feasibility-result.json"),
        "feasibility_physical_closure": remote_binding(
            "feasibility-physical-closure-v1.json"
        ),
        "model": {
            "alias": "qwen3",
            "identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
            "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "capture": {
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": 25735,
            "total_raw_bytes": 7589560320,
            "new_source_tokens": 25735,
            "new_raw_bytes": 7589560320,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 64,
            "new_bytes_maximum": 64 << 30,
            "serialized_bytes_maximum": 8482734081,
            "disk_reserve_bytes": 30 << 30,
        },
        "cuda": subject.CUDA_CONTRACT,
        "lock": {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        },
        "output_root": str(subject.ATTEMPT),
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "flags": subject.FLAGS,
    }
    payloads["protocol-gh200-v1.json"] = (json.dumps(config) + "\n").encode()
    installed: dict[str, str] = {}
    for name in subject.EXPECTED_INSTALLED:
        raw = payloads[name]
        (stage / name).write_bytes(raw)
        installed[name] = hashlib.sha256(raw).hexdigest()
    manifest = {
        "schema": "selected-layer-upload/v1",
        "remote_directory": str(subject.REMOTE / "code-v1"),
        "contains_tensors": False,
        "files": {
            name: {
                "path": str(subject.REMOTE / "code-v1" / name),
                "bytes": (stage / name).stat().st_size,
                "sha256": digest,
            }
            for name, digest in installed.items()
        },
    }
    (root / "upload-manifest-v1.json").write_text(json.dumps(manifest))
    return installed


def wire_payload(installed: dict[str, str]) -> bytes:
    config_sha = installed["protocol-gh200-v1.json"]
    rows: dict[str, bytes] = {name: b"{}\n" for name in subject.EXPECTED_METADATA}
    tensor_bindings = [
        {
            "path": str(subject.RUN / f"source/new/{index:04d}.pt"),
            "bytes": 1,
            "sha256": "a" * 64,
        }
        for index in range(64)
    ]
    combined_records = [
        {
            "case_id": f"case-{index:02d}",
            "order_index": index,
            "study_split": "candidate_validation",
            "article_sha256": f"{index:064x}",
            "provenance": "cache_supervision_fresh_dev_source_capture",
            "file": binding,
            "shape": [36, 1, 2048],
            "dtype": "torch.float32",
            "source_model_identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
            "source_artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
            "prefix_ids_sha256": subject.canonical([index]),
            "render_check": {
                "prefix_tokens": 1,
                "prefix_ids": {"sha256": subject.canonical([index])},
            },
            "source_only_trace": [
                {
                    "model_id": "qwen3",
                    "purpose": "source-prefix-capture",
                    "process_id": 10,
                    "input_tokens": 1,
                    "input_ids_sha256": subject.canonical([[index]]),
                    "cache_present": False,
                    "cache_seq_length": 0,
                    "prefix_tokens_forwarded": 1,
                    "generated_native_prefix": True,
                    "used_native_prefix": True,
                    "model_artifacts_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
                }
            ],
            "prefill_proof": {
                "consumed_input_ids": [index],
                "input_ids_sha256": subject.canonical([[index]]),
                "input_tokens": 1,
                "resulting_cache_tokens": 1,
            },
        }
        for index, binding in enumerate(tensor_bindings)
    ]
    rows["run-v1/source/combined-manifest.json"] = (
        json.dumps(
            {
                "records": combined_records,
                "new_bytes": 64,
                "historical_files_rehashed": 0,
                "new_file_hashes_computed_once": 64,
                "source_only": True,
                **subject.FLAGS,
            }
        )
        + "\n"
    ).encode()
    rows["run-v1/source/new-captures.jsonl"] = "".join(
        json.dumps(record, sort_keys=True) + "\n" for record in combined_records
    ).encode()
    rows["run-v1/tensor-inventory.json"] = (
        json.dumps(
            {
                "records": [
                    {"case_id": record["case_id"], "file": record["file"]}
                    for record in combined_records
                ],
                "files": 64,
                "bytes": 64,
            }
        )
        + "\n"
    ).encode()
    lifecycle = {
        "dispatch.json": {
            "schema": "qwen-granite-cache-supervision-source-capture-dispatch/v1",
            "monitor_pid": 11,
            "unix": 1.0,
            "config_sha256": config_sha,
            "output": str(subject.RUN),
            **subject.FLAGS,
        },
        "monitor-launch.json": {
            "schema": "qwen-granite-cache-supervision-source-capture-monitor-launch/v1",
            "monitor_pid": 11,
            "unix": 1.0,
            "config_sha256": config_sha,
            "output": str(subject.RUN),
            "arguments": [
                "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
                str(subject.REMOTE / "code-v1/launch_capture.py"),
                "--config",
                str(subject.REMOTE / "code-v1/protocol-gh200-v1.json"),
                "--config-sha256",
                config_sha,
                "--monitor",
            ],
            **subject.FLAGS,
        },
        "launch.json": {
            "pid": 10,
            "monitor_pid": 11,
            "started_unix": 2.0,
            "timeout_seconds": 900,
            "config_sha256": config_sha,
            "cublas_workspace_config": ":4096:8",
            **subject.FLAGS,
        },
        "run-v1/RUN.json": {
            "pid": 10,
            "started_unix": 3.0,
            "config_sha256": config_sha,
            **subject.FLAGS,
        },
        "run-v1/result.json": {
            "schema": "qwen-granite-cache-supervision-source-capture-result/v1",
            "config_sha256": config_sha,
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "new_bytes": 64,
            "source_only": True,
            "training_performed": False,
            "target_model_loaded": False,
            "strict_zero": True,
            **subject.FLAGS,
        },
    }
    rows.update(
        {name: (json.dumps(value) + "\n").encode() for name, value in lifecycle.items()}
    )
    result_binding = {
        "path": str(subject.RUN / "result.json"),
        "bytes": len(rows["run-v1/result.json"]),
        "sha256": hashlib.sha256(rows["run-v1/result.json"]).hexdigest(),
    }
    work = {
        "pid": 10,
        "completed_unix": 4.0,
        "config_sha256": config_sha,
        "result": result_binding,
        **subject.FLAGS,
    }
    end = {
        "pid": 10,
        "monitor_pid": 11,
        "started_unix": 2.0,
        "timeout_seconds": 900,
        "finished_unix": 5.0,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        "returncode": 0,
        "timed_out": False,
        "signals_received": [],
        "signals_sent": [],
        "child_reaped": True,
        **subject.FLAGS,
    }
    rows["run-v1/WORK-COMPLETE.json"] = (json.dumps(work) + "\n").encode()
    rows["exit.json"] = (json.dumps(end) + "\n").encode()
    rows["run-v1/runtime-controls.json"] = (
        json.dumps(
            {
                "schema": "qwen-granite-cache-supervision-source-runtime-controls/v1",
                "seed": 2026100222,
                "cuda_seeded": True,
                "cublas_workspace_config": ":4096:8",
                "cuda_visible_devices": subject.CUDA_CONTRACT["gpu_uuid"],
                "deterministic_algorithms": True,
                "matmul_allow_tf32": False,
                "cudnn_allow_tf32": False,
                "allocator_limit_bytes": 44 << 30,
                "device_total_memory": 80 << 30,
                **subject.FLAGS,
            }
        )
        + "\n"
    ).encode()
    gpu = {
        "uuid": subject.CUDA_CONTRACT["gpu_uuid"],
        "free_bytes": 60 << 30,
        "total_bytes": 82 << 30,
    }
    rows["run-v1/admission.json"] = (
        json.dumps(
            {
                "schema": "qwen-granite-cache-supervision-source-capture-admission/v1",
                "gpu": gpu,
                "host_memory": {
                    "available_bytes": 80 << 30,
                    "process_rss_bytes": 1 << 30,
                },
                "processes": [],
                "own_bytes": 0,
                "free_disk_bytes": 100 << 30,
                "unix": 3.1,
            }
        )
        + "\n"
    ).encode()
    rows["run-v1/storage-admission.json"] = (
        json.dumps(
            {
                "schema": "qwen-granite-cache-supervision-source-capture-storage-admission/v1",
                "new_bytes_maximum": 1 << 30,
                "reserve_bytes": 30 << 30,
                "free_bytes": 100 << 30,
                "passed": True,
                **subject.FLAGS,
            }
        )
        + "\n"
    ).encode()
    resources = []
    stages = [
        "source-model-loaded",
        *[f"source-{index}-before-write" for index in range(1, 65)],
        "source-captures-frozen",
    ]
    for index, stage in enumerate(stages):
        resources.append(
            {
                "stage": stage,
                "gpu": gpu,
                "host_memory": {
                    "available_bytes": 80 << 30,
                    "process_rss_bytes": 1 << 30,
                },
                "processes": [{"pid": 10, "used_bytes": 1 << 30}],
                "own_bytes": 1 << 30,
                "free_disk_bytes": 90 << 30,
                "unix": 3.2 + index / 100,
                "allocated_bytes": 1,
                "reserved_bytes": 2,
                "peak_allocated_bytes": 2,
                "peak_reserved_bytes": 3,
            }
        )
    rows["run-v1/resources.jsonl"] = "".join(
        json.dumps(row) + "\n" for row in resources
    ).encode()
    rows["run-v1/source/timings.json"] = (
        json.dumps(
            {
                "schema": "qwen-granite-cache-supervision-source-capture-timings/v1",
                "model_load_seconds": 1.0,
                "parameter_manifest_before_seconds": 0.0,
                "capture_seconds": 1.0,
                "parameter_manifest_after_seconds": 0.0,
                "total_seconds": 2.0,
                **subject.FLAGS,
            }
        )
        + "\n"
    ).encode()
    rows["run-v1/source/SOURCE-CAPTURES-FROZEN.json"] = (
        json.dumps(
            {
                "schema": "qwen-granite-cache-supervision-source-captures-frozen/v1",
                "manifest": {
                    "path": str(subject.RUN / "source/combined-manifest.json"),
                    "bytes": len(rows["run-v1/source/combined-manifest.json"]),
                    "sha256": hashlib.sha256(
                        rows["run-v1/source/combined-manifest.json"]
                    ).hexdigest(),
                },
                "new_manifest": {
                    "path": str(subject.RUN / "source/new-captures.jsonl"),
                    "bytes": len(rows["run-v1/source/new-captures.jsonl"]),
                    "sha256": hashlib.sha256(
                        rows["run-v1/source/new-captures.jsonl"]
                    ).hexdigest(),
                },
                "new_files": 64,
                "new_bytes": 64,
                "source_only": True,
                "target_model_loaded": False,
                "training_performed": False,
                "dev_continuation_or_target_forward_performed": False,
                "recipient_forward_performed": False,
                **subject.FLAGS,
            }
        )
        + "\n"
    ).encode()
    rows["run-v1/source-cleanup.json"] = (
        b'{"allocated_bytes":0,"reserved_bytes":0,"strict_zero":true}\n'
    )
    parameter = {
        "tensor_count": 1,
        "finite": True,
        "tensors": [
            {
                "name": "weight",
                "shape": [1],
                "count": 1,
                "dtype": "torch.float32",
                "device": "cuda:0",
                "native_sha256": "a" * 64,
                "finite": True,
            }
        ],
    }
    parameter["manifest_sha256"] = subject.canonical(parameter)
    rows["run-v1/parameter-before.json"] = (
        json.dumps(parameter, sort_keys=True) + "\n"
    ).encode()
    rows["run-v1/parameter-after.json"] = rows["run-v1/parameter-before.json"]
    result_value = json.loads(rows["run-v1/result.json"])
    for key, name in {
        "admission": "run-v1/admission.json",
        "storage_admission": "run-v1/storage-admission.json",
        "runtime_controls": "run-v1/runtime-controls.json",
        "parameter_before": "run-v1/parameter-before.json",
        "parameter_after": "run-v1/parameter-after.json",
        "resources": "run-v1/resources.jsonl",
        "timings": "run-v1/source/timings.json",
        "new_captures": "run-v1/source/new-captures.jsonl",
        "combined_manifest": "run-v1/source/combined-manifest.json",
        "captures_frozen": "run-v1/source/SOURCE-CAPTURES-FROZEN.json",
        "tensor_inventory": "run-v1/tensor-inventory.json",
        "cleanup": "run-v1/source-cleanup.json",
    }.items():
        result_value[key] = {
            "path": str(subject.ATTEMPT / name),
            "bytes": len(rows[name]),
            "sha256": hashlib.sha256(rows[name]).hexdigest(),
        }
    rows["run-v1/result.json"] = (
        json.dumps(result_value, sort_keys=True) + "\n"
    ).encode()
    work_value = json.loads(rows["run-v1/WORK-COMPLETE.json"])
    work_value["result"] = {
        "path": str(subject.RUN / "result.json"),
        "bytes": len(rows["run-v1/result.json"]),
        "sha256": hashlib.sha256(rows["run-v1/result.json"]).hexdigest(),
    }
    rows["run-v1/WORK-COMPLETE.json"] = (
        json.dumps(work_value, sort_keys=True) + "\n"
    ).encode()

    def remote_binding(name: str) -> dict[str, Any]:
        return {
            "path": str(subject.ATTEMPT / name),
            "bytes": len(rows[name]),
            "sha256": hashlib.sha256(rows[name]).hexdigest(),
        }

    closure = {
        "schema": "qwen-granite-cache-supervision-source-capture-physical-closure/v1",
        "verdict": "PASS_CACHE_SUPERVISION_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "unix": 6.0,
        "config": {
            "path": str(subject.REMOTE / "code-v1" / "protocol-gh200-v1.json"),
            "bytes": 1,
            "sha256": config_sha,
        },
        "result": remote_binding("run-v1/result.json"),
        "work": remote_binding("run-v1/WORK-COMPLETE.json"),
        "exit": remote_binding("exit.json"),
        "installed": installed,
        "prehash_metadata_validated": True,
        "new_tensor_files_rehashed": 64,
        "new_tensor_bytes_rehashed": 64,
        "new_tensor_bindings": tensor_bindings,
        "feasibility_evidence_bound": True,
        "historical_files_rehashed": 0,
        "task_pids_absent": [10, 11],
        "original_lock_released": True,
        "external_owner_baseline": [],
        "strict_zero_cleanup": True,
        "contains_tensors": False,
        "files": {name: remote_binding(name) for name in rows},
        **subject.FLAGS,
    }
    return json.dumps(
        {
            "files": {
                name: base64.b64encode(value).decode() for name, value in rows.items()
            },
            "closure": closure,
        },
        sort_keys=True,
    ).encode()


def test_decode_publish_and_recovery_use_exact_raw_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = installed_inventory()
    raw = wire_payload(installed)
    receipt = subject.finish(raw, installed)
    assert receipt["contains_tensors"] is False
    assert set(receipt["files"]) == subject.EXPECTED_METADATA
    assert (subject.DESTINATION / "run.log").read_bytes() == b"{}\n"


def test_raw_response_survives_decode_failure_and_recover_never_calls_remote(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = create_local_stage(root)
    raw = wire_payload(installed)
    calls = 0

    def remote(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return SimpleNamespace(stdout=raw.decode())

    monkeypatch.setattr(
        subject.operate, "transport", lambda: SimpleNamespace(_remote_python=remote)
    )
    original = subject.finish
    monkeypatch.setattr(
        subject,
        "finish",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("decode")),
    )
    with pytest.raises(ValueError, match="decode"):
        subject.collect()
    assert subject.RAW_RESPONSE.read_bytes() == raw
    assert subject.LOCAL_ERROR.exists()
    assert calls == 1
    _patch(monkeypatch, "finish", original)
    assert subject.main(["--recover"]) == 0
    assert calls == 1


def test_fresh_claim_replacement_stops_before_remote(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    create_local_stage(root)
    remote_calls = 0

    def remote(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal remote_calls
        remote_calls += 1
        raise AssertionError("remote must not be called")

    original_persist = subject._persist

    def replace_after_persist(path: Path, raw: bytes) -> tuple[int, int, int, int]:
        identity = original_persist(path, raw)
        if path == subject.CLAIM:
            replacement = subject.CLAIM.with_suffix(".replacement")
            replacement.write_bytes(raw)
            os.replace(replacement, subject.CLAIM)
        return identity

    monkeypatch.setattr(subject, "_persist", replace_after_persist)
    monkeypatch.setattr(
        subject.operate, "transport", lambda: SimpleNamespace(_remote_python=remote)
    )
    with pytest.raises(RuntimeError, match="identity changed"):
        subject.collect()
    assert remote_calls == 0


def test_claim_replacement_after_remote_stops_before_publication(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = create_local_stage(root)
    raw = wire_payload(installed)
    monkeypatch.setattr(
        subject.operate,
        "transport",
        lambda: SimpleNamespace(
            _remote_python=lambda *_args, **_kwargs: SimpleNamespace(
                stdout=raw.decode()
            )
        ),
    )
    original_finish = subject.finish

    def replace_then_finish(*args: Any, **kwargs: Any) -> dict[str, Any]:
        replacement = subject.CLAIM.with_suffix(".replacement")
        replacement.write_bytes(subject.CLAIM.read_bytes())
        os.replace(replacement, subject.CLAIM)
        return original_finish(*args, **kwargs)

    _patch(monkeypatch, "finish", replace_then_finish)
    with pytest.raises(RuntimeError, match="identity changed"):
        subject.collect()
    assert subject.RAW_RESPONSE.read_bytes() == raw
    assert not subject.DESTINATION.exists()
    assert not subject.PHYSICAL.exists()


@pytest.mark.parametrize("kind", ["missing", "tampered", "symlink", "no-response"])
def test_recovery_requires_verified_claim(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = create_local_stage(root)
    subject.RAW_RESPONSE.write_bytes(wire_payload(installed))
    collector_sha = hashlib.sha256(
        (HERE / "collect_capture_cohort_contract_v3.py").read_bytes()
    ).hexdigest()
    claim = {
        "schema": "qwen-granite-cache-supervision-source-capture-collector-claim/v1",
        "pid": 123,
        "started_unix": 1.0,
        "collector_sha256": collector_sha,
        "config_sha256": installed["protocol-gh200-v1.json"],
        **subject.FLAGS,
    }
    if kind != "missing":
        raw = (json.dumps(claim, sort_keys=True) + "\n").encode()
        if kind == "tampered":
            value = dict(claim)
            value["config_sha256"] = "f" * 64
            raw = (json.dumps(value, sort_keys=True) + "\n").encode()
        target = root / "claim-target"
        if kind == "symlink":
            target.write_bytes(raw)
            subject.CLAIM.symlink_to(target)
        else:
            subject.CLAIM.write_bytes(raw)
    if kind == "no-response":
        subject.RAW_RESPONSE.unlink()
    monkeypatch.setattr(
        subject.operate,
        "transport",
        lambda: (_ for _ in ()).throw(AssertionError("recovery called transport")),
    )
    with pytest.raises((FileNotFoundError, OSError, ValueError, RuntimeError)):
        subject.main(["--recover"])
    assert not subject.DESTINATION.exists()
    assert not subject.PHYSICAL.exists()


def test_local_replay_rejects_resource_and_runtime_tamper() -> None:
    installed = installed_inventory()
    for name, mutate in (
        (
            "run-v1/runtime-controls.json",
            lambda row: row.__setitem__("allocator_limit_bytes", 1),
        ),
        (
            "run-v1/resources.jsonl",
            lambda rows: rows[0].__setitem__("allocated_bytes", -1),
        ),
    ):
        payload = json.loads(wire_payload(installed))
        decoded = base64.b64decode(payload["files"][name])
        if name.endswith(".jsonl"):
            value = [json.loads(line) for line in decoded.splitlines()]
            mutate(value)
            changed = "".join(json.dumps(row) + "\n" for row in value).encode()
        else:
            value = json.loads(decoded)
            mutate(value)
            changed = (json.dumps(value) + "\n").encode()
        payload["files"][name] = base64.b64encode(changed).decode()
        payload["closure"]["files"][name] = {
            "path": str(subject.ATTEMPT / name),
            "bytes": len(changed),
            "sha256": hashlib.sha256(changed).hexdigest(),
        }
        with pytest.raises(ValueError, match="transported"):
            subject.decode_response(json.dumps(payload).encode(), installed)


@pytest.mark.parametrize(
    "kind",
    ["case", "closure-path", "host", "disk", "rss", "keys", "gpu-total", "process"],
)
def test_recovery_replays_trusted_cohort_and_closure_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = create_local_stage(root)
    payload = json.loads(wire_payload(installed))
    if kind == "case":
        name = "run-v1/source/combined-manifest.json"
        value = json.loads(base64.b64decode(payload["files"][name]))
        value["records"][0]["article_sha256"] = "f" * 64
        changed = (json.dumps(value) + "\n").encode()
        payload["files"][name] = base64.b64encode(changed).decode()
        payload["closure"]["files"][name] = {
            "path": str(subject.ATTEMPT / name),
            "bytes": len(changed),
            "sha256": hashlib.sha256(changed).hexdigest(),
        }
        journal = "run-v1/source/new-captures.jsonl"
        rows = value["records"]
        changed_journal = "".join(json.dumps(row) + "\n" for row in rows).encode()
        payload["files"][journal] = base64.b64encode(changed_journal).decode()
        payload["closure"]["files"][journal] = {
            "path": str(subject.ATTEMPT / journal),
            "bytes": len(changed_journal),
            "sha256": hashlib.sha256(changed_journal).hexdigest(),
        }
        frozen_name = "run-v1/source/SOURCE-CAPTURES-FROZEN.json"
        frozen = json.loads(base64.b64decode(payload["files"][frozen_name]))
        frozen["manifest"] = payload["closure"]["files"][name]
        frozen["new_manifest"] = payload["closure"]["files"][journal]
        changed_frozen = (json.dumps(frozen) + "\n").encode()
        payload["files"][frozen_name] = base64.b64encode(changed_frozen).decode()
        payload["closure"]["files"][frozen_name] = {
            "path": str(subject.ATTEMPT / frozen_name),
            "bytes": len(changed_frozen),
            "sha256": hashlib.sha256(changed_frozen).hexdigest(),
        }
        result_name = "run-v1/result.json"
        result = json.loads(base64.b64decode(payload["files"][result_name]))
        result["combined_manifest"] = payload["closure"]["files"][name]
        result["new_captures"] = payload["closure"]["files"][journal]
        result["captures_frozen"] = payload["closure"]["files"][frozen_name]
        changed_result = (json.dumps(result) + "\n").encode()
        payload["files"][result_name] = base64.b64encode(changed_result).decode()
        result_binding = {
            "path": str(subject.ATTEMPT / result_name),
            "bytes": len(changed_result),
            "sha256": hashlib.sha256(changed_result).hexdigest(),
        }
        payload["closure"]["files"][result_name] = result_binding
        payload["closure"]["result"] = result_binding
        work_name = "run-v1/WORK-COMPLETE.json"
        work = json.loads(base64.b64decode(payload["files"][work_name]))
        work["result"] = result_binding
        changed_work = (json.dumps(work) + "\n").encode()
        payload["files"][work_name] = base64.b64encode(changed_work).decode()
        work_binding = {
            "path": str(subject.ATTEMPT / work_name),
            "bytes": len(changed_work),
            "sha256": hashlib.sha256(changed_work).hexdigest(),
        }
        payload["closure"]["files"][work_name] = work_binding
        payload["closure"]["work"] = work_binding
    elif kind == "closure-path":
        payload["closure"]["files"]["run.log"]["path"] = "/forged/location/run.log"
    else:
        name = "run-v1/resources.jsonl"
        rows = [
            json.loads(line)
            for line in base64.b64decode(payload["files"][name]).splitlines()
        ]
        row = rows[0]
        if kind == "host":
            row["host_memory"]["available_bytes"] = 0
        elif kind == "disk":
            row["free_disk_bytes"] = 0
        elif kind == "rss":
            row["host_memory"]["process_rss_bytes"] = 65 << 30
        elif kind == "keys":
            row["unreviewed"] = True
        elif kind == "gpu-total":
            row["gpu"]["total_bytes"] += 1
        else:
            row["processes"][0]["used_bytes"] += 1

        def put(key: str, raw: bytes) -> dict[str, Any]:
            payload["files"][key] = base64.b64encode(raw).decode()
            bound = {
                "path": str(subject.ATTEMPT / key),
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            payload["closure"]["files"][key] = bound
            return bound

        resource_binding = put(
            name, "".join(json.dumps(value) + "\n" for value in rows).encode()
        )
        result_name = "run-v1/result.json"
        result = json.loads(base64.b64decode(payload["files"][result_name]))
        result["resources"] = resource_binding
        result_binding = put(result_name, (json.dumps(result) + "\n").encode())
        payload["closure"]["result"] = result_binding
        work_name = "run-v1/WORK-COMPLETE.json"
        work = json.loads(base64.b64decode(payload["files"][work_name]))
        work["result"] = result_binding
        payload["closure"]["work"] = put(work_name, (json.dumps(work) + "\n").encode())
    subject.RAW_RESPONSE.write_text(json.dumps(payload))
    subject.CLAIM.write_bytes(
        subject._claim_raw("b" * 64, installed["protocol-gh200-v1.json"], b"reviewed")
    )
    monkeypatch.setattr(
        subject.operate,
        "transport",
        lambda: (_ for _ in ()).throw(AssertionError("recovery called transport")),
    )
    with pytest.raises(ValueError):
        subject.main(["--recover"])
    assert not subject.DESTINATION.exists()
    assert not subject.PHYSICAL.exists()


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("pid", "physical"),
        ("result", "execution"),
        ("inventory", "physical"),
        ("tensor", "execution"),
        ("config", "execution"),
        ("config_path", "execution"),
    ],
)
def test_decoder_rejects_hostile_closure(kind: str, message: str) -> None:
    installed = installed_inventory()
    value = json.loads(wire_payload(installed))
    if kind == "pid":
        value["closure"]["task_pids_absent"] = [-1, 11]
    elif kind == "inventory":
        value["files"].pop("run.log")
    elif kind == "tensor":
        value["closure"]["new_tensor_bindings"][0]["sha256"] = "b" * 64
    elif kind == "config":
        value["closure"]["config"]["sha256"] = "b" * 64
    elif kind == "config_path":
        value["closure"]["config"]["path"] = str(
            subject.REMOTE / "protocol-gh200-v1.json"
        )
    else:
        name = "run-v1/result.json"
        result = json.loads(base64.b64decode(value["files"][name]))
        result["total_cases"] = 63
        raw = (json.dumps(result) + "\n").encode()
        value["files"][name] = base64.b64encode(raw).decode()
        record = value["closure"]["files"][name]
        record["bytes"] = len(raw)
        record["sha256"] = hashlib.sha256(raw).hexdigest()
        value["closure"]["result"] = dict(record)
    with pytest.raises(ValueError, match=message):
        subject.decode_response(json.dumps(value).encode(), installed)


def test_remote_checker_enforces_lifecycle_resources_and_stable_reads() -> None:
    source = subject.REMOTE_CHECK
    for needle in (
        "launch['pid']<=0",
        "launch['pid']==launch['monitor_pid']",
        "dispatch['unix']>launch['started_unix']",
        "row['gpu']['total_bytes']!=admission['gpu']['total_bytes']",
        "row['allocated_bytes']>row['reserved_bytes']",
        "row['unix']<last_unix",
        "getattr(os,'O_NOFOLLOW',0)",
        "new source tensor changed during hash",
        "monitor['arguments']!=['/home/ubuntu/model-mesh-20260926/runtime/bin/python'",
    ):
        assert needle in source


def test_write_all_handles_partial_os_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "value"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    original = os.write

    def partial(fd: int, raw: Any) -> int:
        return original(fd, bytes(raw[:3]))

    monkeypatch.setattr(subject.os, "write", partial)
    try:
        subject.write_all(descriptor, b"0123456789")
    finally:
        os.close(descriptor)
    assert path.read_bytes() == b"0123456789"


def test_publish_completes_and_verifies_partial_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    original = os.write

    def partial(descriptor: int, raw: Any) -> int:
        return original(descriptor, bytes(raw[:3]))

    monkeypatch.setattr(subject.os, "write", partial)
    subject.publish({"run.log": b"0123456789"})
    assert (subject.DESTINATION / "run.log").read_bytes() == b"0123456789"


def test_publish_refuses_competing_destination_at_atomic_boundary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    original = subject._rename_noreplace

    def race(source: Path, destination: Path) -> None:
        destination.mkdir()
        original(source, destination)

    _patch(monkeypatch, "_rename_noreplace", race)
    with pytest.raises(OSError):
        subject.publish({"run.log": b"value"})
    assert subject.DESTINATION.is_dir()
    assert list(subject.DESTINATION.iterdir()) == []


def test_receipt_failure_rolls_back_only_owned_tree(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = installed_inventory()
    monkeypatch.setattr(
        subject.os,
        "link",
        lambda *_args: (_ for _ in ()).throw(OSError("receipt failure")),
    )
    with pytest.raises(OSError, match="receipt failure"):
        subject.finish(wire_payload(installed), installed)
    assert not subject.DESTINATION.exists()
    assert not subject.PHYSICAL.exists()


def test_physical_post_link_swap_preserves_competitor_and_rolls_back_owned_tree(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "capture-v1"
    root.mkdir()
    configure_root(monkeypatch, root)
    installed = installed_inventory()
    competitor = b'{"competitor":true}\n'

    def swap() -> None:
        replacement = root / "competitor.json"
        replacement.write_bytes(competitor)
        os.replace(replacement, subject.PHYSICAL)

    with pytest.raises(RuntimeError, match="physical closure changed"):
        subject.finish(
            wire_payload(installed),
            installed,
            after_physical_link=swap,
        )
    assert subject.PHYSICAL.read_bytes() == competitor
    assert not subject.DESTINATION.exists()


def test_actual_embedded_remote_checker_reaches_local_decoder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    study = tmp_path / "study"
    code = study / "code-v1"
    attempt = study / "attempt-v1"
    run = attempt / "run-v1"
    source_dir = run / "source"
    new_dir = source_dir / "new"
    _patch(monkeypatch, "REMOTE", study)
    _patch(monkeypatch, "ATTEMPT", attempt)
    _patch(monkeypatch, "RUN", run)
    code.mkdir(parents=True)
    new_dir.mkdir(parents=True)
    installed = installed_inventory()
    for name in subject.EXPECTED_INSTALLED:
        (code / name).write_text("# reviewed fixture\n")

    flags = dict(subject.FLAGS)
    ids = [f"case-{index:02d}" for index in range(64)]
    token_total = 64
    raw_total = token_total * 36 * 2048 * 4
    serialized_maximum = raw_total + (1 << 20)
    cases = []
    for index, case_id in enumerate(ids):
        prefix = [index]
        bucket = ("approximately-256", "approximately-512")[index // 32]
        quartile = ("q1", "q2", "q3", "q4")[(index % 32) // 8]
        cases.append(
            {
                "id": case_id,
                "article_sha256": hashlib.sha256(
                    f"article-{index}".encode()
                ).hexdigest(),
                "study_split": "candidate_validation",
                "prefix_bucket": bucket,
                "granite_prefix_quantile_stratum": quartile,
                "render_checks": {
                    "qwen3": {
                        "prefix_tokens": 1,
                        "prefix_ids": {
                            "count": 1,
                            "sha256": subject.canonical(prefix),
                        },
                    }
                },
            }
        )
    order_sha = subject.canonical(ids)
    data = {
        "schema": "qwen-granite-cache-supervision-cases/v1",
        "validation_ids": ids,
        "validation_cases": cases,
        "validation_order_sha256": order_sha,
        "source_prefix_tokens_total": token_total,
        "projected_source_capture_raw_bytes": raw_total,
        "storage_projection": {"source_serialized_bytes_maximum": serialized_maximum},
    }

    external = tmp_path / "inputs"
    external.mkdir()

    def dump(name: str, value: Any) -> dict[str, Any]:
        path = external / name
        raw = (
            value.encode()
            if isinstance(value, str)
            else (json.dumps(value, sort_keys=True) + "\n").encode()
        )
        path.write_bytes(raw)
        return file_binding(path)

    proposal = dump("PROPOSAL.md", "proposal\n")
    proposal_review = dump(
        "proposal-review.json",
        {
            "schema": "qwen-granite-cache-supervision-proposal-independent-review/v1",
            "verdict": "APPROVE_PROSPECTIVE_CACHE_SUPERVISION_PROPOSAL_ONLY",
            "approved": True,
            "proposal": proposal,
            **flags,
        },
    )
    data_binding = dump("cases.json", data)
    fresh = dump(
        "fresh.json",
        {
            "schema": "qwen-granite-cache-supervision-cohort-independent-acceptance/v1",
            "verdict": "ACCEPT_FROZEN_CACHE_SUPERVISION_COHORT",
            "approved": True,
            "validation_case_count": 64,
            "validation_article_count": 64,
            "source_prefix_tokens_total": token_total,
            "projected_source_capture_raw_bytes": raw_total,
            "source_serialized_bytes_maximum": serialized_maximum,
            "data": data_binding,
            **flags,
        },
    )
    feasibility_config = dump(
        "feasibility-config.json",
        {"schema": "qwen-granite-cache-supervision-feasibility-config/v1"},
    )
    feasibility_result_value = {
        "schema": "qwen-granite-cache-supervision-feasibility-result/v1",
        "config_sha256": feasibility_config["sha256"],
        "probes": 2,
        "forward_backward_passes": 4,
        "optimizer_steps": 2,
        "endpoints_written": 0,
        "tensor_values_written": 0,
        "strict_zero_cleanups": 2,
        **flags,
    }
    feasibility_result = dump("feasibility-result.json", feasibility_result_value)
    feasibility_physical_value = {
        "schema": "qwen-granite-cache-supervision-feasibility-objective-contract-v2-physical-closure/v1",
        "verdict": "PASS_CACHE_SUPERVISION_FEASIBILITY_OBJECTIVE_CONTRACT_V2_PHYSICAL_CLOSURE",
        "config_sha256": feasibility_config["sha256"],
        "result": feasibility_result,
        "prehash_metadata_validated": True,
        "probe_source_files_statted": 2,
        "checkpoint_files_statted": 2,
        "delegated_predecessor_validation_passed": True,
        "historical_tensor_files_rehashed": 0,
        "tensor_values_loaded": 0,
        "strict_zero_cleanup": True,
        "task_pids_absent": [700000001, 700000002],
        "original_lock_released": True,
        "external_owner_baseline_preserved": True,
        "contains_tensors": False,
        **flags,
    }
    feasibility_physical = dump("feasibility-physical.json", feasibility_physical_value)
    feasibility_acceptance = dump(
        "feasibility-acceptance.json",
        {
            "schema": "qwen-granite-cache-supervision-feasibility-independent-acceptance/v1",
            "verdict": "ACCEPT_VALID_CACHE_SUPERVISION_FEASIBILITY",
            "approved": True,
            "config_sha256": feasibility_config["sha256"],
            "config": feasibility_config,
            "result": feasibility_result,
            "physical_closure": feasibility_physical,
            "probes": 2,
            "forward_backward_passes": 4,
            "optimizer_steps": 2,
            "strict_zero_cleanups": 2,
            **flags,
        },
    )
    model_manifest = dump("model.json", {"schema": "model/v1"})
    helper_bindings = {
        name: dump(f"{name}.py", "VALUE = 1\n")
        for name in (
            "roster_runtime",
            "resource_guard",
            "mesh_architectures",
            "mesh_rendering",
            "continuation_scoring",
            "transfer_runtime",
        )
    }
    code_bindings = {
        "driver": file_binding(code / "capture_phase.py"),
        "launcher": file_binding(code / "launch_capture.py"),
    }
    config = {
        "schema": "qwen-granite-cache-supervision-source-capture-config/v1",
        "worker_id": "gh200",
        "seed": 2026100222,
        "helpers": helper_bindings,
        "code": code_bindings,
        "manifest": model_manifest,
        "proposal": proposal,
        "proposal_review": proposal_review,
        "feasibility_config": feasibility_config,
        "fresh_dev_cases": data_binding,
        "fresh_dev_acceptance": fresh,
        "feasibility_acceptance": feasibility_acceptance,
        "feasibility_result": feasibility_result,
        "feasibility_physical_closure": feasibility_physical,
        "model": {
            "alias": "qwen3",
            "identity": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
            "artifact_manifest_sha256": "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553",
            "load_dtype": "float16",
            "execution_dtype": "float32",
        },
        "capture": {
            "total_cases": 64,
            "training_cases": 0,
            "dev_cases": 64,
            "reused_cases": 0,
            "new_cases": 64,
            "content_dtype": "float32",
            "source_only": True,
            "scored_tokens": 64,
            "total_source_tokens": token_total,
            "total_raw_bytes": raw_total,
            "new_source_tokens": token_total,
            "new_raw_bytes": raw_total,
            "dev_prefix_preprocessing_allowed": True,
            "dev_continuation_or_target_forward_allowed": False,
            "recipient_forward_allowed": False,
        },
        "tensor_budget": {
            "new_files": 64,
            "new_bytes_maximum": 64 << 30,
            "serialized_bytes_maximum": serialized_maximum,
            "disk_reserve_bytes": 30 << 30,
        },
        "cuda": dict(subject.CUDA_CONTRACT),
        "lock": {
            "path": "/fixture/lock",
            "device": 64769,
            "inode": 19190451,
        },
        "output_root": str(attempt),
        "timeout_seconds": 900,
        "inner_timeout_seconds": 780,
        "flags": flags,
    }
    config_raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    config_sha = hashlib.sha256(config_raw).hexdigest()
    (code / "protocol-gh200-v1.json").write_bytes(config_raw)
    installed = {
        name: hashlib.sha256((code / name).read_bytes()).hexdigest()
        for name in subject.EXPECTED_INSTALLED
    }
    child, monitor_pid = 700000011, 700000012

    def write_json(relative: str, value: Any) -> None:
        path = attempt / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True) + "\n")

    dispatch = {
        "schema": "qwen-granite-cache-supervision-source-capture-dispatch/v1",
        "monitor_pid": monitor_pid,
        "unix": 1.0,
        "config_sha256": config_sha,
        "output": str(run),
        **flags,
    }
    write_json("dispatch.json", dispatch)
    write_json(
        "monitor-launch.json",
        {
            **dispatch,
            "schema": "qwen-granite-cache-supervision-source-capture-monitor-launch/v1",
            "arguments": [
                "/home/ubuntu/model-mesh-20260926/runtime/bin/python",
                str(code / "launch_capture.py"),
                "--config",
                str(code / "protocol-gh200-v1.json"),
                "--config-sha256",
                config_sha,
                "--monitor",
            ],
        },
    )
    launch = {
        "pid": child,
        "monitor_pid": monitor_pid,
        "started_unix": 2.0,
        "timeout_seconds": 900,
        "config_sha256": config_sha,
        "cublas_workspace_config": ":4096:8",
        **flags,
    }
    write_json("launch.json", launch)
    write_json(
        "exit.json",
        {
            **launch,
            "finished_unix": 7.0,
            "returncode": 0,
            "timed_out": False,
            "signals_received": [],
            "signals_sent": [],
            "child_reaped": True,
        },
    )
    write_json(
        "run-v1/RUN.json",
        {
            "schema": "qwen-granite-cache-supervision-source-capture-run/v1",
            "pid": child,
            "started_unix": 3.0,
            "config_sha256": config_sha,
            **flags,
        },
    )
    records = []
    for index, (case_id, case) in enumerate(zip(ids, cases, strict=True)):
        tensor = new_dir / f"{index:04d}.pt"
        tensor.write_bytes(bytes([index % 251 + 1]))
        tensor_binding = file_binding(tensor)
        observed = tensor.stat()
        consumed = [index]
        geometry = {
            "schema_version": "mesh-render-geometry/v1",
            "token_count": 1,
            "character_count": 1,
            "region_count": 1,
            "regions": [
                {
                    "kind": "semantic",
                    "name": "document",
                    "char_start": 0,
                    "char_end": 1,
                    "added_points": [],
                    "token_pieces": [{"token": 0}],
                }
            ],
        }
        proof = {
            "consumed_input_ids": consumed,
            "input_ids_sha256": subject.canonical([consumed]),
            "input_tokens": 1,
            "resulting_cache_tokens": 1,
        }
        trace = {
            "model_id": "qwen3",
            "purpose": "source-prefix-capture",
            "process_id": child,
            "input_tokens": 1,
            "input_ids_sha256": proof["input_ids_sha256"],
            "cache_present": False,
            "cache_seq_length": 0,
            "prefix_tokens_forwarded": 1,
            "generated_native_prefix": True,
            "used_native_prefix": True,
            "model_artifacts_sha256": config["model"]["artifact_manifest_sha256"],
        }
        records.append(
            {
                "case_id": case_id,
                "order_index": index,
                "study_split": "candidate_validation",
                "provenance": "cache_supervision_fresh_dev_source_capture",
                "file": tensor_binding,
                "stat_identity": {
                    "path": str(tensor),
                    "bytes": observed.st_size,
                    "device": observed.st_dev,
                    "inode": observed.st_ino,
                    "mtime_ns": observed.st_mtime_ns,
                },
                "shape": [36, 1, 2048],
                "dtype": "torch.float32",
                "article_sha256": case["article_sha256"],
                "source_model_identity": config["model"]["identity"],
                "source_artifact_manifest_sha256": config["model"][
                    "artifact_manifest_sha256"
                ],
                "source_geometry": geometry,
                "render_check": case["render_checks"]["qwen3"],
                "prefix_ids_sha256": subject.canonical(consumed),
                "source_only_trace": [trace],
                "prefill_proof": proof,
                "content_hash_computed_once_at_finalization": True,
                **flags,
            }
        )
    new_bytes = sum(row["file"]["bytes"] for row in records)
    journal = "".join(json.dumps(row, sort_keys=True) + "\n" for row in records)
    (source_dir / "new-captures.jsonl").write_text(journal)
    combined = {
        "schema": "qwen-granite-cache-supervision-source-combined-manifest/v1",
        "records": records,
        "case_ids_sha256": subject.canonical(ids),
        "total_cases": 64,
        "training_cases": 0,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 64,
        "new_bytes": new_bytes,
        "historical_files_rehashed": 0,
        "new_file_hashes_computed_once": 64,
        "source_model": config["model"],
        "content_dtype": "float32",
        "source_only": True,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        **flags,
    }
    write_json("run-v1/source/combined-manifest.json", combined)
    write_json(
        "run-v1/source/SOURCE-CAPTURES-FROZEN.json",
        {
            "schema": "qwen-granite-cache-supervision-source-captures-frozen/v1",
            "manifest": file_binding(source_dir / "combined-manifest.json"),
            "new_manifest": file_binding(source_dir / "new-captures.jsonl"),
            "new_files": 64,
            "new_bytes": new_bytes,
            "source_only": True,
            "target_model_loaded": False,
            "training_performed": False,
            "dev_continuation_or_target_forward_performed": False,
            "recipient_forward_performed": False,
            "frozen_unix": 5.0,
            **flags,
        },
    )
    write_json(
        "run-v1/tensor-inventory.json",
        {
            "schema": "qwen-granite-cache-supervision-source-tensor-inventory/v1",
            "records": [
                {"case_id": row["case_id"], "file": row["file"]} for row in records
            ],
            "files": 64,
            "bytes": new_bytes,
            "new_content_hashes_computed_once_at_finalization": True,
            "historical_content_rehashed": False,
            **flags,
        },
    )
    manifest_value = {
        "tensor_count": 1,
        "finite": True,
        "tensors": [
            {
                "name": "weight",
                "shape": [1],
                "count": 1,
                "dtype": "torch.float32",
                "device": "cuda:0",
                "native_sha256": "a" * 64,
                "finite": True,
            }
        ],
    }
    manifest_value["manifest_sha256"] = subject.canonical(
        {key: manifest_value[key] for key in ("tensor_count", "finite", "tensors")}
    )
    write_json("run-v1/parameter-before.json", manifest_value)
    write_json("run-v1/parameter-after.json", manifest_value)
    write_json(
        "run-v1/source-cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    write_json(
        "run-v1/runtime-controls.json",
        {
            "schema": "qwen-granite-cache-supervision-source-runtime-controls/v1",
            "seed": 2026100222,
            "cuda_seeded": True,
            "cublas_workspace_config": ":4096:8",
            "cuda_visible_devices": config["cuda"]["gpu_uuid"],
            "deterministic_algorithms": True,
            "matmul_allow_tf32": False,
            "cudnn_allow_tf32": False,
            "allocator_limit_bytes": 44 << 30,
            "device_total_memory": 80 << 30,
            **flags,
        },
    )
    admission = {
        "schema": "qwen-granite-cache-supervision-source-capture-admission/v1",
        "gpu": {
            "uuid": config["cuda"]["gpu_uuid"],
            "free_bytes": 60 << 30,
            "total_bytes": 80 << 30,
        },
        "host_memory": {"available_bytes": 80 << 30, "process_rss_bytes": 1 << 30},
        "processes": [],
        "own_bytes": 0,
        "free_disk_bytes": 100 << 30,
        "unix": 3.1,
    }
    write_json("run-v1/admission.json", admission)
    write_json(
        "run-v1/storage-admission.json",
        {
            "schema": "qwen-granite-cache-supervision-source-capture-storage-admission/v1",
            "new_bytes_maximum": serialized_maximum,
            "reserve_bytes": 30 << 30,
            "free_bytes": 100 << 30,
            "passed": True,
            **flags,
        },
    )
    resource_rows = []
    stages = [
        "source-model-loaded",
        *[f"source-{index}-before-write" for index in range(1, 65)],
        "source-captures-frozen",
    ]
    for offset, stage_name in enumerate(stages):
        resource_rows.append(
            {
                "stage": stage_name,
                "gpu": admission["gpu"],
                "host_memory": admission["host_memory"],
                "processes": [{"pid": child, "used_bytes": 1 << 30}],
                "own_bytes": 1 << 30,
                "free_disk_bytes": 90 << 30,
                "unix": 3.2 + offset / 100,
                "allocated_bytes": 1,
                "reserved_bytes": 2,
                "peak_allocated_bytes": 2,
                "peak_reserved_bytes": 3,
            }
        )
    (run / "resources.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in resource_rows)
    )
    write_json(
        "run-v1/source/timings.json",
        {
            "schema": "qwen-granite-cache-supervision-source-capture-timings/v1",
            "model_load_seconds": 1.0,
            "parameter_manifest_before_seconds": 0.0,
            "capture_seconds": 1.0,
            "parameter_manifest_after_seconds": 0.0,
            "total_seconds": 2.0,
            **flags,
        },
    )
    input_keys = (
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "feasibility_acceptance",
        "feasibility_result",
        "feasibility_physical_closure",
        "proposal",
        "proposal_review",
        "feasibility_config",
    )
    bound = {
        "admission": "admission.json",
        "storage_admission": "storage-admission.json",
        "runtime_controls": "runtime-controls.json",
        "parameter_before": "parameter-before.json",
        "parameter_after": "parameter-after.json",
        "resources": "resources.jsonl",
        "timings": "source/timings.json",
        "new_captures": "source/new-captures.jsonl",
        "combined_manifest": "source/combined-manifest.json",
        "captures_frozen": "source/SOURCE-CAPTURES-FROZEN.json",
        "tensor_inventory": "tensor-inventory.json",
        "cleanup": "source-cleanup.json",
    }
    result = {
        "schema": "qwen-granite-cache-supervision-source-capture-result/v1",
        "config_sha256": config_sha,
        "total_cases": 64,
        "training_cases": 0,
        "dev_cases": 64,
        "reused_cases": 0,
        "new_cases": 64,
        "new_bytes": new_bytes,
        "runtime_seconds": 2.0,
        "source_only": True,
        "source_model_loaded_then_cleaned": True,
        "target_model_loaded": False,
        "training_performed": False,
        "dev_continuation_or_target_forward_performed": False,
        "recipient_forward_performed": False,
        "model_frozen": True,
        **{name: config[name] for name in input_keys},
        **{name: file_binding(run / filename) for name, filename in bound.items()},
        "strict_zero": True,
        **flags,
    }
    write_json("run-v1/result.json", result)
    write_json(
        "run-v1/WORK-COMPLETE.json",
        {
            "schema": "qwen-granite-cache-supervision-source-capture-work-complete/v1",
            "pid": child,
            "completed_unix": 6.0,
            "config_sha256": config_sha,
            "result": file_binding(run / "result.json"),
            **flags,
        },
    )
    (attempt / "run.log").write_text("run\n")
    (attempt / "monitor.log").write_text("monitor\n")
    script = (
        subject.REMOTE_CHECK.replace(
            "'0ba37cce17c4f5a03649ec98d314f234b4af6f6b077d622a2c4da457fb6448e2'",
            repr(order_sha),
        )
        .replace("25735", str(token_total))
        .replace("7589560320", str(raw_total))
        .replace("8482734081", str(serialized_maximum))
        .replace(
            "'d076b5458ab3405bc9a359aa62257442dcce85c325df8bf6887a64328a081c28'",
            repr(feasibility_config["sha256"]),
        )
    )
    lock_start = script.index(
        "with pathlib.Path(config['lock']['path']).open('r') as lock:"
    )
    lock_end = script.index("owner_text=subprocess.check_output", lock_start)
    script = script[:lock_start] + "\n" + script[lock_end:]
    script = script.replace(
        "or config['lock']!={'path':'/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock','device':64769,'inode':19190451}",
        "or config['lock']!=config['lock']",
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    nvidia = fake_bin / "nvidia-smi"
    nvidia.write_text("#!/bin/sh\nexit 0\n")
    nvidia.chmod(nvidia.stat().st_mode | stat.S_IXUSR)
    completed = subprocess.run(
        [sys.executable, "-", str(study), json.dumps(installed)],
        input=script,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert completed.returncode == 0, completed.stderr
    decoded, closure = subject.decode_response(completed.stdout.encode(), installed)
    assert set(decoded) == subject.EXPECTED_METADATA
    assert closure["new_tensor_files_rehashed"] == 64
    extra_tensor = run / "source" / "unmanifested.pt"
    extra_tensor.write_bytes(b"extra")
    extra = subprocess.run(
        [sys.executable, "-", str(study), json.dumps(installed)],
        input=script,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert extra.returncode != 0
    assert "physical tensor inventory changed" in extra.stderr
    extra_tensor.unlink()
    replacement_script = script.replace(
        "metadata={};metadata_bindings={}",
        "replacement=run/'result.replacement'\n"
        "replacement.write_bytes(raw(run/'result.json'))\n"
        "os.replace(replacement,run/'result.json')\n"
        "metadata={};metadata_bindings={}",
        1,
    )
    replaced = subprocess.run(
        [sys.executable, "-", str(study), json.dumps(installed)],
        input=replacement_script,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert replaced.returncode != 0
    assert "remote metadata replaced after snapshot" in replaced.stderr
    hostile_rows = [
        json.loads(line) for line in (run / "resources.jsonl").read_text().splitlines()
    ]
    hostile_rows[0]["allocated_bytes"] = hostile_rows[0]["reserved_bytes"] + 1
    (run / "resources.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in hostile_rows)
    )
    hostile_result = json.loads((run / "result.json").read_text())
    hostile_result["resources"] = file_binding(run / "resources.jsonl")
    write_json("run-v1/result.json", hostile_result)
    hostile_work = json.loads((run / "WORK-COMPLETE.json").read_text())
    hostile_work["result"] = file_binding(run / "result.json")
    write_json("run-v1/WORK-COMPLETE.json", hostile_work)
    hostile = subprocess.run(
        [sys.executable, "-", str(study), json.dumps(installed)],
        input=script,
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "PATH": str(fake_bin) + os.pathsep + os.environ.get("PATH", ""),
        },
    )
    assert hostile.returncode != 0
    assert "resource cap changed" in hostile.stderr
