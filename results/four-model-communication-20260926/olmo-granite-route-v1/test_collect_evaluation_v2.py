from __future__ import annotations

import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "route_evaluation_collect_v2", HERE / "collect_evaluation_v2.py"
)
assert SPEC and SPEC.loader
collector = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(collector)
PRODUCER_SPEC = importlib.util.spec_from_file_location(
    "route_evaluation_producer_for_collector", HERE / "eval_phase.py"
)
assert PRODUCER_SPEC and PRODUCER_SPEC.loader
producer = importlib.util.module_from_spec(PRODUCER_SPEC)
PRODUCER_SPEC.loader.exec_module(producer)


def _evidence(source: str, *, zero: bool = False) -> dict[str, Any]:
    value = {
        "source_case_id": source,
        "suffix_proof": {"execution_kind": "cached_suffix", "scored_tokens": 64},
        "suffix_trace": [{"cache_present": True, "prefix_tokens_forwarded": 0}],
        "control_proof": {"control": "correct_source"},
    }
    if zero:
        value["control_proof"] = {"nonzero_values": 0}
    return value


def _row() -> tuple[dict[str, Any], dict[str, Any]]:
    case = {"id": "case", "article_sha256": "a" * 64, "prefix_bucket": "approximately-256"}
    row = {
        "case_id": "case",
        "article_sha256": "a" * 64,
        "bucket": "approximately-256",
        "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        "arms": {
            "native_cached": {
                "kl": 0.0,
                "nll_delta": 0.0,
                "evidence": {
                    "prefix_proof": {"input_tokens": 2, "resulting_cache_tokens": 2},
                    "prefix_trace": [{
                        "purpose": "native_prefix", "cache_present": False,
                        "used_native_prefix": True,
                    }],
                    "suffix_proof": {"execution_kind": "cached_suffix", "scored_tokens": 64},
                    "suffix_trace": [{"cache_present": True, "prefix_tokens_forwarded": 0}],
                    "frozen_native_reference": {"path": "/native.pt", "bytes": 1, "sha256": "b" * 64},
                },
            },
            "mapped_correct_source": {"kl": 0.1, "nll_delta": 0.1, "evidence": _evidence("case")},
            "physical_source_zero": {"kl": 0.2, "nll_delta": 0.2, "evidence": _evidence("case", zero=True)},
            "within_bucket_wrong_source": {"kl": 0.3, "nll_delta": 0.3, "evidence": _evidence("donor")},
            "seeded_untrained": {"kl": 0.4, "nll_delta": 0.4, "evidence": _evidence("case")},
        },
        **collector.FLAGS,
    }
    return row, case


def test_measurement_contract_accepts_actual_normalized_shape() -> None:
    row, case = _row()
    collector.validate_measurement_row(row, case, "donor")


def test_measurement_contract_accepts_producer_normalized_row() -> None:
    row, case = _row()
    raw = {
        "case_id": case["id"],
        "article_sha256": case["article_sha256"],
        "arms": {},
    }
    for name, normalized in row["arms"].items():
        raw["arms"][name] = {
            "metrics": {
                "kl_native_to_arm": normalized["kl"],
                "nll_delta": normalized["nll_delta"],
            },
            **normalized["evidence"],
        }
    raw["arms"]["native_cached"]["parity"] = row["parity"]
    observed = producer.normalized_row(raw, case["prefix_bucket"])
    collector.validate_measurement_row(observed, case, "donor")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (("parity", "passed", False), "parity"),
        (("arms", "mapped_correct_source", "kl", -0.1), "KL"),
        (("arms", "physical_source_zero", "evidence", "control_proof", "nonzero_values", 1), "zero"),
        (("arms", "within_bucket_wrong_source", "evidence", "source_case_id", "other"), "wrong source"),
    ],
)
def test_measurement_contract_rejects_causal_mutations(
    mutation: tuple[Any, ...], message: str
) -> None:
    row, case = _row()
    *path, value = mutation
    current: Any = row
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        collector.validate_measurement_row(row, case, "donor")


def test_remote_closure_is_metadata_first_and_hashes_only_new_native_refs() -> None:
    source = collector.REMOTE_CHECK
    compile(source, "<evaluation-remote-check>", "exec")
    prehash = source.index("'phase':'prehash-metadata-validated'")
    source_stat = source.index("source_stats=[]")
    native_hash = source.index("native_bindings=[]")
    assert prehash < source_stat < native_hash
    assert "historical_source_files_rehashed':0" in source
    assert "historical_checkpoint_files_rehashed':0" in source
    assert "new_native_reference_files_rehashed':64" in source
    assert "signal.alarm(600)" in source


def test_main_uses_isolated_evaluation_root_and_bounded_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "upload-manifest-v1.json").write_text('{"files": {}}')
    copied = tmp_path / "collect_evaluation_v2.py"
    copied.write_bytes((HERE / "collect_evaluation_v2.py").read_bytes())
    observed: dict[str, Any] = {}

    class Failure(RuntimeError):
        returncode = 9
        stdout = "evaluation-out"
        stderr = "evaluation-err"

    def remote(*args: Any, **kwargs: Any) -> Any:
        observed.update(args=args, kwargs=kwargs)
        raise Failure("failed")

    monkeypatch.setattr(collector, "ROOT", tmp_path)
    monkeypatch.setattr(collector, "__file__", str(copied))
    monkeypatch.setattr(collector.operate, "REMOTE", Path("/remote/evaluation-v1"))
    monkeypatch.setattr(
        collector.operate, "transport", lambda: SimpleNamespace(_remote_python=remote)
    )
    with pytest.raises(RuntimeError, match="remote closure failed"):
        collector.main()
    assert observed["args"][2][0] == "/remote/evaluation-v1"
    assert observed["kwargs"]["timeout"] == 600
    receipt = json.loads((tmp_path / "evaluation-collector-error-v2.json").read_text())
    assert receipt["returncode"] == 9
    assert receipt["stdout_tail"] == "evaluation-out"
    assert receipt["stderr_tail"] == "evaluation-err"


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _remote_fixture(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    root = tmp_path / "remote"
    code = root / "code-v1"
    parent = root / "attempt-v1"
    run = parent / "run-v1"
    evaluation = run / "evaluation"
    native = run / "native"
    for path in (code, evaluation, native):
        path.mkdir(parents=True)

    def write(path: Path, value: Any) -> dict[str, Any]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True) + "\n")
        return {
            "path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    def flags(value: dict[str, Any]) -> dict[str, Any]:
        return value | collector.FLAGS

    manifest_body = {"tensor_count": 0, "finite": True, "tensors": []}
    parameter_manifest = manifest_body | {"manifest_sha256": _canonical(manifest_body)}
    accepted_model = write(tmp_path / "accepted-model.json", parameter_manifest)
    adapter_manifest = parameter_manifest
    checkpoint_files: dict[str, dict[str, Any]] = {}
    for name in ("initialized_checkpoint", "endpoint_checkpoint", "seeded_untrained_checkpoint"):
        path = tmp_path / f"{name}.pt"
        path.write_bytes(name.encode())
        stat = path.stat()
        checkpoint_files[name] = {
            "path": str(path), "bytes": stat.st_size, "sha256": "f" * 64,
            "device": stat.st_dev, "inode": stat.st_ino, "mtime_ns": stat.st_mtime_ns,
        }
    metadata_bindings: dict[str, dict[str, Any]] = {}
    for name, label, schema, step in (
        ("initialized_checkpoint_metadata", "initialized-start", "olmo-granite-adapter-fit-checkpoint/v1", 0),
        ("endpoint_checkpoint_metadata", "endpoint-02048", "olmo-granite-route-training-checkpoint/v1", 2048),
        ("seeded_untrained_metadata", "seeded-untrained", "olmo-granite-adapter-fit-checkpoint/v1", 0),
    ):
        checkpoint_key = (
            "seeded_untrained_checkpoint"
            if name == "seeded_untrained_metadata"
            else name.removesuffix("_metadata")
        )
        metadata_bindings[name] = write(
            tmp_path / f"{name}.json",
            flags({
                "schema": schema, "label": label, "step": step,
                "dimensions": collector.DIMENSIONS, "mapping": "normalized_depth",
                "seed": 2026100222, "objective": "pure_kl",
                "checkpoint": {k: checkpoint_files[checkpoint_key][k] for k in ("path", "bytes", "sha256")},
                "adapter_manifest": adapter_manifest,
            }),
        )
    initialized_adapter = write(tmp_path / "initialized-adapter.json", adapter_manifest)
    seeded_proof = write(tmp_path / "seeded-proof.json", flags({"schema": "proof"}))
    initialization_report = write(tmp_path / "initialization-report.json", flags({"schema": "report"}))

    cases = []
    source_records = []
    for index in range(64):
        case_id = f"case-{index:02d}"
        bucket = "approximately-256" if index < 32 else "approximately-512"
        continuation = list(range(65))
        targets = continuation[1:]
        cases.append({
            "id": case_id, "article_sha256": f"{index + 1:064x}",
            "prefix_bucket": bucket,
            "render_checks": {"granite": {
                "prefix_ids": {"count": 2, "sha256": _canonical([7, 8])},
                "continuation_ids": {"count": 65, "sha256": _canonical(continuation)},
                "target_ids": {"sha256": _canonical(targets)},
            }},
        })
        source_records.append({
            "case_id": case_id, "shape": [32, 3 + index % 2, 8192],
            "file": {"path": str(tmp_path / f"source-{index}.pt"), "bytes": 1, "sha256": "a" * 64},
            "stat_identity": {"path": str(tmp_path / f"source-{index}.pt"), "bytes": 1, "device": 1, "inode": index + 1, "mtime_ns": 1},
        })
    data = write(tmp_path / "data.json", {"validation_cases": cases, "validation_order_sha256": _canonical([r["id"] for r in cases])})
    source_manifest = write(tmp_path / "source-manifest.json", {"records": source_records})
    permutation = []
    for index, case in enumerate(cases):
        base = 0 if index < 32 else 32
        donor = cases[base + ((index - base + 1) % 32)]
        permutation.append({
            "case_id": case["id"], "donor_id": donor["id"],
            "prefix_bucket": case["prefix_bucket"],
            "case_article_sha256": case["article_sha256"],
            "donor_article_sha256": donor["article_sha256"],
            "correct_source_prefix_tokens": source_records[index]["shape"][1],
            "donor_source_prefix_tokens": source_records[cases.index(donor)]["shape"][1],
        })
    wrong = write(tmp_path / "wrong.json", {
        "schema": "olmo-granite-route-wrong-source-plan/v1", "data_sha256": data["sha256"],
        "algorithm": "cyclic-next-within-bucket-in-frozen-validation-order",
        "same_donor_at_both_endpoints": True, "permutation": permutation,
    })
    fit_result_value = flags({"config_sha256": "1" * 64, "initialization": initialization_report, "model_before": accepted_model})
    fit_result = write(tmp_path / "fit-result.json", fit_result_value)
    fit_physical = write(tmp_path / "fit-physical.json", flags({
        "schema": "olmo-granite-adapter-fit-physical-closure/v1", "verdict": "PASS_ADAPTER_FIT_PHYSICAL_CLOSURE",
        "result": fit_result, "config": {"sha256": fit_result_value["config_sha256"]},
    }))
    fit_accept = write(tmp_path / "fit-accept.json", flags({
        "schema": "olmo-granite-adapter-fit-independent-acceptance/v1", "verdict": "ACCEPT_VALID_BOUNDED_TRAIN_FIT",
        "approved": True, "classification": "FIT_IMPROVED", "result": fit_result, "physical_closure": fit_physical,
    }))
    capture_result_value = flags({"config_sha256": "2" * 64, "combined_manifest": source_manifest})
    capture_result = write(tmp_path / "capture-result.json", capture_result_value)
    capture_physical = write(tmp_path / "capture-physical.json", flags({
        "schema": "olmo-granite-route-source-capture-physical-closure/v1", "verdict": "PASS_SOURCE_CAPTURE_PHYSICAL_CLOSURE",
        "result": capture_result, "config": {"sha256": capture_result_value["config_sha256"]},
    }))
    capture_accept = write(tmp_path / "capture-accept.json", flags({
        "schema": "olmo-granite-route-source-capture-independent-acceptance/v1", "verdict": "ACCEPT_VALID_SOURCE_CAPTURE_PHASE",
        "approved": True, "config_sha256": capture_result_value["config_sha256"], "result": capture_result, "physical_closure": capture_physical,
    }))
    training_result_value = flags({"config_sha256": "3" * 64, "model_before": accepted_model})
    training_result = write(tmp_path / "training-result.json", training_result_value)
    training_physical = write(tmp_path / "training-physical.json", flags({
        "schema": "olmo-granite-route-training-physical-closure/v1", "verdict": "PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE",
        "result": training_result, "config": {"sha256": training_result_value["config_sha256"]},
    }))
    training_accept = write(tmp_path / "training-accept.json", flags({
        "schema": "olmo-granite-route-training-independent-acceptance/v1", "verdict": "ACCEPT_VALID_ROUTE_TRAINING_PHASE",
        "approved": True, "config_sha256": training_result_value["config_sha256"], "result": training_result, "physical_closure": training_physical,
    }))

    generic: dict[str, dict[str, Any]] = {}
    for name in ("data_readiness", "manifest", "plan", "plan_approval"):
        generic[name] = write(tmp_path / f"{name}.json", flags({"schema": name}))
    helpers = {name: write(tmp_path / f"{name}.py", {"name": name}) for name in producer.HELPERS}
    code_bindings = {name: write(tmp_path / f"{name}.py", {"name": name}) for name in ("driver", "launcher")}
    lock = tmp_path / "lock"
    lock.write_text("lock")
    lock_stat = lock.stat()
    config = {
        "schema": "olmo-granite-route-evaluation-config/v1", "worker_id": "h100", "seed": 2026100222,
        "helpers": helpers, "data": data, "data_readiness": generic["data_readiness"],
        "capture_acceptance": capture_accept, "capture_result": capture_result, "capture_physical_closure": capture_physical,
        "source_manifest": source_manifest, "training_acceptance": training_accept, "training_result": training_result,
        "training_physical_closure": training_physical, "fit_acceptance": fit_accept, "fit_result": fit_result,
        "fit_physical_closure": fit_physical, "initialized_checkpoint": checkpoint_files["initialized_checkpoint"],
        "initialized_checkpoint_metadata": metadata_bindings["initialized_checkpoint_metadata"],
        "initialized_adapter_manifest": initialized_adapter, "initialization_report": initialization_report,
        "endpoint_checkpoint": checkpoint_files["endpoint_checkpoint"], "endpoint_checkpoint_metadata": metadata_bindings["endpoint_checkpoint_metadata"],
        "seeded_untrained_checkpoint": checkpoint_files["seeded_untrained_checkpoint"], "seeded_untrained_metadata": metadata_bindings["seeded_untrained_metadata"],
        "seeded_control_proof": seeded_proof, "wrong_source_plan": wrong, "manifest": generic["manifest"],
        "plan": generic["plan"], "plan_approval": generic["plan_approval"], "code": code_bindings,
        "cuda": collector.CUDA, "lock": {"path": str(lock), "device": lock_stat.st_dev, "inode": lock_stat.st_ino},
        "output_root": str(parent), "timeout_seconds": 1800, "inner_timeout_seconds": 1680,
        "models": {}, "dimensions": collector.DIMENSIONS,
        "parity": {"kl_maximum": 1e-5, "nll_delta_maximum": 1e-4, "argmax_matches": 64},
        "tensor_budget": {"native_reference_bytes_maximum": 1 << 30, "disk_reserve_bytes": 30 << 30}, "flags": collector.FLAGS,
    }
    config_path = code / "protocol-h100-v1.json"
    config_path.write_text(json.dumps(config, sort_keys=True) + "\n")
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    pid, monitor_pid = 900001, 900002
    write(parent / "dispatch.json", flags({"schema": "olmo-granite-route-evaluation-dispatch/v1", "output": str(run), "config_sha256": config_sha, "monitor_pid": monitor_pid}))
    write(parent / "monitor-launch.json", flags({"schema": "olmo-granite-route-evaluation-monitor-launch/v1", "output": str(run), "config_sha256": config_sha, "monitor_pid": monitor_pid}))
    write(parent / "launch.json", flags({"pid": pid, "monitor_pid": monitor_pid, "started_unix": 2.0, "timeout_seconds": 1800, "config_sha256": config_sha, "cublas_workspace_config": ":4096:8"}))
    write(parent / "exit.json", flags({"pid": pid, "monitor_pid": monitor_pid, "config_sha256": config_sha, "finished_unix": 5.0, "returncode": 0, "timed_out": False, "signals_received": [], "signals_sent": [], "child_reaped": True}))
    write(run / "RUN.json", {"schema": "olmo-granite-route-evaluation-run/v1", "pid": pid, "started_unix": 3.0, "config_sha256": config_sha, "worker_id": "h100"})
    write(run / "admission.json", {
        "schema": "olmo-granite-route-evaluation-admission/v1",
        "gpu": {"uuid": collector.CUDA["gpu_uuid"], "free_bytes": collector.CUDA["minimum_free_bytes"], "total_bytes": 1 << 40},
        "host_memory": {"available_bytes": collector.CUDA["minimum_host_available_bytes"], "process_rss_bytes": 1},
        "processes": [{"pid": collector.CUDA["protected_pid"], "used_bytes": 1}],
        "own_bytes": 0, "free_disk_bytes": collector.CUDA["disk_reserve_bytes"], "unix": 1.0,
    })
    write(run / "runtime-controls.json", flags({
        "schema": "olmo-granite-route-evaluation-runtime-controls/v1", "seed": 2026100222,
        "deterministic_algorithms": True, "cuda_visible_devices": collector.CUDA["gpu_uuid"],
        "cublas_workspace_config": ":4096:8", "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False,
    }))
    write(run / "model-before.json", parameter_manifest)
    write(run / "model-after.json", parameter_manifest)
    write(run / "cleanup.json", {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True})
    write(evaluation / "seeded-untrained-before.json", parameter_manifest)
    write(evaluation / "seeded-untrained-after.json", parameter_manifest)
    native_records = []
    for native_index, case in enumerate(cases):
        prefix = [7, 8]
        continuation = list(range(65))
        targets = continuation[1:]
        consumed = prefix + continuation[:-1]
        reference = {"path": str(native / f"{native_index:02d}.pt"), "bytes": 1, "sha256": "e" * 64}
        native_records.append({
            "case_id": case["id"], "file": reference, "target_ids_sha256": _canonical(targets),
            "trace": [{"model_id": "granite", "model_artifacts_sha256": producer.TARGET_ARTIFACT, "process_id": pid, "purpose": "frozen_native_full", "cache_present": False, "used_native_prefix": True, "input_ids_sha256": _canonical([consumed])}],
            "execution_proof": {"execution_kind": "native_full", "consumed_input_ids": consumed, "input_ids_sha256": _canonical([consumed]), "target_ids": targets, "target_ids_sha256": _canonical([targets])},
            "shape": [64, 2], "dtype": "torch.float32",
        })
    refs_value = flags({"schema": "olmo-granite-route-native-reference-manifest/v1", "records": native_records, "files": 64, "bytes": 64})
    refs_binding = write(native / "references.json", refs_value)
    freeze_binding = write(native / "NATIVE-REFERENCES-FROZEN.json", flags({"schema": "olmo-granite-route-native-references-frozen/v1", "manifest": refs_binding, "cases": 64, "bytes": 64, "candidate_evaluation_observed": False}))
    inventory_binding = write(run / "tensor-inventory.json", flags({"schema": "olmo-granite-route-evaluation-tensor-inventory/v1", "files": 64, "bytes": 64, "records": [{"case_id": r["case_id"], "file": r["file"]} for r in native_records]}))
    evaluations: dict[str, Any] = {}
    for label in ("initialized_start", "endpoint"):
        before = write(evaluation / f"{label}-adapter-before.json", adapter_manifest)
        after = write(evaluation / f"{label}-adapter-after.json", adapter_manifest)
        rows = []
        for case, donor_row, reference in zip(cases, permutation, native_records, strict=True):
            prefix = [7, 8]
            continuation = list(range(65))
            targets = continuation[1:]
            suffix_inputs = continuation[:-1]
            suffix_proof = {"execution_kind": "cached_suffix", "consumed_input_ids": suffix_inputs, "input_ids_sha256": _canonical([suffix_inputs]), "target_ids": targets, "target_ids_sha256": _canonical([targets]), "scored_tokens": 64}
            def arm(name: str, source_id: str, control: dict[str, Any]) -> dict[str, Any]:
                return {"kl": 0.1, "nll_delta": 0.0, "evidence": {"source_case_id": source_id, "control_proof": control, "suffix_proof": suffix_proof, "suffix_trace": [{"process_id": pid, "model_id": "granite", "model_artifacts_sha256": producer.TARGET_ARTIFACT, "purpose": name, "cache_present": True, "prefix_tokens_forwarded": 0, "input_ids_sha256": _canonical([suffix_inputs])}]}}
            source = next(r for r in source_records if r["case_id"] == case["id"])
            donor_source = next(r for r in source_records if r["case_id"] == donor_row["donor_id"])
            common = {"source_case_id": case["id"], "recipient_case_id": case["id"]}
            method = "identity_clone" if donor_source["shape"][1] == source["shape"][1] else "linear_interpolate_align_corners_false"
            arms = {
                "native_cached": {"kl": 0.0, "nll_delta": 0.0, "evidence": {"prefix_proof": {"input_tokens": 2, "consumed_input_ids": prefix, "input_ids_sha256": _canonical([prefix]), "resulting_cache_tokens": 2}, "prefix_trace": [{"process_id": pid, "model_id": "granite", "purpose": "native_prefix", "cache_present": False, "used_native_prefix": True, "generated_native_prefix": True, "input_ids_sha256": _canonical([prefix])}], "suffix_proof": suffix_proof, "suffix_trace": [{"process_id": pid, "model_id": "granite", "model_artifacts_sha256": producer.TARGET_ARTIFACT, "purpose": "native_cached", "cache_present": True, "prefix_tokens_forwarded": 0, "input_ids_sha256": _canonical([suffix_inputs])}], "frozen_native_reference": reference["file"]}},
                "mapped_correct_source": arm("mapped_correct_source", case["id"], {"control": "correct_source", **common}),
                "physical_source_zero": arm("physical_source_zero", case["id"], {"control": "physical_pre_adapter_source_zero", **common, "method": "zeros_like_float32", "shape": source["shape"], "dtype": "float32", "nonzero_values": 0, "applied_before_adapter": True, "input_mutated": False}),
                "within_bucket_wrong_source": arm("within_bucket_wrong_source", donor_row["donor_id"], {"control": "mismatched_shuffled_source", "source_case_id": donor_row["donor_id"], "recipient_case_id": case["id"], "wrong_source_case_id": donor_row["donor_id"], "alignment_geometry_case_id": case["id"], "source_shape": donor_source["shape"], "result_shape": [32, source["shape"][1], 8192], "source_tokens": donor_source["shape"][1], "target_source_tokens": source["shape"][1], "dtype": "float32", "method": method, "align_corners": False if method.startswith("linear_") else None, "input_mutated": False}),
                "seeded_untrained": arm("seeded_untrained", case["id"], {"control": "correct_source", **common}),
            }
            rows.append(flags({"case_id": case["id"], "article_sha256": case["article_sha256"], "bucket": case["prefix_bucket"], "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64}, "arms": arms}))
        measurements = evaluation / f"{label}-measurements.jsonl"
        measurements.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        measurements_binding = {"path": str(measurements), "bytes": measurements.stat().st_size, "sha256": hashlib.sha256(measurements.read_bytes()).hexdigest()}
        evaluations[label] = flags({"label": label, "rows": 64, "measurements": measurements_binding, "adapter_before": before, "adapter_after": after, "adapter_frozen": True, "evaluation_seconds": 1.0, "case_ids": [r["id"] for r in cases]})
    checkpoint_value = flags({"schema": "olmo-granite-route-evaluation-checkpoint-identities/v1", "before": {k: {x: v[x] for x in ("path", "bytes", "device", "inode", "mtime_ns")} for k, v in checkpoint_files.items()}, "after": {k: {x: v[x] for x in ("path", "bytes", "device", "inode", "mtime_ns")} for k, v in checkpoint_files.items()}, "unchanged": True})
    checkpoint_binding = write(run / "checkpoint-identities.json", checkpoint_value)
    stages = ["target-model-loaded", *[f"native-reference-{i}" for i in range(1, 65)], "native-references-frozen", "candidate-initialized_start-loaded", *[f"case-initialized_start-{i}" for i in range(1, 65)], "candidate-initialized_start-complete", "candidate-endpoint-loaded", *[f"case-endpoint-{i}" for i in range(1, 65)], "candidate-endpoint-complete", "completed"]
    resources = run / "resources.jsonl"
    resources.write_text("".join(json.dumps({"stage": stage, "gpu": {"uuid": collector.CUDA["gpu_uuid"]}, "processes": [{"pid": collector.CUDA["protected_pid"], "used_bytes": 1}, {"pid": pid, "used_bytes": 1}], "own_bytes": 1, "host_memory": {"available_bytes": collector.CUDA["minimum_host_available_bytes"], "process_rss_bytes": 1}, "free_disk_bytes": collector.CUDA["disk_reserve_bytes"], "unix": 1.0, "allocated_bytes": 0, "reserved_bytes": 0, "peak_allocated_bytes": 0, "peak_reserved_bytes": 0}) + "\n" for stage in stages))
    resources_binding = {"path": str(resources), "bytes": resources.stat().st_size, "sha256": hashlib.sha256(resources.read_bytes()).hexdigest()}
    result = flags({"schema": "olmo-granite-route-evaluation-result/v1", "config_sha256": config_sha, "native_references": refs_binding, "native_references_frozen": freeze_binding, "tensor_inventory": inventory_binding, "checkpoint_identities": checkpoint_binding, "seeded_untrained_before": {"path": str(evaluation / "seeded-untrained-before.json"), "bytes": (evaluation / "seeded-untrained-before.json").stat().st_size, "sha256": hashlib.sha256((evaluation / "seeded-untrained-before.json").read_bytes()).hexdigest()}, "seeded_untrained_after": {"path": str(evaluation / "seeded-untrained-after.json"), "bytes": (evaluation / "seeded-untrained-after.json").stat().st_size, "sha256": hashlib.sha256((evaluation / "seeded-untrained-after.json").read_bytes()).hexdigest()}, "seeded_untrained_frozen": True, "evaluations": evaluations, "resources": resources_binding, "model_before": {"path": str(run / "model-before.json"), "bytes": (run / "model-before.json").stat().st_size, "sha256": hashlib.sha256((run / "model-before.json").read_bytes()).hexdigest()}, "model_after": {"path": str(run / "model-after.json"), "bytes": (run / "model-after.json").stat().st_size, "sha256": hashlib.sha256((run / "model-after.json").read_bytes()).hexdigest()}, "cleanup": {"path": str(run / "cleanup.json"), "bytes": (run / "cleanup.json").stat().st_size, "sha256": hashlib.sha256((run / "cleanup.json").read_bytes()).hexdigest()}, "strict_zero": True, "evaluation_rows": 128, "training_performed": False, "dev_evaluation_performed": True})
    result_binding = write(run / "result.json", result)
    write(run / "WORK-COMPLETE.json", {"schema": "olmo-granite-route-evaluation-work-complete/v1", "pid": pid, "completed_unix": 4.0, "config_sha256": config_sha, "result": result_binding, "flags": collector.FLAGS})
    (parent / "monitor.log").write_text("")
    (parent / "run.log").write_text("")
    return root, {}


def _remote_command(root: Path, fixture_root: Path, installed: dict[str, str]) -> list[str]:
    source = collector.REMOTE_CHECK.replace(
        "print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True)",
        "print(json.dumps({'phase':'prehash-metadata-validated'}),file=sys.stderr,flush=True);raise SystemExit(0)",
    ).replace(
        "raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=15);owners={int(p[1].strip()) for line in raw.splitlines() if line.strip() for p in [line.split(',')] if p[0].strip()==CUDA['gpu_uuid']}",
        "owners={CUDA['protected_pid']}",
    ).replace(
        "/home/ubuntu/model-mesh-20260926/olmo-granite-route-v1/evaluation-v1/attempt-v1",
        str(root / "attempt-v1"),
    ).replace(
        "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        str(fixture_root / "lock"),
    ).replace("'device':64769,'inode':30718008", f"'device':{(fixture_root / 'lock').stat().st_dev},'inode':{(fixture_root / 'lock').stat().st_ino}")
    return [sys.executable, "-c", source, str(root), json.dumps(installed)]


def _rebind_result(root: Path, label: str, name: str) -> None:
    run = root / "attempt-v1/run-v1"
    path = run / f"evaluation/{label}-{name}.json"
    result_path = run / "result.json"
    result = json.loads(result_path.read_text())
    result["evaluations"][label][name.replace("-", "_")] = {
        "path": str(path), "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    result_path.write_text(json.dumps(result, sort_keys=True) + "\n")
    work_path = run / "WORK-COMPLETE.json"
    work = json.loads(work_path.read_text())
    work["result"] = {"path": str(result_path), "bytes": result_path.stat().st_size, "sha256": hashlib.sha256(result_path.read_bytes()).hexdigest()}
    work_path.write_text(json.dumps(work, sort_keys=True) + "\n")


def test_remote_checker_executes_producer_shaped_metadata_and_rejects_control_mutation(tmp_path: Path) -> None:
    root, installed = _remote_fixture(tmp_path)
    command = _remote_command(root, tmp_path, installed)
    valid = subprocess.run(command, text=True, capture_output=True, check=False)
    assert valid.returncode == 0, valid.stderr
    measurements = root / "attempt-v1/run-v1/evaluation/endpoint-measurements.jsonl"
    rows = [json.loads(line) for line in measurements.read_text().splitlines()]
    rows[0]["arms"]["physical_source_zero"]["evidence"]["control_proof"]["nonzero_values"] = 1
    measurements.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    result_path = root / "attempt-v1/run-v1/result.json"
    result = json.loads(result_path.read_text())
    result["evaluations"]["endpoint"]["measurements"] = {
        "path": str(measurements), "bytes": measurements.stat().st_size,
        "sha256": hashlib.sha256(measurements.read_bytes()).hexdigest(),
    }
    result_path.write_text(json.dumps(result, sort_keys=True) + "\n")
    work_path = root / "attempt-v1/run-v1/WORK-COMPLETE.json"
    work = json.loads(work_path.read_text())
    work["result"] = {"path": str(result_path), "bytes": result_path.stat().st_size, "sha256": hashlib.sha256(result_path.read_bytes()).hexdigest()}
    work_path.write_text(json.dumps(work, sort_keys=True) + "\n")
    hostile = subprocess.run(command, text=True, capture_output=True, check=False)
    assert hostile.returncode != 0
    assert "zero proof changed" in hostile.stderr


def test_remote_checker_rejects_loaded_adapter_manifest_not_matching_checkpoint(tmp_path: Path) -> None:
    root, installed = _remote_fixture(tmp_path)
    command = _remote_command(root, tmp_path, installed)
    run = root / "attempt-v1/run-v1"
    wrong_body = {"tensor_count": 1, "finite": True, "tensors": [{"name": "wrong"}]}
    wrong = wrong_body | {"manifest_sha256": _canonical(wrong_body)}
    for name in ("adapter-before", "adapter-after"):
        (run / f"evaluation/endpoint-{name}.json").write_text(json.dumps(wrong, sort_keys=True) + "\n")
        _rebind_result(root, "endpoint", name)
    observed = subprocess.run(command, text=True, capture_output=True, check=False)
    assert observed.returncode != 0
    assert "accepted adapter manifest changed" in observed.stderr


@pytest.mark.parametrize("kind", ["runtime", "admission", "resource"])
def test_remote_checker_rejects_execution_domain_and_owner_mutations(
    tmp_path: Path, kind: str
) -> None:
    root, installed = _remote_fixture(tmp_path)
    run = root / "attempt-v1/run-v1"
    if kind == "runtime":
        path = run / "runtime-controls.json"
        value = json.loads(path.read_text())
        value["matmul_allow_tf32"] = True
        path.write_text(json.dumps(value, sort_keys=True) + "\n")
        expected = "runtime controls changed"
    elif kind == "admission":
        path = run / "admission.json"
        value = json.loads(path.read_text())
        value["processes"].append({"pid": 999999, "used_bytes": 1})
        path.write_text(json.dumps(value, sort_keys=True) + "\n")
        expected = "admission owners changed"
    else:
        path = run / "resources.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]["gpu"]["uuid"] = "wrong"
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        result_path = run / "result.json"
        result = json.loads(result_path.read_text())
        result["resources"] = {
            "path": str(path), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        result_path.write_text(json.dumps(result, sort_keys=True) + "\n")
        work_path = run / "WORK-COMPLETE.json"
        work = json.loads(work_path.read_text())
        work["result"] = {
            "path": str(result_path), "bytes": result_path.stat().st_size,
            "sha256": hashlib.sha256(result_path.read_bytes()).hexdigest(),
        }
        work_path.write_text(json.dumps(work, sort_keys=True) + "\n")
        expected = "resource evidence changed"
    observed = subprocess.run(
        _remote_command(root, tmp_path, installed),
        text=True,
        capture_output=True,
        check=False,
    )
    assert observed.returncode != 0
    assert expected in observed.stderr


@pytest.mark.parametrize(
    "kind", ["parity_bool", "parity_argmax_float", "prefix_hash", "prefix_flat_digest", "external_native"]
)
def test_remote_checker_rejects_native_evidence_mutations(
    tmp_path: Path, kind: str
) -> None:
    root, installed = _remote_fixture(tmp_path)
    run = root / "attempt-v1/run-v1"
    result_path = run / "result.json"
    result = json.loads(result_path.read_text())
    if kind in {"parity_bool", "parity_argmax_float", "prefix_hash", "prefix_flat_digest"}:
        measurements = run / "evaluation/endpoint-measurements.jsonl"
        rows = [json.loads(line) for line in measurements.read_text().splitlines()]
        if kind == "parity_bool":
            rows[0]["parity"]["kl"] = False
            expected = "native parity changed"
        elif kind == "parity_argmax_float":
            rows[0]["parity"]["argmax_matches"] = 64.0
            expected = "native parity changed"
        elif kind == "prefix_hash":
            rows[0]["arms"]["native_cached"]["evidence"]["prefix_proof"]["input_ids_sha256"] = "0" * 64
            expected = "native cached proof changed"
        else:
            prefix = rows[0]["arms"]["native_cached"]["evidence"]
            consumed = prefix["prefix_proof"]["consumed_input_ids"]
            prefix["prefix_proof"]["input_ids_sha256"] = _canonical(consumed)
            prefix["prefix_trace"][0]["input_ids_sha256"] = _canonical(consumed)
            expected = "native cached proof changed"
        measurements.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        result["evaluations"]["endpoint"]["measurements"] = {
            "path": str(measurements), "bytes": measurements.stat().st_size,
            "sha256": hashlib.sha256(measurements.read_bytes()).hexdigest(),
        }
    else:
        refs_path = run / "native/references.json"
        refs = json.loads(refs_path.read_text())
        refs["records"][0]["file"]["path"] = str(tmp_path / "old-native.pt")
        refs_path.write_text(json.dumps(refs, sort_keys=True) + "\n")
        refs_binding = {"path": str(refs_path), "bytes": refs_path.stat().st_size, "sha256": hashlib.sha256(refs_path.read_bytes()).hexdigest()}
        freeze_path = run / "native/NATIVE-REFERENCES-FROZEN.json"
        freeze = json.loads(freeze_path.read_text())
        freeze["manifest"] = refs_binding
        freeze_path.write_text(json.dumps(freeze, sort_keys=True) + "\n")
        inventory_path = run / "tensor-inventory.json"
        inventory = json.loads(inventory_path.read_text())
        inventory["records"][0]["file"]["path"] = str(tmp_path / "old-native.pt")
        inventory_path.write_text(json.dumps(inventory, sort_keys=True) + "\n")
        result["native_references"] = refs_binding
        for key, path in (
            ("native_references_frozen", freeze_path),
            ("tensor_inventory", inventory_path),
        ):
            result[key] = {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        expected = "native reference row changed"
    result_path.write_text(json.dumps(result, sort_keys=True) + "\n")
    work_path = run / "WORK-COMPLETE.json"
    work = json.loads(work_path.read_text())
    work["result"] = {"path": str(result_path), "bytes": result_path.stat().st_size, "sha256": hashlib.sha256(result_path.read_bytes()).hexdigest()}
    work_path.write_text(json.dumps(work, sort_keys=True) + "\n")
    observed = subprocess.run(
        _remote_command(root, tmp_path, installed), text=True, capture_output=True, check=False
    )
    assert observed.returncode != 0
    assert expected in observed.stderr


def test_main_rejects_metadata_payload_missing_a_closure_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "upload-manifest-v1.json").write_text('{"files": {}}')
    response = SimpleNamespace(stdout=json.dumps({
        "files": {},
        "closure": {"files": {"run-v1/result.json": {"bytes": 1, "sha256": "a" * 64}}},
    }))
    monkeypatch.setattr(collector, "ROOT", tmp_path)
    monkeypatch.setattr(collector.operate, "REMOTE", Path("/remote/evaluation-v1"))
    monkeypatch.setattr(
        collector.operate,
        "transport",
        lambda: SimpleNamespace(_remote_python=lambda *_args, **_kwargs: response),
    )
    with pytest.raises(ValueError, match="metadata transport inventory changed"):
        collector.main()
    assert not (tmp_path / "retrieved-evaluation-v1").exists()


def test_actual_accepted_native_cached_proof_separates_flat_and_batch_digests() -> None:
    measurement = json.loads(
        (
            HERE.parent
            / "olmo-granite-adapter-fit-v1/retrieved-v4/run-v1/evaluation/start-measurements.jsonl"
        ).read_text().splitlines()[0]
    )
    cases = json.loads((HERE / "data-v1/cases-v1.json").read_text())
    indexed = {
        row["id"]: row
        for row in [*cases["training_cases"], *cases["validation_cases"]]
    }
    check = indexed[measurement["case_id"]]["render_checks"]["granite"]["prefix_ids"]
    native = measurement["arms"]["native_cached"]
    proof = native["prefix_proof"]
    consumed = proof["consumed_input_ids"]
    assert proof["input_ids_sha256"] != check["sha256"]
    assert _canonical(consumed) == check["sha256"]
    assert proof["input_ids_sha256"] == _canonical([consumed])
    assert native["prefix_trace"][0]["input_ids_sha256"] == proof["input_ids_sha256"]
