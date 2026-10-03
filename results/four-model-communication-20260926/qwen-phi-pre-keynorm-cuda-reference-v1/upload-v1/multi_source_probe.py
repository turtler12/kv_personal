"""Execution driver for the frozen Qwen native pre-keynorm diagnostic."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import traceback
from typing import Any, Mapping, Sequence


FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
SCHEMA = "qwen-phi-pre-keynorm-cuda-reference-probe-protocol/v1"
RESULT_SCHEMA = "qwen-phi-pre-keynorm-cuda-reference-probe-result/v1"
PRIMARY_MAPPING = [
    1, 1, 2, 2, 7, 7, 8, 8, 9, 9, 9, 22, 22, 22, 22, 23,
    23, 23, 23, 26, 26, 27, 27, 27, 30, 30, 30, 30, 30, 35, 35, 35,
]
CUDA = {
    "device": "cuda:0",
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "protected_pid": 25085,
    "minimum_free_bytes": 50 * 2**30,
    "allocator_limit_bytes": 44 * 2**30,
    "process_ceiling_bytes": 48 * 2**30,
    "host_rss_ceiling_bytes": 64 * 2**30,
}
LOCK = {
    "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
    "device": 64769,
    "inode": 19190451,
}
REMOTE_ROOT = "/home/ubuntu/model-mesh-20260926/qwen-phi-pre-keynorm-cuda-reference-v1"
ARM_ORDER = ("A", "C", "T", "R")
BLOCK_ORDER = ("primary", "anchor")
_ACTIVE_LOCK: Any | None = None


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def canonical(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def check(value: Mapping[str, Any]) -> Path:
    if set(value) != {"path", "bytes", "sha256"}:
        raise ValueError("binding contract changed")
    path = Path(value["path"])
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_size != value["bytes"]
        or digest(path) != value["sha256"]
    ):
        raise ValueError("bound input changed")
    return path


def write(path: Path, value: Mapping[str, Any]) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_protocol(protocol: Mapping[str, Any], path: Path, sha256: str) -> None:
    if digest(path) != sha256 or protocol.get("schema") != SCHEMA:
        raise ValueError("protocol identity changed")
    if set(protocol) != {
        "schema", "worker_id", "output_root", "timeout_seconds", "code", "inputs",
        "cuda", "lock", "splits", "math", "mapping", "source_runtime", "feature_freeze",
        "flags",
    }:
        raise ValueError("protocol keys changed")
    if (
        protocol["worker_id"] != "gh200"
        or protocol["output_root"] != f"{REMOTE_ROOT}/attempt-v1/gh200"
        or protocol["timeout_seconds"] != 900
        or protocol["cuda"] != CUDA
        or protocol["lock"] != LOCK
        or protocol["flags"] != FLAGS
        or protocol["splits"]
        != {"fit": 32, "selection": 32, "validation": 64, "samples_per_document": 8}
        or protocol["mapping"]
        != {"name": "primary_monotone", "source_layers": PRIMARY_MAPPING, "anchor_source_layer": 0}
        or protocol["math"]
        != {
            "ridge_fraction": 0.01,
            "bootstrap_seed": 2026100214,
            "bootstrap_samples": 10000,
            "normalization_scale_floor": 1e-6,
        }
        or protocol["feature_freeze"]
        != {
            "schema": "qwen-phi-pre-keynorm-feature/v1",
            "arm_order": list(ARM_ORDER),
            "block_order": list(BLOCK_ORDER),
            "target_loaded_after_all_features_frozen": True,
        }
        or protocol["source_runtime"]
        != {
            "alias": "qwen3", "model_load_dtype": "float16",
            "execution_dtype": "float16", "attention_implementation": "eager",
            "target_model_loaded": False,
        }
    ):
        raise ValueError("runtime or scientific contract changed")
    expected_code = {
        "PLAN.md", "multi_source_probe.py", "source_rms_capture.py",
        "pre_keynorm_features.py", "pre_keynorm_statistics.py", "probe_math.py",
        "queue_job.py", "mesh_rendering.py",
        "mesh_architectures.py", "roster_runtime.py", "transfer_runtime.py",
    }
    expected_inputs = {
        "cases", "sample_manifest", "sample_physical_completion",
        "sample_independent_acceptance", "source_physical_completion", "frozen_mappings",
        "layer_audit_acceptance", "receiver_completion_acceptance", "roster_manifest",
        "token_alignment_acceptance", "parent_failed", "parity_diagnostic_acceptance",
        "source_rms_plan_approval", "plan_approval", "pre_keynorm_parent_protocol",
        "pre_keynorm_parent_failed",
        "pre_keynorm_parent_failure_closure", "cuda_diagnostic_report",
        "cuda_diagnostic_closure", "cuda_diagnostic_acceptance",
    }
    if set(protocol["code"]) != expected_code or set(protocol["inputs"]) != expected_inputs:
        raise ValueError("bound inventory contract changed")
    for value in (*protocol["code"].values(), *protocol["inputs"].values()):
        check(value)
    frozen = json.loads(check(protocol["inputs"]["frozen_mappings"]).read_text())
    audit = json.loads(check(protocol["inputs"]["layer_audit_acceptance"]).read_text())
    samples = json.loads(check(protocol["inputs"]["sample_physical_completion"]).read_text())
    sample_acceptance = json.loads(check(protocol["inputs"]["sample_independent_acceptance"]).read_text())
    sources = json.loads(check(protocol["inputs"]["source_physical_completion"]).read_text())
    receiver = json.loads(check(protocol["inputs"]["receiver_completion_acceptance"]).read_text())
    token = json.loads(check(protocol["inputs"]["token_alignment_acceptance"]).read_text())
    parent = json.loads(check(protocol["inputs"]["parent_failed"]).read_text())
    diagnostic = json.loads(
        check(protocol["inputs"]["parity_diagnostic_acceptance"]).read_text()
    )
    source_rms_approval = json.loads(
        check(protocol["inputs"]["source_rms_plan_approval"]).read_text()
    )
    approval = json.loads(check(protocol["inputs"]["plan_approval"]).read_text())
    parent_protocol = json.loads(
        check(protocol["inputs"]["pre_keynorm_parent_protocol"]).read_text()
    )
    prekey_failure = json.loads(
        check(protocol["inputs"]["pre_keynorm_parent_failed"]).read_text()
    )
    prekey_closure = json.loads(
        check(protocol["inputs"]["pre_keynorm_parent_failure_closure"]).read_text()
    )
    cuda_report = json.loads(
        check(protocol["inputs"]["cuda_diagnostic_report"]).read_text()
    )
    cuda_closure = json.loads(
        check(protocol["inputs"]["cuda_diagnostic_closure"]).read_text()
    )
    cuda_acceptance = json.loads(
        check(protocol["inputs"]["cuda_diagnostic_acceptance"]).read_text()
    )
    roster = json.loads(check(protocol["inputs"]["roster_manifest"]).read_text())
    if (
        protocol["inputs"]["pre_keynorm_parent_protocol"]["sha256"]
        != "e096e08535e4cad6cc2dd567a079aef29881587399785280fee015e43bd8397d"
        or protocol["inputs"]["pre_keynorm_parent_failed"]["sha256"]
        != "10afb13d50cfa4f5820ae5a9f3abf19e55a866733aa5db32be5a5d474d46aa26"
        or protocol["inputs"]["pre_keynorm_parent_failure_closure"]["sha256"]
        != "5d0af210f10bb5e68ace0eaa2a5536e6050a07ae530be67d555b80a032067cf3"
        or protocol["inputs"]["cuda_diagnostic_report"]["sha256"]
        != "0f4eaf108800ecb0c345f7d637d3e7dd7008335fff875e3f8992d05925b7ea42"
        or protocol["inputs"]["cuda_diagnostic_closure"]["sha256"]
        != "53eddf366d2d344daf09cbeaf8f8c192c6b3d2bebd77bc593622b6c43eb0aff6"
        or protocol["inputs"]["cuda_diagnostic_acceptance"]["sha256"]
        != "093048b618fafc98f72a31929b941e8f09d98792ba4e24f2f932c80f8403a665"
        or protocol["inputs"]["plan_approval"]["sha256"]
        != "0678935df46abc3ff4fb4a191c2f88b102d9e7d114e564b39852e182fbc9d36f"
        or frozen.get("mappings", {}).get("primary_monotone", {}).get("source_by_target")
        != PRIMARY_MAPPING
        or audit.get("verdict") != "PASS_EXECUTION_VALID_DIAGNOSTIC_RESULT"
        or samples.get("verdict") != "PASS_PHYSICAL_AND_LIFECYCLE_CLOSURE"
        or samples.get("sample_files_verified") != 128
        or sample_acceptance.get("verdict") != "ACCEPT_COMPLETE_SUPPORTED_DIAGNOSTIC"
        or sources.get("verdict") != "PASS_FAILED_RUN_ENDPOINT_AND_SOURCE_PHYSICAL_CLOSURE"
        or sources.get("source_entries_verified") != 2112
        or receiver.get("verdict") != "PASS_EXECUTION_VALID_NEGATIVE_SCIENTIFIC_RESULT"
        or token.get("verdict") != "PASS_EXECUTION_VALID_NEGATIVE_SCIENTIFIC_RESULT"
        or parent.get("error_type") not in {"SourceRMSProbeError", "RuntimeError"}
        or "restoration identity exceeds" not in str(parent.get("error", ""))
        or diagnostic.get("verdict") != "PASS_VALID_ONE_CASE_DESCRIPTIVE_DIAGNOSTIC"
        or diagnostic.get("parent_experiment_remains_invalid") is not True
        or source_rms_approval.get("verdict") != "APPROVE_FROZEN_DIAGNOSTIC_PLAN"
        or approval.get("verdict") != "APPROVE"
        or approval.get("plan_sha256")
        != "d21cc5d053d534b20be50ada01c9051d6ee54984954500489565e45b503aba13"
        or parent_protocol.get("schema") != "qwen-phi-pre-keynorm-probe-protocol/v1"
        or prekey_failure.get("error_type") not in {"PreKeyNormFeatureError", "RuntimeError"}
        or "native keynorm" not in str(prekey_failure.get("error", "")).lower()
        or prekey_closure.get("verdict")
        != "PASS_PRESERVED_NATIVE_KEYNORM_FAILURE_AND_PHYSICAL_CLOSURE"
        or cuda_report.get("schema") != "qwen-pre-keynorm-parity-diagnostic/v1"
        or cuda_report.get("fit_performed") is not False
        or cuda_report.get("target_sample_loaded") is not False
        or cuda_closure.get("verdict") != "PASS_ONE_CASE_PHYSICAL_CLOSURE"
        or cuda_acceptance.get("verdict")
        != "PASS_EXECUTION_VALID_DESCRIPTIVE_DIAGNOSTIC"
        or "qwen3" not in roster.get("models", {})
    ):
        raise ValueError("accepted prerequisite evidence changed")


def _load_inputs(protocol: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(check(protocol["inputs"]["cases"]).read_text())
    cases = payload["edges"]["qwen3_to_phi3"]["cases"]
    manifest = json.loads(check(protocol["inputs"]["sample_manifest"]).read_text())
    rows = {row["case_id"]: row for row in manifest["rows"]}
    if len(cases) != 128 or len(rows) != 128 or set(rows) != {case["case_id"] for case in cases}:
        raise ValueError("case/sample inventory changed")
    counts = {
        split: sum(case["audit_split"] == split for case in cases)
        for split in ("fit", "selection", "validation")
    }
    if counts != {"fit": 32, "selection": 32, "validation": 64}:
        raise ValueError("split inventory changed")
    return cases, rows


def _gpu_rows() -> list[dict[str, Any]]:
    completed = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    return [
        {"gpu_uuid": parts[0], "pid": int(parts[1]), "memory_mib": int(parts[2])}
        for line in completed.stdout.splitlines() if line.strip()
        for parts in ([item.strip() for item in line.split(",", 2)],)
    ]


def _admit(protocol: Mapping[str, Any]) -> dict[str, Any]:
    cuda = protocol["cuda"]
    owners = [row for row in _gpu_rows() if row["gpu_uuid"] == cuda["gpu_uuid"]]
    if [row["pid"] for row in owners] != [cuda["protected_pid"]]:
        raise RuntimeError("selected GPU owners changed")
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    free = {
        line.split(",")[0].strip(): int(line.split(",")[1]) * 1024**2
        for line in completed.stdout.splitlines() if line.strip()
    }[cuda["gpu_uuid"]]
    available = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    if free < cuda["minimum_free_bytes"] or available < cuda["host_rss_ceiling_bytes"]:
        raise RuntimeError("probe memory admission failed")
    return {"owners": owners, "free_bytes": free, "host_available_bytes": available}


def _resource(protocol: Mapping[str, Any], torch: Any, stage: str) -> dict[str, Any]:
    cuda = protocol["cuda"]
    owners = [row for row in _gpu_rows() if row["gpu_uuid"] == cuda["gpu_uuid"]]
    pids = {row["pid"] for row in owners}
    if cuda["protected_pid"] not in pids or not pids.issubset({os.getpid(), cuda["protected_pid"]}):
        raise RuntimeError("selected GPU owner isolation changed")
    own = [row for row in owners if row["pid"] == os.getpid()]
    if len(own) != 1:
        raise RuntimeError("probe GPU ownership changed")
    rss = next(
        int(line.split()[1]) * 1024
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith("VmRSS:")
    )
    result: dict[str, Any] = {
        "stage": stage, "owners": owners, "protected_pid_present": True,
        "foreign_owner_present": False, "process_bytes": own[0]["memory_mib"] * 1024**2,
        "host_rss_bytes": rss, "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }
    if (
        result["process_bytes"] > cuda["process_ceiling_bytes"]
        or result["peak_reserved_bytes"] > cuda["allocator_limit_bytes"]
        or result["host_rss_bytes"] > cuda["host_rss_ceiling_bytes"]
    ):
        raise RuntimeError("probe resource ceiling exceeded")
    return result


def _acquire(protocol: Mapping[str, Any]) -> Any:
    lock = Path(protocol["lock"]["path"]).open("r+")
    identity = os.fstat(lock.fileno())
    if (identity.st_dev, identity.st_ino) != (protocol["lock"]["device"], protocol["lock"]["inode"]):
        lock.close()
        raise ValueError("persistent lock identity changed")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


def _identity(record: Mapping[str, Any], accepted: Mapping[str, Any]) -> dict[str, Any]:
    path = Path(record["path"])
    value = path.stat()
    if (
        path.is_symlink() or not stat.S_ISREG(value.st_mode)
        or accepted.get("bytes") != record.get("bytes")
        or accepted.get("sha256") != record.get("sha256")
        or (accepted.get("path") is not None and accepted.get("path") != str(path))
        or value.st_size != record["bytes"] or value.st_dev != accepted.get("device")
        or value.st_ino != accepted.get("inode") or value.st_mtime_ns != accepted.get("mtime_ns")
    ):
        raise ValueError("input stat identity changed")
    return {
        "path": str(path), "bytes": value.st_size, "sha256": record["sha256"],
        "device": value.st_dev, "inode": value.st_ino, "mtime_ns": value.st_mtime_ns,
    }


def _physical_rows(
    protocol: Mapping[str, Any], cases: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    sources = json.loads(check(protocol["inputs"]["source_physical_completion"]).read_text())
    samples = json.loads(check(protocol["inputs"]["sample_physical_completion"]).read_text())
    source_rows = {row["path"]: row for row in sources["source_records"]}
    sample_rows = {row["case_id"]: row for row in samples["samples"]}
    wanted_sources = {case["capture"]["file"]["path"] for case in cases}
    wanted_cases = {case["case_id"] for case in cases}
    if len(source_rows) != 2112 or len(sample_rows) != 128 or not wanted_sources.issubset(source_rows) or wanted_cases != set(sample_rows):
        raise ValueError("accepted physical identity inventory changed")
    return source_rows, sample_rows


def _input_inventory(
    cases: Sequence[Mapping[str, Any]], rows: Mapping[str, Any],
    source_physical: Mapping[str, Any], sample_physical: Mapping[str, Any],
) -> list[dict[str, Any]]:
    return [
        {
            "case_id": case["case_id"],
            "source": _identity(case["capture"]["file"], source_physical[case["capture"]["file"]["path"]]),
            "sample": _identity(rows[case["case_id"]]["sample"], sample_physical[case["case_id"]]),
        }
        for case in cases
    ]


def _checked_render(runtime: Any, case: Mapping[str, Any]) -> dict[str, Any]:
    rendered = runtime.render(case["raw_case"])
    declared = case["source_render"]
    if (
        rendered["prefix_ids"] != declared["prefix_ids"]
        or rendered["geometry"] != declared["geometry"]
    ):
        raise ValueError("fresh source rendering changed")
    return rendered


def _load_target(row: Mapping[str, Any], case: Mapping[str, Any], torch: Any) -> Any:
    sample = torch.load(Path(row["sample"]["path"]), map_location="cpu", weights_only=True)
    if sample["positions"] != row["positions"] or row["probe_positions"] != case["probe_positions"]:
        raise ValueError("sample position inventory changed")
    indices = [row["positions"].index(position) for position in row["probe_positions"]]
    target = sample["target"][:, indices].float().cpu()
    if tuple(target.shape) != (32, 8, 6144) or not bool(torch.isfinite(target).all()):
        raise ValueError("target sample geometry changed")
    return target


def _tensor_sha(value: Any) -> str:
    tensor = value.detach().cpu().contiguous()
    payload = tensor.numpy().tobytes(order="C")
    header = f"{tensor.dtype}|{list(tensor.shape)}".encode()
    return hashlib.sha256(header + b"\0" + payload).hexdigest()


def _plan_sha(plan: Any) -> str:
    return canonical(
        {
            "target_tokens": int(plan.target_tokens),
            "source_tokens": int(plan.source_tokens),
            "target_index": _tensor_sha(plan.target_index),
            "source_index": _tensor_sha(plan.source_index),
            "weight": _tensor_sha(plan.weight),
            "edge_geometry": _tensor_sha(plan.edge_geometry),
        }
    )


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _extract_source_feature(
    runtime: Any,
    case: Mapping[str, Any],
    source_identity: Mapping[str, Any],
    sample_identity: Mapping[str, Any],
    output: Path,
    torch: Any,
    transfer: Any,
    architectures: Any,
    rendering: Any,
    hooks_api: Any,
    features: Any,
) -> dict[str, Any]:
    capture = torch.load(Path(source_identity["path"]), map_location="cpu", weights_only=True)
    if (
        capture["case_id"] != case["case_id"]
        or capture["article_sha256"] != case["article_sha256"]
        or capture["source_geometry"] != case["source_render"]["geometry"]
    ):
        raise ValueError("source capture declaration changed")
    saved = capture["source"].detach().cpu()
    if tuple(saved.shape[:1]) != (36,) or saved.shape[2] != 2048:
        raise ValueError("historical source geometry changed")
    rendered = _checked_render(runtime, case)
    hooks = hooks_api.KeyNormHooks(torch)
    hooks.install(runtime.model)
    try:
        cache = transfer.prefix_cache(runtime, rendered, "source-pre-keynorm-parity")
        fresh = architectures.cache_to_content(cache, runtime.model).detach().cpu()
        captured = hooks.finish()
    finally:
        hooks.close()
    plan = rendering.alignment_plan(
        case["source_render"]["geometry"], case["target_render"]["geometry"], device="cpu"
    )
    extracted = features.extract_features(
        saved,
        fresh,
        captured,
        PRIMARY_MAPPING,
        plan,
        case["source_render"]["geometry"],
        case["probe_positions"],
        native_device=CUDA["device"],
        torch=torch,
    )
    aligned = extracted["aligned_features"].detach().float().cpu().contiguous()
    d = extracted["d"].detach().float().cpu().contiguous()
    if tuple(aligned.shape) != (4, 2, 32, 8, 2048) or tuple(d.shape[:1]) != (36,):
        raise ValueError("pre-keynorm feature geometry changed")
    source_capture_identity_sha = canonical(dict(source_identity))
    if (
        len(runtime.trace) != 1
        or runtime.trace[0].get("input_ids_sha256")
        != canonical([case["source_render"]["prefix_ids"]])
    ):
        raise ValueError("source input-ID trace changed")
    source_input_ids_sha = runtime.trace[0]["input_ids_sha256"]
    payload = {
        "schema": "qwen-phi-pre-keynorm-feature/v1",
        "case_id": case["case_id"],
        "article_sha256": case["article_sha256"],
        "source_input_ids_sha256": source_input_ids_sha,
        "source_capture_identity_sha256": source_capture_identity_sha,
        "epsilon": float(captured.epsilon),
        "arm_order": list(ARM_ORDER),
        "block_order": list(BLOCK_ORDER),
        "d": d,
        "aligned_features": aligned,
    }
    feature_path = output / "probe_features" / f"{case['case_id']}.pt"
    torch.save(payload, feature_path)
    file_binding = binding(feature_path)
    row = {
        "schema": "qwen-phi-pre-keynorm-feature-binding/v1",
        "case_id": case["case_id"],
        "article_sha256": case["article_sha256"],
        "audit_split": case["audit_split"],
        "source_input": dict(source_identity),
        "sample_input": dict(sample_identity),
        "source_input_ids_sha256": source_input_ids_sha,
        "source_capture_identity_sha256": source_capture_identity_sha,
        "source_render_sha256": canonical(case["source_render"]),
        "target_render_sha256": canonical(case["target_render"]),
        "alignment_sha256": _plan_sha(plan),
        "probe_positions_sha256": canonical(case["probe_positions"]),
        "feature_file": file_binding,
        "epsilon": float(captured.epsilon),
        "arm_order": list(ARM_ORDER),
        "block_order": list(BLOCK_ORDER),
        "d": {"shape": list(d.shape), "dtype": str(d.dtype), "sha256": _tensor_sha(d)},
        "aligned_features": {
            "shape": list(aligned.shape), "dtype": str(aligned.dtype),
            "sha256": _tensor_sha(aligned),
        },
        "parity": extracted["parity"],
        "evidence": extracted["evidence"],
        "trace": list(runtime.trace),
    }
    del capture, saved, rendered, cache, fresh, captured, plan, extracted, aligned, d, payload
    return row


def _load_frozen_feature(row: Mapping[str, Any], torch: Any) -> Any:
    payload = torch.load(check(row["feature_file"]), map_location="cpu", weights_only=True)
    if (
        payload.get("schema") != "qwen-phi-pre-keynorm-feature/v1"
        or payload.get("case_id") != row["case_id"]
        or payload.get("article_sha256") != row["article_sha256"]
        or payload.get("source_input_ids_sha256") != row["source_input_ids_sha256"]
        or payload.get("source_capture_identity_sha256")
        != row["source_capture_identity_sha256"]
        or payload.get("arm_order") != list(ARM_ORDER)
        or payload.get("block_order") != list(BLOCK_ORDER)
        or _tensor_sha(payload["d"]) != row["d"]["sha256"]
        or _tensor_sha(payload["aligned_features"]) != row["aligned_features"]["sha256"]
    ):
        raise ValueError("frozen pre-keynorm feature changed")
    return payload["aligned_features"].float().cpu()


def _load_target_after_freeze(
    row: Mapping[str, Any], case: Mapping[str, Any], freeze: Mapping[str, Any], torch: Any
) -> Any:
    if (
        freeze.get("schema") != "qwen-phi-pre-keynorm-source-features-frozen/v1"
        or freeze.get("cases") != 128
        or freeze.get("all_source_guards_passed") is not True
        or freeze.get("target_samples_loaded") is not False
    ):
        raise RuntimeError("source feature freeze must precede target loading")
    return _load_target(row, case, torch)


def _fit_mean_target(fit_target: Any, eval_target: Any, torch: Any) -> dict[str, Any]:
    def channels(value: Any) -> Any:
        if value.ndim == 2 and value.shape[1] % 2 == 0:
            return value.reshape(value.shape[0], 2, value.shape[1] // 2)
        if value.ndim == 3 and value.shape[1] == 2:
            return value
        raise ValueError("target K/V geometry changed")

    fit_value, eval_value = channels(fit_target), channels(eval_target)
    result = {}
    for index, name in enumerate(("k", "v")):
        fit = fit_value[:, index].double()
        evaluate = eval_value[:, index].double()
        delta = evaluate - fit.mean(0, keepdim=True)
        documents = delta.shape[0] // 8
        error = delta.square().reshape(documents, -1).sum(1)
        total = float(error.sum())
        result[name] = {
            "documents": documents,
            "samples_per_document": 8,
            "sse": total,
            "total": total,
            "pooled_r2": 0.0,
            "document_r2": [0.0] * documents,
            "article_macro_r2": 0.0,
        }
    return result


def _normalization_summary(blocks: Sequence[Any], math_module: Any, torch: Any) -> dict[str, Any]:
    _, normalization = math_module.fit_block_normalization(blocks, torch)
    return {
        "widths": list(normalization.widths),
        "means_sha256": [_tensor_sha(value) for value in normalization.means],
        "scales_sha256": [_tensor_sha(value) for value in normalization.scales],
        "minimum_scales": [float(value.min().item()) for value in normalization.scales],
        "maximum_scales": [float(value.max().item()) for value in normalization.scales],
        "scale_floor": 1e-6,
        "fit_only": True,
    }


def _score_layer(
    extracts: Sequence[Mapping[str, Any]],
    cases: Sequence[Mapping[str, Any]],
    layer: int,
    fit_splits: set[str],
    eval_split: str,
    torch: Any,
    math_module: Any,
    *,
    device: str = "cuda:0",
) -> tuple[dict[str, Any], dict[str, Any]]:
    fit = [index for index, case in enumerate(cases) if case["audit_split"] in fit_splits]
    evaluate = [index for index, case in enumerate(cases) if case["audit_split"] == eval_split]

    def blocks(arm: str, indices: Sequence[int]) -> list[Any]:
        arm_index = ARM_ORDER.index(arm)
        return [
            torch.cat(
                [extracts[index]["features"][arm_index, slot, layer] for index in indices]
            ).to(device)
            for slot in range(2)
        ]
    fit_target = torch.cat([extracts[index]["target"][layer] for index in fit]).to(device)
    eval_target = torch.cat([extracts[index]["target"][layer] for index in evaluate]).to(device)
    arm_values = {arm: (blocks(arm, fit), blocks(arm, evaluate)) for arm in ARM_ORDER}
    result: dict[str, Any] = {
        arm: math_module.fit_evaluate_kv(
            fit_blocks,
            eval_blocks,
            fit_target,
            eval_target,
            torch,
            samples_per_document=8,
        )
        for arm, (fit_blocks, eval_blocks) in arm_values.items()
    }
    normalization = {
        arm: _normalization_summary(fit_blocks, math_module, torch)
        for arm, (fit_blocks, _) in arm_values.items()
    }
    result["anchor"] = math_module.fit_evaluate_kv(
        [arm_values["A"][0][1]],
        [arm_values["A"][1][1]],
        fit_target,
        eval_target,
        torch,
        samples_per_document=8,
    )
    normalization["anchor"] = _normalization_summary(
        [arm_values["A"][0][1]], math_module, torch
    )
    result["fit_target_mean"] = _fit_mean_target(fit_target, eval_target, torch)
    del fit_target, eval_target, arm_values
    return result, normalization


def _cleanup_model(torch: Any, roster: Any, runtime: Any | None) -> dict[str, Any]:
    receipt = roster._final_cleanup(torch, runtime)
    if receipt.get("strict_zero") is not True:
        raise RuntimeError("source model cleanup was not strict-zero")
    return receipt


def _cleanup_after_source_failure(
    torch: Any,
    roster: Any,
    runtime: Any | None,
    output: Path,
    primary: BaseException,
    primary_traceback: str,
) -> BaseException | None:
    try:
        cleanup = _cleanup_model(torch, roster, runtime)
        write(output / "source-cleanup.json", cleanup)
        return None
    except BaseException as secondary:
        record = {
            "primary_error_type": type(primary).__name__,
            "primary_error": str(primary),
            "primary_traceback": primary_traceback,
            "cleanup_error_type": type(secondary).__name__,
            "cleanup_error": str(secondary),
            **FLAGS,
        }
        try:
            write(output / "source-cleanup-error.json", record)
        except BaseException:
            pass
        return secondary.with_traceback(None)


def execute(protocol: Mapping[str, Any], protocol_sha256: str) -> dict[str, Any]:
    global _ACTIVE_LOCK
    lock = _acquire(protocol)
    _ACTIVE_LOCK = lock
    admission = _admit(protocol)
    import torch
    import transformers

    torch.set_num_threads(8)
    torch.manual_seed(2026100214)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        protocol["cuda"]["allocator_limit_bytes"] / total_memory
    )
    transfer = importlib.import_module("transfer_runtime")
    roster = importlib.import_module("roster_runtime")
    architectures = importlib.import_module("mesh_architectures")
    rendering = importlib.import_module("mesh_rendering")
    hooks_api = importlib.import_module("source_rms_capture")
    features = importlib.import_module("pre_keynorm_features")
    stats = importlib.import_module("pre_keynorm_statistics")
    math_module = importlib.import_module("probe_math")
    output = Path(protocol["output_root"]) / "run-v1"
    output.mkdir(parents=True, exist_ok=False)
    (output / "probe_features").mkdir()
    write(
        output / "RUN.json",
        {
            "schema": RESULT_SCHEMA,
            "protocol_sha256": protocol_sha256,
            "pid": os.getpid(),
            **FLAGS,
        },
    )
    write(
        output / "admission.json",
        {"schema": "qwen-phi-pre-keynorm-admission/v1", **admission, **FLAGS},
    )
    resources: list[dict[str, Any]] = []
    cases, rows = _load_inputs(protocol)
    source_physical, sample_physical = _physical_rows(protocol, cases)
    before = _input_inventory(cases, rows, source_physical, sample_physical)
    roster_manifest = json.loads(check(protocol["inputs"]["roster_manifest"]).read_text())
    runtime = None
    source_rows: list[dict[str, Any]] = []
    manifest_path = output / "feature-manifest.jsonl"
    try:
        runtime = transfer.SourceRuntime(
            torch,
            transformers,
            rendering,
            roster_manifest,
            "qwen3",
            protocol["cuda"]["device"],
        )
        model_before = roster.parameter_manifest(torch, runtime.model)
        write(output / "model-before.json", model_before)
        resources.append(_resource(protocol, torch, "source-model-loaded"))
        for index, case in enumerate(cases):
            inventory = before[index]
            feature_row = _extract_source_feature(
                    runtime,
                    case,
                    inventory["source"],
                    inventory["sample"],
                    output,
                    torch,
                    transfer,
                    architectures,
                    rendering,
                    hooks_api,
                    features,
                )
            source_rows.append(feature_row)
            _append_jsonl(manifest_path, feature_row)
            gc.collect()
            torch.cuda.empty_cache()
            resources.append(_resource(protocol, torch, f"source-{index + 1}"))
            with (output / "progress.jsonl").open("a") as stream:
                stream.write(
                    json.dumps({"stage": "source", "completed": index + 1, "total": 128})
                    + "\n"
                )
        model_after = roster.parameter_manifest(torch, runtime.model)
        if model_before != model_after:
            raise RuntimeError("frozen source model changed")
        write(output / "model-after.json", model_after)
        write(
            output / "source-parity.json",
            {
                "schema": "qwen-phi-pre-keynorm-source-parity/v1",
                "cases": [
                    {"case_id": row["case_id"], "parity": row["parity"]}
                    for row in source_rows
                ],
                "all_128_passed_before_target_load_or_scoring": True,
                **FLAGS,
            },
        )
        freeze = {
            "schema": "qwen-phi-pre-keynorm-source-features-frozen/v1",
            "protocol_sha256": protocol_sha256,
            "cases": 128,
            "ordered_case_ids": [case["case_id"] for case in cases],
            "feature_manifest": binding(manifest_path),
            "source_parity": binding(output / "source-parity.json"),
            "all_source_guards_passed": True,
            "feature_files_frozen": True,
            "target_samples_loaded": False,
            "scoring_performed": False,
            **FLAGS,
        }
        write(output / "SOURCE-FEATURES-FROZEN.json", freeze)
        resources.append(_resource(protocol, torch, "source-features-frozen"))
    except BaseException as error:
        primary_traceback = traceback.format_exc()
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        cleanup_error = _cleanup_after_source_failure(
            torch, roster, runtime, output, error, primary_traceback
        )
        runtime = None
        if cleanup_error is not None:
            raise error from cleanup_error
        raise
    cleanup = _cleanup_model(torch, roster, runtime)
    runtime = None
    write(output / "source-cleanup.json", cleanup)
    resources.append(_resource(protocol, torch, "source-cleanup"))
    freeze = json.loads((output / "SOURCE-FEATURES-FROZEN.json").read_text())
    extracts = [
        {
            "features": _load_frozen_feature(feature_row, torch),
            "target": _load_target_after_freeze(
                rows[case["case_id"]], case, freeze, torch
            ),
        }
        for case, feature_row in zip(cases, source_rows, strict=True)
    ]

    selection: list[dict[str, Any]] = []
    outer: list[dict[str, Any]] = []
    selection_normalization: list[dict[str, Any]] = []
    outer_normalization: list[dict[str, Any]] = []
    for layer in range(32):
        selected, selected_normalization = _score_layer(
            extracts,
            cases,
            layer,
            {"fit"},
            "selection",
            torch,
            math_module,
        )
        tested, tested_normalization = _score_layer(
            extracts,
            cases,
            layer,
            {"fit", "selection"},
            "validation",
            torch,
            math_module,
        )
        selection.append(selected)
        outer.append(tested)
        selection_normalization.append(selected_normalization)
        outer_normalization.append(tested_normalization)
        gc.collect()
        torch.cuda.empty_cache()
        resources.append(_resource(protocol, torch, f"layer-{layer}"))
    selection_summary = stats.summarize(selection, torch, split="selection")
    outer_summary = stats.summarize(outer, torch, split="outer")
    classification = stats.classify_signal(selection_summary, outer_summary)
    after = _input_inventory(cases, rows, source_physical, sample_physical)
    if before != after:
        raise RuntimeError("bound source or sample identity changed")
    write(
        output / "input-identities.json",
        {
            "schema": "qwen-phi-pre-keynorm-input-identities/v1",
            "before": before,
            "after": after,
            "unchanged": True,
            **FLAGS,
        },
    )
    result = {
        "schema": RESULT_SCHEMA,
        "protocol_sha256": protocol_sha256,
        "cases": 128,
        "selection_layers": selection,
        "outer_layers": outer,
        "selection": selection_summary,
        "outer": outer_summary,
        "classification": classification,
        "fit_normalization": {
            "selection": selection_normalization,
            "outer": outer_normalization,
        },
        "admission": binding(output / "admission.json"),
        "model_before": binding(output / "model-before.json"),
        "model_after": binding(output / "model-after.json"),
        "source_cleanup": binding(output / "source-cleanup.json"),
        "source_parity": binding(output / "source-parity.json"),
        "feature_manifest": binding(manifest_path),
        "source_features_frozen": binding(output / "SOURCE-FEATURES-FROZEN.json"),
        "input_identities": binding(output / "input-identities.json"),
        "resource_observations": resources,
        "source_model_loaded": True,
        "target_model_loaded": False,
        "training_performed": False,
        **FLAGS,
    }
    write(output / "result.json", result)
    del extracts, selection, outer
    gc.collect()
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    final_cleanup = {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
    }
    final_cleanup["strict_zero"] = (
        final_cleanup["allocated_bytes"] == final_cleanup["reserved_bytes"] == 0
    )
    write(output / "cleanup.json", final_cleanup)
    if not final_cleanup["strict_zero"]:
        raise RuntimeError("probe cleanup was not strict-zero")
    write(
        output / "WORK-COMPLETE.json",
        {
            "schema": RESULT_SCHEMA,
            "protocol_sha256": protocol_sha256,
            "result": binding(output / "result.json"),
            "cleanup": binding(output / "cleanup.json"),
            "exit_status": 0,
            **FLAGS,
        },
    )
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    lock.close()
    _ACTIVE_LOCK = None
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    validate_protocol(protocol, args.protocol, args.protocol_sha256)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "cpu_validation_passed": True,
                    "gpu_started": False,
                    "protocol_sha256": args.protocol_sha256,
                }
            )
        )
        return
    try:
        execute(protocol, args.protocol_sha256)
    except BaseException as error:
        formatted = traceback.format_exc()
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        output = Path(protocol["output_root"]) / "run-v1"
        output.mkdir(parents=True, exist_ok=True)
        if not (output / "FAILED.json").exists():
            write(
                output / "FAILED.json",
                {
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": formatted,
                    "protocol_sha256": args.protocol_sha256,
                    **FLAGS,
                },
            )
        torch = __import__("sys").modules.get("torch")
        cleanup_error = None
        try:
            if torch is not None and torch.cuda.is_initialized():
                gc.collect()
                torch.cuda.synchronize()
                torch._C._cuda_clearCublasWorkspaces()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                cleanup = {
                    "allocated_bytes": int(torch.cuda.memory_allocated()),
                    "reserved_bytes": int(torch.cuda.memory_reserved()),
                }
                cleanup["strict_zero"] = (
                    cleanup["allocated_bytes"] == cleanup["reserved_bytes"] == 0
                )
                if not (output / "cleanup.json").exists():
                    write(output / "cleanup.json", cleanup)
        except BaseException as secondary:
            cleanup_error = secondary.with_traceback(None)
        if cleanup_error is not None:
            raise error from cleanup_error
        raise
    finally:
        global _ACTIVE_LOCK
        if _ACTIVE_LOCK is not None:
            fcntl.flock(_ACTIVE_LOCK.fileno(), fcntl.LOCK_UN)
            _ACTIVE_LOCK.close()
            _ACTIVE_LOCK = None


if __name__ == "__main__":
    main()
