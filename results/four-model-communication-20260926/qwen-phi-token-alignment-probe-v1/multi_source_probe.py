"""No-model execution driver for the frozen token-alignment probe."""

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
import sys
import tempfile
import traceback
from typing import Any, Mapping, Sequence


FLAGS = {key: False for key in (
    "quality_certified", "qualification_allowed", "route_qualified",
    "promotion_allowed", "winner_selected",
)}
SCHEMA = "qwen-phi-token-alignment-probe-protocol/v1"
RESULT_SCHEMA = "qwen-phi-token-alignment-probe-result/v1"
PRIMARY_MAPPING = [
    1, 1, 2, 2, 7, 7, 8, 8, 9, 9, 9, 22, 22, 22, 22, 23,
    23, 23, 23, 26, 26, 27, 27, 27, 30, 30, 30, 30, 30, 35, 35, 35,
]
_ACTIVE_LOCK: Any | None = None


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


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
    required = {
        "schema", "worker_id", "output_root", "timeout_seconds", "code", "inputs",
        "cuda", "lock", "splits", "math", "mapping", "flags",
    }
    if set(protocol) != required or protocol["worker_id"] != "gh200" or protocol["flags"] != FLAGS:
        raise ValueError("protocol contract changed")
    if (
        protocol["output_root"]
        != "/home/ubuntu/model-mesh-20260926/qwen-phi-token-alignment-probe-v1/attempt-v1/gh200"
        or protocol["timeout_seconds"] != 900
        or protocol["lock"] != {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        }
        or set(protocol["code"])
        != {
            "PLAN.md", "multi_source_probe.py", "alignment_features.py",
            "alignment_stats.py", "probe_math.py", "queue_job.py", "mesh_rendering.py",
        }
        or set(protocol["inputs"])
        != {
            "cases", "sample_manifest", "sample_physical_completion",
            "sample_independent_acceptance", "source_physical_completion",
            "frozen_mappings", "layer_audit_acceptance", "receiver_completion_acceptance",
        }
    ):
        raise ValueError("runtime or bound inventory contract changed")
    if protocol["splits"] != {
        "fit": 32, "selection": 32, "validation": 64, "samples_per_document": 8,
    }:
        raise ValueError("split contract changed")
    if protocol["math"] != {
        "ridge_fraction": 0.01, "bootstrap_seed": 2026100213,
        "bootstrap_samples": 10000, "mean_gain_minimum": 0.02,
        "positive_layers_minimum": 20,
    }:
        raise ValueError("math contract changed")
    if protocol["mapping"] != {
        "name": "primary_monotone", "source_layers": PRIMARY_MAPPING,
        "anchor_source_layer": 0,
    }:
        raise ValueError("mapping contract changed")
    if protocol["cuda"] != {
        "device": "cuda:0", "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
        "protected_pid": 25085, "minimum_free_bytes": 12 * 2**30,
        "allocator_limit_bytes": 8 * 2**30, "process_ceiling_bytes": 10 * 2**30,
        "host_rss_ceiling_bytes": 32 * 2**30,
    }:
        raise ValueError("resource contract changed")
    for value in protocol["code"].values():
        check(value)
    for value in protocol["inputs"].values():
        check(value)
    frozen = json.loads(check(protocol["inputs"]["frozen_mappings"]).read_text())
    audit = json.loads(check(protocol["inputs"]["layer_audit_acceptance"]).read_text())
    physical = json.loads(check(protocol["inputs"]["sample_physical_completion"]).read_text())
    sample_acceptance = json.loads(
        check(protocol["inputs"]["sample_independent_acceptance"]).read_text()
    )
    source_physical = json.loads(
        check(protocol["inputs"]["source_physical_completion"]).read_text()
    )
    receiver_acceptance = json.loads(
        check(protocol["inputs"]["receiver_completion_acceptance"]).read_text()
    )
    if (
        frozen.get("mappings", {}).get("primary_monotone", {}).get("source_by_target")
        != PRIMARY_MAPPING
        or audit.get("primary_mapping") != PRIMARY_MAPPING
        or audit.get("verdict") != "PASS_EXECUTION_VALID_DIAGNOSTIC_RESULT"
        or physical.get("verdict") != "PASS_PHYSICAL_AND_LIFECYCLE_CLOSURE"
        or physical.get("sample_files_verified") != 128
        or sample_acceptance.get("verdict") != "ACCEPT_COMPLETE_SUPPORTED_DIAGNOSTIC"
        or source_physical.get("verdict")
        != "PASS_FAILED_RUN_ENDPOINT_AND_SOURCE_PHYSICAL_CLOSURE"
        or source_physical.get("source_entries_verified") != 2112
        or receiver_acceptance.get("verdict")
        != "PASS_EXECUTION_VALID_NEGATIVE_SCIENTIFIC_RESULT"
    ):
        raise ValueError("accepted prerequisite evidence changed")


def _load_inputs(protocol: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(check(protocol["inputs"]["cases"]).read_text())
    edge = payload["edges"]["qwen3_to_phi3"]
    cases = edge["cases"]
    manifest = json.loads(check(protocol["inputs"]["sample_manifest"]).read_text())
    rows = {row["case_id"]: row for row in manifest["rows"]}
    if (
        len(cases) != 128
        or len(rows) != 128
        or set(rows) != {case["case_id"] for case in cases}
        or protocol["mapping"]["source_layers"] != PRIMARY_MAPPING
    ):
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
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
         "--format=csv,noheader,nounits"],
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
    result = {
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
        path.is_symlink()
        or not stat.S_ISREG(value.st_mode)
        or accepted.get("bytes") != record.get("bytes")
        or accepted.get("sha256") != record.get("sha256")
        or (accepted.get("path") is not None and accepted.get("path") != str(path))
        or value.st_size != record["bytes"]
        or value.st_dev != accepted.get("device")
        or value.st_ino != accepted.get("inode")
        or value.st_mtime_ns != accepted.get("mtime_ns")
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
    if (
        len(source_rows) != 2112
        or len(sample_rows) != 128
        or not wanted_sources.issubset(source_rows)
        or wanted_cases != set(sample_rows)
    ):
        raise ValueError("accepted physical identity inventory changed")
    return source_rows, sample_rows


def _input_inventory(
    cases: Sequence[Mapping[str, Any]],
    rows: Mapping[str, Any],
    source_physical: Mapping[str, Any],
    sample_physical: Mapping[str, Any],
) -> list[dict[str, Any]]:
    return [
        {
            "case_id": case["case_id"],
            "source": _identity(
                case["capture"]["file"], source_physical[case["capture"]["file"]["path"]]
            ),
            "sample": _identity(
                rows[case["case_id"]]["sample"], sample_physical[case["case_id"]]
            ),
        }
        for case in cases
    ]


def _choices(cases: Sequence[Mapping[str, Any]], features: Any) -> dict[str, Any]:
    values = []
    for case in cases:
        receipt = features.shared_endpoint_indices(
            case["source_render"]["geometry"], case["target_render"]["geometry"],
            case["probe_positions"],
        )
        values.append({"case_id": case["case_id"], "audit_split": case["audit_split"], **receipt})
    return {
        "schema": "qwen-phi-token-alignment-choices/v1",
        "created_before_target_load": True,
        "mapping": PRIMARY_MAPPING,
        "cases": values,
        **FLAGS,
    }


def _choice_matches(predeclared: Mapping[str, Any], observed: Mapping[str, Any]) -> bool:
    core = {
        "target_positions", "target_ends", "source_indices", "selected_shared_ends",
        "fallback", "duplicate_selections", "unique_source_count", "selection_sha256",
    }
    return set(predeclared) == {"case_id", "audit_split", *core} and all(
        observed.get(key) == predeclared[key] for key in core
    )


def _extract_case(
    case: Mapping[str, Any], row: Mapping[str, Any], torch: Any, rendering: Any, features: Any,
    source_physical: Mapping[str, Any], sample_physical: Mapping[str, Any],
    *, device: str = "cuda:0",
) -> dict[str, Any]:
    source_path = Path(_identity(case["capture"]["file"], source_physical)["path"])
    sample_path = Path(_identity(row["sample"], sample_physical)["path"])
    capture = torch.load(source_path, map_location="cpu", weights_only=True)
    if (
        capture["case_id"] != case["case_id"]
        or capture["article_sha256"] != case["article_sha256"]
        or capture["source_geometry"] != case["source_render"]["geometry"]
    ):
        raise ValueError("source capture declaration changed")
    sample = torch.load(sample_path, map_location="cpu", weights_only=True)
    if sample["positions"] != row["positions"] or row["probe_positions"] != case["probe_positions"]:
        raise ValueError("sample position inventory changed")
    indices = [row["positions"].index(position) for position in row["probe_positions"]]
    target = sample["target"][:, indices].to(device, dtype=torch.float32)
    source = capture["source"].to(device, dtype=torch.float32)
    plan = rendering.alignment_plan(
        case["source_render"]["geometry"], case["target_render"]["geometry"], device=device
    )
    extracted = features.extract_alignment_features(
        source, PRIMARY_MAPPING, plan, case["source_render"]["geometry"],
        case["target_render"]["geometry"], case["probe_positions"], torch=torch,
    )
    result = {
        arm: tuple(block.detach().cpu() for block in extracted[arm])
        for arm in ("baseline", "treatment", "rotated_treatment")
    }
    result["target"] = target.detach().cpu()
    result["selection"] = extracted["selection"]
    del source, target, plan, capture, sample, extracted
    return result


def _fit_mean(fit_target: Any, eval_target: Any, torch: Any) -> dict[str, Any]:
    def channels(value: Any) -> Any:
        if value.ndim == 3 and value.shape[1] == 2:
            return value
        if value.ndim == 2 and value.shape[1] % 2 == 0:
            return value.reshape(value.shape[0], 2, value.shape[1] // 2)
        raise ValueError("target K/V geometry changed")

    fit_target = channels(fit_target)
    eval_target = channels(eval_target)
    result = {}
    for channel in range(2):
        fit = fit_target[:, channel].to(dtype=torch.float64)
        evaluate = eval_target[:, channel].to(dtype=torch.float64)
        delta = evaluate - fit.mean(0, keepdim=True)
        error = delta.square().reshape(-1, 8 * delta.shape[-1]).sum(1)
        result[("k", "v")[channel]] = {
            "document_r2": [0.0] * int(error.numel()), "article_macro_r2": 0.0,
            "pooled_r2": 0.0, "sse": float(error.sum()), "total": float(error.sum()),
        }
    return result


def _score_layer(
    extracts: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]], layer: int,
    fit_splits: set[str], eval_split: str, torch: Any, math_module: Any,
    *, device: str = "cuda:0",
) -> dict[str, Any]:
    fit = [i for i, case in enumerate(cases) if case["audit_split"] in fit_splits]
    evaluate = [i for i, case in enumerate(cases) if case["audit_split"] == eval_split]

    def blocks(arm: str, indices: Sequence[int]) -> list[Any]:
        return [
            torch.cat([extracts[index][arm][slot][layer] for index in indices]).to(device)
            for slot in range(2)
        ]

    fit_target = torch.cat([extracts[index]["target"][layer] for index in fit]).to(device)
    eval_target = torch.cat([extracts[index]["target"][layer] for index in evaluate]).to(device)
    baseline_fit, baseline_eval = blocks("baseline", fit), blocks("baseline", evaluate)
    treatment_fit, treatment_eval = blocks("treatment", fit), blocks("treatment", evaluate)
    rotated_fit, rotated_eval = blocks("rotated_treatment", fit), blocks("rotated_treatment", evaluate)
    result = {
        "baseline": math_module.fit_evaluate_kv(
            baseline_fit, baseline_eval, fit_target, eval_target, torch, samples_per_document=8
        ),
        "treatment": math_module.fit_evaluate_kv(
            treatment_fit, treatment_eval, fit_target, eval_target, torch, samples_per_document=8
        ),
        "anchor": math_module.fit_evaluate_kv(
            [baseline_fit[1]], [baseline_eval[1]], fit_target, eval_target, torch,
            samples_per_document=8,
        ),
        "within_document_rotation": math_module.fit_evaluate_kv(
            rotated_fit, rotated_eval, fit_target, eval_target, torch, samples_per_document=8
        ),
        "fit_mean_control": _fit_mean(fit_target, eval_target, torch),
    }
    del baseline_fit, baseline_eval, treatment_fit, treatment_eval, rotated_fit, rotated_eval
    del fit_target, eval_target
    return result


def execute(protocol: Mapping[str, Any], protocol_sha256: str) -> dict[str, Any]:
    global _ACTIVE_LOCK
    lock = _acquire(protocol)
    _ACTIVE_LOCK = lock
    admission = _admit(protocol)
    import torch
    torch.set_num_threads(8)
    torch.manual_seed(2026100213)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(protocol["cuda"]["allocator_limit_bytes"] / total_memory)
    features = importlib.import_module("alignment_features")
    stats = importlib.import_module("alignment_stats")
    rendering = importlib.import_module("mesh_rendering")
    math_module = importlib.import_module("probe_math")
    output = Path(protocol["output_root"]) / "run-v1"
    output.mkdir(parents=True, exist_ok=False)
    write(output / "RUN.json", {
        "schema": RESULT_SCHEMA, "protocol_sha256": protocol_sha256, "pid": os.getpid(), **FLAGS,
    })
    write(output / "admission.json", {**admission, **FLAGS})
    resources = [_resource(protocol, torch, "configured")]
    cases, rows = _load_inputs(protocol)
    source_physical, sample_physical = _physical_rows(protocol, cases)
    before = _input_inventory(cases, rows, source_physical, sample_physical)
    choices = _choices(cases, features)
    write(output / "alignment-choices.json", choices)
    extracts = []
    for index, case in enumerate(cases):
        extracted = _extract_case(
            case, rows[case["case_id"]], torch, rendering, features,
            source_physical[case["capture"]["file"]["path"]],
            sample_physical[case["case_id"]],
        )
        if not _choice_matches(choices["cases"][index], extracted["selection"]):
            raise ValueError("target-blind alignment choice changed during extraction")
        extracts.append(extracted)
        gc.collect()
        torch.cuda.empty_cache()
        with (output / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps({"stage": "extraction", "completed": index + 1, "total": 128}) + "\n")
        resources.append(_resource(protocol, torch, f"extraction-{index + 1}"))
    selection, outer = [], []
    for layer in range(32):
        selection.append(_score_layer(extracts, cases, layer, {"fit"}, "selection", torch, math_module))
        outer.append(_score_layer(
            extracts, cases, layer, {"fit", "selection"}, "validation", torch, math_module
        ))
        gc.collect()
        torch.cuda.empty_cache()
        resources.append(_resource(protocol, torch, f"layer-{layer}"))
    selection_summary = stats.summarize_split(
        [row["baseline"] for row in selection],
        [row["treatment"] for row in selection],
        torch,
        split="selection",
        expected_documents=32,
        seed=2026100213,
        samples=10000,
    )
    outer_summary = stats.summarize_split(
        [row["baseline"] for row in outer],
        [row["treatment"] for row in outer],
        torch,
        split="outer",
        expected_documents=64,
        seed=2026100213,
        samples=10000,
    )
    classification = stats.classify_signal(selection_summary, outer_summary)
    after = _input_inventory(cases, rows, source_physical, sample_physical)
    if before != after:
        raise RuntimeError("bound source or sample identity changed")
    inputs = {"before": before, "after": after, "unchanged": True}
    write(output / "input-identities.json", {**inputs, **FLAGS})
    result = {
        "schema": RESULT_SCHEMA, "protocol_sha256": protocol_sha256, "cases": 128,
        "selection_layers": selection, "outer_layers": outer,
        "selection": selection_summary, "outer": outer_summary,
        "classification": classification,
        "admission": binding(output / "admission.json"),
        "alignment_choices": binding(output / "alignment-choices.json"),
        "extraction_alignment_evidence": [
            {"case_id": case["case_id"], **extract["selection"]}
            for case, extract in zip(cases, extracts, strict=True)
        ],
        "input_identities": binding(output / "input-identities.json"),
        "resource_observations": resources, "model_loaded": False,
        "training_performed": False, **FLAGS,
    }
    write(output / "result.json", result)
    del extracts, selection, outer
    gc.collect()
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    cleanup = {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
    }
    cleanup["strict_zero"] = cleanup["allocated_bytes"] == cleanup["reserved_bytes"] == 0
    write(output / "cleanup.json", cleanup)
    if not cleanup["strict_zero"]:
        raise RuntimeError("probe cleanup was not strict-zero")
    write(output / "WORK-COMPLETE.json", {
        "schema": RESULT_SCHEMA, "protocol_sha256": protocol_sha256,
        "result": binding(output / "result.json"), "cleanup": binding(output / "cleanup.json"),
        "exit_status": 0, **FLAGS,
    })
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
        print(json.dumps({
            "cpu_validation_passed": True, "gpu_started": False,
            "protocol_sha256": args.protocol_sha256,
        }))
        return
    try:
        execute(protocol, args.protocol_sha256)
    except BaseException as error:
        formatted = traceback.format_exc()
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        output = Path(protocol["output_root"]) / "run-v1"
        output.mkdir(parents=True, exist_ok=True)
        failure = {
            "error_type": type(error).__name__, "error": str(error), "traceback": formatted,
            "protocol_sha256": args.protocol_sha256, **FLAGS,
        }
        if not (output / "FAILED.json").exists():
            write(output / "FAILED.json", failure)
        torch = sys.modules.get("torch")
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
