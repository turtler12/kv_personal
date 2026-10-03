"""No-model execution driver for the frozen latent bottleneck probe."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from collections.abc import Sequence
from typing import Any, Mapping

FLAGS = {key: False for key in ("quality_certified", "qualification_allowed",
    "route_qualified", "promotion_allowed", "winner_selected")}
SCHEMA = "qwen-phi-latent-bottleneck-probe-protocol/v1"
RESULT_SCHEMA = "qwen-phi-latent-bottleneck-probe-result/v1"
_ACTIVE_LOCK: Any | None = None


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 << 20):
            value.update(block)
    return value.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def check(value: Mapping[str, Any]) -> Path:
    if set(value) != {"path", "bytes", "sha256"}:
        raise ValueError("binding contract changed")
    path = Path(value["path"])
    if not path.is_file() or path.stat().st_size != value["bytes"] or digest(path) != value["sha256"]:
        raise ValueError("bound input changed")
    return path


def write(path: Path, value: Mapping[str, Any]) -> None:
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def validate_protocol(protocol: Mapping[str, Any], protocol_path: Path, sha256: str) -> None:
    if digest(protocol_path) != sha256 or protocol.get("schema") != SCHEMA:
        raise ValueError("protocol identity changed")
    required = {"schema", "worker_id", "output_root", "timeout_seconds", "code", "inputs",
                "cuda", "lock", "splits", "math", "flags"}
    if set(protocol) != required or protocol["worker_id"] != "gh200" or protocol["flags"] != FLAGS:
        raise ValueError("protocol contract changed")
    if protocol["splits"] != {"fit": 32, "selection": 32, "validation": 64,
                              "samples_per_document": 8}:
        raise ValueError("split contract changed")
    if protocol["math"] != {"ridge_fraction": 0.01, "bootstrap_seed": 2026100209,
                             "bootstrap_samples": 10000, "projection_seed": 2026100210,
                             "projection_rank": 256}:
        raise ValueError("math contract changed")
    cuda = protocol["cuda"]
    if cuda != {"device": "cuda:0", "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
                "protected_pid": 25085, "minimum_free_bytes": 12 * 2**30,
                "allocator_limit_bytes": 8 * 2**30, "process_ceiling_bytes": 10 * 2**30,
                "host_rss_ceiling_bytes": 32 * 2**30}:
        raise ValueError("resource contract changed")
    for value in protocol["code"].values():
        check(value)
    for value in protocol["inputs"].values():
        check(value)


def _load_inputs(protocol: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cases_payload = json.loads(check(protocol["inputs"]["cases"]).read_text())
    cases = cases_payload["edges"]["qwen3_to_phi3"]["cases"]
    manifest = json.loads(check(protocol["inputs"]["sample_manifest"]).read_text())
    rows = {row["case_id"]: row for row in manifest["rows"]}
    if len(cases) != 128 or len(rows) != 128 or set(rows) != {case["case_id"] for case in cases}:
        raise ValueError("case/sample inventory changed")
    expected = {"fit": 32, "selection": 32, "validation": 64}
    counts = {key: sum(case["audit_split"] == key for case in cases) for key in expected}
    if counts != expected:
        raise ValueError("split inventory changed")
    return cases, rows


def _gpu_rows() -> list[dict[str, Any]]:
    completed = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True, timeout=15,
    )
    return [{"gpu_uuid": parts[0], "pid": int(parts[1]), "memory_mib": int(parts[2])}
            for line in completed.stdout.splitlines() if line.strip()
            for parts in ([item.strip() for item in line.split(",", 2)],)]


def _admit(protocol: Mapping[str, Any]) -> dict[str, Any]:
    cuda = protocol["cuda"]
    rows = [row for row in _gpu_rows() if row["gpu_uuid"] == cuda["gpu_uuid"]]
    if [row["pid"] for row in rows] != [cuda["protected_pid"]]:
        raise RuntimeError("selected GPU owners changed")
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15,
    )
    free = {line.split(",")[0].strip(): int(line.split(",")[1]) * 1024**2
            for line in completed.stdout.splitlines() if line.strip()}[cuda["gpu_uuid"]]
    available = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    if free < cuda["minimum_free_bytes"] or available < cuda["host_rss_ceiling_bytes"]:
        raise RuntimeError("probe memory admission failed")
    return {"owners": rows, "free_bytes": free, "host_available_bytes": available}


def _resource(protocol: Mapping[str, Any], torch: Any, stage: str) -> dict[str, Any]:
    cuda = protocol["cuda"]
    owners = [row for row in _gpu_rows() if row["gpu_uuid"] == cuda["gpu_uuid"]]
    owner_pids = {row["pid"] for row in owners}
    if cuda["protected_pid"] not in owner_pids or not owner_pids.issubset(
        {os.getpid(), cuda["protected_pid"]}
    ):
        raise RuntimeError("selected GPU owner isolation changed")
    own = [row for row in owners if row["pid"] == os.getpid()]
    if len(own) != 1:
        raise RuntimeError("probe GPU ownership changed")
    rss = next(int(line.split()[1]) * 1024 for line in Path("/proc/self/status").read_text().splitlines()
               if line.startswith("VmRSS:"))
    result = {"stage": stage, "owners": owners,
              "protected_pid_present": True,
              "foreign_owner_present": False,
              "process_bytes": own[0]["memory_mib"] * 1024**2,
              "host_rss_bytes": rss, "allocated_bytes": int(torch.cuda.memory_allocated()),
              "reserved_bytes": int(torch.cuda.memory_reserved()),
              "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}
    if (result["process_bytes"] > cuda["process_ceiling_bytes"]
            or result["peak_reserved_bytes"] > cuda["allocator_limit_bytes"]
            or result["host_rss_bytes"] > cuda["host_rss_ceiling_bytes"]):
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


def _load_adapter(protocol: Mapping[str, Any], torch: Any) -> Any:
    multi = importlib.import_module("multisource_adapter")
    endpoint = json.loads(check(protocol["inputs"]["endpoint_record"]).read_text())
    checkpoint = check(endpoint["checkpoint"])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("schema") != endpoint["schema"] or saved.get("state_dict") is None:
        raise ValueError("endpoint payload changed")
    adapter = multi.MultisourcePositionAwareAdapter(**endpoint["dimensions"]).to("cuda:0")
    adapter.load_state_dict(saved["state_dict"], strict=True)
    return adapter.eval().requires_grad_(False)


def _case_extract(case: Mapping[str, Any], row: Mapping[str, Any], adapter: Any,
                  torch: Any, rendering: Any, extraction: Any) -> dict[str, Any]:
    capture_path = check(case["capture"]["file"])
    capture = torch.load(capture_path, map_location="cpu", weights_only=True)
    if (capture["case_id"] != case["case_id"] or capture["article_sha256"] != case["article_sha256"]
            or capture["source_geometry"] != case["source_render"]["geometry"]):
        raise ValueError("source capture declaration changed")
    sample = torch.load(check(row["sample"]), map_location="cpu", weights_only=True)
    if sample["positions"] != row["positions"] or row["probe_positions"] != case["probe_positions"]:
        raise ValueError("sample position inventory changed")
    indices = [row["positions"].index(position) for position in row["probe_positions"]]
    target = sample["target"][:, indices].to("cuda:0", dtype=torch.float32)
    source = capture["source"].to("cuda:0", dtype=torch.float32)
    plan = rendering.alignment_plan(case["source_render"]["geometry"],
                                    case["target_render"]["geometry"], device="cuda:0")
    result = extraction.extract_case(adapter, source, plan, row["probe_positions"], target,
                                     torch=torch)
    del source, target, plan, capture, sample
    return result


def _rows(extracts: list[dict[str, Any]], case_indices: list[int], layer: int,
          extraction: Any, torch: Any) -> tuple[list[Any], Any, Any, Any]:
    blocks_by_case = [extraction.layer_blocks(extracts[index], layer) for index in case_indices]
    width = len(blocks_by_case[0])
    blocks = [torch.cat([case[slot] for case in blocks_by_case]).to("cuda:0") for slot in range(width)]
    latent = torch.cat([extracts[index]["latent"][layer] for index in case_indices]).to("cuda:0")
    target = torch.cat([extracts[index]["target"][layer] for index in case_indices]).to("cuda:0")
    geometry = [torch.cat([extracts[index]["geometry_primary"][layer] for index in case_indices]).to("cuda:0"),
                torch.cat([extracts[index]["geometry_anchor"][layer] for index in case_indices]).to("cuda:0")]
    targets = tuple(extracts[0]["companion_targets"])
    if layer in targets:
        geometry.append(torch.cat([extracts[index]["geometry_companion"][targets.index(layer)]
                                   for index in case_indices]).to("cuda:0"))
    return blocks, latent, target, geometry


def _rotate_nonanchor(blocks: list[Any], samples_per_document: int, torch: Any) -> list[Any]:
    """Rotate non-anchor blocks within each document; preserve the anchor exactly."""

    if len(blocks) not in (2, 3) or blocks[0].shape[0] % samples_per_document:
        raise ValueError("rotation block inventory changed")
    index = torch.arange(blocks[0].shape[0], device=blocks[0].device)
    index = index.reshape(-1, samples_per_document).roll(-1, dims=1).reshape(-1)
    result = [blocks[0][index], blocks[1]]
    if len(blocks) == 3:
        result.append(blocks[2][index])
    return result


def _fit_mean_control(fit_target: Any, eval_target: Any, torch: Any) -> dict[str, Any]:
    width = fit_target.shape[1] // 2
    result: dict[str, Any] = {}
    for name, start in (("k", 0), ("v", width)):
        fit = fit_target[:, start:start + width].to(dtype=torch.float64)
        evaluate = eval_target[:, start:start + width].to(dtype=torch.float64)
        mean = fit.mean(0, keepdim=True)
        centered = evaluate - mean
        documents = centered.shape[0] // 8
        error = centered.square().reshape(documents, -1).sum(1)
        # The FIT-mean prediction is the denominator baseline by construction.
        result[name] = {"documents": documents, "sse": float(error.sum().item()),
                        "total": float(error.sum().item()), "pooled_r2": 0.0,
                        "article_macro_r2": 0.0}
    return result


def _score_layer(extracts: list[dict[str, Any]], cases: Sequence[Mapping[str, Any]], layer: int,
                 fit_splits: set[str], eval_split: str, torch: Any, extraction: Any,
                 math_module: Any, projection_full: Any) -> dict[str, Any]:
    fit = [i for i, case in enumerate(cases) if case["audit_split"] in fit_splits]
    evaluate = [i for i, case in enumerate(cases) if case["audit_split"] == eval_split]
    fit_blocks, fit_latent, fit_target, fit_geometry = _rows(extracts, fit, layer, extraction, torch)
    eval_blocks, eval_latent, eval_target, eval_geometry = _rows(extracts, evaluate, layer, extraction, torch)
    projection = projection_full[:sum(x.shape[1] for x in fit_blocks)]
    rotated_fit = _rotate_nonanchor(fit_blocks, 8, torch)
    rotated_eval = _rotate_nonanchor(eval_blocks, 8, torch)
    result = {
        "latent": math_module.fit_evaluate_kv([fit_latent], [eval_latent], fit_target, eval_target,
                                               torch, samples_per_document=8),
        "uncompressed": math_module.fit_evaluate_kv(fit_blocks, eval_blocks, fit_target, eval_target,
                                                     torch, samples_per_document=8),
        "anchor": math_module.fit_evaluate_kv([fit_blocks[1]], [eval_blocks[1]], fit_target,
                                               eval_target, torch, samples_per_document=8),
        "projected": math_module.fit_evaluate_kv(fit_blocks, eval_blocks, fit_target, eval_target,
                                                  torch, samples_per_document=8,
                                                  projection=projection.to("cuda:0")),
        "within_document_rotation": math_module.fit_evaluate_kv(
            rotated_fit, rotated_eval, fit_target, eval_target, torch, samples_per_document=8
        ),
        "geometry_moment_uncompressed": math_module.fit_evaluate_kv(
            fit_geometry, eval_geometry, fit_target, eval_target, torch, samples_per_document=8),
        "fit_mean_control": _fit_mean_control(fit_target, eval_target, torch),
    }
    del fit_blocks, eval_blocks, fit_latent, eval_latent, fit_target, eval_target
    del fit_geometry, eval_geometry, projection
    return result


def execute(protocol: Mapping[str, Any], protocol_sha256: str) -> dict[str, Any]:
    global _ACTIVE_LOCK
    lock = _acquire(protocol)
    _ACTIVE_LOCK = lock
    admission = _admit(protocol)
    import torch
    torch.set_num_threads(8)
    torch.manual_seed(2026100210)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        protocol["cuda"]["allocator_limit_bytes"] / total_memory
    )
    extraction = importlib.import_module("feature_extraction")
    rendering = importlib.import_module("mesh_rendering")
    math_module = importlib.import_module("probe_math")
    # Frozen target-blind sensitivity is created before any target sample is loaded.
    projection_full = math_module.fixed_gaussian_projection(6144, torch=torch)
    projection_sha256 = hashlib.sha256(
        projection_full.contiguous().numpy().tobytes()
    ).hexdigest()
    output = Path(protocol["output_root"]) / "run-v1"
    output.mkdir(parents=True, exist_ok=False)
    write(output / "RUN.json", {"schema": RESULT_SCHEMA, "protocol_sha256": protocol_sha256,
                                 "pid": os.getpid(), **FLAGS})
    write(output / "admission.json", {**admission, **FLAGS})
    resource_rows = [_resource(protocol, torch, "configured")]
    cases, rows = _load_inputs(protocol)
    adapter = _load_adapter(protocol, torch)
    extracts = []
    for index, case in enumerate(cases):
        extracts.append(_case_extract(case, rows[case["case_id"]], adapter, torch, rendering, extraction))
        gc.collect()
        torch.cuda.empty_cache()
        with (output / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps({"stage": "extraction", "completed": index + 1, "total": 128}) + "\n")
        resource_rows.append(_resource(protocol, torch, f"extraction-{index + 1}"))
    del adapter
    selection, outer = [], []
    for layer in range(32):
        selection.append(_score_layer(extracts, cases, layer, {"fit"}, "selection", torch,
                                      extraction, math_module, projection_full))
        outer.append(_score_layer(extracts, cases, layer, {"fit", "selection"}, "validation",
                                  torch, extraction, math_module, projection_full))
        gc.collect()
        torch.cuda.empty_cache()
        resource_rows.append(_resource(protocol, torch, f"layer-{layer}"))
    # Gate input is article-level deltas. The math output retains article vectors.
    treated = tuple(importlib.import_module("multisource_adapter").TREATED)
    def deltas(records: list[dict[str, Any]], channel: str) -> Any:
        return torch.tensor([[records[layer]["uncompressed"]["eval"][channel]["document_r2"][doc]
                              - records[layer]["latent"]["eval"][channel]["document_r2"][doc]
                              for layer in treated] for doc in range(len(records[0]["latent"]["eval"][channel]["document_r2"]))],
                            dtype=torch.float64)
    classification = math_module.classify_signal(deltas(selection, "k"), deltas(selection, "v"),
                                                   deltas(outer, "k"), deltas(outer, "v"), torch)
    result = {"schema": RESULT_SCHEMA, "protocol_sha256": protocol_sha256,
              "cases": 128, "selection": selection, "outer": outer,
              "classification": classification, "training_performed": False,
              "model_loaded": False, "projection": {"seed": 2026100210,
              "shape": [6144, 256], "dtype": "torch.float64", "sha256": projection_sha256,
              "created_before_target_load": True},
              "resource_observations": resource_rows, **FLAGS}
    write(output / "result.json", result)
    del extracts, selection, outer, projection_full
    gc.collect()
    torch.cuda.synchronize()
    torch._C._cuda_clearCublasWorkspaces()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    cleanup = {"allocated_bytes": torch.cuda.memory_allocated(),
               "reserved_bytes": torch.cuda.memory_reserved()}
    cleanup["strict_zero"] = cleanup["allocated_bytes"] == cleanup["reserved_bytes"] == 0
    write(output / "cleanup.json", cleanup)
    if not cleanup["strict_zero"]:
        raise RuntimeError("probe cleanup was not strict-zero")
    work = {"schema": RESULT_SCHEMA, "protocol_sha256": protocol_sha256,
            "result": binding(output / "result.json"), "cleanup": binding(output / "cleanup.json"),
            "exit_status": 0, **FLAGS}
    write(output / "WORK-COMPLETE.json", work)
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
        print(json.dumps({"valid": True, "cuda_initialized": False}))
        return
    try:
        execute(protocol, args.protocol_sha256)
    except BaseException as error:
        formatted = traceback.format_exc()
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        output = Path(protocol["output_root"]) / "run-v1"
        output.mkdir(parents=True, exist_ok=True)
        failure = {"error_type": type(error).__name__, "error": str(error),
                   "traceback": formatted, "protocol_sha256": args.protocol_sha256,
                   **FLAGS}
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
                cleanup = {"allocated_bytes": int(torch.cuda.memory_allocated()),
                           "reserved_bytes": int(torch.cuda.memory_reserved())}
                cleanup["strict_zero"] = (
                    not cleanup["allocated_bytes"] and not cleanup["reserved_bytes"]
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
