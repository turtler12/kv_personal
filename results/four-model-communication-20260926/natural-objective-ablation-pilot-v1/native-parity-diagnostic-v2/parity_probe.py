"""Exact-repeat diagnostic for one frozen Phi native full/cached parity failure."""
# pyright: reportMissingImports=false
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import traceback
from typing import Any, Mapping, Sequence

_HERE = Path(__file__).resolve().parent
if not (_HERE / "resource_guard.py").is_file():
    sys.path.insert(0, str(_HERE.parent / "native-parity-diagnostic-v1" / "upload-v1"))
guard = importlib.import_module("resource_guard")


SCHEMA = "natural-objective-ablation-native-parity-diagnostic/v2"
RESULT_SCHEMA = "natural-objective-ablation-native-parity-diagnostic-result/v2"
CASE_ID = "wikitext-train-ca15696364a5ca41a975a63b"
ARTICLE_SHA256 = "ca15696364a5ca41a975a63b7045aeaf4e7be30275a5897cf2e4ece896140522"
MODEL_ARTIFACT_SHA256 = "87855ca9e38e9ceb2dc675505d4b4f2cdef80f6972b4e8e64e10f4211f8d0e89"
REPEAT_COUNT = 3
CODE_FILES = {
    "probe": "parity_probe.py",
    "base_driver": "base_driver.py",
    "transfer_runtime": "transfer_runtime.py",
    "scoring": "continuation_scoring.py",
    "roster_runtime": "roster_runtime.py",
    "resource_guard": "resource_guard.py",
    "mesh_rendering": "mesh_rendering.py",
    "mesh_architectures": "mesh_architectures.py",
}
EXPECTED_FAILURE_FRAGMENT = (
    "native cached parity failed: wikitext-train-ca15696364a5ca41a975a63b: "
    "{'maximum_abs_logit_delta': 0.000141143798828125, 'exact_argmax': False, "
    "'maximum_abs_nll_delta': 4.76837158203125e-07, 'kl': "
    "1.0416599138807214e-08, 'passed': False}"
)
EXPECTED_V1_PACKAGING_FAILURE = "No module named 'mesh_architectures'"
EXPECTED_CUDA = {
    "device": "cuda:0", "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "protected_pid": 25085, **guard.LIMITS,
}
EXPECTED_LOCK = {
    "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
    "device": 64769, "inode": 19190451,
}
EXPECTED_OUTPUT = (
    "/home/ubuntu/model-mesh-20260926/natural-objective-ablation-pilot-v1/"
    "native-parity-diagnostic-v2/run-v1"
)
RUNTIME_ENVIRONMENT = {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "USE_TF": "0",
    "USE_FLAX": "0",
    "HF_HUB_OFFLINE": "1",
    "TOKENIZERS_PARALLELISM": "false",
}


def canonical_sha256(value: Any) -> str:
    import hashlib

    body = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(body).hexdigest()


@contextmanager
def stage_timeout(seconds: int) -> Any:
    """Enforce the protocol's direct probe bound without weakening an outer monitor."""
    if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
        raise ValueError("stage timeout must be a positive integer")
    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    if old_timer[0] > 0:
        raise ValueError("refusing to replace an active process timeout")

    def expired(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"native parity diagnostic exceeded {seconds} seconds")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


def _require_binding(record: Any) -> Path:
    if not isinstance(record, dict):
        raise ValueError("file binding must be an object")
    return guard.check(record)


def configure_runtime(torch: Any, protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Apply and report the exact runtime controls used by the failed ablation run."""
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(0)
    total = int(torch.cuda.get_device_properties(0).total_memory)
    limit = int(protocol["cuda"]["allocator_limit_bytes"])
    if total <= 0 or limit <= 0 or limit > total:
        raise ValueError("invalid CUDA allocator fraction inputs")
    torch.cuda.set_per_process_memory_fraction(limit / total, 0)
    torch.manual_seed(int(protocol["seed"]))
    controls = {
        "torch": torch.__version__,
        "cuda": getattr(getattr(torch, "version", None), "cuda", None),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "use_tf": os.environ.get("USE_TF"),
        "use_flax": os.environ.get("USE_FLAX"),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "tokenizers_parallelism": os.environ.get("TOKENIZERS_PARALLELISM"),
        "cpu_threads": int(torch.get_num_threads()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "fp16_reduced_precision_reduction": bool(
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction),
        "fp16_accumulation": bool(torch.backends.cuda.matmul.allow_fp16_accumulation),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "seed": int(protocol["seed"]),
        "allocator_limit_bytes": limit,
        "device_total_memory": total,
        "allocator_fraction": limit / total,
        "device_index": 0,
    }
    expected = {
        "cuda_visible_devices": protocol["cuda"]["gpu_uuid"],
        "cublas_workspace_config": ":4096:8",
        "use_tf": "0", "use_flax": "0", "hf_hub_offline": "1",
        "tokenizers_parallelism": "false", "cpu_threads": 8,
        "float32_matmul_precision": "highest", "matmul_allow_tf32": False,
        "cudnn_allow_tf32": False, "cudnn_benchmark": False,
        "fp16_reduced_precision_reduction": False, "fp16_accumulation": False,
        "deterministic_algorithms": True, "seed": protocol["seed"],
        "allocator_limit_bytes": protocol["cuda"]["allocator_limit_bytes"],
        "device_index": 0,
    }
    if any(controls.get(key) != value for key, value in expected.items()):
        raise ValueError("runtime controls differ from the failed ablation execution")
    return controls


def prepare_owned_output(protocol: Mapping[str, Any], output: Path) -> dict[str, Any]:
    """Admit first, then exclusively create the diagnostic-owned output directory."""
    admission = guard.resources(protocol, admission=True)
    output.mkdir(parents=True, exist_ok=False)
    return admission


def validate_protocol(path: Path, expected_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if guard.sha(path) != expected_sha256:
        raise ValueError("protocol bytes changed")
    protocol = json.loads(path.read_text())
    required = {
        "schema", "worker_id", "seed", "case_id", "article_sha256", "repeat_count",
        "model_alias", "model_artifact_manifest_sha256", "checkpoint_load_dtype",
        "execution_dtype", "attention", "scored_tokens", "timeout_seconds", "cuda",
        "lock", "runtime_versions", "code", "manifest", "data", "plan",
        "original_protocol", "failed_evidence", "output_root", "training_authorized",
        "adapter_access_allowed", "checkpoint_access_allowed", "quality_certified",
        "promotion_allowed", "precision_or_kernel_variation_authorized",
        "prior_packaging_failure",
    }
    if set(protocol) != required:
        raise ValueError("protocol fields changed")
    if (
        protocol["schema"] != SCHEMA
        or protocol["worker_id"] != "gh200"
        or protocol["seed"] != 2026100105
        or protocol["case_id"] != CASE_ID
        or protocol["article_sha256"] != ARTICLE_SHA256
        or protocol["repeat_count"] != REPEAT_COUNT
        or protocol["model_alias"] != "phi3"
        or protocol["model_artifact_manifest_sha256"] != MODEL_ARTIFACT_SHA256
        or protocol["checkpoint_load_dtype"] != "float16"
        or protocol["execution_dtype"] != "float32"
        or protocol["attention"] != "eager"
        or protocol["scored_tokens"] != 64
        or protocol["timeout_seconds"] != 600
        or protocol["cuda"] != EXPECTED_CUDA
        or protocol["lock"] != EXPECTED_LOCK
        or protocol["output_root"] != EXPECTED_OUTPUT
        or protocol["training_authorized"] is not False
        or protocol["adapter_access_allowed"] is not False
        or protocol["checkpoint_access_allowed"] is not False
        or protocol["quality_certified"] is not False
        or protocol["promotion_allowed"] is not False
        or protocol["precision_or_kernel_variation_authorized"] is not False
        or protocol["runtime_versions"] != guard.VERSIONS
        or set(protocol["code"]) != set(CODE_FILES)
    ):
        raise ValueError("frozen diagnostic contract changed")
    for key, name in CODE_FILES.items():
        if _require_binding(protocol["code"][key]).resolve() != path.parent / name:
            raise ValueError(f"bound {key} implementation is not the imported sibling")
    if _require_binding(protocol["code"]["probe"]).resolve() != Path(__file__).resolve():
        raise ValueError("active probe is not bound")
    for field in ("manifest", "data", "plan", "original_protocol"):
        _require_binding(protocol[field])
    if not isinstance(protocol["failed_evidence"], list) or len(protocol["failed_evidence"]) != 2:
        raise ValueError("original failure evidence inventory changed")
    failures = [json.loads(_require_binding(row).read_text()) for row in protocol["failed_evidence"]]
    if any(row.get("error") != EXPECTED_FAILURE_FRAGMENT for row in failures):
        raise ValueError("bound failure does not describe the observed parity failure")
    prior = protocol["prior_packaging_failure"]
    if not isinstance(prior, list) or len(prior) != 2:
        raise ValueError("v1 packaging failure evidence inventory changed")
    prior_rows = [json.loads(_require_binding(row).read_text()) for row in prior]
    if any(row.get("error") != EXPECTED_V1_PACKAGING_FAILURE for row in prior_rows):
        raise ValueError("bound v1 failure is not the transitive-import packaging failure")
    payload = json.loads(_require_binding(protocol["data"]).read_text())
    matches = [case for case in payload.get("cases", []) if case.get("id") == CASE_ID]
    if (
        len(matches) != 1
        or matches[0].get("article_sha256") != ARTICLE_SHA256
        or matches[0].get("study_split") != "validation"
    ):
        raise ValueError("bound diagnostic case changed")
    return protocol, matches[0]


def validate_import_closure(protocol: Mapping[str, Any]) -> list[str]:
    """Import every staged module and prove its loaded path before any CUDA work."""
    imported: list[str] = []
    for key, filename in CODE_FILES.items():
        expected = _require_binding(protocol["code"][key]).resolve()
        if key == "probe":
            module = sys.modules[__name__]
        else:
            module = importlib.import_module(filename[:-3])
        observed = getattr(module, "__file__", None)
        if observed is None or Path(observed).resolve() != expected:
            raise ValueError(f"loaded {key} module differs from its bound staged file")
        imported.append(key)
    return imported


def _finite(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("nonfinite diagnostic scalar")
    return result


def analyze_pair(full: Any, cached: Any, target_ids: Sequence[int], torch: Any) -> dict[str, Any]:
    """Return loss parity and tokenwise top-two/mismatch evidence."""
    import continuation_scoring as scoring

    metrics = scoring.score_logits(full, cached, target_ids, torch)
    full_top_values, full_top_ids = torch.topk(full[0], 2, dim=-1)
    cached_top_values, cached_top_ids = torch.topk(cached[0], 2, dim=-1)
    deltas = (full - cached).abs()[0]
    full_argmax = full_top_ids[:, 0]
    cached_argmax = cached_top_ids[:, 0]
    targets = torch.tensor(list(target_ids), dtype=torch.long, device=full.device)
    positions: list[dict[str, Any]] = []
    for index in range(64):
        target = int(targets[index])
        positions.append({
            "token_index": index,
            "target_id": target,
            "maximum_abs_logit_delta": _finite(deltas[index].max().item()),
            "target_logit_full": _finite(full[0, index, target].item()),
            "target_logit_cached": _finite(cached[0, index, target].item()),
            "target_logit_delta": _finite((cached[0, index, target] - full[0, index, target]).item()),
            "full_top_ids": [int(value) for value in full_top_ids[index].tolist()],
            "cached_top_ids": [int(value) for value in cached_top_ids[index].tolist()],
            "full_top_logits": [_finite(value) for value in full_top_values[index].tolist()],
            "cached_top_logits": [_finite(value) for value in cached_top_values[index].tolist()],
            "full_top2_margin": _finite((full_top_values[index, 0] - full_top_values[index, 1]).item()),
            "cached_top2_margin": _finite((cached_top_values[index, 0] - cached_top_values[index, 1]).item()),
            "argmax_mismatch": bool(full_argmax[index] != cached_argmax[index]),
        })
    mismatches = [row["token_index"] for row in positions if row["argmax_mismatch"]]
    return {
        "metrics": metrics,
        "maximum_abs_logit_delta": _finite(deltas.max().item()),
        "exact_argmax": not mismatches,
        "mismatching_token_positions": mismatches,
        "positions": positions,
    }


def classify(repeats: Sequence[Mapping[str, Any]]) -> str:
    if len(repeats) != REPEAT_COUNT:
        raise ValueError("repeat inventory changed")
    full_hashes = [row["full_logits"]["tensor_sha256"] for row in repeats]
    cached_hashes = [row["cached_logits"]["tensor_sha256"] for row in repeats]
    reproducible = len(set(full_hashes)) == 1 and len(set(cached_hashes)) == 1
    failures = [not row["analysis"]["exact_argmax"] for row in repeats]
    if reproducible and all(failures):
        return "STABLE_PATH_DEPENDENT_NATIVE_PARITY_DRIFT"
    if not reproducible:
        return "NONDETERMINISTIC_NATIVE_PARITY_DRIFT"
    return "NATIVE_PARITY_FAILURE_NOT_REPRODUCED"


def _save_tensor(path: Path, tensor: Any, torch: Any, *, repeat: int, path_kind: str) -> dict[str, Any]:
    import roster_runtime as roster

    cpu = tensor.detach().contiguous().cpu().float()
    tensor_sha, finite = roster._tensor_digest(torch, cpu)
    if not finite or tuple(cpu.shape[:2]) != (1, 64):
        raise ValueError("raw diagnostic logits are invalid")
    with path.open("xb") as stream:
        torch.save({"schema": "native-parity-raw-logits/v1", "case_id": CASE_ID,
                    "repeat": repeat, "path_kind": path_kind, "logits": cpu}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    return {"file": guard.binding(path), "tensor_sha256": tensor_sha,
            "shape": list(cpu.shape), "dtype": str(cpu.dtype), "finite": True}


def _trace_artifact(trace: Sequence[Mapping[str, Any]]) -> None:
    if len(trace) != 1 or trace[0].get("model_artifacts_sha256") != MODEL_ARTIFACT_SHA256:
        raise ValueError("forward trace used a different frozen model artifact")


def failure_record(error: BaseException) -> dict[str, str]:
    """Capture the primary failure, then release locals retained by its inner frames."""
    record = {"error_type": type(error).__name__, "error": str(error),
              "traceback": "".join(traceback.format_exception(error))}
    traceback.clear_frames(error.__traceback__)
    return record


def _execute_probe_body(runtime: Any, case: dict[str, Any], output: Path,
                        torch: Any) -> dict[str, Any]:
    import base_driver
    import continuation_scoring as scoring
    import mesh_rendering as rendering
    import transfer_runtime as runtime_api

    rendered = base_driver.checked_render(runtime, case, rendering)
    target_proof = scoring.validate_target_ids(rendered["continuation_ids"], rendered["target_ids"])
    render = {
        "case_id": case["id"], "article_sha256": case["article_sha256"],
        "prefix_tokens": len(rendered["prefix_ids"]),
        "continuation_tokens": len(rendered["continuation_ids"]),
        "scored_tokens": len(rendered["target_ids"]),
        "prefix_ids_sha256": canonical_sha256(rendered["prefix_ids"]),
        "continuation_ids_sha256": canonical_sha256(rendered["continuation_ids"]),
        "target_ids_sha256": canonical_sha256(rendered["target_ids"]),
        "target_proof": target_proof,
    }
    guard.write(output / "render.json", render)
    repeats = []
    for index in range(REPEAT_COUNT):
        purpose = f"diagnostic-full-repeat-{index + 1}"
        full = runtime_api.continuation_logits(runtime, rendered, purpose=purpose)
        full_trace = runtime.trace.copy()
        _trace_artifact(full_trace)
        full_proof = scoring.validate_execution(
            full_trace, len(rendered["prefix_ids"]), rendered["continuation_ids"],
            execution_kind="native_full", prefix_ids=rendered["prefix_ids"],
            model_id="phi3", purpose=purpose,
        )
        full_record = _save_tensor(
            output / f"repeat-{index + 1:02d}-full.pt", full, torch,
            repeat=index + 1, path_kind="native_full")

        prefix_purpose = f"diagnostic-prefix-repeat-{index + 1}"
        cache = runtime_api.prefix_cache(runtime, rendered, purpose=prefix_purpose)
        prefix_trace = runtime.trace.copy()
        _trace_artifact(prefix_trace)
        prefix_proof = scoring.validate_prefill(
            prefix_trace, rendered["prefix_ids"], model_id="phi3", purpose=prefix_purpose)
        cached_purpose = f"diagnostic-cached-repeat-{index + 1}"
        cached = runtime_api.continuation_logits(
            runtime, rendered, cache=cache, purpose=cached_purpose)
        cached_trace = runtime.trace.copy()
        _trace_artifact(cached_trace)
        cached_proof = scoring.validate_execution(
            cached_trace, len(rendered["prefix_ids"]), rendered["continuation_ids"],
            execution_kind="cached_suffix", model_id="phi3", purpose=cached_purpose,
        )
        cached_record = _save_tensor(
            output / f"repeat-{index + 1:02d}-cached.pt", cached, torch,
            repeat=index + 1, path_kind="native_cached")
        repeats.append({
            "repeat": index + 1, "full_logits": full_record, "cached_logits": cached_record,
            "full_trace": full_trace, "full_consumed_token_proof": full_proof,
            "prefix_trace": prefix_trace, "prefix_cache_proof": prefix_proof,
            "cached_trace": cached_trace, "cached_consumed_token_proof": cached_proof,
            "analysis": analyze_pair(full, cached, rendered["target_ids"], torch),
        })
        del full, cache, cached
        gc.collect()
    classification = classify(repeats)
    return {
        "schema": RESULT_SCHEMA, "case_id": CASE_ID, "article_sha256": ARTICLE_SHA256,
        "model_alias": "phi3", "model_artifact_manifest_sha256": MODEL_ARTIFACT_SHA256,
        "execution": {"checkpoint_load_dtype": "float16", "execution_dtype": "float32",
                      "attention": "eager", "repeat_count": REPEAT_COUNT},
        "render": render, "repeats": repeats, "classification": classification,
        "original_exact_argmax_gate_unchanged": True,
        "training_performed": False, "adapter_or_checkpoint_accessed": False,
        "precision_or_kernel_variation_performed": False,
        "quality_certified": False, "promotion_allowed": False,
    }


def run_probe(protocol: Mapping[str, Any], case: dict[str, Any], output: Path,
              torch: Any, transformers: Any) -> dict[str, Any]:
    import mesh_rendering as rendering
    import roster_runtime as roster

    manifest = json.loads(_require_binding(protocol["manifest"]).read_text())
    model_spec = manifest.get("models", {}).get("phi3", {})
    if model_spec.get("artifact_manifest", {}).get("manifest_sha256") != MODEL_ARTIFACT_SHA256:
        raise ValueError("Phi artifact manifest binding changed")
    runtime = roster.NativeRuntime(torch, transformers, rendering, manifest, "phi3", "cuda:0")
    before = roster.parameter_manifest(torch, runtime.model)
    guard.write(output / "parameter-before.json", before)
    primary: BaseException | None = None
    try:
        result = _execute_probe_body(runtime, case, output, torch)
        after = roster.parameter_manifest(torch, runtime.model)
        guard.write(output / "parameter-after.json", after)
        if before != after or before.get("finite") is not True:
            raise ValueError("frozen Phi model changed or became nonfinite")
        guard.write(output / "result.json", result)
        return result
    except BaseException as error:
        primary = error
        guard.write(output / "stage-error.json", failure_record(error))
        raise
    finally:
        gc.collect()
        try:
            cleanup = roster._final_cleanup(torch, runtime)
            guard.write(output / "cleanup.json", cleanup)
            if cleanup.get("strict_zero") is not True:
                guard.write(output / "cleanup-enforcement.json", {
                    "strict_zero_required": True, "strict_zero_observed": False,
                    "primary_error_preserved": primary is not None})
                if primary is None:
                    raise ValueError("CUDA allocations survived diagnostic cleanup")
        except BaseException as cleanup_error:
            if primary is None:
                raise
            guard.write(output / "cleanup-error.json", failure_record(cleanup_error))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol, case = validate_protocol(args.protocol, args.protocol_sha256)
    os.environ.update({"CUDA_VISIBLE_DEVICES": protocol["cuda"]["gpu_uuid"],
                       **RUNTIME_ENVIRONMENT})
    imported = validate_import_closure(protocol)
    if args.validate_only:
        print(json.dumps({"protocol_sha256": guard.sha(args.protocol),
                          "cpu_validation_passed": True, "gpu_started": False,
                          "imported_code_keys": imported}, sort_keys=True))
        return
    actual_versions = {name: importlib.metadata.version(name) for name in guard.VERSIONS}
    if actual_versions != guard.VERSIONS:
        raise ValueError(f"runtime versions differ: {actual_versions}")
    lock_path = Path(protocol["lock"]["path"])
    lock = lock_path.open("r+")
    stat = os.fstat(lock.fileno())
    if [stat.st_dev, stat.st_ino] != [protocol["lock"]["device"], protocol["lock"]["inode"]]:
        raise ValueError("persistent CUDA lock changed")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    output = Path(protocol["output_root"])
    setattr(guard, "ROOT", output.parent)
    created = False
    try:
        admission = prepare_owned_output(protocol, output)
        created = True
        guard.write(output / "RUN.json", {"pid": os.getpid(),
                    "protocol_sha256": args.protocol_sha256, "admission": admission})
        import torch
        import transformers

        guard.write(output / "runtime-controls.json", configure_runtime(torch, protocol))
        guard.write(output / "timeout-contract.json", {
            "stage": "exact_native_repeat_probe", "seconds": protocol["timeout_seconds"],
            "mechanism": "SIGALRM/ITIMER_REAL", "outer_monitor_required": True})
        with stage_timeout(protocol["timeout_seconds"]):
            result = run_probe(protocol, case, output, torch, transformers)
        guard.write(output / "final-resources.json", guard.resources(protocol, admission=False))
        guard.write(output / "WORK-COMPLETE.json", {
            "schema": RESULT_SCHEMA, "classification": result["classification"],
            "result": guard.binding(output / "result.json"), "strict_zero_cleanup": True,
            "quality_certified": False, "promotion_allowed": False,
        })
    except BaseException as error:
        if created:
            failure = output / "FAILED.json"
            if not failure.exists():
                guard.write(failure, {"error": str(error), "traceback": traceback.format_exc(),
                                      "quality_certified": False})
        traceback.clear_frames(error.__traceback__)
        raise
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
