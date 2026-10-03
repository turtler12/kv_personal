"""One-case observability diagnostic for the frozen source-RMS failure.

This program records every intermediate restoration error before interpreting
the already-frozen .002 NRMSE and .01 maximum-error limits.  It performs no
fit, score, target-model load, or tolerance adaptation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from typing import Any, Mapping


NRMSE_LIMIT = 0.002
MAXIMUM_LIMIT = 0.01
RMS_FLOOR = 1e-8
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
ORIGINAL_PROTOCOL_SHA256 = "8730882f5a7de096f7652603c12d51c3557c88b4e48fd53485725fe6665285ea"
ORIGINAL_CAPTURE_SHA256 = "62d9ee71ea51414d0b44ad9c8a6b3ba0bd8f26efb42ab021a4f40e520f0d60dc"


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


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


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def layer_metrics(observed: Any, reference: Any, torch: Any) -> dict[str, Any]:
    """Return all frozen metrics without applying a guard."""

    if observed.shape != reference.shape or observed.ndim < 2 or observed.shape[0] != 36:
        raise ValueError("diagnostic comparison geometry changed")
    rows = []
    for layer in range(36):
        actual = observed[layer].float()
        expected = reference[layer].float()
        if not bool(torch.isfinite(actual).all()) or not bool(torch.isfinite(expected).all()):
            raise ValueError("diagnostic comparison is nonfinite")
        difference = actual - expected
        reference_rms = max(float(expected.square().mean().sqrt()), RMS_FLOOR)
        nrmse = float(difference.square().mean().sqrt()) / reference_rms
        maximum_absolute = float(difference.abs().max())
        maximum_ratio = maximum_absolute / reference_rms
        rows.append(
            {
                "layer": layer,
                "reference_rms": reference_rms,
                "observed_rms": float(actual.square().mean().sqrt()),
                "difference_rms": float(difference.square().mean().sqrt()),
                "maximum_absolute_error": maximum_absolute,
                "normalized_rms_error": nrmse,
                "maximum_absolute_error_over_reference_rms": maximum_ratio,
                "nrmse_passed": nrmse <= NRMSE_LIMIT,
                "maximum_passed": maximum_ratio <= MAXIMUM_LIMIT,
                "passed": nrmse <= NRMSE_LIMIT and maximum_ratio <= MAXIMUM_LIMIT,
            }
        )
    return {
        "layers": rows,
        "maximum_normalized_rms_error": max(row["normalized_rms_error"] for row in rows),
        "maximum_absolute_error_over_reference_rms": max(
            row["maximum_absolute_error_over_reference_rms"] for row in rows
        ),
        "failing_layers": [row["layer"] for row in rows if row["passed"] is not True],
        "nrmse_limit": NRMSE_LIMIT,
        "maximum_absolute_over_reference_rms_limit": MAXIMUM_LIMIT,
        "reference_rms_floor": RMS_FLOOR,
        "passed": all(row["passed"] is True for row in rows),
    }


def restoration_evidence(
    fresh_content: Any,
    saved_content: Any,
    captured: Any,
    torch: Any,
) -> dict[str, Any]:
    """Decompose native normalization, de-RoPE, and historical-cache errors."""

    if tuple(fresh_content.shape) != tuple(saved_content.shape) or tuple(fresh_content.shape[:1]) != (36,):
        raise ValueError("source content geometry changed")
    _, tokens, width = map(int, saved_content.shape)
    if width != 2048 or tuple(captured.pre_key.shape) != (36, tokens, 8, 128):
        raise ValueError("source key geometry changed")
    fresh = fresh_content.float().cpu()
    saved = saved_content.float().cpu()
    fresh_key = fresh[..., :1024].reshape(36, tokens, 8, 128)
    saved_key = saved[..., :1024].reshape(36, tokens, 8, 128)
    fresh_value = fresh[..., 1024:]
    saved_value = saved[..., 1024:]
    raw = captured.pre_key.float()
    post = captured.post_key.float()
    gamma = captured.gamma.float()[:, None, None, :]
    rms = torch.sqrt(raw.square().mean(dim=-1) + float(captured.epsilon))
    inverse = torch.rsqrt(raw.square().mean(dim=-1) + float(captured.epsilon))
    formula_post = (raw * inverse[..., None]).half() * captured.gamma[:, None, None, :]
    raw_gamma = raw * gamma
    hook_restored = post * rms[..., None]
    fresh_restored = fresh_key * rms[..., None]
    saved_restored = saved_key * rms[..., None]

    flat_rms = rms.reshape(-1).sort().values
    quantile_indices = [
        min(int(round(fraction * (flat_rms.numel() - 1))), flat_rms.numel() - 1)
        for fraction in (0.0, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
    ]
    return {
        "schema": "qwen-source-rms-restoration-observability/v1",
        "tokens": tokens,
        "epsilon": float(captured.epsilon),
        "rms": {
            "shape": list(rms.shape),
            "quantiles": {
                name: float(flat_rms[index])
                for name, index in zip(
                    ("minimum", "q25", "median", "q75", "q95", "q99", "maximum"),
                    quantile_indices,
                    strict=True,
                )
            },
        },
        "fresh_historical_key": layer_metrics(fresh_key, saved_key, torch),
        "fresh_historical_value": layer_metrics(fresh_value, saved_value, torch),
        "derotated_fresh_hook_post_key": layer_metrics(fresh_key, post, torch),
        "native_fp16_formula_hook_post_key": layer_metrics(formula_post, post, torch),
        "hook_post_times_rms_raw_gamma": layer_metrics(hook_restored, raw_gamma, torch),
        "fresh_derotated_times_rms_raw_gamma": layer_metrics(
            fresh_restored, raw_gamma, torch
        ),
        "historical_times_rms_raw_gamma": layer_metrics(saved_restored, raw_gamma, torch),
        "historical_fresh_before_rms": layer_metrics(saved_key, fresh_key, torch),
        "historical_fresh_after_rms": layer_metrics(saved_restored, fresh_restored, torch),
        "interpretation_is_descriptive_only": True,
        **FLAGS,
    }


def validate_original_evidence(
    original_protocol: Path,
    original_sha256: str,
    original_failure: Path,
    original_failure_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if original_sha256 != ORIGINAL_PROTOCOL_SHA256 or sha256(original_protocol) != original_sha256:
        raise ValueError("original protocol binding changed")
    protocol = json.loads(original_protocol.read_text())
    if protocol.get("schema") != "qwen-phi-source-rms-probe-protocol/v1":
        raise ValueError("original protocol schema changed")
    if sha256(original_failure) != original_failure_sha256:
        raise ValueError("original failure binding changed")
    failure = json.loads(original_failure.read_text())
    if (
        failure.get("protocol_sha256") != original_sha256
        or failure.get("error_type") != "SourceRMSProbeError"
        or failure.get("error")
        != "source RMS restoration identity exceeds the frozen reconstruction tolerances"
    ):
        raise ValueError("original failure evidence changed")
    if protocol.get("code", {}).get("source_rms_capture.py", {}).get("sha256") != ORIGINAL_CAPTURE_SHA256:
        raise ValueError("original capture helper binding changed")
    return protocol, failure


def run(
    original_protocol: Path,
    original_sha256: str,
    original_failure: Path,
    original_failure_sha256: str,
    output: Path,
) -> dict[str, Any]:
    protocol, _failure = validate_original_evidence(
        original_protocol,
        original_sha256,
        original_failure,
        original_failure_sha256,
    )
    code_root = original_protocol.parent
    sys.path.insert(0, str(code_root))
    driver = importlib.import_module("multi_source_probe")
    transfer = importlib.import_module("transfer_runtime")
    roster = importlib.import_module("roster_runtime")
    architectures = importlib.import_module("mesh_architectures")
    rendering = importlib.import_module("mesh_rendering")
    hooks_api = importlib.import_module("source_rms_capture")
    lock = driver._acquire(protocol)
    runtime = None
    output.mkdir(parents=True, exist_ok=False)
    try:
        admission = driver._admit(protocol)
        import torch
        import transformers

        torch.set_num_threads(8)
        torch.manual_seed(2026100213)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        total_memory = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            protocol["cuda"]["allocator_limit_bytes"] / total_memory
        )
        cases, rows = driver._load_inputs(protocol)
        case = cases[0]
        source_physical, sample_physical = driver._physical_rows(protocol, cases)
        source_identity = driver._identity(
            case["capture"]["file"], source_physical[case["capture"]["file"]["path"]]
        )
        sample_identity = driver._identity(
            rows[case["case_id"]]["sample"], sample_physical[case["case_id"]]
        )
        manifest_path = driver.check(protocol["inputs"]["roster_manifest"])
        manifest = json.loads(manifest_path.read_text())
        runtime = transfer.SourceRuntime(
            torch, transformers, rendering, manifest, "qwen3", protocol["cuda"]["device"]
        )
        resources = [driver._resource(protocol, torch, "source-model-loaded")]
        before = roster.parameter_manifest(torch, runtime.model)
        rendered = driver._checked_render(runtime, case)
        capture = torch.load(
            Path(case["capture"]["file"]["path"]), map_location="cpu", weights_only=True
        )
        saved = capture["source"].float().cpu()
        hooks = hooks_api.KeyNormHooks(torch)
        hooks.install(runtime.model)
        try:
            cache = transfer.prefix_cache(runtime, rendered, "source-rms-observability")
            fresh = architectures.cache_to_content(cache, runtime.model).detach()
            captured = hooks.finish()
        finally:
            hooks.close()
        evidence = restoration_evidence(fresh, saved, captured, torch)
        resources.append(driver._resource(protocol, torch, "first-case-complete"))
        after = roster.parameter_manifest(torch, runtime.model)
        if before != after:
            raise RuntimeError("frozen source model changed")
        report = {
            "schema": "qwen-source-rms-parity-diagnostic/v1",
            "original_protocol_sha256": original_sha256,
            "original_failure": binding(original_failure),
            "case_id": case["case_id"],
            "case_index": 0,
            "cases_run": 1,
            "fits_performed": False,
            "target_model_loaded": False,
            "admission": admission,
            "source_identity": source_identity,
            "sample_identity": sample_identity,
            "model_manifest_before": before,
            "model_manifest_after": after,
            "trace": list(runtime.trace),
            "resource_observations": resources,
            "evidence": evidence,
            **FLAGS,
        }
        write(output / "diagnostic-report.json", report)
        del cache, fresh, captured, capture, saved, evidence
        cleanup = roster._final_cleanup(torch, runtime)
        runtime = None
        write(output / "cleanup.json", cleanup)
        if cleanup.get("strict_zero") is not True:
            raise RuntimeError("diagnostic cleanup was not strict-zero")
        write(
            output / "WORK-COMPLETE.json",
            {
                "schema": "qwen-source-rms-parity-diagnostic/v1",
                "original_protocol_sha256": original_sha256,
                "report": binding(output / "diagnostic-report.json"),
                "cleanup": binding(output / "cleanup.json"),
                "exit_status": 0,
                **FLAGS,
            },
        )
        return report
    except BaseException as error:
        formatted = traceback.format_exc()
        if error.__traceback__ is not None:
            traceback.clear_frames(error.__traceback__)
        if runtime is not None and "torch" in sys.modules:
            cleanup = roster._final_cleanup(sys.modules["torch"], runtime)
            runtime = None
            if not (output / "cleanup.json").exists():
                write(output / "cleanup.json", cleanup)
        write(
            output / "FAILED.json",
            {
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": formatted,
                "original_protocol_sha256": original_sha256,
                **FLAGS,
            },
        )
        raise
    finally:
        import fcntl

        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-protocol", type=Path, required=True)
    parser.add_argument("--original-protocol-sha256", required=True)
    parser.add_argument("--original-failure", type=Path, required=True)
    parser.add_argument("--original-failure-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(
        args.original_protocol,
        args.original_protocol_sha256,
        args.original_failure,
        args.original_failure_sha256,
        args.output,
    )


if __name__ == "__main__":
    main()
