"""Bounded TRAIN-only diagnosis of the frozen Phi-to-Granite initializer."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from typing import Any, Mapping, Sequence

SCHEMA = "phi-granite-initializer-diagnostic/v1"
REPORT_SCHEMA = "phi-granite-initializer-diagnostic-report/v1"
V1_PROTOCOL_SHA256 = "36abe7bac70d883a6a8ff2e10b2857e5c7033cdd31e772c37a03a97f31dade42"
CAPTURES_SHA256 = "75f9625d4c7dc5b19ee1f7442bc5c4fe54095d6b465848e91e1c7dc1402773bf"
CAPTURES_BYTES = 1_194_991
SOURCE_MANIFEST_SHA256 = (
    "3edd13708ee84df04d58f4b6da88a75da0afc9d73298379107ff6cdf44e4416d"
)
GPU_UUID = "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
PROTECTED_PID = 68068
OUTPUT_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/repair-v2/diagnostic-v1"
)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(record: Mapping[str, Any]) -> Path:
    if set(record) != {"path", "bytes", "sha256"}:
        raise ValueError("file binding fields changed")
    path = Path(str(record["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != record["bytes"]
        or sha(path) != record["sha256"]
    ):
        raise ValueError(f"bound file changed: {path}")
    return path


def _json_number(value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    result = float(value)
    if math.isnan(result):
        return "NaN"
    if result == math.inf:
        return "Infinity"
    if result == -math.inf:
        return "-Infinity"
    return value


def sanitize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    return _json_number(value)


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(sanitize(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def validate_protocol(path: Path, expected: str) -> tuple[dict[str, Any], Path, Path]:
    if sha(path) != expected:
        raise ValueError("diagnostic protocol changed")
    protocol = json.loads(path.read_text())
    if (
        protocol.get("schema") != SCHEMA
        or protocol.get("seed") != 2026100103
        or protocol.get("timeout_seconds") != 600
        or protocol.get("training_authorized") is not False
        or protocol.get("dev_access_allowed") is not False
        or protocol.get("quality_certified") is not False
        or protocol.get("promotion_allowed") is not False
        or protocol.get("source_manifest_sha256") != SOURCE_MANIFEST_SHA256
        or protocol.get("cuda", {}).get("gpu_uuid") != GPU_UUID
        or protocol.get("cuda", {}).get("protected_pid") != PROTECTED_PID
        or set(protocol.get("code", {})) != {"diagnose_initializer"}
    ):
        raise ValueError("diagnostic contract changed")
    if (
        check(protocol["code"]["diagnose_initializer"]).resolve()
        != Path(__file__).resolve()
    ):
        raise ValueError("active diagnostic is not bound")
    v1_protocol = check(protocol["v1_protocol"])
    if protocol["v1_protocol"] != {
        "path": str(v1_protocol),
        "bytes": v1_protocol.stat().st_size,
        "sha256": V1_PROTOCOL_SHA256,
    }:
        raise ValueError("v1 protocol binding changed")
    captures = check(protocol["source_captures_index"])
    if (
        protocol["source_captures_index"]["bytes"] != CAPTURES_BYTES
        or protocol["source_captures_index"]["sha256"] != CAPTURES_SHA256
    ):
        raise ValueError("v1 source-capture index binding changed")
    failed_root = Path(protocol["failed_run_root"])
    expected_root = Path(json.loads(v1_protocol.read_text())["output_root"]) / "run-v1"
    if (
        not failed_root.is_absolute()
        or failed_root.resolve() != expected_root.resolve()
        or captures.resolve() != (failed_root / "source/captures.json").resolve()
    ):
        raise ValueError("failed run or source index path changed")
    evidence_paths = {
        "v1_run_record": failed_root / "RUN.json",
        "source_parameter_before": failed_root / "source/parameter-before.json",
        "source_parameter_after": failed_root / "source/parameter-after.json",
        "source_cleanup": failed_root / "source/cleanup.json",
        "v1_failed_record": failed_root / "FAILED.json",
        "initialization_stage_error": failed_root
        / "initialization_scratch/stage-error.json",
    }
    for key, expected_path in evidence_paths.items():
        if check(protocol[key]).resolve() != expected_path.resolve():
            raise ValueError(f"{key} binding changed")
    output = Path(protocol["output_root"])
    if output != OUTPUT_ROOT or output.exists() or output.is_symlink():
        raise ValueError("diagnostic output must be a new absolute path")
    return protocol, v1_protocol, captures


def verify_failed_attempt(protocol: Mapping[str, Any]) -> dict[str, Any]:
    root = Path(protocol["failed_run_root"])
    failed = json.loads(check(protocol["v1_failed_record"]).read_text())
    stage = json.loads(check(protocol["initialization_stage_error"]).read_text())
    terminal = (
        "fresh_adapter_init.FreshAdapterInitError: "
        "ridge initialization report changed\n"
    )
    if (
        failed.get("error") != "ridge initialization report changed"
        or failed.get("quality_certified") is not False
        or not isinstance(failed.get("unix"), (int, float))
        or not str(failed.get("traceback", "")).endswith(terminal)
        or set(stage) != {"error", "traceback"}
        or stage["error"] != "ridge initialization report changed"
        or not str(stage["traceback"]).endswith(terminal)
        or (root / "WORK-COMPLETE.json").exists()
        or (root / "result.json").exists()
        or (root / "recipient").exists()
    ):
        raise ValueError("v1 initializer failure evidence changed")
    return {
        "failed_record_sha256": protocol["v1_failed_record"]["sha256"],
        "stage_error_sha256": protocol["initialization_stage_error"]["sha256"],
        "expected_error_type": "FreshAdapterInitError",
        "expected_error_message": "ridge initialization report changed",
        "training_started": False,
        "dev_accessed": False,
        "runtime_valid": False,
    }


def _field_evidence(report: Any, index: int) -> dict[str, Any]:
    if not isinstance(report, Mapping):
        return {
            "index": index,
            "mapping": False,
            "type": type(report).__name__,
            "value": sanitize(report),
            "valid": False,
        }
    layer, rows, mse = (
        report.get("layer"),
        report.get("rows"),
        report.get("normalized_mse"),
    )
    return {
        "index": index,
        "mapping": True,
        "keys": sorted(str(key) for key in report),
        "layer": {
            "type": type(layer).__name__,
            "value": sanitize(layer),
            "valid": isinstance(layer, int)
            and not isinstance(layer, bool)
            and layer == index,
        },
        "rows": {
            "type": type(rows).__name__,
            "value": sanitize(rows),
            "valid": isinstance(rows, int) and not isinstance(rows, bool) and rows >= 2,
        },
        "normalized_mse": {
            "type": type(mse).__name__,
            "value": sanitize(mse),
            "finite": isinstance(mse, (int, float))
            and not isinstance(mse, bool)
            and math.isfinite(float(mse)),
        },
        "valid": (
            set(report) == {"layer", "rows", "normalized_mse"}
            and isinstance(layer, int)
            and not isinstance(layer, bool)
            and layer == index
            and isinstance(rows, int)
            and not isinstance(rows, bool)
            and rows >= 2
            and isinstance(mse, (int, float))
            and not isinstance(mse, bool)
            and math.isfinite(float(mse))
        ),
    }


def _tensor_evidence(value: Any, torch: Any) -> dict[str, Any]:
    finite = bool(torch.isfinite(value).all())
    maximum = float(value.detach().abs().max().cpu().item())
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "finite": finite,
        "maximum_absolute_value": _json_number(maximum),
    }


def _tensor_sha256(value: Any) -> str:
    cpu = value.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(
        json.dumps(
            {"shape": list(cpu.shape), "dtype": str(cpu.dtype)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    )
    digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def reconstruct_layers(
    adapter: Any,
    captures: Sequence[Mapping[str, Any]],
    torch: Any,
    *,
    maximum_tokens: int,
) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    with torch.no_grad():
        for target_layer, source_layer in enumerate(adapter.selected.tolist()):
            xs, ys = [], []
            per_document = max(1, maximum_tokens // len(captures))
            for capture in captures:
                source, target = capture["source"], capture["target"]
                indices = torch.linspace(
                    0, source.shape[1] - 1, min(per_document, source.shape[1])
                ).long()
                xs.append(
                    torch.cat((source[source_layer, indices], source[0, indices]), -1)
                )
                ys.append(target[target_layer, indices])
            raw_x, raw_y = torch.cat(xs).float(), torch.cat(ys).float()
            x = (raw_x - adapter.x_mean[target_layer]) / adapter.x_scale[target_layer]
            y = (raw_y - adapter.y_mean[target_layer]) / adapter.y_scale[target_layer]
            latent = x @ adapter.encoder[target_layer]
            coefficient = adapter.decoder[target_layer]
            coefficient_sha_before = _tensor_sha256(coefficient)
            prediction32 = latent @ coefficient
            residual32 = prediction32 - y
            prediction64 = latent.double() @ coefficient.double()
            residual64 = prediction64 - y.double()
            mse32 = float(residual32.square().mean().item())
            mse64 = float(residual64.square().mean().item())
            coefficient_sha_after = _tensor_sha256(coefficient)
            evidence.append(
                {
                    "layer": target_layer,
                    "source_layer": int(source_layer),
                    "rows": int(x.shape[0]),
                    "raw_x": _tensor_evidence(raw_x, torch),
                    "raw_y": _tensor_evidence(raw_y, torch),
                    "normalized_x": _tensor_evidence(x, torch),
                    "normalized_y": _tensor_evidence(y, torch),
                    "latent": _tensor_evidence(latent, torch),
                    "coefficient": _tensor_evidence(coefficient, torch),
                    "coefficient_sha256_before_diagnostic": coefficient_sha_before,
                    "coefficient_sha256_after_diagnostic": coefficient_sha_after,
                    "coefficient_unchanged_by_diagnostic": coefficient_sha_before
                    == coefficient_sha_after,
                    "decoder_layer_sha256_after_copy": coefficient_sha_before,
                    "prediction_float32": _tensor_evidence(prediction32, torch),
                    "residual_float32": _tensor_evidence(residual32, torch),
                    "prediction_float64": _tensor_evidence(prediction64, torch),
                    "residual_float64": _tensor_evidence(residual64, torch),
                    "mse_float32": _json_number(mse32),
                    "mse_float32_finite": math.isfinite(mse32),
                    "mse_float64": _json_number(mse64),
                    "mse_float64_finite": math.isfinite(mse64),
                }
            )
    return evidence


def probing_adapter(
    base_class: Any, torch: Any, roster: Any, sink: dict[str, Any]
) -> Any:
    class ProbingAdapter(base_class):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            sink["adapter"] = self

        def initialize(
            self,
            captures: Sequence[Mapping[str, Any]],
            *,
            ridge: float = 0.01,
            maximum_tokens: int = 16384,
        ) -> Any:
            reports = super().initialize(
                captures, ridge=ridge, maximum_tokens=maximum_tokens
            )
            sink["raw_reports"] = reports
            sink["report_fields"] = [
                _field_evidence(row, index) for index, row in enumerate(reports)
            ]
            before = roster.parameter_manifest(torch, self)
            sink["reconstruction"] = reconstruct_layers(
                self, captures, torch, maximum_tokens=maximum_tokens
            )
            after = roster.parameter_manifest(torch, self)
            sink["parameter_manifest_before_reconstruction"] = before
            sink["parameter_manifest_after_reconstruction"] = after
            sink["reconstruction_parameter_unchanged"] = before == after
            return reports

    ProbingAdapter.__name__ = "ProbingPositionAwareAdapter"
    return ProbingAdapter


def validate_diagnostic_evidence(
    *,
    helper_succeeded: bool,
    helper_error: Any,
    sink: Mapping[str, Any],
    progress: Sequence[Mapping[str, Any]],
    declarations: Sequence[Mapping[str, Any]],
    initialization_ids: Sequence[str],
    expected_rows: int,
) -> dict[str, bool]:
    expected_layers = list(range(40))
    expected_sources = [round(index * 31 / 39) for index in expected_layers]
    raw = sink.get("raw_reports")
    fields = sink.get("report_fields")
    reconstruction = sink.get("reconstruction")
    before = sink.get("parameter_manifest_before_reconstruction")
    after = sink.get("parameter_manifest_after_reconstruction")
    final = sink.get("final_adapter_manifest")
    if (
        helper_succeeded is not False
        or not isinstance(helper_error, Mapping)
        or helper_error.get("type") != "FreshAdapterInitError"
        or helper_error.get("message") != "ridge initialization report changed"
    ):
        raise ValueError("diagnostic did not reproduce the exact frozen helper failure")
    if (
        [row.get("case_id") for row in declarations] != list(initialization_ids)
        or len(set(initialization_ids)) != 16
        or len(progress) != 16
        or any(
            row.get("progress")
            != {"stage": "initialization_teacher", "completed": index, "total": 16}
            or not isinstance(row.get("resources"), Mapping)
            for index, row in enumerate(progress, 1)
        )
    ):
        raise ValueError("diagnostic teacher inventory or resources changed")
    if (
        not isinstance(raw, list)
        or not isinstance(fields, list)
        or not isinstance(reconstruction, list)
        or len(raw) != 40
        or len(fields) != 40
        or len(reconstruction) != 40
    ):
        raise ValueError("diagnostic did not capture all 40 initializer layers")
    nonfinite_reports = 0
    required_tensors = {
        "raw_x",
        "raw_y",
        "normalized_x",
        "normalized_y",
        "latent",
        "coefficient",
        "prediction_float32",
        "residual_float32",
        "prediction_float64",
        "residual_float64",
    }
    for index, (report, field, layer) in enumerate(
        zip(raw, fields, reconstruction, strict=True)
    ):
        if (
            not isinstance(report, Mapping)
            or set(report) != {"layer", "rows", "normalized_mse"}
            or report.get("layer") != index
            or report.get("rows") != expected_rows
            or field.get("index") != index
            or field.get("mapping") is not True
            or field.get("layer", {}).get("valid") is not True
            or field.get("rows", {}).get("valid") is not True
            or layer.get("layer") != index
            or layer.get("source_layer") != expected_sources[index]
            or layer.get("rows") != expected_rows
            or not required_tensors <= set(layer)
            or any(
                set(layer[name])
                != {"shape", "dtype", "finite", "maximum_absolute_value"}
                for name in required_tensors
            )
            or not all(
                key in layer
                for key in (
                    "mse_float32",
                    "mse_float32_finite",
                    "mse_float64",
                    "mse_float64_finite",
                    "coefficient_sha256_before_diagnostic",
                    "coefficient_sha256_after_diagnostic",
                    "coefficient_unchanged_by_diagnostic",
                    "decoder_layer_sha256_after_copy",
                )
            )
            or layer.get("coefficient_unchanged_by_diagnostic") is not True
            or layer.get("coefficient_sha256_before_diagnostic")
            != layer.get("coefficient_sha256_after_diagnostic")
            or layer.get("decoder_layer_sha256_after_copy")
            != layer.get("coefficient_sha256_before_diagnostic")
        ):
            raise ValueError(f"diagnostic layer evidence changed at layer {index}")
        mse = report["normalized_mse"]
        if not isinstance(mse, (int, float)) or isinstance(mse, bool):
            raise ValueError("raw report MSE type changed")
        if not math.isfinite(float(mse)):
            nonfinite_reports += 1
            if field.get("normalized_mse", {}).get("finite") is not False:
                raise ValueError("nonfinite raw report was not classified")
    if nonfinite_reports < 1:
        raise ValueError("frozen helper failure lacks a nonfinite raw report")
    if (
        not isinstance(before, Mapping)
        or before != after
        or before != final
        or before.get("finite") is not True
        or sink.get("reconstruction_parameter_unchanged") is not True
        or sink.get("all_parameters_finite") is not True
    ):
        raise ValueError(
            "diagnostic changed the fitted adapter or found nonfinite parameters"
        )
    return {
        "exact_helper_failure": True,
        "teachers_complete": True,
        "all_layers_captured": True,
        "nonfinite_report_reproduced": True,
        "parameters_finite_and_unchanged": True,
        "diagnostic_evidence_complete": True,
    }


def verify_source_evidence(
    protocol: Mapping[str, Any],
    v1_protocol: Mapping[str, Any],
    payload: Mapping[str, Any],
    captures_path: Path,
    pilot: Any,
) -> dict[str, Any]:
    run = json.loads(check(protocol["v1_run_record"]).read_text())
    before = json.loads(check(protocol["source_parameter_before"]).read_text())
    after = json.loads(check(protocol["source_parameter_after"]).read_text())
    cleanup = json.loads(check(protocol["source_cleanup"]).read_text())
    captures = json.loads(captures_path.read_text())
    case_ids = [str(case["id"]) for case in payload["cases"]]
    if (
        run.get("protocol_sha256") != V1_PROTOCOL_SHA256
        or before != after
        or before.get("manifest_sha256") != SOURCE_MANIFEST_SHA256
        or before.get("finite") is not True
        or cleanup.get("strict_zero") is not True
        or set(captures) != set(case_ids)
        or len(captures) != 160
    ):
        raise ValueError("v1 source stage evidence changed")
    selected = set(payload["initialization_ids"])
    if len(selected) != 16 or not selected <= set(payload["training_ids"]):
        raise ValueError("initialization TRAIN inventory changed")
    indexed = {str(case["id"]): case for case in payload["cases"]}
    for case_id, record in captures.items():
        pilot.check(record["file"])
        if record.get("article_sha256") != indexed[case_id]["article_sha256"]:
            raise ValueError("source capture article binding changed")
    for case_id in payload["initialization_ids"]:
        record = captures[case_id]
        expected = indexed[case_id]["render_checks"]["phi3"]["prefix_ids"]
        proof = record.get("prefill_proof", {})
        trace = record.get("source_only_trace")
        consumed = proof.get("consumed_input_ids")
        digest = hashlib.sha256(
            json.dumps(consumed, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        nested_digest = hashlib.sha256(
            json.dumps([consumed], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if (
            record.get("shape") != [32, expected["count"], 6144]
            or proof.get("input_tokens") != expected["count"]
            or proof.get("resulting_cache_tokens") != expected["count"]
            or digest != expected["sha256"]
            or proof.get("input_ids_sha256") != nested_digest
            or not isinstance(trace, list)
            or len(trace) != 1
        ):
            raise ValueError(
                "selected source capture geometry or prefill proof changed"
            )
        row = trace[0]
        if (
            row.get("model_id") != "phi3"
            or row.get("purpose") != "source-prefix-capture"
            or row.get("input_tokens") != expected["count"]
            or row.get("input_ids_sha256") != nested_digest
            or row.get("cache_present") is not False
            or row.get("cache_seq_length") != 0
            or row.get("used_native_prefix") is not True
            or row.get("generated_native_prefix") is not True
            or row.get("prefix_tokens_forwarded") != expected["count"]
        ):
            raise ValueError("selected source-only trace changed")
    return {
        "captures": captures,
        "selected_ids": payload["initialization_ids"],
        "all_capture_files_verified": True,
        "capture_count": 160,
        "model_manifest_sha256": before["manifest_sha256"],
        "source_cleanup_strict_zero": True,
        "v1_data_sha256": v1_protocol["data"]["sha256"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    if not isinstance(args.protocol, Path):
        raise TypeError("--protocol must resolve to a path")
    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "quality_certified": False,
        "promotion_allowed": False,
        "training_performed": False,
        "dev_accessed": False,
    }
    output: Path | None = None
    lock = None
    runtime = None
    torch = None
    cleanup: dict[str, Any] | None = None
    primary: BaseException | None = None
    started = time.monotonic()

    def timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("initializer diagnostic exceeded 600 seconds")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(600)
    try:
        protocol, v1_path, captures_path = validate_protocol(
            args.protocol, args.protocol_sha256
        )
        output = Path(protocol["output_root"])
        output.mkdir()
        report["protocol_sha256"] = args.protocol_sha256
        report["v1_protocol_sha256"] = V1_PROTOCOL_SHA256
        report["source_captures_index_sha256"] = CAPTURES_SHA256
        v1_raw = json.loads(v1_path.read_text())
        for record in [
            *v1_raw["code"].values(),
            v1_raw["manifest"],
            v1_raw["data"],
            v1_raw["plan"],
        ]:
            check(record)
        code_root = check(v1_raw["code"]["driver"]).parent
        sys.path.insert(0, str(code_root))
        pilot = importlib.import_module("pilot_driver")
        pilot_file = getattr(pilot, "__file__", None)
        if (
            not isinstance(pilot_file, str)
            or Path(pilot_file).resolve() != check(v1_raw["code"]["driver"]).resolve()
        ):
            raise ValueError("bound v1 driver import changed")
        v1_protocol, payload = pilot.validate(v1_path, V1_PROTOCOL_SHA256)
        if (
            protocol.get("data_sha256") != v1_protocol["data"]["sha256"]
            or protocol.get("initialization_ids_sha256")
            != payload["initialization_ids_sha256"]
        ):
            raise ValueError("diagnostic data binding changed")
        source = verify_source_evidence(
            protocol, v1_protocol, payload, captures_path, pilot
        )
        captures = source.pop("captures")
        report["source_reuse"] = source
        report["failed_attempt"] = verify_failed_attempt(protocol)

        guard = importlib.import_module("resource_guard")
        if (
            protocol["cuda"] != v1_protocol["cuda"]
            or protocol["runtime_versions"] != v1_protocol["runtime_versions"]
        ):
            raise ValueError("diagnostic runtime contract differs from v1")
        if {
            key: importlib.metadata.version(key) for key in guard.VERSIONS
        } != guard.VERSIONS:
            raise ValueError("runtime package versions changed")
        setattr(guard, "ROOT", output)
        lock_path = Path(protocol["lock"]["path"])
        lock = lock_path.open("r+")
        stat = os.fstat(lock.fileno())
        if protocol["lock"] != v1_protocol["lock"] or (stat.st_dev, stat.st_ino) != (
            protocol["lock"]["device"],
            protocol["lock"]["inode"],
        ):
            raise ValueError("persistent lock binding changed")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        admission = guard.resources(protocol, admission=True)
        report["admission"] = admission
        os.environ.update(
            {
                "CUDA_VISIBLE_DEVICES": GPU_UUID,
                "USE_TF": "0",
                "USE_FLAX": "0",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        import torch as loaded_torch
        import transformers

        torch = loaded_torch
        rendering = importlib.import_module("mesh_rendering")
        roster = importlib.import_module("roster_runtime")
        fresh = importlib.import_module("fresh_adapter_init")
        adapter_module = importlib.import_module("mesh_adapter")
        torch.set_num_threads(8)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
        torch.use_deterministic_algorithms(True)
        torch.cuda.set_device(0)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(
            protocol["cuda"]["allocator_limit_bytes"] / total, 0
        )
        torch.manual_seed(2026100103)

        manifest = json.loads(pilot.check(v1_protocol["manifest"]).read_text())
        runtime = roster.NativeRuntime(
            torch, transformers, rendering, manifest, "granite", "cuda:0"
        )
        model_before = roster.parameter_manifest(torch, runtime.model)
        progress: list[dict[str, Any]] = []

        def teacher_monitor(row: Mapping[str, Any]) -> None:
            progress.append(
                {
                    "progress": dict(row),
                    "resources": guard.resources(protocol, admission=False),
                }
            )

        pairs, declarations = pilot._initialization_pairs(
            runtime, payload, captures, torch, teacher_monitor
        )
        sink: dict[str, Any] = {}
        probe_class = probing_adapter(
            adapter_module.PositionAwareAdapter, torch, roster, sink
        )
        helper_error: dict[str, Any] | None = None
        try:
            fresh.init_from_paired_captures(
                pairs,
                predeclared=declarations,
                training_case_ids=payload["training_ids"],
                adapter_class=probe_class,
                rendering=rendering,
                torch=torch,
                seed=2026100103,
            )
            helper_succeeded = True
        except BaseException as error:
            helper_succeeded = False
            helper_error = {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            }
            traceback.clear_frames(error.__traceback__)
        adapter = sink.pop("adapter", None)
        if adapter is not None:
            sink["final_adapter_manifest"] = roster.parameter_manifest(torch, adapter)
            sink["all_parameters_finite"] = (
                sink["final_adapter_manifest"].get("finite") is True
            )
            del adapter
        expected_rows = sum(
            min(16384 // 16, int(pair["target"].shape[1])) for pair in pairs
        )
        evidence_checks = validate_diagnostic_evidence(
            helper_succeeded=helper_succeeded,
            helper_error=helper_error,
            sink=sink,
            progress=progress,
            declarations=declarations,
            initialization_ids=payload["initialization_ids"],
            expected_rows=expected_rows,
        )
        model_after = roster.parameter_manifest(torch, runtime.model)
        if model_before != model_after or model_before.get("finite") is not True:
            raise ValueError("frozen Granite model changed")
        report.update(
            {
                "helper_succeeded": helper_succeeded,
                "helper_error": helper_error,
                "initialization_case_ids": payload["initialization_ids"],
                "teacher_progress": progress,
                "teacher_count": len(progress),
                "declaration_count": len(declarations),
                "raw_diagnostic": sink,
                "evidence_checks": evidence_checks,
                "granite_parameter_manifest": model_before,
                "granite_frozen": True,
                "elapsed_seconds_before_cleanup": time.monotonic() - started,
            }
        )
        signal.alarm(0)
    except BaseException as error:
        primary = error
        report["execution_error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        traceback.clear_frames(error.__traceback__)
    finally:
        signal.alarm(0)
        if torch is not None:
            try:
                roster = sys.modules.get("roster_runtime")
                if roster is not None:
                    cleanup = roster._final_cleanup(torch, runtime)
            except BaseException as error:
                report["cleanup_error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                }
                if primary is None:
                    primary = error
        report["cleanup"] = cleanup
        report["strict_zero_cleanup"] = (
            cleanup is not None and cleanup.get("strict_zero") is True
        )
        report["elapsed_seconds"] = time.monotonic() - started
        report["diagnostic_complete"] = (
            primary is None
            and report["strict_zero_cleanup"] is True
            and report.get("evidence_checks", {}).get("diagnostic_evidence_complete")
            is True
        )
        if lock is not None:
            lock.close()
        if output is not None:
            write(output / "diagnostic-report.json", report)
    return 0 if report.get("diagnostic_complete") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
