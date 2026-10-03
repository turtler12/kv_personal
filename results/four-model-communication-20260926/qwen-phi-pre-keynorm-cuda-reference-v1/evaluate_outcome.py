"""Independent metadata replay for native pre-key-normalization probe."""

from __future__ import annotations

import argparse

import hashlib

import importlib.util

import json

import math

import os

from pathlib import Path

import tempfile

from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent

FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}

RESULT_SCHEMA = "qwen-phi-pre-keynorm-cuda-reference-probe-result/v1"

COMPARISON_SCHEMA = "qwen-phi-pre-keynorm-cuda-reference-probe-comparison/v1"

PRIMARY_MAPPING = [
    1,
    1,
    2,
    2,
    7,
    7,
    8,
    8,
    9,
    9,
    9,
    22,
    22,
    22,
    22,
    23,
    23,
    23,
    23,
    26,
    26,
    27,
    27,
    27,
    30,
    30,
    30,
    30,
    30,
    35,
    35,
    35,
]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain an object")
    return value


def same_binding(value: Mapping[str, Any], path: Path, suffix: str) -> None:
    if (
        set(value) != {"path", "bytes", "sha256"}
        or not str(value["path"]).endswith(suffix)
        or value["bytes"] != path.stat().st_size
        or value["sha256"] != digest(path)
    ):
        raise ValueError(f"binding changed for {suffix}")


def flags(value: Mapping[str, Any]) -> None:
    if any(value.get(key) is not expected for key, expected in FLAGS.items()):
        raise ValueError("publication flags changed")


def module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def _alias(name: str) -> Path:
    candidates = (ROOT / "upload-v1" / name, ROOT / name)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(name)


def _score(value: Mapping[str, Any], documents: int, *, full: bool) -> None:
    required = {
        "documents",
        "samples_per_document",
        "sse",
        "total",
        "pooled_r2",
        "document_r2",
        "article_macro_r2",
    }
    if (
        set(value) != required
        or value["documents"] != documents
        or value["samples_per_document"] != 8
    ):
        raise ValueError("score schema changed")
    rows = value["document_r2"]
    if not isinstance(rows, list) or len(rows) != documents:
        raise ValueError("document score inventory changed")
    numeric = [
        value[key] for key in ("sse", "total", "pooled_r2", "article_macro_r2")
    ] + rows
    if any(
        isinstance(item, bool)
        or not isinstance(item, (int, float))
        or not math.isfinite(item)
        for item in numeric
    ):
        raise ValueError("score is nonfinite")
    if value["total"] <= 0 or not math.isclose(
        math.fsum(rows) / documents, value["article_macro_r2"], rel_tol=0, abs_tol=1e-12
    ):
        raise ValueError("score arithmetic changed")
    pooled = 1.0 - float(value["sse"]) / float(value["total"])
    if not math.isclose(pooled, float(value["pooled_r2"]), rel_tol=0, abs_tol=1e-12):
        raise ValueError("pooled score arithmetic changed")
    if full and value["sse"] < 0:
        raise ValueError("score error is negative")


def _ridge(
    value: Mapping[str, Any],
    fit_samples: int,
    eval_samples: int,
    documents: int,
    blocks: int,
) -> None:
    if set(value) != {
        "fit_samples",
        "eval_samples",
        "target_width",
        "target_fit_mean_finite",
        "kernel",
        "fit",
        "eval",
        "features",
    }:
        raise ValueError("ridge result keys changed")
    if (
        value["fit_samples"] != fit_samples
        or value["eval_samples"] != eval_samples
        or value["target_width"] != 3072
        or value["target_fit_mean_finite"] is not True
    ):
        raise ValueError("ridge result geometry changed")
    features = value["features"]
    widths = [2048] * blocks
    if features != {
        "blocks": blocks,
        "block_widths": widths,
        "combined_width": 2048 * blocks,
        "projected_width": None,
        "scale_floor": 1e-6,
        "fit_only_normalization": True,
        "minimum_scales": features.get("minimum_scales"),
        "maximum_scales": features.get("maximum_scales"),
    }:
        raise ValueError("FIT-only feature contract changed")
    for scales in (features["minimum_scales"], features["maximum_scales"]):
        if (
            not isinstance(scales, list)
            or len(scales) != blocks
            or any(
                not isinstance(item, (int, float))
                or isinstance(item, bool)
                or not math.isfinite(item)
                for item in scales
            )
        ):
            raise ValueError("feature scale evidence changed")
    kernel = value["kernel"]
    if (
        kernel.get("samples") != fit_samples
        or kernel.get("ridge_fraction") != 0.01
        or not isinstance(kernel.get("eigenvalues"), list)
        or len(kernel["eigenvalues"]) != fit_samples
        or any(
            not isinstance(item, (int, float)) or not math.isfinite(item) or item < 0
            for item in kernel["eigenvalues"]
        )
    ):
        raise ValueError("kernel evidence changed")
    for section, count in (("fit", fit_samples // 8), ("eval", documents)):
        if set(value[section]) != {"k", "v"}:
            raise ValueError("K/V inventory changed")
        _score(value[section]["k"], count, full=True)
        _score(value[section]["v"], count, full=True)


def _inputs(
    result: Mapping[str, Any],
    run: Path,
    cases: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> None:
    path = run / "input-identities.json"
    same_binding(result["input_identities"], path, "/input-identities.json")
    value = load(path)
    flags(value)
    if (
        set(value) != {"schema", "before", "after", "unchanged", *FLAGS}
        or value.get("schema") != "qwen-phi-pre-keynorm-input-identities/v1"
        or value.get("unchanged") is not True
        or value.get("before") != value.get("after")
    ):
        raise ValueError("input identity changed")
    rows = {row["case_id"]: row for row in manifest["rows"]}
    before = value["before"]
    if len(before) != 128 or [row["case_id"] for row in before] != [
        case["case_id"] for case in cases
    ]:
        raise ValueError("input case order changed")
    for case, identity in zip(cases, before, strict=True):
        expected_sample = rows[case["case_id"]]["sample"]
        for actual, expected in (
            (identity["source"], case["capture"]["file"]),
            (identity["sample"], expected_sample),
        ):
            if (
                actual["path"] != expected["path"]
                or actual["bytes"] != expected["bytes"]
                or actual["sha256"] != expected["sha256"]
            ):
                raise ValueError("bound historical input identity changed")


def _lifecycle(
    run: Path, result_path: Path, protocol_sha256: str, expected_remote_run: Path
) -> None:
    parent = run.parent
    for marker in (run / "FAILED.json", parent / "dispatch-failed.json"):
        if marker.exists():
            raise ValueError("failure marker exists")
    run_receipt, work, cleanup = (
        load(run / "RUN.json"),
        load(run / "WORK-COMPLETE.json"),
        load(run / "cleanup.json"),
    )
    dispatch, monitor, launch, exit_receipt = (
        load(parent / "dispatch.json"),
        load(parent / "monitor-launch.json"),
        load(parent / "launch.json"),
        load(parent / "exit.json"),
    )
    for value in (run_receipt, work, dispatch, monitor, launch, exit_receipt):
        flags(value)
    if (
        set(run_receipt) != {"schema", "protocol_sha256", "pid", *FLAGS}
        or set(work)
        != {
            "schema",
            "protocol_sha256",
            "result",
            "cleanup",
            "exit_status",
            *FLAGS,
        }
        or set(dispatch)
        != {"unix", "protocol_sha256", "cublas_workspace_config", *FLAGS}
        or set(monitor)
        != {"monitor_pid", "unix", "output", "cublas_workspace_config", *FLAGS}
        or set(launch)
        != {"pid", "monitor_pid", "started_unix", "cublas_workspace_config", *FLAGS}
        or set(exit_receipt)
        != {
            "unix",
            "returncode",
            "timed_out",
            "pid",
            "signals_received",
            "error",
            "cublas_workspace_config",
            *FLAGS,
        }
    ):
        raise ValueError("terminal receipt keys changed")
    pid = run_receipt.get("pid")
    timestamps = (
        dispatch["unix"],
        monitor["unix"],
        launch["started_unix"],
        exit_receipt["unix"],
    )
    if (
        run_receipt.get("schema") != RESULT_SCHEMA
        or run_receipt.get("protocol_sha256") != protocol_sha256
        or type(pid) is not int
        or pid <= 0
        or launch.get("pid") != pid
        or exit_receipt.get("pid") != pid
        or exit_receipt.get("returncode") != 0
        or exit_receipt.get("timed_out") is not False
        or exit_receipt.get("signals_received") != []
        or exit_receipt.get("error") is not None
        or launch.get("monitor_pid") != monitor.get("monitor_pid")
        or dispatch.get("protocol_sha256") != protocol_sha256
        or monitor.get("output") != str(expected_remote_run)
        or any(
            value.get("cublas_workspace_config") != ":4096:8"
            for value in (dispatch, monitor, launch, exit_receipt)
        )
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
            for value in timestamps
        )
        or dispatch["unix"] > monitor["unix"]
        or exit_receipt["unix"] < launch["started_unix"]
        or work.get("schema") != RESULT_SCHEMA
        or work.get("protocol_sha256") != protocol_sha256
        or work.get("exit_status") != 0
        or cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    ):
        raise ValueError("successful lifecycle closure changed")
    same_binding(work["result"], result_path, "/result.json")
    same_binding(work["cleanup"], run / "cleanup.json", "/cleanup.json")
    progress = [
        json.loads(line) for line in (run / "progress.jsonl").read_text().splitlines()
    ]
    if progress != [
        {"stage": "source", "completed": index, "total": 128} for index in range(1, 129)
    ]:
        raise ValueError("progress journal changed")


def _resources(
    result: Mapping[str, Any], protocol_value: Mapping[str, Any], run_pid: int
) -> None:
    rows = result["resource_observations"]
    expected = [
        "source-model-loaded",
        *[f"source-{i}" for i in range(1, 129)],
        "source-features-frozen",
        "source-cleanup",
        *[f"layer-{i}" for i in range(32)],
    ]
    if not isinstance(rows, list) or [row.get("stage") for row in rows] != expected:
        raise ValueError("resource observation order changed")
    cuda = protocol_value["cuda"]
    for row in rows:
        if set(row) != {
            "stage",
            "owners",
            "protected_pid_present",
            "foreign_owner_present",
            "process_bytes",
            "host_rss_bytes",
            "allocated_bytes",
            "reserved_bytes",
            "peak_reserved_bytes",
        }:
            raise ValueError("resource observation keys changed")
        numeric = (
            "process_bytes",
            "host_rss_bytes",
            "allocated_bytes",
            "reserved_bytes",
            "peak_reserved_bytes",
        )
        if any(type(row.get(key)) is not int or row[key] < 0 for key in numeric):
            raise ValueError("resource observation changed")
        if (
            row["process_bytes"] > cuda["process_ceiling_bytes"]
            or row["host_rss_bytes"] > cuda["host_rss_ceiling_bytes"]
            or row["peak_reserved_bytes"] > cuda["allocator_limit_bytes"]
            or row.get("protected_pid_present") is not True
            or row.get("foreign_owner_present") is not False
        ):
            raise ValueError("resource ceiling evidence failed")
        owners = row["owners"]
        if (
            not isinstance(owners, list)
            or any(set(owner) != {"gpu_uuid", "pid", "memory_mib"} for owner in owners)
            or {owner["pid"] for owner in owners} != {cuda["protected_pid"], run_pid}
            or any(owner["gpu_uuid"] != cuda["gpu_uuid"] for owner in owners)
        ):
            raise ValueError("resource owner evidence changed")


def _admission(
    result: Mapping[str, Any], run: Path, protocol_value: Mapping[str, Any]
) -> None:
    path = run / "admission.json"
    same_binding(result["admission"], path, "/admission.json")
    value = load(path)
    flags(value)
    if set(value) != {"schema", "owners", "free_bytes", "host_available_bytes", *FLAGS}:
        raise ValueError("admission keys changed")
    owners = value["owners"]
    cuda = protocol_value["cuda"]
    if (
        value.get("schema") != "qwen-phi-pre-keynorm-admission/v1"
        or not isinstance(owners, list)
        or len(owners) != 1
        or set(owners[0]) != {"gpu_uuid", "pid", "memory_mib"}
        or owners[0]["gpu_uuid"] != cuda["gpu_uuid"]
        or owners[0]["pid"] != cuda["protected_pid"]
        or type(owners[0]["memory_mib"]) is not int
        or owners[0]["memory_mib"] < 0
        or type(value["free_bytes"]) is not int
        or value["free_bytes"] < cuda["minimum_free_bytes"]
        or type(value["host_available_bytes"]) is not int
        or value["host_available_bytes"] < cuda["host_rss_ceiling_bytes"]
    ):
        raise ValueError("admission evidence changed")


def _canonical(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _model_and_cleanup(result: Mapping[str, Any], run: Path) -> None:
    before_path = run / "model-before.json"
    after_path = run / "model-after.json"
    cleanup_path = run / "source-cleanup.json"
    same_binding(result["model_before"], before_path, "/model-before.json")
    same_binding(result["model_after"], after_path, "/model-after.json")
    same_binding(result["source_cleanup"], cleanup_path, "/source-cleanup.json")
    before, after = load(before_path), load(after_path)
    if before != after:
        raise ValueError("frozen source model changed")
    if set(before) != {"tensor_count", "finite", "tensors", "manifest_sha256"}:
        raise ValueError("source model manifest keys changed")
    tensors = before["tensors"]
    body = {key: before[key] for key in ("tensor_count", "finite", "tensors")}
    if (
        before["finite"] is not True
        or type(before["tensor_count"]) is not int
        or not isinstance(tensors, list)
        or before["tensor_count"] != len(tensors)
        or before["manifest_sha256"] != _canonical(body)
    ):
        raise ValueError("source model manifest changed")
    names: list[str] = []
    for row in tensors:
        if set(row) != {
            "name",
            "shape",
            "count",
            "dtype",
            "device",
            "native_sha256",
            "finite",
        }:
            raise ValueError("source tensor manifest keys changed")
        names.append(row["name"])
        if (
            not isinstance(row["name"], str)
            or not isinstance(row["shape"], list)
            or any(type(item) is not int or item < 0 for item in row["shape"])
            or type(row["count"]) is not int
            or row["count"] != math.prod(row["shape"])
            or row["dtype"] not in {"torch.float16", "torch.float32"}
            or row["device"] != "cuda"
            or not isinstance(row["native_sha256"], str)
            or len(row["native_sha256"]) != 64
            or row["finite"] is not True
        ):
            raise ValueError("source tensor manifest changed")
    if names != sorted(set(names)):
        raise ValueError("source tensor names changed")
    cleanup = load(cleanup_path)
    if cleanup != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}:
        raise ValueError("source cleanup changed")


def write(path: Path, value: Mapping[str, Any]) -> None:
    temporary: Path | None = None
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, evaluate(args.run, args.protocol, args.protocol_sha256))


INPUT_ALIASES = {
    "cases": "cases-v1.json",
    "frozen_mappings": "FROZEN-MAPPINGS.json",
    "layer_audit_acceptance": "layer-audit-acceptance.json",
    "receiver_completion_acceptance": "receiver-completion-acceptance-v1.json",
    "sample_independent_acceptance": "sample-independent-acceptance-v1.json",
    "sample_manifest": "sample-manifest-v1.json",
    "sample_physical_completion": "sample-physical-completion-v1.json",
    "source_physical_completion": "source-physical-completion-v1.json",
    "roster_manifest": "roster-manifest-v1.json",
    "token_alignment_acceptance": "token-alignment-acceptance-v1.json",
    "parent_failed": "parent-failed-v1.json",
    "parity_diagnostic_acceptance": "parity-diagnostic-acceptance-v1.json",
    "source_rms_plan_approval": "source-rms-plan-approval-v1.json",
    "plan_approval": "prospective-plan-approval-v1.json",
    "pre_keynorm_parent_protocol": "pre-keynorm-parent-protocol-v1.json",
    "pre_keynorm_parent_failed": "pre-keynorm-parent-failed-v1.json",
    "pre_keynorm_parent_failure_closure": "pre-keynorm-parent-failure-closure-v1.json",
    "cuda_diagnostic_report": "pre-keynorm-cuda-diagnostic-report-v1.json",
    "cuda_diagnostic_closure": "pre-keynorm-cuda-diagnostic-closure-v1.json",
    "cuda_diagnostic_acceptance": "pre-keynorm-cuda-diagnostic-acceptance-v1.json",
}


def protocol(path: Path, sha256: str) -> dict[str, Any]:
    value = load(path)
    if (
        digest(path) != sha256
        or value.get("schema") != "qwen-phi-pre-keynorm-cuda-reference-probe-protocol/v1"
    ):
        raise ValueError("protocol identity changed")
    if (
        set(value)
        != {
            "schema",
            "worker_id",
            "output_root",
            "timeout_seconds",
            "splits",
            "mapping",
            "math",
            "source_runtime",
            "cuda",
            "lock",
            "code",
            "inputs",
            "feature_freeze",
            "flags",
        }
        or value.get("worker_id") != "gh200"
        or value.get("timeout_seconds") != 900
        or value.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/qwen-phi-pre-keynorm-cuda-reference-v1/attempt-v1/gh200"
        or value.get("splits")
        != {"fit": 32, "selection": 32, "validation": 64, "samples_per_document": 8}
        or value.get("math")
        != {
            "ridge_fraction": 0.01,
            "bootstrap_seed": 2026100214,
            "bootstrap_samples": 10000,
            "normalization_scale_floor": 1e-6,
        }
        or value.get("flags") != FLAGS
        or value.get("mapping")
        != {
            "name": "primary_monotone",
            "source_layers": PRIMARY_MAPPING,
            "anchor_source_layer": 0,
        }
        or value.get("source_runtime")
        != {
            "alias": "qwen3",
            "model_load_dtype": "float16",
            "execution_dtype": "float16",
            "attention_implementation": "eager",
            "target_model_loaded": False,
        }
        or value.get("cuda")
        != {
            "device": "cuda:0",
            "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
            "protected_pid": 25085,
            "minimum_free_bytes": 50 * 2**30,
            "allocator_limit_bytes": 44 * 2**30,
            "process_ceiling_bytes": 48 * 2**30,
            "host_rss_ceiling_bytes": 64 * 2**30,
        }
        or value.get("lock")
        != {
            "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
            "device": 64769,
            "inode": 19190451,
        }
    ):
        raise ValueError("protocol science contract changed")
    if set(value["code"]) != {
        "PLAN.md",
        "mesh_architectures.py",
        "mesh_rendering.py",
        "multi_source_probe.py",
        "probe_math.py",
        "queue_job.py",
        "pre_keynorm_features.py",
        "pre_keynorm_statistics.py",
        "roster_runtime.py",
        "source_rms_capture.py",
        "transfer_runtime.py",
    }:
        raise ValueError("protocol code inventory changed")
    for name, expected in value["code"].items():
        same_binding(expected, _alias(name), "/" + name)
    if set(value["inputs"]) != set(INPUT_ALIASES):
        raise ValueError("protocol input aliases changed")
    for alias, filename in INPUT_ALIASES.items():
        same_binding(value["inputs"][alias], _alias(filename), "/" + filename)
    immutable_inputs = {
        "pre_keynorm_parent_protocol": "e096e08535e4cad6cc2dd567a079aef29881587399785280fee015e43bd8397d",
        "pre_keynorm_parent_failed": "10afb13d50cfa4f5820ae5a9f3abf19e55a866733aa5db32be5a5d474d46aa26",
        "pre_keynorm_parent_failure_closure": "5d0af210f10bb5e68ace0eaa2a5536e6050a07ae530be67d555b80a032067cf3",
        "cuda_diagnostic_report": "0f4eaf108800ecb0c345f7d637d3e7dd7008335fff875e3f8992d05925b7ea42",
        "cuda_diagnostic_closure": "53eddf366d2d344daf09cbeaf8f8c192c6b3d2bebd77bc593622b6c43eb0aff6",
        "cuda_diagnostic_acceptance": "093048b618fafc98f72a31929b941e8f09d98792ba4e24f2f932c80f8403a665",
    }
    if any(
        value["inputs"][alias]["sha256"] != expected
        for alias, expected in immutable_inputs.items()
    ):
        raise ValueError("CUDA-reference provenance changed")
    if value.get("feature_freeze") != {
        "schema": "qwen-phi-pre-keynorm-feature/v1",
        "arm_order": ["A", "C", "T", "R"],
        "block_order": ["primary", "anchor"],
        "target_loaded_after_all_features_frozen": True,
    }:
        raise ValueError("feature freeze protocol changed")
    return value


def _kernel_replay(kernel: Mapping[str, Any]) -> None:
    eigen = kernel["eigenvalues"]
    trace = math.fsum(eigen)
    ridge = 0.01 * trace / len(eigen)
    expected = {
        "trace": trace,
        "mean_diagonal": trace / len(eigen),
        "ridge_lambda": ridge,
        "effective_rank": trace**2 / math.fsum(x * x for x in eigen),
        "ridge_effective_degrees_of_freedom": math.fsum(x / (x + ridge) for x in eigen),
        "regularized_condition_number": (max(eigen) + ridge) / (min(eigen) + ridge),
    }
    for key, value in expected.items():
        if not math.isclose(kernel[key], value, rel_tol=1e-8, abs_tol=1e-8):
            raise ValueError("kernel statistic does not replay: " + key)
    tolerance = len(eigen) * 2.220446049250313e-16 * max(eigen)
    if kernel["numerical_rank"] != sum(x > tolerance for x in eigen):
        raise ValueError("kernel rank does not replay")


def _layers(rows: Sequence[Mapping[str, Any]], split: str) -> None:
    documents = 32 if split == "selection" else 64
    fit_samples = 256 if split == "selection" else 512
    if len(rows) != 32:
        raise ValueError("layer inventory changed")
    for row in rows:
        if set(row) != {"A", "C", "T", "R", "anchor", "fit_target_mean"}:
            raise ValueError("arm inventory changed")
        for arm in ("A", "C", "T", "R", "anchor"):
            _ridge(
                row[arm],
                fit_samples,
                documents * 8,
                documents,
                1 if arm == "anchor" else 2,
            )
            _kernel_replay(row[arm]["kernel"])
        if set(row["fit_target_mean"]) != {"k", "v"}:
            raise ValueError("FIT mean control changed")
        for value in row["fit_target_mean"].values():
            _score(value, documents, full=True)
            if value["document_r2"] != [0.0] * documents or value["pooled_r2"] != 0:
                raise ValueError("FIT target mean must be zero R2")


def _replay(result: Mapping[str, Any], stats: Any, torch: Any) -> dict[str, Any]:
    selection, outer = result["selection_layers"], result["outer_layers"]
    _layers(selection, "selection")
    _layers(outer, "outer")
    selected = stats.summarize(selection, torch, split="selection")
    tested = stats.summarize(outer, torch, split="outer")
    classification = stats.classify_signal(selected, tested)
    if (
        result["selection"] != selected
        or result["outer"] != tested
        or result["classification"] != classification
    ):
        raise ValueError("producer classification does not replay")
    return classification


def _sha(value: Any) -> None:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(x not in "0123456789abcdef" for x in value)
    ):
        raise ValueError("invalid SHA256")


def _parity(value: Mapping[str, Any]) -> None:
    expected = {
        "fresh_historical_key",
        "fresh_historical_value",
        "native_keynorm_cuda_formula",
        "native_keynorm_cpu_formula_descriptive",
        "restoration_identity_checked",
    }
    if set(value) != expected or value["restoration_identity_checked"] is not False:
        raise ValueError("source parity contract changed")

    def metric(name: str, *, mandatory: bool, reference_device: str | None) -> None:
        evidence = value[name]
        expected_keys = {
            "layers",
            "maximum_normalized_rms_error",
            "maximum_absolute_error_over_reference_rms",
            "normalized_rms_error_limit",
            "maximum_absolute_error_over_reference_rms_limit",
            "reference_rms_floor",
            "passed",
            "admission_gate",
        }
        if reference_device is not None:
            expected_keys.add("reference_device")
        if not mandatory:
            expected_keys.add("descriptive_only")
        if (
            set(evidence) != expected_keys
            or evidence["normalized_rms_error_limit"] != 0.002
            or evidence["maximum_absolute_error_over_reference_rms_limit"] != 0.01
            or evidence["reference_rms_floor"] != 1e-8
            or evidence["admission_gate"] is not mandatory
            or (mandatory and evidence["passed"] is not True)
            or (reference_device is not None and evidence["reference_device"] != reference_device)
            or (not mandatory and evidence["descriptive_only"] is not True)
            or len(evidence["layers"]) != 36
        ):
            raise ValueError("parity thresholds or inventory changed")
        for layer, row in enumerate(evidence["layers"]):
            if set(row) != {
                "layer",
                "normalized_rms_error",
                "maximum_absolute_error_over_reference_rms",
                "passed",
            } or row["layer"] != layer:
                raise ValueError("parity layer changed")
            expected_pass = True
            for key, limit in (
                ("normalized_rms_error", 0.002),
                ("maximum_absolute_error_over_reference_rms", 0.01),
            ):
                if not math.isfinite(row[key]) or row[key] < 0:
                    raise ValueError("source parity metric is invalid")
                expected_pass = expected_pass and row[key] <= limit
            if row["passed"] is not expected_pass or (mandatory and not expected_pass):
                raise ValueError("source parity guard changed")
        if evidence["maximum_normalized_rms_error"] != max(
            r["normalized_rms_error"] for r in evidence["layers"]
        ) or evidence["maximum_absolute_error_over_reference_rms"] != max(
            r["maximum_absolute_error_over_reference_rms"] for r in evidence["layers"]
        ):
            raise ValueError("parity maxima do not replay")
        if evidence["passed"] is not all(row["passed"] for row in evidence["layers"]):
            raise ValueError("parity aggregate changed")

    metric("fresh_historical_key", mandatory=True, reference_device=None)
    metric("fresh_historical_value", mandatory=True, reference_device=None)
    metric("native_keynorm_cuda_formula", mandatory=True, reference_device="cuda:0")
    metric(
        "native_keynorm_cpu_formula_descriptive",
        mandatory=False,
        reference_device="cpu",
    )


def _source_evidence(
    result: Mapping[str, Any], run: Path, cases: Sequence[Mapping[str, Any]]
) -> None:
    for key, filename in (
        ("feature_manifest", "feature-manifest.jsonl"),
        ("source_features_frozen", "SOURCE-FEATURES-FROZEN.json"),
        ("source_parity", "source-parity.json"),
    ):
        same_binding(result[key], run / filename, "/" + filename)
    rows = [
        json.loads(line)
        for line in (run / "feature-manifest.jsonl").read_text().splitlines()
    ]
    freeze = load(run / "SOURCE-FEATURES-FROZEN.json")
    parity = load(run / "source-parity.json")
    flags(freeze)
    flags(parity)
    if (
        freeze.get("schema") != "qwen-phi-pre-keynorm-source-features-frozen/v1"
        or freeze.get("protocol_sha256") != result["protocol_sha256"]
        or freeze.get("cases") != 128
        or freeze.get("ordered_case_ids") != [case["case_id"] for case in cases]
        or freeze.get("all_source_guards_passed") is not True
        or freeze.get("feature_files_frozen") is not True
        or freeze.get("target_samples_loaded") is not False
        or freeze.get("scoring_performed") is not False
        or freeze.get("feature_manifest") != result["feature_manifest"]
        or freeze.get("source_parity") != result["source_parity"]
    ):
        raise ValueError("all-source-before-target freeze changed")
    if (
        parity.get("schema") != "qwen-phi-pre-keynorm-source-parity/v1"
        or parity.get("all_128_passed_before_target_load_or_scoring") is not True
        or len(rows) != 128
        or len(parity["cases"]) != 128
    ):
        raise ValueError("source evidence inventory changed")
    for case, row, guard in zip(cases, rows, parity["cases"], strict=True):
        if (
            row["case_id"] != case["case_id"]
            or guard["case_id"] != case["case_id"]
            or row["article_sha256"] != case["article_sha256"]
            or row["audit_split"] != case["audit_split"]
            or row["parity"] != guard["parity"]
            or row["arm_order"] != ["A", "C", "T", "R"]
            or row["block_order"] != ["primary", "anchor"]
        ):
            raise ValueError("feature row identity changed")
        _parity(row["parity"])
        if (
            row["d"]["shape"]
            != [36, case["source_render"]["geometry"]["token_count"], 8]
            or row["aligned_features"]["shape"] != [4, 2, 32, 8, 2048]
            or row["d"]["dtype"] != "torch.float32"
            or row["aligned_features"]["dtype"] != "torch.float32"
        ):
            raise ValueError("feature tensor geometry changed")
        for name in ("d", "aligned_features", "feature_file"):
            _sha(row[name]["sha256"])
        for name in ("source_render", "target_render", "probe_positions"):
            if row[name + "_sha256"] != _canonical(case[name]):
                raise ValueError("feature source geometry hash changed")
        if row["source_capture_identity_sha256"] != _canonical(row["source_input"]):
            raise ValueError("source capture identity hash changed")
        if (
            row["source_input_ids_sha256"]
            != _canonical([case["source_render"]["prefix_ids"]])
            or len(row["trace"]) != 1
            or row["trace"][0].get("input_ids_sha256") != row["source_input_ids_sha256"]
            or row["trace"][0].get("model_id") != "qwen3"
            or row["trace"][0].get("used_native_prefix") is not True
            or row["trace"][0].get("generated_native_prefix") is not True
            or row["trace"][0].get("cache_present") is not False
        ):
            raise ValueError("source input-ID trace changed")
        ev = row["evidence"]
        if (
            ev["arm_order"] != ["A", "C", "T", "R"]
            or ev["block_order"] != ["primary", "anchor"]
            or ev["values_bit_identical_across_arms"] is not True
            or ev["rotated_d_multiset_preserved"] is not True
            or ev["epsilon"] != row["epsilon"]
            or row["epsilon"] <= 0
            or len(ev["d_summaries"]) != 288
        ):
            raise ValueError("arm evidence changed")
        for name in ("pre_overlap_sha256", "post_overlap_sha256"):
            if set(ev[name]) != {"A", "C", "T", "R"}:
                raise ValueError("arm hashes changed")
            for value in ev[name].values():
                _sha(value)
        for name in (
            "historical_value_sha256",
            "aligned_value_sha256",
            "gamma_sha256",
            "gamma_epsilon_sha256",
        ):
            _sha(ev[name])
        if ev["gamma_epsilon_sha256"] != _canonical(
            {"gamma_sha256": ev["gamma_sha256"], "epsilon": ev["epsilon"]}
        ):
            raise ValueError("gamma epsilon identity changed")
        for index, d in enumerate(ev["d_summaries"]):
            if (
                d["layer"] != index // 8
                or d["head"] != index % 8
                or d["tokens"] != row["d"]["shape"][1]
                or not 0 < d["minimum"] <= d["mean"] <= d["maximum"]
                or not all(
                    math.isfinite(x)
                    for x in (
                        d["minimum"],
                        d["mean"],
                        d["maximum"],
                        *d["quantiles"].values(),
                    )
                )
            ):
                raise ValueError("d summary changed")


def evaluate(run: Path, protocol_path: Path, protocol_sha256: str) -> dict[str, Any]:
    protocol_value = protocol(protocol_path, protocol_sha256)
    result_path = run / "result.json"
    result = load(result_path)
    flags(result)
    if (
        result.get("schema") != RESULT_SCHEMA
        or result.get("protocol_sha256") != protocol_sha256
        or result.get("cases") != 128
        or result.get("source_model_loaded") is not True
        or result.get("target_model_loaded") is not False
        or result.get("training_performed") is not False
    ):
        raise ValueError("result scope changed")
    torch = __import__("torch")
    torch.set_num_threads(4)
    stats = module(_alias("pre_keynorm_statistics.py"), "pre_keynorm_outcome_stats")
    replay = _replay(result, stats, torch)
    _normalization(result)
    cases = load(_alias("cases-v1.json"))["edges"]["qwen3_to_phi3"]["cases"]
    _source_evidence(result, run, cases)
    _inputs(result, run, cases, load(_alias("sample-manifest-v1.json")))
    _admission(result, run, protocol_value)
    _model_and_cleanup(result, run)
    _resources(result, protocol_value, load(run / "RUN.json")["pid"])
    _lifecycle(
        run,
        result_path,
        protocol_sha256,
        Path(protocol_value["output_root"]) / "run-v1",
    )
    return {
        "schema": COMPARISON_SCHEMA,
        "protocol": binding(protocol_path),
        "result": binding(result_path),
        "run": str(run),
        "independent_replay": replay,
        "historical_tensor_content_rehashed": False,
        "metadata_only_postprocessing": True,
        **FLAGS,
    }


def _normalization(result: Mapping[str, Any]) -> None:
    normalization = result["fit_normalization"]
    if set(normalization) != {"selection", "outer"}:
        raise ValueError("normalization split changed")
    for split in ("selection", "outer"):
        rows = normalization[split]
        if len(rows) != 32:
            raise ValueError("normalization layer inventory changed")
        for index, row in enumerate(rows):
            if set(row) != {"A", "C", "T", "R", "anchor"}:
                raise ValueError("normalization arm inventory changed")
            for arm, value in row.items():
                blocks = 1 if arm == "anchor" else 2
                if (
                    set(value)
                    != {
                        "widths",
                        "means_sha256",
                        "scales_sha256",
                        "minimum_scales",
                        "maximum_scales",
                        "scale_floor",
                        "fit_only",
                    }
                    or value["widths"] != [2048] * blocks
                    or value["scale_floor"] != 1e-6
                    or value["fit_only"] is not True
                ):
                    raise ValueError("normalization contract changed")
                for key in ("means_sha256", "scales_sha256"):
                    if len(value[key]) != blocks:
                        raise ValueError("normalization hash inventory changed")
                    for sha in value[key]:
                        _sha(sha)
                features = result[split + "_layers"][index][arm]["features"]
                if (
                    value["minimum_scales"] != features["minimum_scales"]
                    or value["maximum_scales"] != features["maximum_scales"]
                ):
                    raise ValueError("normalization scales differ from fit")


if __name__ == "__main__":
    main()
