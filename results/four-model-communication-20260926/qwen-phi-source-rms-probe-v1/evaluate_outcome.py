"""Independent metadata replay for the Qwen-to-Phi source-RMS probe."""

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
RESULT_SCHEMA = "qwen-phi-source-rms-probe-result/v1"
COMPARISON_SCHEMA = "qwen-phi-source-rms-probe-comparison/v1"
ARMS = {
    "baseline",
    "treatment",
    "anchor",
    "rotated_rms",
    "fit_mean_rms",
    "fit_target_mean",
}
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
}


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


def protocol(path: Path, sha256: str) -> dict[str, Any]:
    value = load(path)
    if (
        digest(path) != sha256
        or value.get("schema") != "qwen-phi-source-rms-probe-protocol/v1"
    ):
        raise ValueError("protocol identity changed")
    if (
        set(value)
        != {
            "schema", "worker_id", "output_root", "timeout_seconds", "splits",
            "mapping", "math", "source_runtime", "cuda", "lock", "code",
            "inputs", "flags",
        }
        or value.get("worker_id") != "gh200"
        or value.get("timeout_seconds") != 900
        or value.get("output_root")
        != "/home/ubuntu/model-mesh-20260926/qwen-phi-source-rms-probe-v1/attempt-v1/gh200"
        or value.get("splits")
        != {"fit": 32, "selection": 32, "validation": 64, "samples_per_document": 8}
        or value.get("math")
        != {
            "ridge_fraction": 0.01,
            "bootstrap_seed": 2026100213,
            "bootstrap_samples": 10000,
            "fit_mean_equivalence_tolerance": 1e-4,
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
        "PLAN.md", "mesh_architectures.py", "mesh_rendering.py",
        "multi_source_probe.py", "probe_math.py", "queue_job.py",
        "rms_features.py", "rms_statistics.py", "roster_runtime.py",
        "source_rms_capture.py", "transfer_runtime.py",
    }:
        raise ValueError("protocol code inventory changed")
    for name, expected in value["code"].items():
        same_binding(expected, _alias(name), "/" + name)
    if set(value["inputs"]) != set(INPUT_ALIASES):
        raise ValueError("protocol input aliases changed")
    for alias, filename in INPUT_ALIASES.items():
        same_binding(value["inputs"][alias], _alias(filename), "/" + filename)
    return value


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


def _layers(rows: Sequence[Mapping[str, Any]], split: str) -> None:
    documents = 32 if split == "selection" else 64
    fit_samples = 256 if split == "selection" else 512
    eval_samples = documents * 8
    if not isinstance(rows, list) or len(rows) != 32:
        raise ValueError(f"{split} layer inventory changed")
    for row in rows:
        if set(row) != ARMS:
            raise ValueError("arm inventory changed")
        for arm, blocks in (
            ("baseline", 2),
            ("treatment", 2),
            ("anchor", 1),
            ("rotated_rms", 2),
            ("fit_mean_rms", 2),
        ):
            _ridge(row[arm], fit_samples, eval_samples, documents, blocks)
        control = row["fit_target_mean"]
        if set(control) != {"k", "v"}:
            raise ValueError("FIT-mean control changed")
        for channel in ("k", "v"):
            score = control[channel]
            if set(score) != {
                "document_r2",
                "article_macro_r2",
                "pooled_r2",
                "sse",
                "total",
            }:
                raise ValueError("FIT-mean score keys changed")
            if (
                score["document_r2"] != [0.0] * documents
                or score["article_macro_r2"] != 0.0
                or score["pooled_r2"] != 0.0
            ):
                raise ValueError("FIT-mean score changed")


def _replay(result: Mapping[str, Any], stats: Any, torch: Any) -> dict[str, Any]:
    selection_rows = result["selection_layers"]
    outer_rows = result["outer_layers"]
    _layers(selection_rows, "selection")
    _layers(outer_rows, "outer")
    selection = stats.summarize_split(
        [row["baseline"] for row in selection_rows],
        [row["treatment"] for row in selection_rows],
        [row["rotated_rms"] for row in selection_rows],
        [row["fit_mean_rms"] for row in selection_rows],
        torch,
        split="selection",
    )
    outer = stats.summarize_split(
        [row["baseline"] for row in outer_rows],
        [row["treatment"] for row in outer_rows],
        [row["rotated_rms"] for row in outer_rows],
        [row["fit_mean_rms"] for row in outer_rows],
        torch,
        split="outer",
    )
    classification = stats.classify_signal(selection, outer)
    if (
        result["selection"] != selection
        or result["outer"] != outer
        or result["classification"] != classification
    ):
        raise ValueError("producer classification does not replay")
    return classification


def _parity_metric(value: Mapping[str, Any], name: str) -> None:
    if set(value) != {
        "per_layer_nrmse",
        "per_layer_maximum_absolute_over_reference_rms",
        "maximum_nrmse",
        "maximum_absolute_over_reference_rms",
    }:
        raise ValueError(f"{name} metric keys changed")
    nrmse = value["per_layer_nrmse"]
    maximum = value["per_layer_maximum_absolute_over_reference_rms"]
    if (
        not isinstance(nrmse, list)
        or not isinstance(maximum, list)
        or len(nrmse) != 36
        or len(maximum) != 36
        or any(
            isinstance(item, bool) or not isinstance(item, (int, float)) or not math.isfinite(item)
            for item in (*nrmse, *maximum)
        )
        or value["maximum_nrmse"] != max(nrmse)
        or value["maximum_absolute_over_reference_rms"] != max(maximum)
        or value["maximum_nrmse"] > 0.002
        or value["maximum_absolute_over_reference_rms"] > 0.01
    ):
        raise ValueError(f"{name} parity changed")


def _normalization_metric(value: Mapping[str, Any], name: str) -> None:
    if (
        set(value)
        != {
            "schema", "layers", "tokens", "kv_heads", "head_dim", "epsilon",
            "execution_dtype", "variance_accumulation_dtype",
            "normalized_cast_before_gamma", "native_post_key_parity",
            "restored_key_raw_gamma_parity", "rms_minimum", "rms_maximum",
            "finite", "raw_gamma_is_approximate_reference",
        }
        or value.get("schema") != "qwen-source-key-rms-validation/v1"
        or value.get("layers") != 36
        or value.get("kv_heads") != 8
        or value.get("head_dim") != 128
        or value.get("execution_dtype") != "float16"
        or value.get("variance_accumulation_dtype") != "float32"
        or value.get("normalized_cast_before_gamma") is not True
        or value.get("finite") is not True
        or value.get("raw_gamma_is_approximate_reference") is not True
        or not isinstance(value.get("tokens"), int)
        or value["tokens"] <= 0
        or not isinstance(value.get("epsilon"), (int, float))
        or not math.isfinite(value["epsilon"])
        or value["epsilon"] <= 0
        or not isinstance(value.get("rms_minimum"), (int, float))
        or not isinstance(value.get("rms_maximum"), (int, float))
        or value["rms_minimum"] <= 0
        or value["rms_maximum"] < value["rms_minimum"]
    ):
        raise ValueError(f"{name} normalization domain changed")
    for key in ("native_post_key_parity", "restored_key_raw_gamma_parity"):
        metric = value.get(key)
        if (
            not isinstance(metric, Mapping)
            or set(metric)
            != {
                "layers", "maximum_normalized_rms_error",
                "maximum_absolute_error_over_reference_rms",
                "normalized_rms_error_limit",
                "maximum_absolute_error_over_reference_rms_limit",
                "reference_rms_floor", "passed",
            }
            or metric.get("passed") is not True
            or metric.get("normalized_rms_error_limit") != 0.002
            or metric.get("maximum_absolute_error_over_reference_rms_limit") != 0.01
            or metric.get("reference_rms_floor") != 1e-8
        ):
            raise ValueError(f"{name} normalization parity changed")
        rows = metric.get("layers")
        if not isinstance(rows, list) or len(rows) != 36:
            raise ValueError(f"{name} normalization layer inventory changed")
        for layer, row in enumerate(rows):
            if (
                row.get("layer") != layer
                or row.get("passed") is not True
                or row.get("normalized_rms_error", 1.0) > 0.002
                or row.get("maximum_absolute_error_over_reference_rms", 1.0) > 0.01
            ):
                raise ValueError(f"{name} normalization layer parity changed")


def _source_evidence(
    result: Mapping[str, Any], run: Path, cases: Sequence[Mapping[str, Any]]
) -> None:
    parity_path = run / "source-parity.json"
    same_binding(result["source_parity"], parity_path, "/source-parity.json")
    parity = load(parity_path)
    flags(parity)
    if (
        set(parity) != {"schema", "cases", "all_128_passed_before_scoring", *FLAGS}
        or parity.get("schema") != "qwen-source-rms-parity/v1"
        or parity.get("all_128_passed_before_scoring") is not True
        or not isinstance(parity.get("cases"), list)
        or len(parity["cases"]) != 128
    ):
        raise ValueError("source parity receipt changed")
    for case, row in zip(cases, parity["cases"], strict=True):
        if set(row) != {"case_id", "restoration", "normalization", "trace"} or row[
            "case_id"
        ] != case["case_id"]:
            raise ValueError("source parity case order changed")
        restoration = row["restoration"]
        if (
            set(restoration)
            != {
                "schema", "layers", "tokens", "kv_heads", "head_dim", "epsilon",
                "nrmse_maximum", "maximum_absolute_over_reference_rms",
                "reference_rms_floor", "fresh_capture_parity", "post_key_parity",
                "restoration_identity", "values_unchanged", "finite",
            }
            or restoration.get("schema") != "qwen-source-key-rms-restoration/v1"
            or restoration.get("layers") != 36
            or restoration.get("kv_heads") != 8
            or restoration.get("head_dim") != 128
            or restoration.get("values_unchanged") is not True
            or restoration.get("finite") is not True
            or restoration.get("nrmse_maximum") != 0.002
            or restoration.get("maximum_absolute_over_reference_rms") != 0.01
            or restoration.get("reference_rms_floor") != 1e-8
        ):
            raise ValueError("source restoration receipt changed")
        fresh = restoration.get("fresh_capture_parity")
        if not isinstance(fresh, Mapping) or set(fresh) != {"key", "value"}:
            raise ValueError("fresh source parity channel changed")
        for channel, metric in fresh.items():
            if not isinstance(metric, Mapping):
                raise ValueError("fresh source parity channel changed")
            _parity_metric(metric, f"{case['case_id']}.{channel}")
        _parity_metric(restoration["post_key_parity"], "post_key")
        _parity_metric(restoration["restoration_identity"], "restoration")
        _normalization_metric(row["normalization"], case["case_id"])
        trace = row["trace"]
        if (
            not isinstance(trace, list)
            or len(trace) != 1
            or trace[0].get("model_id") != "qwen3"
            or trace[0].get("purpose") != "source-rms-parity"
            or trace[0].get("used_native_prefix") is not True
            or trace[0].get("generated_native_prefix") is not True
            or trace[0].get("cache_present") is not False
            or trace[0].get("cache_seq_length") != 0
        ):
            raise ValueError("source native-prefix trace changed")

    rms_path = run / "rms-evidence.json"
    same_binding(result["rms_evidence"], rms_path, "/rms-evidence.json")
    rms = load(rms_path)
    flags(rms)
    files = rms.get("files")
    if (
        set(rms)
        != {
            "schema", "files", "fit32_mean_sha256", "fit64_mean_sha256",
            "minimum", "maximum", *FLAGS,
        }
        or rms.get("schema") != "qwen-source-rms-files/v1"
        or not isinstance(files, list)
        or len(files) != 128
        or [row.get("case_id") for row in files] != [case["case_id"] for case in cases]
        or any(row.get("dtype") != "torch.float32" for row in files)
        or any(
            not isinstance(row.get("shape"), list)
            or row["shape"][0] != 36
            or row["shape"][2] != 8
            for row in files
        )
        or not isinstance(rms.get("fit32_mean_sha256"), str)
        or len(rms["fit32_mean_sha256"]) != 64
        or not isinstance(rms.get("fit64_mean_sha256"), str)
        or len(rms["fit64_mean_sha256"]) != 64
        or rms.get("minimum", 0) <= 0
        or rms.get("maximum", 0) < rms.get("minimum", 0)
    ):
        raise ValueError("RMS metadata evidence changed")
    for row in files:
        if (
            set(row) != {"case_id", "path", "bytes", "sha256", "dtype", "shape"}
            or type(row["bytes"]) is not int
            or row["bytes"] <= 0
            or not isinstance(row["sha256"], str)
            or len(row["sha256"]) != 64
        ):
            raise ValueError("RMS file binding changed")


def _fit_mean_equivalence(result: Mapping[str, Any]) -> None:
    value = result["fit_mean_equivalence"]
    if set(value) != {"selection", "outer"}:
        raise ValueError("FIT-mean equivalence split inventory changed")
    for split in ("selection", "outer"):
        rows = value[split]
        if not isinstance(rows, list) or len(rows) != 32:
            raise ValueError("FIT-mean equivalence layer inventory changed")
        for row in rows:
            if (
                set(row)
                != {
                    "schema", "maximum_fit_standardized_absolute_error",
                    "maximum_eval_standardized_absolute_error",
                    "maximum_absolute_error_limit", "scale_floor",
                    "baseline_scale_floor_clipping_counts",
                    "fit_mean_scale_floor_clipping_counts",
                    "positive_scaling_cancels_under_fit_normalization",
                    "no_scale_floor_clipping", "passed",
                }
                or row.get("schema") != "qwen-source-rms-fit-normalization-equivalence/v1"
                or row.get("maximum_absolute_error_limit") != 1e-4
                or row.get("scale_floor") != 1e-6
                or row.get("positive_scaling_cancels_under_fit_normalization") is not True
                or row.get("passed") is not True
                or row.get("maximum_fit_standardized_absolute_error", 1.0) > 1e-4
                or row.get("maximum_eval_standardized_absolute_error", 1.0) > 1e-4
                or not isinstance(row.get("baseline_scale_floor_clipping_counts"), list)
                or not isinstance(row.get("fit_mean_scale_floor_clipping_counts"), list)
                or len(row["baseline_scale_floor_clipping_counts"]) != 2
                or len(row["fit_mean_scale_floor_clipping_counts"]) != 2
                or any(
                    type(count) is not int or count < 0
                    for count in (
                        *row["baseline_scale_floor_clipping_counts"],
                        *row["fit_mean_scale_floor_clipping_counts"],
                    )
                )
            ):
                raise ValueError("FIT-mean normalization equivalence changed")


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
        or value.get("schema") != "qwen-source-rms-input-identities/v1"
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
        {"stage": "source", "completed": index, "total": 128}
        for index in range(1, 129)
    ]:
        raise ValueError("progress journal changed")


def _resources(
    result: Mapping[str, Any], protocol_value: Mapping[str, Any], run_pid: int
) -> None:
    rows = result["resource_observations"]
    expected = [
        "source-model-loaded",
        *[f"source-{i}" for i in range(1, 129)],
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
        value.get("schema") != "qwen-source-rms-admission/v1"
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
            "name", "shape", "count", "dtype", "device", "native_sha256", "finite"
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


def evaluate(run: Path, protocol_path: Path, protocol_sha256: str) -> dict[str, Any]:
    protocol_value = protocol(protocol_path, protocol_sha256)
    result_path = run / "result.json"
    result = load(result_path)
    flags(result)
    if (
        set(result)
        != {
            "schema",
            "protocol_sha256",
            "cases",
            "selection_layers",
            "outer_layers",
            "selection",
            "outer",
            "classification",
            "fit_mean_equivalence",
            "model_before",
            "model_after",
            "source_cleanup",
            "source_parity",
            "rms_evidence",
            "input_identities",
            "admission",
            "resource_observations",
            "source_model_loaded",
            "target_model_loaded",
            "training_performed",
            *FLAGS,
        }
        or result.get("schema") != RESULT_SCHEMA
        or result.get("protocol_sha256") != protocol_sha256
        or result.get("cases") != 128
        or result.get("source_model_loaded") is not True
        or result.get("target_model_loaded") is not False
        or result.get("training_performed") is not False
    ):
        raise ValueError("result scope changed")
    torch = __import__("torch")
    stats = module(_alias("rms_statistics.py"), "rms_outcome_stats")
    replay = _replay(result, stats, torch)
    cases_payload = load(_alias("cases-v1.json"))
    cases = cases_payload["edges"]["qwen3_to_phi3"]["cases"]
    manifest = load(_alias("sample-manifest-v1.json"))
    if len(cases) != 128:
        raise ValueError("case inventory changed")
    _source_evidence(result, run, cases)
    _fit_mean_equivalence(result)
    _inputs(result, run, cases, manifest)
    _admission(result, run, protocol_value)
    _model_and_cleanup(result, run)
    run_pid = load(run / "RUN.json").get("pid")
    if type(run_pid) is not int:
        raise ValueError("RUN pid changed")
    _resources(result, protocol_value, run_pid)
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


if __name__ == "__main__":
    main()
