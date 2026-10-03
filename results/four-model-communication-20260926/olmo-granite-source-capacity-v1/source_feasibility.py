"""Bounded OLMo2 source-cache feasibility probe."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import traceback
from typing import Any, Mapping, Sequence


CONFIG_SCHEMA = "olmo-granite-source-capacity-config/v1"
RESULT_SCHEMA = "olmo-granite-source-capacity-result/v1"
CASE_SCHEMA = "olmo-granite-source-capacity-case/v1"
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
HELPERS = {
    "roster_runtime", "resource_guard", "mesh_architectures", "mesh_rendering",
    "continuation_scoring", "transfer_runtime",
}
TOP_KEYS = {
    "schema", "worker_id", "seed", "helpers", "data", "manifest", "plan", "code", "cuda",
    "lock", "output_root", "timeout_seconds", "cases", "model", "thresholds",
    "projections", "flags",
}
EXPECTED_CASES = (
    ("wikitext-train-ca21834163d182b21a43a66d", "approximately-256", "shortest", 199),
    ("wikitext-train-2c8cf2deedf40d22dc7c5a5d", "approximately-256", "longest", 315),
    ("wikitext-train-437b778c7b709b81713b9918", "approximately-512", "shortest", 402),
    ("wikitext-train-c0ab49320a3fd6cb02adf251", "approximately-512", "longest", 639),
)


class SourceFeasibilityError(RuntimeError):
    """The frozen source-feasibility contract or a gate changed."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check_binding(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise SourceFeasibilityError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute() or not path.is_file() or path.is_symlink()
        or isinstance(value["bytes"], bool) or not isinstance(value["bytes"], int)
        or path.stat().st_size != value["bytes"] or sha256(path) != value["sha256"]
    ):
        raise SourceFeasibilityError(f"bound input changed: {path}")
    return path


def _write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def _append(path: Path, value: Any) -> None:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    with path.open("a") as stream:
        stream.write(encoded + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SourceFeasibilityError(f"cannot import bound helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _case_rows(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = payload.get("cases")
    if not isinstance(rows, list) or len(rows) != 2112:
        raise SourceFeasibilityError("frozen 2112-case inventory changed")
    if any(not isinstance(row, Mapping) for row in rows):
        raise SourceFeasibilityError("case row type changed")
    return rows


def select_boundary_cases(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Recompute the outcome-blind shortest/longest cases in both buckets."""

    rows = _case_rows(payload)
    training = [row for row in rows if row.get("split") == "train" and row.get("study_split") == "training"]
    validation = [row for row in rows if row.get("split") == "dev" and row.get("study_split") == "validation"]
    if len(training) != 2048 or len(validation) != 64:
        raise SourceFeasibilityError("2048 TRAIN / 64 DEV inventory changed")
    selected: list[Mapping[str, Any]] = []
    for bucket in ("approximately-256", "approximately-512"):
        candidates = [row for row in training if row.get("prefix_bucket") == bucket]
        candidates.sort(key=lambda row: (
            row.get("render_checks", {}).get("olmo2", {}).get("prefix_tokens", -1),
            row.get("article_sha256", ""), row.get("id", ""),
        ))
        if not candidates:
            raise SourceFeasibilityError(f"empty source bucket: {bucket}")
        selected.extend((candidates[0], candidates[-1]))
    observed = [
        (row.get("id"), row.get("prefix_bucket"), boundary,
         row.get("render_checks", {}).get("olmo2", {}).get("prefix_tokens"))
        for row, boundary in zip(selected, ("shortest", "longest", "shortest", "longest"), strict=True)
    ]
    if observed != list(EXPECTED_CASES):
        raise SourceFeasibilityError(f"boundary selection changed: {observed}")
    return selected


def validate_config(config: Mapping[str, Any], config_path: Path, claimed_sha: str) -> dict[str, Any]:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA:
        raise SourceFeasibilityError("config contract changed")
    if sha256(config_path) != claimed_sha:
        raise SourceFeasibilityError("config SHA256 changed")
    if (config.get("worker_id") != "h100" or config.get("seed") != 2026100221
            or config.get("timeout_seconds") != 600):
        raise SourceFeasibilityError("seed or timeout changed")
    if config.get("flags") != FLAGS or set(config.get("helpers", {})) != HELPERS:
        raise SourceFeasibilityError("helper or flag inventory changed")
    if set(config.get("code", {})) != {"driver", "launcher"}:
        raise SourceFeasibilityError("code inventory changed")
    for record in [*config["helpers"].values(), *config["code"].values(),
                   config["data"], config["manifest"], config["plan"]]:
        check_binding(record)
    if (
        config["helpers"]["roster_runtime"]["sha256"]
        != "37f493adfbc76700ff21bf97f85d616b02f108a6782869cb0923b7a18ff1f96b"
        or config["helpers"]["resource_guard"]["sha256"]
        != "87ecf028e85006b4462868a558b6a65fbaa4a7280e6fc6dd019c236afb8d2079"
        or config["data"]["sha256"]
        != "4a7dec2fd5f1fc533b451fc86745c763a4c7f456cd18c6407edafe3f4c66d54b"
        or config["manifest"]["sha256"]
        != "a7c43d9e492ab035dc117283650b34b4b742a9a843de06c2d1f3418b7d7006a3"
    ):
        raise SourceFeasibilityError("pinned helper, data, or manifest binding changed")
    if check_binding(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise SourceFeasibilityError("active driver is not bound")
    cuda = config.get("cuda")
    expected_cuda = {
        "device": "cuda:0", "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "protected_pid": 68068, "minimum_free_bytes": 50 << 30,
        "allocator_limit_bytes": 44 << 30, "process_ceiling_bytes": 43 << 30,
        "disk_reserve_bytes": 30 << 30, "minimum_host_available_bytes": 64 << 30,
        "process_rss_ceiling_bytes": 64 << 30,
    }
    if cuda != expected_cuda:
        raise SourceFeasibilityError("CUDA resource contract changed")
    if config.get("lock") != {
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock",
        "device": 64769, "inode": 30718008,
    }:
        raise SourceFeasibilityError("lock binding changed")
    if config.get("output_root") != (
        "/home/ubuntu/model-mesh-20260926/olmo-granite-source-capacity-v1/attempt-v1"
    ):
        raise SourceFeasibilityError("output root changed")
    model = config.get("model")
    if not isinstance(model, Mapping) or model != {
        "alias": "olmo2",
        "identity": "allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84",
        "artifact_manifest_sha256": "450cd11eddc2eaf4285a0b89c58f5588bd348bef68ea0c53aef4c8f69e023400",
        "checkpoint_load_dtype": "float16", "execution_dtype": "float32", "attention": "eager",
    }:
        raise SourceFeasibilityError("model contract changed")
    thresholds = config.get("thresholds")
    if thresholds != {
        "roundtrip_key_nrmse_maximum": 1e-5,
        "roundtrip_key_maximum_absolute_error_to_reference_rms_maximum": 1e-4,
        "continuation_mean_kl_maximum": 1e-5,
        "continuation_absolute_mean_target_nll_delta_maximum": 1e-4,
        "continuation_argmax_matches": 64,
        "repeat_prefix_cache_bit_identical": True,
        "repeat_full_logits_bit_identical": True,
    }:
        raise SourceFeasibilityError("numerical thresholds changed")
    if config.get("projections") != {
        "cohort_cases": 2112, "maximum_prefix_tokens": 1024,
        "serialization_allowance": 1.10, "maximum_seconds": 21600,
        "disk_reserve_bytes": 30 << 30,
    }:
        raise SourceFeasibilityError("projection contract changed")
    cases = config.get("cases")
    if not isinstance(cases, list) or len(cases) != 4:
        raise SourceFeasibilityError("config boundary case inventory changed")
    for row, expected in zip(cases, EXPECTED_CASES, strict=True):
        if not isinstance(row, Mapping):
            raise SourceFeasibilityError("config case row type changed")
        case_id, bucket, boundary, prefix = expected
        if (
            row.get("case_id") != case_id or row.get("bucket") != bucket
            or row.get("boundary") != boundary or row.get("prefix_tokens") != prefix
            or not isinstance(row.get("article_sha256"), str)
            or not isinstance(row.get("target_ids_sha256"), str)
        ):
            raise SourceFeasibilityError("config case binding changed")
    return dict(config)


def _tensor_finite_fp32(torch: Any, tensor: Any, name: str) -> None:
    if tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all()):
        raise SourceFeasibilityError(f"{name} is not finite FP32")


def cache_roundtrip_metrics(reference: Any, reconstructed: Any, torch: Any) -> dict[str, Any]:
    reference_layers = reference
    reconstructed_layers = reconstructed
    if len(reference_layers) != len(reconstructed_layers):
        raise SourceFeasibilityError("roundtrip layer count changed")
    layers = []
    for index, ((ref_k, ref_v), (new_k, new_v)) in enumerate(
        zip(reference_layers, reconstructed_layers, strict=True)
    ):
        _tensor_finite_fp32(torch, ref_k, "reference key")
        _tensor_finite_fp32(torch, ref_v, "reference value")
        _tensor_finite_fp32(torch, new_k, "reconstructed key")
        _tensor_finite_fp32(torch, new_v, "reconstructed value")
        difference = new_k.double() - ref_k.double()
        reference_square = ref_k.double().square()
        reference_rms = float(reference_square.mean().sqrt().item())
        difference_rms = float(difference.square().mean().sqrt().item())
        maximum_error = float(difference.abs().max().item())
        denominator = max(reference_rms, 1e-12)
        nrmse = difference_rms / denominator
        maximum_ratio = maximum_error / denominator
        layers.append({
            "layer": index, "key_difference_rms": difference_rms, "key_nrmse": nrmse,
            "key_maximum_absolute_error": maximum_error,
            "key_reference_rms": reference_rms,
            "key_maximum_absolute_error_to_reference_rms": maximum_ratio,
            "zero_reference_exact": reference_rms != 0.0 or bool(torch.equal(ref_k, new_k)),
            "value_bit_identical": bool(torch.equal(ref_v, new_v)),
        })
    return {"layers": layers, "all_finite": True}


def repeat_cache_metrics(first: Any, second: Any, torch: Any) -> dict[str, Any]:
    if len(first) != len(second):
        raise SourceFeasibilityError("repeat cache layer count changed")
    rows = []
    for index, ((first_k, first_v), (second_k, second_v)) in enumerate(zip(first, second, strict=True)):
        rows.append({"layer": index, "key_bit_identical": bool(torch.equal(first_k, second_k)),
                     "value_bit_identical": bool(torch.equal(first_v, second_v))})
    return {"layers": rows, "all_bit_identical": all(
        row["key_bit_identical"] and row["value_bit_identical"] for row in rows
    )}


def validate_cache_geometry(pairs: Any, *, layers: int, heads: int, tokens: int,
                            head_dim: int, torch: Any, name: str) -> None:
    expected = (1, heads, tokens, head_dim)
    if len(pairs) != layers:
        raise SourceFeasibilityError(f"{name} cache layer count changed")
    for key, value in pairs:
        if tuple(key.shape) != expected or tuple(value.shape) != expected:
            raise SourceFeasibilityError(f"{name} cache tensor geometry changed")
        _tensor_finite_fp32(torch, key, f"{name} key")
        _tensor_finite_fp32(torch, value, f"{name} value")


def logit_metrics(full: Any, arm: Any, target_ids: Sequence[int], torch: Any, scoring: Any) -> dict[str, Any]:
    values = scoring.score_logits(full, arm, target_ids, torch)
    matches = int((full.argmax(-1) == arm.argmax(-1)).sum().item())
    return {**values, "argmax_matches": matches,
            "logits_bit_identical": bool(torch.equal(full, arm))}


def evaluate_case_gates(row: Mapping[str, Any], thresholds: Mapping[str, Any]) -> dict[str, bool]:
    roundtrip = row["roundtrip"]
    layers = roundtrip["layers"]
    layer_gate = bool(layers) and all(
        all(math.isfinite(float(layer[key])) for key in (
            "key_difference_rms", "key_nrmse", "key_maximum_absolute_error",
            "key_reference_rms", "key_maximum_absolute_error_to_reference_rms",
        ))
        and layer["key_nrmse"] <= thresholds["roundtrip_key_nrmse_maximum"]
        and layer["key_maximum_absolute_error_to_reference_rms"]
        <= thresholds["roundtrip_key_maximum_absolute_error_to_reference_rms_maximum"]
        and layer["zero_reference_exact"] is True
        and layer["value_bit_identical"] is True
        for layer in layers
    )
    continuation = all(
        arm["kl_native_to_arm"] <= thresholds["continuation_mean_kl_maximum"]
        and abs(arm["nll_delta"]) <= thresholds["continuation_absolute_mean_target_nll_delta_maximum"]
        and arm["argmax_matches"] == thresholds["continuation_argmax_matches"]
        for arm in (row["native_cached"], row["reconstructed_cached"])
    )
    return {
        "roundtrip": layer_gate,
        "continuation": continuation,
        "repeat_prefix": row["repeat_prefix"]["all_bit_identical"] is True,
        "repeat_full": row["repeat_full_logits_bit_identical"] is True,
    }


def projections(
    payload: Mapping[str, Any], measurements: Sequence[Mapping[str, Any]], model_load_seconds: float,
    free_disk_bytes: int, config: Mapping[str, Any],
) -> dict[str, Any]:
    rows = _case_rows(payload)
    prefix_sum = sum(int(row["render_checks"]["olmo2"]["prefix_tokens"]) for row in rows)
    byte_rates = [float(row["content_nbytes"]) / int(row["prefix_tokens"]) for row in measurements]
    second_rates = [
        (float(row["timing_seconds"]["capture"]) + float(row["timing_seconds"]["conversion"])
         + float(row["timing_seconds"]["cpu_copy"])) / int(row["prefix_tokens"])
        for row in measurements
    ]
    byte_rate = max(byte_rates)
    if any(rate != byte_rate for rate in byte_rates):
        raise SourceFeasibilityError("measured content bytes per token differ across cases")
    second_rate = max(second_rates)
    rules = config["projections"]
    projected = math.ceil(prefix_sum * byte_rate * rules["serialization_allowance"])
    conservative = math.ceil(
        rules["cohort_cases"] * rules["maximum_prefix_tokens"] * byte_rate
        * rules["serialization_allowance"]
    )
    runtime = model_load_seconds + 2 * second_rate * rules["cohort_cases"] * rules["maximum_prefix_tokens"]
    return {
        "cohort_cases": rules["cohort_cases"], "observed_prefix_token_sum": prefix_sum,
        "inventory_scope": "capacity-reference-only-2048TRAIN-plus-64DEV-no-future-use-authorized",
        "measured_bytes_per_token_maximum": byte_rate,
        "measured_seconds_per_token_maximum": second_rate,
        "model_load_seconds": model_load_seconds,
        "projected_storage_bytes": projected,
        "conservative_all_prefix_storage_bytes": conservative,
        "current_free_disk_bytes": free_disk_bytes,
        "disk_reserve_bytes": rules["disk_reserve_bytes"],
        "projected_runtime_seconds": runtime,
        "maximum_runtime_seconds": rules["maximum_seconds"],
        "storage_gate_passed": conservative + rules["disk_reserve_bytes"] <= free_disk_bytes,
        "runtime_gate_passed": runtime <= rules["maximum_seconds"],
    }


def _trace(runtime: Any) -> list[dict[str, Any]]:
    return [dict(row) for row in runtime.trace]


def resource_observation(config: Mapping[str, Any], guard: Any, torch: Any, stage: str) -> dict[str, Any]:
    row = {
        "stage": stage, **guard.resources(dict(config), admission=False),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }
    if (row["peak_reserved_bytes"] > config["cuda"]["allocator_limit_bytes"]
            or row["peak_allocated_bytes"] > config["cuda"]["allocator_limit_bytes"]):
        raise SourceFeasibilityError("CUDA allocator limit exceeded")
    if config["cuda"]["protected_pid"] not in {item["pid"] for item in row["processes"]}:
        raise SourceFeasibilityError("protected GPU service is absent")
    return row


def _measure_case(
    case: Mapping[str, Any], runtime: Any, torch: Any, rendering: Any, architectures: Any,
    transfer: Any, scoring: Any, thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    rendered = rendering.render_natural(runtime.tokenizer, case, scored_tokens=64)
    expected = case["render_checks"]["olmo2"]
    for key in ("prefix_ids", "continuation_ids", "target_ids"):
        if len(rendered[key]) != expected[key]["count"] or canonical(rendered[key]) != expected[key]["sha256"]:
            raise SourceFeasibilityError(f"olmo2 tokenization drift: {case['id']}/{key}")
    prefix_tokens = len(rendered["prefix_ids"])
    if len(rendered["continuation_ids"]) != 65 or len(rendered["target_ids"]) != 64:
        raise SourceFeasibilityError("continuation geometry changed")
    if (
        rendered.get("prefix_sha256") != expected.get("prefix_sha256")
        or rendered.get("continuation_sha256") != expected.get("continuation_sha256")
        or rendered.get("split_character") != expected.get("split_character")
        or prefix_tokens != expected.get("prefix_tokens")
        or prefix_tokens + len(rendered["continuation_ids"])
        != expected.get("total_tokens_through_targets")
        or hashlib.sha256(case["document"].encode()).hexdigest() != case.get("document_sha256")
        or hashlib.sha256(case["continuation"].encode()).hexdigest() != case.get("continuation_sha256")
        or case.get("split") != "train" or case.get("study_split") != "training"
    ):
        raise SourceFeasibilityError("natural text, boundary, or TRAIN provenance changed")

    runtime.sync()
    started = time.perf_counter()
    full = transfer.continuation_logits(runtime, rendered, None, "native-full")
    runtime.sync()
    full_seconds = time.perf_counter() - started
    full_trace = _trace(runtime)
    repeated_full = transfer.continuation_logits(runtime, rendered, None, "native-full-repeat")
    repeat_full_trace = _trace(runtime)

    runtime.sync()
    started = time.perf_counter()
    cache = transfer.prefix_cache(runtime, rendered, "native-prefix")
    runtime.sync()
    capture_seconds = time.perf_counter() - started
    prefix_trace = _trace(runtime)
    reference_pairs = architectures.cache_pairs(cache)
    model_geometry = architectures.geometry(runtime.model)
    validate_cache_geometry(
        reference_pairs, layers=model_geometry.layers, heads=model_geometry.kv_heads,
        tokens=prefix_tokens, head_dim=model_geometry.head_dim, torch=torch, name="native",
    )

    runtime.sync()
    started = time.perf_counter()
    content = architectures.cache_to_content(cache, runtime.model)
    reconstructed = architectures.content_to_cache(content, runtime.model)
    runtime.sync()
    conversion_seconds = time.perf_counter() - started
    _tensor_finite_fp32(torch, content, "content")
    content_nbytes = int(content.numel() * content.element_size())
    expected_content_nbytes = (
        int(runtime.model.config.num_hidden_layers) * prefix_tokens * 2
        * int(runtime.model.config.num_key_value_heads)
        * int(getattr(runtime.model.config, "head_dim",
                      runtime.model.config.hidden_size // runtime.model.config.num_attention_heads)) * 4
    )
    if content_nbytes != expected_content_nbytes:
        raise SourceFeasibilityError("content bytes differ from model geometry FP32 bound")
    runtime.sync()
    started = time.perf_counter()
    cpu_content = content.detach().cpu()
    runtime.sync()
    cpu_copy_seconds = time.perf_counter() - started
    if cpu_content.dtype != torch.float32 or not bool(torch.isfinite(cpu_content).all()):
        raise SourceFeasibilityError("CPU content copy changed")
    del cpu_content

    reconstructed_pairs = architectures.cache_pairs(reconstructed)
    validate_cache_geometry(
        reconstructed_pairs, layers=model_geometry.layers, heads=model_geometry.kv_heads,
        tokens=prefix_tokens, head_dim=model_geometry.head_dim, torch=torch, name="reconstructed",
    )
    roundtrip = cache_roundtrip_metrics(reference_pairs, reconstructed_pairs, torch)
    repeated_cache = transfer.prefix_cache(runtime, rendered, "native-prefix-repeat")
    repeat_prefix_trace = _trace(runtime)
    repeated_pairs = architectures.cache_pairs(repeated_cache)
    validate_cache_geometry(
        repeated_pairs, layers=model_geometry.layers, heads=model_geometry.kv_heads,
        tokens=prefix_tokens, head_dim=model_geometry.head_dim, torch=torch, name="repeated",
    )
    repeat_prefix = repeat_cache_metrics(reference_pairs, repeated_pairs, torch)

    native_cached = transfer.continuation_logits(runtime, rendered, cache, "native-cached")
    native_cached_trace = _trace(runtime)
    reconstructed_cached = transfer.continuation_logits(
        runtime, rendered, reconstructed, "reconstructed-cached"
    )
    reconstructed_cached_trace = _trace(runtime)
    for name, tensor in (("full logits", full), ("repeated full logits", repeated_full),
                         ("native cached logits", native_cached),
                         ("reconstructed cached logits", reconstructed_cached)):
        _tensor_finite_fp32(torch, tensor, name)

    row: dict[str, Any] = {
        "schema": CASE_SCHEMA, "case_id": case["id"],
        "article_sha256": case["article_sha256"], "prefix_bucket": case["prefix_bucket"],
        "prefix_tokens": prefix_tokens, "continuation_tokens": 65, "scored_tokens": 64,
        "prefix_ids_sha256": canonical(rendered["prefix_ids"]),
        "continuation_ids_sha256": canonical(rendered["continuation_ids"]),
        "target_ids_sha256": canonical(rendered["target_ids"]),
        "geometry": {
            "layers": int(runtime.model.config.num_hidden_layers),
            "kv_heads": int(runtime.model.config.num_key_value_heads),
            "head_dim": int(getattr(runtime.model.config, "head_dim",
                                    runtime.model.config.hidden_size // runtime.model.config.num_attention_heads)),
            "content_shape": list(content.shape),
        },
        "content_nbytes": content_nbytes,
        "timing_seconds": {"native_full": full_seconds, "capture": capture_seconds,
                           "conversion": conversion_seconds, "cpu_copy": cpu_copy_seconds},
        "roundtrip": roundtrip, "repeat_prefix": repeat_prefix,
        "repeat_full_logits_bit_identical": bool(torch.equal(full, repeated_full)),
        "native_cached": logit_metrics(full, native_cached, rendered["target_ids"], torch, scoring),
        "reconstructed_cached": logit_metrics(
            full, reconstructed_cached, rendered["target_ids"], torch, scoring
        ),
        "traces": {
            "native_full": {
                "raw": full_trace,
                "validated": scoring.validate_execution(
                    full_trace, prefix_tokens, rendered["continuation_ids"],
                    execution_kind="native_full", prefix_ids=rendered["prefix_ids"],
                    model_id="olmo2", purpose="native-full",
                ),
            },
            "native_full_repeat": {
                "raw": repeat_full_trace,
                "validated": scoring.validate_execution(
                    repeat_full_trace, prefix_tokens, rendered["continuation_ids"],
                    execution_kind="native_full", prefix_ids=rendered["prefix_ids"],
                    model_id="olmo2", purpose="native-full-repeat",
                ),
            },
            "native_prefix": {
                "raw": prefix_trace,
                "validated": scoring.validate_prefill(
                    prefix_trace, rendered["prefix_ids"], model_id="olmo2", purpose="native-prefix"
                ),
            },
            "native_prefix_repeat": {
                "raw": repeat_prefix_trace,
                "validated": scoring.validate_prefill(
                    repeat_prefix_trace, rendered["prefix_ids"], model_id="olmo2",
                    purpose="native-prefix-repeat",
                ),
            },
            "native_cached": {
                "raw": native_cached_trace,
                "validated": scoring.validate_execution(
                    native_cached_trace, prefix_tokens, rendered["continuation_ids"],
                    execution_kind="cached_suffix", model_id="olmo2", purpose="native-cached",
                ),
            },
            "reconstructed_cached": {
                "raw": reconstructed_cached_trace,
                "validated": scoring.validate_execution(
                    reconstructed_cached_trace, prefix_tokens, rendered["continuation_ids"],
                    execution_kind="cached_suffix", model_id="olmo2",
                    purpose="reconstructed-cached",
                ),
            },
        },
    }
    row["gates"] = evaluate_case_gates(row, thresholds)
    row["passed"] = all(row["gates"].values())
    del full, repeated_full, native_cached, reconstructed_cached, cache, repeated_cache
    del reconstructed, content, reference_pairs, reconstructed_pairs, repeated_pairs
    gc.collect()
    torch.cuda.empty_cache()
    return row


def _load_dependencies(config: Mapping[str, Any]) -> dict[str, Any]:
    modules: dict[str, Any] = {}
    # These names are intentional: the pinned helpers import one another by canonical name.
    for name in ("resource_guard", "roster_runtime", "mesh_rendering", "mesh_architectures",
                 "continuation_scoring", "transfer_runtime"):
        modules[name] = _load(name, check_binding(config["helpers"][name]))
    return modules


def validate_versions(guard: Any) -> dict[str, str]:
    expected = dict(guard.VERSIONS)
    observed = {name: importlib.metadata.version(name) for name in expected}
    if observed != expected:
        raise SourceFeasibilityError(f"runtime package versions changed: {observed}")
    return observed


def validate_execution_environment(config: Mapping[str, Any]) -> None:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise SourceFeasibilityError("CUBLAS workspace environment changed")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]:
        raise SourceFeasibilityError("CUDA visible-device mapping changed")


def cleanup_preserving_primary(
    roster: Any, torch: Any, runtime: Any, output: Path, primary: BaseException | None,
) -> tuple[dict[str, Any] | None, BaseException | None]:
    record: dict[str, Any] | None = None
    try:
        raw_record = roster._final_cleanup(torch, runtime)
        if not isinstance(raw_record, dict):
            raise SourceFeasibilityError("cleanup record type changed")
        record = raw_record
        _write(output / "cleanup.json", record)
        if record.get("strict_zero") is not True and primary is None:
            primary = SourceFeasibilityError("strict-zero cleanup failed")
    except BaseException as cleanup_error:
        try:
            _write(output / "cleanup-error.json", {
                "type": type(cleanup_error).__name__, "message": str(cleanup_error),
                "traceback": "".join(traceback.format_exception(cleanup_error)),
            })
        except BaseException:
            pass
        if primary is None:
            primary = cleanup_error
    return record, primary


def execute(config_path: Path, claimed_sha: str, output: Path) -> dict[str, Any]:
    config = validate_config(json.loads(config_path.read_text()), config_path, claimed_sha)
    expected_output = Path(config["output_root"]) / "run-v1"
    if output != expected_output or not output.is_dir() or output.is_symlink():
        raise SourceFeasibilityError("output directory changed")
    if any(output.iterdir()):
        raise SourceFeasibilityError("output directory is not empty")
    validate_execution_environment(config)
    modules = _load_dependencies(config)
    guard = modules["resource_guard"]
    runtime_versions = validate_versions(guard)
    guard.ROOT = output.parent
    data = json.loads(check_binding(config["data"]).read_text())
    manifest = json.loads(check_binding(config["manifest"]).read_text())
    selected = select_boundary_cases(data)
    for observed, declared in zip(selected, config["cases"], strict=True):
        expected = observed["render_checks"]["olmo2"]
        if (
            declared["case_id"] != observed["id"]
            or declared["article_sha256"] != observed["article_sha256"]
            or declared["target_ids_sha256"] != expected["target_ids"]["sha256"]
        ):
            raise SourceFeasibilityError("declared boundary case differs from data")
    _write(output / "RUN.json", {
        "schema": "olmo-granite-source-capacity-run/v1", "pid": os.getpid(),
        "unix": time.time(), "config": binding(config_path),
        "runtime_versions": runtime_versions, **FLAGS,
    })

    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"] / torch.cuda.get_device_properties(0).total_memory
    )
    runtime_controls = {
        "schema": "olmo-granite-source-capacity-runtime-controls/v1",
        "seed": config["seed"], "torch_initial_seed": int(torch.initial_seed()),
        "cuda_initial_seed": int(torch.cuda.initial_seed()),
        "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "visible_device_count": int(torch.cuda.device_count()),
        "active_device_index": int(torch.cuda.current_device()),
        "active_device_name": str(torch.cuda.get_device_name(0)),
        "matmul_tf32_allowed": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_tf32_allowed": bool(torch.backends.cudnn.allow_tf32),
    }
    if (
        runtime_controls["torch_initial_seed"] != config["seed"]
        or runtime_controls["cuda_initial_seed"] != config["seed"]
        or runtime_controls["deterministic_algorithms_enabled"] is not True
        or runtime_controls["visible_device_count"] != 1
        or runtime_controls["active_device_index"] != 0
        or runtime_controls["matmul_tf32_allowed"] is not False
        or runtime_controls["cudnn_tf32_allowed"] is not False
    ):
        raise SourceFeasibilityError("runtime determinism or device control changed")
    runtime_controls_binding = _write(output / "runtime-controls.json", runtime_controls)
    admission = guard.resources(config, admission=True)
    admission_binding = _write(output / "admission.json", {
        "schema": "olmo-granite-source-capacity-admission/v1", **admission,
    })
    runtime = None
    cleanup_record: dict[str, Any] | None = None
    primary: BaseException | None = None
    measurements: list[dict[str, Any]] = []
    before_binding: dict[str, Any] | None = None
    after_binding: dict[str, Any] | None = None
    projection_binding: dict[str, Any] | None = None
    resources_path = output / "resources.jsonl"
    measurements_path = output / "measurements.jsonl"
    torch.cuda.reset_peak_memory_stats()
    started_load = time.perf_counter()
    try:
        runtime = modules["roster_runtime"].NativeRuntime(
            torch, transformers, modules["mesh_rendering"], manifest, "olmo2", "cuda:0"
        )
        model_load_seconds = time.perf_counter() - started_load
        modules["roster_runtime"]._validate_execution_domain(torch, runtime.model)
        if runtime.identity != config["model"]["identity"] or (
            runtime.model_artifacts_sha256 != config["model"]["artifact_manifest_sha256"]
        ):
            raise SourceFeasibilityError("loaded model identity changed")
        runtime.maximum_prefix = 1024
        runtime.maximum_total = 1200
        before = modules["roster_runtime"].parameter_manifest(torch, runtime.model)
        before_binding = _write(output / "model-before.json", before)
        _append(resources_path, resource_observation(config, guard, torch, "model-loaded"))
        for index, case in enumerate(selected):
            row = _measure_case(
                case, runtime, torch, modules["mesh_rendering"], modules["mesh_architectures"],
                modules["transfer_runtime"], modules["continuation_scoring"], config["thresholds"],
            )
            measurements.append(row)
            _append(measurements_path, row)
            _append(resources_path, resource_observation(
                config, guard, torch, f"case-{index + 1}-complete"
            ))
        after = modules["roster_runtime"].parameter_manifest(torch, runtime.model)
        after_binding = _write(output / "model-after.json", after)
        if before != after or before.get("finite") is not True:
            raise SourceFeasibilityError("frozen model parameter manifest changed")
        resource_rows = [json.loads(line) for line in resources_path.read_text().splitlines()]
        projection = projections(
            data, measurements, model_load_seconds,
            int(resource_rows[-1]["free_disk_bytes"]), config,
        )
        projection_binding = _write(output / "projections.json", projection)
        if not all(row["passed"] for row in measurements):
            raise SourceFeasibilityError("one or more fixed feasibility gates failed")
        if not projection["storage_gate_passed"] or not projection["runtime_gate_passed"]:
            raise SourceFeasibilityError("projection feasibility gate failed")
    except BaseException as error:
        primary = error
        traceback.clear_frames(error.__traceback__)
    finally:
        cleanup_record, primary = cleanup_preserving_primary(
            modules["roster_runtime"], torch, runtime, output, primary
        )
        runtime = None
    if primary is not None:
        primary_record = {
            "type": type(primary).__name__, "message": str(primary),
            "traceback": "".join(traceback.format_exception(primary)),
        }
        primary_binding = _write(output / "primary-error.json", primary_record)
        _write(output / "FAILED.json", {
            "schema": "olmo-granite-source-capacity-failed/v1", "config": binding(config_path),
            "primary_error": primary_binding, "cleanup": binding(output / "cleanup.json")
            if (output / "cleanup.json").is_file() else None, **FLAGS,
        })
        raise primary
    if before_binding is None or after_binding is None or projection_binding is None:
        raise AssertionError("successful execution omitted terminal bindings")
    result = {
        "schema": RESULT_SCHEMA, "config": binding(config_path), "admission": admission_binding,
        "runtime_controls": runtime_controls_binding,
        "model_before": before_binding, "measurements": binding(measurements_path),
        "resources": binding(resources_path), "model_after": after_binding,
        "projections": projection_binding, "cleanup": binding(output / "cleanup.json"),
        "cases": len(measurements), "all_case_gates_passed": True,
        "storage_gate_passed": True, "runtime_gate_passed": True,
        "feasible_for_route_planning": True, "independent_acceptance_required": True,
        **FLAGS,
    }
    result_binding = _write(output / "result.json", result)
    _write(output / "WORK-COMPLETE.json", {
        "schema": "olmo-granite-source-capacity-work-complete/v1", "pid": os.getpid(),
        "unix": time.time(), "config": binding(config_path), "result": result_binding,
        "strict_zero_cleanup": True, **FLAGS,
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = validate_config(json.loads(args.config.read_text()), args.config, args.config_sha256)
    if args.validate_only:
        modules = _load_dependencies(config)
        import torch
        if torch.cuda.is_initialized():
            raise SourceFeasibilityError("CPU validation initialized CUDA")
        versions = validate_versions(modules["resource_guard"])
        print(json.dumps({"config_sha256": args.config_sha256, "cpu_validation_passed": True,
                          "imported_helpers": sorted(modules), "torch_imported": True,
                          "cuda_initialized": False, "runtime_versions": versions}))
        return
    timeout = int(config["timeout_seconds"])
    signal.signal(signal.SIGALRM, lambda _signum, _frame: (_ for _ in ()).throw(TimeoutError(
        "source feasibility child deadline exceeded"
    )))
    signal.alarm(timeout)
    try:
        execute(args.config, args.config_sha256, args.output)
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    main()
