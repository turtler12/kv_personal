"""No-step alpha-zero identity diagnostic for the two-source gate study."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any, cast, Mapping, Sequence


CONFIG_SCHEMA = "olmo-granite-two-source-gate-alpha-zero-diagnostic-config/v1"
RESULT_SCHEMA = "olmo-granite-two-source-gate-alpha-zero-diagnostic-result/v1"
CPU_SCHEMA = "olmo-granite-two-source-gate-alpha-zero-diagnostic-cpu-validation/v1"
SEED = 2026100222
TIMEOUT = 900
INNER_TIMEOUT = 780
CASE_ID = "wikitext-train-c0ab49320a3fd6cb02adf251"
TRAINING_STEP = 1692
SOURCE_TOKENS = 639
TARGET_TOKENS = 708
REFERENCE_LIMIT_BYTES = 6 << 30
HOST_RSS_LIMIT_BYTES = 64 << 30
IDENTITY_FAILURE_SHA256 = (
    "4221f689edd71d3c7504433ac36c5b78cc548bab4ce9e95f43b4de289083c0d3"
)
CLEANUP_FAILURE_SHA256 = (
    "bdc68cfcf819e6ebb5503a081444bcfa97ef9d0dc0471b86e2ad3596a689dcac"
)
CLEANUP_AMENDMENT_SHA256 = (
    "cca0f4f33e1782d776c27da85ddd7a9d7608253f5bcbfb6f13f64ddedf2e778e"
)
PRESERVED_CONTROL_SHA256 = (
    "f913da97dfd6c0942df7bcf3eca574ae3d0594a62af8b9f392a3f2ca070b63ab"
)
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "predecessor_config",
    "identity_failure_evidence",
    "cleanup_failure_evidence",
    "cleanup_amendment",
    "bit_preservation_amendment",
    "bit_preservation_approval",
    "prior_diagnostic_result",
    "prior_diagnostic_closure",
    "prior_diagnostic_acceptance",
    "prior_control",
    "prior_treatment",
    "plan",
    "plan_approval",
    "helpers",
    "code",
    "cuda",
    "lock",
    "output_root",
    "timeout_seconds",
    "inner_timeout_seconds",
    "flags",
}
FORWARD_BOUNDARIES = (
    "feature",
    "normalized_feature",
    "encoded_latent",
    "aligned_latent",
    "decoded_content",
    "mapped_cache",
    "logits",
    "kl",
    "nll",
)
NORMAL_PARAMETERS = (
    "encoder",
    "decoder",
    "bias",
    "residual_down",
    "residual_up",
    "film_scale_weight",
    "film_scale_bias",
    "film_shift_weight",
    "film_shift_bias",
)
RESOURCE_STAGES = (
    "control-target-model-loaded",
    "control-initializer-loaded",
    "control-pass-complete",
    "treatment-target-model-loaded",
    "treatment-initializer-loaded",
    "treatment-pass-complete",
)


class DiagnosticPhaseError(RuntimeError):
    pass


BIT_LINEAGE = {
    "bit_preservation_amendment": (
        4041,
        "a784e1137e788cf162390671650b0a1403e53c5d26ad936836819cb5520a41fe",
    ),
    "prior_diagnostic_result": (
        2297,
        "4529e29ee46f46c21653fc91909e3d29c532057e263633bdcd36244bf980acae",
    ),
    "prior_diagnostic_closure": (
        5435,
        "a076831a5abf68c242931dac8b492e0283686f3569e1e566b942ed7da0e9134e",
    ),
    "prior_diagnostic_acceptance": (
        1059,
        "f3d3de93157224006a38e8d64e7c133230ce18e2404e22ff1324aa264c243a80",
    ),
    "prior_control": (
        65215,
        "7e9109f8c6fa72f8e531f15898487649557d1e9d0bcf04f5b1a1fda9671c8741",
    ),
    "prior_treatment": (
        86707,
        "663f6c13171e5ea28a55bd9d10429b4524922ccd88f102b85ca97c22ae91bc4e",
    ),
}


def validate_bit_preservation_lineage(config: Mapping[str, Any]) -> None:
    for key, (size, digest) in BIT_LINEAGE.items():
        path = check(config[key])
        if path.stat().st_size != size or sha256(path) != digest:
            raise DiagnosticPhaseError("bit-preservation lineage changed: " + key)
    approval = json.loads(check(config["bit_preservation_approval"]).read_bytes())
    names = (
        "bit_preservation_amendment",
        "prior_diagnostic_result",
        "prior_diagnostic_closure",
        "prior_diagnostic_acceptance",
    )
    if (
        set(approval)
        != {"schema", "verdict", "approved", "reviewed_by", "scope", *names, *FLAGS}
        or approval.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-bit-preservation-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_BIT_PRESERVATION_DIAGNOSTIC"
        or approval.get("approved") is not True
        or approval.get("reviewed_by") != "local_probe_review"
        or any(
            approval[name].get(field) != config[name][field]
            for name in names
            for field in ("bytes", "sha256")
        )
    ):
        raise DiagnosticPhaseError("bit-preservation plan approval changed")
    _false(approval, "bit-preservation approval")


def bit_preserving_adapter_class(parent: Any, torch: Any, helper: Any) -> Any:
    class BitPreservingAdapter(parent):
        def features(self, source: Any) -> Any:
            if (
                source.requires_grad
                or source.dtype != torch.float32
                or source.ndim != 3
                or source.shape[0] != self.dimensions["source_layers"]
                or source.shape[-1] != self.dimensions["source_width"]
                or tuple(self.alpha.shape) != (40,)
                or self.alpha.dtype != torch.float32
            ):
                raise DiagnosticPhaseError(
                    "bit-preserving frozen-source/gate geometry changed"
                )
            primary = source[self.selected]
            secondary = source[self.secondary_selected]
            gated = helper.exact_zero_blend(primary, secondary, self.alpha, layer_dim=0)
            anchor = source[:1].expand(len(self.selected), -1, -1)
            return torch.cat((gated, anchor), -1)

    return BitPreservingAdapter


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise DiagnosticPhaseError("file binding fields changed")
    path = Path(str(value["path"]))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.is_symlink()
        or path.stat().st_size != value["bytes"]
        or sha256(path) != value["sha256"]
    ):
        raise DiagnosticPhaseError(f"bound input changed: {path}")
    return path


def write(path: Path, value: Any) -> dict[str, Any]:
    raw = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    raw = json.dumps(value, sort_keys=True, allow_nan=False).encode() + b"\n"
    flags = os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW
    if not path.exists():
        flags |= os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, "ab") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise DiagnosticPhaseError(f"cannot import {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise DiagnosticPhaseError(f"{label} flags changed")


def preserved_control(evidence: Mapping[str, Any]) -> dict[str, Any]:
    files = evidence.get("metadata_files")
    record = (
        files.get("run-v1/probes/probe-01.json") if isinstance(files, Mapping) else None
    )
    cleanup = (
        files.get("run-v1/cleanups/probe-01.json")
        if isinstance(files, Mapping)
        else None
    )
    if (
        evidence.get("schema")
        != "olmo-granite-two-source-gate-identity-failure-evidence/v1"
        or evidence.get("completed_probes") != 1
        or evidence.get("strict_zero") is not True
        or evidence.get("treatment_first_pass_reached_identity_comparison") is not True
        or evidence.get("treatment_optimizer_steps") != 0
        or evidence.get("tensor_files") != 0
        or evidence.get("tensor_files_hashed") != 0
        or not isinstance(record, Mapping)
        or record.get("bytes") != 25636
        or record.get("sha256") != PRESERVED_CONTROL_SHA256
        or not isinstance(record.get("content"), str)
        or not isinstance(cleanup, Mapping)
    ):
        raise DiagnosticPhaseError("identity failure evidence changed")
    if hashlib.sha256(record["content"].encode()).hexdigest() != record["sha256"]:
        raise DiagnosticPhaseError("preserved control bytes changed")
    control = json.loads(record["content"])
    cleanup_value = json.loads(str(cleanup.get("content")))
    if (
        control.get("arm") != "contemporaneous_primary_pure_kl"
        or control.get("case_id") != CASE_ID
        or control.get("training_step") != TRAINING_STEP
        or control.get("olmo2_prefix_tokens") != SOURCE_TOKENS
        or control.get("granite_prefix_tokens") != TARGET_TOKENS
        or cleanup_value
        != {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True}
    ):
        raise DiagnosticPhaseError("preserved control receipt changed")
    return control


def validate_config(
    config: Mapping[str, Any], path: Path, claimed: str
) -> dict[str, Any]:
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or sha256(path) != claimed
    ):
        raise DiagnosticPhaseError("config contract or SHA changed")
    if (
        config.get("worker_id") != "h100"
        or config.get("seed") != SEED
        or config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
        or config.get("flags") != FLAGS
        or set(config.get("helpers", {})) != {"feasibility_base", "exact_zero_gate"}
        or set(config.get("code", {})) != {"driver", "launcher", "collector"}
    ):
        raise DiagnosticPhaseError("fixed diagnostic contract changed")
    for value in (
        config["predecessor_config"],
        config["identity_failure_evidence"],
        config["cleanup_failure_evidence"],
        config["cleanup_amendment"],
        config["plan"],
        config["plan_approval"],
        *config["helpers"].values(),
        *(config[key] for key in BIT_LINEAGE),
        config["bit_preservation_approval"],
        *config["code"].values(),
    ):
        check(value)
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise DiagnosticPhaseError("active driver is not bound")
    cleanup_failure_path = check(config["cleanup_failure_evidence"])
    cleanup_failure = json.loads(cleanup_failure_path.read_bytes())
    if (
        cleanup_failure_path.stat().st_size != 87355
        or sha256(cleanup_failure_path) != CLEANUP_FAILURE_SHA256
        or sha256(check(config["cleanup_amendment"])) != CLEANUP_AMENDMENT_SHA256
        or cleanup_failure.get("schema")
        != "olmo-granite-alpha-zero-cleanup-failure-evidence/v1"
        or cleanup_failure.get("completed_arms") != 1
        or cleanup_failure.get("forward_backward_passes") != 1
        or cleanup_failure.get("optimizer_steps") != 0
        or cleanup_failure.get("treatment_started") is not False
        or cleanup_failure.get("strict_zero_receipt_present") is not False
        or cleanup_failure.get("normal_collector_ran") is not False
        or cleanup_failure.get("tensor_files") != 0
        or cleanup_failure.get("tensor_files_hashed") != 0
        or cleanup_failure.get("task_pids_absent") != [519348, 519349]
        or cleanup_failure.get("original_lock_released") is not True
    ):
        raise DiagnosticPhaseError("preserved cleanup failure or amendment changed")
    _false(cleanup_failure, "cleanup failure")
    evidence_path = check(config["identity_failure_evidence"])
    if (
        evidence_path.stat().st_size != 45267
        or sha256(evidence_path) != IDENTITY_FAILURE_SHA256
    ):
        raise DiagnosticPhaseError("identity failure evidence binding changed")
    evidence = json.loads(evidence_path.read_text())
    control = preserved_control(evidence)
    approval = json.loads(check(config["plan_approval"]).read_text())
    if (
        set(approval)
        != {
            "schema",
            "verdict",
            "approved",
            "scope",
            "plan",
            "identity_failure_evidence",
            *FLAGS,
        }
        or approval.get("schema")
        != "olmo-granite-two-source-gate-alpha-zero-diagnostic-plan-review/v1"
        or approval.get("verdict") != "APPROVE_FIXED_ALPHA_ZERO_DIAGNOSTIC_PLAN"
        or approval.get("approved") is not True
        or approval.get("scope")
        != "prospective fixed diagnostic only; independent local_probe_review approval; no GPU launch or code acceptance"
        or approval.get("plan", {}).get("bytes") != config["plan"]["bytes"]
        or approval.get("plan", {}).get("sha256") != config["plan"]["sha256"]
        or approval.get("identity_failure_evidence", {}).get("bytes")
        != config["identity_failure_evidence"]["bytes"]
        or approval.get("identity_failure_evidence", {}).get("sha256")
        != config["identity_failure_evidence"]["sha256"]
    ):
        raise DiagnosticPhaseError("diagnostic plan approval changed")
    _false(approval, "plan approval")
    base = load_module(
        "alpha_zero_feasibility_base", check(config["helpers"]["feasibility_base"])
    )
    predecessor_path = check(config["predecessor_config"])
    predecessor = json.loads(predecessor_path.read_text())
    inputs = base.validate_config(
        predecessor, predecessor_path, config["predecessor_config"]["sha256"]
    )
    probe = inputs["probes"][0]
    if (
        probe.get("arm") != "contemporaneous_primary_pure_kl"
        or probe.get("case_id") != CASE_ID
        or probe.get("training_step") != TRAINING_STEP
        or probe.get("olmo2_prefix_tokens") != SOURCE_TOKENS
        or probe.get("granite_prefix_tokens") != TARGET_TOKENS
        or predecessor.get("timeout_seconds") != TIMEOUT
        or predecessor.get("inner_timeout_seconds") != INNER_TIMEOUT
        or predecessor.get("cuda", {}).get("allocator_limit_bytes") != 44 << 30
        or predecessor.get("cuda", {}).get("process_ceiling_bytes") != 43 << 30
        or config.get("cuda") != predecessor.get("cuda")
        or config.get("lock") != predecessor.get("lock")
    ):
        raise DiagnosticPhaseError("inherited feasibility contract changed")
    validate_bit_preservation_lineage(config)
    gate_helper = load_module(
        "bit_preserving_gate", check(config["helpers"]["exact_zero_gate"])
    )
    output_root = str(config.get("output_root"))
    if not output_root.endswith("/alpha-zero-bit-preserving-v1/attempt-v1"):
        raise DiagnosticPhaseError("diagnostic output root changed")
    return {
        "base": base,
        "gate_helper": gate_helper,
        "predecessor": predecessor,
        "inputs": inputs,
        "probe": probe,
        "preserved_control": control,
    }


def raw_digest(tensor: Any, torch: Any) -> str:
    value = tensor.detach().contiguous().reshape(-1).cpu()
    return hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()


def tensor_snapshot(
    tensor: Any, torch: Any, *, retain: bool
) -> tuple[dict[str, Any], Any]:
    detached = tensor.detach().contiguous()
    shape = list(detached.shape)
    dtype = str(detached.dtype)
    header = json.dumps(
        {"shape": shape, "dtype": dtype}, sort_keys=True, separators=(",", ":")
    ).encode()
    raw_hasher = hashlib.sha256()
    legacy_hasher = hashlib.sha256(header + b"\0")
    value = detached.to(device="cpu", copy=True) if retain else None
    if retain:
        assert value is not None
        flat = value.reshape(-1)
    else:
        flat = detached.reshape(-1)
    for start in range(0, flat.numel(), 1 << 20):
        chunk = flat[start : start + (1 << 20)]
        if not retain:
            chunk = chunk.cpu()
        if not bool(torch.isfinite(chunk).all()):
            raise DiagnosticPhaseError("diagnostic tensor is nonfinite")
        raw = chunk.contiguous().view(torch.uint8).numpy().tobytes()
        raw_hasher.update(raw)
        legacy_hasher.update(raw)
    metadata = {
        "dtype": dtype,
        "shape": shape,
        "raw_digest": raw_hasher.hexdigest(),
        "legacy_digest": legacy_hasher.hexdigest(),
        "bytes": int(detached.numel() * detached.element_size()),
    }
    return metadata, value


def cache_snapshot(
    cache: Any, architectures: Any, torch: Any, *, retain: bool
) -> tuple[dict[str, Any], list[Any]]:
    components: list[dict[str, Any]] = []
    references: list[Any] = []
    legacy: list[str] = []
    for layer, pair in enumerate(architectures.cache_pairs(cache)):
        for kind, tensor in zip(("key", "value"), pair, strict=True):
            metadata, reference = tensor_snapshot(tensor, torch, retain=retain)
            components.append({"layer": layer, "kind": kind, **metadata})
            legacy.append(metadata["legacy_digest"])
            if retain:
                references.append(reference)
    return {
        "components": components,
        "raw_digest": canonical([row["raw_digest"] for row in components]),
        "legacy_digest": canonical(legacy),
        "bytes": sum(int(row["bytes"]) for row in components),
    }, references


def scalar_snapshot(
    value: Any, torch: Any, *, retain: bool
) -> tuple[dict[str, Any], Any]:
    metadata, reference = tensor_snapshot(value, torch, retain=retain)
    metadata["legacy_digest"] = canonical(float(value.detach().cpu().item()))
    return metadata, reference


def compare_tensor(
    reference: Any, observed: Any, torch: Any, *, chunk_elements: int = 1 << 20
) -> dict[str, Any]:
    observed_meta, _ = tensor_snapshot(observed, torch, retain=False)
    dtype_equal = str(reference.dtype) == observed_meta["dtype"]
    shape_equal = list(reference.shape) == observed_meta["shape"]
    if not dtype_equal or not shape_equal:
        raise DiagnosticPhaseError("fresh-pair dtype or shape changed")
    mismatch_count = 0
    maximum_absolute_difference = 0.0
    control_max = 0.0
    treatment_max = 0.0
    left = reference.reshape(-1)
    right = observed.detach().reshape(-1)
    for start in range(0, left.numel(), chunk_elements):
        stop = min(start + chunk_elements, left.numel())
        a = left[start:stop]
        b = right[start:stop].cpu()
        mismatch_count += int(torch.count_nonzero(a != b).item())
        a64, b64 = a.to(torch.float64), b.to(torch.float64)
        maximum_absolute_difference = max(
            maximum_absolute_difference,
            float(torch.max(torch.abs(a64 - b64)).item()) if a.numel() else 0.0,
        )
        control_max = max(
            control_max,
            float(torch.max(torch.abs(a64)).item()) if a.numel() else 0.0,
        )
        treatment_max = max(
            treatment_max,
            float(torch.max(torch.abs(b64)).item()) if b.numel() else 0.0,
        )
    denominator = max(control_max, treatment_max)
    relative_error = (
        0.0
        if maximum_absolute_difference == 0.0
        else maximum_absolute_difference / denominator
    )
    return {
        "dtype_equal": dtype_equal,
        "shape_equal": shape_equal,
        "raw_digest_equal": raw_digest(reference, torch) == observed_meta["raw_digest"],
        "element_mismatch_count": mismatch_count,
        "maximum_absolute_difference": maximum_absolute_difference,
        "relative_error": relative_error,
    }


def compare_cache(
    references: Sequence[Any], observed: Any, architectures: Any, torch: Any
) -> dict[str, Any]:
    tensors = [
        tensor for pair in architectures.cache_pairs(observed) for tensor in pair
    ]
    if len(tensors) != len(references):
        raise DiagnosticPhaseError("mapped-cache component count changed")
    components = [
        compare_tensor(reference, tensor, torch)
        for reference, tensor in zip(references, tensors, strict=True)
    ]
    return {
        "components": components,
        "all_exact": all(
            row["dtype_equal"]
            and row["shape_equal"]
            and row["raw_digest_equal"]
            and row["element_mismatch_count"] == 0
            for row in components
        ),
    }


def reference_bytes(references: Mapping[str, Any]) -> int:
    total = 0
    for value in references.values():
        values = value if isinstance(value, list) else [value]
        total += sum(int(item.numel() * item.element_size()) for item in values)
    if total >= REFERENCE_LIMIT_BYTES:
        raise DiagnosticPhaseError("CPU reference budget exceeded")
    return total


def host_rss_bytes() -> int:
    status = Path("/proc/self/status")
    if not status.is_file():
        return 0
    for line in status.read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) << 10
    raise DiagnosticPhaseError("host RSS is unavailable")


def validate_resource_evidence(
    rows: Sequence[Mapping[str, Any]], config: Mapping[str, Any], pid: int
) -> None:
    expected_keys = {
        "stage",
        "gpu",
        "host_memory",
        "processes",
        "own_bytes",
        "free_disk_bytes",
        "unix",
        "allocated_bytes",
        "reserved_bytes",
        "peak_allocated_bytes",
        "peak_reserved_bytes",
    }
    cuda = config["cuda"]
    if len(rows) != len(RESOURCE_STAGES):
        raise DiagnosticPhaseError("resource stage count changed")
    for row, stage in zip(rows, RESOURCE_STAGES, strict=True):
        processes = row.get("processes")
        by_pid = (
            {
                value.get("pid"): value.get("used_bytes")
                for value in processes
                if isinstance(value, Mapping)
            }
            if isinstance(processes, list)
            else {}
        )
        counters = [
            row.get(name)
            for name in (
                "allocated_bytes",
                "reserved_bytes",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
            )
        ]
        if (
            not isinstance(processes, list)
            or len(processes) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in counters
            )
        ):
            raise DiagnosticPhaseError("resource evidence changed")
        allocated, reserved, peak_allocated, peak_reserved = (
            cast(int, value) for value in counters
        )
        if (
            set(row) != expected_keys
            or row.get("stage") != stage
            or row.get("gpu", {}).get("uuid") != cuda["gpu_uuid"]
            or set(by_pid) != {cuda["protected_pid"], pid}
            or row.get("own_bytes") != by_pid.get(pid)
            or isinstance(row.get("own_bytes"), bool)
            or not isinstance(row.get("own_bytes"), int)
            or row["own_bytes"] < 0
            or row["own_bytes"] > cuda["process_ceiling_bytes"]
            or row.get("host_memory", {}).get("process_rss_bytes", HOST_RSS_LIMIT_BYTES)
            >= HOST_RSS_LIMIT_BYTES
            or allocated > reserved
            or allocated > peak_allocated
            or reserved > peak_reserved
            or peak_reserved > cuda["allocator_limit_bytes"]
        ):
            raise DiagnosticPhaseError("resource evidence changed")


def diagnostic_pass(
    runtime: Any,
    adapter: Any,
    source: Any,
    plan: Any,
    rendered: Mapping[str, Any],
    mods: Mapping[str, Any],
    torch: Any,
    *,
    retain: bool,
    references: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    prefix = list(rendered["prefix_ids"])
    continuation = list(rendered["continuation_ids"])
    targets = list(rendered["target_ids"])
    if (
        len(prefix) != TARGET_TOKENS
        or len(continuation) != 65
        or continuation[1:] != targets
    ):
        raise DiagnosticPhaseError("fixed rendered geometry changed")
    if (
        source.requires_grad
        or source.dtype != torch.float32
        or not bool(torch.isfinite(source).all())
    ):
        raise DiagnosticPhaseError("source must remain frozen finite FP32")
    if runtime.model.training or any(
        parameter.requires_grad for parameter in runtime.model.parameters()
    ):
        raise DiagnosticPhaseError("recipient model must remain frozen in eval mode")
    scoring, architectures = mods["continuation_scoring"], mods["mesh_architectures"]
    runtime.model.zero_grad(set_to_none=True)
    for parameter in adapter.parameters():
        parameter.grad = None
    runtime.trace.clear()
    runtime._native_prefix_length = len(prefix)
    runtime._forward_purpose = "alpha_zero_diagnostic_teacher"
    try:
        with torch.no_grad():
            teacher = runtime.model(
                input_ids=runtime.ids(prefix + continuation[:-1]),
                use_cache=True,
                logits_to_keep=64,
            )
    finally:
        runtime._native_prefix_length = 0
        runtime._forward_purpose = None
    teacher_trace = list(runtime.trace)
    teacher_proof = scoring.validate_execution(
        teacher_trace,
        len(prefix),
        continuation,
        execution_kind="native_full",
        prefix_ids=prefix,
        model_id=runtime.alias,
        purpose="alpha_zero_diagnostic_teacher",
    )
    teacher_logits = teacher.logits[:, -64:].detach().float()
    del teacher

    metadata: dict[str, Any] = {}
    retained: dict[str, Any] = {}
    comparisons: dict[str, Any] = {}

    def capture(name: str, value: Any) -> None:
        if name == "mapped_cache":
            row, held = cache_snapshot(value, architectures, torch, retain=retain)
            if references is not None:
                comparisons[name] = compare_cache(
                    references[name], value, architectures, torch
                )
        else:
            row, held = (
                scalar_snapshot(value, torch, retain=retain)
                if name in {"kl", "nll"}
                else tensor_snapshot(value, torch, retain=retain)
            )
            if references is not None:
                comparisons[name] = compare_tensor(references[name], value, torch)
        metadata[name] = row
        if retain:
            retained[name] = held

    features = adapter.features(source)
    capture("feature", features)
    normalized = (features.float() - adapter.x_mean) / adapter.x_scale
    del features
    capture("normalized_feature", normalized)
    encoded = torch.bmm(normalized, adapter.encoder)
    del normalized
    capture("encoded_latent", encoded)
    aligned = adapter.align_latent(encoded, plan)
    del encoded
    capture("aligned_latent", aligned)
    decoded = adapter.decode(aligned)
    del aligned
    capture("decoded_content", decoded)
    mapped_cache = architectures.content_to_cache(decoded, runtime.model)
    del decoded
    capture("mapped_cache", mapped_cache)
    runtime.trace.clear()
    runtime._native_prefix_length = 0
    runtime._forward_purpose = "alpha_zero_diagnostic_mapped"
    try:
        mapped = runtime.model(
            input_ids=runtime.ids(continuation[:-1]),
            past_key_values=mapped_cache,
            use_cache=False,
            logits_to_keep=64,
        )
    finally:
        runtime._native_prefix_length = 0
        runtime._forward_purpose = None
    mapped_trace = list(runtime.trace)
    mapped_proof = scoring.validate_execution(
        mapped_trace,
        len(prefix),
        continuation,
        execution_kind="cached_suffix",
        model_id=runtime.alias,
        purpose="alpha_zero_diagnostic_mapped",
    )
    logits = mapped.logits[:, -64:].float()
    capture("logits", logits)
    labels = runtime.ids(targets)
    kl = (
        torch.nn.functional.kl_div(
            logits.log_softmax(-1), teacher_logits.softmax(-1), reduction="batchmean"
        )
        / 64
    )
    nll = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
    )
    capture("kl", kl)
    capture("nll", nll)
    kl.backward()
    if source.grad is not None or any(
        parameter.grad is not None for parameter in runtime.model.parameters()
    ):
        raise DiagnosticPhaseError("frozen source or recipient received gradients")
    gradients: dict[str, Any] = {}
    for name, parameter in adapter.named_parameters():
        if name == "alpha":
            continue
        if name not in NORMAL_PARAMETERS or parameter.grad is None:
            raise DiagnosticPhaseError("normal gradient inventory changed")
        row, held = tensor_snapshot(parameter.grad, torch, retain=retain)
        gradients[name] = row
        if retain:
            retained[f"gradient:{name}"] = held
        elif references is not None:
            comparisons[f"gradient:{name}"] = compare_tensor(
                references[f"gradient:{name}"], parameter.grad, torch
            )
    if set(gradients) != set(NORMAL_PARAMETERS):
        raise DiagnosticPhaseError("normal gradient inventory changed")
    alpha = getattr(adapter, "alpha", None)
    alpha_gradient = {"present": False, "finite": True, "norm": 0.0}
    if alpha is not None:
        if alpha.grad is None or not bool(torch.isfinite(alpha.grad).all()):
            raise DiagnosticPhaseError("alpha gradient is absent or nonfinite")
        alpha_gradient = {
            "present": True,
            "finite": True,
            "norm": float(
                torch.linalg.vector_norm(alpha.grad.detach().float()).cpu().item()
            ),
        }
    return (
        {
            "boundaries": metadata,
            "normal_gradients": gradients,
            "alpha_gradient": alpha_gradient,
            "rendered_tokens": {
                "prefix_ids": prefix,
                "prefix_ids_sha256": canonical(prefix),
                "continuation_ids": continuation,
                "continuation_ids_sha256": canonical(continuation),
                "target_ids": targets,
                "target_ids_sha256": canonical(targets),
            },
            "teacher_trace": teacher_trace,
            "teacher_proof": teacher_proof,
            "mapped_trace": mapped_trace,
            "mapped_proof": mapped_proof,
            "forward_backward_passes": 1,
            "optimizer_steps": 0,
            "updates": 0,
            "endpoints_written": 0,
        },
        retained,
        comparisons,
    )


def legacy_comparison(
    fresh: Mapping[str, Any], preserved: Mapping[str, Any]
) -> dict[str, Any]:
    old = preserved["first_pass"]
    old_boundaries = old["identity_digests"]
    old_gradients = old["normal_gradient_digests"]
    boundary = {
        name: {
            "legacy_digest_equal": fresh["boundaries"][name]["legacy_digest"]
            == old_boundaries[name]
        }
        for name in FORWARD_BOUNDARIES
    }
    gradients = {
        name: {
            "legacy_digest_equal": fresh["normal_gradients"][name]["legacy_digest"]
            == old_gradients[name]
        }
        for name in NORMAL_PARAMETERS
    }
    return {"boundaries": boundary, "normal_gradients": gradients}


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    validated = validate_config(config, config_path, claimed)
    if output != Path(str(config["output_root"])) / "run-v1":
        raise DiagnosticPhaseError("output path differs from frozen config")
    output.mkdir(parents=True, exist_ok=False)
    (output / "cleanups").mkdir(exist_ok=False)
    write(
        output / "RUN.json",
        {
            "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
            "worker_id": "h100",
            **FLAGS,
        },
    )
    base = validated["base"]
    predecessor = validated["predecessor"]
    inputs = validated["inputs"]
    mods = base.load_helpers(predecessor)
    admission = mods["resource_guard"].resources(dict(predecessor), admission=True)
    write(
        output / "admission.json",
        {
            "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-admission/v1",
            **admission,
            **FLAGS,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != predecessor["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise DiagnosticPhaseError("CUDA environment controls changed")
    import torch
    import transformers

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        predecessor["cuda"]["allocator_limit_bytes"] / total, 0
    )
    runtime_controls = write(
        output / "runtime-controls.json",
        {
            "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-runtime-controls/v1",
            "seed": SEED,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "allocator_limit_bytes": predecessor["cuda"]["allocator_limit_bytes"],
            "host_rss_limit_bytes": HOST_RSS_LIMIT_BYTES,
            **FLAGS,
        },
    )
    resources_path = output / "resources.jsonl"
    cleanup_bindings: list[dict[str, Any]] = []
    arm_bindings: list[dict[str, Any]] = []
    references: dict[str, Any] = {}
    fresh_control: dict[str, Any] | None = None
    treatment_comparisons: dict[str, Any] | None = None
    deadline = time.monotonic() + INNER_TIMEOUT
    for index, arm in enumerate(("control", "treatment"), 1):
        if time.monotonic() >= deadline:
            raise DiagnosticPhaseError("inner diagnostic timeout exceeded")
        runtime = adapter = source_payload = source = plan = None
        cleanup_path = output / "cleanups" / f"{arm}.json"
        try:
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            roster = mods["roster_runtime"]
            frozen_manifest = json.loads(check(predecessor["manifest"]).read_text())
            runtime = mods["selected_layer_training"].build_bf16_runtime(
                frozen_manifest["models"]["granite"],
                torch=torch,
                transformers=transformers,
                rendering=mods["mesh_rendering"],
                roster=roster,
            )
            roster._validate_execution_domain(torch, runtime.model)
            if (
                runtime.identity != base.TARGET_IDENTITY
                or runtime.model_artifacts_sha256 != base.TARGET_ARTIFACT
            ):
                raise DiagnosticPhaseError("Granite runtime identity changed")
            model_before = mods["fit_probe"]._manifest(torch, roster, runtime.model)
            append(
                resources_path,
                mods["fit_probe"].resource_row(
                    predecessor,
                    mods["resource_guard"],
                    torch,
                    f"{arm}-target-model-loaded",
                ),
            )
            mapped = mods["selected_layer_training"].mapped_adapter_class(
                mods["mesh_adapter"].PositionAwareAdapter, "primary_monotone", torch
            )
            adapter_class = (
                bit_preserving_adapter_class(
                    base.gated_adapter_class(mapped, torch),
                    torch,
                    validated["gate_helper"],
                )
                if arm == "treatment"
                else mapped
            )
            adapter = adapter_class(**base.DIMENSIONS).to(
                device="cpu", dtype=torch.float32
            )
            checkpoint_path = base.stat_check(predecessor["initialized_checkpoint"])
            checkpoint_stat = base.stat_identity(checkpoint_path)
            if (
                inputs["checkpoint_identities"].get(str(checkpoint_path))
                != checkpoint_stat
            ):
                raise DiagnosticPhaseError(
                    "accepted initializer checkpoint stat changed"
                )
            checkpoint = base.load_initialized_checkpoint(
                checkpoint_path, checkpoint_stat, predecessor["primary_mapping"], torch
            )
            base.load_adapter_initializer_on_cuda(
                adapter,
                checkpoint["state_dict"],
                inputs["initialized_manifest"],
                torch,
                roster,
                mods["fit_probe"],
            )
            checkpoint = None
            if arm == "treatment":
                adapter.install_gate(inputs["secondary_mapping"])
                if not bool(
                    torch.equal(adapter.alpha, torch.zeros_like(adapter.alpha))
                ):
                    raise DiagnosticPhaseError("alpha did not initialize to exact zero")
            parameter_versions_before = base.parameter_versions(adapter)
            append(
                resources_path,
                mods["fit_probe"].resource_row(
                    predecessor,
                    mods["resource_guard"],
                    torch,
                    f"{arm}-initializer-loaded",
                ),
            )
            source_record = inputs["source_records"][CASE_ID]
            expected_source_stat = source_record["stat_identity"]
            source_payload = base.load_source(source_record, torch)
            case = inputs["indexed"][CASE_ID]
            rendered = mods["fit_probe"]._render(runtime, case, mods["mesh_rendering"])
            source = source_payload["source"].to("cuda:0")
            if source.dtype != torch.float32 or int(source.shape[1]) != SOURCE_TOKENS:
                raise DiagnosticPhaseError("source FP32 geometry changed")
            plan = mods["mesh_rendering"].alignment_plan(
                source_payload["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            receipt, held, comparisons = diagnostic_pass(
                runtime,
                adapter,
                source,
                plan,
                rendered,
                mods,
                torch,
                retain=arm == "control",
                references=references if arm == "treatment" else None,
            )
            parameter_versions_after = base.parameter_versions(adapter)
            if parameter_versions_after != parameter_versions_before:
                raise DiagnosticPhaseError(
                    "adapter parameters changed without an update"
                )
            if (
                mods["fit_probe"]._manifest(torch, roster, runtime.model)
                != model_before
            ):
                raise DiagnosticPhaseError("recipient model changed")
            append(
                resources_path,
                mods["fit_probe"].resource_row(
                    predecessor, mods["resource_guard"], torch, f"{arm}-pass-complete"
                ),
            )
            if (
                base.stat_identity(Path(str(source_record["file"]["path"])))
                != expected_source_stat
            ):
                raise DiagnosticPhaseError("source changed during diagnostic")
            if base.stat_identity(checkpoint_path) != checkpoint_stat:
                raise DiagnosticPhaseError(
                    "initializer checkpoint changed during diagnostic"
                )
            if arm == "control":
                references = held
                retained_bytes = reference_bytes(references)
                fresh_control = receipt
                receipt["preserved_control_comparison"] = legacy_comparison(
                    receipt, validated["preserved_control"]
                )
                receipt["cpu_reference_bytes"] = retained_bytes
            else:
                treatment_comparisons = comparisons
                receipt["fresh_control_comparison"] = comparisons
            receipt.update(
                {
                    "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-arm/v1",
                    "arm": arm,
                    "case_id": CASE_ID,
                    "training_step": TRAINING_STEP,
                    "source_dtype": "torch.float32",
                    "source_stat": expected_source_stat,
                    "initialized_checkpoint_stat": checkpoint_stat,
                    "parameter_versions_before": parameter_versions_before,
                    "parameter_versions_after": parameter_versions_after,
                    "parameter_versions_unchanged": True,
                    "source_only": True,
                    "recipient_frozen": True,
                    "source_frozen": True,
                    **FLAGS,
                }
            )
            arm_bindings.append(write(output / "arms" / f"{arm}.json", receipt))
            if host_rss_bytes() >= HOST_RSS_LIMIT_BYTES:
                raise DiagnosticPhaseError("host RSS cap exceeded")
        finally:
            if adapter is not None:
                try:
                    adapter.to("cpu")
                except BaseException:
                    pass
            adapter = source_payload = source = plan = None
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            if runtime is not None:
                cleanup = mods["fit_probe"]._cleanup(
                    torch, mods["roster_runtime"], runtime, cleanup_path
                )
                runtime = None
                if cleanup != {
                    "allocated_bytes": 0,
                    "reserved_bytes": 0,
                    "strict_zero": True,
                }:
                    raise DiagnosticPhaseError("strict-zero cleanup changed")
                cleanup_bindings.append(binding(cleanup_path))
        if index == 1 and len(cleanup_bindings) != 1:
            raise DiagnosticPhaseError("control was not cleaned before treatment")
        if time.monotonic() >= deadline:
            raise DiagnosticPhaseError("inner diagnostic timeout exceeded")
    if (
        len(arm_bindings) != 2
        or len(cleanup_bindings) != 2
        or fresh_control is None
        or treatment_comparisons is None
    ):
        raise DiagnosticPhaseError("diagnostic completion count changed")
    references.clear()
    gc.collect()
    resource_rows = [
        json.loads(line) for line in resources_path.read_text().splitlines()
    ]
    validate_resource_evidence(resource_rows, predecessor, os.getpid())
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "arms": arm_bindings,
        "cleanups": cleanup_bindings,
        "resources": binding(resources_path),
        "runtime_controls": runtime_controls,
        "forward_backward_passes": 2,
        "optimizer_constructed": False,
        "optimizer_steps": 0,
        "gradient_clipping_performed": False,
        "updates": 0,
        "endpoints_written": 0,
        "tensor_outputs_written": 0,
        "training_performed": False,
        "evaluation_performed": False,
        "strict_zero_each_arm": True,
        "diagnosis_only": True,
        **FLAGS,
    }
    result_binding = write(output / "result.json", result)
    write(
        output / "WORK-COMPLETE.json",
        {
            "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": result_binding,
            **FLAGS,
        },
    )
    return result


def validate_only(config_path: Path, claimed: str) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    validate_config(config, config_path, claimed)
    import torch

    if torch.cuda.is_initialized():
        raise DiagnosticPhaseError("CPU validation initialized CUDA")
    return {
        "schema": CPU_SCHEMA,
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "case_id": CASE_ID,
        "forward_backward_passes": 2,
        "optimizer_steps": 0,
        "source_dtype": "torch.float32",
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "torch_imported": True,
        "cuda_initialized": False,
        **FLAGS,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    try:
        value = (
            validate_only(args.config, args.config_sha256)
            if args.validate_only
            else execute(args.config, args.config_sha256, args.output)
        )
        print(json.dumps(value, sort_keys=True, allow_nan=False), flush=True)
    except BaseException as exc:
        if not args.validate_only and args.output.is_dir():
            try:
                write(
                    args.output / "FAILED.json",
                    {
                        "schema": "olmo-granite-two-source-gate-alpha-zero-diagnostic-failed/v1",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                        "failed_unix": time.time(),
                        "config_sha256": args.config_sha256,
                        **FLAGS,
                    },
                )
            except BaseException:
                pass
        raise


if __name__ == "__main__":
    main()
