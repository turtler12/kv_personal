"""Disposable four-probe feasibility phase for the latent-capacity adapter."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
import traceback
from types import ModuleType
from typing import Any, Mapping, Sequence


CONFIG_SCHEMA = "olmo-granite-primary-capacity-feasibility-config/v1"
RESULT_SCHEMA = "olmo-granite-primary-capacity-feasibility-result/v1"
CPU_SCHEMA = "olmo-granite-primary-capacity-feasibility-cpu-validation/v1"
SEED = 2026100222
TIMEOUT = 900
INNER_TIMEOUT = 780
OUTPUT_ROOT = Path(
    "/home/ubuntu/model-mesh-20260926/olmo-granite-primary-capacity-v1/"
    "feasibility-source-contract-v2/attempt-v1"
)
CONTROL = "fixed_primary_control"
TREATMENT = "independent_rank64_treatment"
MAX_SOURCE = {
    "case_id": "wikitext-train-c0ab49320a3fd6cb02adf251",
    "training_step": 1692,
    "source_tokens": 639,
    "target_tokens": 708,
    "extreme": "maximum_source",
}
MAX_TARGET = {
    "case_id": "wikitext-train-c1d3603fa6d805b903aea3f2",
    "training_step": 652,
    "source_tokens": 607,
    "target_tokens": 720,
    "extreme": "maximum_target",
}
PROBES = tuple(
    {**case, "arm": arm}
    for case in (MAX_SOURCE, MAX_TARGET)
    for arm in (CONTROL, TREATMENT)
)
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 8192,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
OPTIMIZER = {
    "name": "AdamW",
    "lr": 1e-5,
    "eps": 1e-6,
    "betas": [0.9, 0.999],
    "weight_decay": 0.01,
    "foreach": False,
    "clip_norm": 1.0,
}
BASE_PARAMETERS = 194_908_160
TREATMENT_PARAMETERS = 242_094_080
FLAGS = {
    "quality_certified": False,
    "qualification_allowed": False,
    "route_qualified": False,
    "promotion_allowed": False,
    "winner_selected": False,
}
BASE_HELPERS = {
    "resource_guard",
    "roster_runtime",
    "mesh_adapter",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
    "exact_zero_gate",
}
HELPERS = BASE_HELPERS | {"predecessor_phase", "primary_capacity_adapter"}
HELPER_ORDER = (
    "resource_guard",
    "roster_runtime",
    "mesh_architectures",
    "mesh_rendering",
    "continuation_scoring",
    "mesh_adapter",
    "transfer_runtime",
    "selected_layer_training",
    "objective_switch",
    "train_core",
    "fit_probe",
    "exact_zero_gate",
    "predecessor_phase",
    "primary_capacity_adapter",
)
CODE_KEYS = {"driver", "launcher", "collector"}
TOP_KEYS = {
    "schema",
    "worker_id",
    "seed",
    "predecessor_config",
    "proposal",
    "proposal_review",
    "serialization_bound_amendment",
    "serialization_bound_review",
    "primary_capacity_adapter",
    "adapter_review",
    "helpers",
    "code",
    "probes",
    "cuda",
    "lock",
    "models",
    "dimensions",
    "optimizer",
    "tensor_budget",
    "timeout_seconds",
    "inner_timeout_seconds",
    "output_root",
    "flags",
}


class ProbePhaseError(RuntimeError):
    pass


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _false_flags(value: Mapping[str, Any]) -> bool:
    return all(value.get(key) is expected for key, expected in FLAGS.items())


def _binding(raw: bytes, path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def snapshot(value: Any, *, label: str) -> tuple[Path, bytes]:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise ProbePhaseError(f"{label} binding fields changed")
    path = Path(str(value["path"]))
    if not path.is_absolute():
        raise ProbePhaseError(f"{label} path must be absolute")
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ProbePhaseError(f"{label} is not a regular file")
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 8 << 20):
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    observed = os.lstat(path)
    raw = b"".join(chunks)

    def stable(value: os.stat_result) -> tuple[int, int, int, int]:
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns)

    if (
        stable(before) != stable(after)
        or stat.S_ISLNK(observed.st_mode)
        or stable(observed) != stable(after)
        or _binding(raw, path) != dict(value)
    ):
        raise ProbePhaseError(f"{label} changed while snapshotted")
    return path, raw


def snapshot_json(value: Any, *, label: str) -> tuple[Path, dict[str, Any]]:
    path, raw = snapshot(value, label=label)
    try:
        parsed = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ProbePhaseError(f"{label} is not valid JSON") from error
    if not isinstance(parsed, dict):
        raise ProbePhaseError(f"{label} must contain a JSON object")
    return path, parsed


def compile_module(name: str, value: Any) -> ModuleType:
    path, raw = snapshot(value, label=f"helper {name}")
    module = ModuleType(name)
    module.__file__ = str(path)
    sys.modules[name] = module
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_helpers(config: Mapping[str, Any]) -> dict[str, ModuleType]:
    values = config.get("helpers")
    if not isinstance(values, Mapping) or set(values) != HELPERS:
        raise ProbePhaseError("helper inventory changed")
    if not _same_content(
        values["primary_capacity_adapter"], config.get("primary_capacity_adapter")
    ):
        raise ProbePhaseError(
            "reviewed capacity adapter differs from executable helper"
        )
    modules: dict[str, ModuleType] = {}
    for name in HELPER_ORDER:
        modules[name] = compile_module(name, values[name])
    if modules["primary_capacity_adapter"].CAPACITY_RANK != 64:
        raise ProbePhaseError("capacity adapter rank changed")
    return modules


def _same_content(left: Any, right: Any) -> bool:
    return (
        isinstance(left, Mapping)
        and isinstance(right, Mapping)
        and left.get("bytes") == right.get("bytes")
        and left.get("sha256") == right.get("sha256")
    )


def validate_helper_lineage(
    config: Mapping[str, Any], predecessor: Mapping[str, Any]
) -> None:
    configured = config.get("helpers")
    inherited = predecessor.get("helpers")
    code = predecessor.get("code")
    if (
        not isinstance(configured, Mapping)
        or not isinstance(inherited, Mapping)
        or not isinstance(code, Mapping)
        or set(configured) != HELPERS
        or set(inherited) != BASE_HELPERS
        or any(
            not _same_content(configured[name], inherited[name])
            for name in BASE_HELPERS
        )
        or not _same_content(configured["predecessor_phase"], code.get("driver"))
    ):
        raise ProbePhaseError("accepted training helper lineage changed")


def load_predecessor_validator(
    config: Mapping[str, Any], predecessor: Mapping[str, Any]
) -> ModuleType:
    configured = config.get("helpers")
    code = predecessor.get("code")
    if (
        not isinstance(configured, Mapping)
        or not isinstance(code, Mapping)
        or not _same_content(configured.get("predecessor_phase"), code.get("driver"))
    ):
        raise ProbePhaseError("accepted training driver lineage changed")
    # The accepted validator requires its own bound driver path to be __file__.
    # Compile the already content-matched original binding instead of spoofing the
    # staged helper module's identity or weakening the accepted validation.
    return compile_module("accepted_predecessor_training_phase", code["driver"])


def _stat_shape(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and set(value) == {"path", "bytes", "device", "inode", "mtime_ns"}
        and isinstance(value.get("path"), str)
        and all(
            isinstance(value.get(key), int)
            and not isinstance(value.get(key), bool)
            and value[key] >= 0
            for key in ("bytes", "device", "inode", "mtime_ns")
        )
    )


def _validate_probe_cases(
    data: Mapping[str, Any], configured: Any
) -> dict[str, Mapping[str, Any]]:
    rows = data.get("training_cases") or data.get("cases")
    if not isinstance(rows, list):
        raise ProbePhaseError("accepted TRAIN2048 cases missing")
    indexed = {str(row.get("id")): row for row in rows if isinstance(row, Mapping)}
    if len(indexed) != len(rows):
        raise ProbePhaseError("accepted TRAIN2048 case identities changed")
    for expected in (MAX_SOURCE, MAX_TARGET):
        row = indexed.get(expected["case_id"])
        checks = row.get("render_checks") if isinstance(row, Mapping) else None
        if not isinstance(checks, Mapping):
            raise ProbePhaseError("probe case rendering evidence missing")
        qwen, granite = checks.get("olmo2"), checks.get("granite")
        if (
            not isinstance(qwen, Mapping)
            or not isinstance(granite, Mapping)
            or qwen.get("prefix_tokens") != expected["source_tokens"]
            or granite.get("prefix_tokens") != expected["target_tokens"]
        ):
            raise ProbePhaseError("probe case geometry changed")
    order = data.get("training_order")
    if not isinstance(order, list) or len(order) != len(rows):
        raise ProbePhaseError("accepted TRAIN960 order missing")
    steps: dict[str, int] = {}
    for row in order:
        if not isinstance(row, Mapping):
            continue
        case_id, step = row.get("case_id"), row.get("step")
        if isinstance(case_id, str) and isinstance(step, int):
            steps[case_id] = step
    if len(steps) != len(rows):
        raise ProbePhaseError("accepted TRAIN960 step identities changed")
    source_sorted = sorted(
        rows,
        key=lambda row: (
            -int(row["render_checks"]["olmo2"]["prefix_tokens"]),
            -int(row["render_checks"]["granite"]["prefix_tokens"]),
            steps[str(row["id"])],
            str(row["id"]),
        ),
    )
    target_sorted = sorted(
        rows,
        key=lambda row: (
            -int(row["render_checks"]["granite"]["prefix_tokens"]),
            -int(row["render_checks"]["olmo2"]["prefix_tokens"]),
            steps[str(row["id"])],
            str(row["id"]),
        ),
    )
    if (
        source_sorted[0]["id"] != MAX_SOURCE["case_id"]
        or target_sorted[0]["id"] != MAX_TARGET["case_id"]
        or steps[MAX_SOURCE["case_id"]] != MAX_SOURCE["training_step"]
        or steps[MAX_TARGET["case_id"]] != MAX_TARGET["training_step"]
    ):
        raise ProbePhaseError("metadata maxima changed")
    if configured != list(PROBES):
        raise ProbePhaseError("four-probe order changed")
    return indexed


def validate_config(
    config: Mapping[str, Any],
    path: Path,
    claimed: str,
    modules: Mapping[str, ModuleType] | None = None,
) -> dict[str, Any]:
    _, config_raw = snapshot(
        {"path": str(path), "bytes": path.stat().st_size, "sha256": claimed},
        label="config",
    )
    if (
        set(config) != TOP_KEYS
        or config.get("schema") != CONFIG_SCHEMA
        or json.loads(config_raw) != config
    ):
        raise ProbePhaseError("config schema, keyset, or bytes changed")
    if config.get("worker_id") != "h100" or config.get("seed") != SEED:
        raise ProbePhaseError("worker or seed changed")
    if (
        config.get("timeout_seconds") != TIMEOUT
        or config.get("inner_timeout_seconds") != INNER_TIMEOUT
    ):
        raise ProbePhaseError("probe time bounds changed")
    if Path(str(config.get("output_root"))) != OUTPUT_ROOT:
        raise ProbePhaseError("output root changed")
    if config.get("dimensions") != DIMENSIONS or config.get("optimizer") != OPTIMIZER:
        raise ProbePhaseError("dimensions or optimizer changed")
    if config.get("flags") != FLAGS:
        raise ProbePhaseError("qualification flags changed")
    if not isinstance(config.get("code"), Mapping) or set(config["code"]) != CODE_KEYS:
        raise ProbePhaseError("code inventory changed")
    for name, value in config["code"].items():
        snapshot(value, label=f"code {name}")
    mods = dict(modules or load_helpers(config))
    predecessor_path, predecessor = snapshot_json(
        config["predecessor_config"], label="predecessor config"
    )
    if (
        config["predecessor_config"].get("sha256")
        != "16217c7c50a61d63c9888fa9abefb7424d491cc0c3a4bd7ac4eb28182a96440e"
    ):
        raise ProbePhaseError("accepted predecessor config changed")
    predecessor_validator = load_predecessor_validator(config, predecessor)
    predecessor_inputs = predecessor_validator.validate_config(
        predecessor, predecessor_path, config["predecessor_config"]["sha256"]
    )
    validate_helper_lineage(config, predecessor)
    for key in ("cuda", "lock", "models", "dimensions"):
        if config[key] != predecessor[key]:
            raise ProbePhaseError(f"{key} differs from accepted H feasibility spine")
    expected_budget = {
        "historical_tensor_files": 4,
        "new_tensor_files": 0,
        "metadata_bytes_maximum": 256 << 20,
        "disk_reserve_bytes": 30 << 30,
    }
    if config.get("tensor_budget") != expected_budget:
        raise ProbePhaseError("metadata-only feasibility tensor budget changed")
    cuda = config["cuda"]
    if (
        cuda.get("gpu_uuid") != "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e"
        or cuda.get("protected_pid") != 68068
        or cuda.get("minimum_free_bytes") != 50 << 30
        or cuda.get("allocator_limit_bytes") != 42 << 30
        or cuda.get("process_ceiling_bytes") != 43 << 30
        or cuda.get("minimum_host_available_bytes") != 64 << 30
        or cuda.get("process_rss_ceiling_bytes") != 64 << 30
        or cuda.get("disk_reserve_bytes") != 30 << 30
    ):
        raise ProbePhaseError("resource ceilings changed")
    snapshot(config["proposal"], label="proposal")
    _, proposal_review = snapshot_json(
        config["proposal_review"], label="proposal review"
    )
    snapshot(
        config["serialization_bound_amendment"], label="serialization bound amendment"
    )
    _, serialization_review = snapshot_json(
        config["serialization_bound_review"], label="serialization bound review"
    )
    snapshot(config["primary_capacity_adapter"], label="primary capacity adapter")
    _, adapter_review = snapshot_json(config["adapter_review"], label="adapter review")
    if not _same_content(
        config["primary_capacity_adapter"],
        config["helpers"]["primary_capacity_adapter"],
    ):
        raise ProbePhaseError("executed adapter differs from reviewed adapter")
    if (
        proposal_review.get("schema")
        != "olmo-granite-primary-capacity-proposal-independent-review/v1"
        or proposal_review.get("verdict")
        != "APPROVE_PROSPECTIVE_PRIMARY_CAPACITY_PROPOSAL_ONLY"
        or proposal_review.get("approved") is not True
        or not _same_content(proposal_review.get("proposal"), config["proposal"])
        or serialization_review.get("schema")
        != "olmo-granite-primary-capacity-serialization-bound-independent-review/v1"
        or serialization_review.get("verdict")
        != "APPROVE_PROSPECTIVE_SERIALIZATION_BOUND"
        or serialization_review.get("approved") is not True
        or not _same_content(
            serialization_review.get("amendment"),
            config["serialization_bound_amendment"],
        )
        or serialization_review.get("control_endpoint_bytes_maximum") != 819_085_632
        or serialization_review.get("treatment_endpoint_bytes_maximum") != 1_007_829_312
        or serialization_review.get("pair_endpoint_bytes_maximum") != 1_826_914_944
        or adapter_review.get("schema")
        != "olmo-granite-primary-capacity-adapter-code-review/v1"
        or adapter_review.get("verdict")
        != "APPROVE_LOCAL_PRIMARY_CAPACITY_ADAPTER_FOR_FEASIBILITY_PAYLOAD_PREPARATION"
        or adapter_review.get("approved") is not True
        or adapter_review.get("payload_construction_approved") is not True
        or not isinstance(adapter_review.get("files"), Mapping)
        or not _same_content(
            adapter_review["files"].get("primary_capacity_adapter.py"),
            config["primary_capacity_adapter"],
        )
        or any(
            not _false_flags(item)
            for item in (proposal_review, serialization_review, adapter_review)
        )
    ):
        raise ProbePhaseError(
            "proposal, serialization, or adapter review lineage changed"
        )
    _, data = snapshot_json(predecessor["data"], label="accepted TRAIN2048 data")
    rows = data.get("training_cases")
    order = data.get("training_order")
    if (
        not isinstance(rows, list)
        or len(rows) != 2048
        or not isinstance(order, list)
        or len(order) != 2048
    ):
        raise ProbePhaseError("accepted TRAIN2048 inventory changed")
    indexed = {str(row.get("id")): row for row in rows if isinstance(row, Mapping)}
    steps: dict[str, int] = {}
    for row in order:
        if (
            isinstance(row, Mapping)
            and isinstance(row.get("case_id"), str)
            and type(row.get("step")) is int
        ):
            steps[row["case_id"]] = row["step"]
    if (
        len(indexed) != 2048
        or len(steps) != 2048
        or config.get("probes") != list(PROBES)
    ):
        raise ProbePhaseError("four-probe inventory changed")
    for expected in (MAX_SOURCE, MAX_TARGET):
        row = indexed.get(expected["case_id"])
        checks = row.get("render_checks") if isinstance(row, Mapping) else None
        if (
            not isinstance(checks, Mapping)
            or checks.get("olmo2", {}).get("prefix_tokens") != expected["source_tokens"]
            or checks.get("granite", {}).get("prefix_tokens")
            != expected["target_tokens"]
            or steps.get(expected["case_id"]) != expected["training_step"]
        ):
            raise ProbePhaseError("probe case geometry changed")
    source_sorted = sorted(
        rows,
        key=lambda row: (
            -int(row["render_checks"]["olmo2"]["prefix_tokens"]),
            -int(row["render_checks"]["granite"]["prefix_tokens"]),
            int(steps[str(row["id"])]),
            str(row["id"]),
        ),
    )
    target_sorted = sorted(
        rows,
        key=lambda row: (
            -int(row["render_checks"]["granite"]["prefix_tokens"]),
            -int(row["render_checks"]["olmo2"]["prefix_tokens"]),
            int(steps[str(row["id"])]),
            str(row["id"]),
        ),
    )
    if (
        source_sorted[0]["id"] != MAX_SOURCE["case_id"]
        or target_sorted[0]["id"] != MAX_TARGET["case_id"]
    ):
        raise ProbePhaseError("metadata maxima changed")
    source_rows = select_probe_sources(predecessor, indexed, predecessor_validator)
    probe_ids = {MAX_SOURCE["case_id"], MAX_TARGET["case_id"]}
    if probe_ids - set(source_rows):
        raise ProbePhaseError("probe sources absent from accepted source manifest")
    checkpoint_identities = predecessor_inputs["checkpoint_identities"]
    initialized_path = Path(str(predecessor["initialized_checkpoint"]["path"]))
    seeded_path = Path(str(predecessor["seeded_control_checkpoint"]["path"]))
    initialized_stat = checkpoint_identities.get(str(initialized_path))
    seeded_stat = checkpoint_identities.get(str(seeded_path))
    if not _stat_shape(initialized_stat) or not _stat_shape(seeded_stat):
        raise ProbePhaseError("accepted checkpoint stat identities missing")
    for case_id in sorted(probe_ids):
        record = source_rows[case_id]
        if not _stat_shape(record.get("stat_identity")):
            raise ProbePhaseError("accepted source stat identity missing")
    return {
        "predecessor": predecessor,
        "predecessor_inputs": predecessor_inputs,
        "indexed": indexed,
        "source_rows": source_rows,
        "initialized_stat": initialized_stat,
        "seeded_stat": seeded_stat,
        "initialized_manifest": predecessor_inputs["initialized_manifest"],
        "modules": mods,
    }


def _source_stat(record: Mapping[str, Any], descriptor: int) -> None:
    expected = record["stat_identity"]
    path = Path(str(expected["path"]))
    for observed in (os.fstat(descriptor), os.lstat(path)):
        identity = {
            "path": str(path),
            "bytes": observed.st_size,
            "device": observed.st_dev,
            "inode": observed.st_ino,
            "mtime_ns": observed.st_mtime_ns,
        }
        if not stat.S_ISREG(observed.st_mode) or identity != expected:
            raise ProbePhaseError("historical tensor stat identity changed")


def check_source_stat(record: Mapping[str, Any]) -> None:
    descriptor = os.open(record["file"]["path"], os.O_RDONLY | os.O_NOFOLLOW)
    try:
        _source_stat(record, descriptor)
    finally:
        os.close(descriptor)


def select_probe_sources(
    predecessor: Mapping[str, Any], indexed: Mapping[str, Any], validator: Any
) -> dict[str, Any]:
    """Select this study's extrema from the full accepted source inventory."""
    _, manifest = snapshot_json(
        predecessor["source_manifest"], label="full source manifest"
    )
    _, physical = snapshot_json(
        predecessor["capture_physical_closure"], label="source physical closure"
    )
    rows = manifest.get("records")
    if not isinstance(rows, list) or len(rows) != 2112:
        raise ProbePhaseError("full accepted source inventory changed")
    by_id = {row["case_id"]: row for row in rows if isinstance(row, Mapping)}
    if len(by_id) != len(rows):
        raise ProbePhaseError("full accepted source identities duplicated")
    selected = {}
    for expected in (MAX_SOURCE, MAX_TARGET):
        case_id = expected["case_id"]
        row, case = by_id.get(case_id), indexed[case_id]
        if (
            not isinstance(row, Mapping)
            or row.get("study_split") != "training"
            or row.get("article_sha256") != case["article_sha256"]
            or row.get("render_check") != case["render_checks"]["olmo2"]
            or row.get("shape") != [32, expected["source_tokens"], 8192]
            or row.get("dtype") != "torch.float32"
            or row.get("source_model_identity") != validator.SOURCE_IDENTITY
            or not _stat_shape(row.get("stat_identity"))
            or row["file"]["path"] != row["stat_identity"]["path"]
            or row["file"]["bytes"] != row["stat_identity"]["bytes"]
            or row.get("prefix_ids_sha256")
            != row["render_check"]["prefix_ids"]["sha256"]
            or not _false_flags(row)
        ):
            raise ProbePhaseError("probe source and TRAIN metadata disagree")
        selected[case_id] = row
    validator.validate_source_physical_records(list(selected.values()), physical)
    for row in selected.values():
        check_source_stat(row)
    return selected


def load_historical(record: Mapping[str, Any], torch: Any) -> Any:
    """Read accepted tensor values on one stat-bracketed FD, never hash them."""
    descriptor = os.open(record["file"]["path"], os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        _source_stat(record, stream.fileno())
        payload = torch.load(stream, map_location="cpu", weights_only=True)
        _source_stat(record, stream.fileno())
    return payload


def load_source(
    record: Mapping[str, Any], torch: Any, validator: Any
) -> Mapping[str, Any]:
    payload = load_historical(record, torch)
    source = payload.get("source")
    expected_schema = (
        None
        if record.get("provenance") == "accepted_fit_reuse"
        else "olmo-granite-route-source-capture/v1"
    )
    if (
        record.get("provenance") not in {"accepted_fit_reuse", "new_source_capture"}
        or payload.get("schema") != expected_schema
        or payload.get("case_id") != record.get("case_id")
        or record.get("source_model_identity") != validator.SOURCE_IDENTITY
        or payload.get("source_geometry") != record.get("source_geometry")
        or payload.get("article_sha256") != record.get("article_sha256")
        or canonical(payload.get("prefix_ids")) != record.get("prefix_ids_sha256")
        or getattr(source, "ndim", None) != 3
        or list(source.shape) != record.get("shape")
        or str(source.dtype) != record.get("dtype")
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise ProbePhaseError("source capture payload changed")
    return payload


def _float(value: Any, *, label: str, positive: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise ProbePhaseError(
            f"{label} must be finite" + (" and positive" if positive else "")
        )
    return result


def check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise ProbePhaseError("inner timeout expired")


def clear_scratch(*values: Any) -> None:
    """Release graph-owning evidence before allocator cleanup, including failures."""

    for value in values:
        if isinstance(value, dict):
            value.clear()


def gradient_proof(
    adapter: Any, torch: Any, *, arm: str, pass_index: int
) -> dict[str, Any]:
    rows = []
    for name, parameter in adapter.named_parameters():
        gradient = parameter.grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise ProbePhaseError("adapter gradients are absent or nonfinite")
        norm = _float(
            torch.linalg.vector_norm(gradient.detach().float()).item(),
            label=f"{name} gradient",
        )
        raw = (
            parameter.grad.detach()
            .contiguous()
            .cpu()
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )
        rows.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "norm": norm,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "finite": True,
            }
        )
    by_name = {row["name"]: row for row in rows}
    if arm == TREATMENT:
        encoder = by_name.get("capacity_encoder")
        decoder = by_name.get("capacity_decoder")
        if encoder is None or decoder is None:
            raise ProbePhaseError("capacity gradients missing")
        if pass_index == 1 and (encoder["norm"] != 0.0 or decoder["norm"] <= 0.0):
            raise ProbePhaseError("first capacity gradient contract changed")
        if pass_index == 2 and (encoder["norm"] <= 0.0 or decoder["norm"] <= 0.0):
            raise ProbePhaseError("second capacity gradients must both be positive")
    return {"parameters": len(rows), "rows": rows, "all_finite": True}


def optimizer_state_proof(
    optimizer: Any, adapter: Any, torch: Any, *, expected_step: int
) -> dict[str, Any]:
    named = list(adapter.named_parameters())
    parameters = [value for _, value in named]
    if (
        len(optimizer.param_groups) != 1
        or optimizer.param_groups[0]["params"] != parameters
    ):
        raise ProbePhaseError("optimizer parameter order changed")
    if set(optimizer.state) != set(parameters):
        raise ProbePhaseError("AdamW moments are incomplete")
    rows = []
    for name, parameter in named:
        state = optimizer.state[parameter]
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ProbePhaseError("AdamW state fields changed")
        if float(state["step"].item()) != expected_step:
            raise ProbePhaseError("AdamW step changed")
        rows.append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "step": expected_step,
                "exp_avg_shape": list(state["exp_avg"].shape),
                "exp_avg_sq_shape": list(state["exp_avg_sq"].shape),
                "exp_avg_data_ptr": int(state["exp_avg"].data_ptr()),
                "exp_avg_sq_data_ptr": int(state["exp_avg_sq"].data_ptr()),
                "exp_avg_version": int(state["exp_avg"]._version),
                "exp_avg_sq_version": int(state["exp_avg_sq"]._version),
                "dtype": str(state["exp_avg"].dtype),
                "device": str(state["exp_avg"].device),
                "finite": bool(
                    torch.isfinite(state["exp_avg"]).all()
                    and torch.isfinite(state["exp_avg_sq"]).all()
                ),
            }
        )
    if any(not row["finite"] for row in rows):
        raise ProbePhaseError("AdamW moments are nonfinite")
    return {
        "expected_step": expected_step,
        "parameters": len(rows),
        "rows": rows,
        "group": dict(OPTIMIZER),
    }


def same_optimizer_state(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    return before == after


def _set_forward(runtime: Any, purpose: str, prefix_tokens: int) -> None:
    runtime.trace.clear()
    runtime._native_prefix_length = prefix_tokens
    runtime._forward_purpose = purpose


def _clear_forward(runtime: Any) -> None:
    runtime._native_prefix_length = 0
    runtime._forward_purpose = None


def forward_backward(
    runtime: Any,
    adapter: Any,
    source: Any,
    plan: Any,
    rendered: Mapping[str, Any],
    modules: Mapping[str, ModuleType],
    torch: Any,
    *,
    arm: str,
    pass_index: int,
) -> dict[str, Any]:
    scoring = modules["continuation_scoring"]
    architectures = modules["mesh_architectures"]
    capacity = modules["primary_capacity_adapter"]
    train_core = modules["train_core"]
    objective_switch = modules["objective_switch"]
    prefix = list(rendered["prefix_ids"])
    continuation = list(rendered["continuation_ids"])
    targets = list(rendered["target_ids"])
    if (
        not prefix
        or len(continuation) != 65
        or continuation[1:] != targets
        or len(targets) != 64
    ):
        raise ProbePhaseError("64-token continuation contract changed")
    if (
        getattr(source, "ndim", None) != 3
        or not source.is_floating_point()
        or source.requires_grad
        or not bool(torch.isfinite(source).all())
    ):
        raise ProbePhaseError("source must remain frozen and finite")
    parameters = list(adapter.parameters())
    model_parameters = list(runtime.model.parameters())
    if (
        not parameters
        or not adapter.training
        or any(not parameter.requires_grad for parameter in parameters)
    ):
        raise ProbePhaseError("adapter must remain trainable")
    if (
        not model_parameters
        or runtime.model.training
        or any(parameter.requires_grad for parameter in model_parameters)
        or any(
            not bool(torch.isfinite(parameter).all()) for parameter in model_parameters
        )
    ):
        raise ProbePhaseError("recipient must remain frozen")
    runtime.model.zero_grad(set_to_none=True)
    source_before_version = int(source._version)
    _set_forward(runtime, f"primary_capacity_{arm}_teacher", len(prefix))
    try:
        with torch.no_grad():
            teacher = runtime.model(
                input_ids=runtime.ids(prefix + continuation[:-1]),
                use_cache=True,
                logits_to_keep=64,
            )
    finally:
        _clear_forward(runtime)
    teacher_trace = list(runtime.trace)
    teacher_proof = scoring.validate_execution(
        teacher_trace,
        len(prefix),
        continuation,
        execution_kind="native_full",
        prefix_ids=prefix,
        model_id=runtime.alias,
        purpose=f"primary_capacity_{arm}_teacher",
    )
    teacher_logits = teacher.logits[:, -64:].detach().float()
    teacher_content_full = architectures.cache_to_content(
        teacher.past_key_values, runtime.model
    )
    teacher_content = teacher_content_full[:, : len(prefix), :].detach().float().clone()
    del teacher, teacher_content_full
    if (
        tuple(teacher_logits.shape[:2]) != (1, 64)
        or not bool(torch.isfinite(teacher_logits).all())
        or not bool(torch.isfinite(teacher_content).all())
        or teacher_content.requires_grad
    ):
        raise ProbePhaseError("native teacher logits or prefix content changed")
    predicted = capacity.map_primary_capacity_content(adapter, source, plan)
    if not predicted.requires_grad or not bool(torch.isfinite(predicted).all()):
        raise ProbePhaseError("adapter mapping is not graph-connected and finite")
    if tuple(predicted.shape) != tuple(teacher_content.shape):
        raise ProbePhaseError("mapped and native prefix cache geometry differs")
    mse = train_core._normalized_cache_mse(
        predicted, teacher_content, adapter.y_scale, torch
    )
    mapped_cache = architectures.content_to_cache(predicted, runtime.model)
    cache_tensors: list[Any] = []
    for pair in architectures.cache_pairs(mapped_cache):
        for tensor in pair:
            if id(tensor) not in {id(item) for item in cache_tensors}:
                cache_tensors.append(tensor)
    if not cache_tensors or any(
        not tensor.requires_grad or tensor.grad_fn is None for tensor in cache_tensors
    ):
        raise ProbePhaseError("mapped cache is not connected to adapter gradients")
    for tensor in cache_tensors:
        tensor.retain_grad()
    cache_versions = [int(tensor._version) for tensor in cache_tensors]
    _set_forward(runtime, f"primary_capacity_{arm}_mapped", 0)
    try:
        mapped = runtime.model(
            input_ids=runtime.ids(continuation[:-1]),
            past_key_values=mapped_cache,
            use_cache=False,
            logits_to_keep=64,
        )
    finally:
        _clear_forward(runtime)
    mapped_trace = list(runtime.trace)
    mapped_proof = scoring.validate_execution(
        mapped_trace,
        len(prefix),
        continuation,
        execution_kind="cached_suffix",
        model_id=runtime.alias,
        purpose=f"primary_capacity_{arm}_mapped",
    )
    if [int(tensor._version) for tensor in cache_tensors] != cache_versions:
        raise ProbePhaseError("recipient mutated the graph-connected input cache")
    logits = mapped.logits[:, -64:].float()
    labels = runtime.ids(targets)
    if (
        tuple(logits.shape) != tuple(teacher_logits.shape)
        or not logits.requires_grad
        or not bool(torch.isfinite(logits).all())
    ):
        raise ProbePhaseError("mapped logits are not finite and graph-connected")
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)
    )
    kl = (
        torch.nn.functional.kl_div(
            logits.log_softmax(-1), teacher_logits.softmax(-1), reduction="batchmean"
        )
        / 64
    )
    loss = objective_switch.combine("pure_kl", ce, kl, mse)
    if not loss.requires_grad or not bool(torch.isfinite(loss)):
        raise ProbePhaseError("pure-KL probe loss changed")
    loss.backward()
    cache_gradient_square = 0.0
    cache_gradient_tensors = 0
    for tensor in cache_tensors:
        gradient = tensor.grad
        if gradient is None or not bool(torch.isfinite(gradient).all()):
            raise ProbePhaseError("mapped cache did not receive finite gradients")
        cache_gradient_square += float(gradient.detach().float().square().sum().item())
        cache_gradient_tensors += 1
    cache_gradient_norm = math.sqrt(cache_gradient_square)
    if not math.isfinite(cache_gradient_norm) or cache_gradient_norm <= 0:
        raise ProbePhaseError("mapped cache gradient norm must be positive")
    if (
        source.grad is not None
        or int(source._version) != source_before_version
        or any(parameter.grad is not None for parameter in model_parameters)
    ):
        raise ProbePhaseError("frozen source or recipient changed during backward")
    gradients = gradient_proof(adapter, torch, arm=arm, pass_index=pass_index)
    return {
        "objective": objective_switch.specification("pure_kl"),
        "ce": _float(ce.detach().cpu().item(), label="CE"),
        "kl_native_to_mapped": _float(kl.detach().cpu().item(), label="KL"),
        "normalized_prefix_cache_mse": _float(
            mse.detach().cpu().item(), label="normalized MSE"
        ),
        "loss": _float(loss.detach().cpu().item(), label="loss"),
        "gradients": gradients,
        "input_cache_gradient_norm": cache_gradient_norm,
        "input_cache_gradient_tensors": cache_gradient_tensors,
        "teacher_trace": teacher_trace,
        "teacher_proof": teacher_proof,
        "mapped_trace": mapped_trace,
        "mapped_proof": mapped_proof,
        "scored_tokens": 64,
        "target_ids_sha256": canonical(targets),
        "source_frozen": True,
        "recipient_frozen": True,
        "_keepalive": {
            "teacher_content": teacher_content,
            "teacher_logits": teacher_logits,
            "predicted": predicted,
            "mapped_cache": mapped_cache,
            "cache_tensors": cache_tensors,
            "mapped_output": mapped,
            "mapped_logits": logits,
            "labels": labels,
            "ce": ce,
            "kl": kl,
            "mse": mse,
            "loss": loss,
        },
    }


def parameter_manifest(adapter: Any) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "requires_grad": bool(value.requires_grad),
            "version": int(value._version),
        }
        for name, value in adapter.named_parameters()
    ]


def _write(path: Path, value: Any) -> dict[str, Any]:
    raw = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return _binding(raw, path)


def owned_binding(path: Path) -> dict[str, Any]:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        chunks: list[bytes] = []
        while chunk := os.read(descriptor, 8 << 20):
            chunks.append(chunk)
        observed = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    raw = b"".join(chunks)
    if not stat.S_ISREG(observed.st_mode) or observed.st_size != len(raw):
        raise ProbePhaseError("owned metadata file changed")
    return _binding(raw, path)


def _append(path: Path, value: Any) -> None:
    raw = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()
    descriptor = os.open(
        path,
        os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
        0o644,
    )
    try:
        remaining = memoryview(raw)
        while remaining:
            written = os.write(descriptor, remaining)
            if written <= 0 or written > len(remaining):
                raise ProbePhaseError("resource journal write made no progress")
            remaining = remaining[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fresh_adapter(
    inputs: Mapping[str, Any],
    modules: Mapping[str, ModuleType],
    torch: Any,
    *,
    arm: str,
) -> tuple[Any, dict[str, Any]]:
    base = (
        modules["mesh_adapter"]
        .PositionAwareAdapter(**DIMENSIONS)
        .to(device="cpu", dtype=torch.float32)
    )
    predecessor = inputs["validated"]["predecessor"]
    initialized_path = Path(str(predecessor["initialized_checkpoint"]["path"]))
    before = modules["predecessor_phase"].stat_identity(initialized_path)
    if before != inputs["validated"]["initialized_stat"]:
        raise ProbePhaseError("accepted initialized checkpoint stat changed")
    checkpoint = load_historical(
        {
            "file": predecessor["initialized_checkpoint"],
            "stat_identity": inputs["validated"]["initialized_stat"],
        },
        torch,
    )
    if (
        checkpoint.get("label") != "initialized-primary-monotone"
        or checkpoint.get("step") != 0
        or checkpoint.get("mapping") != "primary_monotone"
        or checkpoint.get("mapping_values") != predecessor["primary_mapping"]
        or not isinstance(checkpoint.get("state_dict"), Mapping)
    ):
        raise ProbePhaseError("map-specific initialized checkpoint changed")
    modules["predecessor_phase"].load_adapter_initializer_on_cuda(
        base,
        checkpoint["state_dict"],
        inputs["validated"]["initialized_manifest"],
        torch,
        modules["roster_runtime"],
        modules["fit_probe"],
    )
    checkpoint = None
    if arm == CONTROL:
        return base, before
    if arm != TREATMENT:
        raise ProbePhaseError("unknown primary-capacity feasibility arm")
    treatment = modules["primary_capacity_adapter"].upgrade_primary_capacity_adapter(
        base
    )
    base = None
    return treatment, before


def _strict_cleanup(
    modules: Mapping[str, ModuleType], torch: Any, runtime: Any, path: Path
) -> Mapping[str, Any]:
    return modules["fit_probe"]._cleanup(
        torch, modules["roster_runtime"], runtime, path
    )


def execute(config_path: Path, claimed: str, output: Path) -> dict[str, Any]:
    _, raw = snapshot(
        {
            "path": str(config_path),
            "bytes": config_path.stat().st_size,
            "sha256": claimed,
        },
        label="config",
    )
    config = json.loads(raw)
    if output != OUTPUT_ROOT / "run-v1":
        raise ProbePhaseError("probe output path changed")
    modules = load_helpers(config)
    validated = validate_config(config, config_path, claimed, modules)
    output.mkdir(parents=False, exist_ok=False)
    _write(
        output / "RUN.json",
        {
            "schema": "olmo-granite-primary-capacity-feasibility-run/v1",
            "pid": os.getpid(),
            "started_unix": time.time(),
            "config_sha256": claimed,
        },
    )
    admission = modules["resource_guard"].resources(dict(config), admission=True)
    admission_binding = _write(
        output / "admission.json",
        {
            "schema": "olmo-granite-primary-capacity-feasibility-admission/v1",
            **admission,
        },
    )
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]
        or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8"
    ):
        raise ProbePhaseError("CUDA controls changed")
    import torch
    import transformers  # type: ignore[import-not-found]

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        config["cuda"]["allocator_limit_bytes"]
        / torch.cuda.get_device_properties(0).total_memory,
        0,
    )
    runtime_controls_binding = _write(
        output / "runtime-controls.json",
        {
            "schema": "olmo-granite-primary-capacity-feasibility-runtime-controls/v1",
            "seed": SEED,
            "probe_order": list(PROBES),
            "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
            **FLAGS,
        },
    )
    probes_dir = output / "probes"
    probes_dir.mkdir()
    resources_path = output / "resources.jsonl"
    receipts: list[dict[str, Any]] = []
    deadline = time.monotonic() + INNER_TIMEOUT
    for index, specification in enumerate(PROBES, 1):
        check_deadline(deadline)
        runtime = adapter = optimizer = source = plan = source_payload = None
        base = accepted = treatment = decoder = state = pre_clip = None
        first_keepalive = second_keepalive = None
        first = second = None
        probe_path = probes_dir / f"probe-{index:02d}.json"
        cleanup_path = probes_dir / f"probe-{index:02d}-cleanup.json"
        try:
            predecessor = validated["predecessor"]
            frozen_manifest = json.loads(
                snapshot(predecessor["manifest"], label="target manifest")[1]
            )
            runtime = modules["selected_layer_training"].build_bf16_runtime(
                frozen_manifest["models"]["granite"],
                torch=torch,
                transformers=transformers,
                rendering=modules["mesh_rendering"],
                roster=modules["roster_runtime"],
            )
            modules["roster_runtime"]._validate_execution_domain(torch, runtime.model)
            model_before = modules["fit_probe"]._manifest(
                torch, modules["roster_runtime"], runtime.model
            )
            _append(
                resources_path,
                {
                    "probe": index,
                    **modules["fit_probe"].resource_row(
                        config, modules["resource_guard"], torch, "target-model-loaded"
                    ),
                },
            )
            bundle = {"config": config, "validated": validated}
            adapter, endpoint_before = _fresh_adapter(
                bundle, modules, torch, arm=specification["arm"]
            )
            adapter.train().requires_grad_(True)
            initial_manifest = parameter_manifest(adapter)
            parameter_count = sum(
                int(parameter.numel()) for parameter in adapter.parameters()
            )
            expected_parameters = (
                BASE_PARAMETERS
                if specification["arm"] == CONTROL
                else TREATMENT_PARAMETERS
            )
            if parameter_count != expected_parameters or len(initial_manifest) != (
                9 if specification["arm"] == CONTROL else 11
            ):
                raise ProbePhaseError("reviewed trainable parameter inventory changed")
            if specification["arm"] == TREATMENT:
                decoder = adapter.capacity_decoder
                if int(torch.count_nonzero(decoder.detach()).item()) != 0:
                    raise ProbePhaseError(
                        "capacity decoder did not start at exact zero"
                    )
            optimizer = torch.optim.AdamW(
                adapter.parameters(),
                lr=1e-5,
                eps=1e-6,
                betas=(0.9, 0.999),
                weight_decay=0.01,
                foreach=False,
            )
            case_id = specification["case_id"]
            source_record = validated["source_rows"][case_id]
            source_payload = load_source(
                source_record, torch, modules["predecessor_phase"]
            )
            rendered = modules["fit_probe"]._render(
                runtime, validated["indexed"][case_id], modules["mesh_rendering"]
            )
            source = source_payload["source"].to("cuda:0")
            plan = modules["mesh_rendering"].alignment_plan(
                source_payload["source_geometry"], rendered["geometry"], device="cuda:0"
            )
            if specification["arm"] == TREATMENT:
                base = (
                    modules["mesh_adapter"]
                    .PositionAwareAdapter(**DIMENSIONS)
                    .to("cuda:0", dtype=torch.float32)
                )
                state = {
                    name: value
                    for name, value in adapter.state_dict().items()
                    if name not in {"capacity_encoder", "capacity_decoder"}
                }
                base.load_state_dict(state, strict=True)
                with torch.no_grad():
                    accepted = modules["mesh_adapter"].map_content(base, source, plan)
                    treatment = modules[
                        "primary_capacity_adapter"
                    ].map_primary_capacity_content(adapter, source, plan)
                if not torch.equal(
                    accepted.view(torch.uint8), treatment.view(torch.uint8)
                ):
                    raise ProbePhaseError(
                        "initial treatment output is not raw-bit equal"
                    )
                base = accepted = treatment = state = None
                decoder = None
            initial_output_raw_equal = specification["arm"] == TREATMENT
            optimizer.zero_grad(set_to_none=True)
            first = forward_backward(
                runtime,
                adapter,
                source,
                plan,
                rendered,
                modules,
                torch,
                arm=specification["arm"],
                pass_index=1,
            )
            first_keepalive = first.pop("_keepalive")
            check_deadline(deadline)
            if specification["arm"] == TREATMENT:
                control = receipts[-1]
                if (
                    control.get("case_id") != case_id
                    or control.get("arm") != CONTROL
                    or [
                        row
                        for row in first["gradients"]["rows"]
                        if not row["name"].startswith("capacity_")
                    ]
                    != control["first_pass"]["gradients"]["rows"]
                ):
                    raise ProbePhaseError(
                        "initial accepted-path gradients changed in treatment"
                    )
            _append(
                resources_path,
                {
                    "probe": index,
                    **modules["fit_probe"].resource_row(
                        config,
                        modules["resource_guard"],
                        torch,
                        "first-backward-complete",
                    ),
                },
            )
            pre_clip = torch.nn.utils.clip_grad_norm_(
                list(adapter.parameters()), 1.0, error_if_nonfinite=True
            )
            first["pre_clip_grad_norm"] = _float(
                pre_clip.detach().cpu().item(), label="pre-clip", positive=True
            )
            pre_clip = None
            optimizer.step()
            state_after = optimizer_state_proof(
                optimizer, adapter, torch, expected_step=1
            )
            if (
                specification["arm"] == TREATMENT
                and int(torch.count_nonzero(adapter.capacity_decoder.detach()).item())
                == 0
            ):
                raise ProbePhaseError(
                    "first AdamW step did not change capacity decoder"
                )
            _append(
                resources_path,
                {
                    "probe": index,
                    **modules["fit_probe"].resource_row(
                        config, modules["resource_guard"], torch, "first-step-complete"
                    ),
                },
            )
            first_keepalive = None
            optimizer.zero_grad(set_to_none=True)
            parameters_before_second = parameter_manifest(adapter)
            second = forward_backward(
                runtime,
                adapter,
                source,
                plan,
                rendered,
                modules,
                torch,
                arm=specification["arm"],
                pass_index=2,
            )
            second_keepalive = second.pop("_keepalive")
            check_deadline(deadline)
            state_after_second = optimizer_state_proof(
                optimizer, adapter, torch, expected_step=1
            )
            if not same_optimizer_state(state_after, state_after_second):
                raise ProbePhaseError("AdamW moments changed without a second step")
            if parameter_manifest(adapter) != parameters_before_second:
                raise ProbePhaseError(
                    "parameters changed without a second optimizer step"
                )
            _append(
                resources_path,
                {
                    "probe": index,
                    **modules["fit_probe"].resource_row(
                        config,
                        modules["resource_guard"],
                        torch,
                        "moments-resident-pass-complete",
                    ),
                },
            )
            second_keepalive = None
            if (
                modules["predecessor_phase"].stat_identity(
                    Path(str(source_record["file"]["path"]))
                )
                != source_record["stat_identity"]
            ):
                raise ProbePhaseError("accepted source changed during probe")
            endpoint_after = modules["predecessor_phase"].stat_identity(
                Path(str(validated["predecessor"]["initialized_checkpoint"]["path"]))
            )
            if endpoint_before != endpoint_after:
                raise ProbePhaseError("initialized checkpoint changed during probe")
            if (
                modules["fit_probe"]._manifest(
                    torch, modules["roster_runtime"], runtime.model
                )
                != model_before
            ):
                raise ProbePhaseError("recipient manifest changed")
            receipt = {
                "schema": "olmo-granite-primary-capacity-feasibility-probe/v1",
                "probe_index": index,
                **specification,
                "parameter_manifest_before": initial_manifest,
                "parameter_manifest_after": parameter_manifest(adapter),
                "trainable_parameters": parameter_count,
                "initial_output_raw_equal": initial_output_raw_equal,
                "initial_base_gradients_equal_control": specification["arm"]
                == TREATMENT,
                "first_pass": first,
                "second_pass": second,
                "optimizer_state_after_step": state_after,
                "optimizer_state_after_second_pass": state_after_second,
                "optimizer_steps": 1,
                "forward_backward_passes": 2,
                "endpoint_written": False,
                "source_frozen": True,
                "recipient_frozen": True,
                **FLAGS,
            }
            _write(probe_path, receipt)
            receipts.append(receipt)
        except BaseException as error:
            try:
                _write(
                    probes_dir / f"probe-{index:02d}-error.json",
                    {
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                        "traceback": traceback.format_exc(),
                        **FLAGS,
                    },
                )
            except BaseException:
                pass
            raise
        finally:
            optimizer = adapter = source = plan = source_payload = None
            base = accepted = treatment = decoder = state = pre_clip = None
            clear_scratch(first_keepalive, second_keepalive)
            first_keepalive = second_keepalive = None
            first = second = None
            gc.collect()
            if "torch" in locals() and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            if runtime is not None:
                cleanup = _strict_cleanup(modules, torch, runtime, cleanup_path)
                if cleanup.get("strict_zero") is not True:
                    raise ProbePhaseError("probe cleanup was not strict zero")
            runtime = None
    if len(receipts) != 4:
        raise ProbePhaseError("four probe receipts were not produced")
    result = {
        "schema": RESULT_SCHEMA,
        "config_sha256": claimed,
        "probe_order": list(PROBES),
        "probe_receipts": [
            owned_binding(probe)
            for probe in sorted(probes_dir.glob("probe-[0-9][0-9].json"))
        ],
        "cleanup_receipts": [
            owned_binding(probe)
            for probe in sorted(probes_dir.glob("probe-*-cleanup.json"))
        ],
        "resources": owned_binding(resources_path),
        "admission": admission_binding,
        "runtime_controls": runtime_controls_binding,
        "probes": 4,
        "forward_backward_passes": 8,
        "optimizer_steps": 4,
        "endpoints_written": 0,
        "tensor_values_written": 0,
        "strict_zero_cleanups": 4,
        **FLAGS,
    }
    result_binding = _write(output / "result.json", result)
    _write(
        output / "WORK-COMPLETE.json",
        {
            "schema": "olmo-granite-primary-capacity-feasibility-work-complete/v1",
            "pid": os.getpid(),
            "completed_unix": time.time(),
            "config_sha256": claimed,
            "result": result_binding,
            "flags": FLAGS,
        },
    )
    return result


def cpu_receipt(config_path: Path, claimed: str) -> dict[str, Any]:
    _, raw = snapshot(
        {
            "path": str(config_path),
            "bytes": config_path.stat().st_size,
            "sha256": claimed,
        },
        label="config",
    )
    config = json.loads(raw)
    modules = load_helpers(config)
    validate_config(config, config_path, claimed, modules)
    torch_module = sys.modules.get("torch")
    torch_imported = torch_module is not None
    cuda = getattr(torch_module, "cuda", None)
    is_initialized = getattr(cuda, "is_initialized", None)
    cuda_initialized = bool(is_initialized()) if callable(is_initialized) else False
    return {
        "schema": CPU_SCHEMA,
        "config_sha256": claimed,
        "cpu_validation_passed": True,
        "probe_cases_verified": 2,
        "probes_verified": 4,
        "probe_source_files_statted": 2,
        "probe_checkpoint_files_statted": 2,
        "predecessor_validation_passed": True,
        "tensor_values_loaded": 0,
        "gpu_started": False,
        "imported_helpers": sorted(modules),
        "torch_imported": torch_imported,
        "cuda_initialized": cuda_initialized,
        **FLAGS,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    if args.validate_only:
        print(json.dumps(cpu_receipt(args.config, args.config_sha256), sort_keys=True))
        return 0
    execute(args.config, args.config_sha256, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
