"""Bounded Qwen-to-Granite layer-correspondence diagnostic."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback
from types import ModuleType
from typing import Any

FLAGS = {
    name: False
    for name in (
        "quality_certified",
        "qualification_allowed",
        "route_qualified",
        "promotion_allowed",
        "winner_selected",
    )
}
SCHEMA = "qwen-granite-layer-diagnostic-config/v1"
EDGE = "qwen3_to_granite"
STAT_KEYS = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
CODE_KEYS = {
    "audit_driver.py",
    "launch_diagnostic.py",
    "validate_diagnostic.py",
    "collect_diagnostic.py",
    "layer_metrics.py",
    "mesh_architectures.py",
    "mesh_rendering.py",
    "roster_runtime.py",
    "transfer_runtime.py",
    "continuation_scoring.py",
    "selected_layer_training.py",
}
SOURCE_MANIFEST_SHA256 = (
    "52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553"
)
TARGET_MANIFEST_SHA256 = (
    "696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a"
)
GPU_UUID = "GPU-6921986c-762e-7cca-b03f-abc354e13109"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _identity(value: os.stat_result) -> dict[str, int]:
    return {key: int(getattr(value, key)) for key in STAT_KEYS}


def snapshot(record: dict[str, Any]) -> tuple[bytes, dict[str, int]]:
    if set(record) != {"path", "bytes", "sha256"}:
        raise ValueError("file binding fields changed")
    path = Path(record["path"])
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("bound path is not a regular file")
        raw = bytearray()
        while True:
            block = os.read(fd, 8 << 20)
            if not block:
                break
            raw.extend(block)
        after = os.fstat(fd)
        linked = os.lstat(path)
        identity = _identity(before)
        if (
            _identity(after) != identity
            or _identity(linked) != identity
            or len(raw) != record["bytes"]
            or hashlib.sha256(raw).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"bound file changed during snapshot: {path}")
        return bytes(raw), identity
    finally:
        os.close(fd)


def check(record: dict[str, Any]) -> Path:
    snapshot(record)
    return Path(record["path"])


def compile_module(name: str, record: dict[str, Any]) -> ModuleType:
    raw, _ = snapshot(record)
    module = ModuleType(name)
    module.__file__ = record["path"]
    sys.modules[name] = module
    try:
        exec(compile(raw, record["path"], "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_execution_modules(protocol: dict[str, Any]) -> dict[str, ModuleType]:
    """Compile every executed study module from its already bound bytes."""
    selected = protocol["code"]["selected_layer_training.py"]
    precision = protocol["precision_helper"]
    if any(selected.get(key) != precision.get(key) for key in ("bytes", "sha256")):
        raise ValueError("precision helper differs from reviewed code inventory")
    modules: dict[str, ModuleType] = {}
    for filename in (
        "mesh_architectures.py",
        "mesh_rendering.py",
        "roster_runtime.py",
        "transfer_runtime.py",
        "continuation_scoring.py",
        "layer_metrics.py",
    ):
        name = filename.removesuffix(".py")
        modules[name] = compile_module(name, protocol["code"][filename])
    modules["precision_helper"] = compile_module("precision_helper", precision)
    return modules


def write(path: Path, data: Any) -> None:
    with path.open("x") as stream:
        json.dump(jsonable(data), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def event(output: Path, stage: str, **fields: Any) -> None:
    row = {"unix": time.time(), "stage": stage, **fields}
    with (output / "progress.jsonl").open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(row), flush=True)


def jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return jsonable(asdict(value))
    if hasattr(value, "detach"):
        return getattr(value, "detach")().cpu().tolist()
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def validate_splits(cases: list[dict[str, Any]]) -> None:
    if len(cases) != 128 or len({c["case_id"] for c in cases}) != 128:
        raise ValueError("expected 128 unique audit cases")
    if len({c["article_sha256"] for c in cases}) != 128:
        raise ValueError("article leakage across audit splits")
    if {
        s: sum(c["audit_split"] == s for c in cases)
        for s in ("fit", "selection", "validation")
    } != {"fit": 32, "selection": 32, "validation": 64}:
        raise ValueError("nested audit split changed")
    for c in cases:
        if len(c["cka_positions"]) != 128 or len(set(c["cka_positions"])) != 128:
            raise ValueError("CKA position inventory changed")
        if len(c["probe_positions"]) != 8 or len(set(c["probe_positions"])) != 8:
            raise ValueError("probe position inventory changed")
        if (
            c["raw_case"].get("study_split") != "training"
            or c["raw_case"].get("split") != "train"
        ):
            raise ValueError("audit attempted to consume route DEV")


def _validate_current_stats(
    protocol: dict[str, Any], cases: list[dict[str, Any]]
) -> None:
    raw, _ = snapshot(protocol["source_current_stats"])
    receipt = json.loads(raw)
    rows = receipt.get("path_stat_identities")
    counts = receipt.get("counts", {})
    if (
        receipt.get("schema") != "qwen-granite-layer-current-source-stat-inventory/v1"
        or not isinstance(rows, list)
        or len(rows) != 128
        or counts.get("records") != 128
        or counts.get("unique_current_inodes") != 128
        or receipt.get("historical_content_reverified") is not False
        or receipt.get("current_sha256_verified") is not False
    ):
        raise ValueError("current source-stat receipt changed")
    for index, (case, row) in enumerate(zip(cases, rows)):
        expected = case.get("source_current_stat")
        if (
            row != expected
            or row.get("order_index") != index
            or row.get("case_id") != case["case_id"]
            or row.get("article_sha256") != case["article_sha256"]
            or row.get("audit_split") != case["audit_split"]
            or row.get("path") != case["capture"]["file"]["path"]
            or row.get("historical_sha256_lineage") != case["capture"]["file"]["sha256"]
            or row.get("current_sha256_verified") is not False
            or row.get("historical_content_reverified") is not False
            or set(row.get("stat", {})) != set(STAT_KEYS)
        ):
            raise ValueError("case/current-source-stat crosslink changed")


def verify_bundle(protocol: dict[str, Any]) -> dict[str, Any]:
    cuda = protocol.get("cuda", {})
    if (
        protocol.get("schema") != SCHEMA
        or protocol.get("edge") != EDGE
        or not str(protocol.get("output", "")).endswith(
            "/qwen-granite-layer-correspondence-v1/attempt-v1/run-v1"
        )
        or protocol.get("outer_timeout_seconds") != 900
        or protocol.get("inner_timeout_seconds") != 780
        or protocol.get("runtime_timeout_seconds") != 780
        or protocol.get("gpu_uuid") != GPU_UUID
        or protocol.get("minimum_free_bytes") != 50 << 30
        or protocol.get("allocator_limit_bytes") != 44 << 30
        or protocol.get("process_ceiling_bytes") != 43 << 30
        or protocol.get("minimum_host_available_bytes") != 64 << 30
        or protocol.get("process_rss_ceiling_bytes") != 64 << 30
        or protocol.get("disk_reserve_bytes") != 30 << 30
        or cuda != {"external_owner_baseline": []}
        or any(protocol.get(key) is not False for key in FLAGS)
    ):
        raise ValueError("audit protocol contract changed")
    lock = protocol.get("lock", {})
    if (
        set(lock) != {"path", "device", "inode"}
        or lock.get("path")
        != "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock"
        or not isinstance(lock.get("device"), int)
        or not isinstance(lock.get("inode"), int)
    ):
        raise ValueError("persistent lock contract changed")
    if set(protocol.get("code", {})) != CODE_KEYS:
        raise ValueError("audit code inventory changed")
    for record in protocol["code"].values():
        snapshot(record)
    snapshot(protocol["precision_helper"])
    if any(
        protocol["code"]["selected_layer_training.py"].get(key)
        != protocol["precision_helper"].get(key)
        for key in ("bytes", "sha256")
    ):
        raise ValueError("precision helper differs from reviewed code inventory")
    acceptance = json.loads(snapshot(protocol["availability_acceptance"])[0])
    if (
        acceptance.get("schema")
        != "qwen-granite-layer-source-availability-independent-acceptance/v1"
        or acceptance.get("verdict") != "ACCEPT_VALID_CURRENT_SOURCE_STAT_AVAILABILITY"
        or acceptance.get("records") != 128
        or acceptance.get("historical_content_reverified") is not False
        or acceptance.get("current_sha256_verified") is not False
        or any(acceptance.get(key) is not False for key in FLAGS)
        or any(
            acceptance.get("bindings", {})
            .get("source-availability-v1.json", {})
            .get(key)
            != protocol["source_current_stats"].get(key)
            for key in ("bytes", "sha256")
        )
    ):
        raise ValueError("source availability acceptance changed")
    payload = json.loads(snapshot(protocol["data"])[0])
    if (
        payload.get("schema") != "qwen-granite-layer-correspondence-cases/v1"
        or set(payload.get("edges", {})) != {EDGE}
        or any(payload.get(key) is not False for key in FLAGS)
        or any(
            payload.get("bindings", {}).get("source_availability", {}).get(key)
            != protocol["source_current_stats"].get(key)
            for key in ("bytes", "sha256")
        )
    ):
        raise ValueError("audit edge inventory changed")
    edge = payload["edges"][EDGE]
    validate_splits(edge["cases"])
    if (
        edge.get("source_alias") != "qwen3"
        or edge.get("target_alias") != "granite"
        or edge.get("source_layers") != 36
        or edge.get("target_layers") != 40
        or edge.get("dimensions")
        != {
            "source_layers": 36,
            "source_width": 2048,
            "target_layers": 40,
            "target_width": 2048,
        }
        or edge.get("fixed_source_layer_map") != [round(i * 35 / 39) for i in range(40)]
        or edge.get("source_model_spec", {})
        .get("artifact_manifest", {})
        .get("manifest_sha256")
        != SOURCE_MANIFEST_SHA256
        or edge.get("target_model_spec", {})
        .get("artifact_manifest", {})
        .get("manifest_sha256")
        != TARGET_MANIFEST_SHA256
    ):
        raise ValueError("Qwen-to-Granite layer geometry changed")
    _validate_current_stats(protocol, edge["cases"])
    for case in edge["cases"]:
        trace = case["capture"]["source_only_trace"]
        if (
            len(trace) != 1
            or trace[0]["model_id"] != edge["source_alias"]
            or trace[0]["model_artifacts_sha256"]
            != edge["source_model_spec"]["artifact_manifest"]["manifest_sha256"]
        ):
            raise ValueError("source capture model provenance drift")
    raw, _ = snapshot(protocol["code"]["audit_driver.py"])
    with Path(__file__).open("rb") as active:
        active_raw = active.read()
    if (
        hashlib.sha256(raw).hexdigest() != protocol["code"]["audit_driver.py"]["sha256"]
        or hashlib.sha256(active_raw).hexdigest()
        != protocol["code"]["audit_driver.py"]["sha256"]
    ):
        raise ValueError("active audit code differs")
    return edge


def _host_memory() -> dict[str, int]:
    def read(path: str, key: str) -> int:
        for line in Path(path).read_text().splitlines():
            fields = line.split()
            if (
                fields
                and fields[0] == key + ":"
                and len(fields) == 3
                and fields[2] == "kB"
            ):
                return int(fields[1]) << 10
        raise ValueError("host memory evidence unavailable")

    return {
        "available_bytes": read("/proc/meminfo", "MemAvailable"),
        "process_rss_bytes": read("/proc/self/status", "VmRSS"),
    }


def resources(
    protocol: dict[str, Any], output: Path, *, admission: bool = False
) -> dict[str, Any]:
    import csv

    host = _host_memory()
    if host["available_bytes"] < protocol["minimum_host_available_bytes"]:
        raise RuntimeError("host available-memory floor failed")
    if host["process_rss_bytes"] > protocol["process_rss_ceiling_bytes"]:
        raise RuntimeError("host process RSS ceiling exceeded")
    gpu = None
    lines = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,memory.free,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for row in csv.reader(lines.splitlines(), skipinitialspace=True):
        if row and row[0] == protocol["gpu_uuid"]:
            gpu = {
                "uuid": row[0],
                "free_bytes": int(row[1]) << 20,
                "total_bytes": int(row[2]) << 20,
            }
    if gpu is None or (
        admission and gpu["free_bytes"] < protocol["minimum_free_bytes"]
    ):
        raise RuntimeError("GPU admission gate failed")
    apps = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    processes, own = [], 0
    for row in csv.reader(apps.splitlines(), skipinitialspace=True):
        if not row or row[0] != protocol["gpu_uuid"]:
            continue
        pid, used = int(row[1]), int(row[2]) << 20
        if pid != os.getpid():
            raise RuntimeError("unexpected external GPU owner")
        own += used
        processes.append({"pid": pid, "used_bytes": used})
    if own > protocol["process_ceiling_bytes"]:
        raise RuntimeError("audit exceeded own GPU ceiling")
    torch = sys.modules.get("torch")
    allocator = {
        "allocated_bytes": 0,
        "reserved_bytes": 0,
        "max_allocated_bytes": 0,
        "max_reserved_bytes": 0,
    }
    if torch is not None and torch.cuda.is_initialized():
        allocator = {
            "allocated_bytes": int(torch.cuda.memory_allocated()),
            "reserved_bytes": int(torch.cuda.memory_reserved()),
            "max_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "max_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        }
    if (
        allocator["allocated_bytes"] > allocator["reserved_bytes"]
        or allocator["max_allocated_bytes"] > allocator["max_reserved_bytes"]
        or allocator["reserved_bytes"] > protocol["allocator_limit_bytes"]
        or allocator["max_reserved_bytes"] > protocol["allocator_limit_bytes"]
    ):
        raise RuntimeError("CUDA allocator limit exceeded")
    disk = shutil.disk_usage(output).free
    if disk < protocol["disk_reserve_bytes"]:
        raise RuntimeError("disk reserve exhausted")
    return {
        "gpu": gpu,
        "host_memory": host,
        "processes": processes,
        "allocator": allocator,
        "own_bytes": own,
        "free_disk_bytes": disk,
        "unix": time.time(),
    }


def acquire(protocol: dict[str, Any]) -> Any:
    value = os.environ.get("LAYER_AUDIT_LOCK_FD")
    if value is None or not value.isdecimal():
        raise RuntimeError("missing inherited layer-audit lock descriptor")
    inherited = int(value)
    configured = protocol["lock"]
    try:
        descriptor = os.fstat(inherited)
        linked = os.lstat(configured["path"])
        fcntl.flock(inherited, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (
            not stat.S_ISREG(descriptor.st_mode)
            or not stat.S_ISREG(linked.st_mode)
            or (descriptor.st_dev, descriptor.st_ino) != (linked.st_dev, linked.st_ino)
            or (descriptor.st_dev, descriptor.st_ino)
            != (configured["device"], configured["inode"])
        ):
            raise RuntimeError("inherited lock identity changed")
        owned = os.fdopen(os.dup(inherited), "rb", closefd=True)
        duplicate = os.fstat(owned.fileno())
        if (duplicate.st_dev, duplicate.st_ino) != (
            descriptor.st_dev,
            descriptor.st_ino,
        ):
            owned.close()
            raise RuntimeError("duplicated lock identity changed")
        return owned
    except OSError as exc:
        raise RuntimeError("invalid inherited layer-audit lock descriptor") from exc


def _load_source(
    case: dict[str, Any], torch: Any
) -> tuple[dict[str, Any], dict[str, int]]:
    binding = case["capture"]["file"]
    current = case["source_current_stat"]["stat"]
    path = Path(binding["path"])
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if (
            not stat.S_ISREG(before.st_mode)
            or _identity(before) != current
            or before.st_size != binding["bytes"]
        ):
            raise ValueError("source current stat changed before load")
        with os.fdopen(os.dup(fd), "rb", closefd=True) as stream:
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        after = os.fstat(fd)
        linked = os.lstat(path)
        if _identity(after) != current or _identity(linked) != current:
            raise ValueError("source current stat changed during load")
        return saved, current
    finally:
        os.close(fd)


def capture_case(
    runtime: Any, case: dict[str, Any], torch: Any
) -> tuple[Any, Any, dict[str, Any]]:
    import mesh_architectures as architectures  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import transfer_runtime as transfer  # pyright: ignore[reportMissingImports]
    import continuation_scoring as scoring  # pyright: ignore[reportMissingImports]

    source_saved, source_stat = _load_source(case, torch)
    if (
        source_saved["case_id"] != case["case_id"]
        or source_saved["article_sha256"] != case["article_sha256"]
        or source_saved["prefix_ids"] != case["source_render"]["prefix_ids"]
        or source_saved["source_geometry"] != case["source_render"]["geometry"]
    ):
        raise ValueError("source capture identity/geometry drift")
    source_trace = case["capture"]["source_only_trace"]
    expected_source = case["capture"]["prefill_proof"]
    source_proof = scoring.validate_prefill(
        source_trace,
        case["source_render"]["prefix_ids"],
        purpose="source-prefix-capture",
    )
    if source_proof != expected_source:
        raise ValueError("source prefill proof drift")
    rendered = rendering.render_natural(runtime.tokenizer, case["raw_case"])
    for field in ("prefix_ids", "geometry", "prefix_sha256", "continuation_ids"):
        if rendered[field] != case["target_render"][field]:
            raise ValueError(f"target render drift: {field}")
    cache = transfer.prefix_cache(runtime, rendered, "layer-audit-native-reference")
    proof = scoring.validate_prefill(
        runtime.trace,
        rendered["prefix_ids"],
        model_id=runtime.alias,
        purpose="layer-audit-native-reference",
    )
    target = architectures.cache_to_content(cache, runtime.model)
    positions = sorted(set(case["cka_positions"] + case["probe_positions"]))
    plan = rendering.alignment_plan(
        source_saved["source_geometry"], rendered["geometry"]
    )
    weights = plan.to_dense()[positions].to(runtime.device)
    source = source_saved["source"]
    if (
        list(source.shape) != case["capture"]["shape"]
        or str(source.dtype) != "torch.float32"
        or not bool(torch.isfinite(source).all())
    ):
        raise ValueError("source capture tensor contract changed")
    source = source.to(device=runtime.device, dtype=torch.float32)
    aligned = torch.matmul(weights.unsqueeze(0), source)
    chosen = target[:, positions]
    if (
        list(aligned.shape) != [36, len(positions), 2048]
        or list(chosen.shape) != [40, len(positions), 2048]
        or not bool(torch.isfinite(aligned).all())
        or not bool(torch.isfinite(chosen).all())
    ):
        raise ValueError("aligned source/target geometry or finiteness changed")
    meta = {
        "case_id": case["case_id"],
        "article_sha256": case["article_sha256"],
        "audit_split": case["audit_split"],
        "positions": positions,
        "source_file": binding_without_hash(case["capture"]["file"]),
        "source_current_stat": source_stat,
        "current_sha256_verified": False,
        "historical_content_reverified": False,
        "native_prefill_proof": proof,
        "source_shape": list(source.shape),
        "target_shape": list(target.shape),
        "alignment_sha256": hashlib.sha256(weights.cpu().numpy().tobytes()).hexdigest(),
    }
    return aligned, chosen, meta


def binding_without_hash(binding: dict[str, Any]) -> dict[str, Any]:
    return {
        "path": binding["path"],
        "bytes": binding["bytes"],
        "historical_sha256_lineage": binding["sha256"],
    }


# The following numerical functions are byte-for-byte ports of the approved v2 policy.


def cka_scores(
    source: Any,
    target: Any,
    positions: list[int],
    case: dict[str, Any],
    torch: Any,
    metrics: Any,
) -> dict[str, Any]:
    rows = [positions.index(p) for p in case["cka_positions"]]
    x, y = source[:, rows], target[:, rows]
    sk, sv = x.chunk(2, dim=-1)
    tk, tv = y.chunk(2, dim=-1)

    # Independently standardize K and V block RMS for the descriptive joint score.
    def blocks(k: Any, v: Any) -> Any:
        return torch.cat(
            [
                a / a.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
                for a in (k, v)
            ],
            dim=-1,
        )

    bx, by = blocks(sk, sv), blocks(tk, tv)
    anchored = torch.cat((bx, bx[:1].expand_as(bx)), dim=-1)
    gen = torch.Generator(device="cpu").manual_seed(2026100117)
    perm = torch.randperm(len(rows), generator=gen).to(source.device)
    diagnostics = {
        name: metrics.masked_centered_linear_cka(xs, ys, torch)
        for name, xs, ys in (
            ("k", sk, tk),
            ("v", sv, tv),
            ("candidate_joint", bx, by),
            ("anchored_joint", anchored, by),
        )
    }
    raw = {name: item["scores"] for name, item in diagnostics.items()}
    for name, xs, ys in (
        ("k", sk, tk),
        ("v", sv, tv),
        ("anchored_joint", anchored, by),
    ):
        null = metrics.masked_centered_linear_cka(xs[:, perm], ys, torch)
        diagnostics[name + "_null"] = null
        raw[name + "_null"] = null["scores"]
        raw[name + "_null_subtracted"] = [
            [None if a is None or b is None else a - b for a, b in zip(left, right)]
            for left, right in zip(raw[name], null["scores"])
        ]
    return {"matrices": raw, "diagnostics": diagnostics}


def defined_matrix(matrix: list[list[Any]], mask: list[bool], torch: Any) -> Any:
    """Neutralize only FIT-declared constant channels for map selection."""
    rows = []
    for row in matrix:
        if len(row) != len(mask):
            raise ValueError("masked matrix geometry changed")
        values = []
        for value, defined in zip(row, mask):
            if defined:
                if value is None or not math.isfinite(value):
                    raise ValueError("informative channel statistic is undefined")
                values.append(value)
            else:
                if value is not None:
                    raise ValueError("constant channel statistic must remain undefined")
                values.append(0.0)
        rows.append(values)
    return torch.tensor(rows, dtype=torch.float64)


def compare_masked_documents(
    rows: list[Any],
    mapping: Any,
    baseline: Any,
    mask: list[bool],
    torch: Any,
    metrics: Any,
    statistic: str = "r2",
) -> dict[str, Any]:
    matrices = [defined_matrix(row, mask, torch).tolist() for row in rows]
    layers = [i for i, defined in enumerate(mask) if defined]
    selected_per_layer = [
        sum(row[mapping.source_by_target[t]][t] for row in matrices) / len(rows)
        if mask[t]
        else None
        for t in range(len(mask))
    ]
    depth_per_layer = [
        sum(row[baseline.source_by_target[t]][t] for row in matrices) / len(rows)
        if mask[t]
        else None
        for t in range(len(mask))
    ]
    selected = (
        [
            sum(row[mapping.source_by_target[t]][t] for t in layers) / len(layers)
            for row in matrices
        ]
        if layers
        else []
    )
    depth = (
        [
            sum(row[baseline.source_by_target[t]][t] for t in layers) / len(layers)
            for row in matrices
        ]
        if layers
        else []
    )
    deltas = [a - b for a, b in zip(selected, depth)]
    return {
        "informative_target_layers": layers,
        "undefined_target_layers": [i for i, defined in enumerate(mask) if not defined],
        f"mapped_mean_{statistic}": sum(selected) / len(selected) if selected else None,
        f"depth_mean_{statistic}": sum(depth) / len(depth) if depth else None,
        "delta": sum(deltas) / len(deltas) if deltas else None,
        "layers_improved": sum(
            a is not None and b is not None and a > b
            for a, b in zip(selected_per_layer, depth_per_layer)
        ),
        f"mapped_per_layer_{statistic}": selected_per_layer,
        f"depth_per_layer_{statistic}": depth_per_layer,
        "paired_document_deltas": deltas,
        "paired_document_bootstrap": metrics.paired_bootstrap_ci(
            deltas, seed=2026100117
        )
        if deltas
        else None,
    }


def descriptive_matrix_mean(rows: list[Any]) -> dict[str, Any]:
    """Keep undefined cells explicit; never average only the convenient documents."""
    counts, means = [], []
    for source in range(len(rows[0])):
        row_counts, row_means = [], []
        for target in range(len(rows[0][source])):
            values = [row[source][target] for row in rows]
            defined = [value for value in values if value is not None]
            if any(not math.isfinite(value) for value in defined):
                raise ValueError("nonfinite descriptive matrix")
            row_counts.append(len(defined))
            row_means.append(
                sum(defined) / len(values) if len(defined) == len(values) else None
            )
        counts.append(row_counts)
        means.append(row_means)
    return {"scores": means, "defined_document_counts": counts, "documents": len(rows)}


def concatenate(
    samples: dict[str, tuple[Any, Any]],
    cases: list[dict[str, Any]],
    splits: set[str],
    torch: Any,
) -> tuple[Any, Any]:
    allowed = [c for c in cases if c["audit_split"] in splits]
    if not allowed or not splits <= {"fit", "selection", "validation"}:
        raise ValueError("unknown or empty audit split")
    return tuple(
        torch.cat([samples[c["case_id"]][i] for c in allowed], dim=1).cuda()
        for i in (0, 1)
    )  # type: ignore[return-value]


def _audit_numerics(
    protocol: dict[str, Any], edge: dict[str, Any], output: Path, state: dict[str, Any]
) -> None:
    import torch
    import transformers
    import layer_metrics as metrics  # pyright: ignore[reportMissingImports]
    import mesh_rendering as rendering  # pyright: ignore[reportMissingImports]
    import roster_runtime as roster  # pyright: ignore[reportMissingImports]

    precision = sys.modules["precision_helper"]
    torch.set_num_threads(8)
    torch.manual_seed(2026100117)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(
        protocol["allocator_limit_bytes"] / total
    )
    cases = edge["cases"]
    runtime = None
    samples: dict[str, tuple[Any, Any]] = {}
    cka: dict[str, dict[str, Any]] = {}
    mappings: dict[str, Any] = {}
    channel_policy: dict[str, Any] = {}
    before: dict[str, Any] = {}
    try:
        event(output, "loading_native_recipient")
        runtime = precision.build_bf16_runtime(
            edge["target_model_spec"],
            torch=torch,
            transformers=transformers,
            rendering=rendering,
            roster=roster,
            device="cuda:0",
        )
        before = roster.parameter_manifest(torch, runtime.model)
        write(output / "model-before.json", before)
        if before.get("finite") is not True:
            raise ValueError("recipient parameters are not finite")
        write(
            output / "precision-load.json",
            {
                "load_precision_evidence": runtime.load_precision_evidence,
                "checkpoint_load_dtype": "torch.bfloat16",
                "execution_dtype": "torch.float32",
                **FLAGS,
            },
        )
        for phase, splits in (
            ("discovery", {"fit", "selection"}),
            ("validation", {"validation"}),
        ):
            selected = [c for c in cases if c["audit_split"] in splits]
            for index, case in enumerate(selected):
                with torch.inference_mode():
                    source, target, meta = capture_case(runtime, case, torch)
                    probe = [
                        meta["positions"].index(p) for p in case["probe_positions"]
                    ]
                    # Only eight positions per model remain in CPU memory. No tensor is persisted.
                    samples[case["case_id"]] = (
                        source[:, probe].detach().cpu(),
                        target[:, probe].detach().cpu(),
                    )
                    scores = cka_scores(
                        source, target, meta["positions"], case, torch, metrics
                    )
                cka[case["case_id"]] = scores
                write(
                    output / (case["case_id"] + ".json"),
                    {
                        **meta,
                        "cka": scores,
                        "in_memory_probe_positions": 8,
                        "durable_tensor_files": 0,
                        **FLAGS,
                    },
                )
                del source, target
                gc.collect()
                torch.cuda.empty_cache()
                event(
                    output,
                    "native_cache_capture",
                    phase=phase,
                    completed=index + 1,
                    total=len(selected),
                    resources=resources(protocol, output),
                )
            if phase == "discovery":
                xf, yf = concatenate(samples, cases, {"fit"}, torch)
                xs, ys = concatenate(samples, cases, {"selection"}, torch)
                event(
                    output,
                    "inner_layer_probe",
                    candidate_pairs=edge["source_layers"] * edge["target_layers"],
                )
                fitted = metrics.fit_centered_kernel_ridge_with_mask(xf, yf, torch)
                inner = metrics.evaluate_centered_kernel_ridge_with_mask(
                    fitted, xs, ys, torch, samples_per_document=8
                )
                write(output / "inner-probe.json", {"probe": inner, **FLAGS})
                if inner["unsupported_outer_variation"]:
                    raise ValueError(
                        "FIT-constant channel changed during inner selection"
                    )
                channel_policy = {
                    name: inner[name]
                    for name in ("fit_channel_defined", "fit_constant_expected_values")
                }
                selection = metrics.equal_weight_masked_selection_score(inner)
                score = torch.tensor(selection["scores"], dtype=torch.float64)
                mappings = {
                    name: metrics.freeze_mapping(
                        score.unsqueeze(0), torch, monotone=monotone
                    )
                    for name, monotone in (
                        ("primary_monotone", True),
                        ("independent", False),
                    )
                }
                mappings = {
                    name: metrics.FrozenLayerMapping(
                        m.source_by_target,
                        m.strategy,
                        m.source_layers,
                        m.target_layers,
                        32,
                    )
                    for name, m in mappings.items()
                }
                cka_selection = torch.stack(
                    [
                        (
                            defined_matrix(
                                cka[c["case_id"]]["matrices"]["k"],
                                channel_policy["fit_channel_defined"]["k"],
                                torch,
                            )
                            + defined_matrix(
                                cka[c["case_id"]]["matrices"]["v"],
                                channel_policy["fit_channel_defined"]["v"],
                                torch,
                            )
                        )
                        / 2
                        for c in cases
                        if c["audit_split"] == "selection"
                    ]
                )
                for name, monotone in (
                    ("descriptive_cka_monotone", True),
                    ("descriptive_cka_independent", False),
                ):
                    mappings[name] = metrics.freeze_mapping(
                        cka_selection, torch, monotone=monotone
                    )
                frozen = {
                    "unix": time.time(),
                    "mappings": {n: asdict(m) for n, m in mappings.items()},
                    "depth_baseline": edge["fixed_source_layer_map"],
                    "selection_case_ids": [
                        c["case_id"] for c in cases if c["audit_split"] == "selection"
                    ],
                    "validation_not_read": True,
                    "inner_probe": inner,
                    "channel_policy": channel_policy,
                    "selection_score_policy": selection,
                    **FLAGS,
                }
                write(output / "FROZEN-MAPPINGS.json", frozen)
                del xf, yf, xs, ys, inner, score, fitted, selection, cka_selection
                gc.collect()
                torch.cuda.empty_cache()
        after = roster.parameter_manifest(torch, runtime.model)
        write(output / "model-after.json", after)
        if after.get("finite") is not True or before != after:
            raise ValueError("frozen recipient changed")
        cleanup = roster._final_cleanup(torch, runtime)
        runtime = None
        if not cleanup["strict_zero"]:
            raise RuntimeError("recipient release was not strict-zero")
        write(output / "recipient-release.json", cleanup)
        event(output, "outer_layer_probe_refit")
        xf, yf = concatenate(samples, cases, {"fit", "selection"}, torch)
        xv, yv = concatenate(samples, cases, {"validation"}, torch)
        fitted = metrics.fit_centered_kernel_ridge_with_mask(xf, yf, torch)
        outer = metrics.evaluate_centered_kernel_ridge_with_mask(
            fitted, xv, yv, torch, samples_per_document=8
        )
        write(output / "outer-probe.json", {"probe": outer, **FLAGS})
        if outer["unsupported_outer_variation"] or any(
            outer[name] != value for name, value in channel_policy.items()
        ):
            raise ValueError(
                "FIT-frozen channel policy changed during refit or outer validation"
            )
        baseline = metrics.FrozenLayerMapping(
            tuple(edge["fixed_source_layer_map"]),
            "normalized_depth",
            edge["source_layers"],
            edge["target_layers"],
            0,
        )
        result: dict[str, Any] = {
            "schema": "qwen-granite-layer-correspondence-result/v1",
            "edge": protocol["edge"],
            "frozen_mappings_sha256": digest(output / "FROZEN-MAPPINGS.json"),
            "outer_probe": jsonable(outer),
            "primary": "primary_monotone",
            "baseline": asdict(baseline),
            "comparisons": {},
            "historical_source_files_opened": 128,
            "historical_source_files_rehashed": 0,
            "durable_tensor_files": 0,
            "native_recipient_tensor_files": 0,
            "interpretation": "Previously exposed TRAIN articles; probe-internal validation only. "
            "No recipient continuation or answer-quality conclusion; no globally optimal map claim.",
            **FLAGS,
        }
        result["channel_policy"] = channel_policy
        result["execution_domain"] = "BF16 checkpoint load then FP32 eager execution"
        result["load_precision_evidence"] = runtime_precision = json.loads(
            (output / "precision-load.json").read_text()
        )["load_precision_evidence"]
        if not runtime_precision:
            raise ValueError("missing precision evidence")
        result["validation_cka_mean_matrices"] = {
            kind: descriptive_matrix_mean(
                [
                    cka[c["case_id"]]["matrices"][kind]
                    for c in cases
                    if c["audit_split"] == "validation"
                ]
            )
            for kind in next(iter(cka.values()))["matrices"]
        }
        for name, mapping in mappings.items():
            comparison: dict[str, Any] = {"mapping": asdict(mapping)}
            for kind in ("k", "v"):
                mask = channel_policy["fit_channel_defined"][kind]
                comparison[kind] = compare_masked_documents(
                    outer["document_" + kind + "_r2"],
                    mapping,
                    baseline,
                    mask,
                    torch,
                    metrics,
                )
                layers = comparison[kind]["informative_target_layers"]
                comparison[kind]["anchor_mean_r2"] = (
                    sum(outer["anchor_" + kind + "_r2"][t] for t in layers)
                    / len(layers)
                    if layers
                    else None
                )
                comparison[kind]["mapped_minus_anchor_r2"] = (
                    comparison[kind]["mapped_mean_r2"]
                    - comparison[kind]["anchor_mean_r2"]
                    if layers
                    else None
                )
                for metric_name in ("squared_error", "max_absolute_error"):
                    values = outer[kind + "_" + metric_name]
                    comparison[kind]["mapped_" + metric_name + "_by_layer"] = [
                        values[mapping.source_by_target[t]][t] for t in range(len(mask))
                    ]
                    comparison[kind]["depth_" + metric_name + "_by_layer"] = [
                        values[baseline.source_by_target[t]][t]
                        for t in range(len(mask))
                    ]
                comparison[kind + "_cka"] = compare_masked_documents(
                    [
                        cka[c["case_id"]]["matrices"][kind]
                        for c in cases
                        if c["audit_split"] == "validation"
                    ],
                    mapping,
                    baseline,
                    mask,
                    torch,
                    metrics,
                    "cka",
                )
                comparison[kind + "_cka"]["statistic"] = "CKA"
            result["comparisons"][name] = comparison
        write(output / "result.json", result)
        del xf, yf, xv, yv, outer, fitted
        samples.clear()
        gc.collect()
        torch.cuda.empty_cache()
    finally:
        state["runtime"] = runtime


def run_audit(protocol: dict[str, Any], edge: dict[str, Any], output: Path) -> None:
    import torch

    state: dict[str, Any] = {}
    roster = None
    primary = None
    cleanup_error = None
    try:
        roster = load_execution_modules(protocol)["roster_runtime"]
        _audit_numerics(protocol, edge, output, state)
    except BaseException as exc:
        primary = {"error": repr(exc), "traceback": traceback.format_exc()}
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
    try:
        cleanup = (
            roster._final_cleanup(torch, state.pop("runtime", None))
            if roster is not None
            else {"strict_zero": not torch.cuda.is_initialized()}
        )
        write(output / "cleanup.json", cleanup)
        if not cleanup["strict_zero"]:
            raise RuntimeError("final CUDA release was not strict-zero")
    except BaseException as exc:
        cleanup_error = {"error": repr(exc), "traceback": traceback.format_exc()}
        if exc.__traceback__ is not None:
            traceback.clear_frames(exc.__traceback__)
        write(output / "cleanup-error.json", cleanup_error)
    if primary is not None:
        write(output / "primary-error.json", primary)
        raise RuntimeError(primary["error"])
    if cleanup_error is not None:
        raise RuntimeError(cleanup_error["error"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    protocol_raw, _ = snapshot(
        {
            "path": str(args.protocol),
            "bytes": args.protocol.stat().st_size,
            "sha256": args.sha256,
        }
    )
    protocol = json.loads(protocol_raw)
    edge = verify_bundle(protocol)
    if args.validate_only:
        print(
            json.dumps(
                {"validated": True, "edge": protocol["edge"], "cuda_initialized": False}
            )
        )
        return
    output = Path(protocol["output"])
    output.mkdir(parents=True, exist_ok=False)
    write(
        output / "RUN.json",
        {
            "pid": os.getpid(),
            "unix": time.time(),
            "protocol_sha256": args.sha256,
            "ordered_cases_sha256": canonical(edge["cases"]),
            **FLAGS,
        },
    )
    lock = None
    try:
        lock = acquire(protocol)
        admitted = resources(protocol, output, admission=True)
        write(output / "admission.json", admitted)
        os.environ["CUDA_VISIBLE_DEVICES"] = protocol["gpu_uuid"]
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["HF_HUB_OFFLINE"] = "1"

        def timeout(_signum: int, _frame: Any) -> None:
            raise TimeoutError("bounded layer audit runtime exhausted")

        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(protocol["inner_timeout_seconds"])
        run_audit(protocol, edge, output)
        signal.alarm(0)
        write(
            output / "DONE.json",
            {
                "unix": time.time(),
                "result_sha256": digest(output / "result.json"),
                **FLAGS,
            },
        )
    except BaseException as exc:
        write(
            output / "FAILED.json",
            {
                "unix": time.time(),
                "error": repr(exc),
                "traceback": traceback.format_exc(),
                **FLAGS,
            },
        )
        raise
    finally:
        signal.alarm(0)
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
