#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Portable two-dtype CUDA full-vs-live-cache numerical diagnostic."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import uuid
from typing import Any, Iterator, Mapping, Sequence


SCHEMA = "cuda-native-parity-protocol/v3"
REVIEW_SCHEMA = "cuda-native-parity-launch-review/v3"
LOCK_PATH = Path("/home/ubuntu/model-mesh-20260926/.cuda-native-parity.lock")
SERVICE_PID = 25085
MIN_FREE_BYTES = 64 << 30
OBSERVED_CEILING_BYTES = 60 << 30
ALLOCATOR_LIMIT_BYTES = 52 << 30
NONALLOCATOR_MARGIN_BYTES = 8 << 30
STATIC_ADDITIONAL_RESERVE_BYTES = 16 << 30
SPOOL_LIMIT_BYTES = 4 << 30
DISK_REQUIRED_BYTES = 30 << 30
PRIMARY_EOS_ID = 32007
EXPECTED_CALLS = 24
EXPECTED_SCORED = 16
EXPECTED_PREPS = 8
EXPECTED_LAYER_TRACES = 768
EXPECTED_VECTORS = 56
EXPECTED_PREFIX_KV_BYTES = 173_801_472
EXPECTED_PREFIX_KV_ELEMENTS = EXPECTED_PREFIX_KV_BYTES // 2
TARGET_VOCAB_SIZE = 32064
TRANSFORMERS_VERSION = "4.57.3"
CACHE_UTILS_SHA256 = "f4e11caf14c75bdefa5e3003b93ef0e8b97fb6103375705ad944b0b344d7da8a"
MODELING_PHI3_SHA256 = "2b242b7d45a968747f0edbc73a55a2824673d0dc0e073981b11a32cd73f35c0f"


class DiagnosticError(RuntimeError):
    pass


class LifecycleError(DiagnosticError):
    def __init__(self, allocated_before_workspace_clear: int, allocated: int, reserved: int) -> None:
        self.allocated_before_workspace_clear = allocated_before_workspace_clear
        self.allocated = allocated
        self.reserved = reserved
        super().__init__(f"CUDA live tensor allocation did not drain to zero after cuBLAS workspace clear: allocated_before_workspace_clear={allocated_before_workspace_clear} allocated={allocated} reserved={reserved}")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _validated_selected_tokens(case: Mapping[str, Any], tokens: Mapping[str, Any]) -> None:
    target = case["geometry"][tokens["variant"]]["target"]
    prefix = target["prefix_ids"]
    suffix = case["suffix"]["ids"]
    if (
        target["prefix_token_count"] != len(prefix)
        or target["prefix_ids_sha256"] != canonical_sha256(prefix)
        or tokens["prefix_count"] != len(prefix)
        or tokens["prefix_ids_sha256"] != canonical_sha256(prefix)
        or case["suffix"]["count"] != len(suffix)
        or case["suffix"]["sha256"] != canonical_sha256(suffix)
        or target["question_suffix_ids"] != suffix
        or target["question_suffix_sha256"] != canonical_sha256(suffix)
        or tokens["suffix_count"] != len(suffix)
        or tokens["suffix_ids_sha256"] != canonical_sha256(suffix)
    ):
        raise DiagnosticError("selected prefix or suffix IDs changed")
    for teacher in ("original", "counterfactual"):
        gold = case["gold"][teacher]
        content = gold["content_ids"]
        expected = tokens["teachers"][teacher]
        if (
            gold["content_count"] != len(content)
            or gold["content_sha256"] != canonical_sha256(content)
            or expected["content_ids"] != content
            or expected["content_count"] != len(content)
            or expected["content_sha256"] != canonical_sha256(content)
            or expected["labels"] != [*content, PRIMARY_EOS_ID]
        ):
            raise DiagnosticError(f"selected {teacher} gold IDs changed")


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise DiagnosticError(f"expected JSON object: {path}")
    return value


def _write_new(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _resolve_binding(protocol_path: Path, record: Any, name: str) -> Path:
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise DiagnosticError(f"invalid portable binding: {name}")
    relative = Path(str(record["path"]))
    if relative.is_absolute():
        raise DiagnosticError(f"binding must be relative: {name}")
    path = (protocol_path.resolve().parent / relative).resolve()
    if not path.is_file() or file_sha256(path) != record["sha256"]:
        raise DiagnosticError(f"bound input changed: {name}")
    return path


def _event_schedule() -> list[dict[str, Any]]:
    orders = {
        "fp16": (("original", 1, "AB"), ("counterfactual", 1, "BA"), ("counterfactual", 2, "AB"), ("original", 2, "BA")),
        "fp32": (("original", 1, "BA"), ("counterfactual", 1, "AB"), ("counterfactual", 2, "BA"), ("original", 2, "AB")),
    }
    events: list[dict[str, Any]] = []
    index = 0
    for dtype, units in orders.items():
        for teacher, repeat, order in units:
            for path in order:
                if path == "B":
                    index += 1
                    events.append({"index": index, "dtype": dtype, "kind": "prefix-preparation", "path": "B", "teacher": teacher, "repeat": repeat})
                index += 1
                events.append({"index": index, "dtype": dtype, "kind": "teacher-score", "path": path, "teacher": teacher, "repeat": repeat})
    return events


def validate_protocol(path: Path) -> tuple[dict[str, Any], dict[str, Path]]:
    protocol = _read(path)
    unsigned = dict(protocol)
    recorded = unsigned.pop("protocol_sha256", None)
    if protocol.get("schema") != SCHEMA or recorded != canonical_sha256(unsigned):
        raise DiagnosticError("protocol schema or digest changed")
    false_fields = ("gpu_launch_authorized", "private_upload_authorized", "quality_certified", "promotion_allowed", "training_allowed", "network_allowed")
    if any(protocol.get(field) is not False for field in false_fields):
        raise DiagnosticError("protocol safety flags changed")
    if protocol.get("inventory") != {"physical_forwards": EXPECTED_CALLS, "scored_forwards": EXPECTED_SCORED, "prefix_preparations": EXPECTED_PREPS, "decoder_layer_traces": EXPECTED_LAYER_TRACES, "saved_logit_files": EXPECTED_SCORED, "saved_vocabulary_vectors": EXPECTED_VECTORS, "prefix_kv_bytes_by_arm": {"fp16": EXPECTED_PREFIX_KV_BYTES, "fp32": EXPECTED_PREFIX_KV_ELEMENTS * 4}}:
        raise DiagnosticError("protocol inventory changed")
    if protocol.get("events") != _event_schedule():
        raise DiagnosticError("protocol event schedule changed")
    if protocol.get("runtime") != {"torch": "2.7.x", "transformers": TRANSFORMERS_VERSION, "transformers_cache_utils_sha256": CACHE_UTILS_SHA256, "transformers_modeling_phi3_sha256": MODELING_PHI3_SHA256, "attention": "eager", "cleanup": "synchronize; record allocated; torch._C._cuda_clearCublasWorkspaces; empty_cache; synchronize; require allocated==0"}:
        raise DiagnosticError("protocol runtime contract changed")
    if protocol.get("descriptive_references") != {"per_token_logp_max_abs": 0.01, "preference_D_delta_abs": 0.02, "gating": False}:
        raise DiagnosticError("descriptive threshold references changed")
    resources = protocol.get("resources")
    if resources != {"minimum_free_bytes": MIN_FREE_BYTES, "observed_resident_ceiling_bytes": OBSERVED_CEILING_BYTES, "allocator_limit_bytes": ALLOCATOR_LIMIT_BYTES, "nonallocator_margin_bytes": NONALLOCATOR_MARGIN_BYTES, "static_additional_reserve_bytes": STATIC_ADDITIONAL_RESERVE_BYTES, "spool_limit_bytes": SPOOL_LIMIT_BYTES, "disk_required_bytes": DISK_REQUIRED_BYTES, "persistent_lock": str(LOCK_PATH), "preserved_service_pid": SERVICE_PID}:
        raise DiagnosticError("protocol resource contract changed")
    bindings = protocol.get("bindings")
    if not isinstance(bindings, dict):
        raise DiagnosticError("protocol bindings missing")
    resolved = {name: _resolve_binding(path, record, name) for name, record in bindings.items()}
    required = {"PLAN.md", "plan-review-v1.json", "runtime-evidence-v1.md", "evidence-derivation-review-v1.json", "model-artifact-manifest.json", "mps-evidence-excerpt.json", "tokenization-v1.json", "mps-review.json", "mps-release.json", "runner-v3.py", "test_runner_v3.py"}
    if set(resolved) != required:
        raise DiagnosticError("protocol binding inventory changed")
    derivation_review = _read(resolved["evidence-derivation-review-v1.json"])
    if (
        derivation_review.get("schema") != "cuda-native-parity-evidence-derivation-review/v1"
        or derivation_review.get("valid") is not True
        or derivation_review.get("bindings")
        != {
            name: {"path": name, "sha256": protocol["bindings"][name]["sha256"]}
            for name in ("mps-evidence-excerpt.json", "model-artifact-manifest.json")
        }
    ):
        raise DiagnosticError("portable evidence derivation review changed")
    excerpt = _read(resolved["mps-evidence-excerpt.json"])
    if excerpt.get("schema") != "cuda-native-parity-mps-evidence-excerpt/v1":
        raise DiagnosticError("MPS evidence excerpt changed")
    for label, binding in excerpt["derivation"].items():
        source = (resolved["mps-evidence-excerpt.json"].parent / binding["path"]).resolve()
        if label == "review" and source != resolved["mps-review.json"]:
            raise DiagnosticError("MPS review derivation differs")
        if label == "release" and source != resolved["mps-release.json"]:
            raise DiagnosticError("MPS release derivation differs")
        if label == "tokenization" and source != resolved["tokenization-v1.json"]:
            raise DiagnosticError("tokenization derivation differs")
        if file_sha256(source) != binding["sha256"]:
            raise DiagnosticError("MPS excerpt derivation hash changed")
    tokens = protocol["tokens"]
    model_manifest = _read(resolved["model-artifact-manifest.json"])
    if (
        model_manifest.get("identity") != "microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77"
        or model_manifest.get("source_manifest_sha256") != "87855ca9e38e9ceb2dc675505d4b4f2cdef80f6972b4e8e64e10f4211f8d0e89"
        or model_manifest.get("checkpoint_tensor_count") != 195
        or model_manifest.get("checkpoint_storage_dtype") != "BF16"
    ):
        raise DiagnosticError("model artifact manifest changed")
    tokenization = _read(resolved["tokenization-v1.json"])
    case = next((item for item in tokenization["cases"] if item["case_id"] == tokens["case_id"]), None)
    if case is None:
        raise DiagnosticError("selected case is missing")
    target = case["geometry"][tokens["variant"]]["target"]
    expected_tokens = {
        "case_id": tokens["case_id"], "variant": "counterfactual", "prefix_count": target["prefix_token_count"], "prefix_ids_sha256": target["prefix_ids_sha256"], "suffix_count": case["suffix"]["count"], "suffix_ids_sha256": case["suffix"]["sha256"], "primary_eos_id": PRIMARY_EOS_ID,
        "teachers": {teacher: {**case["gold"][teacher], "labels": [*case["gold"][teacher]["content_ids"], PRIMARY_EOS_ID]} for teacher in ("original", "counterfactual")},
    }
    if tokens != expected_tokens:
        raise DiagnosticError("selected tokens changed")
    _validated_selected_tokens(case, tokens)
    review = _read(resolved["mps-review.json"])
    release = _read(resolved["mps-release.json"])
    if review.get("schema") != "counterfactual-native-parity-independent-review/v1" or review.get("evaluation_valid") is not True or review.get("independent_review") is not True:
        raise DiagnosticError("MPS independent review is invalid")
    if release.get("schema") != "counterfactual-native-parity-experiment-release/v1" or release.get("evaluation_valid") is not True or release.get("processes_verified_exited") is not True or release.get("review", {}).get("sha256") != file_sha256(resolved["mps-review.json"]):
        raise DiagnosticError("MPS release is invalid")
    return protocol, resolved


def validate_launch_review(protocol_path: Path, protocol: Mapping[str, Any], review_path: Path) -> dict[str, Any]:
    review = _read(review_path)
    expected = {name: record["sha256"] for name, record in protocol["bindings"].items()}
    if not (
        review.get("schema") == REVIEW_SCHEMA
        and review.get("decision") == "approved"
        and review.get("independent_review") is True
        and review.get("gpu_launch_authorized") is True
        and review.get("private_code_upload_authorized") is True
        and isinstance(review.get("gpu_uuid"), str)
        and bool(review["gpu_uuid"])
        and isinstance(review.get("driver_version"), str)
        and bool(review["driver_version"])
        and review.get("protocol_file_sha256") == file_sha256(protocol_path)
        and review.get("protocol_sha256") == protocol["protocol_sha256"]
        and review.get("reviewed_binding_sha256") == expected
    ):
        raise DiagnosticError("independent CUDA launch review is absent or invalid")
    return review


def validate_pretorch_environment(env: Mapping[str, str]) -> dict[str, str]:
    if env.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise DiagnosticError("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 is forbidden")
    if env.get("NVIDIA_TF32_OVERRIDE") not in (None, "0"):
        raise DiagnosticError("NVIDIA_TF32_OVERRIDE must be 0")
    if env.get("CUBLAS_WORKSPACE_CONFIG") not in (None, ":4096:8"):
        raise DiagnosticError("CUBLAS_WORKSPACE_CONFIG differs")
    if env.get("CUDA_VISIBLE_DEVICES") not in (None, ""):
        raise DiagnosticError("CUDA_VISIBLE_DEVICES mapping must be unset")
    return {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "NVIDIA_TF32_OVERRIDE": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}


def checkpoint_header_inventory(model_root: Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    count = 0
    dtypes: dict[str, int] = {}
    for record in manifest["files"]:
        if not str(record["path"]).endswith(".safetensors"):
            continue
        path = model_root / record["path"]
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(length))
        for name, value in header.items():
            if name == "__metadata__":
                continue
            count += 1
            dtype = value["dtype"]
            dtypes[dtype] = dtypes.get(dtype, 0) + 1
    expected = int(manifest["checkpoint_tensor_count"])
    if count != expected or dtypes != {"BF16": expected}:
        raise DiagnosticError("checkpoint header is not exactly 195 BF16 tensors")
    return {"tensor_count": count, "dtypes": dtypes}


def validate_model_artifacts(model_root: Path, manifest: Mapping[str, Any]) -> None:
    if not model_root.is_dir():
        raise DiagnosticError("model root is missing")
    for record in manifest["files"]:
        path = model_root / record["path"]
        if not path.is_file() or path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
            raise DiagnosticError(f"model artifact changed: {record['path']}")


def parse_nvidia_smi(text: str) -> list[dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6:
            raise DiagnosticError("unexpected nvidia-smi GPU row")
        rows.append({"index": int(fields[0]), "name": fields[1], "uuid": fields[2], "driver_version": fields[3], "total_bytes": int(fields[4]) << 20, "free_bytes": int(fields[5]) << 20})
    return rows


def parse_compute_processes(text: str) -> list[dict[str, Any]]:
    rows = []
    for line in text.splitlines():
        if not line.strip() or "No running processes" in line:
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 3:
            raise DiagnosticError("unexpected nvidia-smi process row")
        if fields[2] in {"N/A", "[Not Supported]"}:
            raise DiagnosticError("nvidia-smi process memory telemetry is unavailable")
        memory = int(fields[2]) << 20
        rows.append({"pid": int(fields[0]), "name": fields[1], "used_bytes": memory})
    return rows


def nvidia_snapshot(gpu_index: int, *, runner: Any = subprocess.run) -> dict[str, Any]:
    gpu = runner(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    processes = runner(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    devices = parse_nvidia_smi(gpu.stdout)
    selected = next((item for item in devices if item["index"] == gpu_index), None)
    if selected is None or "GH200" not in selected["name"]:
        raise DiagnosticError("selected GPU is not the reviewed GH200")
    return {"gpu": selected, "processes": parse_compute_processes(processes.stdout)}


def validate_gpu_admission(snapshot: Mapping[str, Any], own_pid: int, *, require_service: bool = True) -> None:
    if snapshot["gpu"]["free_bytes"] < MIN_FREE_BYTES:
        raise DiagnosticError("less than 64 GiB is free")
    pids = {item["pid"] for item in snapshot["processes"]}
    if require_service and SERVICE_PID not in pids:
        raise DiagnosticError("preserved CUDA service PID 25085 is absent")
    conflicts = sorted(pid for pid in pids if pid not in {SERVICE_PID, own_pid})
    if conflicts:
        raise DiagnosticError(f"conflicting CUDA model processes: {conflicts}")


@contextmanager
def persistent_lock(path: Path = LOCK_PATH) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise DiagnosticError("CUDA diagnostic lock is held") from error
        yield


def _tensor_digest(torch: Any, tensor: Any) -> str:
    cpu = tensor.detach().cpu().contiguous()
    header = json.dumps({"shape": list(cpu.shape), "dtype": str(cpu.dtype)}, sort_keys=True).encode()
    return hashlib.sha256(header + b"\0" + cpu.view(torch.uint8).numpy().tobytes()).hexdigest()


def _tensor_record(torch: Any, tensor: Any) -> dict[str, Any]:
    return {"shape": list(tensor.shape), "stride": list(tensor.stride()), "dtype": str(tensor.dtype), "device": str(tensor.device), "sha256": _tensor_digest(torch, tensor), "finite": bool(torch.isfinite(tensor).all().cpu())}


def _cache_pairs(cache: Any) -> list[tuple[Any, Any]]:
    return list(cache.to_legacy_cache())


def _qualified_name(value: Any) -> str:
    cls = type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


def _cache_record(torch: Any, cache: Any, *, prefix_length: int | None = None) -> dict[str, Any]:
    pairs = _cache_pairs(cache)
    layers = list(getattr(cache, "layers", []))
    records = []
    for index, (key, value) in enumerate(pairs):
        if prefix_length is not None:
            key = key[..., :prefix_length, :]
            value = value[..., :prefix_length, :]
        records.append(
            {
                "layer": index,
                "cache_layer_class": _qualified_name(layers[index]) if index < len(layers) else None,
                "key": _tensor_record(torch, key),
                "value": _tensor_record(torch, value),
            }
        )
    return {"cache_class": _qualified_name(cache), "sequence_length": int(cache.get_seq_length()), "layers": records}


def _validate_tensor_domain(tensor: Any, expected_dtype: Any, expected_device: Any, label: str) -> None:
    if tensor.dtype != expected_dtype or tensor.device != expected_device:
        raise DiagnosticError(f"{label} dtype or device changed")


def _validate_cache_domain(cache: Any, expected_dtype: Any, expected_device: Any) -> None:
    for key, value in _cache_pairs(cache):
        _validate_tensor_domain(key, expected_dtype, expected_device, "cache key")
        _validate_tensor_domain(value, expected_dtype, expected_device, "cache value")


def _clone_prefix(cache: Any, length: int) -> tuple[tuple[Any, Any], ...]:
    return tuple((key[..., :length, :].detach().cpu().contiguous().clone(), value[..., :length, :].detach().cpu().contiguous().clone()) for key, value in _cache_pairs(cache))


def _pair_bytes(pairs: Sequence[tuple[Any, Any]]) -> int:
    return sum(tensor.numel() * tensor.element_size() for pair in pairs for tensor in pair)


def _expected_prefix_bytes(dtype: Any) -> int:
    return EXPECTED_PREFIX_KV_ELEMENTS * int(dtype.itemsize)


def _validate_phi_geometry(config: Any) -> dict[str, int]:
    hidden_size = int(config.hidden_size)
    attention_heads = int(config.num_attention_heads)
    if hidden_size % attention_heads:
        raise DiagnosticError("Phi hidden size is not divisible by attention heads")
    geometry = {
        "layers": int(config.num_hidden_layers),
        "kv_heads": int(config.num_key_value_heads),
        "attention_heads": attention_heads,
        "hidden_size": hidden_size,
        "head_dim": hidden_size // attention_heads,
    }
    if geometry != {"layers": 32, "kv_heads": 32, "attention_heads": 32, "hidden_size": 3072, "head_dim": 96}:
        raise DiagnosticError("Phi target cache geometry changed")
    return geometry


def compare_cpu_tensors(torch: Any, left: Any, right: Any) -> dict[str, Any]:
    a = left.detach().float().cpu().contiguous()
    b = right.detach().float().cpu().contiguous()
    if a.shape != b.shape:
        raise DiagnosticError("comparison shapes differ")
    delta = a.double() - b.double()
    return {"max_abs": float(delta.abs().max()), "rms": math.sqrt(float(torch.sum(delta * delta)) / delta.numel()), "bitwise_equal": left.dtype == right.dtype and torch.equal(left.detach().cpu().contiguous().view(torch.uint8), right.detach().cpu().contiguous().view(torch.uint8))}


def compare_prefixes(torch: Any, left: Sequence[tuple[Any, Any]], right: Sequence[tuple[Any, Any]]) -> dict[str, Any]:
    if len(left) != len(right):
        raise DiagnosticError("prefix layer count differs")
    layers = []
    for index, ((lk, lv), (rk, rv)) in enumerate(zip(left, right, strict=True)):
        layers.append({"layer": index, "shape": list(lk.shape), "key_dtypes": [str(lk.dtype), str(rk.dtype)], "value_dtypes": [str(lv.dtype), str(rv.dtype)], "key": compare_cpu_tensors(torch, lk, rk), "value": compare_cpu_tensors(torch, lv, rv)})
    return {"bitwise_equal": all(item[part]["bitwise_equal"] for item in layers for part in ("key", "value")), "layers": layers}


class ForwardCapture:
    def __init__(self, torch: Any, model: Any, dtype_trace: dict[str, dict[str, set[str]]], expected_dtype: Any, expected_device: Any, start: int, query_length: int) -> None:
        self.torch = torch
        self.layers: list[dict[str, Any]] = []
        self.raw_masks: list[Any] = []
        self.handles = [layer.register_forward_pre_hook(self._layer, with_kwargs=True) for layer in model.model.layers]
        for name, module in model.named_modules():
            self.handles.append(module.register_forward_hook(self._dtype_hook(name), with_kwargs=True))
        self.dtype_trace = dtype_trace
        self.expected_dtype = expected_dtype
        self.expected_device = expected_device
        self.start = start
        self.query_length = query_length

    def _layer(self, _module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        mask = kwargs.get("attention_mask")
        positions = kwargs.get("cache_position")
        self.raw_masks.append(mask)
        record = {
            name: None
            if kwargs.get(name) is None
            else {
                **_tensor_record(self.torch, kwargs[name]),
                "values": kwargs[name].detach().cpu().tolist()
                if name in {"position_ids", "cache_position"}
                else None,
            }
            for name in ("position_ids", "cache_position", "attention_mask")
        }
        if mask is None or positions is None:
            raise DiagnosticError("decoder layer did not receive derived mask and cache positions")
        _validate_tensor_domain(mask, self.expected_dtype, self.expected_device, "derived causal mask")
        cpu_mask = mask.detach().float().cpu()
        cpu_positions = positions.detach().cpu().tolist()
        if list(mask.shape) != [1, 1, self.query_length, self.start + self.query_length] or cpu_mask.shape[-2] != len(cpu_positions):
            raise DiagnosticError("derived causal mask shape changed")
        valid = True
        for query_index, absolute_position in enumerate(cpu_positions):
            row = cpu_mask[0, 0, query_index]
            if not bool((row[: absolute_position + 1] == 0).all()):
                valid = False
            if absolute_position + 1 < row.numel() and not bool((row[absolute_position + 1 :] < 0).all()):
                valid = False
        if not valid:
            raise DiagnosticError("derived causal mask values changed")
        mask_record = record["attention_mask"]
        if mask_record is None:
            raise DiagnosticError("derived causal mask record is absent")
        mask_record["causal_values_valid"] = True
        mask_record["minimum"] = float(cpu_mask.min())
        mask_record["maximum"] = float(cpu_mask.max())
        self.layers.append(record)

    def _dtype_hook(self, name: str) -> Any:
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> None:
            def collect(value: Any, result: set[str]) -> None:
                if hasattr(value, "dtype"):
                    result.add(str(value.dtype))
                elif isinstance(value, Mapping):
                    for item in value.values():
                        collect(item, result)
                elif isinstance(value, (tuple, list)):
                    for item in value:
                        collect(item, result)
            record = self.dtype_trace.setdefault(name, {"inputs": set(), "outputs": set()})
            collect(args, record["inputs"])
            collect(tuple(kwargs.values()), record["inputs"])
            collect(output, record["outputs"])
        return hook

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def forward_call(torch: Any, model: Any, ids: Sequence[int], cache: Any | None, keep: int, dtype_trace: dict[str, dict[str, set[str]]]) -> tuple[Any, dict[str, Any]]:
    start = 0 if cache is None else int(cache.get_seq_length())
    parameter = next(model.parameters())
    expected_dtype = parameter.dtype
    expected_device = parameter.device
    if torch.is_autocast_enabled(expected_device.type):
        raise DiagnosticError("autocast must be disabled")
    if cache is not None:
        _validate_cache_domain(cache, expected_dtype, expected_device)
    cache_before = None if cache is None else _cache_record(torch, cache, prefix_length=start)
    input_ids = torch.tensor([list(ids)], dtype=torch.long, device=expected_device)
    capture = ForwardCapture(torch, model, dtype_trace, expected_dtype, expected_device, start, len(ids))
    try:
        with torch.inference_mode():
            output = model(input_ids=input_ids, past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=keep)
    finally:
        capture.close()
    if cache is not None and output.past_key_values is not cache:
        raise DiagnosticError("cached call returned a different cache object")
    _validate_tensor_domain(output.logits, expected_dtype, expected_device, "output logits")
    _validate_cache_domain(output.past_key_values, expected_dtype, expected_device)
    expected = list(range(start, start + len(ids)))
    if len(capture.layers) != len(model.model.layers):
        raise DiagnosticError("decoder layer trace count changed")
    for layer in capture.layers:
        if layer["position_ids"]["values"] != [expected] or layer["cache_position"]["values"] != expected:
            raise DiagnosticError("automatic positions changed")
    cache_after_prefix = None if cache is None else _cache_record(torch, output.past_key_values, prefix_length=start)
    if cache_before is not None:
        if cache_after_prefix is None:
            raise DiagnosticError("cached call lost its prefix evidence")
        before_hashes = [(item["key"]["sha256"], item["value"]["sha256"]) for item in cache_before["layers"]]
        after_hashes = [(item["key"]["sha256"], item["value"]["sha256"]) for item in cache_after_prefix["layers"]]
        if before_hashes != after_hashes:
            raise DiagnosticError("live cached prefix mutated during suffix scoring")
    return output, {
        "input_ids": list(ids),
        "external_attention_mask": None,
        "cache_object_id_before": None if cache is None else id(cache),
        "cache_object_id_after": id(output.past_key_values),
        "cache_length_before": start,
        "cache_length_after": int(output.past_key_values.get_seq_length()),
        "cache_before_prefix": cache_before,
        "cache_after_prefix": cache_after_prefix,
        "cache_after": _cache_record(torch, output.past_key_values),
        "layers": capture.layers,
        "model_dtype": str(expected_dtype),
        "model_device": str(expected_device),
        "output_logits_dtype": str(output.logits.dtype),
        "output_logits_device": str(output.logits.device),
        "autocast_enabled": bool(torch.is_autocast_enabled(expected_device.type)),
    }


def _save_logits(torch: Any, path: Path, logits: Any) -> dict[str, Any]:
    cpu = logits.detach().float().cpu().contiguous()
    temporary = path.with_suffix(".tmp")
    torch.save(cpu, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)
    return {"path": str(path.name), "sha256": file_sha256(path), "shape": list(cpu.shape), "dtype": str(cpu.dtype)}


def score_forward(torch: Any, model: Any, event: Mapping[str, Any], ids: Sequence[int], labels: Sequence[int], cache: Any | None, logits_dir: Path, dtype_trace: dict[str, dict[str, set[str]]]) -> tuple[dict[str, Any], Any]:
    output, trace = forward_call(torch, model, ids, cache, len(labels), dtype_trace)
    logits = output.logits[:, -len(labels):, :].float()[0].detach().cpu().contiguous()
    label_tensor = torch.tensor(labels, dtype=torch.long)
    selected_logits = logits.gather(-1, label_tensor[:, None])[:, 0]
    logps = torch.log_softmax(logits, dim=-1).gather(-1, label_tensor[:, None])[:, 0]
    record = {**event, "instance_id": f"forward-{uuid.uuid4()}", "labels": list(labels), "score_device": "cpu", "selected_token_logits": [float(value) for value in selected_logits], "logits": _save_logits(torch, logits_dir / f"{event['index']:02d}-{event['dtype']}-{event['path']}-{event['teacher']}-r{event['repeat']}.pt", logits), "token_logps": [float(value) for value in logps], "sum_logp": math.fsum(float(value) for value in logps), "forward": trace, "output_cache_object_id": id(output.past_key_values)}
    return record, output.past_key_values


def canonical_parameter_manifest(torch: Any, model: Any, checkpoint_names: Sequence[str]) -> dict[str, Any]:
    state = model.state_dict()
    if set(checkpoint_names) != set(state):
        raise DiagnosticError("model state keys differ from 195 checkpoint tensors")
    tensors = []
    for name in sorted(checkpoint_names):
        value = state[name].detach().float().cpu().contiguous()
        digest = hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
        tensors.append({"name": name, "shape": list(value.shape), "count": value.numel(), "canonical_fp32_sha256": digest})
    result = {"tensor_count": len(tensors), "tensors": tensors}
    result["manifest_sha256"] = canonical_sha256(result)
    return result


def configure_cuda_precision(torch: Any) -> dict[str, Any]:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if not hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        raise DiagnosticError("Torch lacks reviewed FP16 accumulation control")
    torch.backends.cuda.matmul.allow_fp16_accumulation = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    record = {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32, "fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction, "fp16_accumulation": torch.backends.cuda.matmul.allow_fp16_accumulation, "flash_sdp": torch.backends.cuda.flash_sdp_enabled(), "mem_efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(), "math_sdp": torch.backends.cuda.math_sdp_enabled(), "float32_matmul_precision": torch.get_float32_matmul_precision(), "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    if record != {"matmul_tf32": False, "cudnn_tf32": False, "fp16_reduced_precision_reduction": False, "fp16_accumulation": False, "flash_sdp": False, "mem_efficient_sdp": False, "math_sdp": True, "float32_matmul_precision": "highest", "deterministic_algorithms": True}:
        raise DiagnosticError("CUDA precision controls did not take effect")
    return record


def run_dtype_stage(torch: Any, model: Any, dtype_name: str, events: Sequence[Mapping[str, Any]], tokens: Mapping[str, Any], prefix: Sequence[int], suffix: Sequence[int], output: Path, *, _test_device_type: str | None = None) -> dict[str, Any]:
    expected_dtype = torch.float16 if dtype_name == "fp16" else torch.float32
    expected_device_type = "cuda" if _test_device_type is None else _test_device_type
    if any(parameter.dtype != expected_dtype or parameter.device.type != expected_device_type for parameter in model.parameters()):
        raise DiagnosticError("model parameter dtype/device differs")
    logits_dir = output / "logits"
    logits_dir.mkdir(exist_ok=True)
    rows: list[dict[str, Any]] = []
    comparisons = []
    pending: dict[tuple[str, int], tuple[str, tuple[tuple[Any, Any], ...]]] = {}
    live_b: dict[tuple[str, int], Any] = {}
    dtype_trace: dict[str, dict[str, set[str]]] = {}
    for event in events:
        key = (event["teacher"], event["repeat"])
        if event["kind"] == "prefix-preparation":
            prepared, trace = forward_call(torch, model, prefix, None, 1, dtype_trace)
            pairs = _clone_prefix(prepared.past_key_values, len(prefix))
            if _test_device_type is None and _pair_bytes(pairs) != _expected_prefix_bytes(expected_dtype):
                raise DiagnosticError("live prefix K/V byte geometry changed")
            if key in pending:
                comparisons.append({"dtype": dtype_name, "teacher": key[0], "repeat": key[1], "A_B_prefix": compare_prefixes(torch, pending.pop(key)[1], pairs)})
            else:
                pending[key] = ("B", pairs)
            row = {**event, "instance_id": f"forward-{uuid.uuid4()}", "output_cache_object_id": id(prepared.past_key_values), "forward": trace}
            rows.append(row)
            live_b[key] = prepared.past_key_values
            del prepared, pairs
            continue
        teacher = event["teacher"]
        content = tokens["teachers"][teacher]["content_ids"]
        labels = [*content, PRIMARY_EOS_ID]
        if event["path"] == "A":
            ids = [*prefix, *suffix, *content]
            cache = None
        else:
            ids = [*suffix, *content]
            cache = live_b.pop(key)
        row, returned = score_forward(torch, model, event, ids, labels, cache, logits_dir, dtype_trace)
        rows.append(row)
        if event["path"] == "A":
            pairs = _clone_prefix(returned, len(prefix))
            if _test_device_type is None and _pair_bytes(pairs) != _expected_prefix_bytes(expected_dtype):
                raise DiagnosticError("full-prefix K/V byte geometry changed")
            if key in pending:
                comparisons.append({"dtype": dtype_name, "teacher": key[0], "repeat": key[1], "A_B_prefix": compare_prefixes(torch, pairs, pending.pop(key)[1])})
            else:
                pending[key] = ("A", pairs)
            del pairs
        del cache, returned
    if pending or live_b or len(rows) != 12 or sum(row["kind"] == "teacher-score" for row in rows) != 8:
        raise DiagnosticError("dtype-stage physical inventory changed")
    return {"dtype": dtype_name, "rows": rows, "prefix_comparisons": comparisons, "dtype_trace": {name: {key: sorted(values) for key, values in record.items()} for name, record in dtype_trace.items()}}


def _load_verified_logits(torch: Any, output: Path, row: Mapping[str, Any], expected_labels: Sequence[int]) -> Any:
    record = row["logits"]
    path = output / "logits" / record["path"]
    expected_shape = [len(expected_labels), TARGET_VOCAB_SIZE]
    if (
        row["labels"] != list(expected_labels)
        or record["sha256"] != file_sha256(path)
        or record["shape"] != expected_shape
        or record["dtype"] != "torch.float32"
    ):
        raise DiagnosticError("saved logit metadata changed")
    logits = torch.load(path, map_location="cpu", weights_only=True)
    if list(logits.shape) != expected_shape or logits.dtype != torch.float32 or not bool(torch.isfinite(logits).all()):
        raise DiagnosticError("saved logits have invalid shape, dtype, or values")
    labels = torch.tensor(expected_labels, dtype=torch.long)
    selected_logits = logits.gather(-1, labels[:, None])[:, 0]
    logps = torch.log_softmax(logits, -1).gather(-1, labels[:, None])[:, 0]
    if [float(value) for value in selected_logits] != row["selected_token_logits"] or [float(value) for value in logps] != row["token_logps"] or math.fsum(float(value) for value in logps) != row["sum_logp"]:
        raise DiagnosticError("saved-logit score differs from forward record")
    return logits, logps


def score_saved_logits(torch: Any, stages: Sequence[Mapping[str, Any]], output: Path, tokens: Mapping[str, Any]) -> dict[str, Any]:
    score_rows = [row for stage in stages for row in stage["rows"] if row["kind"] == "teacher-score"]
    indexed = {(row["dtype"], row["teacher"], row["repeat"], row["path"]): row for row in score_rows}
    expected_files = {row["logits"]["path"] for row in indexed.values()}
    actual_files = {path.name for path in (output / "logits").iterdir() if path.is_file()}
    if len(score_rows) != EXPECTED_SCORED or len(indexed) != EXPECTED_SCORED or len(expected_files) != EXPECTED_SCORED or actual_files != expected_files:
        raise DiagnosticError("saved logit file inventory changed")
    comparisons = []
    selected: dict[tuple[str, str, int, str], Any] = {}
    total_vectors = 0
    for dtype in ("fp16", "fp32"):
        for teacher in ("original", "counterfactual"):
            for repeat in (1, 2):
                left = indexed[(dtype, teacher, repeat, "A")]
                right = indexed[(dtype, teacher, repeat, "B")]
                expected_labels = tokens["teachers"][teacher]["labels"]
                a, a_logp = _load_verified_logits(torch, output, left, expected_labels)
                b, b_logp = _load_verified_logits(torch, output, right, expected_labels)
                total_vectors += int(a.shape[0] + b.shape[0])
                metric = compare_cpu_tensors(torch, a, b)
                selected[(dtype, teacher, repeat, "A")] = a_logp
                selected[(dtype, teacher, repeat, "B")] = b_logp
                comparisons.append({"dtype": dtype, "teacher": teacher, "repeat": repeat, "full_logits": metric, "token_logp_deltas": [float(value) for value in (a_logp - b_logp)]})
    if total_vectors != EXPECTED_VECTORS:
        raise DiagnosticError("saved logit inventory changed")
    repeat_comparisons = []
    for dtype in ("fp16", "fp32"):
        for teacher in ("original", "counterfactual"):
            for path in ("A", "B"):
                first = indexed[(dtype, teacher, 1, path)]
                second = indexed[(dtype, teacher, 2, path)]
                expected_labels = tokens["teachers"][teacher]["labels"]
                a, _ = _load_verified_logits(torch, output, first, expected_labels)
                b, _ = _load_verified_logits(torch, output, second, expected_labels)
                repeat_comparisons.append({"dtype": dtype, "teacher": teacher, "path": path, "full_logits": compare_cpu_tensors(torch, a, b)})
    preference_comparisons = []
    for dtype in ("fp16", "fp32"):
        for repeat in (1, 2):
            values = {}
            for path in ("A", "B"):
                original_values = [float(value) for value in selected[(dtype, "original", repeat, path)]]
                counterfactual_values = [float(value) for value in selected[(dtype, "counterfactual", repeat, path)]]
                original = math.fsum(original_values) / len(original_values)
                counterfactual = math.fsum(counterfactual_values) / len(counterfactual_values)
                values[path] = original - counterfactual
            preference_comparisons.append({"dtype": dtype, "repeat": repeat, "D_A": values["A"], "D_B": values["B"], "D_B_minus_D_A": values["B"] - values["A"], "D_A_minus_D_B": values["A"] - values["B"]})
    return {"comparisons": comparisons, "repeat_comparisons": repeat_comparisons, "preference_comparisons": preference_comparisons, "saved_logit_files": len(indexed), "saved_vocabulary_vectors": total_vectors}


def _checkpoint_names(model_root: Path) -> list[str]:
    index = _read(model_root / "model.safetensors.index.json")
    names = sorted(index["weight_map"])
    if len(names) != 195:
        raise DiagnosticError("checkpoint index does not contain 195 tensors")
    return names


def _memory_record(torch: Any, device: Any, snapshot: Mapping[str, Any]) -> dict[str, Any]:
    own = next((item for item in snapshot["processes"] if item["pid"] == os.getpid()), None)
    if own is None:
        raise DiagnosticError("own-process nvidia-smi telemetry is missing during execution")
    record = {"allocated": int(torch.cuda.memory_allocated(device)), "reserved": int(torch.cuda.memory_reserved(device)), "allocator_peak_allocated": int(torch.cuda.max_memory_allocated(device)), "allocator_peak_reserved": int(torch.cuda.max_memory_reserved(device)), "own_process_observed_bytes": own["used_bytes"], "free_bytes_observed": snapshot["gpu"]["free_bytes"]}
    if max(record["allocator_peak_allocated"], record["allocator_peak_reserved"]) > ALLOCATOR_LIMIT_BYTES:
        raise DiagnosticError("allocator peak exceeded 52 GiB limit")
    if record["own_process_observed_bytes"] > OBSERVED_CEILING_BYTES:
        raise DiagnosticError("observed diagnostic resident memory exceeded 60 GiB")
    return record


def _model_scope(loader: Any, worker: Any) -> Any:
    """Keep the model and every worker temporary in a frame that dies before cleanup."""
    model = loader()
    try:
        return worker(model)
    finally:
        del model


def _assert_tensor_free(torch: Any, value: Any, path: str = "evidence") -> None:
    if isinstance(value, torch.Tensor):
        raise DiagnosticError(f"{path} retained a tensor after dtype execution")
    if isinstance(value, Mapping):
        for name, item in value.items():
            _assert_tensor_free(torch, item, f"{path}.{name}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_tensor_free(torch, item, f"{path}[{index}]")


def _clear_cuda_workspaces_and_cache(torch: Any, device: Any) -> dict[str, int]:
    gc.collect()
    torch.cuda.synchronize(device)
    allocated_before = int(torch.cuda.memory_allocated(device))
    clear_cublas_workspaces = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if not callable(clear_cublas_workspaces):
        raise DiagnosticError("pinned Torch runtime lacks _cuda_clearCublasWorkspaces")
    clear_cublas_workspaces()
    gc.collect()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.synchronize(device)
    return {"allocated_before_cublas_workspace_clear": allocated_before, "allocated_after_cublas_workspace_clear_and_empty_cache": int(torch.cuda.memory_allocated(device)), "reserved_after_cleanup": int(torch.cuda.memory_reserved(device))}


def execute_cuda(protocol: Mapping[str, Any], resolved: Mapping[str, Path], model_root: Path, output: Path, gpu_index: int) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise DiagnosticError("CUDA is unavailable")
    transformers_version = importlib.metadata.version("transformers")
    transformers_file = importlib.import_module("transformers").__file__
    if transformers_file is None:
        raise DiagnosticError("Transformers package path is unavailable")
    transformers_root = Path(transformers_file).resolve().parent
    cache_utils_sha256 = file_sha256(transformers_root / "cache_utils.py")
    modeling_phi3_sha256 = file_sha256(transformers_root / "models" / "phi3" / "modeling_phi3.py")
    if not torch.__version__.startswith("2.7.") or transformers_version != TRANSFORMERS_VERSION or cache_utils_sha256 != CACHE_UTILS_SHA256 or modeling_phi3_sha256 != MODELING_PHI3_SHA256:
        raise DiagnosticError("reviewed CUDA Torch/Transformers runtime differs")
    device = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(ALLOCATOR_LIMIT_BYTES / total, 0.95), device)
    controls = configure_cuda_precision(torch)
    predicted_logit_bytes = EXPECTED_VECTORS * TARGET_VOCAB_SIZE * 4
    if predicted_logit_bytes >= SPOOL_LIMIT_BYTES:
        raise DiagnosticError("predicted full-vocabulary logit spool exceeds 4 GiB")
    tokenization = _read(resolved["tokenization-v1.json"])
    case = next(item for item in tokenization["cases"] if item["case_id"] == protocol["tokens"]["case_id"])
    target = case["geometry"]["counterfactual"]["target"]
    prefix, suffix = target["prefix_ids"], case["suffix"]["ids"]
    names = _checkpoint_names(model_root)
    stages = []
    manifests = []
    buffer_inventories = []
    memory = []
    model_geometry: dict[str, int] | None = None
    for dtype_name in ("fp16", "fp32"):
        before = nvidia_snapshot(gpu_index)
        validate_gpu_admission(before, os.getpid())
        torch.cuda.reset_peak_memory_stats(device)
        events = [event for event in protocol["events"] if event["dtype"] == dtype_name]

        def load_model() -> Any:
            return AutoModelForCausalLM.from_pretrained(model_root, dtype=torch.float16, attn_implementation="eager", trust_remote_code=False, use_safetensors=True, local_files_only=True, low_cpu_mem_usage=True).eval().requires_grad_(False)

        def execute_model(model: Any) -> dict[str, Any]:
            if any(parameter.dtype != torch.float16 or parameter.device.type != "cpu" for parameter in model.parameters()):
                raise DiagnosticError("checkpoint was not first converted to CPU FP16")
            if dtype_name == "fp32":
                model.float()
            geometry = _validate_phi_geometry(model.config)
            manifest = canonical_parameter_manifest(torch, model, names)
            buffers = {"dtype": dtype_name, "buffers": [{"name": name, "shape": list(value.shape), "dtype": str(value.dtype)} for name, value in model.named_buffers()]}
            model.to(device)
            stage = run_dtype_stage(torch, model, dtype_name, events, protocol["tokens"], prefix, suffix, output)
            after = nvidia_snapshot(gpu_index)
            memory_record = {"dtype": dtype_name, "before": before, "after": after, "allocator": _memory_record(torch, device, after)}
            return {"geometry": geometry, "manifest": manifest, "buffers": buffers, "stage": stage, "memory": memory_record}

        completed = _model_scope(load_model, execute_model)
        del load_model, execute_model
        _assert_tensor_free(torch, completed)
        observed_geometry = completed["geometry"]
        if model_geometry is not None and observed_geometry != model_geometry:
            raise DiagnosticError("Phi target geometry differs across arms")
        model_geometry = observed_geometry
        manifest = completed["manifest"]
        if manifests and manifest != manifests[0]:
            raise DiagnosticError("FP16-valued coefficient manifests differ across arms")
        manifests.append(manifest)
        buffer_inventories.append(completed["buffers"])
        stages.append(completed["stage"])
        memory.append(completed["memory"])
        _write_new(output / f"stage-{dtype_name}.json", {"schema": "cuda-native-parity-stage/v3", "dtype": dtype_name, "stage": completed["stage"], "memory_before_cleanup": completed["memory"], "canonical_parameter_manifest": manifest, "model_geometry": observed_geometry, "quality_certified": False, "promotion_allowed": False})
        del completed, observed_geometry, manifest
        cleanup_record = _clear_cuda_workspaces_and_cache(torch, device)
        drained = nvidia_snapshot(gpu_index)
        own_after_drain = next((item for item in drained["processes"] if item["pid"] == os.getpid()), None)
        if own_after_drain is None:
            raise DiagnosticError("own-process context-floor telemetry is missing")
        cleanup_evidence: dict[str, Any] = {**cleanup_record, "schema": "cuda-native-parity-cleanup/v3", "dtype": dtype_name, "context_floor_process_bytes": own_after_drain["used_bytes"], "free_bytes": drained["gpu"]["free_bytes"]}
        _write_new(output / f"cleanup-{dtype_name}.json", cleanup_evidence)
        allocated = cleanup_record["allocated_after_cublas_workspace_clear_and_empty_cache"]
        reserved = cleanup_record["reserved_after_cleanup"]
        if allocated != 0:
            raise LifecycleError(cleanup_record["allocated_before_cublas_workspace_clear"], allocated, reserved)
        memory[-1]["drain"] = cleanup_evidence
        if dtype_name == "fp16":
            validate_gpu_admission(drained, os.getpid())
    scores = score_saved_logits(torch, stages, output, protocol["tokens"])
    rows = [row for stage in stages for row in stage["rows"]]
    if len(rows) != EXPECTED_CALLS or sum(len(row["forward"]["layers"]) for row in rows) != EXPECTED_LAYER_TRACES:
        raise DiagnosticError("final call/layer trace inventory changed")
    cuda_runtime = getattr(getattr(torch, "version", None), "cuda", None)
    if model_geometry is None:
        raise DiagnosticError("no model geometry was observed")
    report = {"schema": "cuda-native-parity-result/v3", "runtime": {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers_version, "transformers_cache_utils_sha256": cache_utils_sha256, "transformers_modeling_phi3_sha256": modeling_phi3_sha256, "cuda_runtime": cuda_runtime, "device": torch.cuda.get_device_name(device)}, "model_geometry": model_geometry, "precision_controls": controls, "coefficient_source": "BF16 checkpoint -> CPU FP16 for both arms; FP32 arm upcasts exact FP16-valued coefficients", "canonical_parameter_manifest": manifests[0], "buffer_inventories": buffer_inventories, "intentional_internal_precision": ["Phi3RMSNorm FP32 variance accumulation then cast to operand dtype", "CPU FP32 log_softmax and label gather from the saved-format logits", "CPU FP32 differences with FP64 square/sum/RMS reduction"], "descriptive_references": protocol["descriptive_references"], "predicted_logit_spool_bytes": predicted_logit_bytes, "stages": stages, "scores": scores, "memory": memory, "quality_certified": False, "promotion_allowed": False}
    evidence_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file()) + len(json.dumps(report, allow_nan=False).encode())
    if evidence_bytes > SPOOL_LIMIT_BYTES:
        raise DiagnosticError("evidence spool exceeds 4 GiB")
    report["evidence_bytes"] = evidence_bytes
    _write_new(output / "raw-result.json", report)
    return report


def run(protocol_path: Path, review_path: Path, model_root: Path, output: Path, gpu_index: int) -> dict[str, Any]:
    protocol, resolved = validate_protocol(protocol_path)
    launch_review = validate_launch_review(protocol_path, protocol, review_path)
    if output.exists():
        raise DiagnosticError("output already exists")
    updates = validate_pretorch_environment(os.environ)
    os.environ.update(updates)
    if shutil.disk_usage(output.parent).free < DISK_REQUIRED_BYTES:
        raise DiagnosticError("less than 30 GiB disk is free")
    manifest = _read(resolved["model-artifact-manifest.json"])
    validate_model_artifacts(model_root, manifest)
    header = checkpoint_header_inventory(model_root, manifest)
    static_fp32_cuda_bytes = manifest["total_bytes"] * 2 + STATIC_ADDITIONAL_RESERVE_BYTES
    if static_fp32_cuda_bytes >= ALLOCATOR_LIMIT_BYTES:
        raise DiagnosticError("static FP32 weights plus reserve exceed 52 GiB allocator admission")
    with persistent_lock():
        initial = nvidia_snapshot(gpu_index)
        validate_gpu_admission(initial, os.getpid())
        if initial["gpu"]["uuid"] != launch_review["gpu_uuid"] or initial["gpu"]["driver_version"] != launch_review["driver_version"]:
            raise DiagnosticError("reviewed GPU UUID or driver version differs")
        output.mkdir()
        _write_new(output / "RUN.json", {"schema": "cuda-native-parity-run/v3", "protocol_sha256": protocol["protocol_sha256"], "checkpoint_header": header, "initial_gpu": initial, "static_fp32_cuda_bytes": static_fp32_cuda_bytes, "pid": os.getpid(), "quality_certified": False, "promotion_allowed": False})
        try:
            result = execute_cuda(protocol, resolved, model_root, output, gpu_index)
            _write_new(output / "DONE.json", {"schema": "cuda-native-parity-complete/v3", "result_sha256": file_sha256(output / "raw-result.json"), "quality_certified": False, "promotion_allowed": False})
            return result
        except BaseException as error:
            if not (output / "FAILED.json").exists():
                failure = {"schema": "cuda-native-parity-failed/v3", "error_type": type(error).__name__, "error": str(error), "quality_certified": False, "promotion_allowed": False}
                if isinstance(error, LifecycleError):
                    failure["cleanup_memory"] = {"allocated_before_cublas_workspace_clear": error.allocated_before_workspace_clear, "allocated_after_cublas_workspace_clear_and_empty_cache": error.allocated, "reserved_after_cleanup": error.reserved}
                _write_new(output / "FAILED.json", failure)
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()
    try:
        if args.validate:
            validate_protocol(args.protocol)
        elif args.run:
            if args.review is None or args.model_root is None or args.output is None:
                parser.error("--run requires --review, --model-root, and --output")
            run(args.protocol, args.review, args.model_root, args.output, args.gpu_index)
        else:
            parser.error("choose --validate or --run")
        return 0
    except Exception as error:
        print(json.dumps({"error": type(error).__name__, "detail": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
