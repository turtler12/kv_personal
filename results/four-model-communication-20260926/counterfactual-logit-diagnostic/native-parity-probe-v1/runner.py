#!/usr/bin/env python3
# pyright: reportMissingImports=false
"""Frozen 25-forward native-parity probe. Imports GPU libraries only after gates."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import shutil
import sys
import time
import uuid
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence

PLAN_SCHEMA = "counterfactual-native-parity-plan/v1"
REVIEW_SCHEMA = "counterfactual-native-parity-launch-review/v1"
PROTOCOL_REVIEW_SCHEMA = "counterfactual-native-parity-protocol-review/v1"
PRIMARY_EOS_ID = 32007
RESIDENT_LIMIT = 2 << 30
SPOOL_LIMIT = 4 << 30
DISK_REQUIRED = 30 << 30
EXPECTED_CALLS = 25
EXPECTED_UNIT_ORDER = (
    ("original", 1, ("A", "E", "B", "C", "D")),
    ("counterfactual", 1, ("B", "C", "D", "A", "E")),
    ("counterfactual", 2, ("C", "D", "A", "E", "B")),
    ("original", 2, ("D", "A", "E", "B", "C")),
)


class ProbeError(RuntimeError):
    pass


def file_sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def canonical_sha256(value: Any) -> str:
    data = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    return hashlib.sha256(data).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ProbeError(f"expected JSON object: {path}")
    return value


def _binding(path: Path) -> dict[str, str]:
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": file_sha256(path)}


def _validate_binding(name: str, value: Any) -> None:
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise ProbeError(f"invalid binding: {name}")
    path = Path(value["path"])
    if not path.is_absolute() or not path.is_file() or file_sha256(path) != value["sha256"]:
        raise ProbeError(f"bound input changed: {name}")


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


def _resolve_bound(base: Path, record: Mapping[str, Any], label: str) -> Path:
    path = (base / str(record.get("path", ""))).resolve()
    if not path.is_file() or file_sha256(path) != record.get("sha256"):
        raise ProbeError(f"protocol binding changed: {label}")
    return path


def validate_protocol(path: Path) -> dict[str, Any]:
    protocol = _read(path)
    if protocol.get("schema") != "counterfactual-native-parity-probe/v2/proposal":
        raise ProbeError("wrong protocol schema")
    if any(protocol.get(key) is not False for key in ("quality_certified", "promotion_allowed", "network_allowed")):
        raise ProbeError("protocol safety flags changed")
    inventory = protocol.get("inventory")
    if not isinstance(inventory, dict):
        raise ProbeError("protocol forward inventory changed")
    events = inventory.get("events")
    if (
        inventory.get("scored_teacher_forwards") != 20
        or inventory.get("prefix_preparation_forwards") != 5
        or inventory.get("total_model_forwards") != EXPECTED_CALLS
        or not isinstance(events, list)
        or len(events) != EXPECTED_CALLS
        or [event.get("index") for event in events] != list(range(1, EXPECTED_CALLS + 1))
        or len({event.get("event_id") for event in events}) != EXPECTED_CALLS
    ):
        raise ProbeError("protocol forward inventory changed")
    seen: set[str] = set()
    for event in events:
        dependency = event.get("dependency")
        if dependency is not None and dependency not in seen:
            raise ProbeError("protocol event dependency is not satisfied")
        seen.add(str(event["event_id"]))
    expected_signatures: list[tuple[Any, ...]] = [("prep-C-shared", "prefix-preparation", "C+D", None, None, None)]
    for teacher, repeat, paths in EXPECTED_UNIT_ORDER:
        for path_name in paths:
            if path_name == "B":
                prep_id = f"prep-B-{teacher}-r{repeat}"
                expected_signatures.append((prep_id, "prefix-preparation", "B", teacher, repeat, None))
                dependency = prep_id
            elif path_name == "E":
                dependency = f"score-A-{teacher}-r{repeat}"
            elif path_name in {"C", "D"}:
                dependency = "prep-C-shared"
            else:
                dependency = None
            expected_signatures.append((f"score-{path_name}-{teacher}-r{repeat}", "teacher-score", path_name, teacher, repeat, dependency))
    observed_signatures = [(event["event_id"], event["kind"], event["path"], event["teacher"], event["repeat"], event.get("dependency")) for event in events]
    if observed_signatures != expected_signatures:
        raise ProbeError("protocol physical event schedule changed")
    observed_order = tuple((unit["teacher"], unit["repeat"], tuple(unit["path_order"])) for unit in protocol["ordering"]["unit_order"])
    if observed_order != EXPECTED_UNIT_ORDER:
        raise ProbeError("protocol balanced unit order changed")
    base = path.resolve().parent
    bindings = protocol.get("bindings")
    if not isinstance(bindings, dict):
        raise ProbeError("protocol bindings missing")
    resolved = {name: _resolve_bound(base, record, name) for name, record in bindings.items()}
    rows = [json.loads(line) for line in resolved["finalized_raw_rows"].read_text().splitlines()]
    by_key = {(row["case_id"], row["variant"], row["arm"]): row for row in rows}
    ranked = []
    for (case_id, variant, arm), split in by_key.items():
        if arm != "split_native":
            continue
        full = by_key[(case_id, variant, "full_native")]
        delta = max(
            abs(a - b)
            for teacher in ("original", "counterfactual")
            for a, b in zip(
                split["teacher_scores"][teacher]["token_logps"],
                full["teacher_scores"][teacher]["token_logps"],
                strict=True,
            )
        )
        ranked.append((delta, case_id, 0 if variant == "original" else 1, variant))
    selected = sorted(ranked, key=lambda item: (-item[0], item[1], item[2]))[0]
    selection = protocol["selection"]
    if (
        selected[0] != selection["observed_selection_metric"]
        or selected[1] != selection["selected_case_id"]
        or selected[3] != selection["selected_variant"]
    ):
        raise ProbeError("post-result selection does not recompute")
    tokenization = _read(resolved["tokenization_v1"])
    case = next((item for item in tokenization["cases"] if item["case_id"] == selection["selected_case_id"]), None)
    if case is None:
        raise ProbeError("selected case missing from tokenization")
    target = case["geometry"][selection["selected_variant"]]["target"]
    tokens = protocol["tokens"]
    if (
        tokens["primary_eos_id"] != PRIMARY_EOS_ID
        or tokens["prefix_count"] != target["prefix_token_count"]
        or tokens["prefix_ids_sha256"] != target["prefix_ids_sha256"]
        or tokens["target_geometry_sha256"] != target["geometry_sha256"]
        or tokens["suffix_count"] != case["suffix"]["count"]
        or tokens["suffix_ids_sha256"] != case["suffix"]["sha256"]
    ):
        raise ProbeError("protocol token geometry changed")
    for teacher in ("original", "counterfactual"):
        expected_gold = case["gold"][teacher]
        observed_gold = tokens["teachers"][teacher]
        if (
            observed_gold["content_ids"] != expected_gold["content_ids"]
            or observed_gold["content_count"] != expected_gold["content_count"]
            or observed_gold["content_sha256"] != expected_gold["content_sha256"]
            or observed_gold["labels"] != [*expected_gold["content_ids"], PRIMARY_EOS_ID]
        ):
            raise ProbeError("protocol teacher tokens changed")
    gates = protocol["descriptive_reference_gates"]
    if gates != {"max_preference_D_delta": 0.02, "max_token_logp_abs": 0.01, "qualification_effect": None, "retained_unchanged": True}:
        raise ProbeError("descriptive reference gates changed")
    release = _read(resolved["kernel_probe_release"])
    kernel_review = _read(resolved["kernel_probe_review"])
    if not (
        kernel_review.get("schema") == "cache-alignment-kernel-probe-independent-review/v1"
        and kernel_review.get("independent_review") is True
        and kernel_review.get("evaluation_valid") is True
        and kernel_review.get("all_bound_processes_exited") is True
        and kernel_review.get("quality_certified") is False
        and kernel_review.get("promotion_allowed") is False
    ):
        raise ProbeError("kernel-probe independent review is invalid")
    if not (
        release.get("schema") == "cache-alignment-kernel-probe-experiment-release/v1"
        and release.get("evaluated") is True
        and release.get("independent_review") is True
        and release.get("experiment_process_exited") is True
        and release.get("evaluation_valid") is True
        and release.get("quality_certified") is False
        and release.get("promotion_allowed") is False
        and release.get("review", {}).get("sha256") == bindings["kernel_probe_review"]["sha256"]
    ):
        raise ProbeError("kernel-probe release is not a completed prerequisite")
    return protocol


def _environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers")},
    }


def prepare_plan(protocol_path: Path, protocol_review: Path, plan_path: Path) -> dict[str, Any]:
    protocol = validate_protocol(protocol_path)
    review = _read(protocol_review)
    protocol_hash = file_sha256(protocol_path)
    if not (
        review.get("schema") == PROTOCOL_REVIEW_SCHEMA
        and review.get("decision") == "approved"
        and review.get("independent_review") is True
        and review.get("protocol_sha256") == protocol_hash
    ):
        raise ProbeError("independent protocol review missing")
    here = Path(__file__).resolve().parent
    parent = here.parent
    runtime_plan = _read(parent / "runtime-plan-v2.json")
    training_config = _read(Path(runtime_plan["config_path"]))
    model_spec = training_config["models"]["phi3"]
    artifacts = model_spec["artifact_manifest"]
    model_root = Path(model_spec["path"])
    artifact_files = {
        entry["path"]: {"path": str((model_root / entry["path"]).resolve()), "sha256": entry["sha256"], "bytes": entry["bytes"]}
        for entry in artifacts["files"]
    }
    for name, record in artifact_files.items():
        path = Path(record["path"])
        if path.stat().st_size != record["bytes"] or file_sha256(path) != record["sha256"]:
            raise ProbeError(f"model artifact changed: {name}")
    bindings = {
        "protocol": _binding(protocol_path),
        "protocol_review": _binding(protocol_review),
        "PLAN.md": _binding(here / "PLAN.md"),
        "runner.py": _binding(here / "runner.py"),
        "test_runner.py": _binding(here / "test_runner.py"),
        "runtime_cache.py": _binding(parent / "runtime_cache.py"),
        "runtime_plan_v2": _binding(parent / "runtime-plan-v2.json"),
        "training_config": _binding(Path(runtime_plan["config_path"])),
        "training_manifest": _binding(Path(runtime_plan["manifest_path"])),
    }
    lock = Path(protocol["resource_and_safety"]["shared_lock"])
    if not lock.is_absolute():
        lock = (here / lock).resolve(strict=True)
    stat = lock.stat()
    plan: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "quality_certified": False,
        "promotion_allowed": False,
        "network_allowed": False,
        "protocol_path": bindings["protocol"]["path"],
        "bindings": bindings,
        "model_spec": model_spec,
        "model_artifact_files": artifact_files,
        "environment": _environment(),
        "runtime": protocol["runtime"],
        "limits": {"resident_bytes": RESIDENT_LIMIT, "spool_bytes": SPOOL_LIMIT, "disk_bytes": DISK_REQUIRED},
        "lock": {"path": str(lock), "device": stat.st_dev, "inode": stat.st_ino},
    }
    plan["plan_sha256"] = canonical_sha256(plan)
    _write_new(plan_path, plan)
    return plan


def validate_plan(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    plan = _read(path)
    unsigned = dict(plan)
    recorded = unsigned.pop("plan_sha256", None)
    if plan.get("schema") != PLAN_SCHEMA or recorded != canonical_sha256(unsigned):
        raise ProbeError("plan digest changed")
    if any(plan.get(key) is not False for key in ("quality_certified", "promotion_allowed", "network_allowed")):
        raise ProbeError("plan safety flags changed")
    for name, record in plan["bindings"].items():
        _validate_binding(name, record)
    if plan["environment"] != _environment():
        raise ProbeError("runtime environment changed")
    protocol = validate_protocol(Path(plan["protocol_path"]))
    if plan["runtime"] != protocol["runtime"]:
        raise ProbeError("runtime settings changed")
    training_config = _read(Path(plan["bindings"]["training_config"]["path"]))
    if plan["model_spec"] != training_config["models"]["phi3"]:
        raise ProbeError("bound Phi model specification changed")
    expected_artifacts = {
        entry["path"]: {
            "path": str((Path(plan["model_spec"]["path"]) / entry["path"]).resolve()),
            "sha256": entry["sha256"],
            "bytes": entry["bytes"],
        }
        for entry in plan["model_spec"]["artifact_manifest"]["files"]
    }
    if plan["model_artifact_files"] != expected_artifacts:
        raise ProbeError("model artifact inventory changed")
    for name, record in plan["model_artifact_files"].items():
        path_value = Path(record["path"])
        if path_value.stat().st_size != record["bytes"] or file_sha256(path_value) != record["sha256"]:
            raise ProbeError(f"model artifact changed: {name}")
    return plan, protocol


def validate_launch_review(plan: Mapping[str, Any], path: Path) -> None:
    review = _read(path)
    expected = {name: value["sha256"] for name, value in plan["bindings"].items()}
    if not (
        review.get("schema") == REVIEW_SCHEMA
        and review.get("decision") == "approved"
        and review.get("independent_review") is True
        and review.get("plan_sha256") == plan["plan_sha256"]
        and review.get("reviewed_binding_sha256") == expected
    ):
        raise ProbeError("launch review does not approve this plan")


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProbeError(f"cannot load {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _cpu_tensor_digest(torch: Any, cpu: Any) -> str:
    header = json.dumps({"shape": list(cpu.shape), "dtype": str(cpu.dtype)}, sort_keys=True).encode()
    raw = cpu.view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(header + b"\0" + raw).hexdigest()


def _tensor_digest(torch: Any, tensor: Any) -> str:
    return _cpu_tensor_digest(torch, tensor.detach().to("cpu").contiguous())


def _tensor_record(torch: Any, tensor: Any) -> dict[str, Any]:
    cpu = tensor.detach().to("cpu").contiguous()
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "data_ptr": tensor.data_ptr(),
        "storage_offset": tensor.storage_offset(),
        "sha256": _cpu_tensor_digest(torch, cpu),
        "fp32_norm": float(torch.linalg.vector_norm(cpu.float())),
        "finite": bool(torch.isfinite(cpu).all()),
    }


def _cache_pairs(cache: Any) -> list[tuple[Any, Any]]:
    return [(key, value) for key, value in cache.to_legacy_cache()]


def _prefix_records(torch: Any, cache: Any, length: int) -> list[dict[str, Any]]:
    records = []
    for index, (key, value) in enumerate(_cache_pairs(cache)):
        layer = cache.layers[index]
        records.append({"layer": index, "layer_class": f"{type(layer).__module__}.{type(layer).__qualname__}", "key": _tensor_record(torch, key[..., :length, :]), "value": _tensor_record(torch, value[..., :length, :])})
    return records


def _clone_prefix(torch: Any, cache: Any, length: int) -> tuple[tuple[Any, Any], ...]:
    return tuple(
        (
            key[..., :length, :].detach().to("cpu").contiguous().clone(),
            value[..., :length, :].detach().to("cpu").contiguous().clone(),
        )
        for key, value in _cache_pairs(cache)
    )


def _compare_pairs(torch: Any, left: Sequence[tuple[Any, Any]], right: Sequence[tuple[Any, Any]]) -> dict[str, Any]:
    if len(left) != len(right):
        raise ProbeError("prefix layer count differs")
    layers = []
    bitwise = True
    for index, ((lk, lv), (rk, rv)) in enumerate(zip(left, right, strict=True)):
        values = []
        for a, b in ((lk, rk), (lv, rv)):
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ProbeError("prefix geometry differs")
            a_cpu = a.detach().cpu().contiguous()
            b_cpu = b.detach().cpu().contiguous()
            bitwise = bitwise and torch.equal(a_cpu.view(torch.uint8), b_cpu.view(torch.uint8))
            delta = a_cpu.float() - b_cpu.float()
            values.append({"max_abs": float(delta.abs().max()), "rms": float(torch.sqrt(torch.mean(delta * delta)))})
        layers.append({"layer": index, "key": values[0], "value": values[1]})
    return {"bitwise_equal": bitwise, "layers": layers}


class MemoryLedger:
    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.live: dict[str, int] = {}
        self.peak = 0

    def allocate(self, name: str, size: int) -> None:
        if name in self.live or sum(self.live.values()) + size > self.limit:
            raise ProbeError("resident cache budget exceeded before allocation")
        self.live[name] = size
        self.peak = max(self.peak, sum(self.live.values()))

    def release(self, name: str) -> None:
        self.live.pop(name, None)

    def require_live(self, expected: Mapping[str, int]) -> None:
        if self.live != dict(expected):
            raise ProbeError(f"resident cache ledger did not drain: {self.live}")


class ForwardCapture:
    def __init__(self, torch: Any, model: Any) -> None:
        self.torch = torch
        self.top: dict[str, Any] = {}
        self.layers: list[dict[str, Any]] = []
        self.raw_masks: list[Any] = []
        self.handles = [model.register_forward_pre_hook(self._top, with_kwargs=True)]
        self.handles.extend(
            layer.register_forward_pre_hook(self._layer, with_kwargs=True)
            for layer in model.model.layers
        )

    def _top(self, _module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self.top = {"external_attention_mask": None if kwargs.get("attention_mask") is None else _tensor_record(self.torch, kwargs["attention_mask"]), "external_position_ids": None if kwargs.get("position_ids") is None else _tensor_record(self.torch, kwargs["position_ids"]), "external_cache_position": None if kwargs.get("cache_position") is None else _tensor_record(self.torch, kwargs["cache_position"])}

    def _layer(self, _module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self.raw_masks.append(kwargs.get("attention_mask"))
        self.layers.append({name: (None if kwargs.get(name) is None else {**_tensor_record(self.torch, kwargs[name]), "values": kwargs[name].detach().cpu().tolist() if name in {"position_ids", "cache_position"} else None}) for name in ("position_ids", "cache_position", "attention_mask")})

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def _forward(torch: Any, model: Any, ids: Sequence[int], cache: Any | None, keep: int) -> tuple[Any, dict[str, Any]]:
    capture = ForwardCapture(torch, model)
    start = 0 if cache is None else int(cache.get_seq_length())
    parameter = next(model.parameters())
    input_tensor = torch.tensor([list(ids)], dtype=torch.long, device=parameter.device)
    cache_class_before = None if cache is None else f"{type(cache).__module__}.{type(cache).__qualname__}"
    kwargs = {"input_ids": input_tensor, "use_cache": True, "return_dict": True, "logits_to_keep": keep}
    if cache is not None:
        kwargs["past_key_values"] = cache
    try:
        with torch.no_grad():
            output = model(**kwargs)
    finally:
        capture.close()
    expected_positions = list(range(start, start + len(ids)))
    if len(capture.layers) != len(model.model.layers):
        raise ProbeError("did not observe every decoder layer")
    position_digests = set()
    mask_digests = set()
    window = getattr(model.config, "sliding_window", None)
    for layer, raw_mask in zip(capture.layers, capture.raw_masks, strict=True):
        if layer["position_ids"]["values"] != [expected_positions] or layer["cache_position"]["values"] != expected_positions:
            raise ProbeError("automatic position evidence differs from cache length")
        position_digests.add((layer["position_ids"]["sha256"], layer["cache_position"]["sha256"]))
        mask = layer["attention_mask"]
        if mask is None or mask["shape"][-2:] != [len(ids), start + len(ids)]:
            raise ProbeError("derived attention mask shape changed")
        if raw_mask is None:
            raise ProbeError("decoder layer did not receive a derived mask")
        observed = raw_mask.detach().float().cpu()[0, 0]
        query = torch.arange(len(ids))[:, None]
        keys = torch.arange(start + len(ids))[None, :]
        absolute_query = start + query
        allowed = keys <= absolute_query
        if isinstance(window, int) and window > 0:
            allowed &= keys > absolute_query - window
        if not torch.all(observed[allowed] == 0) or not torch.all(observed[~allowed] < 0):
            raise ProbeError("derived attention mask values are not causal")
        mask_digests.add(mask["sha256"])
    if len(position_digests) != 1 or len(mask_digests) != 1:
        raise ProbeError("decoder layers received different positions or masks")
    returned_cache = output.past_key_values
    return output, {
        "input": _tensor_record(torch, input_tensor),
        "model_parameter_dtype": str(parameter.dtype),
        "model_parameter_device": str(parameter.device),
        "autocast_enabled": bool(torch.is_autocast_enabled()),
        "autocast_device_enabled": bool(torch.is_autocast_enabled(parameter.device.type)),
        "cache_class_before": cache_class_before,
        "cache_class_after": f"{type(returned_cache).__module__}.{type(returned_cache).__qualname__}",
        "cache_object_id_before": None if cache is None else id(cache),
        "cache_object_id_after": id(returned_cache),
        "cache_length_before": start,
        "cache_length_after": int(returned_cache.get_seq_length()),
        "external": capture.top,
        "derived_layers": capture.layers,
        "expected_absolute_positions": expected_positions,
    }


def _save_logits(torch: Any, path: Path, logits: Any) -> dict[str, Any]:
    cpu = logits.detach().float().cpu().contiguous()
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(cpu, temporary)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)
    return {"path": str(path.resolve()), "sha256": file_sha256(path), "shape": list(cpu.shape), "dtype": str(cpu.dtype)}


def _score_delta(left: Mapping[str, Any], right: Mapping[str, Any], name: str) -> dict[str, Any]:
    left_logps = left["token_logps"]
    right_logps = right["token_logps"]
    if len(left_logps) != len(right_logps):
        raise ProbeError(f"score comparison token count differs: {name}")
    deltas = [float(a) - float(b) for a, b in zip(left_logps, right_logps, strict=True)]
    return {
        "name": name,
        "left_event_id": left["event_id"],
        "right_event_id": right["event_id"],
        "token_logp_deltas": deltas,
        "max_token_logp_abs": max(abs(value) for value in deltas),
        "mean_logp_delta": float(left["mean_logp"]) - float(right["mean_logp"]),
    }


def _cpu_logp_aggregate(logps: Any) -> tuple[list[float], float, float]:
    values = [float(value) for value in logps.detach().cpu()]
    if not values:
        raise ProbeError("teacher score has no selected log probabilities")
    total = math.fsum(values)
    return values, total, total / len(values)


def _require_returned_cache_identity(supplied: Any | None, returned: Any) -> None:
    if supplied is not None and returned is not supplied:
        raise ProbeError("cached forward returned a different cache object")


def _recompute_saved_scores(torch: Any, records: Sequence[Mapping[str, Any]]) -> tuple[dict[tuple[str, str, int], dict[str, Any]], float]:
    recomputed: dict[tuple[str, str, int], dict[str, Any]] = {}
    maximum_recorded_delta = 0.0
    for record in records:
        if record.get("path") not in {"A", "B", "C", "D", "E"}:
            continue
        logit_record = record["logits"]
        path = Path(logit_record["path"])
        if file_sha256(path) != logit_record["sha256"]:
            raise ProbeError("saved logit artifact changed before scoring")
        logits = torch.load(path, map_location="cpu", weights_only=True)
        if list(logits.shape) != logit_record["shape"] or str(logits.dtype) != "torch.float32":
            raise ProbeError("saved logit artifact metadata changed")
        labels = torch.tensor(record["labels"], dtype=torch.long)
        logps = torch.log_softmax(logits.float(), dim=-1).gather(-1, labels[:, None])[:, 0]
        values = [float(value) for value in logps]
        if not all(math.isfinite(value) and value <= 1e-7 for value in values):
            raise ProbeError("saved logits produced invalid token log probabilities")
        maximum_recorded_delta = max(maximum_recorded_delta, max(abs(a - b) for a, b in zip(values, record["token_logps"], strict=True)))
        key = (record["path"], record["teacher"], record["repeat"])
        recomputed[key] = {
            **dict(record),
            "token_logps": values,
            "sum_logp": float(logps.double().sum()),
            "mean_logp": float(logps.double().mean()),
        }
        del logits, logps
    return recomputed, maximum_recorded_delta


def _score_call(torch: Any, model: Any, *, event: Mapping[str, Any], path_name: str, input_ids: Sequence[int], labels: Sequence[int], cache: Any | None, prefix_length: int, logits_dir: Path, constructor: Mapping[str, Any], parent_id: str | None, parent_output_cache_object_id: int | None = None) -> tuple[dict[str, Any], Any]:
    before = None if cache is None else _prefix_records(torch, cache, prefix_length)
    cache_id = None if cache is None else f"cache-{id(cache)}-{uuid.uuid4().hex}"
    output, forward = _forward(torch, model, input_ids, cache, len(labels))
    _require_returned_cache_identity(cache, output.past_key_values)
    logits = output.logits[:, -len(labels):, :].float()[0]
    label_tensor = torch.tensor(list(labels), dtype=torch.long, device=logits.device)
    logps = torch.log_softmax(logits, dim=-1).gather(-1, label_tensor[:, None])[:, 0]
    token_logps, sum_logp, mean_logp = _cpu_logp_aggregate(logps)
    logit_record = _save_logits(torch, logits_dir / f"{event['event_id']}.pt", logits)
    after = None if cache is None else _prefix_records(torch, output.past_key_values, prefix_length)
    output_prefix = _prefix_records(torch, output.past_key_values, prefix_length)
    if before is not None and after is not None and any(a[part]["sha256"] != b[part]["sha256"] for a, b in zip(before, after, strict=True) for part in ("key", "value")):
        raise ProbeError("cache prefix mutated during suffix growth")
    record = {"event_id": event["event_id"], "path": path_name, "teacher": event["teacher"], "repeat": event["repeat"], "instance_id": f"forward-{uuid.uuid4().hex}", "input_ids": list(input_ids), "input_sha256": canonical_sha256(list(input_ids)), "labels": list(labels), "logits": logit_record, "selected_token_logits": [float(logits[i, token]) for i, token in enumerate(labels)], "token_logps": token_logps, "sum_logp": sum_logp, "mean_logp": mean_logp, "cache_id": cache_id, "cache_object_id": None if cache is None else id(cache), "output_cache_object_id": id(output.past_key_values), "parent_cache_id": parent_id, "parent_output_cache_object_id": parent_output_cache_object_id, "cache_constructor": dict(constructor), "cache_before": before, "cache_after": after, "output_prefix": output_prefix, "forward": forward}
    return record, output.past_key_values


def execute_probe(model: Any, protocol: Mapping[str, Any], cache_module: ModuleType, output: Path, torch: Any) -> dict[str, Any]:
    model_device_type = next(model.parameters()).device.type
    tokens = protocol["tokens"]
    prefix = tokens.get("prefix_ids")
    suffix = tokens.get("suffix_ids")
    if not isinstance(prefix, list) or not isinstance(suffix, list):
        tokenization = _read((Path(protocol["_protocol_path"]).parent / protocol["bindings"]["tokenization_v1"]["path"]).resolve())
        case = next(item for item in tokenization["cases"] if item["case_id"] == protocol["selection"]["selected_case_id"])
        prefix = case["geometry"][protocol["selection"]["selected_variant"]]["target"]["prefix_ids"]
        suffix = case["suffix"]["ids"]
    prefix_length = len(prefix)
    event_map = {event["event_id"]: event for event in protocol["inventory"]["events"]}
    predicted_logits_bytes = sum(
        (len(tokens["teachers"][event["teacher"]]["content_ids"]) + 1) * int(model.config.vocab_size) * 4
        for event in event_map.values()
        if event["kind"] == "teacher-score"
    )
    if predicted_logits_bytes > protocol["resource_and_safety"]["spool_bytes"]:
        raise ProbeError("predicted full-vocabulary logit spool exceeds limit")
    logits_dir = output / "logits"
    logits_dir.mkdir(parents=True)
    event_log = output / "raw-forward-records.jsonl"
    ledger = MemoryLedger(protocol["resource_and_safety"]["cache_bytes"])
    prefix_bytes = int(protocol["memory_lifecycle"]["prefix_bytes"])
    comparison_workspace = math.ceil(4 * prefix_bytes / len(model.model.layers))
    ledger.allocate("comparison-workspace-reserve", comparison_workspace)
    comparisons: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []

    prep = event_map["prep-C-shared"]
    ledger.allocate("prep-C-live", prefix_bytes)
    shared_output, shared_forward = _forward(torch, model, prefix, None, 1)
    shared_pairs_live = _cache_pairs(shared_output.past_key_values)
    actual_prefix_bytes = sum(
        tensor.numel() * tensor.element_size()
        for pair in shared_pairs_live
        for tensor in pair
    )
    if actual_prefix_bytes != prefix_bytes:
        raise ProbeError("actual prefix K/V bytes differ from protocol")
    ledger.allocate("shared-artifact", prefix_bytes)
    artifact = cache_module.CacheArtifact.from_pairs(shared_pairs_live, artifact_id="native-parity-shared-C-D", provenance={"case_id": protocol["selection"]["selected_case_id"], "variant": protocol["selection"]["selected_variant"], "kind": "split_native", "target_identity": cache_module.TARGET_IDENTITY, "geometry_sha256": tokens["target_geometry_sha256"], "prefix_ids_sha256": tokens["prefix_ids_sha256"], "derivation": {"method": "native-prefill-kv", "model_artifacts_sha256": protocol.get("model_artifacts_sha256", "0" * 64)}})
    artifact_descriptor = artifact.descriptor
    shared_pairs = tuple((key, value) for key, value in artifact._pairs)
    comparisons.append({"name": "shared-prefill-vs-CPU-artifact", "cpu_roundtrip": True, **_compare_pairs(torch, shared_pairs_live, shared_pairs)})
    prep_record = {"event_id": prep["event_id"], "kind": "prefix-preparation", "instance_id": f"forward-{uuid.uuid4().hex}", "cache_object_id": id(shared_output.past_key_values), "input_ids": prefix, "forward": shared_forward, "prefix": _prefix_records(torch, shared_output.past_key_values, prefix_length)}
    records.append(prep_record)
    with event_log.open("a") as stream:
        stream.write(json.dumps(prep_record, allow_nan=False) + "\n")
    del shared_output, shared_pairs_live
    ledger.release("prep-C-live")

    pending_a: dict[tuple[str, int], tuple[str, int, tuple[tuple[Any, Any], ...]]] = {}
    pending_b: dict[tuple[str, int], tuple[tuple[Any, Any], ...]] = {}
    live_b: dict[tuple[str, int], tuple[str, Any]] = {}
    e_consumed: set[tuple[str, int]] = set()
    ab_compared: set[tuple[str, int]] = set()
    for event in protocol["inventory"]["events"][1:]:
        event_id = event["event_id"]
        if event["kind"] == "prefix-preparation":
            key = (event["teacher"], event["repeat"])
            ledger.allocate(f"live-B-{key}", prefix_bytes)
            result, trace = _forward(torch, model, prefix, None, 1)
            if key in pending_a:
                comparisons.append({"name": f"A-vs-B-prefix-{key[0]}-r{key[1]}", **_compare_pairs(torch, pending_a[key][2], _cache_pairs(result.past_key_values))})
                ab_compared.add(key)
                if key in e_consumed:
                    pending_a.pop(key)
                    ledger.release(f"pending-A-{key}")
            else:
                ledger.allocate(f"pending-B-{key}", prefix_bytes)
                pending_b[key] = _clone_prefix(torch, result.past_key_values, prefix_length)
            prep_row = {"event_id": event_id, "kind": "prefix-preparation", "instance_id": f"forward-{uuid.uuid4().hex}", "cache_object_id": id(result.past_key_values), "input_ids": prefix, "forward": trace, "prefix": _prefix_records(torch, result.past_key_values, prefix_length)}
            records.append(prep_row)
            with event_log.open("a") as stream:
                stream.write(json.dumps(prep_row, allow_nan=False) + "\n")
            live_b[key] = (f"live:{id(result.past_key_values)}", result.past_key_values)
            del result
            continue
        teacher, repeat, path_name = event["teacher"], event["repeat"], event["path"]
        key = (teacher, repeat)
        content = tokens["teachers"][teacher]["content_ids"]
        labels = [*content, PRIMARY_EOS_ID]
        score_input = [*prefix, *suffix, *content] if path_name == "A" else [*suffix, *content]
        cache = None
        constructor: dict[str, Any] = {"kind": "none"}
        parent_id = None
        parent_output_cache_object_id = None
        constructor_inputs = None
        if path_name == "B":
            marker, cache = live_b.pop(key)
            parent_id = marker
            constructor = {"kind": "live-native-prefill", "config_sha256": canonical_sha256(model.config.to_dict()), "prep_cache_object_id": id(cache)}
        elif path_name == "C":
            ledger.allocate(f"clone-C-{teacher}-{repeat}", prefix_bytes)
            ledger.allocate(f"constructor-copy-C-{teacher}-{repeat}", prefix_bytes)
            fresh_id, cache = artifact.new_cache(device=next(model.parameters()).device)
            ledger.release(f"constructor-copy-C-{teacher}-{repeat}")
            parent_id = artifact.descriptor["artifact_id"]
            module_file = getattr(cache_module, "__file__", None)
            if not isinstance(module_file, str):
                raise ProbeError("runtime cache module has no source path")
            constructor = {"kind": "CacheArtifact.new_cache", "fresh_id": fresh_id, "runtime_cache_sha256": file_sha256(Path(module_file))}
            comparisons.append({"name": f"C-vs-shared-input-{teacher}-r{repeat}", "C_D_identity_component": True, **_compare_pairs(torch, _cache_pairs(cache), shared_pairs)})
        elif path_name == "D":
            ledger.allocate(f"clone-D-{teacher}-{repeat}", prefix_bytes)
            ledger.allocate(f"constructor-copy-D-{teacher}-{repeat}", prefix_bytes)
            constructor_inputs = [(key.to(device=next(model.parameters()).device, copy=True), value.to(device=next(model.parameters()).device, copy=True)) for key, value in shared_pairs]
            cache = cache_module.DynamicCache(ddp_cache_data=constructor_inputs, config=model.config)
            parent_id = artifact.descriptor["artifact_id"]
            constructor = {"kind": "DynamicCache(ddp_cache_data,config)", "config_sha256": canonical_sha256(model.config.to_dict())}
            comparisons.append({"name": f"D-vs-shared-input-{teacher}-r{repeat}", "C_D_identity_component": True, **_compare_pairs(torch, _cache_pairs(cache), shared_pairs)})
        elif path_name == "E":
            marker, parent_output_cache_object_id, pairs = pending_a[key]
            ledger.allocate(f"clone-E-{teacher}-{repeat}", prefix_bytes)
            ledger.allocate(f"constructor-copy-E-{teacher}-{repeat}", prefix_bytes)
            constructor_inputs = [(key.to(device=next(model.parameters()).device, copy=True), value.to(device=next(model.parameters()).device, copy=True)) for key, value in pairs]
            cache = cache_module.DynamicCache(ddp_cache_data=constructor_inputs, config=model.config)
            del pairs
            parent_id = marker
            constructor = {"kind": "full-derived-prefix", "config_sha256": canonical_sha256(model.config.to_dict()), "parent_a_forward_instance_id": marker, "parent_a_output_cache_object_id": parent_output_cache_object_id}
        if path_name == "A":
            full_bytes = math.ceil(prefix_bytes * len(score_input) / prefix_length)
            ledger.allocate(f"live-A-{key}", full_bytes)
        else:
            growth = math.ceil(prefix_bytes * (len(score_input) / prefix_length))
            ledger.allocate(f"updated-cache-{path_name}-{key}", prefix_bytes + growth)
        row, final_cache = _score_call(torch, model, event=event, path_name=path_name, input_ids=score_input, labels=labels, cache=cache, prefix_length=prefix_length, logits_dir=logits_dir, constructor=constructor, parent_id=parent_id, parent_output_cache_object_id=parent_output_cache_object_id)
        if path_name == "B":
            ledger.release(f"live-B-{key}")
        elif path_name in {"C", "D", "E"}:
            ledger.release(f"clone-{path_name}-{teacher}-{repeat}")
        if constructor_inputs is not None:
            constructor_inputs.clear()
            constructor_inputs = None
            ledger.release(f"constructor-copy-{path_name}-{teacher}-{repeat}")
        if path_name == "B" and row["cache_object_id"] != row["cache_constructor"]["prep_cache_object_id"]:
            raise ProbeError("live B score did not consume its preparation cache object")
        records.append(row)
        with event_log.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if path_name == "A":
            ledger.allocate(f"pending-A-{key}", prefix_bytes)
            a_pairs = _clone_prefix(torch, final_cache, prefix_length)
            pending_a[key] = (row["instance_id"], row["output_cache_object_id"], a_pairs)
            if key in pending_b:
                comparisons.append({"name": f"A-vs-B-prefix-{teacher}-r{repeat}", **_compare_pairs(torch, a_pairs, pending_b.pop(key))})
                ledger.release(f"pending-B-{key}")
                ab_compared.add(key)
            del a_pairs
            ledger.release(f"live-A-{key}")
        if path_name == "E":
            e_consumed.add(key)
            if key in ab_compared:
                pending_a.pop(key)
                ledger.release(f"pending-A-{key}")
        if path_name == "B":
            b_pairs = pending_b.get(key)
            temporary_b = b_pairs is None
            if b_pairs is None:
                ledger.allocate(f"temporary-B-{key}", prefix_bytes)
                b_pairs = _clone_prefix(torch, cache, prefix_length)
            comparisons.append({"name": f"B-vs-C-prefix-{teacher}-r{repeat}", "attribution_conditional": True, **_compare_pairs(torch, b_pairs, shared_pairs)})
            del b_pairs
            if temporary_b:
                ledger.release(f"temporary-B-{key}")
        if path_name != "A":
            ledger.release(f"updated-cache-{path_name}-{key}")
        del cache, final_cache
        if model_device_type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
    if len(records) != EXPECTED_CALLS or pending_a or pending_b or live_b or len(ab_compared) != 4:
        raise ProbeError("physical call inventory or pending cache lifecycle changed")
    instance_ids = [record["instance_id"] for record in records]
    if len(set(instance_ids)) != EXPECTED_CALLS:
        raise ProbeError("forward instance IDs are not unique")
    scored, recorded_vs_recomputed_max_abs = _recompute_saved_scores(torch, records)
    if len(scored) != 20:
        raise ProbeError("scored row inventory changed")
    score_comparisons = []
    for teacher in ("original", "counterfactual"):
        for path_name in "ABCDE":
            score_comparisons.append(_score_delta(scored[(path_name, teacher, 1)], scored[(path_name, teacher, 2)], f"repeat-{path_name}-{teacher}"))
        for repeat in (1, 2):
            for left, right in (("A", "B"), ("B", "C"), ("C", "D"), ("A", "E")):
                score_comparisons.append(_score_delta(scored[(left, teacher, repeat)], scored[(right, teacher, repeat)], f"{left}-vs-{right}-{teacher}-r{repeat}"))
    ab_token_max = max(item["max_token_logp_abs"] for item in score_comparisons if item["name"].startswith("A-vs-B"))
    preference_deltas = []
    for repeat in (1, 2):
        full_preference = scored[("A", "original", repeat)]["mean_logp"] - scored[("A", "counterfactual", repeat)]["mean_logp"]
        split_preference = scored[("B", "original", repeat)]["mean_logp"] - scored[("B", "counterfactual", repeat)]["mean_logp"]
        preference_deltas.append(float(split_preference - full_preference))
    logits_bytes = sum(path.stat().st_size for path in logits_dir.iterdir())
    if logits_bytes > protocol["resource_and_safety"]["spool_bytes"]:
        raise ProbeError("logit spool exceeds limit")
    prefix_evidence = {
        "schema": "counterfactual-native-parity-prefix-evidence/v1",
        "shared_artifact": artifact_descriptor,
        "preparations": [{key: record[key] for key in ("event_id", "instance_id", "input_ids", "forward", "prefix") if key in record} | ({"cache_object_id": record["cache_object_id"]} if "cache_object_id" in record else {}) for record in records if record.get("kind") == "prefix-preparation"],
        "scored_caches": [{key: record[key] for key in ("event_id", "instance_id", "path", "cache_id", "cache_object_id", "output_cache_object_id", "parent_cache_id", "parent_output_cache_object_id", "cache_constructor", "cache_before", "cache_after", "output_prefix")} for record in records if record.get("path") in {"A", "B", "C", "D", "E"}],
        "comparisons": comparisons,
        "input_variance_confounds": [item["name"] for item in comparisons if item["name"].startswith("B-vs-C") and not item["bitwise_equal"]],
    }
    _write_new(output / "prefix-kv-evidence.json", prefix_evidence)
    total_spool = logits_bytes + (output / "prefix-kv-evidence.json").stat().st_size + event_log.stat().st_size
    if total_spool > protocol["resource_and_safety"]["spool_bytes"]:
        raise ProbeError("evidence spool exceeds limit")
    ledger.release("comparison-workspace-reserve")
    ledger.require_live({"shared-artifact": prefix_bytes})
    del shared_pairs, artifact
    ledger.release("shared-artifact")
    ledger.require_live({})
    report = {"schema": "counterfactual-native-parity-result/v1", "physical_calls": len(records), "scored_calls": 20, "prefix_comparisons": comparisons, "score_comparisons": score_comparisons, "descriptive_observed": {"A_vs_B_max_token_logp_abs": ab_token_max, "A_vs_B_preference_D_deltas": preference_deltas, "A_vs_B_max_preference_D_delta": max(abs(value) for value in preference_deltas)}, "saved_logits_recomputed": True, "recorded_vs_recomputed_token_logp_max_abs": recorded_vs_recomputed_max_abs, "memory_peak_accounted_bytes": ledger.peak, "memory_final_live_bytes": 0, "actual_prefix_bytes": actual_prefix_bytes, "predicted_logits_bytes": predicted_logits_bytes, "logits_bytes": logits_bytes, "total_spool_bytes": total_spool, "descriptive_reference_gates": protocol["descriptive_reference_gates"], "quality_certified": False, "promotion_allowed": False}
    _write_new(output / "score.json", report)
    return report


def run(plan_path: Path, review_path: Path, output: Path) -> dict[str, Any]:
    plan, protocol = validate_plan(plan_path)
    validate_launch_review(plan, review_path)
    if output.exists():
        raise ProbeError(f"output already exists: {output}")
    if shutil.disk_usage(output.parent).free < plan["limits"]["disk_bytes"]:
        raise ProbeError("insufficient disk before setup")
    lock_path = Path(plan["lock"]["path"])
    lock = lock_path.open("r+b")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        stat = os.fstat(lock.fileno())
        if (stat.st_dev, stat.st_ino) != (plan["lock"]["device"], plan["lock"]["inode"]):
            raise ProbeError("lock identity changed")
        output.mkdir()
        _write_new(output / "RUN.json", {"schema": "counterfactual-native-parity-run/v1", "plan_sha256": plan["plan_sha256"], "pid": os.getpid(), "started_unix": time.time()})
        os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTORCH_ENABLE_MPS_FALLBACK": "0"})
        import torch
        from transformers import AutoModelForCausalLM

        torch.set_num_threads(1)
        torch.mps.set_per_process_memory_fraction(float(plan["runtime"]["mps_memory_fraction"]))
        cache_module = _load_module("native_parity_runtime_cache", Path(plan["bindings"]["runtime_cache.py"]["path"]))
        model = AutoModelForCausalLM.from_pretrained(plan["model_spec"]["path"], dtype=torch.float16, attn_implementation="eager", trust_remote_code=False, use_safetensors=True, local_files_only=True).to("mps").eval().requires_grad_(False)
        protocol = dict(protocol)
        protocol["_protocol_path"] = str(Path(plan["protocol_path"]))
        protocol["model_artifacts_sha256"] = plan["model_spec"]["artifact_manifest"]["manifest_sha256"]
        report = execute_probe(model, protocol, cache_module, output, torch)
        _write_new(output / "DONE.json", {"schema": "counterfactual-native-parity-complete/v1", "plan_sha256": plan["plan_sha256"], "score_sha256": file_sha256(output / "score.json"), "quality_certified": False, "promotion_allowed": False})
        return report
    except Exception as error:
        if output.exists() and not (output / "FAILED.json").exists():
            _write_new(output / "FAILED.json", {"schema": "counterfactual-native-parity-failed/v1", "error_type": type(error).__name__, "error": str(error), "quality_certified": False, "promotion_allowed": False})
        raise
    finally:
        lock.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--protocol-review", type=Path)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.prepare:
            if args.protocol is None or args.protocol_review is None:
                raise ProbeError("prepare requires protocol and protocol review")
            prepare_plan(args.protocol, args.protocol_review, args.plan)
        else:
            if args.review is None or args.output is None:
                raise ProbeError("run requires review and output")
            run(args.plan, args.review, args.output)
        return 0
    except Exception as error:
        print(json.dumps({"error": type(error).__name__, "detail": str(error)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
