#!/usr/bin/env python3
"""Capture-only compressed shard phase for the frozen diversity candidate."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Mapping, Sequence


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCHEMA = "cross-family-long-context-diversity-capture/v1"
V8_SHA = "9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad"
HELDOUT_COMPLETION_SHA = "aac21ee44f740981e15ed99247797cb6c7d2d8138f00804ac0e34f4031aa09eb"
HELDOUT_PROCESS_RELEASE_SHA = "b220e5c1123b596ce40afb0ad55974baf183100e6c93d1ce47d72095bc9d6313"
CANONICAL_LOCK = Path("results/cache-alignment-optimization-20260928/.mps-benchmark.lock")
RESERVE = 30 * 1024**3
HEADROOM = 1024**3
CHECKPOINT_BYTES = 4 * 331760758
TIMEOUT = 3600
IMPLEMENTATION_SHAS = {
    "execution-source.py": "1349c9239181f8c5f4dd40df1370268f6f1a7659094d8e9b893f2b0ab191ae73",
    "execution-alignment.py": "bad4875b73f36da606e8fc2e037740bf1d9e918fe1b7d1cd016649cfa7bc900e",
    "execution-training.py": "1930673d7430f5f818bdf00a8a88591aa31265b2373e0bb9907e8e36a9c6ed29",
    "execution-transport.py": "c21001fccb4a1e3c2839d6bb1d3bbf31fe1ce334a7bd5dcbebd6950b944eba20",
}
BINDINGS = (
    "runner", "supervisor", "capture_storage", "codec", "old_driver", "frozen_helper",
    "curriculum_data", "cases", "dev_cases", "case_manifest", "heldout_completion_review",
    "heldout_process_release", "v8_checkpoint", "plan",
)


class CommittedCapturePhaseError(RuntimeError):
    """A shard is published, but its durable post-publication record failed."""

    committed = True
    retry_permitted = False

    def __init__(self, output: Path, entry: Mapping[str, Any], reason: BaseException) -> None:
        destination = output / str(entry["path"])
        super().__init__(f"capture shard committed at {destination}; {reason!r}")
        self.destination = destination
        self.entry = dict(entry)
        self.codec_metadata = entry.get("codec")
        codec = self.codec_metadata if isinstance(self.codec_metadata, dict) else {}
        self.verified_raw_metadata = codec.get("raw")
        self.reason = repr(reason)


def verify_file_binding(binding: Any, label: str, *, root: Path = ROOT) -> Path:
    if not isinstance(binding, dict) or not {"path", "bytes", "sha256"} <= set(binding):
        raise ValueError(f"{label} binding is invalid")
    path = Path(binding["path"])
    if not path.is_absolute():
        path = root / path
    if (not path.is_file() or path.stat().st_size != binding["bytes"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != binding["sha256"]):
        raise ValueError(f"{label} binding changed")
    return path.resolve()


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _committed_failure(error: BaseException) -> dict[str, Any] | None:
    if getattr(error, "committed", False) is not True:
        return None
    return _json_safe({
        "committed": True,
        "destination": getattr(error, "destination", None),
        "temporary": getattr(error, "temporary", None),
        "entry": getattr(error, "entry", None),
        "codec_metadata": getattr(error, "codec_metadata", None),
        "verified_raw_metadata": getattr(error, "verified_raw_metadata", None),
        "reason": getattr(error, "reason", repr(error)),
        "retry_permitted": False,
    })


def compress_bound(size: int) -> int:
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise ValueError("compress bound size is invalid")
    return size + (size >> 12) + (size >> 14) + (size >> 25) + 13


def cache_width(config: Mapping[str, Any]) -> int:
    head_dim = int(config.get("head_dim", int(config["hidden_size"]) // int(config["num_attention_heads"])))
    return 2 * int(config["num_key_value_heads"]) * head_dim


def token_ids_sha256(values: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(values), separators=(",", ":")).encode()).hexdigest()


def validate_capture_bounds(cases: Sequence[dict[str, Any]], bounds: Any,
                            geometry: tuple[int, int, int, int]) -> dict[str, int]:
    if not isinstance(bounds, dict) or set(bounds) != {"shards", "totals"}:
        raise ValueError("capture bounds fields are invalid")
    shards = bounds["shards"]
    if not isinstance(shards, list) or len(shards) != len(cases) or len(cases) != 256:
        raise ValueError("capture bounds must cover exactly 256 cases")
    source_layers, source_width, target_layers, target_width = geometry
    compressed_total = 0
    raw_max = compressed_max = 0
    for index, (case, bound) in enumerate(zip(cases, shards, strict=True)):
        if not isinstance(bound, dict) or set(bound) != {
            "index", "case_id", "source_tokens", "target_tokens", "raw_tensor_bytes",
            "serialized_raw_max_bytes", "compressed_max_bytes",
        }:
            raise ValueError("capture shard bound fields are invalid")
        target_tokens = case.get("target_prefix_tokens")
        raw_tensor = 2 * target_tokens * (
            source_layers * source_width + target_layers * target_width
        ) if isinstance(target_tokens, int) else -1
        if (bound["index"] != index or bound["case_id"] != case.get("id")
                or bound["source_tokens"] != case.get("source_prefix_tokens")
                or bound["target_tokens"] != target_tokens or bound["raw_tensor_bytes"] != raw_tensor
                or bound["serialized_raw_max_bytes"] < raw_tensor + 1024**2
                or bound["compressed_max_bytes"] < compress_bound(bound["serialized_raw_max_bytes"])):
            raise ValueError(f"capture bound changed at index {index}")
        compressed_total += bound["compressed_max_bytes"]
        raw_max = max(raw_max, bound["serialized_raw_max_bytes"])
        compressed_max = max(compressed_max, bound["compressed_max_bytes"])
    totals = bounds["totals"]
    required = {
        "compressed_corpus_max_bytes": compressed_total,
        "max_raw_spool_bytes": raw_max,
        "max_compressed_partial_bytes": compressed_max,
    }
    if not isinstance(totals, dict) or any(totals.get(name) != value for name, value in required.items()):
        raise ValueError("capture aggregate bounds changed")
    logs = totals.get("logs_manifests_max_bytes")
    if isinstance(logs, bool) or not isinstance(logs, int) or logs <= 0:
        raise ValueError("logs/manifest bound is invalid")
    # The current compressed partial is already included in the full corpus bound:
    # publication hard-links the same inode and does not duplicate its blocks.
    phase_peak = RESERVE + compressed_total + raw_max + CHECKPOINT_BYTES + HEADROOM + logs
    if totals.get("phase_peak_bytes") != phase_peak:
        raise ValueError("capture phase peak formula changed")
    return {**required, "logs_manifests_max_bytes": logs, "phase_peak_bytes": phase_peak}


def _validate_model(old: ModuleType, model: Any, label: str) -> dict[str, Any]:
    if not isinstance(model, dict) or not Path(model.get("path", "")).is_dir():
        raise ValueError(f"{label} model path invalid")
    root = Path(model["path"])
    files = model.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"{label} complete inventory missing")
    bound = {old._binding(item, f"{label} file {index}") for index, item in enumerate(files)}
    if bound != {path for path in root.rglob("*") if path.is_file()}:
        raise ValueError(f"{label} inventory changed")
    config = old._binding(model.get("config"), f"{label} config")
    tokenizers = model.get("tokenizer_files")
    if not isinstance(tokenizers, list) or not tokenizers:
        raise ValueError(f"{label} tokenizer bindings missing")
    if not {config, *(old._binding(item, f"{label} tokenizer") for item in tokenizers)} <= bound:
        raise ValueError(f"{label} config/tokenizers outside inventory")
    return {**model, "config_path": config}


def validate_protocol(protocol: dict[str, Any], output: Path, *, output_may_exist: bool = False) -> dict[str, Any]:
    if (protocol.get("schema") != SCHEMA or protocol.get("phase") != "capture-only"
            or protocol.get("quality_certified") is not False or protocol.get("seed") != 20261005
            or protocol.get("memory_fraction") != 0.75 or protocol.get("capture_timeout_seconds") != TIMEOUT
            or protocol.get("min_memory_free_percent") != 70
            or protocol.get("required_reserve_bytes") != RESERVE
            or protocol.get("concurrency_headroom_bytes") != HEADROOM
            or protocol.get("future_checkpoint_bytes") != CHECKPOINT_BYTES):
        raise ValueError("capture execution contract changed")
    missing = [name for name in BINDINGS if name not in protocol]
    if missing:
        raise ValueError(f"missing bindings: {missing}")
    old_path = verify_file_binding(protocol["old_driver"], "old driver")
    old = load_module("diversity_capture_old", old_path)
    old._binding(protocol["old_driver"], "old driver")
    paths = {name: old._binding(protocol[name], name) for name in BINDINGS if name != "old_driver"}
    if paths["runner"] != Path(__file__).resolve():
        raise ValueError("runner binding mismatch")
    implementation_shas = {}
    for index, binding in enumerate(protocol.get("implementation_files", [])):
        path = old._binding(binding, f"implementation {index}")
        implementation_shas[path.name] = binding.get("sha256")
    if len(protocol.get("implementation_files", [])) != 4:
        raise ValueError("four archived implementation bindings required")
    if implementation_shas != IMPLEMENTATION_SHAS:
        raise ValueError("archived implementation bindings changed")
    for index, binding in enumerate(protocol.get("preparation_files", [])):
        old._binding(binding, f"preparation {index}")
    checkpoint = paths["v8_checkpoint"]
    if protocol["v8_checkpoint"].get("sha256") != V8_SHA:
        raise ValueError("v8 checkpoint changed")
    if (protocol["heldout_completion_review"].get("sha256") != HELDOUT_COMPLETION_SHA
            or protocol["heldout_process_release"].get("sha256") != HELDOUT_PROCESS_RELEASE_SHA):
        raise ValueError("held-out prerequisite bindings changed")
    cases = json.loads(paths["cases"].read_text())
    if not isinstance(cases, list) or len(cases) != 256 or len({case.get("id") for case in cases}) != 256:
        raise ValueError("training case coverage changed")
    for case in cases:
        if (not isinstance(case.get("source_prefix_tokens"), int)
                or not isinstance(case.get("target_prefix_tokens"), int)
                or any(not isinstance(case.get(name), str) or len(case[name]) != 64 for name in
                       ("source_prefix_ids_sha256", "target_prefix_ids_sha256"))):
            raise ValueError("training case token identity changed")
    dev_cases = json.loads(paths["dev_cases"].read_text())
    if not isinstance(dev_cases, list) or not dev_cases:
        raise ValueError("development cases changed")
    manifest = json.loads(paths["case_manifest"].read_text())
    if not isinstance(manifest, dict):
        raise ValueError("case manifest changed")
    completion = json.loads(paths["heldout_completion_review"].read_text())
    release = json.loads(paths["heldout_process_release"].read_text())
    if (completion.get("verdict") != "PASS_EXECUTION_VALID_SCIENTIFIC_FAILURE"
            or completion.get("controls_permit_new_diversity_development") is not True
            or completion.get("checks", {}).get("process_release_verified") is not True
            or release.get("all_owned_processes_exited") is not True
            or release.get("lock", {}).get("unlinked") is not False):
        raise ValueError("held-out completion prerequisite changed")
    models_value = protocol.get("models")
    if not isinstance(models_value, dict) or set(models_value) != {"source", "target"}:
        raise ValueError("source and target model bindings required")
    models = {name: _validate_model(old, models_value[name], name) for name in ("source", "target")}
    configs = {name: json.loads(models[name]["config_path"].read_text()) for name in models}
    geometry = (int(configs["source"]["num_hidden_layers"]), cache_width(configs["source"]),
                int(configs["target"]["num_hidden_layers"]), cache_width(configs["target"]))
    if geometry != (22, 512, 36, 2048):
        raise ValueError("capture geometry changed")
    totals = validate_capture_bounds(cases, protocol.get("capture_bounds"), geometry)
    lock = ROOT / CANONICAL_LOCK
    lock_stat = lock.stat()
    declared = Path(protocol.get("lock_path", ""))
    if not declared.is_absolute():
        declared = ROOT / declared
    if (declared != lock or (lock_stat.st_dev, lock_stat.st_ino)
            != (protocol.get("lock_device"), protocol.get("lock_inode"))):
        raise ValueError("canonical lock changed")
    if output.exists() and not output_may_exist:
        raise ValueError("exclusive output exists")
    return {"old": old, "paths": paths, "cases": cases, "models": models,
            "geometry_tuple": geometry, "totals": totals, "checkpoint": checkpoint}


def admit_remaining(protocol: dict[str, Any], output: Path, next_index: int,
                    free_bytes: int | None = None) -> dict[str, int]:
    shards = protocol["capture_bounds"]["shards"]
    remaining = sum(item["compressed_max_bytes"] for item in shards[next_index:])
    totals = protocol["capture_bounds"]["totals"]
    required = (RESERVE + remaining + totals["max_raw_spool_bytes"]
                + CHECKPOINT_BYTES + HEADROOM
                + totals["logs_manifests_max_bytes"])
    free = shutil.disk_usage(output.parent if output.parent.exists() else ROOT).free if free_bytes is None else free_bytes
    if free < required:
        raise RuntimeError(f"capture disk admission failed: free={free}, required={required}")
    return {"free_bytes": free, "required_bytes": required, "next_index": next_index}


def _experiment(protocol: dict[str, Any], output: Path, implementation: ModuleType) -> Any:
    return implementation.Experiment(SimpleNamespace(
        source=protocol["models"]["source"]["path"], target=protocol["models"]["target"]["path"],
        output=output, device="mps", seed=protocol["seed"], attention="eager",
        source_attention="sdpa", target_dtype="float16", alignment="overlap",
        normalize_keys=False, rank=64, max_new_tokens=8,
    ))


def _metadata_bytes(output: Path) -> int:
    return sum(path.stat().st_size for path in output.rglob("*")
               if path.is_file() and "shards" not in path.relative_to(output).parts)


def record_committed_capture(
    output: Path, *, index: int, case_id: str, entry: Mapping[str, Any],
    bound: Mapping[str, Any], admission: Mapping[str, Any], metadata_max_bytes: int,
) -> None:
    try:
        codec = entry["codec"]
        if (codec["raw"]["bytes"] > bound["serialized_raw_max_bytes"]
                or codec["compressed"]["bytes"] > bound["compressed_max_bytes"]):
            raise ValueError(f"capture exceeded frozen storage bound: {case_id}")
        append_jsonl(output / "capture-progress.jsonl", {
            "index": index, "case_id": case_id, "codec": codec,
            "admission": dict(admission),
        })
        if _metadata_bytes(output) > metadata_max_bytes:
            raise ValueError("capture metadata exceeded frozen storage bound")
    except BaseException as error:
        raise CommittedCapturePhaseError(output, entry, error) from error


def publish_capture_manifest(
    output: Path, manifest: Mapping[str, Any], *, metadata_max_bytes: int,
    frozen_parameters: Sequence[tuple[Any, int]], checkpoint: Path,
    checkpoint_sha: Callable[[Path], str],
) -> Path:
    if any(parameter.requires_grad or parameter.grad is not None or parameter._version != version
           for parameter, version in frozen_parameters):
        raise ValueError("frozen model or mapper parameters changed during capture")
    if checkpoint_sha(checkpoint) != V8_SHA:
        raise ValueError("v8 checkpoint changed during capture")
    payload = (json.dumps(dict(manifest), indent=2, sort_keys=True) + "\n").encode()
    if _metadata_bytes(output) + len(payload) > metadata_max_bytes:
        raise ValueError("capture metadata exceeded frozen storage bound")
    manifest_path = output / "capture-manifest.json"
    with manifest_path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return manifest_path


def cleanup_manifest_verification(provisional: Path, scratch: Path) -> None:
    provisional.unlink(missing_ok=True)
    scratch.rmdir()


def prepare_capture_for_storage(capture: Mapping[str, Any], torch_module: Any) -> tuple[dict[str, Any], int]:
    prepared = dict(capture)
    payload_bytes = 0
    for name in ("source", "target"):
        tensor = prepared.get(name)
        if tensor is None or not hasattr(tensor, "untyped_storage"):
            raise ValueError(f"capture {name} tensor is missing")
        expected_bytes = int(tensor.numel()) * int(tensor.element_size())
        if (not tensor.is_contiguous() or int(tensor.storage_offset()) != 0
                or int(tensor.untyped_storage().nbytes()) != expected_bytes):
            tensor = tensor.clone(memory_format=torch_module.contiguous_format)
            prepared[name] = tensor
        if (not tensor.is_contiguous() or int(tensor.storage_offset()) != 0
                or int(tensor.untyped_storage().nbytes()) != expected_bytes):
            raise ValueError(f"capture {name} tensor storage is not compact")
        if not bool(torch_module.isfinite(tensor).all().item()):
            raise ValueError(f"capture {name} tensor is nonfinite")
        payload_bytes += expected_bytes
    return prepared, payload_bytes


def capture_phase(protocol: dict[str, Any], validated: dict[str, Any], output: Path) -> dict[str, Any]:
    import torch

    torch.mps.set_per_process_memory_fraction(0.75)
    helper = load_module("diversity_capture_helper", validated["paths"]["frozen_helper"])
    data = load_module("diversity_capture_data", validated["paths"]["curriculum_data"])
    codec = load_module("diversity_capture_codec", validated["paths"]["codec"])
    storage = load_module("diversity_capture_storage", validated["paths"]["capture_storage"])
    implementation = helper.load_archived_implementation(protocol)
    exp = _experiment(protocol, output, implementation)
    exp.load(validated["checkpoint"])
    if exp.mapper is None:
        raise ValueError("v8 checkpoint has no mapper")
    for model in (exp.source, exp.target, exp.mapper):
        model.eval().requires_grad_(False)
    frozen_parameters = tuple(
        (parameter, parameter._version) for model in (exp.source, exp.target, exp.mapper)
        for parameter in model.parameters()
    )
    configs = {name: json.loads(validated["models"][name]["config_path"].read_text()) for name in ("source", "target")}
    geometry = data.CaptureGeometry(
        int(configs["source"]["num_hidden_layers"]), cache_width(configs["source"]),
        int(configs["target"]["num_hidden_layers"]), cache_width(configs["target"]),
    )
    cases = validated["cases"]
    identity = {
        "source": exp.args.source, "target": exp.args.target,
        "train_cases_sha256": protocol["cases"]["sha256"], "checkpoint_sha256": V8_SHA,
        "alignment": "overlap", "source_attention": "sdpa",
        "ordered_case_ids_sha256": storage.ordered_case_ids_sha256([case["id"] for case in cases]),
    }
    writer = storage.CompressedCaptureWriter(
        output, expected_case_ids=[case["id"] for case in cases], identity=identity,
        geometry=geometry, codec=codec, capture_data=data, torch_module=torch,
    )
    active_case: dict[str, Any] = {}
    forward_rows: list[dict[str, Any]] = []

    def record_forward(model_name: str) -> Callable[..., None]:
        def hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            input_ids = kwargs.get("input_ids", args[0] if args else None)
            if input_ids is None:
                raise ValueError(f"capture {model_name} forward lacks input_ids")
            flat_ids = input_ids.detach().cpu().reshape(-1).tolist()
            cache = kwargs.get("past_key_values")
            forward_rows.append({
                "case_id": active_case.get("id"), "model": model_name,
                "batch_size": int(input_ids.shape[0]), "input_tokens": int(input_ids.shape[-1]),
                "input_ids_sha256": token_ids_sha256(flat_ids),
                "has_past_key_values": cache is not None,
            })
        return hook

    source_hook = exp.source.register_forward_pre_hook(record_forward("source"), with_kwargs=True)
    target_hook = exp.target.register_forward_pre_hook(record_forward("target"), with_kwargs=True)
    for index, (case, bound) in enumerate(zip(cases, protocol["capture_bounds"]["shards"], strict=True)):
        admission = admit_remaining(protocol, output, index)
        active_case = case
        forward_start = len(forward_rows)
        capture, payload_bytes = prepare_capture_for_storage(exp.capture([case])[0], torch)
        observed_forwards = forward_rows[forward_start:]
        expected_forwards = (
            ("source", case["source_prefix_tokens"], case["source_prefix_ids_sha256"]),
            ("target", case["target_prefix_tokens"], case["target_prefix_ids_sha256"]),
        )
        if (len(observed_forwards) != 2
                or any(row["case_id"] != case["id"] or row["model"] != model_name
                       or row["batch_size"] != 1 or row["input_tokens"] != tokens
                       or row["input_ids_sha256"] != ids_sha or row["has_past_key_values"]
                       for row, (model_name, tokens, ids_sha) in
                       zip(observed_forwards, expected_forwards, strict=True))):
            raise ValueError(f"capture forward identity changed: {case['id']}")
        for row in observed_forwards:
            append_jsonl(output / "capture-forwards.jsonl", row)
        if (capture["source_tokens"] != case["source_prefix_tokens"]
                or capture["target_tokens"] != case["target_prefix_tokens"]
                or payload_bytes != bound["raw_tensor_bytes"]):
            raise ValueError(f"capture token geometry changed: {case['id']}")
        entry = writer.append(capture, case_id=case["id"])
        record_committed_capture(
            output, index=index, case_id=case["id"], entry=entry, bound=bound,
            admission=admission,
            metadata_max_bytes=validated["totals"]["logs_manifests_max_bytes"],
        )
        del capture
        gc.collect()
        torch.mps.empty_cache()
    source_hook.remove()
    target_hook.remove()
    manifest = writer.build_manifest()
    provisional = output / ".capture-manifest.verify.json"
    provisional.write_text(json.dumps(manifest, sort_keys=True))
    scratch = output / ".verify-spool"
    scratch.mkdir()
    try:
        store = storage.CompressedCaptureStore(
            provisional, expected_case_ids=[case["id"] for case in cases], expected_identity=identity,
            geometry=geometry, scratch_dir=scratch, codec=codec, capture_data=data, torch_module=torch,
        )
        for index in range(len(store)):
            with store.open_verified(index):
                pass
    finally:
        cleanup_manifest_verification(provisional, scratch)
    manifest_path = publish_capture_manifest(
        output, manifest,
        metadata_max_bytes=validated["totals"]["logs_manifests_max_bytes"],
        frozen_parameters=frozen_parameters, checkpoint=validated["checkpoint"],
        checkpoint_sha=validated["old"].file_sha,
    )
    return {"stage": "capture", "captures": len(cases),
            "manifest_sha256": validated["old"].file_sha(manifest_path),
            "training_performed": False, "quality_certified": False}


def _validate_lock_fd(protocol: dict[str, Any], fd: int) -> None:
    expected = (protocol["lock_device"], protocol["lock_inode"])
    path_stat, fd_stat = (ROOT / CANONICAL_LOCK).stat(), os.fstat(fd)
    if ((path_stat.st_dev, path_stat.st_ino) != expected
            or (fd_stat.st_dev, fd_stat.st_ino) != expected or not stat.S_ISREG(fd_stat.st_mode)):
        raise ValueError("inherited lock fd changed")


def execute_child(protocol: dict[str, Any], validated: dict[str, Any], output: Path,
                  runner: Callable[[dict[str, Any], dict[str, Any], Path], dict[str, Any]] = capture_phase) -> int:
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "RUN.json", {"pid": os.getpid(), "phase": "capture", "started_unix": time.time()})
    try:
        result = runner(protocol, validated, output)
        write_json(output / "DONE.json", result)
        write_json(output / "exit.json", {"exit_code": 0, "status": "done"})
        return 0
    except BaseException as error:
        failure: dict[str, Any] = {"error": repr(error), "traceback": traceback.format_exc()}
        committed = _committed_failure(error)
        if committed is not None:
            failure["committed_capture"] = committed
        write_json(output / "FAILED.json", failure)
        write_json(output / "exit.json", {"exit_code": 1, "status": "failed"})
        return 1


def reap(process: Any) -> None:
    try:
        process.terminate()
    except (OSError, ProcessLookupError, KeyboardInterrupt):
        pass
    try:
        process.wait(timeout=30)
        return
    except (subprocess.TimeoutExpired, OSError, KeyboardInterrupt):
        pass
    try:
        process.kill()
    except (OSError, ProcessLookupError, KeyboardInterrupt):
        pass
    process.wait(timeout=30)


def orchestrate(protocol_path: Path, protocol: dict[str, Any], output: Path, lock_fd: int,
                popen: Callable[..., Any] = subprocess.Popen) -> int:
    _validate_lock_fd(protocol, lock_fd)
    output.mkdir(parents=False, exist_ok=False)
    write_json(output / "RUN.json", {"pid": os.getpid(), "started_unix": time.time()})
    child = output / "capture"
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", "--protocol",
               str(protocol_path.resolve()), "--output", str(child), "--lock-fd", str(lock_fd)]
    try:
        process = popen(command, cwd=ROOT, env={**os.environ, "HF_HUB_OFFLINE": "1",
                        "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"},
                        pass_fds=(lock_fd,))
        try:
            code = process.wait(timeout=TIMEOUT)
        except BaseException as error:
            reap(process)
            raise TimeoutError("capture child timed out or wait failed") from error
        child_exit = json.loads((child / "exit.json").read_text()) if (child / "exit.json").is_file() else None
        if code != 0 or child_exit != {"exit_code": 0, "status": "done"} or not (child / "DONE.json").is_file():
            raise RuntimeError("capture child lacks durable success")
        done = json.loads((child / "DONE.json").read_text())
        write_json(output / "DONE.json", done)
        write_json(output / "exit.json", {"exit_code": 0, "status": "done"})
        return 0
    except BaseException as error:
        write_json(output / "FAILED.json", {"error": repr(error), "traceback": traceback.format_exc()})
        write_json(output / "exit.json", {"exit_code": 1, "status": "failed"})
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--child", action="store_true")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--lock-fd", type=int)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    output = args.output or ROOT / protocol["output_root"]
    validated = validate_protocol(protocol, output, output_may_exist=args.child)
    if args.validate_only:
        print(json.dumps({"status": "valid", "cases": 256, "phase_peak_bytes": validated["totals"]["phase_peak_bytes"]}))
        return 0
    if args.lock_fd is None:
        raise ValueError("run/child require inherited lock fd")
    _validate_lock_fd(protocol, args.lock_fd)
    if args.child:
        return execute_child(protocol, validated, output)
    return orchestrate(args.protocol, protocol, output, args.lock_fd)


if __name__ == "__main__":
    raise SystemExit(main())
