#!/usr/bin/env python3
"""Fresh-process MPS execution/memory probe for four frozen curriculum cases.

This is an execution-only diagnostic.  Its memory samples are observations at
instrumented points, not hardware peaks, and none of its checkpoints or
evaluation byproducts are eligible for model selection or quality claims.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Sequence


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUCKETS = (90, 256, 512, 1024)
SCHEMA = "cross-family-long-context-memory-probe/v1"
V8_SHA256 = "9abcc5dec735d82cff0f226833657272daddda35acecb28b24d8164b488455ad"
IMPLEMENTATION_SHAS = {
    "execution-source.py": "1349c9239181f8c5f4dd40df1370268f6f1a7659094d8e9b893f2b0ab191ae73",
    "execution-alignment.py": "bad4875b73f36da606e8fc2e037740bf1d9e918fe1b7d1cd016649cfa7bc900e",
    "execution-training.py": "1930673d7430f5f818bdf00a8a88591aa31265b2373e0bb9907e8e36a9c6ed29",
    "execution-transport.py": "c21001fccb4a1e3c2839d6bb1d3bbf31fe1ce334a7bd5dcbebd6950b944eba20",
}
TRAINING = {
    "steps": 1, "all_queries": True, "questions": 8, "lr": 1e-5,
    "mse_weight": 0.05, "target_dtype": "float16",
    "target_attention": "eager", "source_attention": "sdpa",
    "alignment": "overlap", "rank": 64, "device": "mps",
    "memory_fraction": 0.75,
}
MIN_DISK_FREE_BYTES = 30 * 1024**3
MIN_MEMORY_FREE_PERCENT = 70
CHILD_TIMEOUT_SECONDS = 600
CANONICAL_LOCK = Path("results/cache-alignment-optimization-20260928/.mps-benchmark.lock")


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _binding(binding: Any, label: str) -> Path:
    if not isinstance(binding, dict) or set(("path", "sha256", "bytes")) - set(binding):
        raise ValueError(f"{label} must explicitly bind path, sha256, and bytes")
    path = resolve(binding["path"])
    if not path.is_file():
        raise ValueError(f"{label} is missing: {path}")
    if path.stat().st_size != binding["bytes"] or file_sha(path) != binding["sha256"]:
        raise ValueError(f"{label} binding changed: {path}")
    return path


def selected_cases(cases: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    chosen = []
    for bucket in BUCKETS:
        candidates = [case for case in cases if case.get("bucket", case.get("bucket_target_tokens")) == bucket]
        if not candidates:
            raise ValueError(f"no training case for bucket {bucket}")
        if any(not isinstance(case.get("target_prefix_tokens"), int) for case in candidates):
            raise ValueError("training cases require integer target_prefix_tokens")
        longest = max(case["target_prefix_tokens"] for case in candidates)
        chosen.append(min(
            (case for case in candidates if case["target_prefix_tokens"] == longest),
            key=lambda case: case["id"],
        ))
    return chosen


def validate_protocol(protocol: dict[str, Any], output: Path) -> list[dict[str, Any]]:
    if protocol.get("schema") != SCHEMA:
        raise ValueError("unexpected protocol schema")
    if protocol.get("execution_only") is not True or protocol.get("training_enabled") is not True:
        raise ValueError("protocol must explicitly enable execution-only training")
    if protocol.get("quality_certified") is not False:
        raise ValueError("probe must remain uncertified")
    conclusions = protocol.get("conclusions")
    if conclusions != {name: False for name in ("quality", "speed", "training_benefit", "checkpoint_selection")}:
        raise ValueError("protocol overstates permitted conclusions")
    if protocol.get("seed") != 20261003 or protocol.get("buckets") != list(BUCKETS):
        raise ValueError("seed or bucket schedule changed")
    if protocol.get("training") != TRAINING:
        raise ValueError("training schedule changed")
    if protocol.get("min_disk_free_bytes") != MIN_DISK_FREE_BYTES:
        raise ValueError("disk admission threshold changed")
    if protocol.get("min_memory_free_percent") != MIN_MEMORY_FREE_PERCENT:
        raise ValueError("memory admission threshold changed")
    if protocol.get("child_timeout_seconds") != CHILD_TIMEOUT_SECONDS:
        raise ValueError("child timeout changed")
    patterns = protocol.get("conflict_process_patterns")
    if not isinstance(patterns, list) or any(not isinstance(item, str) or not item for item in patterns):
        raise ValueError("conflict process patterns must be explicit strings")

    launcher = _binding(protocol.get("launcher"), "launcher")
    if launcher != Path(__file__).resolve():
        raise ValueError("launcher binding does not name this probe")
    helper_path = _binding(protocol.get("frozen_helper"), "frozen helper loader")
    expected_helper = ROOT / "results/cross-family-20260925/length-sweep-v1/run.py"
    if helper_path != expected_helper:
        raise ValueError("frozen helper binding does not name length-sweep-v1/run.py")
    implementation = protocol.get("implementation_files")
    if not isinstance(implementation, list) or len(implementation) != 4:
        raise ValueError("protocol must bind the four original implementation files")
    observed = {}
    for index, binding in enumerate(implementation):
        path = _binding(binding, f"implementation file {index}")
        observed[path.name] = binding["sha256"]
    if observed != IMPLEMENTATION_SHAS:
        raise ValueError("implementation bindings are not the reviewed original files")

    checkpoint = _binding(protocol.get("checkpoint"), "v8 checkpoint")
    if protocol["checkpoint"].get("step") != 512 or file_sha(checkpoint) != V8_SHA256:
        raise ValueError("checkpoint is not frozen v8 step 512")
    cases_path = _binding(protocol.get("cases"), "training cases")
    cases = json.loads(cases_path.read_text())
    if not isinstance(cases, list):
        raise ValueError("training cases must be a JSON list")
    chosen = selected_cases(cases)
    declared = protocol["cases"].get("selected")
    actual = [{"bucket": bucket, "id": case["id"],
               "target_prefix_tokens": case["target_prefix_tokens"]}
              for bucket, case in zip(BUCKETS, chosen, strict=True)]
    if declared != actual or len({row["id"] for row in actual}) != 4:
        raise ValueError("selected cases differ from deterministic longest-per-bucket schedule")

    models = protocol.get("models")
    if not isinstance(models, dict) or set(models) != {"source", "target"}:
        raise ValueError("source and target model bindings are required")
    for name, model in models.items():
        model_path = Path(model.get("path", ""))
        if not model_path.is_dir():
            raise ValueError(f"{name} local model path is missing")
        config = _binding(model.get("config"), f"{name} config")
        try:
            config.relative_to(model_path)
        except ValueError as error:
            raise ValueError(f"{name} config binding is outside its model path") from error
        tokenizers = model.get("tokenizer_files")
        if not isinstance(tokenizers, list) or not tokenizers:
            raise ValueError(f"{name} tokenizer files must be explicitly bound")
        for index, binding in enumerate(tokenizers):
            bound = _binding(binding, f"{name} tokenizer file {index}")
            try:
                bound.relative_to(model_path)
            except ValueError as error:
                raise ValueError(f"{name} tokenizer binding is outside its model path") from error
        files = model.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError(f"{name} complete model file inventory is required")
        bound_files = {_binding(binding, f"{name} model file {index}")
                       for index, binding in enumerate(files)}
        actual_files = {path for path in model_path.rglob("*") if path.is_file()}
        if bound_files != actual_files:
            raise ValueError(f"{name} model file inventory is incomplete or contains extras")
        required = {config, *(_binding(item, f"{name} tokenizer inventory member")
                              for item in tokenizers)}
        if not required <= bound_files:
            raise ValueError(f"{name} config/tokenizer bindings are absent from complete inventory")
    lock_path = resolve(protocol.get("lock_path", ""))
    expected_lock = ROOT / CANONICAL_LOCK
    if lock_path != expected_lock or not lock_path.is_file():
        raise ValueError("protocol does not name the existing canonical MPS lock")
    lock_stat = lock_path.stat()
    if (protocol.get("lock_device"), protocol.get("lock_inode")) != (
        lock_stat.st_dev, lock_stat.st_ino
    ):
        raise ValueError("canonical MPS lock inode binding changed")
    if output.exists():
        raise ValueError(f"exclusive output already exists: {output}")
    return chosen


def load_helper(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("frozen_length_sweep_probe_helper", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "load_archived_implementation", None)):
        raise ValueError("frozen helper lacks load_archived_implementation")
    return module


def validate_observation(observation: dict[str, Any], prefix_tokens: int) -> None:
    event = observation.get("train_event")
    if not isinstance(event, dict) or event.get("step") != 1 or event.get("queries") != 8:
        raise ValueError("unchanged trainer did not emit the required step-1 eight-query event")
    for name in ("loss", "grad_norm"):
        value = event.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise FloatingPointError(f"training emitted nonfinite {name}")
    if event["grad_norm"] <= 0:
        raise ValueError("training gradient norm was not positive")
    forwards = observation.get("target_forwards")
    if not isinstance(forwards, list) or not forwards:
        raise ValueError("no target forwards were recorded")
    if any(row.get("stage") not in {"capture", "train"}
           or not isinstance(row.get("input_tokens"), int) for row in forwards):
        raise ValueError("invalid target-forward audit")
    capture = [row for row in forwards if row["stage"] == "capture"]
    post_capture = [row for row in forwards if row["stage"] == "train"]
    if not capture or any(row["input_tokens"] != prefix_tokens or row.get("batch_size") != 1
                          or row.get("has_past_key_values") is not False for row in capture):
        raise ValueError("capture did not record the declared target prefix")
    if not post_capture:
        raise ValueError("no post-capture target forwards were recorded")
    if any(row["input_tokens"] >= prefix_tokens for row in post_capture):
        raise ValueError("post-capture target prefix input detected")
    if any(row.get("has_past_key_values") is not True
           or not isinstance(row.get("cache_length"), int)
           or row["cache_length"] < prefix_tokens for row in post_capture):
        raise ValueError("post-capture target forward lacks the translated prefix cache")
    if post_capture[0].get("batch_size") != 8 or post_capture[0]["cache_length"] != prefix_tokens:
        raise ValueError("first supervised target forward is not batch-8 on the initial cache")
    if len(post_capture) < 2 or any(row.get("batch_size") != 1 for row in post_capture[1:]):
        raise ValueError("mapped evaluation/generation target forwards are not batch-1")


def adapter_manifest(torch: Any, path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    digest = hashlib.sha256()
    tensors = {}
    for name, value in sorted(payload["state_dict"].items()):
        fp32 = value.detach().cpu().float().contiguous()
        raw = fp32.numpy().tobytes()
        digest.update(name.encode())
        digest.update(raw)
        tensors[name] = {"shape": list(fp32.shape), "sha256_fp32": hashlib.sha256(raw).hexdigest()}
    return {"checkpoint": str(path), "step": payload.get("step"),
            "state_dict_sha256_fp32": digest.hexdigest(), "tensors": tensors}


def compare_adapter(torch: Any, before_path: Path, after_path: Path) -> dict[str, Any]:
    before = torch.load(before_path, map_location="cpu", weights_only=True)["state_dict"]
    after = torch.load(after_path, map_location="cpu", weights_only=True)["state_dict"]
    if set(before) != set(after):
        raise ValueError("step-1 adapter keys changed")
    changed = 0
    maximum = 0.0
    for name in before:
        before_tensor = before[name].detach().cpu()
        after_tensor = after[name].detach().cpu()
        if before_tensor.shape != after_tensor.shape:
            raise ValueError(f"step-1 adapter tensor shape changed: {name}")
        if after_tensor.is_floating_point():
            if after_tensor.dtype != torch.float32:
                raise ValueError(f"step-1 adapter floating tensor is not serialized FP32: {name}")
            if not bool(torch.isfinite(after_tensor).all()):
                raise ValueError(f"step-1 adapter tensor is nonfinite: {name}")
        delta = after_tensor.float() - before_tensor.float()
        changed += int(torch.count_nonzero(delta).item())
        maximum = max(maximum, float(delta.abs().max().item()))
    if changed <= 0 or not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("step-1 adapter has no finite nonzero FP32 update")
    return {"compared_on": "cpu_fp32_state_dict", "changed_elements": changed,
            "max_absolute_update": maximum, "nonzero_update": True}


def real_runner(protocol: dict[str, Any], case: dict[str, Any], output: Path) -> dict[str, Any]:
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
    import torch
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    torch.mps.set_per_process_memory_fraction(TRAINING["memory_fraction"])
    helper = load_helper(_binding(protocol["frozen_helper"], "frozen helper loader"))
    implementation = helper.load_archived_implementation(protocol)
    models = protocol["models"]
    args = SimpleNamespace(
        source=models["source"]["path"], target=models["target"]["path"], output=output,
        device="mps", seed=20261003, attention="eager", source_attention="sdpa",
        target_dtype="float16", alignment="overlap", rank=64, normalize_keys=False,
        lr=1e-5, weight_decay=0.001, mse_weight=0.05, steps=1, eval_every=1,
        all_queries=True, augment_queries=False, max_new_tokens=8,
    )
    exp = implementation.Experiment(args)
    if any(parameter.requires_grad for model in (exp.source, exp.target) for parameter in model.parameters()):
        raise ValueError("source or target model weights are trainable")
    exp.load(_binding(protocol["checkpoint"], "v8 checkpoint"))
    samples: list[dict[str, Any]] = []
    forwards: list[dict[str, Any]] = []
    stage = "capture"

    def sample(label: str) -> None:
        row: dict[str, Any] = {"label": label, "observed_sample_not_hardware_peak": True}
        for name in ("current_allocated_memory", "driver_allocated_memory", "recommended_max_memory"):
            function: Any = getattr(torch.mps, name, None)
            if callable(function):
                value: Any = function()
                row[name] = int(value)
            else:
                row[name] = None
        samples.append(row)

    def target_pre(_module: Any, call_args: Any, call_kwargs: Any) -> None:
        ids = call_kwargs.get("input_ids", call_args[0] if call_args else None)
        if ids is not None:
            cache = call_kwargs.get("past_key_values")
            cache_length = None
            if cache is not None:
                cache_length = int(implementation.pairs(cache)[0][0].shape[-2])
            forwards.append({"stage": stage, "input_tokens": int(ids.shape[-1]),
                             "batch_size": int(ids.shape[0]),
                             "has_past_key_values": cache is not None,
                             "cache_length": cache_length})

    def target_post(_module: Any, _args: Any, _kwargs: Any, _result: Any) -> None:
        sample(f"{stage}:forward-post")

    def backward_hook(gradient: Any) -> Any:
        sample("train:backward")
        return gradient

    exp.target.register_forward_pre_hook(target_pre, with_kwargs=True)
    exp.target.register_forward_hook(target_post, with_kwargs=True)
    assert exp.mapper is not None
    next(iter(exp.mapper.parameters())).register_hook(backward_hook)
    emitted: list[dict[str, Any]] = []
    original_emit = implementation.emit

    def observed_emit(event: str, **values: Any) -> None:
        original_emit(event, **values)
        if event in {"train", "nonfinite_loss"}:
            emitted.append({"event": event, **values})

    implementation.emit = observed_emit
    try:
        sample("model-loaded")
        captures = exp.capture([case])
        sample("capture-complete")
        stage = "train"
        sample("pretrain")
        exp.target_forward_lengths.clear()
        exp.train([case], captures, [case])
        exp.sync()
        sample("aftertrain")
    finally:
        implementation.emit = original_emit
    if any(item["event"] == "nonfinite_loss" for item in emitted):
        raise FloatingPointError("unchanged trainer emitted nonfinite_loss")
    train_events = [item for item in emitted if item["event"] == "train"]
    observation: dict[str, Any] = {
        "train_event": train_events[-1] if train_events else None,
        "target_forwards": forwards, "memory_samples": samples,
        "capture": {"source_tokens": captures[0]["source_tokens"],
                    "target_tokens": captures[0]["target_tokens"]},
    }
    validate_observation(observation, case["target_prefix_tokens"])
    step = output / "step-00001.pt"
    adapter_update = compare_adapter(
        torch, _binding(protocol["checkpoint"], "v8 checkpoint"), step
    )
    observation["adapter_update"] = adapter_update
    parent_manifest_path = output.parent / "parent-adapter-manifest.json"
    parent_manifest = json.loads(parent_manifest_path.read_text())
    current_manifest = adapter_manifest(torch, _binding(protocol["checkpoint"], "v8 checkpoint"))
    if parent_manifest.get("state_dict_sha256_fp32") != current_manifest["state_dict_sha256_fp32"]:
        raise ValueError("parent adapter manifest differs from the child v8 reset")
    adapter_update["parent_manifest"] = str(parent_manifest_path)
    observation["byproducts"] = {
        "usable": False, "selection_allowed": False,
        "paths": [str(output / name) for name in ("best.pt", "selection.json", "step-00001.pt")],
        "warning": "Execution-probe artifacts only; do not use for quality, benefit, or checkpoint selection.",
    }
    json_write(output / "DO_NOT_USE_FOR_SELECTION.json", observation["byproducts"])
    return observation


def execute_child(protocol: dict[str, Any], case: dict[str, Any], bucket: int, output: Path,
                  runner: Callable[[dict[str, Any], dict[str, Any], Path], dict[str, Any]]) -> int:
    output.mkdir(parents=False, exist_ok=False)
    json_write(output / "RUN.json", {"bucket": bucket, "case_id": case["id"], "pid": os.getpid()})
    try:
        result = runner(protocol, case, output)
        json_write(output / "observation.json", result)
        json_write(output / "DONE.json", {"bucket": bucket, "case_id": case["id"]})
        json_write(output / "exit.json", {"bucket": bucket, "exit_code": 0, "status": "done"})
        return 0
    except BaseException as error:
        failure = {"bucket": bucket, "case_id": case["id"], "error": repr(error),
                   "traceback": traceback.format_exc()}
        json_write(output / "FAILED.json", failure)
        json_write(output / "exit.json", {"bucket": bucket, "exit_code": 1, "status": "failed"})
        return 1


def _process_conflicts(patterns: Sequence[str]) -> list[str]:
    if not patterns:
        return []
    result = subprocess.run(["ps", "-axo", "pid=,command="], check=True, text=True,
                            stdout=subprocess.PIPE)
    own = {os.getpid(), os.getppid()}
    conflicts = []
    for line in result.stdout.splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) == 2 and int(fields[0]) not in own and any(pattern in fields[1] for pattern in patterns):
            conflicts.append(line.strip())
    return conflicts


def _admit_resources(protocol: dict[str, Any], output: Path) -> dict[str, Any]:
    probe_path = output.parent if output.parent.exists() else ROOT
    free_disk = shutil.disk_usage(probe_path).free
    pressure = subprocess.run(["memory_pressure", "-Q"], check=True, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
    if match is None:
        raise RuntimeError("could not parse memory_pressure -Q")
    free_memory = int(match.group(1))
    if free_disk < protocol["min_disk_free_bytes"]:
        raise RuntimeError(f"insufficient free disk: {free_disk} bytes")
    if free_memory < protocol["min_memory_free_percent"]:
        raise RuntimeError(f"insufficient free memory: {free_memory}%")
    return {"disk_free_bytes": free_disk, "memory_free_percent": free_memory,
            "minimum_disk_free_bytes": protocol["min_disk_free_bytes"],
            "minimum_memory_free_percent": protocol["min_memory_free_percent"]}


def _validated_lock_fd(protocol: dict[str, Any], fd: int) -> os.stat_result:
    lock_path = ROOT / CANONICAL_LOCK
    path_stat = lock_path.stat()
    fd_stat = os.fstat(fd)
    expected = (protocol["lock_device"], protocol["lock_inode"])
    if (path_stat.st_dev, path_stat.st_ino) != expected:
        raise RuntimeError("canonical MPS lock path inode changed")
    if (fd_stat.st_dev, fd_stat.st_ino) != expected or not stat.S_ISREG(fd_stat.st_mode):
        raise RuntimeError("inherited MPS lock fd does not name the canonical inode")
    return fd_stat


def _open_canonical_lock(protocol: dict[str, Any]) -> Any:
    lock_path = ROOT / CANONICAL_LOCK
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(lock_path, flags)  # No O_CREAT: the established inode must already exist.
    try:
        _validated_lock_fd(protocol, fd)
        stream = os.fdopen(fd, "r+")
        fd = -1
        return stream
    finally:
        if fd >= 0:
            os.close(fd)


def orchestrate(protocol_path: Path, protocol: dict[str, Any], cases: list[dict[str, Any]],
                output: Path, child_runner: Callable[[int, Path], int] | None = None,
                baseline_builder: Callable[[Path], dict[str, Any]] | None = None,
                admission_check: Callable[[dict[str, Any], Path], dict[str, Any]] = _admit_resources) -> None:
    lock_path = ROOT / CANONICAL_LOCK
    lock_stream = _open_canonical_lock(protocol)
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock_stream.close()
        raise RuntimeError(f"MPS benchmark lock is held: {lock_path}") from error
    try:
        conflicts = _process_conflicts(protocol["conflict_process_patterns"])
        if conflicts:
            raise RuntimeError(f"conflicting processes: {conflicts}")
        admission = admission_check(protocol, output)
        output.mkdir(parents=False, exist_ok=False)
        if baseline_builder is None:
            import torch
            baseline = adapter_manifest(torch, _binding(protocol["checkpoint"], "v8 checkpoint"))
        else:
            baseline = baseline_builder(_binding(protocol["checkpoint"], "v8 checkpoint"))
        json_write(output / "parent-adapter-manifest.json", baseline)
        json_write(output / "RUN.json", {"pid": os.getpid(), "buckets": list(BUCKETS),
                                         "admission": admission})
        for bucket, case in zip(BUCKETS, cases, strict=True):
            child_output = output / f"bucket-{bucket:04d}"
            if child_runner is None:
                command = [sys.executable, str(Path(__file__).resolve()), "--child", str(bucket),
                           "--protocol", str(protocol_path), "--output", str(child_output),
                           "--lock-fd", str(lock_stream.fileno())]
                try:
                    completed = subprocess.run(
                        command, check=False, timeout=protocol["child_timeout_seconds"],
                        pass_fds=(lock_stream.fileno(),),
                    )
                    code = completed.returncode
                except subprocess.TimeoutExpired:
                    code = 124  # subprocess.run killed and reaped only this owned child.
            else:
                code = child_runner(bucket, child_output)
            if code == 0:
                done = child_output / "DONE.json"
                exit_record = child_output / "exit.json"
                try:
                    recorded = json.loads(exit_record.read_text())
                except (OSError, json.JSONDecodeError):
                    recorded = {}
                if (not done.is_file() or recorded.get("exit_code") != 0
                        or recorded.get("status") != "done"):
                    code = 1
            if code:
                if not child_output.exists():
                    child_output.mkdir()
                if not (child_output / "FAILED.json").exists():
                    json_write(child_output / "FAILED.json", {"bucket": bucket, "error": "child process failed"})
                if not (child_output / "exit.json").exists():
                    json_write(child_output / "exit.json", {"bucket": bucket, "exit_code": code, "status": "failed"})
                json_write(output / "FAILED.json", {"bucket": bucket, "exit_code": code,
                                                     "remaining_buckets_aborted": [b for b in BUCKETS if b > bucket]})
                json_write(output / "exit.json", {"exit_code": code, "status": "failed", "bucket": bucket})
                raise RuntimeError(f"bucket {bucket} child failed with exit code {code}")
        json_write(output / "DONE.json", {"buckets": list(BUCKETS), "fresh_children": 4})
        json_write(output / "exit.json", {"exit_code": 0, "status": "done"})
    finally:
        fcntl.flock(lock_stream, fcntl.LOCK_UN)
        lock_stream.close()  # The persistent lock file is intentionally never unlinked.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--child", type=int, choices=BUCKETS)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lock-fd", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = json.loads(args.protocol.read_text())
    if args.child is not None:
        if args.lock_fd is None:
            raise ValueError("child requires the inherited canonical MPS lock fd")
        _validated_lock_fd(protocol, args.lock_fd)
        cases = validate_protocol(protocol, args.output)
        case = cases[BUCKETS.index(args.child)]
        return execute_child(protocol, case, args.child, args.output, real_runner)
    cases = validate_protocol(protocol, args.output)
    if args.validate_only:
        print(json.dumps({"valid": True, "gpu_used": False,
                          "selected_case_ids": [case["id"] for case in cases]}, sort_keys=True))
        return 0
    orchestrate(args.protocol, protocol, cases, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
