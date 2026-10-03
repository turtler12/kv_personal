#!/usr/bin/env python3
"""One-child MPS execution pilot for eight one-question gradient microbatches."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Callable, Sequence


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCHEMA = "cross-family-long-context-microbatch-probe/v1"
BASE_SCHEMA = "cross-family-long-context-memory-probe/v1"
BUCKET = 1024
PREFIX_TOKENS = 1027
MEMORY_FRACTION = 0.75
MIN_DISK_FREE_BYTES = 30 * 1024**3
MIN_MEMORY_FREE_PERCENT = 70
CHILD_TIMEOUT_SECONDS = 600
MICROBATCH_CHANGE = {
    "callable": "microbatch_training_step",
    "questions": 8,
    "microbatch_size": 1,
    "gradient_accumulation_steps": 8,
    "optimizer_steps": 1,
    "evaluation": False,
    "generation": False,
    "unchanged_experiment_train": False,
}
CONCLUSIONS = {
    "quality": False,
    "speed": False,
    "training_benefit": False,
    "checkpoint_selection": False,
}
DEFAULT_OLD_DRIVER = HERE.parent / "memory_probe.py"
DEFAULT_MICROBATCH = HERE.parent / "training-v1" / "microbatch_training.py"
DEFAULT_MICROBATCH_TESTS = HERE.parent / "training-v1" / "test_microbatch_training.py"
DEFAULT_PLAN = HERE / "PLAN.md"
DEFAULT_PRIOR_FAILURE = HERE.parent / "memory-mps-v1" / "bucket-1024" / "FAILED.json"


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def binding(binding_value: Any, label: str) -> Path:
    if not isinstance(binding_value, dict) or not {
        "path", "sha256", "bytes"
    } <= set(binding_value):
        raise ValueError(f"{label} must bind path, sha256 and bytes")
    path = resolve(binding_value["path"])
    if not path.is_file():
        raise ValueError(f"{label} is missing: {path}")
    if path.stat().st_size != binding_value["bytes"] or file_sha(path) != binding_value["sha256"]:
        raise ValueError(f"{label} binding changed: {path}")
    return path


def load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def json_write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_event(path: Path, value: dict[str, Any]) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def validate_protocol(
    protocol: dict[str, Any], output_root: Path, base_validation_output: Path,
) -> tuple[ModuleType, dict[str, Any], dict[str, Any]]:
    required = {
        "schema", "execution_only", "training_enabled", "quality_certified",
        "conclusions", "base_protocol", "old_driver", "launcher",
        "microbatch_training", "microbatch_tests", "output_root", "selected_case",
        "microbatch_change", "preparation_files", "lock_path", "lock_device", "lock_inode",
        "min_disk_free_bytes", "min_memory_free_percent", "child_timeout_seconds",
        "conflict_process_patterns",
    }
    if set(protocol) != required or protocol.get("schema") != SCHEMA:
        raise ValueError("unexpected outer protocol schema or fields")
    if protocol.get("execution_only") is not True or protocol.get("training_enabled") is not True:
        raise ValueError("outer protocol must enable execution-only training")
    if protocol.get("quality_certified") is not False or protocol.get("conclusions") != CONCLUSIONS:
        raise ValueError("outer protocol overstates permitted conclusions")
    if protocol.get("microbatch_change") != MICROBATCH_CHANGE:
        raise ValueError("microbatch execution change is not explicit and exact")
    if resolve(protocol["output_root"]) != output_root.resolve():
        raise ValueError("requested output differs from outer protocol")
    if protocol.get("min_disk_free_bytes") != MIN_DISK_FREE_BYTES:
        raise ValueError("disk admission threshold changed")
    if protocol.get("min_memory_free_percent") != MIN_MEMORY_FREE_PERCENT:
        raise ValueError("memory admission threshold changed")
    if protocol.get("child_timeout_seconds") != CHILD_TIMEOUT_SECONDS:
        raise ValueError("child timeout changed")
    patterns = protocol.get("conflict_process_patterns")
    if (
        not isinstance(patterns, list) or not patterns
        or any(not isinstance(item, str) or not item for item in patterns)
    ):
        raise ValueError("conflict process patterns must be explicit strings")

    launcher = binding(protocol["launcher"], "launcher")
    if launcher != Path(__file__).resolve():
        raise ValueError("launcher binding does not name this wrapper")
    old_path = binding(protocol["old_driver"], "old driver")
    if old_path != DEFAULT_OLD_DRIVER:
        raise ValueError("old driver binding does not name frozen memory_probe.py")
    microbatch_path = binding(protocol["microbatch_training"], "microbatch training")
    tests_path = binding(protocol["microbatch_tests"], "microbatch tests")
    if microbatch_path != DEFAULT_MICROBATCH or tests_path != DEFAULT_MICROBATCH_TESTS:
        raise ValueError("microbatch bindings do not name the reviewed implementation and tests")
    preparation = protocol.get("preparation_files")
    if not isinstance(preparation, list) or len(preparation) != 2:
        raise ValueError("outer protocol must bind the plan and original 1024 failure")
    prepared_paths = {
        binding(item, f"preparation file {index}")
        for index, item in enumerate(preparation)
    }
    if prepared_paths != {DEFAULT_PLAN, DEFAULT_PRIOR_FAILURE}:
        raise ValueError("preparation bindings differ from the plan and original 1024 failure")
    old = load_module(old_path, "frozen_long_context_memory_probe")
    if not all(callable(getattr(old, name, None)) for name in (
        "validate_protocol", "_open_canonical_lock", "_validated_lock_fd",
        "_admit_resources", "_process_conflicts", "adapter_manifest", "compare_adapter",
    )):
        raise ValueError("old driver lacks required reviewed helpers")
    base_path = binding(protocol["base_protocol"], "base protocol")
    base = json.loads(base_path.read_text())
    if base.get("schema") != BASE_SCHEMA:
        raise ValueError("base protocol is not protocol-v2 memory probe schema")
    chosen = old.validate_protocol(base, base_validation_output)
    case = next((item for item in chosen if item.get("bucket") == BUCKET), None)
    if case is None or case.get("target_prefix_tokens") != PREFIX_TOKENS:
        raise ValueError("base protocol no longer selects the 1027-token case")
    declared = protocol.get("selected_case")
    expected = {"bucket": BUCKET, "id": case["id"], "target_prefix_tokens": PREFIX_TOKENS}
    if declared != expected:
        raise ValueError("outer selected case differs from validated base protocol")
    for name in ("lock_path", "lock_device", "lock_inode"):
        if protocol.get(name) != base.get(name):
            raise ValueError("outer canonical lock binding differs from base protocol")
    if base.get("training", {}).get("memory_fraction") != MEMORY_FRACTION:
        raise ValueError("base memory fraction changed")
    if (
        base.get("min_disk_free_bytes") != MIN_DISK_FREE_BYTES
        or base.get("min_memory_free_percent") != MIN_MEMORY_FREE_PERCENT
        or base.get("child_timeout_seconds") != CHILD_TIMEOUT_SECONDS
    ):
        raise ValueError("base admission or timeout differs from outer protocol")
    microbatch = load_module(microbatch_path, "reviewed_long_context_microbatch_training")
    if not callable(getattr(microbatch, "microbatch_training_step", None)):
        raise ValueError("microbatch implementation lacks microbatch_training_step")
    return old, base, case


def validate_observation(
    observation: dict[str, Any], expected_training_ids: Sequence[Sequence[int]],
) -> None:
    result = observation.get("training_result")
    if not isinstance(result, dict):
        raise ValueError("microbatch training result is missing")
    for key, expected in (("questions", 8), ("target_forwards", 8), ("optimizer_steps", 1)):
        if result.get(key) != expected:
            raise ValueError(f"microbatch result has unexpected {key}")
    for name in ("loss", "grad_norm"):
        value = result.get(name)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise FloatingPointError(f"microbatch training emitted nonfinite {name}")
    if result["grad_norm"] <= 0 or result.get("finite_grad_norm") is not True:
        raise ValueError("microbatch gradient norm was not finite and positive")
    forwards = observation.get("target_forwards")
    if not isinstance(forwards, list) or len(forwards) != 9:
        raise ValueError("pilot requires exactly one capture and eight training forwards")
    capture = [row for row in forwards if row.get("stage") == "capture"]
    training = [row for row in forwards if row.get("stage") == "train"]
    if len(capture) != 1 or len(training) != 8:
        raise ValueError("target forward stages differ from one capture plus eight microbatches")
    first = capture[0]
    if (
        first.get("input_tokens") != PREFIX_TOKENS
        or first.get("batch_size") != 1
        or first.get("has_past_key_values") is not False
        or len(first.get("input_ids", [[]])[0]) != PREFIX_TOKENS
    ):
        raise ValueError("capture target forward is not the exact prefix-only B1 input")
    if len(expected_training_ids) != 8:
        raise ValueError("expected teacher-forcing audit requires eight inputs")
    for index, (row, expected_ids) in enumerate(zip(training, expected_training_ids, strict=True)):
        if (
            row.get("batch_size") != 1
            or row.get("has_past_key_values") is not True
            or row.get("cache_length") != PREFIX_TOKENS
            or row.get("input_ids") != [list(expected_ids)]
        ):
            raise ValueError(f"training forward {index} differs from exact B1 teacher forcing")
    if observation.get("base_weights_frozen") is not True:
        raise ValueError("source or target base weights changed or became trainable")
    update = observation.get("adapter_update")
    if not isinstance(update, dict) or update.get("nonzero_update") is not True:
        raise ValueError("adapter update comparison is missing or zero")


def real_runner(
    protocol: dict[str, Any], old: ModuleType, base: dict[str, Any],
    case: dict[str, Any], output: Path,
) -> dict[str, Any]:
    os.environ.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
    })
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable")
    torch.mps.set_per_process_memory_fraction(MEMORY_FRACTION)
    helper = old.load_helper(old._binding(base["frozen_helper"], "frozen helper loader"))
    implementation = helper.load_archived_implementation(base)
    microbatch = load_module(
        binding(protocol["microbatch_training"], "microbatch training child"),
        "reviewed_long_context_microbatch_training_child",
    )
    models = base["models"]
    args = SimpleNamespace(
        source=models["source"]["path"], target=models["target"]["path"], output=output,
        device="mps", seed=20261003, attention="eager", source_attention="sdpa",
        target_dtype="float16", alignment="overlap", rank=64, normalize_keys=False,
        lr=1e-5, weight_decay=0.001, mse_weight=0.05, steps=1, eval_every=1,
        all_queries=True, augment_queries=False, max_new_tokens=8,
    )
    exp = implementation.Experiment(args)
    exp.load(old._binding(base["checkpoint"], "v8 checkpoint"))
    assert exp.mapper is not None
    base_parameters = [
        parameter for model in (exp.source, exp.target) for parameter in model.parameters()
    ]
    if any(parameter.requires_grad or parameter.grad is not None for parameter in base_parameters):
        raise ValueError("source or target base weights are not frozen before training")
    base_versions = [parameter._version for parameter in base_parameters]
    events_path = output / "events.jsonl"
    forwards: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    stage = "capture"

    def sample(label: str) -> None:
        row: dict[str, Any] = {
            "type": "memory", "label": label,
            "observed_sample_not_hardware_peak": True,
        }
        for name in (
            "current_allocated_memory", "driver_allocated_memory", "recommended_max_memory"
        ):
            function: Any = getattr(torch.mps, name, None)
            value: Any = function() if callable(function) else None
            row[name] = int(value) if value is not None else None
        samples.append(row)
        append_event(events_path, row)

    def target_pre(_module: Any, call_args: Any, call_kwargs: Any) -> None:
        ids = call_kwargs.get("input_ids", call_args[0] if call_args else None)
        if ids is None:
            raise ValueError("audited target forward lacks input_ids")
        cache = call_kwargs.get("past_key_values")
        cache_length = None
        if cache is not None:
            cache_length = int(implementation.pairs(cache)[0][0].shape[-2])
        row = {
            "type": "target_forward", "stage": stage,
            "input_tokens": int(ids.shape[-1]), "batch_size": int(ids.shape[0]),
            "input_ids": ids.detach().cpu().tolist(),
            "has_past_key_values": cache is not None, "cache_length": cache_length,
        }
        forwards.append(row)
        append_event(events_path, row)

    def target_post(_module: Any, _args: Any, _kwargs: Any, _result: Any) -> None:
        sample(f"{stage}:target-forward-post")

    def backward_hook(gradient: Any) -> Any:
        sample("train:backward")
        return gradient

    pre_handle = exp.target.register_forward_pre_hook(target_pre, with_kwargs=True)
    post_handle = exp.target.register_forward_hook(target_post, with_kwargs=True)
    grad_handle = next(iter(exp.mapper.parameters())).register_hook(backward_hook)
    try:
        sample("model-loaded-v8-reset")
        captures = exp.capture([case])
        sample("capture-complete")
        if len(captures) != 1 or captures[0].get("target_tokens") != PREFIX_TOKENS:
            raise ValueError("single capture differs from selected 1027-token case")
        questions = implementation.enumerate_training_questions(case)
        eos = exp.target.generation_config.eos_token_id
        eos = eos[0] if isinstance(eos, list) else eos
        expected_training_ids = [
            implementation.pack_teacher_forcing(
                exp.target_tokenizer, [question], "cpu", eos
            )["input_ids"][0].tolist()
            for question in questions
        ]
        optimizer = torch.optim.AdamW(
            exp.mapper.parameters(), lr=1e-5, weight_decay=0.001, eps=1e-6,
            foreach=False,
        )
        stage = "train"
        sample("pretrain")
        training_result = microbatch.microbatch_training_step(
            mapper=exp.mapper, target=exp.target,
            target_tokenizer=exp.target_tokenizer, capture=captures[0],
            questions=questions, optimizer=optimizer,
            pack_teacher_forcing=implementation.pack_teacher_forcing,
            cache_from_content=implementation.cache_from_content,
            device=exp.device, normalize_keys=False, mse_weight=0.05,
            max_grad_norm=1.0,
        )
        exp.sync()
        sample("aftertrain")
        exp.save(output / "step-00001.pt", 1)
    finally:
        pre_handle.remove()
        post_handle.remove()
        grad_handle.remove()
    base_weights_frozen = all(
        not parameter.requires_grad and parameter.grad is None
        and parameter._version == version
        for parameter, version in zip(base_parameters, base_versions, strict=True)
    )
    adapter_update = old.compare_adapter(
        torch, old._binding(base["checkpoint"], "v8 checkpoint"),
        output / "step-00001.pt",
    )
    observation = {
        "training_result": training_result,
        "target_forwards": forwards,
        "expected_training_input_ids": expected_training_ids,
        "memory_samples": samples,
        "capture": {
            "source_tokens": captures[0]["source_tokens"],
            "target_tokens": captures[0]["target_tokens"],
        },
        "base_weights_frozen": base_weights_frozen,
        "adapter_update": adapter_update,
        "observed_samples_not_hardware_peaks": True,
        "quality_certified": False,
        "selection_allowed": False,
    }
    validate_observation(observation, expected_training_ids)
    return observation


def execute_child(
    protocol: dict[str, Any], old: ModuleType, base: dict[str, Any],
    case: dict[str, Any], output: Path,
    runner: Callable[..., dict[str, Any]] = real_runner,
) -> int:
    output.mkdir(parents=False, exist_ok=False)
    json_write(output / "RUN.json", {
        "bucket": BUCKET, "case_id": case["id"], "pid": os.getpid(),
        "target_prefix_tokens": PREFIX_TOKENS,
    })
    try:
        result = runner(protocol, old, base, case, output)
        json_write(output / "observation.json", result)
        json_write(output / "DONE.json", {"bucket": BUCKET, "case_id": case["id"]})
        json_write(output / "exit.json", {"exit_code": 0, "status": "done"})
        return 0
    except BaseException as error:
        json_write(output / "FAILED.json", {
            "bucket": BUCKET, "case_id": case["id"], "error": repr(error),
            "traceback": traceback.format_exc(),
        })
        json_write(output / "exit.json", {"exit_code": 1, "status": "failed"})
        return 1


def _close_parent_lock(lock_stream: Any) -> None:
    # Never call LOCK_UN here: parent and inherited child descriptors share one
    # open file description, so an explicit unlock would also drop the child's
    # exclusion. Closing only the parent's descriptor keeps the flock until the
    # child closes its inherited descriptor.
    lock_stream.close()


def orchestrate(
    protocol_path: Path, protocol: dict[str, Any], old: ModuleType,
    base: dict[str, Any], case: dict[str, Any], output: Path,
    *, child_runner: Callable[[Path, int], int] | None = None,
    admission_check: Callable[[dict[str, Any], Path], dict[str, Any]] | None = None,
) -> None:
    lock_stream = old._open_canonical_lock(base)
    try:
        fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        lock_stream.close()
        raise RuntimeError("canonical MPS benchmark lock is held") from error
    try:
        conflicts = old._process_conflicts(protocol["conflict_process_patterns"])
        if conflicts:
            raise RuntimeError(f"conflicting processes: {conflicts}")
        admission = (
            old._admit_resources(base, output)
            if admission_check is None else admission_check(base, output)
        )
        output.mkdir(parents=False, exist_ok=False)
        import torch
        parent_adapter = old.adapter_manifest(
            torch, old._binding(base["checkpoint"], "v8 checkpoint")
        )
        json_write(output / "parent-adapter-manifest.json", parent_adapter)
        json_write(output / "RUN.json", {
            "pid": os.getpid(), "fresh_children": 1, "bucket": BUCKET,
            "case_id": case["id"], "admission": admission,
        })
        child_output = output / "child"
        if child_runner is None:
            command = [
                sys.executable, str(Path(__file__).resolve()), "--child",
                "--protocol", str(protocol_path), "--output", str(child_output),
                "--lock-fd", str(lock_stream.fileno()),
            ]
            try:
                completed = subprocess.run(
                    command, check=False, timeout=CHILD_TIMEOUT_SECONDS,
                    pass_fds=(lock_stream.fileno(),),
                )
                code = completed.returncode
            except subprocess.TimeoutExpired:
                code = 124
        else:
            code = child_runner(child_output, lock_stream.fileno())
        if code == 0:
            try:
                recorded = json.loads((child_output / "exit.json").read_text())
            except (OSError, json.JSONDecodeError):
                recorded = {}
            if not (child_output / "DONE.json").is_file() or recorded != {
                "exit_code": 0, "status": "done"
            }:
                code = 1
        if code:
            if not child_output.exists():
                child_output.mkdir()
            if not (child_output / "FAILED.json").exists():
                json_write(child_output / "FAILED.json", {"error": "child process failed"})
            if not (child_output / "exit.json").exists():
                json_write(child_output / "exit.json", {"exit_code": code, "status": "failed"})
            json_write(output / "FAILED.json", {"exit_code": code, "child": "child"})
            json_write(output / "exit.json", {"exit_code": code, "status": "failed"})
            raise RuntimeError(f"microbatch child failed with exit code {code}")
        json_write(output / "DONE.json", {"fresh_children": 1, "bucket": BUCKET})
        json_write(output / "exit.json", {"exit_code": 0, "status": "done"})
    finally:
        _close_parent_lock(lock_stream)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--child", action="store_true")
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lock-fd", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    protocol = json.loads(args.protocol.read_text())
    if args.child:
        if args.lock_fd is None:
            raise ValueError("child requires inherited canonical lock fd")
        parent_output = args.output.parent
        old, base, case = validate_protocol(protocol, parent_output, args.output)
        old._validated_lock_fd(base, args.lock_fd)
        return execute_child(protocol, old, base, case, args.output)
    old, base, case = validate_protocol(protocol, args.output, args.output)
    if args.output.exists():
        raise ValueError(f"exclusive output already exists: {args.output}")
    if args.validate_only:
        print(json.dumps({
            "valid": True, "gpu_used": False, "case_id": case["id"],
            "target_prefix_tokens": PREFIX_TOKENS,
        }, sort_keys=True))
        return 0
    orchestrate(args.protocol, protocol, old, base, case, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
