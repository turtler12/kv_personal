#!/usr/bin/env python3
"""Validate and coordinate the reviewed CUDA mechanism diagnostic."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
from types import ModuleType
from typing import Any, Callable, Iterator, Mapping, Sequence, cast

REMOTE_BASE = Path("/home/ubuntu/model-mesh-20260926")
ROOT = REMOTE_BASE / "long-context-mechanism-cuda-v1"
SCHEMA = "cross-family-mechanism-cuda-protocol/v1"
OUTPUT_NAME = "cuda-v1"
STAGE_FREE_BYTES = 33_674_481_669
STAGED_INPUT_BYTES = 9_968_490_500
STAGING_DESTINATION = str(ROOT / "inputs-v1")
CHILD_TIMEOUT_SECONDS = 3_600
SUPERVISOR_TIMEOUT_SECONDS = 3_900
REQUIRED_BINDINGS = {
    "coordinator", "launcher", "port_runner", "device_adapter", "numerical_runner",
    "scorer", "preparer", "prepared_metadata", "train_cases", "data_manifest",
    "capture_manifest", "capture_storage", "codec", "curriculum_data",
    "selected_checkpoint", "frozen_helper", "input_mapping", "staging_manifest", "plan",
    "input_staging", "staging_receipt",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def binding_path(record: Mapping[str, Any]) -> Path:
    if set(record) != {"path", "sha256", "bytes"}:
        raise ValueError("file binding needs exactly path, sha256 and bytes")
    path = Path(str(record["path"]))
    if (not path.is_absolute() or path.is_symlink() or not path.is_file()
            or not path.resolve().is_relative_to(REMOTE_BASE)
            or path.stat().st_size != record["bytes"]
            or file_sha256(path) != record["sha256"]):
        raise ValueError(f"bound file changed: {path}")
    return path.resolve()


def load_module(name: str, path: Path) -> ModuleType:
    if name in sys.modules:
        raise ValueError(f"module already loaded: {name}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _output(protocol: Mapping[str, Any], requested: Path, *, child: bool) -> Path:
    parent = ROOT / OUTPUT_NAME
    if protocol.get("output_root") != str(parent):
        raise ValueError("CUDA output root changed")
    expected = parent / "evaluation" if child else parent
    if requested.resolve() != expected.resolve() or requested.exists():
        raise ValueError("parent/child output path changed or already exists")
    return expected


def _mapping_closure(protocol: Mapping[str, Any], paths: Mapping[str, Path], port: Any) -> None:
    mapping = json.loads(paths["input_mapping"].read_text())
    port.validate_input_mapping(mapping, protocol["bindings"]["input_mapping"])
    payload = mapping["transfer_payload"]["only_large_or_scientific_binary_inputs_needed"]
    mapped_checkpoint = payload[0]
    checkpoint = protocol["bindings"]["selected_checkpoint"]
    if (checkpoint["bytes"], checkpoint["sha256"]) != (
        mapped_checkpoint["bytes"], mapped_checkpoint["sha256"],
    ):
        raise ValueError("staged mapper differs from input mapping")
    shards = payload[1:]
    captures = protocol.get("capture_files")
    if not isinstance(captures, list) or len(captures) != 24:
        raise ValueError("protocol needs exactly 24 staged capture bindings")
    for expected, actual in zip(shards, captures, strict=True):
        path = binding_path({key: actual[key] for key in ("path", "sha256", "bytes")})
        if (actual.get("case_id"), actual.get("capture_index"), actual["sha256"], actual["bytes"]
                ) != (expected["case_id"], expected["capture_index"],
                       expected["compressed"]["sha256"], expected["compressed"]["bytes"]):
            raise ValueError("staged capture differs from input mapping")
        capture_root = Path(str(protocol["capture_root"])).resolve()
        if path.parent != capture_root / "shards":
            raise ValueError("staged capture is outside the reviewed capture root")
    model = protocol.get("target_model")
    if not isinstance(model, dict) or not isinstance(model.get("files"), list):
        raise ValueError("target model binding is missing")
    model_root = Path(str(model.get("path"))).resolve()
    if not model_root.is_dir() or not model_root.is_relative_to(REMOTE_BASE):
        raise ValueError("target model root is invalid")
    actual_model = []
    for record in model["files"]:
        path = binding_path(record)
        if path.parent != model_root:
            raise ValueError("target model file escapes model root")
        actual_model.append((path.name, record["bytes"], record["sha256"]))
    expected_model = sorted(
        (Path(row["path"]).name, row["bytes"], row["sha256"])
        for row in mapping["target_model"]["local_artifacts"]
    )
    if sorted(actual_model) != expected_model:
        raise ValueError("staged target model inventory changed")
    source_names = {"capture_manifest": "capture_manifest", "capture_storage": "capture_store",
                    "codec": "codec", "curriculum_data": "capture_data",
                    "prepared_metadata": "prepared_metadata"}
    for binding_name, mapping_name in source_names.items():
        expected = mapping["source_bindings"][mapping_name]
        actual = protocol["bindings"][binding_name]
        if (actual["sha256"], actual["bytes"]) != (expected["sha256"], expected["bytes"]):
            raise ValueError(f"remote {binding_name} differs from original identity")


def _staging_closure(paths: Mapping[str, Path]) -> None:
    manifest = json.loads(paths["staging_manifest"].read_text())
    receipt = json.loads(paths["staging_receipt"].read_text())
    files = manifest.get("files")
    destination = STAGING_DESTINATION
    if (manifest.get("schema") != "cross-family-mechanism-cuda-staging-upload/v1"
            or manifest.get("remote_destination_root") != destination
            or not isinstance(files, list) or len(files) != 35
            or manifest.get("total_bytes") != STAGED_INPUT_BYTES
            or sum(row.get("bytes", -1) for row in files) != STAGED_INPUT_BYTES):
        raise ValueError("staging upload manifest changed")
    for row in files:
        binding_path({"path": row["remote_path"], "sha256": row["sha256"],
                      "bytes": row["bytes"]})
    validate_staging_receipt(receipt, paths["staging_manifest"], paths["input_staging"])


def validate_staging_receipt(receipt: Mapping[str, Any], manifest: Path,
                             staging_script: Path) -> None:
    if (receipt.get("schema") != "cross-family-mechanism-cuda-input-staging/v1"
            or receipt.get("host") != "192.222.52.111"
            or receipt.get("destination_root") != STAGING_DESTINATION
            or receipt.get("verified_files") != 35
            or receipt.get("verified_bytes") != STAGED_INPUT_BYTES
            or receipt.get("exact_staged_closure") is not True
            or receipt.get("all_file_hashes_and_sizes_verified") is not True
            or receipt.get("exclusive_destination") is not True
            or receipt.get("gpu_started") is not False
            or receipt.get("model_loaded") is not False
            or receipt.get("quality_certified") is not False
            or receipt.get("manifest") != {
                "path": str(manifest), "sha256": file_sha256(manifest),
                "bytes": manifest.stat().st_size,
            }
            or receipt.get("staging_script") != {
                "path": str(staging_script), "sha256": file_sha256(staging_script),
                "bytes": staging_script.stat().st_size,
            }):
        raise ValueError("host staging receipt is incomplete")


def validate_protocol(protocol_path: Path, output: Path, *, child: bool) -> dict[str, Any]:
    raw = protocol_path.read_bytes()
    protocol = json.loads(raw)
    if (protocol.get("schema") != SCHEMA or protocol.get("cases") != 24
            or protocol.get("repeats") != 2 or protocol.get("expected_rows") != 240
            or protocol.get("arms")
            != ["native", "mapped", "fact_hybrid", "nonfact_hybrid", "native_clone"]
            or protocol.get("max_new_tokens") != 16 or protocol.get("seed") != 20261008
            or protocol.get("min_host_memory_fraction") != 0.70
            or protocol.get("stage_free_bytes") != STAGE_FREE_BYTES
            or protocol.get("child_timeout_seconds") != CHILD_TIMEOUT_SECONDS
            or protocol.get("supervisor_timeout_seconds") != SUPERVISOR_TIMEOUT_SECONDS
            or protocol.get("training_allowed") is not False
            or protocol.get("quality_certified") is not False):
        raise ValueError("CUDA mechanism protocol constants changed")
    _output(protocol, output, child=child)
    bindings = protocol.get("bindings")
    if not isinstance(bindings, dict) or set(bindings) != REQUIRED_BINDINGS:
        raise ValueError("direct binding closure changed")
    paths = {name: binding_path(record) for name, record in bindings.items()}
    if paths["coordinator"] != Path(__file__).resolve():
        raise ValueError("coordinator binding does not name this file")
    patterns = protocol.get("conflict_process_patterns")
    if (not isinstance(patterns, list)
            or not all(any(f"{paths['coordinator']} {mode}" in pattern for pattern in patterns)
                       for mode in ("--run", "--child"))):
        raise ValueError("coordinator process-conflict patterns changed")
    for group in ("implementation_files", "preparation_files"):
        values = protocol.get(group)
        if not isinstance(values, list):
            raise ValueError(f"{group} is not a bound file list")
        for record in values:
            binding_path(record)
    runtime = protocol.get("runtime")
    packages = runtime.get("packages") if isinstance(runtime, dict) else None
    if (not isinstance(runtime, dict)
            or set(runtime) != {"python", "packages", "cuda", "driver"}
            or runtime["python"] != platform.python_version()
            or runtime["driver"] != "580.105.08"
            or not isinstance(packages, dict) or set(packages)
            != {"torch", "transformers", "tokenizers", "numpy", "safetensors"}
            or {name: importlib.metadata.version(name) for name in packages} != packages):
        raise ValueError("runtime package versions changed")
    # runner.py contains no Torch import and is safe in validate-only.
    port = load_module("mechanism_cuda_port_validation", paths["port_runner"])
    port.validate_frozen_runner(
        SimpleFileModule(paths["numerical_runner"]), bindings["numerical_runner"],
    )
    _mapping_closure(protocol, paths, port)
    _staging_closure(paths)
    metadata = json.loads(paths["prepared_metadata"].read_text())
    train_cases = json.loads(paths["train_cases"].read_text())
    selected_ids = [row.get("id") for row in metadata.get("cases", [])]
    mapping_ids = json.loads(paths["input_mapping"].read_text())["case_identity"]["ordered_case_ids"]
    train_ids = {row.get("id") for row in train_cases}
    if (selected_ids != mapping_ids or len(train_ids) != 256
            or not set(selected_ids).issubset(train_ids)):
        raise ValueError("prepared TRAIN case closure changed")
    for name in ("train_cases", "data_manifest", "capture_manifest"):
        expected = metadata["input_bindings"][name]
        actual = bindings[name]
        if (actual["sha256"], actual["bytes"]) != (expected["sha256"], expected["bytes"]):
            raise ValueError(f"remote {name} differs from prepared metadata identity")
    lock_path = Path(str(protocol.get("lock_path")))
    lock = lock_path.stat()
    if (not lock_path.is_absolute() or lock_path.is_symlink() or not lock_path.is_file()
            or not lock_path.resolve().is_relative_to(REMOTE_BASE)
            or (lock.st_dev, lock.st_ino) != (protocol.get("lock_device"), protocol.get("lock_inode"))):
        raise ValueError("persistent CUDA lock identity changed")
    if protocol.get("expected_gpu") != {
        "logical_device": "cuda:0", "physical_index": 1,
        "uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e", "protected_pid": 68068,
        "protected_process_name": "/home/ubuntu/ultravox-live-venv/bin/python",
        "driver": "580.105.08",
    }:
        raise ValueError("reviewed CUDA device identity changed")
    digest = hashlib.sha256(raw).hexdigest()
    if file_sha256(protocol_path) != digest:
        raise ValueError("protocol changed during validation")
    return {"protocol": protocol, "paths": paths, "protocol_path": protocol_path.resolve(),
            "protocol_sha256": digest, "metadata": metadata, "train_cases": train_cases,
            "port": port}


class SimpleFileModule:
    """Expose a bound file path plus frozen schedule constants without importing Torch."""

    ARMS = ("native", "mapped", "fact_hybrid", "nonfact_hybrid", "native_clone")
    REPEATS = 2
    EXPECTED_CASES = 24
    MAX_NEW_TOKENS = 16

    def __init__(self, path: Path) -> None:
        self.__file__ = str(path)


def read_meminfo() -> str:
    return Path("/proc/meminfo").read_text()


def nvidia_snapshot(device: Any, *, runner: Callable[..., Any] = subprocess.run) -> dict[str, Any]:
    gpu = runner(
        ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version,memory.total,memory.free",
         "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True,
    )
    processes = runner(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
         "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True,
    )
    rows = device.parse_gpu_rows(gpu.stdout)
    selected = next((row for row in rows if row["index"] == 1), None)
    if selected is None:
        raise RuntimeError("physical GPU1 is absent")
    return {"gpu": selected, "processes": device.parse_process_rows(processes.stdout)}


def disk_admission(output: Path, label: str) -> dict[str, Any]:
    logits = output / "last-suffix-logits"
    committed = sum(path.stat().st_size for path in logits.glob("*.pt")) if logits.exists() else 0
    if committed > 146_800_640:
        raise RuntimeError("serialized logits exceeded the frozen aggregate bound")
    required = STAGE_FREE_BYTES - committed
    free = shutil.disk_usage(output).free
    if free < required:
        raise RuntimeError(f"CUDA diagnostic disk admission failed: {free} < {required}")
    return {"label": label, "free_bytes": free, "required_bytes": required,
            "committed_logit_bytes": committed, "unix": time.time()}


class SelectedCaptureStore:
    """Verify only the 24 staged shards while retaining original manifest indices."""

    def __init__(self, manifest: dict[str, Any], selected: Sequence[Mapping[str, Any]], *,
                 capture_root: Path, scratch: Path, codec: Any, capture_data: Any,
                 geometry: Any, torch_module: Any) -> None:
        self.entries = tuple(manifest["captures"])
        self.selected = {int(row["capture_index"]): dict(row) for row in selected}
        if len(self.entries) != 256 or len(self.selected) != 24:
            raise ValueError("selected capture store closure changed")
        self.root, self.scratch = capture_root, scratch
        self.codec, self.capture_data = codec, capture_data
        self.geometry, self.torch = geometry, torch_module
        for index, record in self.selected.items():
            entry = self.entries[index]
            path = self.root / entry["path"]
            if (entry["case_id"] != record["case_id"] or path.resolve() != Path(record["path"]).resolve()
                    or entry["codec"]["compressed"]
                    != {"bytes": record["bytes"], "sha256": record["sha256"]}):
                raise ValueError("staged selected capture differs from frozen manifest")

    @contextmanager
    def open_verified(self, index: int) -> Iterator[dict[str, Any]]:
        if index not in self.selected:
            raise IndexError("capture was not selected for this diagnostic")
        entry = self.entries[index]
        path = self.root / entry["path"]
        loaded: Any = None
        source: Any = None
        independent_source: Any = None
        try:
            with self.codec.decode_to_verified_spool(
                path, entry["codec"], spool_dir=self.scratch,
            ) as raw:
                loaded = self.torch.load(raw, map_location="cpu", weights_only=True, mmap=True)
                if not isinstance(loaded, dict):
                    raise ValueError("decoded capture is not a dictionary")
                verified = self.capture_data.capture_manifest_entry(
                    raw, root=raw.parent, index=index, case_id=entry["case_id"],
                    capture=loaded, geometry=self.geometry,
                )
                if (verified["bytes"] != entry["codec"]["raw"]["bytes"]
                        or verified["sha256"] != entry["codec"]["raw"]["sha256"]
                        or any(verified[name] != entry[name] for name in
                               ("source", "target", "source_tokens", "target_tokens"))):
                    raise ValueError("decoded selected capture identity changed")
                source = loaded.get("source")
                if source is None:
                    raise ValueError("decoded selected capture lacks source content")
                independent_source = source.detach().clone()
                if (independent_source.dtype != source.dtype
                        or independent_source.shape != source.shape
                        or independent_source.device.type != "cpu"
                        or not bool(self.torch.equal(independent_source, source))):
                    raise ValueError("independent source clone changed capture geometry")
                # Release both mmap-backed K/V tensors before the caller maps the
                # source.  The frozen numerical runner retains its yielded locals
                # after this context, so only this independent source clone may
                # cross the adapter boundary.
                loaded = None
                source = None
                gc.collect()
            # The verified spool has been closed and removed before the independent
            # source-only capture is exposed to the numerical runner.
            yield {"source": independent_source}
        finally:
            loaded = None
            source = None
            independent_source = None
            gc.collect()


def _case_tokens(tokenizer: Any, cases: list[dict[str, Any]], numerical: Any) -> None:
    for case in cases:
        prefix = tokenizer.encode(case["prefix"], add_special_tokens=False)
        suffix = tokenizer.encode(case["suffix"], add_special_tokens=False)
        answer = tokenizer.encode(case["answer"], add_special_tokens=False)
        if (len(prefix) != case["target_prefix_tokens"]
                or len(suffix) != case["target_suffix_tokens"]
                or numerical.ids_sha256(prefix) != case["target_prefix_ids_sha256"]
                or numerical.ids_sha256(suffix) != case["target_suffix_ids_sha256"]
                or not answer):
            raise ValueError("live target tokenizer identity changed")
        case["gold_first_token_id"] = answer[0]


def construct_runtime(validated: dict[str, Any], output: Path, boundary: Any) -> tuple[Any, Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    protocol, paths = validated["protocol"], validated["paths"]
    if torch.version.cuda != protocol["runtime"]["cuda"]:
        raise ValueError("Torch CUDA runtime differs from reviewed protocol")
    torch.manual_seed(20261008)
    torch.cuda.manual_seed_all(20261008)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    boundary.before_model_load()
    numerical = load_module("mechanism_cuda_numerical", paths["numerical_runner"])
    prepare = load_module("mechanism_cuda_prepare", paths["preparer"])
    inputs = prepare.load_verified_inputs(paths["train_cases"], paths["data_manifest"],
                                          paths["capture_manifest"])
    cases = [dict(case) for case in prepare.select_balanced_cases(inputs.cases)]
    if [case["id"] for case in cases] != [row["id"] for row in validated["metadata"]["cases"]]:
        raise ValueError("runtime selected case order changed")
    model_root = protocol["target_model"]["path"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_root, local_files_only=True, use_fast=True, trust_remote_code=False,
    )
    _case_tokens(tokenizer, cases, numerical)
    target = cast(Any, AutoModelForCausalLM.from_pretrained(
        model_root, local_files_only=True, trust_remote_code=False,
        torch_dtype=torch.float16, attn_implementation="eager",
    )).to("cuda:0").eval().requires_grad_(False)
    helper = load_module("mechanism_cuda_archive", paths["frozen_helper"])
    implementation = helper.load_archived_implementation(protocol)
    checkpoint = torch.load(paths["selected_checkpoint"], map_location="cpu", weights_only=True)
    if (checkpoint.get("shape") != [22, 512, 36, 2048] or checkpoint.get("rank") != 64
            or checkpoint.get("step") != 256 or checkpoint.get("alignment") != "overlap"
            or checkpoint.get("source") != numerical.SOURCE_PATH
            or checkpoint.get("target") != numerical.TARGET_PATH):
        raise ValueError("selected mapper metadata changed")
    mapper = implementation.CacheTranslator(*checkpoint["shape"], rank=checkpoint["rank"])
    mapper.load_state_dict(checkpoint["state_dict"], strict=True)
    mapper = mapper.float().to("cuda:0").eval().requires_grad_(False)
    checkpoint_metadata = {key: value for key, value in checkpoint.items() if key != "state_dict"}
    del checkpoint
    capture_data = load_module("mechanism_cuda_capture_data", paths["curriculum_data"])
    codec = load_module("mechanism_cuda_codec", paths["codec"])
    scratch = output / "scratch"
    scratch.mkdir()
    captures = SelectedCaptureStore(
        inputs.capture_manifest, protocol["capture_files"],
        capture_root=Path(protocol["capture_root"]), scratch=scratch, codec=codec,
        capture_data=capture_data, geometry=capture_data.CaptureGeometry(22, 512, 36, 2048),
        torch_module=torch,
    )
    runtime = numerical.DiagnosticRuntime(
        target, tokenizer, mapper, captures, implementation, prepare.transplant_kv,
        protocol["bindings"]["selected_checkpoint"], checkpoint_metadata,
        torch.device("cuda:0"), lambda: torch.cuda.synchronize(0),
    )
    return numerical, runtime, cases


def _revalidate(validated: Mapping[str, Any]) -> None:
    protocol = validated["protocol"]
    for record in protocol["bindings"].values():
        binding_path(record)
    for group in ("implementation_files", "preparation_files"):
        for record in protocol[group]:
            binding_path(record)
    for record in protocol["capture_files"]:
        binding_path({key: record[key] for key in ("path", "sha256", "bytes")})
    for record in protocol["target_model"]["files"]:
        binding_path(record)
    if file_sha256(validated["protocol_path"]) != validated["protocol_sha256"]:
        raise ValueError("protocol changed during execution")


def evaluate(validated: dict[str, Any], output: Path) -> dict[str, Any]:
    import torch

    protocol, paths = validated["protocol"], validated["paths"]
    device = load_module("mechanism_cuda_device", paths["device_adapter"])
    latest_disk: dict[str, Any] = {}

    def external(label: str) -> None:
        latest_disk.clear()
        latest_disk.update(disk_admission(output, label))

    def record(event: dict[str, Any]) -> None:
        disk = (disk_admission(output, "after-cleanup")
                if event.get("label") == "after-cleanup" else dict(latest_disk))
        append_jsonl(output / "resource-events.jsonl", {**event, "disk": disk})

    boundary = device.CUDADeviceBoundary(
        torch_module=torch, snapshot=lambda: nvidia_snapshot(device), meminfo=read_meminfo,
        external_admission=external, record=record,
    )
    numerical: Any = None
    runtime: Any = None
    primary: tuple[type[BaseException], BaseException, Any] | None = None
    outcome: dict[str, Any] | None = None
    cleanup: dict[str, Any] | None = None
    try:
        numerical, runtime, cases = construct_runtime(validated, output, boundary)
        result = validated["port"].execute_cuda_diagnostic(
            numerical, protocol["bindings"]["numerical_runner"],
            json.loads(paths["input_mapping"].read_text()),
            protocol["bindings"]["input_mapping"], runtime, cases,
            validated["metadata"], output, boundary,
        )
        scorer = load_module("mechanism_cuda_scorer", paths["scorer"])
        rows = [json.loads(line) for line in (output / "rows.jsonl").read_text().splitlines()]
        score = scorer.score_rows(cases, rows, output, expected_vocab=151936)
        write_json(output / "descriptive-score.json", score)
        write_json(output / "execution-evidence.json", result)
        if not score.get("numerical_validity_passed"):
            raise RuntimeError("numerical parity validity failed")
        _revalidate(validated)
        outcome = {"rows": 240, "numerical_validity_passed": True,
                   "quality_certified": False, "training_performed": False}
    except BaseException:
        primary = cast(Any, sys.exc_info())
    finally:
        runtime = None
        numerical = None
        gc.collect()
        if boundary.state in {"preload-admitted", "running", "complete"}:
            try:
                cleanup = cast(dict[str, Any], boundary.cleanup())
                scratch = output / "scratch"
                cleanup["scratch_files_remaining"] = (
                    sorted(path.name for path in scratch.iterdir()) if scratch.exists() else []
                )
                write_json(output / "cleanup.json", cleanup)
                if cleanup["scratch_files_remaining"]:
                    raise RuntimeError("decoded capture scratch was not emptied")
            except BaseException as cleanup_error:
                if primary is None:
                    raise
                try:
                    write_json(output / "cleanup-after-failure.json", {
                        "error": repr(cleanup_error), "traceback": traceback.format_exc(),
                        "primary_error": repr(primary[1]),
                    })
                except OSError:
                    pass
    if primary is not None:
        raise primary[1].with_traceback(primary[2])
    if outcome is None or cleanup is None:
        raise RuntimeError("CUDA diagnostic ended without outcome or cleanup evidence")
    return {**outcome, "cleanup": cleanup}


def execute_stage(output: Path, operation: Callable[[], dict[str, Any]]) -> int:
    output.mkdir(parents=False, exist_ok=False)
    write_json(output / "RUN.json", {"pid": os.getpid(), "unix": time.time()})
    phase = "operation"
    try:
        result = operation()
        phase = "done-publication"
        write_json(output / "DONE.json", result)
        phase = "exit-publication"
        write_json(output / "exit.json", {"status": "done", "exit_code": 0})
        return 0
    except BaseException as error:
        failure = {"phase": phase, "error": repr(error), "traceback": traceback.format_exc(),
                   "terminal_state": "failed", "done_present": (output / "DONE.json").exists()}
        try:
            write_json(output / "FAILED.json", failure)
            if not (output / "exit.json").exists():
                write_json(output / "exit.json", {"status": "failed", "exit_code": 1})
        except OSError as recording_error:
            print(json.dumps({**failure, "recording_error": repr(recording_error)}),
                  file=sys.stderr, flush=True)
        return 1


def _lock_fd(protocol: Mapping[str, Any], descriptor: int) -> None:
    stat = os.fstat(descriptor)
    if (stat.st_dev, stat.st_ino) != (protocol["lock_device"], protocol["lock_inode"]):
        raise ValueError("inherited lock descriptor identity changed")


def _reap_child(process: Any, timeout: float = 30.0) -> None:
    if process.poll() is not None:
        process.wait()
        return
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=timeout)


def completed(output: Path) -> dict[str, Any]:
    if ((output / "FAILED.json").exists() or not (output / "DONE.json").is_file()
            or json.loads((output / "exit.json").read_text())
            != {"status": "done", "exit_code": 0}):
        raise RuntimeError("child terminal evidence is incomplete")
    return json.loads((output / "DONE.json").read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--child", action="store_true")
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--lock-fd", type=int)
    args = parser.parse_args()
    validated = validate_protocol(args.protocol, args.output, child=args.child)
    if args.validate_only:
        print(json.dumps({"validated": True, "torch_imported": "torch" in sys.modules,
                          "gpu_execution_performed": False}))
        return 0
    if args.lock_fd is None:
        raise ValueError("execution requires inherited persistent lock descriptor")
    _lock_fd(validated["protocol"], args.lock_fd)
    if args.child:
        return execute_stage(args.output, lambda: evaluate(validated, args.output))

    def parent_operation() -> dict[str, Any]:
        child_output = args.output / "evaluation"
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child",
                   "--protocol", str(args.protocol.resolve()), "--output", str(child_output),
                   "--lock-fd", str(args.lock_fd)]
        write_json(args.output / "child-command.json", {"command": command,
                   "protocol_sha256": validated["protocol_sha256"]})
        with (args.output / "child.log").open("x") as log:
            process = subprocess.Popen(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                pass_fds=(args.lock_fd,),
            )
            try:
                code = process.wait(timeout=CHILD_TIMEOUT_SECONDS)
            except BaseException:
                _reap_child(process)
                raise
        if code != 0:
            raise RuntimeError(f"CUDA diagnostic child exited {code}")
        return completed(child_output)

    return execute_stage(args.output, parent_operation)


if __name__ == "__main__":
    os.environ.update({
        "CUDA_VISIBLE_DEVICES": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "NVIDIA_TF32_OVERRIDE": "0", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false", "USE_TF": "0", "USE_FLAX": "0",
    })
    raise SystemExit(main())
