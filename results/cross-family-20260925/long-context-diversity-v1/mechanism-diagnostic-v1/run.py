#!/usr/bin/env python3
"""Bound and supervise the target-only TRAIN intervention diagnostic."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, cast

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCHEMA = "cross-family-mechanism-protocol/v1"
STAGE_FREE_BYTES = 33_674_481_669
# The preceding recovery admitted 37,483,585,536B and observed 31,540,572,160B
# at its failed final gate. Preserve that full observed drop as launch margin.
EMPIRICAL_MARGIN_BYTES = 5_943_013_376
CHILD_TIMEOUT_SECONDS = 3600
VERSIONS = {"torch": "2.9.1", "transformers": "4.57.3", "tokenizers": "0.22.2",
            "numpy": "2.3.5", "safetensors": "0.7.0"}
DIRECT = ("numerical_runner", "scorer", "preparer", "prepared_metadata", "train_cases",
          "data_manifest", "capture_manifest", "capture_storage", "codec", "curriculum_data",
          "selected_checkpoint", "selection", "frozen_helper", "old_driver", "runner",
          "supervisor", "plan", "experiment", "preparation_review", "prior_release",
          "prior_completion_review", "prior_score", "prior_failure", "prior_supervisor_exit")


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def binding_path(value: dict[str, Any]) -> Path:
    path = Path(value["path"])
    path = path if path.is_absolute() else ROOT / path
    if not path.is_file() or path.stat().st_size != value["bytes"] or file_sha(path) != value["sha256"]:
        raise ValueError(f"binding changed: {path}")
    return path.resolve()


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load bound module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path: Path, value: Any) -> None:
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def append_json(path: Path, value: Any) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def validate_output(protocol: dict[str, Any], output: Path, *, child: bool) -> None:
    parent = ROOT / protocol["output_root"]
    if parent.parent.resolve() != HERE or parent.name != "mps-v1":
        raise ValueError("exclusive output root changed")
    expected = parent / "evaluation" if child else parent
    if output.resolve() != expected.resolve() or output.exists():
        raise ValueError("parent/child output path changed or already exists")


def prepare_case_tokens(tokenizer: Any, cases: list[dict[str, Any]]) -> None:
    def ids_sha(ids: list[int]) -> str:
        return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()

    for case in cases:
        ids = tokenizer.encode(case["prefix"], add_special_tokens=False)
        suffix = tokenizer.encode(case["suffix"], add_special_tokens=False)
        answer = tokenizer.encode(case["answer"], add_special_tokens=False)
        if (len(ids) != case["target_prefix_tokens"] or ids_sha(ids) != case["target_prefix_ids_sha256"]
                or len(suffix) != case["target_suffix_tokens"]
                or ids_sha(suffix) != case["target_suffix_ids_sha256"]):
            raise ValueError("live tokenizer changed prefix/suffix identity")
        if ids + suffix != tokenizer.encode(case["prefix"] + case["suffix"], add_special_tokens=False):
            raise ValueError("tokenization crosses the prefix/suffix split")
        if not answer or suffix + answer != tokenizer.encode(
            case["suffix"] + case["answer"], add_special_tokens=False,
        ):
            raise ValueError("tokenization crosses the suffix/answer split")
        case["gold_first_token_id"] = answer[0]


def validate_prior_evidence(protocol: dict[str, Any], paths: dict[str, Path]) -> None:
    release = json.loads(paths["prior_release"].read_text())
    review = json.loads(paths["prior_completion_review"].read_text())
    failure = json.loads(paths["prior_failure"].read_text())
    terminal = json.loads(paths["prior_supervisor_exit"].read_text())
    if (release.get("released") is not True
            or review.get("measurements_validated") is not True
            or review.get("runtime_success") is not False
            or review.get("resource_admission_passed") is not False
            or review.get("verdict") != "PASS_COMPLETED_MEASUREMENTS_WITH_FINAL_RESOURCE_FAILURE"
            or json.loads(paths["prior_score"].read_text()).get("rows") != 6144):
        raise ValueError("prior full heldout scoring/execution audit is incomplete")
    links = (
        (review["scorer_replay"]["score"], protocol["prior_score"]),
        (review["terminal_failure"]["child_failed"], protocol["prior_failure"]),
        (review["terminal_failure"]["supervisor_exit"], protocol["prior_supervisor_exit"]),
        (release["bindings"]["measurements_review"], protocol["prior_completion_review"]),
        (release["bindings"]["child_failure"], protocol["prior_failure"]),
        (release["bindings"]["supervisor_exit"], protocol["prior_supervisor_exit"]),
    )
    if any(left != right for left, right in links):
        raise ValueError("prior evidence bindings do not close over the reviewed run")
    expected_error = ("RuntimeError('recovery disk admission failed: free=31540572160, "
                      "committed=9200357, required=33554432000')")
    reviewed_protocol = review["provenance_and_freeze"]["runtime_record"]["recovery_protocol_file_sha256"]
    if (failure.get("error") != expected_error or 'admission("end")' not in failure.get("traceback", "")
            or terminal.get("exit_code") != 1 or terminal.get("driver_exit_code") != 1
            or terminal.get("protocol_sha256") != reviewed_protocol):
        raise ValueError("prior failure is not the reviewed final resource admission failure")


def validate(protocol: dict[str, Any], output: Path, *, child: bool) -> dict[str, Any]:
    if (protocol.get("schema") != SCHEMA or protocol.get("expected_rows") != 240
            or protocol.get("repeats") != 2 or protocol.get("cases") != 24
            or protocol.get("arms") != ["native", "mapped", "fact_hybrid", "nonfact_hybrid", "native_clone"]
            or protocol.get("max_new_tokens") != 16 or protocol.get("parity_tolerance") != 1e-5
            or protocol.get("bootstrap_seed") != 20261008 or protocol.get("bootstrap_resamples") != 10000
            or protocol.get("min_disk_free_bytes") != STAGE_FREE_BYTES
            or protocol.get("launch_min_free_bytes") != STAGE_FREE_BYTES + EMPIRICAL_MARGIN_BYTES
            or protocol.get("child_timeout_seconds") != CHILD_TIMEOUT_SECONDS
            or protocol.get("supervisor_timeout_seconds") != 3900
            or protocol.get("min_memory_free_percent") != 70 or protocol.get("memory_fraction") != .6
            or protocol.get("versions") != VERSIONS):
        raise ValueError("frozen mechanism design or resource bounds changed")
    observed_versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    if observed_versions != VERSIONS:
        raise ValueError("local package versions changed")
    validate_output(protocol, output, child=child)
    paths = {name: binding_path(protocol[name]) for name in DIRECT}
    if paths["runner"] != Path(__file__).resolve():
        raise ValueError("coordinator binding does not name the executing file")
    for value in protocol["implementation_files"] + protocol["preparation_files"]:
        binding_path(value)
    model = protocol["target_model"]
    for value in model["files"]:
        binding_path(value)
    prepare = load_module("mechanism_prepare_bound", paths["preparer"])
    inputs = prepare.load_verified_inputs(paths["train_cases"], paths["data_manifest"], paths["capture_manifest"])
    metadata = json.loads(paths["prepared_metadata"].read_text())
    if (metadata["case_ids_sha256"] != prepare.EXPECTED_IDS_SHA256
            or protocol["prepared_case_ids_sha256"] != prepare.EXPECTED_IDS_SHA256
            or protocol["prepared_metadata"]["sha256"] !=
            "72d9f5d4314b7a07561910736db3b8af56310ef840f7915b84e055a13e2e7df9"):
        raise ValueError("prepared intervention masks changed")
    selected = [dict(case) for case in prepare.select_balanced_cases(inputs.cases)]
    if [case["id"] for case in selected] != [case["id"] for case in metadata["cases"]]:
        raise ValueError("training selection changed")
    entries = inputs.capture_manifest["captures"]
    if max(entries[row["capture_index"]]["codec"]["raw"]["bytes"]
           for row in metadata["cases"]) != 174_575_621:
        raise ValueError("selected decoded scratch bound changed")
    for value in metadata["tokenizer"]["files"]:
        binding_path(value)
    if model["path"] != prepare.CAPTURE_IDENTITY["target"]:
        raise ValueError("target model identity changed")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model["path"], local_files_only=True, use_fast=True,
                                             trust_remote_code=False)
    if sorted(tokenizer.all_special_ids) != metadata["excluded_target_special_token_ids"]:
        raise ValueError("target tokenizer special IDs changed")
    prepare_case_tokens(tokenizer, selected)
    if protocol["selected_checkpoint"]["sha256"] != "fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae":
        raise ValueError("selected checkpoint changed")
    validate_prior_evidence(protocol, paths)
    old = load_module("mechanism_prior_lifecycle", paths["old_driver"])
    for mode in ("--run", "--child"):
        if not any(str(Path(__file__).resolve()) + " " + mode in item
                   for item in protocol["conflict_process_patterns"]):
            raise ValueError("both coordinator conflict patterns must be frozen")
    lock = (ROOT / protocol["lock_path"]).stat()
    if (lock.st_dev, lock.st_ino) != (protocol["lock_device"], protocol["lock_inode"]):
        raise ValueError("canonical lock inode changed")
    return {"paths": paths, "prepare": prepare, "inputs": inputs, "metadata": metadata,
            "cases": selected, "old": old, "tokenizer": tokenizer}


def admission(protocol: dict[str, Any], output: Path, label: str) -> dict[str, Any]:
    logits = output / "last-suffix-logits"
    committed = sum(path.stat().st_size for path in logits.glob("*.pt")) if logits.exists() else 0
    if committed > 140 * 1024**2:
        raise RuntimeError("serialized logit output exceeded its frozen bound")
    required = STAGE_FREE_BYTES - committed
    free = shutil.disk_usage(output).free
    pressure = subprocess.run(["memory_pressure", "-Q"], check=True, capture_output=True, text=True)
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
    if match is None:
        raise RuntimeError("cannot parse memory pressure")
    percent = int(match.group(1))
    if free < required or percent < protocol["min_memory_free_percent"]:
        raise RuntimeError(f"resource admission failed: disk={free}/{required}, memory={percent}%")
    return {"stage": label, "free_bytes": free, "required_bytes": required,
            "committed_logit_bytes": committed, "memory_free_percent": percent, "unix": time.time()}


def build_runtime(protocol: dict[str, Any], validated: dict[str, Any], output: Path) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM

    paths = validated["paths"]
    torch.manual_seed(20261008)
    torch.mps.set_per_process_memory_fraction(protocol["memory_fraction"])
    numerical = load_module("mechanism_numerical_bound", paths["numerical_runner"])
    helper = load_module("mechanism_archive_loader", paths["frozen_helper"])
    implementation = helper.load_archived_implementation(protocol)
    target_path = protocol["target_model"]["path"]
    tokenizer = validated["tokenizer"]
    target = cast(Any, AutoModelForCausalLM.from_pretrained(
        target_path, local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16,
        attn_implementation="eager",
    )).to("mps").eval().requires_grad_(False)
    checkpoint = torch.load(paths["selected_checkpoint"], map_location="cpu", weights_only=True)
    if (checkpoint["shape"] != [22, 512, 36, 2048] or checkpoint["rank"] != 64
            or checkpoint["step"] != 256 or checkpoint["alignment"] != "overlap"
            or checkpoint["source"] != numerical.SOURCE_PATH or checkpoint["target"] != target_path):
        raise ValueError("selected checkpoint metadata changed")
    mapper = implementation.CacheTranslator(*checkpoint["shape"], rank=checkpoint["rank"])
    mapper.load_state_dict(checkpoint["state_dict"], strict=True)
    mapper = mapper.float().to("mps").eval().requires_grad_(False)
    checkpoint_meta = {key: value for key, value in checkpoint.items() if key != "state_dict"}
    del checkpoint
    data = load_module("mechanism_capture_data", paths["curriculum_data"])
    storage = load_module("mechanism_capture_storage", paths["capture_storage"])
    codec = load_module("mechanism_capture_codec", paths["codec"])
    scratch = output / "scratch"
    scratch.mkdir()
    captures = storage.CompressedCaptureStore(
        paths["capture_manifest"], expected_case_ids=[case["id"] for case in validated["inputs"].cases],
        expected_identity=validated["prepare"].CAPTURE_IDENTITY,
        geometry=data.CaptureGeometry(22, 512, 36, 2048), scratch_dir=scratch,
        codec=codec, capture_data=data, torch_module=torch,
    )
    runtime = numerical.DiagnosticRuntime(
        target, tokenizer, mapper, captures, implementation, validated["prepare"].transplant_kv,
        protocol["selected_checkpoint"], checkpoint_meta, torch.device("mps"), torch.mps.synchronize,
    )
    return numerical, runtime


def revalidate_dependencies(protocol: dict[str, Any], validated: dict[str, Any]) -> None:
    for name in DIRECT:
        binding_path(protocol[name])
    for value in (protocol["implementation_files"] + protocol["preparation_files"]
                  + protocol["target_model"]["files"]):
        binding_path(value)
    if file_sha(validated["protocol_path"]) != validated["protocol_sha256"]:
        raise ValueError("protocol changed during execution")


def evaluation(protocol: dict[str, Any], validated: dict[str, Any], output: Path) -> dict[str, Any]:
    import torch

    def admit(label: str) -> None:
        append_json(output / "resource-admissions.jsonl", admission(protocol, output, label))

    admit("before-model-load")
    numerical, runtime = build_runtime(protocol, validated, output)
    admit("after-model-load")
    result = numerical.execute_diagnostic(runtime, validated["cases"], validated["metadata"], output,
                                          expected_device="mps:0", admission=admit)
    scorer = load_module("mechanism_scorer_bound", validated["paths"]["scorer"])
    rows = [json.loads(line) for line in (output / "rows.jsonl").read_text().splitlines()]
    score = scorer.score_rows(validated["cases"], rows, output, expected_vocab=151936)
    write_json(output / "descriptive-score.json", score)
    write_json(output / "execution-evidence.json", result)
    if not score["numerical_validity_passed"]:
        raise RuntimeError("native clone or repeat parity failed; diagnostic invalid")
    revalidate_dependencies(protocol, validated)
    del runtime
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()
    torch.mps.synchronize()
    cleanup = {"allocated_bytes": torch.mps.current_allocated_memory(),
               "driver_bytes": torch.mps.driver_allocated_memory(),
               "scratch_files_remaining": sorted(path.name for path in (output / "scratch").iterdir())}
    write_json(output / "cleanup.json", cleanup)
    if cleanup["scratch_files_remaining"] or cleanup["allocated_bytes"] != 0:
        raise RuntimeError("diagnostic cleanup left allocated tensors or scratch files")
    return {"rows": 240, "numerical_validity_passed": True, "quality_certified": False,
            "route_qualification": False, "cleanup": cleanup}


def execute_stage(output: Path, operation: Callable[[], dict[str, Any]]) -> int:
    output.mkdir(parents=False, exist_ok=False)
    write_json(output / "RUN.json", {"pid": os.getpid(), "unix": time.time()})
    phase = "operation"
    try:
        result = operation()
        phase = "done_publication"
        write_json(output / "DONE.json", result)
        phase = "exit_publication"
        write_json(output / "exit.json", {"status": "done", "exit_code": 0})
        return 0
    except BaseException as error:
        failure = {"error": repr(error), "traceback": traceback.format_exc(), "phase": phase,
                   "done_file_present": (output / "DONE.json").exists(),
                   "exit_file_present": (output / "exit.json").exists(),
                   "terminal_state": "failed"}
        try:
            write_json(output / "FAILED.json", failure)
            # Preserve any partially published success exit as failure evidence.
            if not (output / "exit.json").exists():
                write_json(output / "exit.json", {"status": "failed", "exit_code": 1})
        except OSError as recording_error:
            print(json.dumps({"failure_recording_error": repr(recording_error), **failure}),
                  file=sys.stderr, flush=True)
        return 1


def completed_result(output: Path) -> dict[str, Any]:
    if ((output / "FAILED.json").exists() or not (output / "DONE.json").is_file()
            or json.loads((output / "exit.json").read_text()) != {"status": "done", "exit_code": 0}):
        raise RuntimeError("stage terminal evidence is incomplete or conflicting")
    return json.loads((output / "DONE.json").read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--child", action="store_true")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock-fd", type=int)
    args = parser.parse_args()
    protocol_raw = args.protocol.read_bytes()
    protocol = json.loads(protocol_raw)
    validated = validate(protocol, args.output, child=args.child)
    validated["protocol_path"] = args.protocol.resolve()
    validated["protocol_sha256"] = hashlib.sha256(protocol_raw).hexdigest()
    if file_sha(args.protocol) != validated["protocol_sha256"]:
        raise ValueError("protocol changed during validation")
    if args.validate_only:
        print(json.dumps({"validated": True, "gpu_execution_performed": False}))
        return 0
    if args.lock_fd is None:
        raise ValueError("launch requires the inherited permanent lock descriptor")
    validated["old"]._validated_lock_fd(protocol, args.lock_fd)
    if args.child:
        return execute_stage(args.output, lambda: evaluation(protocol, validated, args.output))

    def parent_operation() -> dict[str, Any]:
        child_output = args.output / "evaluation"
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", "--protocol",
                   str(args.protocol.resolve()), "--output", str(child_output),
                   "--lock-fd", str(args.lock_fd)]
        write_json(args.output / "child-command.json", {"command": command,
                    "protocol_sha256": validated["protocol_sha256"]})
        with (args.output / "child.log").open("x") as handle:
            process = subprocess.run(command, cwd=ROOT, pass_fds=(args.lock_fd,), stdout=handle,
                                     stderr=subprocess.STDOUT, timeout=CHILD_TIMEOUT_SECONDS)
        if process.returncode != 0:
            raise RuntimeError(f"diagnostic child exited {process.returncode}")
        return completed_result(child_output)

    return execute_stage(args.output, parent_operation)


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0", USE_FLAX="0",
                      TOKENIZERS_PARALLELISM="false")
    raise SystemExit(main())
