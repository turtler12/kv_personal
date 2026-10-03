#!/usr/bin/env python3
"""Describe TRAIN cache reconstruction error using only a CPU translator."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MECHANISM = HERE.parent / "mechanism-diagnostic-v1"
MIN_DISK_BYTES = 33_527_681_029
MAX_RSS_BYTES = 3 * 1024**3
MAX_OUTPUT_BYTES = 64 * 1024**2
TIMEOUT_SECONDS = 1200
EXPECTED_PROTOCOL = "cpu-train-cache-error-profile/v3"
INHERITED = ("preparer", "prepared_metadata", "train_cases", "data_manifest", "capture_manifest",
             "capture_storage", "codec", "curriculum_data", "selected_checkpoint", "selection",
             "frozen_helper")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def bind(path: Path) -> dict[str, Any]:
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)}


def resolve(value: dict[str, Any]) -> Path:
    path = ROOT / value["path"]
    if path.stat().st_size != value["bytes"] or sha(path) != value["sha256"]:
        raise ValueError(f"dependency changed: {path}")
    return path


def module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def write(path: Path, value: Any) -> None:
    with path.open("x") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def append(path: Path, value: Any) -> None:
    with path.open("a") as f:
        f.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def freeze(path: Path) -> None:
    previous = json.loads((MECHANISM / "protocol-v1.json").read_text())
    protocol = {"schema": EXPECTED_PROTOCOL, "cases": 24, "expected_rows": 5184,
                "threads": 4, "min_disk_free_bytes": MIN_DISK_BYTES,
                "max_rss_bytes": MAX_RSS_BYTES, "min_memory_free_percent": 70,
                "max_output_bytes": MAX_OUTPUT_BYTES, "chunk_tokens": 64,
                "compatibility_atol": 1e-6, "compatibility_rtol": 1e-5,
                "timeout_seconds": TIMEOUT_SECONDS, "output": str((HERE / "cpu-v3").relative_to(ROOT)),
                "reference_mechanism_protocol": bind(MECHANISM / "protocol-v1.json"),
                "bindings": {**{key: previous[key] for key in INHERITED},
                             **{name: bind(HERE / file) for name, file in {
                                 "runner": "run-v3.py", "metrics": "metrics.py", "plan": "PLAN-v3.md", "plan_v2": "PLAN-v2.md", "v3_tests": "test_run_v3.py",
                                 "v2_failure": "cpu-v2/evaluation/FAILED.json",
                                 "v2_release": "failed-process-release-cpu-v2.json",
                                 "v2_review": "independent-failure-review-cpu-v2.json",
                                 "chunked": "chunked.py", "chunked_tests": "test_chunked.py",
                                 "v2_tests": "test_run_v2.py",
                                 "previous_rows": "cpu-v1/evaluation/rows.jsonl",
                                 "previous_failure": "cpu-v1/evaluation/FAILED.json",
                                 "previous_release": "failed-process-release-cpu-v1.json",
                                 "previous_review": "independent-failure-review-cpu-v1.json",
                                 "original_plan": "PLAN.md", "previous_protocol": "protocol-v1.json",
                                 "previous_runtime": "cpu-v1/evaluation/runtime.json",
                                 "previous_captures": "cpu-v1/evaluation/captures.jsonl",
                                 "previous_admissions": "cpu-v1/evaluation/admissions.jsonl",
                                 "previous_parent_failure": "cpu-v1/FAILED.json",
                                 "previous_parent_exit": "cpu-v1/exit.json",
                                 "previous_child_exit": "cpu-v1/evaluation/exit.json",
                                 "tests": "test_run.py", "metrics_tests": "test_metrics.py",
                             }.items()}},
                "implementation_files": previous["implementation_files"],
                "versions": previous["versions"], "gpu_execution": False,
                "training_performed": False, "quality_certified": False,
                "route_qualification": False}
    write(path, protocol)
    print(json.dumps(bind(path)))


def validate(protocol: dict[str, Any]) -> tuple[dict[str, Path], Any, dict[str, Any]]:
    import importlib.metadata

    if (protocol["schema"] != EXPECTED_PROTOCOL or protocol["cases"] != 24
            or protocol["expected_rows"] != 5184 or protocol["threads"] != 4
            or protocol["min_disk_free_bytes"] != MIN_DISK_BYTES
            or protocol["max_rss_bytes"] != MAX_RSS_BYTES
            or protocol["max_output_bytes"] != MAX_OUTPUT_BYTES
            or protocol["chunk_tokens"] != 64 or protocol["compatibility_atol"] != 1e-6
            or protocol["compatibility_rtol"] != 1e-5
            or protocol["min_memory_free_percent"] != 70
            or protocol["timeout_seconds"] != TIMEOUT_SECONDS
            or ROOT / protocol["output"] != HERE / "cpu-v3"):
        raise ValueError("frozen CPU design changed")
    if {key: importlib.metadata.version(key) for key in protocol["versions"]} != protocol["versions"]:
        raise ValueError("package versions changed")
    reference = json.loads(resolve(protocol["reference_mechanism_protocol"]).read_text())
    validate_inheritance(protocol, reference)
    paths = {key: resolve(value) for key, value in protocol["bindings"].items()}
    if paths["runner"].resolve() != Path(__file__).resolve():
        raise ValueError("executing coordinator differs from binding")
    startup_review = json.loads(paths["v2_review"].read_text())
    startup_release = json.loads(paths["v2_release"].read_text())
    if (startup_review.get("verdict") != "APPROVE_INFERENCE_SOURCE_COPY_REPAIR"
            or startup_review.get("metric_rows") != 0 or startup_review.get("runtime_success") is not False
            or startup_review["failure"] != protocol["bindings"]["v2_failure"]
            or startup_release.get("released") is not True
            or startup_release["failure"] != protocol["bindings"]["v2_failure"]
            or json.loads(paths["v2_failure"].read_text())["error"] !=
            "RuntimeError('Inference tensors do not track version counter.')"):
        raise ValueError("previous zero-row failure/review/release differs")
    prior = json.loads(paths["previous_review"].read_text())
    release = json.loads(paths["previous_release"].read_text())
    if (prior.get("verdict") != "PASS_COMPLETED_PARTIAL_MEASUREMENTS_WITH_RSS_RESOURCE_FAILURE"
            or prior.get("measurements_validated") is not True or prior.get("runtime_success") is not False
            or prior["coverage"]["completed_rows"] != 4104 or release.get("released") is not True):
        raise ValueError("previous partial CPU run lacks validated failure/release evidence")
    for key, old_name in {"previous_rows": "rows", "previous_failure": "child_failure",
                          "previous_protocol": "protocol", "previous_runtime": "runtime",
                          "previous_captures": "captures", "previous_admissions": "admissions",
                          "previous_parent_failure": "parent_failure", "previous_parent_exit": "parent_exit",
                          "previous_child_exit": "child_exit"}.items():
        if protocol["bindings"][key] != prior["bindings"][old_name]:
            raise ValueError("previous CPU run bindings differ from independently reviewed evidence")
    if (release["bindings"]["evaluation/FAILED.json"] != protocol["bindings"]["previous_failure"]
            or json.loads(paths["previous_failure"].read_text())["error"] != prior["failure"]["error"]):
        raise ValueError("previous CPU failure/release binding differs")
    for value in protocol["implementation_files"]:
        resolve(value)
    prepare = module("cpu_error_prepare", paths["preparer"])
    inputs = prepare.load_verified_inputs(paths["train_cases"], paths["data_manifest"], paths["capture_manifest"])
    metadata = json.loads(paths["prepared_metadata"].read_text())
    selected = prepare.select_balanced_cases(inputs.cases)
    if (metadata["case_ids_sha256"] != prepare.EXPECTED_IDS_SHA256
            or [row["id"] for row in selected] != [row["id"] for row in metadata["cases"]]
            or protocol["bindings"]["prepared_metadata"]["sha256"] !=
            "72d9f5d4314b7a07561910736db3b8af56310ef840f7915b84e055a13e2e7df9"
            or protocol["bindings"]["selected_checkpoint"]["sha256"] !=
            "fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae"):
        raise ValueError("selected training cases or checkpoint changed")
    return paths, inputs, metadata


def validate_inheritance(protocol: dict[str, Any], reference: dict[str, Any]) -> None:
    if (protocol["reference_mechanism_protocol"]["sha256"] !=
            "8baf0e82b1d2bce9e1d49dcfe1ec13aa5427a3acfa9bea0999e3cf38a6017dd8"
            or any(protocol["bindings"][key] != reference[key] for key in INHERITED)
            or protocol["implementation_files"] != reference["implementation_files"]
            or protocol["versions"] != reference["versions"]
            or any(protocol.get(key) is not False for key in
                   ("gpu_execution", "training_performed", "quality_certified", "route_qualification"))):
        raise ValueError("inherited dependency closure or CPU-only scope changed")


def admission(path: Path) -> dict[str, Any]:
    free = shutil.disk_usage(path if path.exists() else path.parent).free
    pressure = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True, check=True)
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", pressure.stdout)
    percent = int(match.group(1)) if match else -1
    # This pinned Mac runtime reports ru_maxrss in bytes.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    output_bytes = sum(p.stat().st_size for p in path.rglob("*")
                       if p.is_file() and "scratch" not in p.relative_to(path).parts)
    if free < MIN_DISK_BYTES or percent < 70 or rss > MAX_RSS_BYTES or output_bytes > MAX_OUTPUT_BYTES:
        raise RuntimeError(f"CPU resources failed: disk={free}, memory={percent}, "
                           f"peak_rss={rss}, output_bytes={output_bytes}")
    return {"free_bytes": free, "memory_free_percent": percent, "peak_rss_bytes": rss,
            "output_bytes": output_bytes, "unix": time.time()}


def state_digest(mapper: Any) -> str:
    h = hashlib.sha256()
    for name, tensor in mapper.state_dict().items():
        if tensor.device.type != "cpu":
            raise RuntimeError("translator state left CPU")
        h.update(name.encode())
        h.update(tensor.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def validate_rows(rows: list[dict[str, Any]], cases: list[dict[str, Any]]) -> None:
    expected = {(case["id"], layer, region, component):
                (case["target_prefix_tokens"] if region == "all" else case["row_count"]) * 1024
                for case in cases for layer in range(36)
                for region in ("all", "queried_fact", "matched_nonfact") for component in ("K", "V")}
    observed = {}
    for row in rows:
        key = (row["case_id"], row["layer"], row["region"], row["component"])
        if key in observed:
            raise ValueError("duplicate reconstruction metric row")
        observed[key] = row["n"]
    if observed != expected:
        raise ValueError("reconstruction metric coverage or element counts changed")


def summarize(rows: list[dict[str, Any]], metrics: Any) -> dict[str, Any]:
    case_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    pooled_groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        case_groups[(row["case_id"], row["bucket"], row["region"], row["component"])].append(row)
        pooled_groups[(row["bucket"], row["layer"], row["region"], row["component"])].append(row)
    cases = [{"case_id": key[0], "bucket": key[1], "region": key[2], "component": key[3],
              **metrics.aggregate(values)} for key, values in sorted(case_groups.items())]
    primary: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    by_case: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    for row in cases:
        primary[(row["bucket"], row["region"], row["component"])].append(row["standardized_mse"])
        by_case[(row["case_id"], row["bucket"], row["component"])][row["region"]] = row["standardized_mse"]
    return {
        "case_summaries": cases,
        "equal_case_means": [{"bucket": k[0], "region": k[1], "component": k[2],
                              "cases": len(v), "mean_standardized_mse": math.fsum(v) / len(v)}
                             for k, v in sorted(primary.items())],
        "paired_fact_minus_nonfact": [{"case_id": k[0], "bucket": k[1], "component": k[2],
                                       "standardized_mse_difference": v["queried_fact"] - v["matched_nonfact"]}
                                      for k, v in sorted(by_case.items())],
        "element_weighted_layer_summaries": [
            {"bucket": k[0], "layer": k[1], "region": k[2], "component": k[3], **metrics.aggregate(v)}
            for k, v in sorted(pooled_groups.items())],
        "quality_certified": False, "route_qualification": False,
        "scope": "In-sample CPU reconstruction error, not causal or answer-quality evidence",
    }


def compare_previous(rows: list[dict[str, Any]], previous: list[dict[str, Any]], stat_keys: Any) -> dict[str, Any]:
    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        return row["case_id"], row["bucket"], row["placement"], row["layer"], row["region"], row["component"]

    current = {key(row): row for row in rows}
    old = {key(row): row for row in previous}
    if len(previous) != 4104 or len(old) != len(previous) or len(current) != len(rows):
        raise ValueError("previous compatibility row coverage changed")
    failures = []
    maxima = {name: 0.0 for name in stat_keys}
    raw_maxima = {name: 0.0 for name in stat_keys}
    for identity, prior in old.items():
        row = current.get(identity)
        if row is None or row["n"] != prior["n"]:
            raise ValueError("compatibility identity or element count changed")
        for name in stat_keys:
            before, after = prior[name] / prior["n"], row[name] / row["n"]
            difference = abs(after - before)
            limit = 1e-6 + 1e-5 * abs(before)
            raw_difference = abs(row[name] - prior[name])
            raw_limit = 1e-6 + 1e-5 * abs(prior[name])
            maxima[name] = max(maxima[name], difference)
            raw_maxima[name] = max(raw_maxima[name], raw_difference)
            if not math.isfinite(difference) or difference > limit:
                failures.append({"identity": identity, "statistic": name, "comparison": "per_element",
                                 "difference": difference, "limit": limit})
            if not math.isfinite(raw_difference) or raw_difference > raw_limit:
                failures.append({"identity": identity, "statistic": name, "comparison": "raw_sum",
                                 "difference": raw_difference, "limit": raw_limit})
    return {"previous_rows": len(previous), "statistics_per_row": len(stat_keys),
            "normalization": "each sufficient statistic divided by its element count",
            "atol": 1e-6, "rtol": 1e-5, "max_abs_difference": maxima,
            "max_raw_abs_difference": raw_maxima,
            "failures": failures, "passed": not failures, "quality_certified": False}


def make_versioned_source(captured: Any) -> Any:
    import torch

    with torch.inference_mode(False):
        return captured.to(device="cpu", dtype=torch.float32, copy=True)


def evaluate(protocol: dict[str, Any], output: Path) -> dict[str, Any]:
    import torch

    paths, inputs, metadata = validate(protocol)
    torch.set_num_threads(4)
    torch.manual_seed(20261008)
    metrics = module("cpu_error_metrics", paths["metrics"])
    chunked = module("cpu_error_chunked", paths["chunked"])
    helper = module("cpu_error_archive", paths["frozen_helper"])
    implementation = helper.load_archived_implementation(protocol)
    checkpoint = torch.load(paths["selected_checkpoint"], map_location="cpu", weights_only=True, mmap=True)
    if checkpoint["shape"] != [22, 512, 36, 2048] or checkpoint["rank"] != 64 or checkpoint["step"] != 256:
        raise ValueError("checkpoint metadata changed")
    mapper = implementation.CacheTranslator(*checkpoint["shape"], rank=64)
    mapper.load_state_dict(checkpoint["state_dict"], strict=True)
    mapper.float().eval().requires_grad_(False)
    del checkpoint
    before = state_digest(mapper)
    data = module("cpu_error_data", paths["curriculum_data"])
    storage = module("cpu_error_storage", paths["capture_storage"])
    codec = module("cpu_error_codec", paths["codec"])
    prepare = module("cpu_error_prepare_identity", paths["preparer"])
    scratch = output / "scratch"
    scratch.mkdir()
    captures = storage.CompressedCaptureStore(
        paths["capture_manifest"], expected_case_ids=[row["id"] for row in inputs.cases],
        expected_identity=prepare.CAPTURE_IDENTITY, geometry=data.CaptureGeometry(22, 512, 36, 2048),
        scratch_dir=scratch, codec=codec, capture_data=data, torch_module=torch,
    )
    write(output / "runtime.json", {"torch": torch.__version__, "device": "cpu", "threads": 4,
                                    "parameter_count": sum(p.numel() for p in mapper.parameters()),
                                    "checkpoint": protocol["bindings"]["selected_checkpoint"],
                                    "initial_state_sha256": before, "source_target_models_loaded": False})
    all_rows = []
    with torch.inference_mode():
        for index, case in enumerate(metadata["cases"]):
            append(output / "admissions.jsonl", {"case_index": index, **admission(output)})
            with captures.open_verified(case["capture_index"]) as capture:
                source = make_versioned_source(capture["source"])
                prediction = chunked.predict_chunked(mapper, source, chunk_tokens=64)
                if prediction.device.type != "cpu" or capture["target"].device.type != "cpu":
                    raise RuntimeError("capture/prediction left CPU")
                regions = {"all": list(range(case["target_prefix_tokens"])),
                           "queried_fact": case["queried_rows"],
                           "matched_nonfact": case["nonfact_control_rows"]}
                detail = metrics.profile_cache(prediction, capture["target"], mapper.y_mean, mapper.y_scale, regions)
                if len(detail) != 216:
                    raise RuntimeError("profile row coverage differs from36layers/3regions/2components")
                for row in detail:
                    record = {"case_id": case["id"], "bucket": case["bucket"],
                              "placement": case["placement"], **row}
                    append(output / "rows.jsonl", record)
                    all_rows.append(record)
                append(output / "captures.jsonl", {"case_id": case["id"],
                       "manifest_entry": captures.entries[case["capture_index"]]})
                del prediction, source, capture
            gc.collect()
            print(json.dumps({"cases_complete": index + 1, "rows": len(all_rows)}), flush=True)
    if len(all_rows) != 5184 or before != state_digest(mapper):
        raise RuntimeError("row count or frozen translator identity failed")
    if any(p.requires_grad or p.grad is not None for p in mapper.parameters()):
        raise RuntimeError("translator gradients were enabled")
    validate_rows(all_rows, metadata["cases"])
    previous = [json.loads(line) for line in paths["previous_rows"].read_text().splitlines()]
    compatibility = compare_previous(all_rows, previous, metrics.STAT_KEYS)
    write(output / "compatibility.json", compatibility)
    if not compatibility["passed"]:
        raise RuntimeError("chunked CPU mapping differs from completed v1 statistics")
    summary = summarize(all_rows, metrics)
    write(output / "summary.json", summary)
    validate(protocol)
    if list(scratch.iterdir()):
        raise RuntimeError("decoded scratch remains")
    del mapper, captures
    gc.collect()
    final = admission(output)
    write(output / "final-resources.json", final)
    return {"rows": len(all_rows), "cases": 24, "frozen_state_sha256": before,
            "compatibility_passed": compatibility["passed"],
            "gpu_execution": False, "quality_certified": False, "route_qualification": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--freeze-protocol", action="store_true")
    modes.add_argument("--validate-only", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--child", action="store_true")
    parser.add_argument("--protocol", type=Path, default=HERE / "protocol-v3.json")
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.freeze_protocol:
        freeze(args.protocol)
        return 0
    protocol_sha = sha(args.protocol)
    protocol = json.loads(args.protocol.read_text())
    validate(protocol)
    if sha(args.protocol) != protocol_sha:
        raise RuntimeError("protocol changed during validation")
    if args.validate_only:
        print(json.dumps({"validated": True, "gpu_execution": False, "capture_tensors_read": False}))
        return 0
    if args.review is None:
        raise ValueError("CPU execution requires the independent protocol review")
    review_sha = sha(args.review)
    review = json.loads(args.review.read_text())
    if review.get("verdict") != "APPROVE_CPU_READINESS" or review.get("protocol_sha256") != protocol_sha:
        raise ValueError("review does not approve this exact CPU protocol")
    parent = ROOT / protocol["output"]
    output = parent / "evaluation" if args.child else parent
    admission(output)
    output.mkdir(exist_ok=False)
    write(output / "RUN.json", {"pid": os.getpid(), "protocol_sha256": protocol_sha,
                               "review_sha256": review_sha, "unix": time.time()})
    try:
        if args.child:
            result = evaluate(protocol, output)
        else:
            command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", "--protocol",
                       str(args.protocol.resolve()), "--review", str(args.review.resolve())]
            with (output / "child.log").open("x") as f:
                proc = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, timeout=TIMEOUT_SECONDS)
            child = output / "evaluation"
            if (proc.returncode != 0 or (child / "FAILED.json").exists()
                    or json.loads((child / "exit.json").read_text()) != {"exit_code": 0}):
                raise RuntimeError(f"CPU child failed: {proc.returncode}")
            result = json.loads((child / "DONE.json").read_text())
        if sha(args.protocol) != protocol_sha or sha(args.review) != review_sha:
            raise RuntimeError("protocol or review changed during execution")
        write(output / "DONE.json", result)
        write(output / "exit.json", {"exit_code": 0})
        return 0
    except BaseException as error:
        write(output / "FAILED.json", {"error": repr(error), "traceback": traceback.format_exc()})
        if not (output / "exit.json").exists():
            write(output / "exit.json", {"exit_code": 1})
        return 1


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", USE_TF="0", USE_FLAX="0",
                      CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false")
    raise SystemExit(main())
