"""One isolated, locked CUDA process for the additive K/V oracle probe.

The completed counterfactual experiment remains immutable. Its reviewed loader,
precision settings, model files, cache controls, and source captures are reused.
The new protocol binds the smaller scientific inventory and its own code.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Any


SCHEMA = "kv-hybrid-probe/v1"
ROOT = Path("/home/ubuntu/model-mesh-20260926")
BASE_ROOT = ROOT / "counterfactual-cuda-fp32-v1"
BASE_PLAN_SHA = "094a4a5d36037afbabcef4d821f6899c39dde99da5943c3ee66cfd576c19fdda"
BASE_DRIVER_SHA = "5f5ce8e3dcf3a86b4d8e2918a4ef64014866fb10248b95b73589c0a15f13c8e7"
BASE_REVIEW_SHA = "9ce2b8fa5de3345f91a756cbc4684aca84aeecf174160fadd346092e69f9c13d"
SOURCE_SHA = "ed6c266eea8c2ca87a8cf4d71e49c1d248fd71cf69e74044b13ab2f80742ddba"
ROWS_SHA = "b9a1dd3c603f84dbbbd5fdd9d6817149ce6dc73ae95de4f30f849471cb34b095"
SCORE_SHA = "930af7d8566cd2ef1864f177dfdec3df1614f1d78bab200d6ced12b02eecd8f0"
ARMS = ["split_native", "mapped", "source_zero", "oracle_native_k_mapped_v",
        "oracle_mapped_k_native_v"]
CODE_FILES = frozenset({"probe_driver.py", "hybrid_science.py", "hybrid_score.py",
                        "launch_remote_v1.py", "test_probe_driver.py",
                        "test_hybrid_science.py", "test_hybrid_score.py", "PLAN.md"})


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_binding(record: dict[str, Any], *, require_remote: bool = True) -> Path:
    if set(record) != {"path", "sha256", "bytes"}:
        raise ValueError("binding must have exactly path, sha256, and bytes")
    path = Path(record["path"])
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise ValueError("bound input must be an absolute regular file")
    if require_remote and not path.resolve().is_relative_to(ROOT):
        raise ValueError("bound input is outside the approved experiment root")
    if path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
        raise ValueError(f"bound input changed: {path}")
    return path


def validate_protocol(value: dict[str, Any]) -> None:
    if value.get("schema") != SCHEMA:
        raise ValueError("probe protocol schema changed")
    pinned = {
        "cases": 8, "variants": ["original", "counterfactual"], "arms": ARMS,
        "expected_rows": 80, "expected_executions": 240,
        "expected_native_captures": 16, "selection_rule": "first-two-lexical-per-category",
        "selection_after_prior_results": True, "training_allowed": False,
        "network_allowed": False, "quality_certified": False, "promotion_allowed": False,
        "baseline_token_logp_atol": 0.01, "baseline_preference_atol": 0.02,
        "baseline_generation_and_stop_exact": True,
    }
    if any(value.get(key) != expected for key, expected in pinned.items()):
        raise ValueError("probe inventory or interpretation contract changed")
    expected_bindings = {
        "base_plan": (BASE_ROOT / "plan-v4/plan.json", BASE_PLAN_SHA),
        "base_review": (BASE_ROOT / "plan-v4/launch-review.json", BASE_REVIEW_SHA),
        "base_driver": (BASE_ROOT / "code-v4/cuda_driver.py", BASE_DRIVER_SHA),
        "source_manifest": (BASE_ROOT / "cuda-v4/source/sources/manifest.json", SOURCE_SHA),
        "previous_rows": (BASE_ROOT / "cuda-v4/recipient/raw-rows.jsonl", ROWS_SHA),
        "previous_score": (BASE_ROOT / "cuda-v4/recipient/score.json", SCORE_SHA),
    }
    bindings = value.get("bindings", {})
    if set(bindings) != set(expected_bindings) | {"prerequisite_review", "prerequisite_release", "previous_exit", "previous_done"}:
        raise ValueError("probe input binding inventory changed")
    for name, (path, digest) in expected_bindings.items():
        if bindings[name].get("path") != str(path) or bindings[name].get("sha256") != digest:
            raise ValueError(f"probe frozen prerequisite changed: {name}")
    if not isinstance(value.get("code_files"), dict) or set(value["code_files"]) != CODE_FILES:
        raise ValueError("probe code closure incomplete")


def validate_files(protocol_path: Path, review_path: Path | None) -> dict[str, Any]:
    protocol = read(protocol_path)
    validate_protocol(protocol)
    for record in [*protocol["bindings"].values(), *protocol["code_files"].values()]:
        check_binding(record)
    if Path(protocol["code_files"]["probe_driver.py"]["path"]).resolve() != Path(__file__).resolve():
        raise ValueError("active driver is not protocol-bound")
    prior_review = read(Path(protocol["bindings"]["prerequisite_review"]["path"]))
    release = read(Path(protocol["bindings"]["prerequisite_release"]["path"]))
    if prior_review.get("verdict") != "OKAY" or not release.get("gpu_lane_released"):
        raise ValueError("completed prerequisite is not independently reviewed and released")
    if prior_review.get("quality_certified") is not False or release.get("quality_certified") is not False:
        raise ValueError("diagnostic prerequisite cannot certify quality")
    if read(Path(protocol["bindings"]["previous_exit"]["path"])).get("returncode") != 0:
        raise ValueError("prerequisite did not exit successfully")
    if review_path is not None:
        review = read(review_path)
        if (review.get("verdict") != "OKAY" or review.get("protocol_file_sha256") != sha(protocol_path)
                or review.get("code_files") != protocol["code_files"]
                or review.get("quality_certified") is not False):
            raise ValueError("probe launch review is not bound to this protocol/code")
    return protocol


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot import {path}")
    if name in sys.modules:
        raise ValueError(f"module already loaded: {name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate_science_result(result: dict[str, Any], output: Path) -> None:
    raw_path = output / "raw-rows.jsonl"
    if (result.get("schema") != "kv-hybrid-science-result/v1"
            or result.get("physical_rows") != 80
            or result.get("raw_rows") != str(raw_path.resolve())
            or result.get("raw_rows_sha256") != sha(raw_path)):
        raise ValueError("scientific result does not match the raw row artifact")
    records = result.get("case_evidence_files")
    cases = result.get("case_ids")
    if (not isinstance(records, list) or len(records) != 8
            or not isinstance(cases, list) or len(cases) != 8 or len(set(cases)) != 8):
        raise ValueError("scientific case evidence inventory is incomplete")
    expected = {(output / "case-evidence" / (case + ".json")).resolve() for case in cases}
    actual = set((output / "case-evidence").glob("*.json"))
    bound = {check_binding(record).resolve() for record in records}
    if bound != expected or bound != actual:
        raise ValueError("scientific case evidence inventory differs from files")


def run(protocol_path: Path, review_path: Path, output: Path) -> None:
    if output.exists() or not output.resolve().is_relative_to(ROOT / "kv-hybrid-probe-v1"):
        raise ValueError("output exists or is outside the probe directory")
    protocol = validate_files(protocol_path, review_path)
    base = load("reviewed_cuda_driver", Path(protocol["bindings"]["base_driver"]["path"]))
    api, plan, _review, original, device = base._validated_context(
        Path(protocol["bindings"]["base_plan"]["path"]),
        Path(protocol["bindings"]["base_review"]["path"]),
    )
    lock = original._acquire_lock(plan)
    created = False
    try:
        source_result = base._require_completed_source(BASE_ROOT / "cuda-v4", plan)
        admission = device.admission(plan, output, allow_self=False)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        write_new(output / "RUN.json", {
            "schema": SCHEMA + "/run", "pid": os.getpid(), "started_unix": time.time(),
            "protocol_sha256": sha(protocol_path), "base_plan_sha256": plan["plan_sha256"],
            "admission": admission, "source_manifest_sha256": source_result["manifest_sha256"],
            "quality_certified": False, "promotion_allowed": False,
        })
        controls = device.configure_torch(plan)
        helpers = original.load_bound_helpers(plan)
        core = original.load_frozen_core(plan)
        bundle = api.read_bundle(plan, helpers["scorer"])
        original._load_bound_modules(("runtime_stages",), plan["bindings"])
        base._additive_module(plan, "cuda_stages")
        science = load("hybrid_science", Path(protocol["code_files"]["hybrid_science.py"]["path"]))
        # Source captures are reused only after their producer has exited and all
        # prerequisite manifests have been checked. No source model is loaded.
        result = science.run_probe(
            output, plan, core, bundle, BASE_ROOT / "cuda-v4",
            Path(protocol["bindings"]["previous_rows"]["path"]), device,
        )
        raw_path = output / "raw-rows.jsonl"
        validate_science_result(result, output)
        score_path = Path(protocol["code_files"]["hybrid_score.py"]["path"])
        scorer = sys.modules.get("hybrid_score")
        if scorer is None:
            scorer = load("hybrid_score", score_path)
        elif Path(str(scorer.__file__)).resolve() != score_path.resolve():
            raise ValueError("active hybrid scorer is not protocol-bound")
        raw_rows = [json.loads(line) for line in raw_path.read_text().splitlines()]
        previous_rows = [json.loads(line) for line in Path(protocol["bindings"]["previous_rows"]["path"]).read_text().splitlines()]
        report = scorer.score_probe(
            raw_rows, previous_rows, bundle[1], bundle[2],
            read(Path(protocol["bindings"]["previous_score"]["path"])),
        )
        if (report.get("schema") != "kv-hybrid-probe-report/v1"
                or any(report.get(key) is not False for key in
                       ("quality_certified", "promotion_allowed", "training_allowed"))):
            raise ValueError("scorer returned an invalid claim scope")
        write_new(output / "score.json", report)
        write_new(output / "scientific-result.json", {
            **result, "score_path": str((output / "score.json").resolve()),
            "score_sha256": sha(output / "score.json"), "score_schema": report["schema"],
        })
        cleanup = device.cleanup(plan, output, "recipient", final=True)
        runtime_evidence = []
        for name in ("cuda-runtime-evidence.jsonl", "cuda-memory.jsonl"):
            path = output / name
            lines = path.read_text().splitlines()
            if not lines:
                raise ValueError(f"runtime evidence is empty: {name}")
            for line in lines:
                json.loads(line)
            runtime_evidence.append({"path": str(path.resolve()), "sha256": sha(path),
                                     "bytes": path.stat().st_size, "rows": len(lines)})
        write_new(output / "DONE.json", {
            "schema": SCHEMA + "/complete", "pid": os.getpid(), "finished_unix": time.time(),
            "protocol_sha256": sha(protocol_path), "precision_controls": controls,
            "final_cleanup": cleanup, "result_sha256": sha(output / "scientific-result.json"),
            "score_sha256": sha(output / "score.json"),
            "raw_rows_sha256": sha(raw_path),
            "runtime_evidence_files": runtime_evidence,
            "quality_certified": False, "promotion_allowed": False, "training_allowed": False,
        })
    except BaseException as error:
        if created:
            write_new(output / "FAILED.json", {
                "schema": SCHEMA + "/failed", "pid": os.getpid(), "finished_unix": time.time(),
                "error_type": type(error).__name__, "error": str(error),
                "quality_certified": False, "promotion_allowed": False,
            })
        raise
    finally:
        lock.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        protocol = validate_files(args.protocol, args.review)
        print(json.dumps({"schema": SCHEMA + "/preflight", "protocol_sha256": sha(args.protocol),
                          "files_validated": len(protocol["bindings"]) + len(protocol["code_files"]),
                          "torch_imported": "torch" in sys.modules, "gpu_started": False}))
        return
    if args.output is None or args.review is None:
        parser.error("--output and --review are required for execution")
    run(args.protocol, args.review, args.output)


if __name__ == "__main__":
    main()
