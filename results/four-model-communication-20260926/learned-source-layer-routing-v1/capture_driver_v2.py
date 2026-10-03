"""One reviewed source-capture process; never constructs a recipient model."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any


ROOT = Path("/home/ubuntu/model-mesh-20260926/learned-source-layer-routing-v1")
SCHEMA = "learned-source-layer-routing-capture-protocol/v1"
RAW_BYTES = 17_570_267_136
STORAGE = {
    "raw_capture_bytes": RAW_BYTES,
    "free_disk_reserve_bytes": 30 * 1024**3,
    "metadata_serialization_journal_allowance_bytes": 512 * 1024**2,
    "endpoint_allowance_bytes_each": 392 * 1024**2,
    "endpoint_count": 2,
    "atomic_checkpoint_allowance_bytes": 392 * 1024**2,
    "per_case_spool_allowance_bytes": 4 * 1024**3,
}
CODE_KEYS = {"capture_driver", "routing_capture", "coverage_capture", "base_capture_driver", "launch", "runtime_stages"}
INPUT_KEYS = {"prepared", "corpus", "audit", "corpus_review", "capture_plan"}
BASE = {
    "plan": {"path": "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/plan-v4/plan.json",
             "sha256": "094a4a5d36037afbabcef4d821f6899c39dde99da5943c3ee66cfd576c19fdda", "bytes": 47562},
    "driver": {"path": "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/code-v4/cuda_driver.py",
               "sha256": "5f5ce8e3dcf3a86b4d8e2918a4ef64014866fb10248b95b73589c0a15f13c8e7", "bytes": 19183},
    "review": {"path": "/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/plan-v4/launch-review.json",
               "sha256": "9ce2b8fa5de3345f91a756cbc4684aca84aeecf174160fadd346092e69f9c13d", "bytes": 4907},
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def check(record: Any) -> Path:
    if not isinstance(record, dict) or set(record) != {"path", "bytes", "sha256"}:
        raise ValueError("bound record fields changed")
    path = Path(record["path"])
    if (not path.is_file() or path.is_symlink() or path.stat().st_size != record["bytes"]
            or sha(path) != record["sha256"]):
        raise ValueError(f"bound file changed: {path}")
    return path


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def storage_admission(protocol: dict[str, Any], output: Path) -> dict[str, Any]:
    if protocol.get("storage") != STORAGE:
        raise ValueError("persistent corpus storage allowance changed")
    required = (STORAGE["raw_capture_bytes"] + STORAGE["free_disk_reserve_bytes"]
                + STORAGE["metadata_serialization_journal_allowance_bytes"]
                + STORAGE["endpoint_count"] * STORAGE["endpoint_allowance_bytes_each"]
                + STORAGE["atomic_checkpoint_allowance_bytes"]
                + STORAGE["per_case_spool_allowance_bytes"])
    free = shutil.disk_usage(output.parent).free
    if free < required:
        raise RuntimeError(f"capture disk admission failed: {free} < {required}")
    return {"required_bytes": required, "free_bytes": free, "allowances_measured": False,
            "storage": STORAGE, "per_case_spool_limit_bytes": 4 * 1024**3}


def validate(protocol_path: Path, review_path: Path | None = None) -> dict[str, Any]:
    p = read(protocol_path)
    if (p.get("schema") != SCHEMA or p.get("output") != str(ROOT / "capture-v2")
            or p.get("case_count") != 64 or p.get("capture_count") != 128
            or p.get("raw_source_bytes") != RAW_BYTES or p.get("storage") != STORAGE
            or p.get("timeout_seconds") != 1800 or p.get("seed") != 2026093001
            or p.get("quality_certified") is not False
            or p.get("training_allowed") is not False or p.get("recipient_model_allowed") is not False
            or set(p.get("code", {})) != CODE_KEYS or set(p.get("inputs", {})) != INPUT_KEYS
            or p.get("base") != BASE):
        raise ValueError("capture-only scope changed")
    for group in ("code", "inputs", "base"):
        for record in p[group].values():
            check(record)
    if Path(p["code"]["capture_driver"]["path"]).resolve() != Path(__file__).resolve():
        raise ValueError("active capture driver is not bound")
    capture = load("routing_capture_preflight", check(p["code"]["routing_capture"]))
    prepared, corpus, audit = [read(check(p["inputs"][name])) for name in ("prepared", "corpus", "audit")]
    if capture.raw_content_bytes(prepared) != RAW_BYTES:
        raise ValueError("prepared capture storage differs from protocol")
    if (prepared.get("corpus", {}).get("sha256") != corpus.get("corpus_sha256")
            or audit.get("corpus", {}).get("sha256") != corpus.get("corpus_sha256")
            or prepared["selection"]["all_case_ids"] != [case["id"] for case in corpus["cases"]]):
        raise ValueError("prepared/corpus/audit lineage changed")
    for value, field in ((corpus, "corpus_sha256"), (audit, "audit_sha256")):
        if value.get(field) != capture.canonical_sha256({k:v for k,v in value.items() if k != field}):
            raise ValueError("corpus or audit internal hash changed")
    data_review = read(check(p["inputs"]["corpus_review"]))
    if (data_review.get("verdict") != "APPROVE_DATA_AND_CAPTURE"
            or data_review.get("prepared_sha256") != prepared["prepared_sha256"]
            or data_review.get("prepared_file_sha256") != p["inputs"]["prepared"]["sha256"]
            or data_review.get("quality_certified") is not False):
        raise ValueError("independent cohort/capture review missing or stale")
    if review_path is not None:
        review = read(review_path)
        if (review.get("verdict") != "APPROVE_CAPTURE_EXECUTION"
                or review.get("protocol_sha256") != sha(protocol_path)
                or review.get("quality_certified") is not False):
            raise ValueError("capture launch review differs from protocol")
    return p


def validate_runtime_stage_binding(p: dict[str, Any], plan: dict[str, Any]) -> None:
    bound = p["code"]["runtime_stages"]
    legacy = plan.get("bindings", {}).get("runtime_stages.py")
    if legacy != {key: bound[key] for key in ("path", "sha256")}:
        raise ValueError("frozen runtime stage alias changed")
    check(bound)


def capture_run(p: dict[str, Any], plan: Any, original: Any, device: Any, output: Path) -> dict[str, Any]:
    controls = device.configure_torch(plan)
    import torch
    torch.set_num_threads(8)
    torch.manual_seed(2026093001)
    runtime = target_tokenizer = None
    failure: BaseException | None = None
    result = cleanup = None
    try:
        core = original.load_frozen_core(plan)
        original.load_bound_helpers(plan)
        stages = load("runtime_stages", check(p["code"]["runtime_stages"]))
        api = load("routing_capture_execution", check(p["code"]["routing_capture"]))
        helpers = load("coverage_capture_helpers", check(p["code"]["coverage_capture"]))
        prepared = read(check(p["inputs"]["prepared"]))
        runtime = device.build_runtime(plan, core, output, "source")
        if any(parameter.requires_grad for parameter in runtime.model.parameters()):
            raise ValueError("source model is not frozen")
        target_tokenizer = core["mesh_campaign"].AutoTokenizer.from_pretrained(
            device._validate_runtime_views(plan)[1]["models"]["phi3"]["path"],
            use_fast=True, trust_remote_code=False, local_files_only=True)
        execution = {"plan_sha256": p["protocol_sha256"], "base_plan_sha256": plan["plan_sha256"],
            "device": "cuda:0", "source_dtype": "float16", "attention": "eager",
            "source_process_id": os.getpid(), "source_identity": runtime.identity,
            "model_artifacts_sha256": runtime.model_artifacts_sha256}
        manifest = api.capture_pairs(prepared=prepared, output=output / "source",
            runtime=runtime, target_tokenizer=target_tokenizer, campaign=core["mesh_campaign"],
            renderer=core["mesh_rendering"], capture_one=stages._capture_source,
            execution=execution, coverage_capture=helpers)
        path = output / "source/capture-manifest.json"
        result = {"case_count": 64, "capture_count": 128, "raw_content_bytes": RAW_BYTES,
            "manifest": {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)},
            "internal_manifest_sha256": manifest["manifest_sha256"],
            "precision_controls": controls, "quality_certified": False,
            "training_performed": False, "recipient_model_loaded": False}
    except BaseException as error:
        failure = error
    finally:
        runtime = target_tokenizer = None
        gc.collect()
        try:
            cleanup = device.cleanup(plan, output, "source", final=True)
            if (cleanup.get("allocated_after_cublas_clear") != 0
                    or cleanup.get("reserved_after_cleanup") != 0):
                raise RuntimeError("source stage retained CUDA memory")
        except BaseException as error:
            if failure is not None:
                raise RuntimeError(f"source failed: {failure}; cleanup also failed: {error}") from error
            raise
    if failure is not None:
        raise failure
    if result is None or cleanup is None:
        raise RuntimeError("missing source-stage result or cleanup")
    result["final_cleanup"] = cleanup
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    p = validate(args.protocol, args.review)
    if not args.validate_only and args.review is None:
        parser.error("--review is required for execution")
    output = Path(p["output"])
    if not args.validate_only:
        storage_admission(p, output)
    context = load("routing_source_base_context", check(p["code"]["base_capture_driver"]))
    _base, plan, original, device = context.context(p)
    validate_runtime_stage_binding(p, plan)
    if args.validate_only:
        print(json.dumps({"protocol_sha256": sha(args.protocol), "base_validated": True,
                          "torch_imported": "torch" in sys.modules, "gpu_started": False}))
        return
    p["protocol_sha256"] = sha(args.protocol)
    lock = original._acquire_lock(plan)
    created = False
    try:
        storage = storage_admission(p, output)
        admission = device.admission(plan, output, allow_self=False)
        output.mkdir(parents=True, exist_ok=False)
        created = True
        write(output / "RUN.json", {"pid": os.getpid(), "unix": time.time(),
            "protocol_sha256": p["protocol_sha256"], "admission": admission, "storage": storage})
        result = capture_run(p, plan, original, device, output)
        write(output / "result.json", result)
        write(output / "DONE.json", {"pid": os.getpid(), "unix": time.time(),
            "protocol_sha256": p["protocol_sha256"], "result_sha256": sha(output / "result.json"),
            "quality_certified": False})
    except BaseException as error:
        if created:
            write(output / "FAILED.json", {"pid": os.getpid(), "unix": time.time(),
                "type": type(error).__name__, "error": str(error), "quality_certified": False})
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()
