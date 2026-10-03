"""Portable, immutable-input plan for the CUDA counterfactual diagnostic.

Frozen documents retain their original bytes and historical paths. Only two
explicit runtime views relocate model/manifest paths. Actual execution precision
is recorded separately from the original FP16 tokenization provenance.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

SCHEMA = "counterfactual-cuda-fp32-plan/v1"
INVENTORY_SHA = "15d5a30a6647c8811e270bfd04a8d46ea4143510b3f608ef5dee1265f5989c78"
ORIGINAL_PLAN_SHA = "35f194e13c3c4ebe0691c8a158a6d26cd0bdb2e811968266a05b631fdd4422bd"
RELEASE_SHA = "7117431212511871ca7e73911639527ced2b021e6c3a04ff5f0649fc9cb59ea3"
CHECKPOINT_SHA = "222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137"
JINJA2_VERSION = "3.1.6"
ORIGINAL_PLAN = "counterfactual-logit-diagnostic/runtime-plan-v2.json"
ROOT = Path("/home/ubuntu/model-mesh-20260926")
PINNED = {
    "device": "cuda:0", "dtype": "float16", "attention": "eager",
    "source_dtype": "float16", "recipient_checkpoint_load_dtype": "float16",
    "recipient_execution_dtype": "float32", "adapter_dtype": "float32",
    "max_new_tokens": 32, "quality_certified": False,
    "promotion_allowed": False, "network_allowed": False, "training_allowed": False,
}
BUDGETS = {
    "disk_bytes": 30 << 30, "cache_bytes": 2 << 30,
    "spool_bytes": 4 << 30, "expected_source_bytes": 7_626_424_320,
}
CUDA = {
    "minimum_free_bytes": 64 << 30, "allocator_limit_bytes": 52 << 30,
    "observed_process_ceiling_bytes": 60 << 30,
    "disk_bytes": 30 << 30, "resident_copy_bytes": 2 << 30,
    "spool_bytes": 4 << 30, "preserved_service_pid": 25085,
    "lock_path": str(ROOT / ".counterfactual-cuda-fp32.lock"),
    "cublas_workspace_config": ":4096:8",
    "gpu_uuid": "GPU-6921986c-762e-7cca-b03f-abc354e13109",
    "driver_version": "580.105.08",
    "transformers_cache_utils_sha256": "f4e11caf14c75bdefa5e3003b93ef0e8b97fb6103375705ad944b0b344d7da8a",
    "modeling_phi3_sha256": "2b242b7d45a968747f0edbc73a55a2824673d0dc0e073981b11a32cd73f35c0f",
    "modeling_qwen3_sha256": "d96eeea4c000abaa70a7c0277437d0843b5b2d005ab233e0ffcaf860a357f1aa",
}


class PlanError(RuntimeError):
    pass


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256((json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def write_new(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def binding(path: Path, *, sized: bool = False) -> dict[str, Any]:
    record: dict[str, Any] = {"path": str(path.absolute()), "sha256": file_sha(path)}
    if sized:
        record["bytes"] = path.stat().st_size
    return record


def check(record: dict[str, Any], name: str) -> None:
    if not isinstance(record, dict) or set(record) not in ({"path", "sha256"}, {"path", "sha256", "bytes"}):
        raise PlanError(f"invalid binding: {name}")
    path = Path(record["path"])
    if not path.is_absolute() or not path.is_file():
        raise PlanError(f"missing absolute bound file: {name}")
    if "bytes" in record and record["bytes"] != path.stat().st_size:
        raise PlanError(f"file size changed: {name}")
    if file_sha(path) != record["sha256"]:
        raise PlanError(f"file hash changed: {name}")


def environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(), "implementation": platform.python_implementation(),
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "safetensors", "tokenizers", "Pillow", "Jinja2")},
    }


def inventory_records(inventory: dict[str, Any], bundle: Path) -> tuple[dict[str, Any], dict[str, str]]:
    records: dict[str, Any] = {}
    aliases: dict[str, str] = {}
    for entry in inventory["portable_files"]:
        relative = Path(entry["portable_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise PlanError("unsafe portable input path")
        records[str(relative)] = {"path": str(bundle / relative), "sha256": entry["sha256"], "bytes": entry["bytes"]}
        for alias in entry["recorded_path_aliases"]:
            original = alias["recorded_path"]
            if original in aliases and aliases[original] != str(relative):
                raise PlanError("ambiguous original path")
            aliases[original] = str(relative)
    return records, aliases


def relocate(record: dict[str, Any], files: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    try:
        found = files[aliases[record["path"]]]
    except KeyError as error:
        raise PlanError(f"unmapped immutable reference: {record}") from error
    if found["sha256"] != record["sha256"] or ("bytes" in record and found["bytes"] != record["bytes"]):
        raise PlanError("original binding differs from portable inventory")
    return {key: found[key] for key in record}


def projected_views(original_config: dict[str, Any], original_manifest: dict[str, Any], model_paths: dict[str, str], manifest_record: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    config, manifest = copy.deepcopy(original_config), copy.deepcopy(original_manifest)
    for alias in ("qwen3", "phi3"):
        if original_config["models"][alias] != original_manifest["models"][alias]:
            raise PlanError("original model specs disagree")
        config["models"][alias]["path"] = model_paths[alias]
        manifest["models"][alias]["path"] = model_paths[alias]
    if manifest_record:
        config["arguments"]["manifest"] = manifest_record["path"]
        config["manifest_sha256"] = manifest_record["sha256"]
    return config, manifest


def load_driver(plan: dict[str, Any]) -> Any:
    record = plan["bindings"]["runtime_driver.py"]
    check(record, "original driver")
    name = "counterfactual_frozen_driver"
    if name in sys.modules:
        module = sys.modules[name]
        if Path(str(module.__file__)).resolve() != Path(record["path"]).resolve():
            raise PlanError("frozen driver module collision")
        return module
    spec = importlib.util.spec_from_file_location(name, record["path"])
    if spec is None or spec.loader is None:
        raise PlanError("cannot load bound original driver")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def read_bundle(plan: dict[str, Any], scorer: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Same frozen semantic validator, with explicit path resolution only."""
    files, aliases = plan["portable_files"], plan["path_aliases"]
    protocol = scorer._read_hashed_json(Path(plan["protocol_path"]), "protocol_sha256")
    selection_record = relocate(protocol["selection"], files, aliases)
    check(selection_record, "selection")
    selection = scorer._read_hashed_json(Path(selection_record["path"]), "selection_sha256")
    token_ref = {k: protocol["tokenization"][k] for k in ("path", "sha256")}
    token_record = relocate(token_ref, files, aliases)
    check(token_record, "tokenization")
    tokenization = scorer._read_hashed_json(Path(token_record["path"]), "tokenization_sha256", tokenization_scheme=True)
    if tokenization["tokenization_sha256"] != protocol["tokenization"]["content_sha256"]:
        raise PlanError("tokenization content hash changed")
    for name, record in protocol["bindings"].items():
        check(relocate(record, files, aliases), name)
    driver = load_driver(plan)
    if set(tokenization["bindings"]) != driver.TOKENIZATION_BINDING_NAMES:
        raise PlanError("tokenization binding inventory changed")
    for name, record in tokenization["bindings"].items():
        check(relocate(record, files, aliases), name)
    cases = read(Path(relocate(protocol["bindings"]["cases"], files, aliases)["path"]))
    if not isinstance(cases, list) or len(cases) != 128:
        raise PlanError("source case inventory changed")
    scorer._validate_protocol_shape(protocol, selection, tokenization, cases)
    if protocol["thresholds"] != scorer.THRESHOLDS:
        raise PlanError("frozen numerical thresholds changed")
    if driver._source_capture_shape(tokenization) != plan["source_capture"]:
        raise PlanError("source capture shape changed")
    return protocol, selection, tokenization


def prepare_plan(*, inventory_path: Path, bundle: Path, model_root: Path, additive_root: Path, release_path: Path, output: Path) -> dict[str, Any]:
    if output.exists():
        raise PlanError("plan output already exists")
    if file_sha(inventory_path) != INVENTORY_SHA or file_sha(release_path) != RELEASE_SHA:
        raise PlanError("inventory or prerequisite release changed")
    inventory = read(inventory_path)
    files, aliases = inventory_records(inventory, bundle.absolute())
    for name, record in files.items():
        check(record, name)
    if files[ORIGINAL_PLAN]["sha256"] != ORIGINAL_PLAN_SHA:
        raise PlanError("original plan changed")
    original = read(Path(files[ORIGINAL_PLAN]["path"]))
    bindings = {name: relocate(record, files, aliases) for name, record in original["bindings"].items()}
    config = read(Path(bindings["config"]["path"]))
    manifest = read(Path(bindings["manifest"]["path"]))
    model_paths = {alias: str(model_root / ("models--" + config["models"][alias]["identity"].split("@")[0].replace("/", "--")) / "snapshots" / config["models"][alias]["identity"].split("@")[1]) for alias in ("qwen3", "phi3")}
    output.parent.mkdir(parents=True, exist_ok=True)
    config_view_path = output.parent / "runtime-config.json"
    manifest_view_path = output.parent / "runtime-manifest.json"
    _, manifest_view = projected_views(config, manifest, model_paths)
    write_new(manifest_view_path, manifest_view)
    manifest_record = binding(manifest_view_path, sized=True)
    config_view, _ = projected_views(config, manifest, model_paths, manifest_record)
    write_new(config_view_path, config_view)
    public_models = {alias: {"path": model_paths[alias], "artifact_manifest": config["models"][alias]["artifact_manifest"]} for alias in model_paths}
    lock_path = Path(CUDA["lock_path"])
    lock_path.touch(exist_ok=True)
    stat = lock_path.stat()
    additive_files = {path.name: binding(path, sized=True) for path in sorted(additive_root.glob("*.py"))}
    plan: dict[str, Any] = {
        "schema": SCHEMA, **PINNED, "budgets": BUDGETS, "cuda": CUDA,
        "source_capture": original["source_capture"],
        "bindings": bindings, "execution_files": {name: relocate(record, files, aliases) for name, record in original["execution_files"].items()},
        "model_configs": {alias: {name: relocate(record, files, aliases) for name, record in records.items()} for alias, records in original["model_configs"].items()},
        "portable_inventory": binding(inventory_path, sized=True), "portable_files": files,
        "path_aliases": aliases, "bundle_root": str(bundle.absolute()),
        "original_plan": files[ORIGINAL_PLAN], "native_precision_release": binding(release_path, sized=True),
        "runtime_views": {"config": binding(config_view_path, sized=True), "manifest": manifest_record},
        "public_models": public_models, "additive_files": additive_files,
        "lock": {"path": str(lock_path), "device": stat.st_dev, "inode": stat.st_ino},
        "environment": environment(),
        "dtype_provenance": "Frozen tokenization/geometry dtype describes the original FP16 experiment; actual recipient tensors are FP32 on the same FP16-converted coefficients.",
    }
    for name in ("protocol", "selection", "tokenization", "checkpoint"):
        plan[f"{name}_path"] = bindings[name]["path"]
    plan["config_path"] = str(config_view_path.absolute())
    plan["manifest_path"] = str(manifest_view_path.absolute())
    plan["plan_sha256"] = canonical(plan)
    write_new(output, plan)
    return validate_plan(output)


def validate_plan(path: Path, verify_models: bool = True, verify_environment: bool = True) -> dict[str, Any]:
    plan = read(path)
    unsigned = {key: value for key, value in plan.items() if key != "plan_sha256"}
    if plan.get("schema") != SCHEMA or plan.get("plan_sha256") != canonical(unsigned):
        raise PlanError("plan schema/hash mismatch")
    if any(plan.get(key) != value for key, value in PINNED.items()) or plan["budgets"] != BUDGETS or plan["cuda"] != CUDA:
        raise PlanError("pinned execution settings changed")
    check(plan["portable_inventory"], "portable inventory")
    check(plan["native_precision_release"], "native precision release")
    if plan["portable_inventory"]["sha256"] != INVENTORY_SHA or plan["native_precision_release"]["sha256"] != RELEASE_SHA:
        raise PlanError("prerequisite binding changed")
    records, aliases = inventory_records(read(Path(plan["portable_inventory"]["path"])), Path(plan["bundle_root"]))
    if records != plan["portable_files"] or aliases != plan["path_aliases"] or plan["original_plan"] != records[ORIGINAL_PLAN]:
        raise PlanError("portable inventory mapping changed")
    for name, record in records.items():
        check(record, name)
    if records[ORIGINAL_PLAN]["sha256"] != ORIGINAL_PLAN_SHA:
        raise PlanError("original plan identity changed")
    original = read(Path(records[ORIGINAL_PLAN]["path"]))
    if plan["bindings"] != {name: relocate(record, records, aliases) for name, record in original["bindings"].items()}:
        raise PlanError("immutable binding projection changed")
    if plan["execution_files"] != {name: relocate(record, records, aliases) for name, record in original["execution_files"].items()}:
        raise PlanError("execution source projection changed")
    if plan["source_capture"] != original["source_capture"] or plan["bindings"]["checkpoint"]["sha256"] != CHECKPOINT_SHA:
        raise PlanError("source capture/checkpoint changed")
    expected_models = {alias: {name: relocate(record, records, aliases) for name, record in items.items()} for alias, items in original["model_configs"].items()}
    if plan["model_configs"] != expected_models:
        raise PlanError("model config projection changed")
    for name in ("protocol", "selection", "tokenization", "checkpoint"):
        if plan[f"{name}_path"] != plan["bindings"][name]["path"]:
            raise PlanError("unbound top-level frozen path")
    for name in ("config", "manifest"):
        check(plan["runtime_views"][name], f"runtime {name}")
        if plan[f"{name}_path"] != plan["runtime_views"][name]["path"]:
            raise PlanError("unbound runtime view")
    config = read(Path(plan["bindings"]["config"]["path"]))
    manifest = read(Path(plan["bindings"]["manifest"]["path"]))
    if set(plan["public_models"]) != {"qwen3", "phi3"}:
        raise PlanError("public model inventory changed")
    model_paths = {alias: record["path"] for alias, record in plan["public_models"].items()}
    for alias, record in plan["public_models"].items():
        if record["artifact_manifest"] != config["models"][alias]["artifact_manifest"]:
            raise PlanError("public model artifact manifest changed")
        model_path = Path(record["path"])
        repo, revision = config["models"][alias]["identity"].split("@")
        expected_suffix = Path("models--" + repo.replace("/", "--")) / "snapshots" / revision
        if not model_path.is_absolute() or tuple(model_path.parts[-3:]) != expected_suffix.parts:
            raise PlanError("public model revision path changed")
        if verify_models:
            for item in record["artifact_manifest"]["files"]:
                check({**item, "path": str(model_path / item["path"])}, f"model/{alias}/{item['path']}")
    projected_config, projected_manifest = projected_views(config, manifest, model_paths, plan["runtime_views"]["manifest"])
    if read(Path(plan["config_path"])) != projected_config or read(Path(plan["manifest_path"])) != projected_manifest:
        raise PlanError("runtime view changes exceed path relocation")
    required_additive = {"cuda_plan.py", "cuda_driver.py", "cuda_device.py", "cuda_stages.py", "test_cuda_plan.py", "test_cuda_driver.py", "test_cuda_device.py", "test_cuda_stages.py", "test_cuda_transformer.py"}
    if not required_additive <= set(plan["additive_files"]):
        raise PlanError("additive implementation binding missing")
    for name, record in plan["additive_files"].items():
        check(record, f"additive/{name}")
    if Path(plan["additive_files"]["cuda_plan.py"]["path"]).resolve() != Path(__file__).resolve():
        raise PlanError("active plan implementation is unbound")
    if verify_environment:
        expected = plan["environment"]
        packages = expected.get("packages") if isinstance(expected, dict) else None
        if (environment() != expected
                or expected.get("python") != "3.10.12"
                or not isinstance(packages, dict)
                or packages.get("torch") != "2.7.0"
                or packages.get("transformers") != "4.57.3"
                or packages.get("Jinja2") != JINJA2_VERSION):
            raise PlanError("CUDA runtime environment changed")
    lock = plan["lock"]
    if lock["path"] != CUDA["lock_path"]:
        raise PlanError("lock path changed")
    stat = Path(lock["path"]).stat()
    if (stat.st_dev, stat.st_ino) != (lock["device"], lock["inode"]):
        raise PlanError("persistent lock inode changed")
    return plan


def validate_review(plan: dict[str, Any], path: Path) -> dict[str, Any]:
    value = read(path)
    expected = {key: record["sha256"] for key, record in plan["additive_files"].items()}
    if (value.get("schema") != "counterfactual-cuda-fp32-launch-review/v1"
            or value.get("plan_sha256") != plan["plan_sha256"]
            or value.get("additive_sha256") != expected
            or value.get("independent_review") is not True
            or value.get("implementation_accepted") is not True
            or value.get("quality_certified") is not False
            or value.get("promotion_allowed") is not False
            or value.get("network_allowed") is not False
            or value.get("training_allowed") is not False):
        raise PlanError("independent launch review does not match plan")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--additive-root", type=Path)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.validate:
        plan = validate_plan(args.validate)
    else:
        if any(getattr(args, name) is None for name in ("inventory", "bundle", "model_root", "additive_root", "release", "output")):
            parser.error("prepare requires all input/output paths")
        plan = prepare_plan(inventory_path=args.inventory, bundle=args.bundle, model_root=args.model_root, additive_root=args.additive_root, release_path=args.release, output=args.output)
    print(json.dumps({"plan_sha256": plan["plan_sha256"], "quality_certified": False}))


if __name__ == "__main__":
    main()
