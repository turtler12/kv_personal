#!/usr/bin/env python3
"""TRAIN-only OLMo-to-Granite layer calibration without tensor persistence."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import stat
import sys
import traceback
from typing import Any, Mapping, Sequence

CONFIG_SCHEMA = "olmo-granite-selected-layer-calibration-config/v1"
RESULT_SCHEMA = "olmo-granite-selected-layer-calibration-result/v1"
FLAGS = {key: False for key in (
    "quality_certified", "qualification_allowed", "route_qualified",
    "winner_selected", "promotion_allowed",
)}
HELPERS = {
    "roster_runtime", "resource_guard", "mesh_architectures", "mesh_rendering",
    "transfer_runtime", "selected_layer_training", "fit_probe", "layer_metrics",
    "prepare_audit",
}
TOP_KEYS = {
    "schema", "worker_id", "seed", "helpers", "code", "calibration_data",
    "cases", "source_manifest", "training_physical_closure", "manifest", "plan",
    "prospective_inputs", "prospective_approval", "preparer", "target_snapshot",
    "accepted_target_model_manifest", "algorithm", "cuda", "lock", "output_root",
    "timeout_seconds", "inner_timeout_seconds", "tensor_budget", "flags",
}
CODE_KEYS = {"driver", "launcher", "collector"}
SEED = 2026100304
TIMEOUT = 1800
INNER_TIMEOUT = 1680
POSITION_INDICES = [7, 23, 39, 55, 71, 87, 103, 119]
DIMENSIONS = {"source_layers": 32, "source_width": 8192,
              "target_layers": 40, "target_width": 2048}
ALGORITHM = {
    "fit_documents": 32, "selection_documents": 32, "outer_documents": 64,
    "samples_per_document": 8, "regular_positions": 128,
    "position_indices": POSITION_INDICES, "ridge_fraction": 0.01,
    "mapping": "monotone_maximum_sum", "forced_endpoints": False,
    "tie_break": "lowest_source_index", "selection_normalization": "fit32_only",
    "outer_refit_normalization": "fit_plus_selection64_only",
}
TENSOR_BUDGET = {"metadata_max_bytes": 256 << 20, "disk_reserve_bytes": 30 << 30,
                 "tensor_files_created": 0}
CUDA = {"allocator_limit_bytes": 44 << 30, "device": "cuda:0",
        "disk_reserve_bytes": 30 << 30,
        "gpu_uuid": "GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e",
        "minimum_free_bytes": 50 << 30, "minimum_host_available_bytes": 64 << 30,
        "process_ceiling_bytes": 43 << 30, "process_rss_ceiling_bytes": 64 << 30,
        "protected_pid": 68068}
LOCK = {"device": 64769, "inode": 30718008,
        "path": "/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock"}


class CalibrationError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def binding(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check(value: Any) -> Path:
    if not isinstance(value, Mapping) or set(value) != {"path", "bytes", "sha256"}:
        raise CalibrationError("file binding fields changed")
    path = Path(str(value["path"]))
    try:
        observed = path.lstat()
    except OSError as exc:
        raise CalibrationError(f"bound file unavailable: {path}") from exc
    if (not path.is_absolute() or path.is_symlink() or not stat.S_ISREG(observed.st_mode)
            or observed.st_size != value["bytes"] or sha256(path) != value["sha256"]):
        raise CalibrationError(f"bound file changed: {path}")
    return path


def stat_check(value: Mapping[str, Any]) -> Path:
    path = Path(str(value.get("path", "")))
    observed = path.lstat()
    actual = {"path": str(path), "bytes": observed.st_size, "device": observed.st_dev,
              "inode": observed.st_ino, "mtime_ns": observed.st_mtime_ns}
    if path.is_symlink() or not stat.S_ISREG(observed.st_mode) or actual != dict(value):
        raise CalibrationError("historical source stat identity changed")
    return path


def write(path: Path, value: Any) -> dict[str, Any]:
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return binding(path)


def append(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def resource_snapshot(config: Mapping[str, Any], guard: Any, *, admission: bool,
                      torch: Any | None = None, require_own: bool = True) -> dict[str, Any]:
    row = guard.resources(dict(config), admission=admission)
    processes = row.get("processes", [])
    pids = {item.get("pid") for item in processes if isinstance(item, Mapping)}
    allowed = {config["cuda"]["protected_pid"], os.getpid()}
    if (not pids.issubset(allowed)
            or config["cuda"]["protected_pid"] not in pids
            or (admission and os.getpid() in pids)
            or (require_own and not admission and os.getpid() not in pids)
            or row.get("host_memory", {}).get("available_bytes", 0)
            < config["cuda"]["minimum_host_available_bytes"]
            or row.get("host_memory", {}).get("process_rss_bytes", 1 << 100)
            > config["cuda"]["process_rss_ceiling_bytes"]
            or row.get("own_bytes", 1 << 100) > config["cuda"]["process_ceiling_bytes"]
            or row.get("free_disk_bytes", 0) < config["cuda"]["disk_reserve_bytes"]):
        raise CalibrationError("resource ownership or fixed ceiling changed")
    if admission and row.get("gpu", {}).get("free_bytes", 0) < config["cuda"]["minimum_free_bytes"]:
        raise CalibrationError("GPU admission reserve changed")
    if torch is not None:
        row = {**row, "allocated_bytes": int(torch.cuda.memory_allocated()),
               "reserved_bytes": int(torch.cuda.memory_reserved()),
               "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
               "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}
        if max(row["peak_allocated_bytes"], row["peak_reserved_bytes"]) > config["cuda"]["allocator_limit_bytes"]:
            raise CalibrationError("CUDA allocator ceiling changed")
    return row


def jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return jsonable(asdict(value))
    detach = getattr(value, "detach", None)
    if callable(detach):
        detached: Any = detach()
        return detached.cpu().tolist()
    if isinstance(value, Mapping):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CalibrationError(f"cannot import helper: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_helpers(config: Mapping[str, Any]) -> dict[str, Any]:
    paths = {name: check(config["helpers"][name]) for name in sorted(HELPERS)}
    for directory in {str(path.parent) for path in paths.values()}:
        if directory not in sys.path:
            sys.path.insert(0, directory)
    return {name: load_module(name, paths[name]) for name in sorted(HELPERS)}


def _false(value: Mapping[str, Any], label: str) -> None:
    if any(value.get(key) is not False for key in FLAGS):
        raise CalibrationError(f"{label} flags changed")


def same_binding(left: Any, right: Any) -> bool:
    return (isinstance(left, Mapping) and isinstance(right, Mapping)
            and left.get("bytes") == right.get("bytes")
            and left.get("sha256") == right.get("sha256"))


def validate_config(config: Mapping[str, Any], config_path: Path, claimed: str,
                    *, verify_source_stats: bool = True) -> dict[str, Any]:
    if set(config) != TOP_KEYS or config.get("schema") != CONFIG_SCHEMA or sha256(config_path) != claimed:
        raise CalibrationError("config contract or SHA changed")
    if (config.get("worker_id") != "h100" or config.get("seed") != SEED
            or config.get("timeout_seconds") != TIMEOUT
            or config.get("inner_timeout_seconds") != INNER_TIMEOUT
            or config.get("algorithm") != ALGORITHM
            or config.get("tensor_budget") != TENSOR_BUDGET
            or config.get("cuda") != CUDA or config.get("lock") != LOCK
            or config.get("flags") != FLAGS):
        raise CalibrationError("fixed calibration contract changed")
    if set(config.get("helpers", {})) != HELPERS or set(config.get("code", {})) != CODE_KEYS:
        raise CalibrationError("helper/code inventory changed")
    for item in [*config["helpers"].values(), *config["code"].values(),
                 config["calibration_data"], config["cases"], config["source_manifest"],
                 config["training_physical_closure"], config["manifest"], config["plan"],
                 config["prospective_inputs"], config["prospective_approval"],
                 config["preparer"],
                 config["accepted_target_model_manifest"]]:
        check(item)
    if check(config["code"]["driver"]).resolve() != Path(__file__).resolve():
        raise CalibrationError("active driver differs from bound driver")
    if config.get("target_snapshot") != (
        "/home/ubuntu/model-mesh-20260926/models/"
        "models--ibm-granite--granite-3.3-8b-instruct/snapshots/"
        "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
    ):
        raise CalibrationError("target snapshot changed")
    data = json.loads(check(config["calibration_data"]).read_text())
    cases = json.loads(check(config["cases"]).read_text())
    source_manifest = json.loads(check(config["source_manifest"]).read_text())
    physical = json.loads(check(config["training_physical_closure"]).read_text())
    approval = json.loads(check(config["prospective_approval"]).read_text())
    prospective = json.loads(check(config["prospective_inputs"]).read_text())
    data_bindings = data.get("bindings", {})
    if (data.get("schema") != "olmo-granite-selected-layer-calibration-data/v1"
            or data.get("selection_seed") != SEED or data.get("counts") != {
                "total": 128, "fit": 32, "selection": 32,
                "outer_diagnostic": 64, "per_bucket": 64}
            or data.get("response_contract") != {
                "regular_positions_function": "prepare_audit._positions(target_geometry,128)",
                "zero_based_indices": POSITION_INDICES,
                "source_alignment": "alignment_plan(source_geometry,target_geometry)",
                "target_response_aligned": False}
            or data.get("source_tensor_values_read") is not False
            or data.get("dev_tensor_values_read") is not False
            or cases.get("schema") != "olmo-granite-route-cases/v1"
            or source_manifest.get("schema") != "olmo-granite-route-source-combined-manifest/v1"
            or physical.get("schema") != "olmo-granite-route-training-physical-closure/v1"
            or physical.get("verdict") != "PASS_ROUTE_TRAINING_PHYSICAL_CLOSURE"
            or approval.get("schema") != "olmo-granite-selected-layer-prospective-plan-review/v1"
            or approval.get("verdict") != "APPROVE_FIXED_SELECTED_LAYER_STUDY_PLAN"
            or approval.get("approved") is not True or approval.get("gpu_execution_approved") is not False
            or prospective.get("schema") != "olmo-granite-selected-layer-comparison-prospective-inputs/v1"):
        raise CalibrationError("frozen calibration lineage changed")
    for name, config_name in (
        ("cases", "cases"), ("source_manifest", "source_manifest"),
        ("training_physical_closure", "training_physical_closure"),
        ("plan", "plan"), ("prospective_inputs", "prospective_inputs"),
        ("prospective_approval", "prospective_approval"), ("preparer", "preparer"),
    ):
        if not same_binding(data_bindings.get(name), config.get(config_name)):
            raise CalibrationError("calibration data binding crosslink changed")
    for value, label in ((data, "data"), (physical, "physical"), (approval, "approval"),
                         (prospective, "prospective")):
        _false(value, label)
    records = data.get("records")
    if (not isinstance(records, list) or len(records) != 128
            or [row.get("case_id") for row in records] != data.get("case_ids")
            or canonical(data.get("case_ids")) != data.get("case_ids_sha256")
            or len({row.get("case_id") for row in records}) != 128
            or len({row.get("article_sha256") for row in records}) != 128):
        raise CalibrationError("calibration record inventory changed")
    if verify_source_stats:
        for row in records:
            stat_check(row["source_stat_identity"])
    case_rows = {row["id"]: row for row in cases["training_cases"]}
    source_rows = {row["case_id"]: row for row in source_manifest["records"]}
    for row in records:
        case_id = row["case_id"]
        if (case_id not in case_rows or case_id not in source_rows
                or case_rows[case_id].get("study_split") != "training"
                or source_rows[case_id].get("study_split") != "training"
                or source_rows[case_id].get("file") != row.get("source_file")
                or source_rows[case_id].get("stat_identity") != row.get("source_stat_identity")
                or source_rows[case_id].get("shape") != [32, case_rows[case_id]["render_checks"]["olmo2"]["prefix_tokens"], 8192]
                or source_rows[case_id].get("dtype") != "torch.float32"):
            raise CalibrationError("selected TRAIN source crosslink changed")
    roster_manifest = json.loads(check(config["manifest"]).read_text())
    target_spec = roster_manifest.get("models", {}).get("granite")
    if not isinstance(target_spec, Mapping) or target_spec.get("path") != config["target_snapshot"]:
        raise CalibrationError("target model specification changed")
    return {"data": data, "cases": case_rows, "source": source_rows,
            "target_spec": target_spec,
            "accepted_target_manifest": json.loads(check(config["accepted_target_model_manifest"]).read_text())}


def normalized_depth_mapping() -> tuple[int, ...]:
    return tuple(round(target * 31 / 39) for target in range(40))


def apply_sparse_positions(plan: Any, source: Any, positions: Sequence[int], torch: Any) -> tuple[Any, str]:
    """Apply only selected sparse alignment rows; never materialize a dense plan."""
    position_by_target = {target: index for index, target in enumerate(positions)}
    edge_rows = [index for index, target in enumerate(plan.target_index.tolist())
                 if int(target) in position_by_target]
    if not edge_rows:
        raise CalibrationError("selected alignment positions have no sparse edges")
    edge_index = torch.tensor(edge_rows, dtype=torch.long, device=plan.source_index.device)
    target_index = plan.target_index[edge_index]
    source_index = plan.source_index[edge_index]
    weight = plan.weight[edge_index]
    remapped = torch.tensor([position_by_target[int(value)] for value in target_index.tolist()],
                            dtype=torch.long, device=source.device)
    gathered = source[:, source_index.to(source.device)] * weight.to(source.device)[None, :, None]
    aligned = torch.zeros((source.shape[0], len(positions), source.shape[2]),
                          dtype=source.dtype, device=source.device)
    aligned.index_add_(1, remapped, gathered)
    sparse_digest = hashlib.sha256()
    for value in (target_index, source_index, weight, plan.edge_geometry[edge_index]):
        sparse_digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return aligned, sparse_digest.hexdigest()


def score_matrix(evaluation: Mapping[str, Any]) -> Any:
    score = (evaluation["k_r2"] + evaluation["v_r2"]) / 2
    return score - (evaluation["anchor_k_r2"] + evaluation["anchor_v_r2"])[None, :] / 2


def calibrate(samples: Mapping[str, tuple[Any, Any]], records: Sequence[Mapping[str, Any]],
              metrics: Any, torch: Any, freeze: Any, *, device: Any = "cpu") -> dict[str, Any]:
    def joined(splits: set[str]) -> tuple[Any, Any]:
        chosen = [row for row in records if row["calibration_split"] in splits]
        return tuple(torch.cat([samples[row["case_id"]][index] for row in chosen], dim=1).to(device)
                     for index in (0, 1))  # type: ignore[return-value]

    fit_source, fit_target = joined({"fit"})
    selection_source, selection_target = joined({"selection"})
    fitted = metrics.fit_centered_kernel_ridge(fit_source, fit_target, torch)
    selection = metrics.evaluate_centered_kernel_ridge(
        fitted, selection_source, selection_target, torch, samples_per_document=8)
    aggregate = score_matrix(selection)
    frozen_raw = metrics.freeze_mapping(aggregate.unsqueeze(0), torch, monotone=True)
    mapping = metrics.FrozenLayerMapping(frozen_raw.source_by_target, frozen_raw.strategy,
                                         32, 40, 32)
    baseline = metrics.FrozenLayerMapping(normalized_depth_mapping(), "normalized_depth", 32, 40, 0)
    frozen = {"schema": "olmo-granite-selected-layer-frozen-mapping/v1",
              "mapping": asdict(mapping), "normalized_depth": asdict(baseline),
              "fit_case_ids": [row["case_id"] for row in records if row["calibration_split"] == "fit"],
              "selection_case_ids": [row["case_id"] for row in records if row["calibration_split"] == "selection"],
              "source_stat_identities": [row["source_stat_identity"] for row in records],
              "case_ids_sha256": canonical([row["case_id"] for row in records]),
              "algorithm": ALGORITHM,
              "outer_cases_opened": False, "selection_probe": jsonable(selection), **FLAGS}
    freeze(frozen)
    del fitted, selection_source, selection_target
    combined_source, combined_target = joined({"fit", "selection"})
    outer_source, outer_target = joined({"outer_diagnostic"})
    refit = metrics.fit_centered_kernel_ridge(combined_source, combined_target, torch)
    outer = metrics.evaluate_centered_kernel_ridge(
        refit, outer_source, outer_target, torch, samples_per_document=8)
    columns = torch.arange(40, device=outer["k_r2"].device)
    comparisons: dict[str, Any] = {}
    for name, chosen in (("primary_monotone", mapping), ("normalized_depth", baseline)):
        index = torch.tensor(chosen.source_by_target, device=columns.device)
        comparisons[name] = {
            kind: {
                "per_layer_r2": outer[f"{kind}_r2"][index, columns].tolist(),
                "mean_r2": float(outer[f"{kind}_r2"][index, columns].mean().item()),
                "anchor_mean_r2": float(outer[f"anchor_{kind}_r2"].mean().item()),
                "paired_document_r2": outer[f"document_{kind}_r2"][:, index, columns].mean(dim=1).tolist(),
            } for kind in ("k", "v")}
    return {"mapping": asdict(mapping), "normalized_depth": asdict(baseline),
            "selection_score_matrix": jsonable(aggregate), "outer_probe": jsonable(outer),
            "comparisons": comparisons}


def capture_case(runtime: Any, raw_case: Mapping[str, Any], row: Mapping[str, Any],
                 source_record: Mapping[str, Any], helpers: Mapping[str, Any], torch: Any) -> tuple[Any, Any, dict[str, Any]]:
    saved = torch.load(stat_check(row["source_stat_identity"]), map_location="cpu", weights_only=True)
    source = saved["source"]
    provenance_schema_valid = (
        source_record.get("provenance") == "accepted_fit_reuse" and "schema" not in saved
    ) or (
        source_record.get("provenance") == "new_source_capture"
        and saved.get("schema") == "olmo-granite-route-source-capture/v1"
    )
    if (not provenance_schema_valid
            or saved.get("case_id") != row["case_id"]
            or saved.get("article_sha256") != row["article_sha256"]
            or saved.get("source_geometry") != source_record["source_geometry"]
            or canonical(saved.get("prefix_ids")) != row["source_prefix_ids_sha256"]
            or saved.get("source_only_trace") != source_record.get("source_only_trace")
            or saved.get("prefill_proof") != source_record.get("prefill_proof")
            or list(source.shape) != [32, source_record["source_geometry"]["token_count"], 8192]
            or source.dtype != torch.float32 or not bool(torch.isfinite(source).all())):
        raise CalibrationError("source tensor payload changed")
    rendered = helpers["mesh_rendering"].render_natural(runtime.tokenizer, raw_case)
    expected = raw_case["render_checks"]["granite"]
    prefix_ids = rendered.get("prefix_ids")
    expected_ids = expected.get("prefix_ids", {})
    if (not isinstance(prefix_ids, list)
            or len(prefix_ids) != expected_ids.get("count")
            or canonical(prefix_ids) != expected_ids.get("sha256")
            or canonical(prefix_ids) != row.get("target_prefix_ids_sha256")
            or rendered.get("prefix_tokens") != expected.get("prefix_tokens")
            or rendered.get("prefix_sha256") != expected.get("prefix_sha256")
            or rendered.get("split_character") != expected.get("split_character")):
        raise CalibrationError("target prefix rendering changed")
    runtime.trace.clear()
    cache = helpers["transfer_runtime"].prefix_cache(runtime, rendered, "selected-layer-calibration-prefix")
    target = helpers["mesh_architectures"].cache_to_content(cache, runtime.model).detach().cpu()
    regular = helpers["prepare_audit"]._positions(rendered["geometry"], 128)
    positions = [regular[index] for index in POSITION_INDICES]
    plan = helpers["mesh_rendering"].alignment_plan(saved["source_geometry"], rendered["geometry"])
    aligned, alignment_sha256 = apply_sparse_positions(plan, source, positions, torch)
    chosen = target[:, positions]
    trace = runtime.trace
    if (list(aligned.shape) != [32, 8, 8192]
            or list(chosen.shape) != [40, 8, 2048]
            or not bool(torch.isfinite(aligned).all())
            or not bool(torch.isfinite(chosen).all())):
        raise CalibrationError("calibration response geometry changed")
    if (not isinstance(trace, list) or len(trace) != 1
            or trace[0].get("model_id") != "granite"
            or trace[0].get("purpose") != "selected-layer-calibration-prefix"
            or trace[0].get("input_tokens") != len(rendered["prefix_ids"])
            or trace[0].get("input_ids_sha256") != canonical([rendered["prefix_ids"]])
            or trace[0].get("generated_native_prefix") is not True):
        raise CalibrationError("target prefix-only trace changed")
    evidence = {"case_id": row["case_id"], "positions": positions,
                "alignment_sha256": alignment_sha256,
                "target_prefix_ids_sha256": canonical(prefix_ids),
                "target_batch_ids_sha256": canonical([prefix_ids]),
                "target_trace": jsonable(trace), "source_shape": list(source.shape),
                "aligned_shape": list(aligned.shape), "target_shape": list(chosen.shape)}
    del cache, target, source, saved
    return aligned, chosen, evidence


def execute(config: Mapping[str, Any], validated: Mapping[str, Any], output: Path) -> dict[str, Any]:
    import torch
    import transformers
    helpers = load_helpers(config)
    output.mkdir(parents=False, exist_ok=False)
    write(output / "RUN.json", {"schema": "olmo-granite-selected-layer-calibration-run/v1",
                                "pid": os.getpid(), "config_sha256": sha256(Path(config["_path"])), **FLAGS})
    resources_file = output / "resources.jsonl"
    append(resources_file, {"stage": "admission",
                            **resource_snapshot(config, helpers["resource_guard"], admission=True)})
    runtime = None
    samples: dict[str, tuple[Any, Any]] = {}
    evidence: list[dict[str, Any]] = []
    try:
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise CalibrationError("CUBLAS_WORKSPACE_CONFIG changed")
        if os.environ.get("CUDA_VISIBLE_DEVICES") != config["cuda"]["gpu_uuid"]:
            raise CalibrationError("CUDA_VISIBLE_DEVICES changed")
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_device(0)
        total_memory = int(torch.cuda.get_device_properties(0).total_memory)
        torch.cuda.set_per_process_memory_fraction(
            config["cuda"]["allocator_limit_bytes"] / total_memory, 0)
        write(output / "runtime-controls.json", {
            "schema": "olmo-granite-selected-layer-calibration-runtime-controls/v1",
            "seed": SEED, "cuda_seeded": True,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "allocator_limit_bytes": config["cuda"]["allocator_limit_bytes"],
            "device_total_memory": total_memory, **FLAGS})
        runtime = helpers["selected_layer_training"].build_bf16_runtime(
            validated["target_spec"], torch=torch, transformers=transformers,
            rendering=helpers["mesh_rendering"], roster=helpers["roster_runtime"])
        before = helpers["roster_runtime"].parameter_manifest(torch, runtime.model)
        if before != validated["accepted_target_manifest"]:
            raise CalibrationError("loaded target differs from accepted frozen manifest")
        write(output / "model-before.json", before)
        records = validated["data"]["records"]
        early = [row for row in records if row["calibration_split"] != "outer_diagnostic"]
        outer = [row for row in records if row["calibration_split"] == "outer_diagnostic"]
        for index, row in enumerate(early, 1):
            aligned, chosen, meta = capture_case(
                runtime, validated["cases"][row["case_id"]], row,
                validated["source"][row["case_id"]], helpers, torch)
            samples[row["case_id"]] = (aligned, chosen)
            evidence.append(meta)
            del aligned, chosen, meta
            if index in {1, len(early)}:
                append(resources_file, {"stage": f"calibration-{index}",
                                        **resource_snapshot(config, helpers["resource_guard"], admission=False, torch=torch)})
        frozen_binding: dict[str, Any] = {}
        def freeze(value: Any) -> None:
            nonlocal frozen_binding
            frozen_binding = write(output / "FROZEN-MAPPING.json", value)
            append(resources_file, {"stage": "mapping-frozen-before-outer",
                                    **resource_snapshot(config, helpers["resource_guard"], admission=False, torch=torch)})
            for row in outer:
                aligned, chosen, meta = capture_case(runtime, validated["cases"][row["case_id"]], row,
                                                      validated["source"][row["case_id"]], helpers, torch)
                samples[row["case_id"]] = (aligned, chosen)
                evidence.append(meta)
                del aligned, chosen, meta
        result = calibrate(samples, records, helpers["layer_metrics"], torch, freeze,
                           device=runtime.device)
        after = helpers["roster_runtime"].parameter_manifest(torch, runtime.model)
        if before != after or before.get("finite") is not True:
            raise CalibrationError("frozen target model changed")
        write(output / "model-after.json", after)
        feature_evidence = list(evidence)
        samples.clear()
        evidence.clear()
        gc.collect()
        torch.cuda.empty_cache()
        features_destroyed = write(output / "FEATURES-DESTROYED.json", {
            "schema": "olmo-granite-selected-layer-calibration-features-destroyed/v1",
            "case_feature_sets_destroyed": 128, "tensor_files_created": 0,
            "outer_diagnostic_read_after_mapping_freeze": True, **FLAGS})
        result.update({"schema": RESULT_SCHEMA, "config_sha256": sha256(Path(config["_path"])),
                       "frozen_mapping": frozen_binding, "cases": 128,
                       "inputs": {name: dict(config[name]) for name in (
                           "calibration_data", "cases", "source_manifest",
                           "training_physical_closure", "manifest", "plan",
                           "prospective_inputs", "prospective_approval", "preparer",
                           "accepted_target_model_manifest")},
                       "code": {name: dict(value) for name, value in config["code"].items()},
                       "target_prefix_forwards": 128, "suffix_forwards": 0,
                       "tensor_files_created": 0, "feature_evidence": feature_evidence,
                       "features_destroyed": features_destroyed,
                       "training_performed": False, "dev_evaluation_performed": False, **FLAGS})
        result_binding = write(output / "result.json", result)
        cleanup = helpers["roster_runtime"]._final_cleanup(torch, runtime)
        runtime = None
        if cleanup.get("strict_zero") is not True:
            raise CalibrationError("target cleanup was not strict-zero")
        cleanup_binding = write(output / "cleanup.json", cleanup)
        append(resources_file, {"stage": "completed",
                                **resource_snapshot(config, helpers["resource_guard"], admission=False,
                                                    torch=torch, require_own=False)})
        write(output / "WORK-COMPLETE.json", {"schema": "olmo-granite-selected-layer-calibration-work-complete/v1",
                                              "result": result_binding, "cleanup": cleanup_binding, **FLAGS})
        return result
    finally:
        samples.clear()
        evidence.clear()
        gc.collect()
        if runtime is not None:
            active_error = sys.exc_info()[0] is not None
            try:
                receipt = helpers["roster_runtime"]._final_cleanup(torch, runtime)
                if not (output / "cleanup.json").exists():
                    write(output / "cleanup.json", receipt)
                if receipt.get("strict_zero") is not True and not active_error:
                    raise CalibrationError("target cleanup was not strict-zero")
            except BaseException as cleanup_error:
                if not (output / "cleanup-error.json").exists():
                    write(output / "cleanup-error.json", {
                        "schema": "olmo-granite-selected-layer-calibration-cleanup-error/v1",
                        "error": repr(cleanup_error), **FLAGS})
                if not active_error:
                    raise


def validate_only(config: Mapping[str, Any], validated: Mapping[str, Any]) -> dict[str, Any]:
    import torch
    helpers = load_helpers(config)
    return {"schema": "olmo-granite-selected-layer-calibration-cpu-validation/v1",
            "config_sha256": sha256(Path(config["_path"])), "cpu_validation_passed": True,
            "imported_helpers": sorted(helpers), "calibration_cases_verified": len(validated["data"]["records"]),
            "source_files_statted": 128, "source_tensors_loaded": 0,
            "tensor_values_loaded": 0, "torch_imported": True,
            "cuda_initialized": torch.cuda.is_initialized(), **FLAGS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config["_path"] = str(args.config)
    validation_config = {key: value for key, value in config.items() if key != "_path"}
    validated = validate_config(validation_config, args.config, args.config_sha256)
    if args.validate_only:
        print(json.dumps(validate_only(config, validated), sort_keys=True))
        return
    if args.output != Path(config["output_root"]) / "run-v1":
        raise CalibrationError("output path differs from frozen config")
    def timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError("calibration inner timeout expired")
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(INNER_TIMEOUT)
    try:
        execute(config, validated, args.output)
    except BaseException as exc:
        if args.output.is_dir() and not (args.output / "FAILED.json").exists():
            write(args.output / "FAILED.json", {"schema": "olmo-granite-selected-layer-calibration-failed/v1",
                                                "error": repr(exc), "traceback": traceback.format_exc(), **FLAGS})
        raise
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == "__main__":
    main()
