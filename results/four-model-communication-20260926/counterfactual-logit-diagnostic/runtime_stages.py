"""Sequential source and recipient stages; invoked only by the gated supervisor."""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any

import torch

import runtime_cache as cache_tools
import runtime_measure as measurements
import runtime_validate
import scorer
import tokenizer_prepare

VARIANTS = ("original", "counterfactual")


def _json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _append(path: Path, value: Any) -> None:
    with path.open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _safe_case(case_id: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", case_id) is None:
        raise ValueError("unsafe case ID")
    return case_id


def require_disk(output: Path, plan: dict[str, Any]) -> int:
    available = shutil.disk_usage(output).free
    required = int(plan["budgets"]["disk_bytes"])
    if available < required:
        raise RuntimeError(f"free disk below frozen reservation: {available} < {required}")
    return available


def _content_bytes(geometry: dict[str, Any]) -> int:
    return math.prod(geometry["content_shape"]) * 4


def validate_rendering(rendered: dict[str, Any], expected: dict[str, Any]) -> None:
    """Compare actual frozen renderer output with the predeclared tokenization."""
    for actual_key, expected_key in (
        ("prefix_ids", "prefix_ids"),
        ("suffix_ids", "question_suffix_ids"),
        ("empty_ids", "empty_ids"),
    ):
        if rendered[actual_key] != expected[expected_key]:
            raise ValueError(f"frozen rendering drift: {actual_key}")
    if tokenizer_prepare.canonical_sha256(rendered["geometry"]) != expected["semantic_coordinates_sha256"]:
        raise ValueError("frozen semantic geometry drift")
    if len(rendered["prefix_ids"]) != expected["prefix_token_count"]:
        raise ValueError("frozen prefix length drift")


def _memory(output: Path, stage: str, event: str, device: torch.device, **fields: Any) -> None:
    record: dict[str, Any] = {
        "time": time.time(), "pid": os.getpid(), "stage": stage, "event": event,
        "sample_is_not_peak": True, "quality_certified": False, **fields,
    }
    if device.type == "mps":
        record["current_allocated_bytes"] = torch.mps.current_allocated_memory()
        record["driver_allocated_bytes"] = torch.mps.driver_allocated_memory()
    _append(output / "memory-samples.jsonl", record)


def _cleanup(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def _runtime_manifest(plan: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    record = plan.get("bindings", {}).get("manifest")
    path_value = plan.get("manifest_path")
    arguments = config.get("arguments")
    configured_path = arguments.get("manifest") if isinstance(arguments, dict) else None
    if not isinstance(path_value, str) or not isinstance(configured_path, str):
        raise ValueError("runtime manifest binding changed")
    if (
        not isinstance(record, dict)
        or set(record) != {"path", "sha256"}
        or path_value != record["path"]
        or configured_path != path_value
        or scorer.file_sha256(Path(path_value)) != record["sha256"]
        or config.get("manifest_sha256") != record["sha256"]
    ):
        raise ValueError("runtime manifest binding changed")
    value = json.loads(Path(path_value).read_text())
    if not isinstance(value, dict):
        raise ValueError("runtime manifest must be an object")
    if (
        value.get("schema") != "four-model-mesh/v1"
        or value.get("require_model_integrity") is not True
        or value.get("device") != plan.get("device")
        or value.get("dtype") != plan.get("dtype")
        or value.get("attention") != plan.get("attention")
    ):
        raise ValueError("runtime manifest execution settings changed")
    maximum_prefix = value.get("maximum_prefix_tokens")
    maximum_total = value.get("maximum_total_tokens")
    if (
        isinstance(maximum_prefix, bool)
        or not isinstance(maximum_prefix, int)
        or maximum_prefix <= 0
        or isinstance(maximum_total, bool)
        or not isinstance(maximum_total, int)
        or maximum_total <= 0
        or maximum_prefix > maximum_total
    ):
        raise ValueError("runtime manifest token budgets are invalid")
    manifest_models = value.get("models")
    config_models = config.get("models")
    if not isinstance(manifest_models, dict) or not isinstance(config_models, dict):
        raise ValueError("runtime manifest models missing")
    if any(
        manifest_models.get(alias) != config_models.get(alias)
        for alias in ("qwen3", "phi3")
    ):
        raise ValueError("runtime manifest models differ from training config")
    return value


def _new_runtime(plan: dict[str, Any], core: dict[str, Any], output: Path, stage: str) -> Any:
    campaign = core["mesh_campaign"]
    config = json.loads(Path(plan["config_path"]).read_text())
    manifest = _runtime_manifest(plan, config)
    campaign.initialize_runtime(plan["device"], 0.9, mps_memory_fraction=plan["mps_memory_fraction"])
    torch.set_num_threads(1)
    alias = "qwen3" if stage == "source" else "phi3"
    runtime = campaign.ModelRuntime(manifest, alias, plan["device"], plan["dtype"], plan["attention"])
    runtime.process_artifact_id = f"diagnostic-{stage}-{os.getpid()}"
    runtime.process_artifact_sha256 = plan["plan_sha256"]
    runtime.checkpoint_sha256 = plan["bindings"]["checkpoint"]["sha256"]
    runtime.source_identity = config["models"]["qwen3"]["identity"]
    runtime.runtime_file_sha256 = {
        name: item["sha256"] for name, item in plan["bindings"].items()
        if name.startswith("runtime_") and name.endswith(".py")
    }

    def cleanup() -> None:
        _cleanup(runtime.device)
        # ModelRuntime also records a hook trace; the measurement helper keeps
        # the richer per-call observations. Avoid retaining duplicate histories.
        runtime.trace.clear()
        _memory(output, stage, "after_physical_call_cleanup", runtime.device)

    runtime.cleanup_callback = cleanup
    _memory(output, stage, "model_loaded", runtime.device, model=runtime.identity)
    return runtime


def _capture_source(
    runtime: Any,
    rendered: dict[str, Any],
    expected: dict[str, Any],
    destination: Path,
    metadata: dict[str, Any],
    campaign: Any,
    committed_bytes: int = 0,
) -> dict[str, Any]:
    required = _content_bytes(expected)
    # Native FP16 K/V, GPU FP32 content, CPU FP32 content, and hashing scratch.
    cache_tools.check_resident_budget(required // 2, required, required, required)
    runtime.trace.clear()
    runtime._forward_purpose = "diagnostic-source-prefill"
    try:
        with torch.no_grad():
            content = runtime.capture(rendered)
        observed = copy.deepcopy(runtime.trace)
    finally:
        runtime._forward_purpose = None
    prefix = rendered["prefix_ids"]
    if len(observed) != 1:
        raise ValueError("source capture must have exactly one observed source forward")
    forward = observed[0]
    if (
        forward["model_id"] != "qwen3"
        or forward["cache_present"] is not False
        or forward["prefix_tokens_forwarded"] != len(prefix)
        or forward["input_tokens"] != len(prefix)
        or forward["input_ids_sha256"] != campaign.digest([prefix])
    ):
        raise ValueError("source capture forwarded something other than its frozen prefix")
    if list(content.shape) != expected["content_shape"] or content.dtype != torch.float32:
        raise ValueError("source capture content geometry mismatch")
    cpu = content.detach().cpu()
    del content
    record = cache_tools.save_content(destination, cpu, {**metadata, "source_forward_trace": observed}, committed_bytes=committed_bytes)
    del cpu
    runtime.cleanup_callback()
    return record


def run_source(
    output: Path, plan: dict[str, Any], core: dict[str, Any], selection: dict[str, Any], tokenization: dict[str, Any]
) -> dict[str, Any]:
    require_disk(output, plan)
    source_root = output / "sources"
    source_root.mkdir(exist_ok=False)
    runtime = _new_runtime(plan, core, output, "source")
    # The other architecture contributes only a tokenizer in this process.
    campaign = core["mesh_campaign"]
    config = json.loads(Path(plan["config_path"]).read_text())
    target_tokenizer = campaign.AutoTokenizer.from_pretrained(
        config["models"]["phi3"]["path"], use_fast=True, trust_remote_code=False, local_files_only=True
    )
    token_cases = {item["case_id"]: item for item in tokenization["cases"]}
    records: dict[str, Any] = {}
    for case in selection["cases"]:
        require_disk(output, plan)
        case_id = _safe_case(case["id"])
        token_case = token_cases[case_id]
        case_root = source_root / case_id
        case_root.mkdir(exist_ok=False)
        current: dict[str, Any] = {}
        committed_bytes = 0
        for variant in VARIANTS:
            rendered = {
                alias: core["mesh_rendering"].render_case(tokenizer, case, counterfactual=variant == "counterfactual")
                for alias, tokenizer in (("source", runtime.tokenizer), ("target", target_tokenizer))
            }
            for side in ("source", "target"):
                validate_rendering(rendered[side], token_case["geometry"][variant][side])
            semantic = {side: value["geometry"] for side, value in rendered.items()}
            record = _capture_source(
                runtime, rendered["source"], token_case["geometry"][variant]["source"],
                case_root / f"{variant}.pt",
                {"case_id": case_id, "variant": variant, "model_identity": runtime.identity,
                 "domain": "source",
                 "geometry_sha256": token_case["geometry"][variant]["source"]["geometry_sha256"],
                 "derivation": {"kind": "source_prefill", "method": "source-prefill-content",
                                "prefix_ids_sha256": token_case["geometry"][variant]["source"]["prefix_ids_sha256"],
                                "model_artifacts_sha256": runtime.model_artifacts_sha256},
                 "model_artifacts_sha256": runtime.model_artifacts_sha256,
                 "geometry": token_case["geometry"][variant], "semantic_geometry": semantic,
                 "plan_sha256": plan["plan_sha256"], "quality_certified": False},
                campaign, committed_bytes=committed_bytes,
            )
            committed_bytes = record["committed_bytes"]
            current[variant] = record
        current["source_norm"] = cache_tools.norm_block(current["original"]["path"], current["counterfactual"]["path"], "source")
        records[case_id] = current
        _json(source_root / f"{case_id}-evidence.json", current)
        _memory(output, "source", "case_complete", runtime.device, case_id=case_id, completed_cases=len(records))
    result = {
        "schema": "counterfactual-source-captures/v1", "plan_sha256": plan["plan_sha256"],
        "source_process_id": os.getpid(), "source_identity": runtime.identity,
        "source_artifacts_sha256": runtime.model_artifacts_sha256, "cases": records,
        "quality_certified": False, "promotion_allowed": False,
    }
    _json(source_root / "manifest.json", result)
    return {"case_count": len(records), "capture_count": 2 * len(records), "manifest": str((source_root / "manifest.json").resolve()),
            "manifest_sha256": scorer.file_sha256(source_root / "manifest.json"), "quality_certified": False}


def _validate_source_record(record: dict[str, Any], token_case: dict[str, Any], variant: str, plan: dict[str, Any]) -> None:
    metadata = record["metadata"]
    if (metadata["case_id"] != token_case["case_id"] or metadata["variant"] != variant
            or metadata["plan_sha256"] != plan["plan_sha256"]
            or metadata["geometry"] != token_case["geometry"][variant]
            or metadata["model_identity"] != json.loads(Path(plan["tokenization_path"]).read_text())["runtime"]["source_identity"]
            or metadata["domain"] != "source"
            or metadata["geometry_sha256"] != token_case["geometry"][variant]["source"]["geometry_sha256"]):
        raise ValueError("source artifact provenance differs from the frozen case")
    for side in ("source", "target"):
        digest = tokenizer_prepare.canonical_sha256(metadata["semantic_geometry"][side])
        if digest != token_case["geometry"][variant][side]["semantic_coordinates_sha256"]:
            raise ValueError("source artifact semantic geometry differs from frozen tokenization")


def _map_case(
    case_spool: Path, source_case: dict[str, Any], token_case: dict[str, Any],
    runtime: Any, adapter: Any, core: dict[str, Any], plan: dict[str, Any],
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    committed_bytes = 0
    required_spool = sum(2 * _content_bytes(token_case["geometry"][v]["target"]) for v in VARIANTS)
    cache_tools.check_spool_budget(required_spool)
    for variant in VARIANTS:
        source_record = source_case[variant]
        _validate_source_record(source_record, token_case, variant, plan)
        source_bytes = _content_bytes(token_case["geometry"][variant]["source"])
        target_bytes = _content_bytes(token_case["geometry"][variant]["target"])
        # Source copies and FP32 mapper outputs, including one transient output.
        cache_tools.check_resident_budget(2 * source_bytes, 3 * target_bytes)
        semantic = source_record["metadata"]["semantic_geometry"]
        alignment = core["mesh_rendering"].alignment_plan(semantic["source"], semantic["target"], device="cpu")
        for arm in ("mapped", "source_zero"):
            source = cache_tools.load_content(source_record["path"], source_record)
            intervention = None
            if arm == "source_zero":
                zero, intervention = cache_tools.zero_content(source)
                del source
                source = zero
                del zero
            source_device = source.to(runtime.device)
            del source
            with torch.no_grad():
                predicted = core["mesh_adapter"].map_content(adapter, source_device, alignment)
            del source_device
            if list(predicted.shape) != token_case["geometry"][variant]["target"]["content_shape"]:
                raise ValueError("mapped output shape differs from frozen Phi geometry")
            cpu = predicted.detach().to(device="cpu", dtype=torch.float32)
            del predicted
            record = cache_tools.save_content(
                case_spool / f"{variant}-{arm}.pt", cpu,
                {"case_id": token_case["case_id"], "variant": variant, "arm": arm,
                 "domain": "mapped" if arm == "mapped" else "zero",
                 "model_identity": runtime.identity,
                 "geometry_sha256": token_case["geometry"][variant]["target"]["geometry_sha256"],
                 "derivation": {
                     "method": "adapter-map-content" if arm == "mapped" else "zero-source-adapter-map-content",
                     "kind": arm, "source_file_sha256": source_record["file_sha256"],
                     "source_content_sha256": source_record["content_sha256"],
                     "source_geometry_sha256": token_case["geometry"][variant]["source"]["geometry_sha256"],
                     "checkpoint_sha256": plan["bindings"]["checkpoint"]["sha256"],
                     "plan_sha256": plan["plan_sha256"],
                 },
                 "source_file_sha256": source_record["file_sha256"],
                 "source_content_sha256": source_record["content_sha256"],
                 "source_geometry_sha256": token_case["geometry"][variant]["source"]["geometry_sha256"],
                 "target_geometry_sha256": token_case["geometry"][variant]["target"]["geometry_sha256"],
                 "intervention": intervention, "checkpoint_sha256": plan["bindings"]["checkpoint"]["sha256"],
                 "plan_sha256": plan["plan_sha256"], "quality_certified": False},
                committed_bytes=committed_bytes,
            )
            committed_bytes = record["committed_bytes"]
            del cpu
            records[f"{variant}:{arm}"] = record
            runtime.cleanup_callback()
    return records


def _artifact_from_content(record: dict[str, Any], runtime: Any, architectures: Any, artifact_id: str, token_case: dict[str, Any], variant: str, *, zero: bool = False) -> tuple[Any, Any]:
    content = cache_tools.load_content(record["path"], record)
    # CPU content + optional zero + GPU content, cache, CPU artifact, and clone.
    nbytes = content.numel() * content.element_size()
    cache_tools.check_resident_budget(4 * nbytes)
    intervention = None
    if zero:
        zeroed, intervention = cache_tools.zero_content(content)
        del content
        content = zeroed
        del zeroed
    device_content = content.to(runtime.device)
    del content
    with torch.no_grad():
        native_cache = architectures.content_to_cache(device_content, runtime.model)
    del device_content
    pairs = architectures.cache_pairs(native_cache)
    geometry = token_case["geometry"][variant]["target"]
    provenance = {
        "case_id": token_case["case_id"], "variant": variant,
        "kind": "zero_target" if zero else record["metadata"]["arm"],
        "target_identity": runtime.identity,
        "geometry_sha256": geometry["geometry_sha256"],
        "prefix_ids_sha256": geometry["prefix_ids_sha256"],
        "derivation": {**record["metadata"]["derivation"],
                       "method": ("zero-target-content-to-cache" if zero else
                                  "mapped-content-to-cache" if record["metadata"]["arm"] == "mapped" else
                                  "zero-source-mapped-content-to-cache"),
                       "parent_content_sha256": record["content_sha256"],
                       "content_file_sha256": record["file_sha256"],
                       "content_sha256": record["content_sha256"],
                       "target_zero": zero},
    }
    artifact = cache_tools.CacheArtifact.from_pairs(pairs, artifact_id=artifact_id, provenance=provenance)
    del pairs, native_cache
    runtime.cleanup_callback()
    return artifact, intervention


def _subset(protocol: dict[str, Any], selection: dict[str, Any], tokenization: dict[str, Any], case_id: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    local = copy.deepcopy(protocol)
    for name in ("primary", "auxiliary"):
        local["inventory"][name] = [item for item in protocol["inventory"][name] if item["case_id"] == case_id]
    return local, {"cases": [case for case in selection["cases"] if case["id"] == case_id]}, {
        **tokenization, "cases": [case for case in tokenization["cases"] if case["case_id"] == case_id]
    }


def completed_source_result(run_output: Path, plan: dict[str, Any]) -> dict[str, Any]:
    """Require the exited source child and its exact durable result before Phi loads."""
    terminal = json.loads((run_output / "source-DONE.json").read_text())
    exited = json.loads((run_output / "stage-source-result.json").read_text())
    result = json.loads((run_output / "source/result.json").read_text())
    if (
        terminal.get("result_sha256") != hashlib.sha256(
            (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
        ).hexdigest()
        or any(terminal.get(key) != value for key, value in exited.items())
        or exited.get("stage") != "source"
        or exited.get("exit_code") != 0
        or exited.get("plan_sha256") != plan["plan_sha256"]
        or Path(exited["output_path"]).resolve() != (run_output / "source").resolve()
        or result.get("driver", {}).get("plan_sha256") != plan["plan_sha256"]
        or result.get("driver", {}).get("pid") != exited.get("pid")
        or result.get("driver", {}).get("stage") != "source"
    ):
        raise ValueError("source result/exit provenance mismatch")
    pid = exited.get("pid")
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        raise ValueError("invalid source process ID")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return result
    raise ValueError("source process has not exited")


def run_recipient(
    output: Path, plan: dict[str, Any], core: dict[str, Any], protocol: dict[str, Any],
    selection: dict[str, Any], tokenization: dict[str, Any],
) -> dict[str, Any]:
    require_disk(output, plan)
    source_result = completed_source_result(output.parent, plan)
    source_manifest_path = output.parent / "source/sources/manifest.json"
    if (str(source_manifest_path.resolve()) != source_result["manifest"]
            or scorer.file_sha256(source_manifest_path) != source_result["manifest_sha256"]):
        raise ValueError("completed source manifest is missing or changed")
    sources = json.loads(source_manifest_path.read_text())
    if sources["plan_sha256"] != plan["plan_sha256"] or set(sources["cases"]) != {item["id"] for item in selection["cases"]}:
        raise ValueError("source manifest case inventory or plan differs")
    runtime = _new_runtime(plan, core, output, "recipient")
    adapter, saved = core["mesh_campaign"].load_adapter(
        Path(plan["checkpoint_path"]), plan["device"],
        source_identity=tokenization["runtime"]["source_identity"], target_identity=tokenization["runtime"]["target_identity"],
    )
    if saved["schema"] != "mesh-directed-adapter/v2" or saved["step"] != 4608 or saved["quality_certified"] is not False:
        raise ValueError("diagnostic requires the selected failed v2 step4608 adapter")
    adapter.eval().requires_grad_(False)
    token_cases = {item["case_id"]: item for item in tokenization["cases"]}
    spool = output / "temporary-case-spool"
    spool.mkdir(exist_ok=False)
    evidence = output / "case-evidence"
    evidence.mkdir(exist_ok=False)
    raw_path = output / "raw-rows.jsonl"
    if raw_path.exists():
        raise FileExistsError(raw_path)
    all_rows = []
    for case in selection["cases"]:
        require_disk(output, plan)
        case_id = _safe_case(case["id"])
        token_case = token_cases[case_id]
        current_spool = spool / case_id
        current_spool.mkdir(exist_ok=False)
        records = _map_case(current_spool, sources["cases"][case_id], token_case, runtime, adapter, core, plan)
        norms = {
            "source": cache_tools.norm_block(sources["cases"][case_id]["original"]["path"], sources["cases"][case_id]["counterfactual"]["path"], "source"),
            "mapped": cache_tools.norm_block(records["original:mapped"]["path"], records["counterfactual:mapped"]["path"], "mapped"),
            "zero": cache_tools.norm_block(records["original:source_zero"]["path"], records["counterfactual:source_zero"]["path"], "zero"),
        }
        rows = []
        inventory = [item for name in ("primary", "auxiliary") for item in protocol["inventory"][name] if item["case_id"] == case_id]
        for item in inventory:
            arm, variant = item["arm"], item["variant"]
            artifact = prefill = intervention = None
            artifact_id = f"{case_id}:{variant}:{arm}"
            if arm == "split_native":
                target_geometry = token_case["geometry"][variant]["target"]
                cache_tools.check_resident_budget(2 * _content_bytes(target_geometry))
                artifact, prefill = measurements.capture_native(
                    runtime, target_geometry["prefix_ids"], artifact_id=artifact_id,
                    case_id=case_id, variant=variant, geometry_sha256=target_geometry["geometry_sha256"],
                )
            elif arm in ("mapped", "source_zero", "zero_target"):
                source_arm = "source_zero" if arm == "source_zero" else "mapped"
                record = records[f"{variant}:{source_arm}"]
                artifact, intervention = _artifact_from_content(record, runtime, core["mesh_architectures"], artifact_id, token_case, variant, zero=arm == "zero_target")
                if arm == "source_zero":
                    intervention = record["metadata"]["intervention"]
            row = measurements.measure_row(
                runtime, token_case, arm, variant, cache_artifact=artifact,
                native_prefill_trace=prefill,
                perturbation_norms=norms if item["inventory"] == "primary" else None,
                intervention=intervention,
            )
            row["source_capture_manifest_sha256"] = source_result["manifest_sha256"]
            row["plan_sha256"] = plan["plan_sha256"]
            runtime_validate.validate_runtime_row(row, token_case, expected_runtime={
                "model_identity": tokenization["runtime"]["target_identity"],
                "source_identity": tokenization["runtime"]["source_identity"],
                "model_artifacts_sha256": runtime.model_artifacts_sha256,
                "process_artifact_id": runtime.process_artifact_id,
                "process_artifact_sha256": plan["plan_sha256"],
                "runtime_measure_sha256": plan["bindings"]["runtime_measure.py"]["sha256"],
            })
            _append(raw_path, row)
            rows.append(row)
            del artifact, prefill
            runtime.cleanup_callback()
        local_protocol, local_selection, local_tokens = _subset(protocol, selection, tokenization, case_id)
        scorer.validate_rows(local_protocol, local_selection, local_tokens, rows)
        _json(evidence / f"{case_id}.json", {"content_artifacts": records, "norms": norms, "physical_rows": len(rows), "metadata_validated": True, "quality_certified": False})
        all_rows.extend(rows)
        # Only the explicitly temporary case spool is removed after raw evidence
        # is durable and its contract is validated. A failed case is retained.
        shutil.rmtree(current_spool)
        _memory(output, "recipient", "case_complete", runtime.device, case_id=case_id, completed_rows=len(all_rows))
    report = scorer.score_rows(protocol, selection, tokenization, all_rows)
    _json(output / "score.json", report)
    return {"physical_rows": len(all_rows), "score": str(output / "score.json"),
            "score_sha256": scorer.file_sha256(output / "score.json"),
            "raw_rows_sha256": scorer.file_sha256(raw_path),
            "quality_certified": False, "promotion_allowed": False}


def run_stage(
    stage: str, output: Path, plan: dict[str, Any], core: dict[str, Any],
    bundle: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> dict[str, Any]:
    """The supervisor verifies readiness, exclusivity and stage ordering first."""
    if stage not in {"source", "recipient"}:
        raise ValueError("unknown diagnostic stage")
    # These flags are set before importing the frozen campaign/transformers.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    protocol, selection, tokenization = bundle
    if stage == "source":
        return run_source(output, plan, core, selection, tokenization)
    return run_recipient(output, plan, core, protocol, selection, tokenization)
