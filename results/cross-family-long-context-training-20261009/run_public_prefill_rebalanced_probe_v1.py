#!/usr/bin/env python3
"""Public native-prefill probe with embedding-aware receiver placement.

This is a capacity diagnostic only.  It uses the verified v3 public inventory,
geometry and unchanged model operations with a new receiver placement, and never loads a parent checkpoint or training
cases.  It intentionally preserves the one-shot native capture operation; it
does not introduce chunked prefill or a new numerical method.
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path
from typing import Any, Mapping

import torch

import run_public_capacity_v3 as capacity
import gpu_parity_smoke as smoke
import prepare_campaign as preparation
import prepare_cases as cases_helper
import run_training as training
import long_context_runtime_v5 as implementation

SCHEMA = "long-context-public-prefill-rebalanced-probe/v1"
BUDGETS = (65536, 49152)
CHUNK_TOKENS = 1024
CAPACITY_ONLY = {
    "capacity_only": True,
    "full_training_capacity_proven": False,
    "scientific_quality_result": False,
    "training_result": False,
    "parent_checkpoint_loaded": False,
    "experiment_split_read": False,
    "exact_v3_capture_operation": True,
    "receiver_placement_rebalanced": True,
    "qwen_mlp_chunking": False,
    "bf16_reduced_precision_reduction": True,
    "new_chunked_prefill_method": False,
}


def write(path: Path, value: Mapping[str, Any]) -> None:
    smoke.write_new(path, dict(value))


def _peaks() -> dict[str, Any]:
    rows = []
    for index in range(torch.cuda.device_count()):
        rows.append({"device": index, "name": torch.cuda.get_device_name(index),
                     "allocated": torch.cuda.memory_allocated(index),
                     "reserved": torch.cuda.memory_reserved(index),
                     "max_allocated": torch.cuda.max_memory_allocated(index),
                     "max_reserved": torch.cuda.max_memory_reserved(index),
                     "free": torch.cuda.mem_get_info(index)[0]})
    return {"devices": rows}


@torch.no_grad()
def _capture_record(runtime: Any, source_tokenizer: Any, target_tokenizer: Any,
                    case: Mapping[str, Any], budget: int) -> dict[str, Any]:
    started = time.time()
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)
        torch.cuda.reset_peak_memory_stats(index)
    result = capacity.capture_case(runtime, source_tokenizer, target_tokenizer, case,
                                   token_chunk_size=CHUNK_TOKENS)
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)
    elapsed = time.time() - started
    expected = int(case["target_prefix_tokens"])
    records: dict[str, Any] = {"context_name": case["context_name"], "budget": budget,
        "source_shape": list(result["source"].shape), "target_shape": list(result["target"].shape),
        "source_dtype": str(result["source"].dtype), "target_dtype": str(result["target"].dtype),
        "source_device": str(result["source"].device), "target_device": str(result["target"].device),
        "source_tokens": int(case["source_tokens"]), "target_tokens": expected,
        "elapsed_seconds": elapsed, "source_bytes": result["source"].numel() * result["source"].element_size(),
        "target_bytes": result["target"].numel() * result["target"].element_size(),
        "cuda_peak": capacity.peaks(),
        "source_requires_grad": result["source"].requires_grad,
        "target_requires_grad": result["target"].requires_grad,
        "source_finite": bool(torch.isfinite(result["source"]).all()),
        "target_finite": bool(torch.isfinite(result["target"]).all())}
    if records["source_requires_grad"] or records["target_requires_grad"]:
        raise ValueError("native capture unexpectedly retained an autograd graph")
    if result["source"].shape[1] != expected or result["target"].shape[1] != expected:
        raise ValueError("capture token geometry differs from frozen target geometry")
    if records["source_dtype"] != "torch.bfloat16" or records["target_dtype"] != "torch.bfloat16":
        raise ValueError("capture output is not CPU BF16")
    if records["source_device"] != "cpu" or records["target_device"] != "cpu":
        raise ValueError("capture output is not CPU resident")
    if not records["source_finite"] or not records["target_finite"]:
        raise ValueError("capture output contains nonfinite values")
    del result
    gc.collect()
    return records


def run(*, output: Path, public_manifest: Path, source_model: Path, target_model: Path,
        canonical_qualification_done: Path, canonical_qualification_done_sha256: str) -> dict[str, Any]:
    if torch.cuda.is_initialized() or training.sha(Path("/etc/machine-id")) != smoke.MACHINE_SHA256:
        raise ValueError("probe requires original-host pre-CUDA admission")
    if os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != "expandable_segments:True":
        raise ValueError("set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before CUDA")
    leases = smoke.verify_leases(os.environ)
    output = smoke.validate_output(output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1,2,3,4,5,6,7"):
        raise ValueError("physical CUDA numbering must remain 0..7")
    capacity_sources = capacity.source_index()
    sources = dict(capacity_sources)
    for path in (Path(__file__).resolve(), Path(implementation.__file__).resolve()):
        sources[path.name] = {"path": str(path), "sha256": training.sha(path)}
    if any(not Path(item["path"]).is_relative_to(smoke.ROOT) for item in sources.values()):
        raise ValueError("probe helpers must originate in the campaign root")
    versions = training.verify_runtime_versions()
    numerical = training.configure_numerical_policy()
    if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is not True:
        raise ValueError("native v3 BF16 reduction policy changed")
    numerical["bf16_reduced_precision_reduction"] = True
    qualification = capacity.verify_canonical_qualification(
        canonical_qualification_done, canonical_qualification_done_sha256, capacity_sources
    )
    if training.sha(public_manifest) != training.PUBLIC_MANIFEST_SHA256:
        raise ValueError("pinned public manifest differs")
    output.mkdir()
    write(output / "RESERVED.json", {"schema_version": SCHEMA, "status": "reserved", "started": time.time(),
        "source_sha256": sources, "public_manifest_sha256": training.sha(public_manifest),
        "public_model_paths": {"source": str(source_model), "target": str(target_model)},
        "canonical_qualification": qualification, "budgets": list(BUDGETS),
        "token_chunk_size": CHUNK_TOKENS, "allocator_config": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
        "cleanup_policy": "gc.collect and empty_cache before each budget; captures released after each context",
        "machine_sha256": smoke.MACHINE_SHA256, "runtime_versions": versions,
        "numerical_policy": numerical, "leases": leases, **CAPACITY_ONLY})
    reservation_sha = training.sha(output / "RESERVED.json")
    phase: dict[str, Any] = {"stage": "public_model_rehash", "budget": None, "context": None}
    records = []
    try:
        config, inventory = capacity.verify_public_inputs(public_manifest, source_model, target_model)
        stamps = capacity.file_stamps(inventory)
        write(output / "PUBLIC-INVENTORY.json", {"inventory": inventory, "fresh_content_rehash": True})
        source_tokenizer, target_tokenizer = preparation.load_tokenizers(source_model, target_model, capacity.EOS_IDS)
        base = capacity.scripted_base(target_tokenizer)
        all_cases = {budget: cases_helper.extend_training_base(base, budget, 0, source_tokenizer, target_tokenizer)
                     for budget in BUDGETS}
        geometry = {str(budget): capacity.safe_geometry(contexts, budget) for budget, contexts in all_cases.items()}
        write(output / "GEOMETRY.json", {"geometry": geometry, "frozen_before_cuda": not torch.cuda.is_initialized()})
        if torch.cuda.is_initialized():
            raise ValueError("public admission/data construction initialized CUDA")
        if torch.cuda.device_count() != 8 or any("A100" not in torch.cuda.get_device_name(i) for i in range(8)):
            raise ValueError("eight admitted A100 GPUs are required")
        phase["stage"] = "model_load"
        capacity.event("rebalanced_probe_model_load_started")
        runtime = implementation.LongContextRuntime.from_pretrained(str(source_model), str(target_model),
                                                                      rank=64, local_files_only=True)
        binding = implementation.verify_rebalanced_runtime(runtime, config)
        source_layers = int(runtime.source.config.num_hidden_layers)
        target_layers = int(runtime.target.config.num_hidden_layers)
        source_width = 2 * int(runtime.source.config.num_key_value_heads) * implementation.predecessor._head_dim(runtime.source.config)
        target_width = 2 * int(runtime.target.config.num_key_value_heads) * implementation.predecessor._head_dim(runtime.target.config)
        for budget in BUDGETS:
            gc.collect()
            torch.cuda.empty_cache()
            for index, case in enumerate(all_cases[budget]):
                phase.update(stage="capture_context", budget=budget, context=index)
                capacity.event("rebalanced_probe_capture_started", budget=budget, context=index)
                record = _capture_record(runtime, source_tokenizer, target_tokenizer, case, budget)
                if record["source_shape"] != [source_layers, record["target_tokens"], source_width]:
                    raise ValueError("source capture layer/width geometry differs")
                if record["target_shape"] != [target_layers, record["target_tokens"], target_width]:
                    raise ValueError("target capture layer/width geometry differs")
                if implementation.verify_rebalanced_runtime(runtime, config) != binding:
                    raise ValueError("frozen model runtime binding changed")
                if capacity.file_stamps(inventory) != stamps or smoke.verify_leases(os.environ) != leases:
                    raise ValueError("public model files or GPU leases changed")
                record_path = output / f"capture-{budget:05d}-{index}.json"
                write(record_path, {**record, "reservation_sha256": reservation_sha, **CAPACITY_ONLY})
                records.append({**record, "record_sha256": training.sha(record_path)})
                capacity.event("rebalanced_probe_capture_completed", budget=budget, context=index)
        if any(training.sha(Path(item["path"])) != item["sha256"] for item in sources.values()):
            raise ValueError("source bytes changed during probe")
        _config_after, inventory_after = capacity.verify_public_inputs(public_manifest, source_model, target_model)
        if _config_after != config or inventory_after != inventory:
            raise ValueError("public model content changed during native probe")
        if implementation.verify_rebalanced_runtime(runtime, config) != binding:
            raise ValueError("receiver placement changed at probe completion")
        done = {"schema_version": SCHEMA, "status": "complete", "native_capture_passed": True,
                "records": records, "budgets": list(BUDGETS), "source_sha256": sources,
                "reservation_sha256": reservation_sha,
                "public_inventory_sha256": training.sha(output / "PUBLIC-INVENTORY.json"),
                "geometry_sha256": training.sha(output / "GEOMETRY.json"),
                "canonical_qualification": qualification, "runtime_binding": binding,
                "receiver_layer_counts": [10,12,12,12,12,11,11],
                "public_model_content_rehashed_after_run": True,
                "capture_bytes_and_peak_policy": "full CPU BF16 source/target tensors; peaks per capture",
                "finished": time.time(), **CAPACITY_ONLY}
        write(output / "DONE.json", done)
        return done
    except BaseException as exc:
        failure = {"schema_version": SCHEMA, "status": "failed", "phase": phase,
                   "source_sha256": sources, "finished": time.time(), "records": records,
                   "reservation_sha256": reservation_sha,
                   "error": {"type": type(exc).__name__, "message": str(exc)},
                   "cuda_peaks": _peaks() if torch.cuda.is_initialized() else None, **CAPACITY_ONLY}
        write(output / "FAILED.json", failure)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "public_manifest", "source_model", "target_model", "canonical_qualification_done"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--canonical-qualification-done-sha256", required=True)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
