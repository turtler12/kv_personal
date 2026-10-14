#!/usr/bin/env python3
"""Public native-capture probe for fixed-block Qwen MLP execution; no training admission."""
from __future__ import annotations

import argparse
import gc
import hashlib
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True
import torch  # noqa: E402
from torch import Tensor  # noqa: E402
import long_context_runtime_v4 as implementation  # noqa: E402
import qwen_mlp_chunk_v1 as mlp  # noqa: E402
import qualify_qwen_mlp_chunk_v1 as numerical  # noqa: E402
import verify_qwen_mlp_qualification_v1 as verifier  # noqa: E402
import run_public_capacity_v3 as capacity  # noqa: E402

HERE = Path(__file__).resolve().parent
SCHEMA = "long-context-public-mlp-native-probe/v1"
MLP_QUALIFICATION_DONE_SHA256: str | None = None
VERIFIER_SHA256: str | None = "ae1debd3163ca346e07d245f11667b7d3b3a27392e91f1110acab39677881974"
RUNTIME_SHA256 = "86b5a18058662d5f052cf29b63e8e09e68fd7619785e07068efacf8c75582fcd"
HELPER_SHA256 = "ce90353213b4c27ea1a155a80bd76a7d5893e0639e822718dffcd2e73686c3d8"
QUALIFIER_SHA256 = "a2b6567777f3f2ba1fc37ab6d9f890478ed7a7d816e722a1b027088a25526fda"
POLICY = {
    "capture_budget": 65536, "capture_contexts": [0, 1, 2, 3],
    "parity_budgets": [8192, 16384, 32768], "parity_context": 0,
    "variant_order": ["native_unchunked", "mlp_chunked"], "chunk_tokens": 1024,
    "allocator": "expandable_segments:True", "prefill_chunking": False,
    "cleanup": "gc.collect and empty_cache before the 64K budget and each parity variant only",
    "content": "full unrotated target key/value content, CPU BF16, inherited runtime capture formula",
    "comparison_scope": "all-content elementwise and global relative L2; per-layer/tile relative L2 is descriptive",
    "tolerances": {name: dict(numerical.POLICY["tolerances"][name]) for name in ("cache", "logits")},
    "no_grad_only": True, "public_inventory_content_rehashed_before_and_after": True,
}
FLAGS = {"native_capture_probe_only": True, "numerical_probe_only": True,
         "full_training_capacity_proven": False, "training_admissible": False,
         "full_training_objective_qualified": False, "optimizer_qualified": False,
         "scientific_quality_result": False, "serving_speed_claim": False,
         "parent_checkpoint_loaded": False, "experiment_split_read": False,
         "tensor_values_exported": False, "source_or_prompt_exported": False}
LIMITATIONS = [
    "64K four-context native capture and 8K/16K/32K context0 native-target parity only; no backward or resident AdamW.",
    "Both target variants use the same allocator, frozen model weights/configuration/placement, and one full native prefill.",
    "The baseline retains one CPU target-content tensor; the second variant compares layer/token tiles without a second full CPU tensor.",
    "Qwen MLP wrappers are reversibly removed/reinstalled; attention, masks, RoPE and cache operations remain unchanged.",
    "No scientific data, parent mapper checkpoint, recall assessment or serving-speed measurement is performed.",
]
training, smoke = capacity.training, capacity.smoke
sha, hash_json = training.sha, capacity.digest


def is_sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def source_index() -> dict[str, dict[str, str]]:
    if not is_sha(VERIFIER_SHA256) or not is_sha(MLP_QUALIFICATION_DONE_SHA256):
        raise ValueError("shared verifier or actual MLP qualification pin is unresolved")
    result = capacity.source_index()
    for module, name, expected in (
        (implementation, "long_context_runtime_v4.py", RUNTIME_SHA256),
        (mlp, "qwen_mlp_chunk_v1.py", HELPER_SHA256),
        (numerical, "qualify_qwen_mlp_chunk_v1.py", QUALIFIER_SHA256),
        (verifier, "verify_qwen_mlp_qualification_v1.py", VERIFIER_SHA256),
    ):
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str):
            raise ValueError("probe helper has no concrete source origin")
        path = Path(filename).resolve()
        if path != HERE / name or sha(path) != expected:
            raise ValueError("probe helper source origin or bytes differ")
        result[name] = {"path": str(path), "sha256": sha(path)}
    path = Path(__file__).resolve()
    result[path.name] = {"path": str(path), "sha256": sha(path)}
    return result


def qualification(done: Path, expected: str) -> dict[str, Any]:
    if not is_sha(MLP_QUALIFICATION_DONE_SHA256) or expected != MLP_QUALIFICATION_DONE_SHA256:
        raise ValueError("actual MLP qualification DONE pin is unresolved or differs")
    return verifier.verify_mlp_qualification(done, expected, frozen_done_sha256=MLP_QUALIFICATION_DONE_SHA256)


def portable_mlp_policy(value: Mapping[str, Any]) -> dict[str, Any]:
    """Storage-address digests are meaningful only for stability within one process."""
    return {key: item for key, item in value.items() if key != "parameter_metadata_sha256"}


def check_runtime(runtime: Any, config: Mapping[str, Any], mlp_binding: Mapping[str, Any]) -> dict[str, Any]:
    binding = capacity.verify_loaded_runtime(runtime, config)
    if mlp.verify_qwen_mlp_chunking(runtime.target) != mlp_binding:
        raise ValueError("in-process MLP parameters, placement or wrapper changed")
    if mlp_binding.get("modules") != 80 or mlp_binding.get("hooked_modules") != 80:
        raise ValueError("all 80 hooked receiver MLPs must use the fixed wrapper")
    return {"runtime_v3": binding, "portable_mlp_policy": portable_mlp_policy(mlp_binding),
            "in_process_mlp_parameter_metadata_sha256": mlp_binding["parameter_metadata_sha256"]}


def cleanup() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def start_peaks() -> None:
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)
        torch.cuda.reset_peak_memory_stats(index)


def counters(target: Any, tokens: int) -> dict[str, int]:
    value = mlp.qwen_mlp_chunk_counters(target)
    numerical.validate_chunk_counters(value, length=tokens, layers=80, grad=False)
    return value


def capture_metadata(value: Tensor, expected: tuple[int, int, int]) -> dict[str, Any]:
    if (tuple(value.shape) != expected or value.dtype != torch.bfloat16 or value.device.type != "cpu"
            or value.requires_grad):
        raise ValueError("native capture shape/dtype/device/gradient differs")
    # Bound the finite check to one 1024-token tile, avoiding a full boolean tensor.
    if any(not bool(torch.isfinite(value[layer, start:start + 1024]).all())
           for layer in range(expected[0]) for start in range(0, expected[1], 1024)):
        raise ValueError("native capture contains nonfinite content")
    return {"shape": list(value.shape), "dtype": str(value.dtype), "device": str(value.device),
            "bytes": value.numel() * value.element_size(), "finite": True, "requires_grad": False}


@torch.no_grad()
def capture_context(runtime: Any, source_tokenizer: Any, target_tokenizer: Any,
                    case: Mapping[str, Any]) -> dict[str, Any]:
    mlp.reset_qwen_mlp_chunk_counters(runtime.target)
    start_peaks()
    started = time.time()
    # This frozen function calls the very same capture helpers re-exported by v4;
    # only runtime.target has its explicitly installed per-instance MLP wrapper.
    captured = capacity.capture_case(runtime, source_tokenizer, target_tokenizer, case, token_chunk_size=1024)
    tokens = int(case["target_prefix_tokens"])
    source_width = 2 * int(runtime.source.config.num_key_value_heads) * implementation.predecessor._head_dim(runtime.source.config)
    target_width = 2 * int(runtime.target.config.num_key_value_heads) * implementation.predecessor._head_dim(runtime.target.config)
    record = {"context": case["context_name"], "budget": 65536,
              "source_tokens": int(case["source_tokens"]), "target_tokens": tokens,
              "source_capture": capture_metadata(captured["source"], (32, tokens, source_width)),
              "target_capture": capture_metadata(captured["target"], (80, tokens, target_width)),
              "mlp_counters": counters(runtime.target, tokens), "cuda_peak": capacity.peaks(),
              "elapsed_seconds": time.time() - started}
    del captured
    gc.collect()
    return record


def target_ids(case: Mapping[str, Any], tokenizer: Any, target: Any) -> Tensor:
    ids = tokenizer.encode(case["prefix"], add_special_tokens=False)
    if len(ids) != case["target_prefix_tokens"]:
        raise ValueError("target prefix token count differs from pre-CUDA geometry")
    return torch.tensor([ids], dtype=torch.long, device=training._model_input_device(target))


def expected_content_shape(target: Any, tokens: int) -> tuple[int, int, int]:
    config = target.config
    return (int(config.num_hidden_layers), tokens,
            2 * int(config.num_key_value_heads) * implementation.predecessor._head_dim(config))


def prefill(target: Any, ids: Tensor) -> Any:
    if any(parameter.requires_grad for parameter in target.parameters()) or target.training:
        raise ValueError("target must remain frozen/eval")
    result = target(input_ids=ids, use_cache=True, logits_to_keep=1)
    if (result.logits.ndim != 3 or tuple(result.logits.shape[:2]) != (1, 1)
            or not bool(torch.isfinite(result.logits).all())):
        raise ValueError("native prefill must expose exactly one finite last-prefix logit")
    return result


def aggregate(metrics: Sequence[Mapping[str, Any]], *, kind: str) -> dict[str, Any]:
    if not metrics or any(type(item.get("elements")) is not int or item["elements"] <= 0 for item in metrics):
        raise ValueError("empty or invalid comparison product")
    tolerance = POLICY["tolerances"][kind]
    finite = all(item["finite"] is True for item in metrics)
    common = {"elements": sum(item["elements"] for item in metrics), "finite": finite,
              "tolerance": tolerance, "exact_equal": all(item["exact_equal"] is True for item in metrics)}
    if not finite:
        return {**common, "passed": False, "elementwise_passed": False, "relative_l2_passed": False}
    error_norm = math.sqrt(sum(item["error_l2_norm"] ** 2 for item in metrics))
    reference_norm = math.sqrt(sum(item["reference_l2_norm"] ** 2 for item in metrics))
    relative = error_norm / max(reference_norm, 1e-30)
    mismatches = sum(item["mismatched_elements"] for item in metrics)
    return {**common, "error_l2_norm": error_norm, "reference_l2_norm": reference_norm,
            "relative_l2_error": relative, "mismatched_elements": mismatches,
            "max_abs_error": max(item["max_abs_error"] for item in metrics),
            "elementwise_passed": mismatches == 0, "relative_l2_passed": relative <= tolerance["relative_l2"],
            "passed": mismatches == 0 and relative <= tolerance["relative_l2"]}


@torch.no_grad()
def compare_cache(cache: Any, target: Any, reference: Tensor) -> dict[str, Any]:
    """Compare every inherited CPU-BF16 content value without a second full CPU cache."""
    if reference.ndim != 3 or reference.device.type != "cpu" or reference.dtype != torch.bfloat16:
        raise ValueError("reference must be a full CPU BF16 target-content capture")
    layers = list(implementation.predecessor.pairs(cache))
    expected = expected_content_shape(target, reference.shape[1])
    if tuple(reference.shape) != expected or len(layers) != expected[0]:
        raise ValueError("target comparison layer/token/width geometry differs")
    layer_reports = []
    for layer, (key, value) in enumerate(layers):
        if key.ndim != 4 or value.shape != key.shape or key.shape[0] != 1 or key.shape[-2] != expected[1]:
            raise ValueError("target native cache shape differs")
        tiles = []
        for start in range(0, expected[1], 1024):
            stop = min(start + 1024, expected[1])
            actual = implementation.predecessor._unrotated_content_chunk(target, key, value, start, stop).to("cpu", torch.bfloat16)
            comparison = numerical.comparison(actual, reference[layer, start:stop], "cache")
            tiles.append({"start": start, "stop": stop, **comparison})
            del actual
        layer_reports.append({"layer": layer, "tiles": tiles, "summary": aggregate(tiles, kind="cache")})
    return {"shape": list(reference.shape), "layers": layer_reports,
            "summary": aggregate([item["summary"] for item in layer_reports], kind="cache"),
            "all_elements_checked": sum(item["summary"]["elements"] for item in layer_reports) == reference.numel(),
            "second_full_cpu_capture_created": False}


@torch.no_grad()
def parity_budget(runtime: Any, tokenizer: Any, case: Mapping[str, Any], budget: int,
                  mlp_binding: Mapping[str, Any], progress: dict[str, Any]) -> dict[str, Any]:
    target = runtime.target
    ids = target_ids(case, tokenizer, target)
    tokens = int(case["target_prefix_tokens"])
    original_parameter_metadata = hash_json(capacity.tensor_metadata(target))
    removed = mlp.remove_qwen_mlp_chunking(target)
    if removed["parameter_metadata_sha256"] != mlp_binding["parameter_metadata_sha256"]:
        raise ValueError("wrapper removal changed MLP parameter identity")
    progress.update(stage="target_parity", budget=budget, variant="native_unchunked")
    cleanup()
    start_peaks()
    output = prefill(target, ids)
    reference_logits = output.logits.detach().cpu().clone()
    reference = implementation.capture_cache_content_cpu(output.past_key_values, target, token_chunk_size=1024)
    reference_metadata = capture_metadata(reference, expected_content_shape(target, tokens))
    del output
    native_peaks = capacity.peaks()
    progress.update(variant="mlp_chunked", native_capture_complete=True)
    installed = mlp.install_qwen_mlp_chunking(target, chunk_tokens=1024)
    if installed != dict(mlp_binding):
        raise ValueError("reinstallation changed in-process MLP policy/parameter identity")
    mlp.reset_qwen_mlp_chunk_counters(target)
    cleanup()
    start_peaks()
    output = prefill(target, ids)
    logit_check = numerical.comparison(output.logits.detach().cpu(), reference_logits, "logits")
    content_check = compare_cache(output.past_key_values, target, reference)
    changed_peaks = capacity.peaks()
    count = counters(target, tokens)
    del output, reference, reference_logits, ids
    gc.collect()
    if (hash_json(capacity.tensor_metadata(target)) != original_parameter_metadata
            or mlp.verify_qwen_mlp_chunking(target) != dict(mlp_binding)):
        raise ValueError("target parameters/configuration placement or MLP wrapper changed")
    passed = logit_check["passed"] and content_check["summary"]["passed"] and content_check["all_elements_checked"]
    return {"budget": budget, "context": 0, "tokens": tokens, "reference_capture": reference_metadata,
            "logits": logit_check, "target_content": content_check, "mlp_counters": count,
            "frozen_parameter_metadata_unchanged": True, "mlp_reinstalled_identically": True,
            "portable_mlp_policy": portable_mlp_policy(installed),
            "cuda_peak": {"native_unchunked": native_peaks, "mlp_chunked": changed_peaks},
            "comparisons_passed": bool(passed)}


def run(*, output: Path, public_manifest: Path, source_model: Path, target_model: Path,
        canonical_qualification_done: Path, canonical_qualification_done_sha256: str,
        mlp_qualification_done: Path, mlp_qualification_done_sha256: str) -> dict[str, Any]:
    if torch.cuda.is_initialized() or sha(Path("/etc/machine-id")) != smoke.MACHINE_SHA256:
        raise ValueError("public probe requires original-host pre-CUDA admission")
    if (os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != POLICY["allocator"]
            or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5,6,7"
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or any(os.environ.get(key) != "1" for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"))):
        raise ValueError("probe allocator/GPU/offline environment differs")
    leases = smoke.verify_leases(os.environ)
    output = smoke.validate_output(output)
    sources = source_index()
    if any(not Path(item["path"]).is_relative_to(smoke.ROOT) for item in sources.values()):
        raise ValueError("probe sources must originate under the original campaign root")
    versions = training.verify_runtime_versions()
    numerical_policy = training.configure_numerical_policy()
    canonical = capacity.verify_canonical_qualification(canonical_qualification_done, canonical_qualification_done_sha256, capacity.source_index())
    mlp_proof = qualification(mlp_qualification_done, mlp_qualification_done_sha256)
    if sha(public_manifest) != training.PUBLIC_MANIFEST_SHA256:
        raise ValueError("pinned public manifest differs")
    output.mkdir()
    reservation = {"schema_version": SCHEMA, "status": "reserved", "started": time.time(),
        "sources": sources, "runtime_versions": versions, "numerical_policy": numerical_policy,
        "leases": leases, "machine_sha256": smoke.MACHINE_SHA256, "policy": POLICY, "policy_sha256": hash_json(POLICY),
        "public_manifest_sha256": sha(public_manifest), "canonical_qualification": canonical,
        "mlp_qualification": mlp_proof, "limitations": LIMITATIONS, **FLAGS}
    smoke.write_new(output / "RESERVED.json", reservation)
    progress: dict[str, Any] = {"stage": "public_inventory", "completed_records": {}}
    hashes: dict[str, str] = {}
    try:
        config, inventory = capacity.verify_public_inputs(public_manifest, source_model, target_model)
        stamps = capacity.file_stamps(inventory)
        smoke.write_new(output / "PUBLIC-INVENTORY.json", {"inventory": inventory, "fresh_content_rehash": True})
        source_tokenizer, target_tokenizer = capacity.preparation.load_tokenizers(source_model, target_model, capacity.EOS_IDS)
        base = capacity.scripted_base(target_tokenizer)
        cases = {budget: capacity.cases_helper.extend_training_base(base, budget, 0, source_tokenizer, target_tokenizer)
                 for budget in (65536, 8192, 16384, 32768)}
        geometry = {str(budget): capacity.safe_geometry(value, budget) for budget, value in cases.items()}
        smoke.write_new(output / "GEOMETRY.json", {"geometry": geometry, "frozen_before_cuda": not torch.cuda.is_initialized()})
        if torch.cuda.is_initialized():
            raise ValueError("public input preparation initialized CUDA")
        if torch.cuda.device_count() != 8 or any("A100" not in torch.cuda.get_device_name(index) for index in range(8)):
            raise ValueError("all eight leased A100 GPUs are required")
        progress["stage"] = "model_load"
        runtime = implementation.LongContextRuntime.from_pretrained(str(source_model), str(target_model), rank=64, local_files_only=True)
        mlp_binding = mlp.verify_qwen_mlp_chunking(runtime.target)
        binding = check_runtime(runtime, config, mlp_binding)
        frozen_models = {name: hash_json(capacity.tensor_metadata(getattr(runtime, name))) for name in ("source", "target")}
        def recheck() -> None:
            if (check_runtime(runtime, config, mlp_binding) != binding
                    or any(hash_json(capacity.tensor_metadata(getattr(runtime, name))) != expected for name, expected in frozen_models.items())
                    or capacity.file_stamps(inventory) != stamps or smoke.verify_leases(os.environ) != leases):
                raise ValueError("in-process public model/runtime/file/lease binding changed")
        cleanup()
        for index in POLICY["capture_contexts"]:
            progress.update(stage="capture_64k", context=index)
            record = capture_context(runtime, source_tokenizer, target_tokenizer, cases[65536][index])
            recheck()
            name = f"capture-65536-{index}.json"
            smoke.write_new(output / name, {"schema_version": SCHEMA, "record": record, **FLAGS})
            hashes[name] = sha(output / name)
            progress["completed_records"] = dict(hashes)
        comparisons = []
        for budget in POLICY["parity_budgets"]:
            record = parity_budget(runtime, target_tokenizer, cases[budget][0], budget, mlp_binding, progress)
            recheck()
            name = f"parity-{budget:05d}.json"
            smoke.write_new(output / name, {"schema_version": SCHEMA, "record": record, **FLAGS})
            hashes[name] = sha(output / name)
            comparisons.append(record["comparisons_passed"])
            progress["completed_records"] = dict(hashes)
        progress["stage"] = "postrun_content_rehash"
        if capacity.verify_public_inputs(public_manifest, source_model, target_model) != (config, inventory):
            raise ValueError("public model content rehash changed")
        recheck()
        if (source_index() != sources or qualification(mlp_qualification_done, mlp_qualification_done_sha256) != mlp_proof
                or capacity.verify_canonical_qualification(canonical_qualification_done, canonical_qualification_done_sha256, capacity.source_index()) != canonical):
            raise ValueError("source or qualification evidence changed")
        passed = len(comparisons) == 3 and all(value is True for value in comparisons)
        result = {**reservation, "status": "probe_passed" if passed else "numerical_comparison_failed",
            "captures_completed": 4, "parity_budgets_completed": POLICY["parity_budgets"],
            "comparisons_passed": passed, "records_sha256": hashes, "runtime_binding": binding,
            "postrun_public_content_rehashed": True, "public_inventory_sha256": sha(output / "PUBLIC-INVENTORY.json"),
            "geometry_sha256": sha(output / "GEOMETRY.json"), "reservation_sha256": sha(output / "RESERVED.json"),
            "finished": time.time()}
        smoke.write_new(output / "RESULT.json", result)
        if not passed:
            raise AssertionError("one or more frozen native target comparisons failed")
        done = {"schema_version": SCHEMA, "status": "native_probe_complete", "native_capture_passed": True,
            "comparisons_passed": True, "result_sha256": sha(output / "RESULT.json"),
            "reservation_sha256": sha(output / "RESERVED.json"), "records_sha256": hashes,
            "finished": time.time(), **FLAGS}
        smoke.write_new(output / "DONE.json", done)
        return done
    except BaseException as error:
        smoke.write_new(output / "PARTIAL.json", {"schema_version": SCHEMA, "progress": progress, **FLAGS})
        smoke.write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed",
            "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "reservation_sha256": sha(output / "RESERVED.json"), "records_sha256": hashes,
            "partial_sha256": sha(output / "PARTIAL.json"),
            "result_sha256": sha(output / "RESULT.json") if (output / "RESULT.json").is_file() else None,
            "finished": time.time(), **FLAGS})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output", "public_manifest", "source_model", "target_model", "canonical_qualification_done", "mlp_qualification_done"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    for name in ("canonical_qualification_done_sha256", "mlp_qualification_done_sha256"):
        parser.add_argument("--" + name.replace("_", "-"), required=True)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
