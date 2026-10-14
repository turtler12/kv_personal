#!/usr/bin/env python3
"""Public random-tensor SDPA recomputation diagnostic; no training admission.

Checkpoint only the exact Transformers SDPA function, after two cache updates.
The fixed matrix is declared before any outcome. No model, checkpoint, tokenizer,
prepared case, or private artifact is loaded.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

sys.dont_write_bytecode = True
import gpu_parity_smoke as admission  # noqa: E402
import run_training as training  # noqa: E402
import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402
from torch.autograd.graph import saved_tensors_hooks  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
import transformers  # noqa: E402
from transformers import cache_utils  # noqa: E402
from transformers.integrations import sdpa_attention  # noqa: E402

HERE = Path(__file__).resolve().parent
SCHEMA = "long-context-sdpa-checkpoint-diagnostic/v1"
SEED = 2026101011
POLICY = {
    "prefix_tokens": [8192, 16384], "precisions": ["fp32", "bf16"], "query_requires_grad": [False, True],
    "batch": 1, "query_tokens": 32, "query_heads": 64, "kv_heads": 8, "head_dim": 128,
    "seed": SEED, "compute_gpu": 0, "configuration_count": 8,
    "variant_order": ["original", "checkpointed"], "dropout": 0.0,
    "checkpoint": {"use_reentrant": False, "preserve_rng_state": True, "determinism_check": "default"},
    "boundary": "exact Transformers sdpa_attention_forward; cache.update excluded; repeat_kv included",
    "gradient_probe": "same seeded random output cotangent; gradients to compact Q/K/V leaves",
    "tolerances": {"output": dict(admission.TOLERANCES["cache"]), "gradient": dict(admission.TOLERANCES["gradient"])},
    "memory_reduction_required_for_completion": False,
}
FLAGS = {"diagnostic_only": True, "training_admissible": False, "capacity_verified": False,
    "mapper_optimizer_qualified": False, "scientific_quality_result": False,
    "model_parameters_loaded": False, "private_inputs_read": False, "tensor_values_exported": False,
    "production_sources_modified": False}
LIMITATIONS = [
    "One attention call, random tensors, and one vector-Jacobian product per variant; no full mapper/AdamW or 72B capacity qualification.",
    "Only GPU0 computes; all eight inherited leases are required. No active capacity run may be altered or overlapped.",
    "Absolute and baseline-adjusted allocated peaks are measured; reserved bytes and single-call peaks do not establish whole-model savings.",
    "Saved-tensor hooks observe retained outer saves. Checkpoint's nested internal hooks suppress discarded/recomputed internal saves from this recorder.",
    "Metadata retains no tensor references; pack hooks return same-storage detached tensors only to autograd itself.",
    "Same kernels/default SDPA dispatch, mask, scaling and dropout for both variants; no forced backend or quality claim.",
]
HELPER_SHA256 = {
    "gpu_parity_smoke.py": "a4ba35a735af48ed78bc6443ee23f07a3e7461474dd8428ddb1da6311ad3c354",
    "run_training.py": "fd2f639d4159aa20755a2fe86173bd4869a8f618c46c64e04876e63b2a54c08b",
    "long_context_runtime.py": "b429213ddcdeaba563968e7efcf7d8af379984235769e44521699a91f0c0c31e",
    "streamed_mapper.py": "b1324b61b5f1897c73a8a62c94a342ef40386631306cf080673e875b94088bf1",
    "cross_family_alignment_fast.py": "112e25621400919c1a8bbd1d37f13d37ff84c8191d3c7385f413e03c3e8f8bf2",
    "cross_family_multigpu.py": "0b8b851da77f2a998543ebca55f967644cf02cd5f64e72e743db9f1b003186d6",
    "cross_family_prefill.py": "7d806b59b98a90b94541538e634229170243e12e37adcd428eba36df53b1d32c",
    "cross_family_training.py": "1930673d7430f5f818bdf00a8a88591aa31265b2373e0bb9907e8e36a9c6ed29",
}
sha = training.sha


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def configurations() -> list[dict[str, Any]]:
    return [{"prefix_tokens": length, "precision": precision, "query_requires_grad": query_grad,
        "batch": POLICY["batch"], "query_tokens": POLICY["query_tokens"], "query_heads": POLICY["query_heads"],
        "kv_heads": POLICY["kv_heads"], "head_dim": POLICY["head_dim"], "seed": SEED + index}
        for index, (length, precision, query_grad) in enumerate(
            (length, precision, query_grad) for length in POLICY["prefix_tokens"]
            for precision in POLICY["precisions"] for query_grad in POLICY["query_requires_grad"])]


def source_index() -> dict[str, Any]:
    campaign = admission.source_index()
    path = Path(training.__file__).resolve()
    campaign[path.name] = {"path": str(path), "sha256": sha(path)}
    if {name: value["sha256"] for name, value in campaign.items()} != HELPER_SHA256:
        raise ValueError("pinned admission helper closure differs")
    own = Path(__file__).resolve()
    campaign[own.name] = {"path": str(own), "sha256": sha(own)}
    package = {}
    def package_root(module: Any) -> Path:
        filename = getattr(module, "__file__", None)
        if not isinstance(filename, str):
            raise ValueError("installed package has no concrete source origin")
        return Path(filename).resolve().parent
    for label, subject, root in (
        ("transformers/sdpa_attention.py", sdpa_attention.sdpa_attention_forward, package_root(transformers)),
        ("transformers/cache_utils.py", cache_utils.DynamicCache, package_root(transformers)),
        ("torch/checkpoint.py", inspect.unwrap(checkpoint), package_root(torch)),
        ("torch/checkpoint_wrapper.py", checkpoint, package_root(torch)),
        ("torch/autograd_graph.py", saved_tensors_hooks, package_root(torch)),
    ):
        filename = inspect.getsourcefile(subject)
        if filename is None:
            raise ValueError("installed diagnostic dependency lacks Python source")
        path = Path(filename).resolve()
        if not path.is_relative_to(root):
            raise ValueError("installed diagnostic dependency origin differs")
        package[label] = {"path": str(path), "sha256": sha(path)}
    return {"campaign": campaign, "installed_packages": package}


class SavedTensorMetadata:
    """Only scalar metadata is retained outside autograd's own packed values."""
    def __init__(self) -> None:
        self.phase = "forward"
        self.events: list[dict[str, Any]] = []
        self.storages: dict[tuple[str, int, int], int] = {}
        self.unpack_count = 0

    def pack(self, tensor: Tensor) -> Tensor:
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr(), storage.nbytes())
        self.storages.setdefault(key, storage.nbytes())
        self.events.append({"phase": self.phase, "shape": list(tensor.shape), "stride": list(tensor.stride()),
            "dtype": str(tensor.dtype), "device": str(tensor.device), "elements": tensor.numel(),
            "logical_bytes": tensor.numel() * tensor.element_size(), "storage_bytes": storage.nbytes(),
            "requires_grad": tensor.requires_grad})
        return tensor.detach()

    def unpack(self, tensor: Tensor) -> Tensor:
        self.unpack_count += 1
        return tensor

    def report(self) -> dict[str, Any]:
        return {"events": self.events, "pack_events": len(self.events), "unpack_events": self.unpack_count,
            "unique_storage_count": len(self.storages), "unique_storage_bytes": sum(self.storages.values()),
            "logical_bytes_by_phase": {phase: sum(row["logical_bytes"] for row in self.events if row["phase"] == phase)
                for phase in ("forward", "backward")},
            "shape_counts": dict(Counter(str(row["shape"]) for row in self.events)),
            "recorder_retains_tensor_references": False, "unique_storage_bytes_are_not_peak_allocated": True}


class CountingCache(cache_utils.DynamicCache):
    def __init__(self) -> None:
        super().__init__()
        self.update_count = 0

    def update(self, key_states: Tensor, value_states: Tensor, layer_idx: int,
               cache_kwargs: dict[str, Any] | None = None) -> tuple[Tensor, Tensor]:
        self.update_count += 1
        return super().update(key_states, value_states, layer_idx, cache_kwargs)


class AttentionShape(nn.Module):
    def __init__(self, groups: int) -> None:
        super().__init__()
        self.num_key_value_groups = groups
        self.is_causal = True


def mask_for(config: dict[str, Any], device: torch.device) -> Tensor:
    prefix, queries = config["prefix_tokens"], config["query_tokens"]
    key_positions = torch.arange(prefix + queries, device=device)
    query_positions = prefix + torch.arange(queries, device=device)
    return (key_positions[None, :] <= query_positions[:, None])[None, None]


def fresh_inputs(config: dict[str, Any], device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if (any(type(config.get(key)) is not int or config[key] <= 0 for key in
            ("prefix_tokens", "query_tokens", "query_heads", "kv_heads", "head_dim", "batch"))
            or config["query_heads"] % config["kv_heads"] or config["precision"] not in {"fp32", "bf16"}
            or type(config["query_requires_grad"]) is not bool):
        raise ValueError("diagnostic attention geometry differs")
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    dtype = torch.float32 if config["precision"] == "fp32" else torch.bfloat16
    batch, queries, heads, dim = (config[key] for key in ("batch", "query_tokens", "query_heads", "head_dim"))
    def random(shape: tuple[int, ...], grad: bool) -> Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device, dtype=dtype).requires_grad_(grad)
    query = random((batch, heads, queries, dim), config["query_requires_grad"])
    shape = (batch, config["kv_heads"], config["prefix_tokens"] + queries, dim)
    key, value = random(shape, True), random(shape, True)
    cotangent = random((batch, queries, heads, dim), False)
    return query, key, value, cotangent


def memory(device: torch.device, *, reset: bool = False) -> dict[str, int] | None:
    if device.type != "cuda":
        return None
    torch.cuda.synchronize(device)
    if reset:
        torch.cuda.reset_peak_memory_stats(device)
    return {"allocated_bytes": torch.cuda.memory_allocated(device), "reserved_bytes": torch.cuda.memory_reserved(device),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device), "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


@dataclass
class Variant:
    metadata: dict[str, Any]
    output: Tensor
    gradients: dict[str, Tensor | None]


def run_variant(config: dict[str, Any], *, checkpointed: bool, device: torch.device) -> Variant:
    gc.collect()
    query, key_leaf, value_leaf, cotangent = fresh_inputs(config, device)
    cache = CountingCache()
    prefix = config["prefix_tokens"]
    cache.update(key_leaf[..., :prefix, :], value_leaf[..., :prefix, :], 0)
    key, value = cache.update(key_leaf[..., prefix:, :], value_leaf[..., prefix:, :], 0)
    mask = mask_for(config, device)
    if cache.update_count != 2 or cache.get_seq_length() != prefix + config["query_tokens"]:
        raise AssertionError("cache was not mutated exactly once for prefix and suffix")
    before_cache = [(tensor.data_ptr(), tensor._version, tuple(tensor.shape)) for tensor in (key, value)]
    module = AttentionShape(config["query_heads"] // config["kv_heads"]).eval()
    saved = SavedTensorMetadata()
    invocations = 0
    def attention(q: Tensor, k: Tensor, v: Tensor, allowed: Tensor) -> Tensor:
        nonlocal invocations
        invocations += 1
        output, weights = sdpa_attention.sdpa_attention_forward(module, q, k, v, allowed,
            dropout=0.0, scaling=config["head_dim"] ** -0.5, is_causal=False)
        if weights is not None:
            raise AssertionError("SDPA unexpectedly returned attention weights")
        return output
    baseline = memory(device, reset=True)
    with saved_tensors_hooks(saved.pack, saved.unpack):
        if checkpointed:
            output = checkpoint(attention, query, key, value, mask,
                use_reentrant=False, preserve_rng_state=True, determinism_check="default")
        else:
            output = attention(query, key, value, mask)
        if not isinstance(output, Tensor):
            raise AssertionError("attention must return a tensor")
        after_forward = memory(device)
        saved.phase = "backward"
        torch.autograd.backward(output, cotangent)
        after_backward = memory(device)
    after_cache = []
    for tensor in (cache.layers[0].keys, cache.layers[0].values):
        if not isinstance(tensor, Tensor):
            raise AssertionError("attention lost the initialized cache")
        after_cache.append((tensor.data_ptr(), tensor._version, tuple(tensor.shape)))
    if cache.update_count != 2 or cache.get_seq_length() != prefix + config["query_tokens"] or after_cache != before_cache:
        raise AssertionError("attention recomputation replayed or changed the mutable cache")
    if invocations != (2 if checkpointed else 1):
        raise AssertionError("expected exact original/recomputed attention invocation count")
    gradients = {}
    for name, leaf in (("query", query), ("key", key_leaf), ("value", value_leaf)):
        expected = name != "query" or config["query_requires_grad"]
        if expected != (leaf.grad is not None):
            raise AssertionError("Q/K/V gradient presence differs")
        gradients[name] = None if leaf.grad is None else leaf.grad.detach().cpu().clone()
    metadata = {"variant": "checkpointed" if checkpointed else "original", "cache_updates": cache.update_count,
        "cache_tokens_before_and_after": prefix + config["query_tokens"], "cache_geometry_storage_versions_unchanged": True,
        "attention_invocations": invocations, "mask_shape": list(mask.shape), "compact_kv_shape": list(key.shape),
        "memory": {"before_attention": baseline, "after_forward": after_forward, "after_backward": after_backward},
        "cuda_memory_measured": device.type == "cuda", "saved_tensors": saved.report(),
        "input_sha256": {name: admission.tensor_hash(leaf) for name, leaf in
            (("query", query), ("key", key_leaf), ("value", value_leaf), ("cotangent", cotangent))},
        "query_gradient_present": query.grad is not None, "allocator_cache_cleared": False}
    return Variant(metadata, output.detach().cpu().clone(), gradients)


def comparison(actual: Tensor, reference: Tensor, kind: str) -> dict[str, Any]:
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError("attention comparison shape or dtype differs")
    a, b = actual.detach().double(), reference.detach().double()
    tolerance = POLICY["tolerances"][kind]
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    result = {"shape": list(a.shape), "dtype": str(actual.dtype), "elements": a.numel(), "finite": finite,
        "tolerance": tolerance, "exact_equal": bool(torch.equal(actual, reference))}
    if not finite:
        return {**result, "passed": False}
    error = a - b
    abs_error = error.abs()
    error_norm, reference_norm = float(torch.linalg.vector_norm(error)), float(torch.linalg.vector_norm(b))
    relative = error_norm / max(reference_norm, 1e-30)
    mismatch = int((abs_error > tolerance["atol"] + tolerance["rtol"] * b.abs()).sum())
    return {**result, "max_abs_error": float(abs_error.max()), "error_l2_norm": error_norm,
        "reference_l2_norm": reference_norm, "relative_l2_error": relative, "mismatched_elements": mismatch,
        "elementwise_passed": mismatch == 0, "relative_l2_passed": relative <= tolerance["relative_l2"],
        "passed": mismatch == 0 and relative <= tolerance["relative_l2"]}


def evaluate(config: dict[str, Any], *, device: torch.device, progress: dict[str, Any] | None = None) -> dict[str, Any]:
    original = run_variant(config, checkpointed=False, device=device)
    if progress is not None:
        progress["completed_variants"] = {"original": original.metadata}
    recomputed = run_variant(config, checkpointed=True, device=device)
    if progress is not None:
        progress["completed_variants"]["checkpointed"] = recomputed.metadata
    if original.metadata["input_sha256"] != recomputed.metadata["input_sha256"]:
        raise AssertionError("the two variants did not use identical random inputs")
    checks: dict[str, Any] = {"output": comparison(recomputed.output, original.output, "output"), "gradients": {}}
    for name in ("query", "key", "value"):
        actual, reference = recomputed.gradients[name], original.gradients[name]
        if actual is None or reference is None:
            checks["gradients"][name] = {"absent_in_both": actual is None and reference is None,
                "passed": name == "query" and not config["query_requires_grad"] and actual is None and reference is None}
        else:
            checks["gradients"][name] = comparison(actual, reference, "gradient")
    passed = checks["output"]["passed"] and all(value["passed"] for value in checks["gradients"].values())
    return {"config": config, "original": original.metadata, "checkpointed": recomputed.metadata,
        "comparisons": checks, "comparisons_passed": passed, **FLAGS}


def run_matrix(output: Path, *, device: torch.device, progress: dict[str, Any]) -> list[dict[str, Any]]:
    records = []
    reports = output / "reports"
    reports.mkdir()
    for index, config in enumerate(configurations()):
        progress.update(configuration=index, config=config, completed_variants={})
        result = evaluate(config, device=device, progress=progress)
        admission.write_new(reports / f"configuration-{index:02d}.json", {"schema_version": SCHEMA, **result})
        records.append(result)
        progress["completed_configurations"] = [{"config": value["config"], "comparisons_passed": value["comparisons_passed"]} for value in records]
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_initialized() or sha(Path("/etc/machine-id")) != admission.MACHINE_SHA256:
        raise ValueError("diagnostic requires original A100 host before CUDA")
    leases = admission.verify_leases(os.environ)
    output = admission.validate_output(args.output)
    sources = source_index()
    if any(not Path(value["path"]).is_relative_to(admission.ROOT) for value in sources["campaign"].values()):
        raise ValueError("diagnostic campaign sources must originate under the campaign root")
    versions = training.verify_runtime_versions()
    numerical = training.configure_numerical_policy()
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1,2,3,4,5,6,7"):
        raise ValueError("physical CUDA numbering must remain 0..7")
    output.mkdir()
    reservation = {"schema_version": SCHEMA, "status": "reserved", "started": time.time(),
        "machine_sha256": admission.MACHINE_SHA256, "leases": leases, "sources": sources,
        "runtime": versions, "numerical_policy": numerical, "policy": POLICY, "policy_sha256": hash_json(POLICY),
        "limitations": LIMITATIONS, **FLAGS}
    admission.write_new(output / "RESERVED.json", reservation)
    progress: dict[str, Any] = {"stage": "cuda_admission", "completed_configurations": []}
    try:
        if torch.cuda.device_count() != 8 or any("A100" not in torch.cuda.get_device_name(index) for index in range(8)):
            raise ValueError("eight leased A100 GPUs are required")
        progress["stage"] = "attention_matrix"
        records = run_matrix(output, device=torch.device("cuda:0"), progress=progress)
        if source_index() != sources or admission.verify_leases(os.environ) != leases:
            raise ValueError("diagnostic source or inherited lease changed")
        passed = len(records) == 8 and all(record["comparisons_passed"] is True for record in records)
        report_hashes = {f"configuration-{index:02d}.json": sha(output / "reports" / f"configuration-{index:02d}.json") for index in range(8)}
        result = {**reservation, "status": "comparisons_passed" if passed else "comparisons_failed", "finished": time.time(),
            "comparisons_passed": passed, "records": records, "reports_sha256": report_hashes,
            "reservation_sha256": sha(output / "RESERVED.json")}
        admission.write_new(output / "RESULT.json", result)
        if not passed:
            raise AssertionError("one or more fixed attention comparisons failed")
        admission.write_new(output / "DONE.json", {"schema_version": SCHEMA, "status": "diagnostic_complete",
            "comparisons_passed": True, "configurations": 8, "result_sha256": sha(output / "RESULT.json"),
            "reservation_sha256": sha(output / "RESERVED.json"), "reports_sha256": report_hashes,
            "policy_sha256": hash_json(POLICY), "finished": time.time(), **FLAGS})
    except BaseException as exc:
        admission.write_new(output / "PARTIAL.json", {"schema_version": SCHEMA, "status": "partial", "progress": progress, **FLAGS})
        admission.write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "finished": time.time(),
            "error_type": type(exc).__name__, "error_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
            "reservation_sha256": sha(output / "RESERVED.json"), "partial_sha256": sha(output / "PARTIAL.json"),
            "result_sha256": sha(output / "RESULT.json") if (output / "RESULT.json").is_file() else None, **FLAGS})
        raise


if __name__ == "__main__":
    main()
