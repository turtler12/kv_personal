#!/usr/bin/env python3
"""Tiny Qwen MLP qualification with full-precision BF16 matmul reductions."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Mapping

sys.dont_write_bytecode = True
import gpu_parity_smoke as admission  # noqa: E402
import run_training as training  # noqa: E402
import qwen_mlp_chunk_v1 as chunking  # noqa: E402
import torch  # noqa: E402
from torch import Tensor  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import accelerate  # noqa: E402
from accelerate import dispatch_model  # noqa: E402
from accelerate import hooks  # noqa: E402
import transformers  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402
from transformers.models.qwen2 import modeling_qwen2  # noqa: E402

HERE = Path(__file__).resolve().parent
SCHEMA = "long-context-qwen-mlp-chunk-qualification/v2"
FAILED_V1_SHA256 = "5eaabef3bf97a0091878dab64bccc6878c63624c37062b652cba8a7e8bd35f74"
V1_RUNNER_SHA256 = "a2b6567777f3f2ba1fc37ab6d9f890478ed7a7d816e722a1b027088a25526fda"
CHUNK_SOURCE_SHA256: str | None = "ce90353213b4c27ea1a155a80bd76a7d5893e0639e822718dffcd2e73686c3d8"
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
DEVICE_MAP = {"model.embed_tokens": "cuda:1", "model.rotary_emb": "cuda:1",
              "model.layers.0": "cuda:1", "model.layers.1": "cuda:2",
              "model.norm": "cuda:2", "lm_head": "cuda:2"}
DIMENSIONS = {"vocab_size": 257, "hidden_size": 256, "intermediate_size": 768,
              "num_attention_heads": 2, "num_key_value_heads": 1, "num_hidden_layers": 2}
POLICY = {
    "lengths": [1023, 1024, 1025, 2053], "precisions": ["fp32", "bf16"],
    "configuration_count": 8, "seed": 2026101013, "chunk_tokens": 1024,
    "dimensions": DIMENSIONS, "device_map": DEVICE_MAP, "variant_order": ["native", "chunked"],
    "position_offset": 7, "masked_prefix_tokens": 2, "attention": "sdpa", "dropout": 0.0,
    "rope_scaling": {"rope_type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768},
    "max_position_embeddings": 65536, "parameters_frozen": True,
    "gradient_probe": "mean random-token cross entropy over unmasked positions; gradient to input embeddings",
    "tolerances": {key: dict(admission.TOLERANCES[key]) for key in ("cache", "logits", "metrics", "gradient")},
    "all_elementwise_and_relative_l2_checks_required": True,
    "memory_reduction_required": False,
    "bf16_reduced_precision_reduction": False,
    "numerical_change": "BF16 reduced precision reductions disabled; prospective runtime change, not tolerance relaxation",
}
FLAGS = {"tiny_random_models_only": True, "mlp_operation_only": True, "training_admissible": False,
         "full_training_objective_qualified": False, "optimizer_qualified": False,
         "public_model_capacity_verified": False, "scientific_quality_result": False,
         "pretrained_parameters_loaded": False, "private_inputs_read": False, "tensor_values_exported": False,
         "bf16_reduced_precision_reductions_disabled": True, "tolerance_relaxation": False}
LIMITATIONS = [
    "Random two-layer model, standard SDPA, and input-gradient cross entropy only; no full mapper objective or AdamW qualification.",
    "FP32/BF16 numerical tolerances are frozen from the original tiny qualification; bitwise equality is reported, not required.",
    "Lengths at most 2053 do not establish 48K/64K or 72B capacity. Peaks are per tiny variant; no memory-reduction gate.",
    "Only GPUs1/2 compute, but all eight GPU leases and the campaign lease remain required throughout.",
    "BF16 reduced precision reductions are disabled for both native and chunked variants; this is a prospective numerical runtime change, not a tolerance relaxation.",
]
sha = training.sha


def hash_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def configurations() -> list[dict[str, Any]]:
    return [{"length": length, "precision": precision, "seed": POLICY["seed"] + index}
            for index, (precision, length) in enumerate(
                (precision, length) for precision in POLICY["precisions"] for length in POLICY["lengths"])]


def source_index() -> dict[str, Any]:
    if (not isinstance(CHUNK_SOURCE_SHA256, str) or len(CHUNK_SOURCE_SHA256) != 64
            or any(value not in "0123456789abcdef" for value in CHUNK_SOURCE_SHA256)):
        raise ValueError("MLP implementation source pin is unresolved")
    campaign = admission.source_index()
    training_path = Path(training.__file__).resolve()
    campaign[training_path.name] = {"path": str(training_path), "sha256": sha(training_path)}
    if {name: item["sha256"] for name, item in campaign.items()} != HELPER_SHA256:
        raise ValueError("pinned admission helper closure differs")
    chunk_path = Path(chunking.__file__).resolve()
    if chunk_path != HERE / "qwen_mlp_chunk_v1.py" or sha(chunk_path) != CHUNK_SOURCE_SHA256:
        raise ValueError("MLP implementation source origin or bytes differ")
    for path in (chunk_path, Path(__file__).resolve()):
        campaign[path.name] = {"path": str(path), "sha256": sha(path)}
    v1 = HERE / "qualify_qwen_mlp_chunk_v1.py"
    if sha(v1) != V1_RUNNER_SHA256:
        raise ValueError("failed v1 qualification runner source differs")
    campaign[v1.name] = {"path": str(v1), "sha256": V1_RUNNER_SHA256}
    installed = {}
    for label, subject, package in (("qwen2", modeling_qwen2.Qwen2MLP, transformers),
                                    ("dispatch", dispatch_model, accelerate),
                                    ("hooks", hooks.add_hook_to_module, accelerate)):
        filename = inspect.getsourcefile(subject)
        package_file = getattr(package, "__file__", None)
        if filename is None or not isinstance(package_file, str):
            raise ValueError("installed dependency lacks a concrete source")
        path = Path(filename).resolve()
        if not path.is_relative_to(Path(package_file).resolve().parent):
            raise ValueError("installed dependency origin differs")
        installed[label] = {"path": str(path), "sha256": sha(path)}
    return {"campaign": campaign, "installed_packages": installed}


def verify_failed_v1(path: Path) -> dict[str, Any]:
    if path.name != "FAILED.json" or not path.is_file() or path.is_symlink() or sha(path) != FAILED_V1_SHA256:
        raise ValueError("failed v1 qualification receipt pin differs")
    value = json.loads(path.read_bytes())
    if (not isinstance(value, dict) or value.get("schema_version") != "long-context-qwen-mlp-chunk-qualification/v1"
            or value.get("status") != "failed" or value.get("error_type") != "AssertionError"
            or value.get("result_sha256") is None or value.get("partial_sha256") is None):
        raise ValueError("failed v1 qualification receipt schema differs")
    folder = path.parent
    for name, field in (("RESULT.json", "result_sha256"), ("PARTIAL.json", "partial_sha256")):
        sibling = folder / name
        if not sibling.is_file() or sibling.is_symlink() or sha(sibling) != value[field]:
            raise ValueError("failed v1 qualification terminal chain differs")
    result = json.loads((folder / "RESULT.json").read_bytes())
    reports = folder / "reports"
    hashes = result.get("reports_sha256")
    names = {f"configuration-{index:02d}.json" for index in range(8)}
    if (result.get("schema_version") != "long-context-qwen-mlp-chunk-qualification/v1"
            or result.get("comparisons_passed") is not False or not isinstance(hashes, dict)
            or set(hashes) != names or not reports.is_dir() or reports.is_symlink()
            or {item.name for item in reports.iterdir()} != names):
        raise ValueError("failed v1 qualification raw matrix differs")
    for name in names:
        report = reports / name
        if report.is_symlink() or not report.is_file() or sha(report) != hashes[name]:
            raise ValueError("failed v1 qualification report hash differs")
    return {"failed_sha256": FAILED_V1_SHA256, "result_sha256": value["result_sha256"],
            "partial_sha256": value["partial_sha256"], "reports_sha256": hashes,
            "status": "failed_numerical_comparisons", "configurations": 8}


def configure_bf16_reduction_policy() -> dict[str, bool]:
    if torch.cuda.is_initialized():
        raise ValueError("BF16 reduction policy must be set before CUDA initialization")
    before = bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    after = bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    if after:
        raise ValueError("BF16 reduced precision reduction policy did not disable")
    return {"before": before, "after": after}


def require_bf16_reduction_policy() -> None:
    if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is not False:
        raise ValueError("BF16 reduced precision reduction policy changed")


def comparison(actual: Tensor, reference: Tensor, kind: str) -> dict[str, Any]:
    if actual.shape != reference.shape or actual.dtype != reference.dtype or actual.numel() == 0:
        raise ValueError("comparison shape/dtype/empty tensor differs")
    a, b = actual.detach().cpu().double(), reference.detach().cpu().double()
    tolerance = POLICY["tolerances"][kind]
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    common = {"shape": list(a.shape), "dtype": str(actual.dtype), "elements": a.numel(),
              "finite": finite, "tolerance": tolerance, "exact_equal": bool(torch.equal(actual, reference))}
    if not finite:
        return {**common, "passed": False, "elementwise_passed": False, "relative_l2_passed": False}
    error = a - b
    error_norm, reference_norm = float(torch.linalg.vector_norm(error)), float(torch.linalg.vector_norm(b))
    relative = error_norm / max(reference_norm, 1e-30)
    mismatch = int((error.abs() > tolerance["atol"] + tolerance["rtol"] * b.abs()).sum())
    return {**common, "error_l2_norm": error_norm, "reference_l2_norm": reference_norm,
            "relative_l2_error": relative, "max_abs_error": float(error.abs().max()),
            "mismatched_elements": mismatch, "elementwise_passed": mismatch == 0,
            "relative_l2_passed": relative <= tolerance["relative_l2"],
            "passed": mismatch == 0 and relative <= tolerance["relative_l2"]}


def state_hash(model: Any) -> str:
    return hash_json({name: admission.tensor_hash(value) for name, value in sorted(model.state_dict().items())})


def validate_chunk_counters(value: Mapping[str, int], *, length: int, layers: int, grad: bool) -> None:
    long = length > 1024
    expected = {"calls": layers, "delegated_short_calls": 0 if long else layers,
                "chunked_no_grad_calls": layers if long and not grad else 0,
                "chunked_grad_calls": layers if long and grad else 0,
                "original_forward_calls": layers * ((length + 1023) // 1024),
                "tokens": layers * length, "max_sequence_tokens": length}
    if (dict(value) != expected or any(type(item) is not int for item in value.values())):
        raise ValueError("MLP fixed-boundary execution counters differ")


def placement(model: Any, device_map: Mapping[str, str]) -> dict[str, Any]:
    result = {}
    modules = dict(model.named_modules())
    for name, device in device_map.items():
        module = modules[name]
        hook = getattr(module, "_hf_hook", None)
        if hook is None or str(getattr(hook, "execution_device", None)) != device:
            raise ValueError("Accelerate execution hook placement differs")
        actual = {str(value.device) for value in module.parameters()}
        if actual and actual != {device}:
            raise ValueError("tiny model parameter placement differs")
        result[name] = {"execution_device": device, "parameter_devices": sorted(actual),
                        "hook": type(hook).__name__}
    if any(parameter.requires_grad for parameter in model.parameters()) or model.training:
        raise ValueError("tiny model is not frozen/eval")
    return result


def memory(device_map: Mapping[str, str], *, reset: bool = False) -> dict[str, Any]:
    result = {}
    for name in sorted(set(device_map.values())):
        device = torch.device(name)
        if device.type != "cuda":
            continue
        torch.cuda.synchronize(device)
        if reset:
            torch.cuda.reset_peak_memory_stats(device)
        result[name] = {"allocated": torch.cuda.memory_allocated(device), "reserved": torch.cuda.memory_reserved(device),
                        "max_allocated": torch.cuda.max_memory_allocated(device),
                        "max_reserved": torch.cuda.max_memory_reserved(device)}
    return result


@dataclass
class Variant:
    metadata: dict[str, Any]
    logits: Tensor
    cache: list[tuple[Tensor, Tensor]]
    training_logits: Tensor
    loss: Tensor
    input_gradient: Tensor


def run_variant(config: Mapping[str, Any], *, installed: bool, device_map: Mapping[str, str],
                dimensions: Mapping[str, int] = DIMENSIONS, chunk_tokens: int = 1024) -> Variant:
    """Pure tiny-model worker; the CLI alone fixes dimensions/devices and admits GPU use."""
    length = config["length"]
    if type(length) is not int or length <= POLICY["masked_prefix_tokens"] or config["precision"] not in {"fp32", "bf16"}:
        raise ValueError("invalid tiny qualification configuration")
    dtype = torch.float32 if config["precision"] == "fp32" else torch.bfloat16
    torch.manual_seed(config["seed"])
    dimension_arguments: dict[str, Any] = dict(dimensions)
    model_config = Qwen2Config(**dimension_arguments, max_position_embeddings=65536, rope_theta=1000000.0,
        rope_scaling=dict(POLICY["rope_scaling"]), use_sliding_window=False,
        attention_dropout=0.0, eos_token_id=1, pad_token_id=0, bos_token_id=2, tie_word_embeddings=False)
    model_config._attn_implementation = "sdpa"
    model: Any = Qwen2ForCausalLM(model_config)
    for parameter in model.parameters():
        parameter.data = parameter.data.to(dtype)
    model.eval().requires_grad_(False)
    initial_state = state_hash(model)
    model = dispatch_model(model, device_map=dict(device_map), skip_keys=["past_key_values"], force_hooks=True)
    original_placement = placement(model, device_map)
    install_proof = chunking.install_qwen_mlp_chunking(model, chunk_tokens=chunk_tokens) if installed else None
    if installed:
        if (install_proof is None or install_proof["modules"] != dimensions["num_hidden_layers"]
                or install_proof["hooked_modules"] != dimensions["num_hidden_layers"]):
            raise ValueError("qualification must exercise every Accelerate-hooked Qwen MLP")
        chunking.reset_qwen_mlp_chunk_counters(model)
    generator = torch.Generator(device="cpu").manual_seed(config["seed"] + 10000)
    embeddings = (torch.randn((1, length, dimensions["hidden_size"]), generator=generator) * 0.15).to(dtype)
    labels = torch.randint(0, dimensions["vocab_size"], (1, length), generator=generator)
    mask = torch.ones((1, length), dtype=torch.long)
    mask[:, :POLICY["masked_prefix_tokens"]] = 0
    positions = torch.arange(POLICY["position_offset"], POLICY["position_offset"] + length)[None]
    input_hashes = {key: admission.tensor_hash(value) for key, value in
                    (("embeddings", embeddings), ("labels", labels), ("mask", mask), ("positions", positions))}
    input_device = device_map["model.embed_tokens"]
    embedding_input = embeddings.to(input_device)
    mask, positions = mask.to(input_device), positions.to(input_device)
    execution: dict[str, list[str]] = {}
    handles = []
    for name in ("model.layers.0.mlp", "model.layers.1.mlp", "lm_head"):
        def observe(_module: Any, _args: Any, output: Tensor, *, key: str = name) -> None:
            execution.setdefault(key, []).append(str(output.device))
        handles.append(dict(model.named_modules())[name].register_forward_hook(observe))
    baseline = memory(device_map, reset=True)
    with torch.no_grad():
        output = model(inputs_embeds=embedding_input, attention_mask=mask, position_ids=positions, use_cache=True)
    logits_device = str(output.logits.device)
    logits = output.logits.detach().cpu().clone()
    pairs = list(output.past_key_values)
    cache = [(key.detach().cpu().clone(), value.detach().cpu().clone()) for key, value in pairs]
    cache_devices = [[str(key.device), str(value.device)] for key, value in pairs]
    if len(cache) != dimensions["num_hidden_layers"] or any(key.shape[-2] != length or value.shape != key.shape for key, value in cache):
        raise ValueError("tiny native cache geometry differs")
    for index, devices in enumerate(cache_devices):
        if devices != [device_map[f"model.layers.{index}"]] * 2:
            raise ValueError("tiny native cache layer placement differs")
    del output, pairs
    no_grad_peak = memory(device_map)
    no_grad_counters = chunking.qwen_mlp_chunk_counters(model) if installed else None
    if installed:
        assert no_grad_counters is not None
        validate_chunk_counters(no_grad_counters, length=length, layers=dimensions["num_hidden_layers"], grad=False)
        chunking.reset_qwen_mlp_chunk_counters(model)
    leaf = embedding_input.detach().clone().requires_grad_(True)
    training_baseline = memory(device_map, reset=True)
    output = model(inputs_embeds=leaf, attention_mask=mask, position_ids=positions, use_cache=False)
    train_logits = output.logits.detach().cpu().clone()
    active = POLICY["masked_prefix_tokens"]
    loss = F.cross_entropy(output.logits[:, active:].float().reshape(-1, dimensions["vocab_size"]),
                           labels[:, active:].to(output.logits.device).reshape(-1))
    loss.backward()
    if leaf.grad is None or any(parameter.grad is not None for parameter in model.parameters()):
        raise ValueError("input gradient missing or frozen parameter gradient present")
    gradient = leaf.grad.detach().cpu().clone()
    loss_value = loss.detach().cpu().clone()
    if not bool(torch.isfinite(gradient).all()) or float(torch.linalg.vector_norm(gradient.float())) == 0:
        raise ValueError("tiny input gradient is nonfinite or vacuous")
    gradient_peak = memory(device_map)
    for handle in handles:
        handle.remove()
    if placement(model, device_map) != original_placement or state_hash(model) != initial_state:
        raise ValueError("frozen model state or hook placement changed")
    if any(execution[name] != [device_map[name.removesuffix(".mlp")]] * 2
           for name in ("model.layers.0.mlp", "model.layers.1.mlp")):
        raise ValueError("actual MLP execution escaped its hooked layer device")
    if execution["lm_head"] != [device_map["lm_head"]] * 2:
        raise ValueError("actual language-model head execution device differs")
    verified = chunking.verify_qwen_mlp_chunking(model) if installed else None
    grad_counters = chunking.qwen_mlp_chunk_counters(model) if installed else None
    if installed:
        assert grad_counters is not None
        validate_chunk_counters(grad_counters, length=length, layers=dimensions["num_hidden_layers"], grad=True)
        if verified != install_proof:
            raise ValueError("MLP installation metadata changed")
    metadata = {"variant": "chunked" if installed else "native", "model_state_sha256": initial_state,
        "frozen_model_state_unchanged": True, "frozen_parameter_gradients_absent": True,
        "input_sha256": input_hashes, "model_config_sha256": hash_json(model_config.to_dict()),
        "placement": original_placement, "actual_execution_devices": execution, "logits_device": logits_device,
        "cache_devices": cache_devices, "cache_shapes": [[list(key.shape), list(value.shape)] for key, value in cache],
        "no_grad_chunk_counters": no_grad_counters, "gradient_chunk_counters": grad_counters,
        "installation": install_proof, "verified_installation": verified,
        "memory": {"before_no_grad": baseline, "after_no_grad": no_grad_peak,
                   "before_gradient": training_baseline, "after_gradient": gradient_peak},
        "cuda_memory_measured": any(torch.device(device).type == "cuda" for device in device_map.values()),
        "allocator_cache_cleared": False}
    del output, loss, leaf, model, embedding_input
    gc.collect()
    return Variant(metadata, logits, cache, train_logits, loss_value, gradient)


def evaluate(config: Mapping[str, Any], *, device_map: Mapping[str, str] = DEVICE_MAP,
             dimensions: Mapping[str, int] = DIMENSIONS, chunk_tokens: int = 1024,
             progress: dict[str, Any] | None = None) -> dict[str, Any]:
    require_bf16_reduction_policy()
    original = run_variant(config, installed=False, device_map=device_map, dimensions=dimensions, chunk_tokens=chunk_tokens)
    if progress is not None:
        progress["completed_variants"] = {"native": original.metadata}
    require_bf16_reduction_policy()
    changed = run_variant(config, installed=True, device_map=device_map, dimensions=dimensions, chunk_tokens=chunk_tokens)
    if progress is not None:
        progress["completed_variants"]["chunked"] = changed.metadata
    for key in ("model_state_sha256", "model_config_sha256", "input_sha256", "placement", "actual_execution_devices", "logits_device", "cache_devices"):
        if changed.metadata[key] != original.metadata[key]:
            raise ValueError("native/chunked state, inputs, configuration or execution differs")
    checks = {"no_grad_logits": comparison(changed.logits, original.logits, "logits"),
              "gradient_logits": comparison(changed.training_logits, original.training_logits, "logits"),
              "loss": comparison(changed.loss, original.loss, "metrics"),
              "input_gradient": comparison(changed.input_gradient, original.input_gradient, "gradient"),
              "cache": [{"layer": index, "key": comparison(actual[0], expected[0], "cache"),
                          "value": comparison(actual[1], expected[1], "cache")}
                         for index, (actual, expected) in enumerate(zip(changed.cache, original.cache, strict=True))]}
    passed = all(checks[name]["passed"] for name in ("no_grad_logits", "gradient_logits", "loss", "input_gradient"))
    passed = passed and all(layer["key"]["passed"] and layer["value"]["passed"] for layer in checks["cache"])
    return {"config": dict(config), "native": original.metadata, "chunked": changed.metadata,
            "comparisons": checks, "comparisons_passed": bool(passed), **FLAGS}


def run_matrix(output: Path, progress: dict[str, Any], *, evaluator: Callable[..., dict[str, Any]] = evaluate) -> list[dict[str, Any]]:
    reports = output / "reports"
    reports.mkdir()
    records = []
    for index, config in enumerate(configurations()):
        require_bf16_reduction_policy()
        progress.update(configuration=index, config=config, completed_variants={})
        record = evaluator(config, progress=progress)
        admission.write_new(reports / f"configuration-{index:02d}.json", {"schema_version": SCHEMA, **record})
        records.append(record)
        progress["completed_configurations"] = [{"config": item["config"], "comparisons_passed": item["comparisons_passed"]} for item in records]
    return records


def run(output: Path, failed_v1: Path) -> dict[str, Any]:
    if torch.cuda.is_initialized() or sha(Path("/etc/machine-id")) != admission.MACHINE_SHA256:
        raise ValueError("qualification requires original A100 host before CUDA")
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3,4,5,6,7"
            or os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID"
            or os.environ.get("USE_TF") != "0" or os.environ.get("USE_FLAX") != "0"):
        raise ValueError("qualification GPU numbering or framework environment differs")
    leases = admission.verify_leases(os.environ)
    output = admission.validate_output(output)
    failed_parent = verify_failed_v1(failed_v1)
    sources = source_index()
    if any(not Path(value["path"]).is_relative_to(admission.ROOT) for value in sources["campaign"].values()):
        raise ValueError("qualification source is outside the campaign root")
    versions = training.verify_runtime_versions()
    numerical = training.configure_numerical_policy()
    numerical["bf16_reduced_precision_reduction"] = configure_bf16_reduction_policy()
    output.mkdir()
    reservation = {"schema_version": SCHEMA, "status": "reserved", "started": time.time(),
        "machine_sha256": admission.MACHINE_SHA256, "leases": leases, "sources": sources,
        "runtime": versions, "numerical_policy": numerical, "policy": POLICY, "policy_sha256": hash_json(POLICY),
        "failed_v1_qualification": failed_parent, "limitations": LIMITATIONS, **FLAGS}
    admission.write_new(output / "RESERVED.json", reservation)
    progress: dict[str, Any] = {"stage": "cuda_admission", "completed_configurations": []}
    try:
        if torch.cuda.device_count() != 8 or any("A100" not in torch.cuda.get_device_name(index) for index in range(8)):
            raise ValueError("eight leased A100 GPUs are required")
        progress["stage"] = "fixed_matrix"
        records = run_matrix(output, progress)
        require_bf16_reduction_policy()
        if (source_index() != sources or admission.verify_leases(os.environ) != leases
                or verify_failed_v1(failed_v1) != failed_parent):
            raise ValueError("qualification source, lease, or failed-v1 receipt changed")
        passed = len(records) == 8 and all(record["comparisons_passed"] is True for record in records)
        report_hashes = {f"configuration-{index:02d}.json": sha(output / "reports" / f"configuration-{index:02d}.json") for index in range(8)}
        result = {**reservation, "status": "comparisons_passed" if passed else "comparisons_failed",
            "finished": time.time(), "comparisons_passed": passed, "records": records,
            "bf16_reduced_precision_reduction_after": False,
            "reports_sha256": report_hashes, "reservation_sha256": sha(output / "RESERVED.json")}
        admission.write_new(output / "RESULT.json", result)
        if not passed:
            raise AssertionError("one or more predeclared MLP numerical comparisons failed")
        done = {"schema_version": SCHEMA, "status": "tiny_mlp_operation_qualified", "comparisons_passed": True,
            "configurations": 8, "result_sha256": sha(output / "RESULT.json"), "reports_sha256": report_hashes,
            "reservation_sha256": sha(output / "RESERVED.json"), "policy_sha256": hash_json(POLICY),
            "bf16_reduced_precision_reduction_after": False,
            "finished": time.time(), **FLAGS}
        admission.write_new(output / "DONE.json", done)
        return done
    except BaseException as error:
        admission.write_new(output / "PARTIAL.json", {"schema_version": SCHEMA, "status": "partial", "progress": progress, **FLAGS})
        admission.write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed", "finished": time.time(),
            "error_type": type(error).__name__, "error_sha256": hashlib.sha256(str(error).encode()).hexdigest(),
            "reservation_sha256": sha(output / "RESERVED.json"), "partial_sha256": sha(output / "PARTIAL.json"),
            "result_sha256": sha(output / "RESULT.json") if (output / "RESULT.json").is_file() else None, **FLAGS})
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--failed-v1", type=Path, required=True)
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
