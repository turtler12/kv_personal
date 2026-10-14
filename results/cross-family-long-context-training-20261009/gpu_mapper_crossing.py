#!/usr/bin/env python3
"""Tiny GPU mapper/cache crossing: diagnostic observations, never admission.

A = full original mapper + original converter.
B = identical full mapper + sliced new converter.
C = concatenated chunked mapper + original converter.
D = actual streamed mapper/cache builder.
E = per-layer chunked bmm probe + sliced new converter.

All variants use the same captures, initial parameters, serial receiver calls,
CE/hinge normalization and original numerical thresholds. No runtime is patched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

sys.dont_write_bytecode = True
import gpu_parity_diagnostic as diagnostics  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

original = diagnostics.original
runtime = original.runtime
SCHEMA = "long-context-tiny-mapper-crossing/v1"
DIAGNOSTIC_SOURCE_SHA256 = "a7eda431b6bca3c17dcd5a69cb4a4b3915b6686eafd1fc1bb4f2f912dcf09c0b"
RECIPES = {
    "A_full_old": "original full torch.bmm mapper, original cache converter",
    "B_full_new": "same original full mapper, slice prediction into new converter",
    "C_chunked_old": "concatenate unmodified chunked mapper predictions, original converter",
    "D_streamed": "unmodified streamed mapper and cache builder",
    "E_layer_bmm_new": "independent per-layer chunked torch.bmm probe, new converter",
}
PAIRS = [("B_full_new", "A_full_old"), ("C_chunked_old", "A_full_old"),
         ("D_streamed", "A_full_old"), ("D_streamed", "C_chunked_old"),
         ("E_layer_bmm_new", "A_full_old"), ("E_layer_bmm_new", "D_streamed")]
FLAGS = dict(diagnostics.FLAGS)
LIMITATIONS = [
    "Tiny random public architectures and fixed short synthetic captures only.",
    "No scientific quality, 72B memory-capacity, serving-speed, or training admission claim.",
    "Original numerical thresholds remain unchanged; diagnostic completion does not imply parity.",
    "CE plus 0.1 hardest-color hinge only; normalized cache MSE is excluded to isolate receiver gradients.",
    "The fifth bmm variant is an explicit probe; no production runtime or reference is modified.",
]


def source_index() -> dict[str, dict[str, str]]:
    sources = diagnostics.source_index()
    if sources["gpu_parity_diagnostic.py"]["sha256"] != DIAGNOSTIC_SOURCE_SHA256:
        raise ValueError("previous completed diagnostic source must remain unchanged")
    path = Path(__file__).resolve()
    sources[path.name] = {"path": str(path), "sha256": original.sha(path)}
    return sources


def difference(left: torch.Tensor, right: torch.Tensor, kind: str) -> dict[str, Any]:
    report = diagnostics.comparison(left, right, kind)
    if not report["finite"]:
        return report
    coordinates = torch.nonzero(left.detach().cpu() != right.detach().cpu())
    locations = coordinates.tolist()
    report.update(exactly_changed_elements=len(locations),
        first_changed_coordinates=locations[:8],
        all_changed_coordinates_sha256=hashlib.sha256(json.dumps(locations, separators=(",", ":")).encode()).hexdigest(),
        left_dtype=str(left.dtype), right_dtype=str(right.dtype),
        left_stride=list(left.stride()), right_stride=list(right.stride()))
    return report


def prediction(mapper: Any, source: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "full":
        return mapper(source.to(device=mapper.weight.device, dtype=torch.float32))
    layers = []
    for layer in range(mapper.weight.shape[0]):
        if mode == "chunked":
            chunks = [chunk.value for chunk in original.streamed_mapper.iter_layer_chunks(
                mapper, source, token_chunk_size=original.CHUNK_TOKENS, layers=[layer], use_checkpoint=True)]
        elif mode == "layer_bmm":
            chunks = []
            for start in range(0, source.shape[1], original.CHUNK_TOKENS):
                stop = min(start + original.CHUNK_TOKENS, source.shape[1])
                features = torch.cat((source[int(mapper.selected[layer]), start:stop], source[0, start:stop]), dim=-1)
                features = features.to(device=mapper.weight.device, dtype=torch.float32)[None]
                x = (features - mapper.x_mean[layer:layer + 1]) / mapper.x_scale[layer:layer + 1]
                z = torch.bmm(x, mapper.weight[layer:layer + 1]) + mapper.bias[layer:layer + 1]
                z = z + torch.bmm(F.silu(torch.bmm(x, mapper.down[layer:layer + 1])), mapper.up[layer:layer + 1])
                chunks.append((z * mapper.y_scale[layer:layer + 1] + mapper.y_mean[layer:layer + 1])[0].float())
        else:
            raise ValueError("unknown mapper prediction probe")
        layers.append(torch.cat(chunks, dim=0))
    return torch.stack(layers)


def sliced_new_converter(value: torch.Tensor, target: Any) -> Any:
    layers = []
    for layer in range(value.shape[0]):
        pieces = [runtime._mapped_chunk_to_kv(value[layer, start:start + original.CHUNK_TOKENS], target,
            layer=layer, start=start, stop=min(start + original.CHUNK_TOKENS, value.shape[1]), normalize_keys=False)
            for start in range(0, value.shape[1], original.CHUNK_TOKENS)]
        layers.append(tuple(torch.cat([piece[kind] for piece in pieces], dim=-2) for kind in (0, 1)))
    return runtime._dynamic_from_fresh_layers(layers)


def build_variant(mapper: Any, source: torch.Tensor, target: Any, variant: str) -> Any:
    if variant == "D_streamed":
        return runtime.build_mapped_cache_chunked(mapper, source, target,
            token_chunk_size=original.CHUNK_TOKENS, use_checkpoint=True)
    mode = "chunked" if variant == "C_chunked_old" else "layer_bmm" if variant == "E_layer_bmm_new" else "full"
    value = prediction(mapper, source, mode)
    if variant in {"A_full_old", "C_chunked_old"}:
        return original.cache_module.build_cache_from_content(value, target)
    if variant in {"B_full_new", "E_layer_bmm_new"}:
        return sliced_new_converter(value, target)
    raise ValueError("unknown cache crossing variant")


def cache_difference(left: Any, right: Any) -> dict[str, Any]:
    return {str(layer): {kind: difference(a, b, "cache") for kind, a, b in zip(("key", "value"), lpair, rpair, strict=True)}
            for layer, (lpair, rpair) in enumerate(zip(original.mapper_module.pairs(left), original.mapper_module.pairs(right), strict=True))}


@torch.no_grad()
def forward_crossing(mapper: Any, target: Any, captures: Any) -> list[dict[str, Any]]:
    result = []
    for context, capture in enumerate(captures):
        full = prediction(mapper, capture["source"], "full")
        chunked = prediction(mapper, capture["source"], "chunked")
        bmm = prediction(mapper, capture["source"], "layer_bmm")
        # A and B receive the exact same tensor here, so this comparison cannot
        # conflate mapper rounding with RoPE/cast/cache-construction differences.
        caches = {"A_full_old": original.cache_module.build_cache_from_content(full, target),
                  "B_full_new": sliced_new_converter(full, target),
                  "C_chunked_old": original.cache_module.build_cache_from_content(chunked, target),
                  "D_streamed": build_variant(mapper, capture["source"], target, "D_streamed"),
                  "E_layer_bmm_new": sliced_new_converter(bmm, target)}
        result.append({"context": context, "prefix_tokens": int(full.shape[1]),
            "pre_cast_fp32": {"chunked_vs_full": difference(chunked, full, "cache"),
                              "layer_bmm_vs_full": difference(bmm, full, "cache")},
            "prediction_cast_to_bf16": {"chunked_vs_full": difference(chunked.bfloat16(), full.bfloat16(), "cache"),
                                         "layer_bmm_vs_full": difference(bmm.bfloat16(), full.bfloat16(), "cache")},
            "bf16_cache": {f"{left}__versus__{right}": cache_difference(caches[left], caches[right]) for left, right in PAIRS},
            "devices": {name: [[str(k.device), str(v.device)] for k, v in original.mapper_module.pairs(cache)]
                        for name, cache in caches.items()}})
    return result


def serial_receiver_gradients(mapper: Any, target: Any, captures: Any, groups: Any, variant: str) -> dict[str, Any]:
    mapper.zero_grad(set_to_none=True)
    target_device = original.cache_module._model_input_device(target)
    totals = {"ce": 0.0, "hinge": 0.0}
    saved_logits = []
    for capture, questions in zip(captures, groups, strict=True):
        if len(questions) != 8:
            raise ValueError("crossing requires eight questions per context")
        for question in questions:
            cache = build_variant(mapper, capture["source"], target, variant)
            batch = {key: getattr(question, key).to(target_device) for key in ("input_ids", "attention_mask", "labels")}
            first = int(torch.nonzero((batch["labels"] != -100).any(dim=0))[0])
            mask = torch.cat((batch["attention_mask"].new_ones((1, capture["source"].shape[1])), batch["attention_mask"]), dim=-1)
            output = target(input_ids=batch["input_ids"], attention_mask=mask, past_key_values=cache,
                            use_cache=False, logits_to_keep=batch["input_ids"].shape[1] - first)
            logits = output.logits.float()
            labels = batch["labels"][:, first:].to(logits.device)
            if labels.tolist() != [[question.gold_token, 1]]:
                raise ValueError("tiny production answer/EOS labels differ")
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum") / 16
            hinge = torch.relu(1.0 - (logits[0, 0, question.gold_token]
                    - logits[0, 0, list(question.negative_tokens)].max())) / 8
            loss = 0.25 * (ce + 0.1 * hinge)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite crossing receiver loss")
            totals["ce"] += 0.25 * float(ce.detach())
            totals["hinge"] += 0.25 * float(hinge.detach())
            saved_logits.append(logits.detach().cpu())
            loss.backward()
            del cache, output, logits, loss, ce, hinge, batch, mask, labels
    norm = torch.nn.utils.clip_grad_norm_([mapper.down, mapper.up], 1.0, error_if_nonfinite=True)
    if not math.isfinite(float(norm)) or float(norm) <= 0:
        raise AssertionError("crossing receiver gradients must be finite and nonzero")
    gradients = {}
    for name in ("down", "up"):
        value = getattr(mapper, name).grad
        if value is None or not bool(torch.isfinite(value).all()):
            raise AssertionError("missing or nonfinite residual gradient")
        gradients[name] = value.detach().cpu().clone()
    if any(p.grad is not None for p in mapper.parameters() if not p.requires_grad):
        raise AssertionError("frozen mapper accumulated gradient")
    return {"metrics": {**totals, "loss": totals["ce"] + 0.1 * totals["hinge"], "gradient_norm": float(norm)},
            "gradients": gradients, "logits": torch.cat(saved_logits), "questions": len(saved_logits)}


def crossing(source: Any, target: Any, *, require_cuda: bool, progress: dict[str, Any],
             emit: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
    device = torch.device("cuda:0" if require_cuda else "cpu")
    before = {name: original.state_hash(model) for name, model in (("source", source), ("target", target))}
    placement = original.placement(target, require_cuda=require_cuda)
    progress["stage"] = "capture"
    captures, capture_reports = original.compare_captures(source, target)
    emit("capture", {"checks": capture_reports})
    progress["capture_checks"] = capture_reports
    progress["stage"] = "forward_crossing"
    initial_mapper = original.fresh_mapper(device)
    initial_hash = original.state_hash(initial_mapper)
    forward = forward_crossing(initial_mapper, target, captures)
    del initial_mapper
    emit("forward_crossing", {"contexts": forward})
    progress["forward_crossing"] = forward
    groups = original.question_groups()
    results = {}
    for variant in RECIPES:
        progress["stage"] = variant
        mapper = original.fresh_mapper(device)
        if original.state_hash(mapper) != initial_hash:
            raise AssertionError("initial mapper state differs between variants")
        values = serial_receiver_gradients(mapper, target, captures, groups, variant)
        if values["questions"] != 32 or original.state_hash(mapper) != initial_hash:
            raise AssertionError("crossing geometry or unchanged mapper state differs")
        results[variant] = values
        safe = {"metrics": values["metrics"], "questions": values["questions"],
                "clipped_gradient_sha256": {name: original.tensor_hash(value) for name, value in values["gradients"].items()},
                "logits_sha256": original.tensor_hash(values["logits"])}
        progress.setdefault("variant_metrics", {})[variant] = safe
        emit(variant, safe)
        del mapper
    comparisons = {}
    for left, right in PAIRS:
        a, b = results[left], results[right]
        comparisons[f"{left}__versus__{right}"] = {
            "clipped_gradients": {name: difference(a["gradients"][name], b["gradients"][name], "gradient") for name in ("down", "up")},
            "logits": difference(a["logits"], b["logits"], "logits"),
            "metrics": {key: difference(torch.tensor(a["metrics"][key], dtype=torch.float64),
                                         torch.tensor(b["metrics"][key], dtype=torch.float64), "metrics") for key in b["metrics"]}}
    emit("gradient_crossing", comparisons)
    after = {name: original.state_hash(model) for name, model in (("source", source), ("target", target))}
    if before != after or any(p.grad is not None for model in (source, target) for p in model.parameters()):
        raise AssertionError("frozen models changed or accumulated gradients")
    if original.placement(target, require_cuda=require_cuda) != placement:
        raise AssertionError("receiver placement changed")
    return {"contexts": 4, "questions_per_variant": 32, "supervised_tokens_per_variant": 64,
        "capture_checks": capture_reports, "forward_crossing": forward, "gradient_crossing": comparisons,
        "variant_metrics": {key: value["metrics"] for key, value in results.items()},
        "recipes": RECIPES, "initial_mapper_sha256": initial_hash,
        "receiver_modules": placement, "model_weight_dtype": str(next(target.parameters()).dtype),
        "cuda_sharding_verified": require_cuda, "frozen_model_gradients_absent": True,
        "frozen_models_sha256_before": before, "frozen_models_sha256_after": after,
        "ce_weight": 1.0, "hinge_weight": 0.1, "mse_weight": 0.0, "gradient_clip": 1.0,
        "equal_context_weight": 0.25, "target_use_cache": False,
        "tolerances_unchanged": original.TOLERANCES, "limitations": LIMITATIONS, **FLAGS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.is_initialized() or original.sha(Path("/etc/machine-id")) != original.MACHINE_SHA256:
        raise ValueError("original A100 host pre-CUDA admission required")
    leases = original.verify_leases(os.environ)
    output = original.validate_output(args.output)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0,1,2,3,4,5,6,7"):
        raise ValueError("physical CUDA numbering must be preserved")
    sources = source_index()
    if any(not Path(item["path"]).is_relative_to(original.ROOT) for item in sources.values()):
        raise ValueError("crossing source must originate in campaign root")
    versions = diagnostics.training.verify_runtime_versions()
    diagnostics.training.configure_numerical_policy()
    output.mkdir()
    original.write_new(output / "RESERVED.json", {"schema_version": SCHEMA, "status": "reserved", "started": time.time(),
        "machine_sha256": original.MACHINE_SHA256, "leases": leases, "source_sha256": sources,
        "runtime": versions, "tolerance_policy": original.TOLERANCES, "recipes": RECIPES, **FLAGS})
    progress: dict[str, Any] = {"stage": "model_load"}
    try:
        if torch.cuda.device_count() != 8 or any("A100" not in torch.cuda.get_device_name(i) for i in range(8)):
            raise ValueError("eight admitted A100 devices required")
        for gpu in range(8):
            torch.cuda.reset_peak_memory_stats(gpu)
        reports = output / "reports"
        reports.mkdir()

        def emit(name: str, record: dict[str, Any]) -> None:
            original.write_new(reports / f"{name}.json", {"schema_version": SCHEMA, "report": record, **FLAGS})

        source, target = original.tiny_models(cuda=True)
        result = crossing(source, target, require_cuda=True, progress=progress, emit=emit)
        for gpu in range(8):
            torch.cuda.synchronize(gpu)
        if source_index() != sources or original.verify_leases(os.environ) != leases:
            raise ValueError("crossing sources or inherited leases changed")
        result.update(schema_version=SCHEMA, status="diagnostic_complete", source_sha256=sources,
            reservation_sha256=original.sha(output / "RESERVED.json"), runtime=versions, finished=time.time(),
            report_sha256={path.name: original.sha(path) for path in sorted(reports.iterdir())},
            cuda_peak_memory={str(i): {"allocated_bytes": torch.cuda.max_memory_allocated(i),
                                       "reserved_bytes": torch.cuda.max_memory_reserved(i)} for i in range(8)})
        original.write_new(output / "RESULT.json", result)
        original.write_new(output / "DONE.json", {"schema_version": SCHEMA, "status": "diagnostic_complete",
            "diagnostics_completed": True, "result_sha256": original.sha(output / "RESULT.json"),
            "reservation_sha256": original.sha(output / "RESERVED.json"), "source_sha256": sources,
            "finished": time.time(), **FLAGS})
    except BaseException as exc:
        original.write_new(output / "PARTIAL.json", {"schema_version": SCHEMA, "progress": progress, **FLAGS})
        original.write_new(output / "FAILED.json", {"schema_version": SCHEMA, "status": "failed",
            "partial_sha256": original.sha(output / "PARTIAL.json"),
            "error_type": type(exc).__name__, "error_sha256": hashlib.sha256(str(exc).encode()).hexdigest(),
            "reservation_sha256": original.sha(output / "RESERVED.json"), "finished": time.time(), **FLAGS})
        raise


if __name__ == "__main__":
    main()
