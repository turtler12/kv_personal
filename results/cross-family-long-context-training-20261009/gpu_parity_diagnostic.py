#!/usr/bin/env python3
"""Tiny BF16 numerical diagnosis only; this cannot admit a capacity/training run.

Preserves the original smoke tolerances and reports all comparisons before any
conclusion. The serial full-mapper reference is the historical objective; the
batched variant is a sensitivity probe, not the historical training algorithm.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable

sys.dont_write_bytecode = True
import gpu_parity_smoke as original  # noqa: E402
import run_training as training  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

SCHEMA = "long-context-tiny-gpu-diagnostic/v1"
ORIGINAL_SMOKE_SHA256 = "a4ba35a735af48ed78bc6443ee23f07a3e7461474dd8428ddb1da6311ad3c354"
FLAGS = {"diagnostic_only": True, "parity_accepted": False, "capacity_verified": False,
         "scientific_quality_result": False, "no_public_checkpoint_loaded": True,
         "no_private_input_read": True}
LIMITATIONS = [
    "Tiny random models and short captures only; no public 72B capacity or quality evidence.",
    "Original elementwise and relative-L2 thresholds are reported without modification.",
    "Numerical failure is a recorded observation, never a successful parity admission.",
    "The historical objective uses serial questions; batched8 is an additional sensitivity probe.",
    "Graph reuse, cache flag, chunking/checkpointing and batching probes do not establish causality alone.",
]


def source_index() -> dict[str, dict[str, str]]:
    sources = original.source_index()
    for filename in (__file__, training.__file__):
        if not isinstance(filename, str):
            raise ValueError("diagnostic helper lacks concrete source origin")
        path = Path(filename).resolve()
        sources[path.name] = {"path": str(path), "sha256": original.sha(path)}
    if sources["gpu_parity_smoke.py"]["sha256"] != ORIGINAL_SMOKE_SHA256:
        raise ValueError("original failed smoke source must remain unchanged")
    return sources


def comparison(left: torch.Tensor, right: torch.Tensor, kind: str) -> dict[str, Any]:
    """Compute diagnostics before evaluating the immutable original thresholds."""
    if left.shape != right.shape:
        raise ValueError("comparison requires identical tensor shapes")
    a, b = left.detach().cpu().double(), right.detach().cpu().double()
    tolerance = dict(original.TOLERANCES[kind])
    record: dict[str, Any] = {"shape": list(a.shape), "elements": a.numel(), "tolerance": tolerance,
        "left_nonfinite": int((~torch.isfinite(a)).sum()), "right_nonfinite": int((~torch.isfinite(b)).sum())}
    if record["left_nonfinite"] or record["right_nonfinite"]:
        return {**record, "finite": False, "elementwise_passed": False,
                "relative_l2_passed": False, "original_thresholds_passed": False}
    error = a - b
    abs_error = error.abs()
    left_norm, right_norm = float(torch.linalg.vector_norm(a)), float(torch.linalg.vector_norm(b))
    error_norm = float(torch.linalg.vector_norm(error))
    relative = error_norm / max(right_norm, 1e-30)
    close = abs_error <= tolerance["atol"] + tolerance["rtol"] * b.abs()
    significant = (a.abs() > tolerance["atol"]) & (b.abs() > tolerance["atol"])
    cosine = float(torch.dot(a.flatten(), b.flatten()) / (left_norm * right_norm)) if left_norm and right_norm else None
    quantiles = torch.tensor([0.0, 0.5, 0.9, 0.99, 1.0], dtype=torch.float64)
    elementwise, l2 = bool(close.all()), relative <= tolerance["relative_l2"]
    return {**record, "finite": True, "max_abs_error": float(abs_error.max()),
        "mean_abs_error": float(abs_error.mean()), "rmse": float(error.square().mean().sqrt()),
        "left_l2_norm": left_norm, "reference_l2_norm": right_norm, "error_l2_norm": error_norm,
        "relative_l2_error": relative, "cosine_similarity": cosine,
        "max_relative_error_denominator_floor_1e_minus_30": float((abs_error / b.abs().clamp_min(1e-30)).max()),
        "reference_zero_elements": int((b == 0).sum()),
        "mismatched_elements": int((~close).sum()), "mismatch_fraction": float((~close).double().mean()),
        "sign_disagreements_above_atol": int((significant & (a.sign() != b.sign())).sum()),
        "near_zero_reference_mismatches": int(((~close) & (b.abs() <= tolerance["atol"])).sum()),
        "quantile_probabilities": quantiles.tolist(),
        "absolute_error_quantiles": torch.quantile(abs_error.flatten(), quantiles).tolist(),
        "absolute_reference_quantiles": torch.quantile(b.abs().flatten(), quantiles).tolist(),
        "elementwise_passed": elementwise, "relative_l2_passed": l2,
        "original_thresholds_passed": elementwise and l2}


def full_update(mapper: Any, target: Any, captures: Any, groups: Any,
                optimizer: Any, *, batched: bool, use_cache: bool) -> dict[str, float]:
    """Independent fresh full-mapper/cache graph; exact equal-context objective."""
    optimizer.zero_grad(set_to_none=True)
    device = mapper.weight.device
    target_device = original.cache_module._model_input_device(target)
    totals = {"ce": 0.0, "mse": 0.0, "hinge": 0.0}
    for capture, questions in zip(captures, groups, strict=True):
        prediction = mapper(capture["source"].to(device=device, dtype=torch.float32))
        mse = ((prediction - capture["target"].to(device=device, dtype=torch.float32)) / mapper.y_scale).square().mean()
        totals["mse"] += 0.25 * float(mse.detach())
        (0.25 * 0.05 * mse).backward()
        del prediction, mse
        batches = [questions] if batched else [[question] for question in questions]
        for selected in batches:
            # This repeats the full nonchunked mapper independently for each
            # forward; it does not use the streamed implementation or its cache.
            prediction = mapper(capture["source"].to(device=device, dtype=torch.float32))
            batch = {key: torch.cat([getattr(question, key) for question in selected]).to(target_device)
                     for key in ("input_ids", "attention_mask", "labels")}
            first = int(torch.nonzero((batch["labels"] != -100).any(dim=0))[0])
            cache = original.cache_module.build_cache_from_content(prediction, target, batch_size=len(selected))
            mask = torch.cat((batch["attention_mask"].new_ones((len(selected), prediction.shape[1])), batch["attention_mask"]), dim=-1)
            output = target(input_ids=batch["input_ids"], attention_mask=mask, past_key_values=cache,
                            use_cache=use_cache, logits_to_keep=batch["input_ids"].shape[1] - first)
            logits = output.logits.float()
            labels = batch["labels"][:, first:].to(logits.device)
            ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), reduction="sum") / 16
            hinges = [torch.relu(1.0 - (logits[index, 0, question.gold_token]
                       - logits[index, 0, list(question.negative_tokens)].max()))
                      for index, question in enumerate(selected)]
            hinge = torch.stack(hinges).sum() / 8
            loss = 0.25 * (ce.to(device) + 0.1 * hinge.to(device))
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite independent full objective")
            totals["ce"] += 0.25 * float(ce.detach())
            totals["hinge"] += 0.25 * float(hinge.detach())
            loss.backward()
            del output, cache, logits, labels, loss, ce, hinge, hinges, prediction, batch, mask
    norm = torch.nn.utils.clip_grad_norm_([mapper.down, mapper.up], 1.0, error_if_nonfinite=True)
    optimizer.step()
    return {**totals, "gradient_norm": float(norm),
            "loss": totals["ce"] + 0.05 * totals["mse"] + 0.1 * totals["hinge"]}


def mse_gradients(captures: Any, device: torch.device, *, streamed: bool) -> dict[str, Any]:
    mapper = original.fresh_mapper(device)
    mean = 0.0
    for capture in captures:
        if streamed:
            result = original.streamed_mapper.backward_global_cache_mse(mapper, [capture],
                token_chunk_size=original.CHUNK_TOKENS, loss_coefficient=0.25 * 0.05, use_checkpoint=True)
            mean += 0.25 * result.mean
        else:
            prediction = mapper(capture["source"].to(device=device, dtype=torch.float32))
            loss = ((prediction - capture["target"].to(device=device, dtype=torch.float32)) / mapper.y_scale).square().mean()
            mean += 0.25 * float(loss.detach())
            (0.25 * 0.05 * loss).backward()
            del prediction, loss
    gradients = {}
    for name in ("down", "up"):
        parameter = getattr(mapper, name)
        if parameter.grad is None:
            raise AssertionError("MSE diagnostic gradient missing")
        gradients[name] = parameter.grad.detach().cpu().clone()
    return {"mean": mean, "gradients": gradients}


def compare_variants(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    return {
        "metrics": {key: comparison(torch.tensor(left["metrics"][key], dtype=torch.float64),
                                     torch.tensor(right["metrics"][key], dtype=torch.float64), "metrics")
                    for key in right["metrics"]},
        "clipped_gradients": {name: comparison(left["gradients"][name], right["gradients"][name], "gradient")
                              for name in ("down", "up")},
        "adamw_deltas": {name: comparison(left["deltas"][name], right["deltas"][name], "update")
                         for name in ("down", "up")},
        "gradient_by_layer": {name: [comparison(a, b, "gradient")
            for a, b in zip(left["gradients"][name], right["gradients"][name], strict=True)] for name in ("down", "up")},
    }


def all_thresholds_passed(value: Any) -> bool:
    if isinstance(value, dict):
        if "original_thresholds_passed" in value:
            return value["original_thresholds_passed"] is True
        return all(all_thresholds_passed(item) for item in value.values())
    if isinstance(value, list):
        return all(all_thresholds_passed(item) for item in value)
    raise ValueError("unexpected comparison tree")


def original_checks_passed(record: dict[str, Any]) -> bool:
    # Per-layer thresholds are supplemental; the original smoke checks whole
    # gradients and updates, so do not silently make its criterion stricter.
    return all_thresholds_passed({key: record[key] for key in ("metrics", "clipped_gradients", "adamw_deltas")})


def diagnose(source: Any, target: Any, *, require_cuda: bool,
             progress: dict[str, Any], emit: Callable[[str, dict[str, Any]], None]) -> dict[str, Any]:
    device = torch.device("cuda:0" if require_cuda else "cpu")
    progress["stage"] = "capture"
    before = {"source": original.state_hash(source), "target": original.state_hash(target)}
    placement = original.placement(target, require_cuda=require_cuda)
    captures, capture_reports = original.compare_captures(source, target)
    progress["capture_checks"] = capture_reports
    emit("capture", {"checks": capture_reports})
    groups = original.question_groups()
    variants: dict[str, dict[str, Any]] = {}
    recipes = {
        "reused_full_serial": {"implementation": "unchanged gpu_parity_smoke.reference_update", "use_cache": True},
        "fresh_full_serial": {"implementation": "independent full mapper per question", "use_cache": True},
        "fresh_full_serial_no_cache": {"implementation": "independent full mapper per question", "use_cache": False},
        "streamed_checkpoint": {"implementation": "unchanged streamed runtime", "use_cache": False, "checkpoint": True},
        "streamed_no_checkpoint": {"implementation": "unchanged streamed runtime", "use_cache": False, "checkpoint": False},
        "fresh_full_batched8": {"implementation": "independent full mapper; batched sensitivity probe", "use_cache": True},
    }
    for name, recipe in recipes.items():
        progress["stage"] = name
        mapper = original.fresh_mapper(device)
        initial = {key: value.detach().cpu().clone() for key, value in mapper.state_dict().items()}
        optimizer = original.RecordingAdamW([mapper.down, mapper.up], **original.OPTIMIZER)
        if name == "reused_full_serial":
            metrics = original.reference_update(mapper, target, captures, groups, optimizer)
        elif name.startswith("streamed_"):
            metrics = asdict(original.runtime.streamed_four_context_update(mapper, target, captures, groups, optimizer,
                token_chunk_size=original.CHUNK_TOKENS, use_checkpoint=recipe["checkpoint"]))
            metrics = {key: metrics[key] for key in ("ce", "mse", "hinge", "loss", "gradient_norm")}
        else:
            metrics = full_update(mapper, target, captures, groups, optimizer,
                                 batched=name == "fresh_full_batched8", use_cache=recipe["use_cache"])
        if any(not math.isfinite(value) for value in metrics.values()):
            raise FloatingPointError("nonfinite diagnostic metric")
        gradients = dict(zip(("down", "up"), optimizer.recorded_gradients, strict=True))
        deltas = {key: getattr(mapper, key).detach().cpu() - initial[key] for key in ("down", "up")}
        if any(not torch.equal(value.detach().cpu(), initial[key]) for key, value in mapper.state_dict().items()
               if key not in {"down", "up"}):
            raise AssertionError("frozen mapper state changed")
        variants[name] = {"metrics": metrics, "gradients": gradients, "deltas": deltas}
        safe = {"recipe": recipe, "metrics": metrics, "initial_mapper_sha256": {
            key: original.tensor_hash(value) for key, value in initial.items()},
            "clipped_gradient_sha256": {key: original.tensor_hash(value) for key, value in gradients.items()},
            "adamw_delta_sha256": {key: original.tensor_hash(value) for key, value in deltas.items()}}
        progress.setdefault("variants", {})[name] = safe
        emit(name, safe)
        del mapper, optimizer, initial
    pairs = [
        ("streamed_checkpoint", "reused_full_serial"),
        ("streamed_checkpoint", "fresh_full_serial"),
        ("fresh_full_serial", "reused_full_serial"),
        ("fresh_full_serial_no_cache", "fresh_full_serial"),
        ("streamed_checkpoint", "fresh_full_serial_no_cache"),
        ("streamed_no_checkpoint", "streamed_checkpoint"),
        ("fresh_full_batched8", "reused_full_serial"),
    ]
    comparisons = {}
    for left, right in pairs:
        name = f"{left}__versus__{right}"
        value = compare_variants(variants[left], variants[right])
        comparisons[name] = value
        emit(name, value)
    progress["comparisons"] = comparisons
    progress["stage"] = "normalized_mse_only"
    full_mse = mse_gradients(captures, device, streamed=False)
    streamed_mse = mse_gradients(captures, device, streamed=True)
    mse = {"coefficient": 0.05, "equal_context_weight": 0.25,
           "full_mean": full_mse["mean"], "streamed_mean": streamed_mse["mean"],
           "unclipped_gradients": {name: comparison(streamed_mse["gradients"][name], full_mse["gradients"][name], "gradient")
                                   for name in ("down", "up")}}
    emit("normalized_mse_only", mse)
    after = {"source": original.state_hash(source), "target": original.state_hash(target)}
    if after != before or any(parameter.grad is not None for model in (source, target) for parameter in model.parameters()):
        raise AssertionError("frozen model state or gradients changed")
    if original.placement(target, require_cuda=require_cuda) != placement:
        raise AssertionError("receiver placement changed")
    return {"contexts": 4, "questions": 32, "supervised_tokens": 64,
        "prefix_tokens": list(original.CONTEXT_TOKENS), "head_dim": 128, "source_layers": 3, "target_layers": 2,
        "model_weight_dtype": str(next(target.parameters()).dtype), "cuda_sharding_verified": require_cuda,
        "recipes": recipes, "variant_metrics": {name: value["metrics"] for name, value in variants.items()},
        "capture_checks": capture_reports, "comparisons": comparisons, "normalized_mse_only": mse,
        "unchanged_original_comparison_passed": original_checks_passed(comparisons[pairs[0][0] + "__versus__" + pairs[0][1]]),
        "fresh_full_comparison_passed": original_checks_passed(comparisons[pairs[1][0] + "__versus__" + pairs[1][1]]),
        "frozen_models_sha256_before": before, "frozen_models_sha256_after": after,
        "frozen_model_gradients_absent": True, "receiver_modules": placement,
        "optimizer": original.OPTIMIZER, "gradient_clip": 1.0, "tolerances_unchanged": original.TOLERANCES,
        "limitations": LIMITATIONS, **FLAGS}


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
        raise ValueError("diagnostic sources must originate in campaign root")
    versions = training.verify_runtime_versions()
    training.configure_numerical_policy()
    output.mkdir()
    original.write_new(output / "RESERVED.json", {"schema_version": SCHEMA, "status": "reserved", "started": time.time(),
        "machine_sha256": original.MACHINE_SHA256, "leases": leases, "source_sha256": sources,
        "runtime": versions, "tolerance_policy": original.TOLERANCES, **FLAGS})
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
        result = diagnose(source, target, require_cuda=True, progress=progress, emit=emit)
        for gpu in range(8):
            torch.cuda.synchronize(gpu)
        if source_index() != sources or original.verify_leases(os.environ) != leases:
            raise ValueError("diagnostic source or inherited leases changed")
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
