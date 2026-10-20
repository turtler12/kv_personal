#!/usr/bin/env python3
"""Evaluate a rollout-trained direct residual on held-out Instruct -> Coder lookup tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

import torch

from run_instruct_coder_lookup import (
    SOURCE_ID,
    SOURCE_REV,
    TARGET_ID,
    TARGET_REV,
    choose,
    consume_suffix,
    emit,
    label_token_ids,
    make_cases,
    percentile,
    prefill,
    timed,
)
from router.research.real_kv_transfer.cache_adapter import (
    create_cache,
    is_dynamic_cache,
    to_legacy_cache,
)
from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer.modeling import PinnedCheckpoint, QwenRotaryAdapter, load_pinned_checkpoint
from router.research.real_kv_transfer.residual_rollout import (
    _apply_residual_to_base,
    _direct_cache,
    load_residual_for_inference,
)


def moved_cache(cache: object, device: str) -> tuple[CacheLayer, ...]:
    return tuple(
        CacheLayer(keys=key.to(device), values=value.to(device))
        for key, value in to_legacy_cache(cache)
    )


def clone_cache(cache: object) -> object:
    return create_cache(
        tuple(
            (key.detach().clone(), value.detach().clone())
            for key, value in to_legacy_cache(cache)
        ),
        dynamic=is_dynamic_cache(cache),
    )


def as_model_cache(layers: tuple[CacheLayer, ...], *, dynamic: bool) -> object:
    return create_cache(tuple((layer.keys, layer.values) for layer in layers), dynamic=dynamic)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--eval-count", type=int, default=12)
    parser.add_argument("--records", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--scales", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    common = {
        "cache_dir": args.cache_dir,
        "torch_dtype": "bfloat16",
        "local_files_only": True,
        "extra_model_kwargs": {"attn_implementation": "sdpa", "low_cpu_mem_usage": True},
    }
    source_pin = PinnedCheckpoint(SOURCE_ID, SOURCE_REV, 48, 4, 128, 10_000_000.0, 262_144)
    target_pin = PinnedCheckpoint(TARGET_ID, TARGET_REV, 48, 4, 128, 10_000_000.0, 262_144)
    emit("loading source and target for residual lookup evaluation")
    source = load_pinned_checkpoint(source_pin, **common, device_map={"": 0})
    target = load_pinned_checkpoint(target_pin, **common, device_map={"": 1})
    source.model.eval()
    target.model.eval()
    target_rope = QwenRotaryAdapter(target.model)
    residual, metadata = load_residual_for_inference(
        args.checkpoint,
        torch=torch,
        device="cuda:1",
        dtype=torch.float32,
        base_mode="direct",
        feature_mode="base",
        residual_scale=1.0,
    )

    cases = make_cases(args.eval_count, args.records, args.seed)
    (args.output / "cases.json").write_text(json.dumps(cases, indent=2, sort_keys=True) + "\n")
    labels = label_token_ids(target.tokenizer)
    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for index, case in enumerate(cases):
            emit(f"evaluating {case['case_id']}", index, len(cases))
            source_prefix = source.tokenizer(case["prefix"], return_tensors="pt", add_special_tokens=True).input_ids
            target_prefix = target.tokenizer(case["prefix"], return_tensors="pt", add_special_tokens=True).input_ids
            if not torch.equal(source_prefix, target_prefix):
                raise RuntimeError("prefix token IDs differ")
            source_prefix = source_prefix.to("cuda:0")
            target_prefix = target_prefix.to("cuda:1")
            suffix = target.tokenizer(case["suffix"], return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:1")
            source_out, source_prefill_ms = timed(lambda: prefill(source.model, source_prefix))
            target_out, target_prefill_ms = timed(lambda: prefill(target.model, target_prefix))
            native_out, native_suffix_ms = timed(
                lambda: consume_suffix(
                    target.model,
                    suffix,
                    clone_cache(target_out.past_key_values),
                    int(target_prefix.shape[1]),
                )
            )
            native_label, native_scores = choose(native_out.logits[0, -1], labels)
            base, transfer_ms = timed(lambda: _direct_cache(moved_cache(source_out.past_key_values, "cuda:1"), 48))
            positions = torch.arange(int(target_prefix.shape[1]), device="cuda:1", dtype=torch.long)
            variants: dict[str, object] = {}
            for scale in args.scales:
                residual.scale = float(scale)
                adapted, adapter_ms = timed(
                    lambda: _apply_residual_to_base(
                        base,
                        residual,
                        positions=positions,
                        base_mode="direct",
                        source_rope=target_rope,
                        target_rope=target_rope,
                    )
                )
                candidate_out, suffix_ms = timed(
                    lambda adapted=adapted: consume_suffix(
                        target.model,
                        suffix,
                        as_model_cache(adapted, dynamic=is_dynamic_cache(target_out.past_key_values)),
                        int(target_prefix.shape[1]),
                    )
                )
                label, scores = choose(candidate_out.logits[0, -1], labels)
                variants[str(scale)] = {
                    "label": label,
                    "scores": scores,
                    "correct": label == str(case["gold_label"]),
                    "native_agree": label == native_label,
                    "adapter_ms": adapter_ms,
                    "suffix_ms": suffix_ms,
                    "sunk_source_ms": transfer_ms + adapter_ms + suffix_ms,
                    "full_ms": source_prefill_ms + transfer_ms + adapter_ms + suffix_ms,
                }
            row = {
                "case_id": case["case_id"],
                "gold_label": case["gold_label"],
                "native_label": native_label,
                "native_scores": native_scores,
                "native_correct": native_label == str(case["gold_label"]),
                "prefix_tokens": int(target_prefix.shape[1]),
                "suffix_tokens": int(suffix.shape[1]),
                "source_prefill_ms": source_prefill_ms,
                "target_prefill_ms": target_prefill_ms,
                "native_suffix_ms": native_suffix_ms,
                "native_total_ms": target_prefill_ms + native_suffix_ms,
                "transfer_ms": transfer_ms,
                "variants": variants,
            }
            rows.append(row)
            with (args.output / "rows.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

    measured = rows[1:] if len(rows) > 1 else rows
    native_times = [float(row["native_total_ms"]) for row in measured]
    variant_summary: dict[str, object] = {}
    for scale in args.scales:
        key = str(scale)
        sunk = [float(row["variants"][key]["sunk_source_ms"]) for row in measured]  # type: ignore[index]
        full = [float(row["variants"][key]["full_ms"]) for row in measured]  # type: ignore[index]
        variant_summary[key] = {
            "accuracy": sum(bool(row["variants"][key]["correct"]) for row in rows) / len(rows),  # type: ignore[index]
            "native_agreement": sum(bool(row["variants"][key]["native_agree"]) for row in rows) / len(rows),  # type: ignore[index]
            "sunk_source_p50_ms": statistics.median(sunk),
            "sunk_source_p95_ms": percentile(sunk, 0.95),
            "full_p50_ms": statistics.median(full),
            "full_p95_ms": percentile(full, 0.95),
            "sunk_source_p50_speedup": statistics.median(native_times) / statistics.median(sunk),
            "full_p50_speedup": statistics.median(native_times) / statistics.median(full),
        }
    summary = {
        "schema_version": "instruct-coder-residual-lookup/v1",
        "status": "completed",
        "source": {"model_id": SOURCE_ID, "revision": SOURCE_REV},
        "target": {"model_id": TARGET_ID, "revision": TARGET_REV},
        "repo_head": subprocess.check_output(["git", "-C", args.repo, "rev-parse", "HEAD"], text=True).strip(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest(args.checkpoint),
        "checkpoint_metadata": metadata,
        "case_count": len(rows),
        "native_accuracy": sum(bool(row["native_correct"]) for row in rows) / len(rows),
        "native_p50_ms": statistics.median(native_times),
        "native_p95_ms": percentile(native_times, 0.95),
        "variants": variant_summary,
        "rows": rows,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
