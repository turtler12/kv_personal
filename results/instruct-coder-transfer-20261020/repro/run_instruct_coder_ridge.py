#!/usr/bin/env python3
"""Fit a same-layer ridge map for Qwen3-30B Instruct -> Coder and evaluate lookup."""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from run_instruct_coder_lookup import (
    LABELS,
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
    sync,
    timed,
)
from router.research.real_kv_transfer.cache_adapter import create_cache, is_dynamic_cache, to_legacy_cache
from router.research.real_kv_transfer.layer_selection import LayerPairScore
from router.research.real_kv_transfer.mapper import (
    fit_transfer_map,
    map_source_cache_to_target_cache,
    save_mapper_artifact,
)
from router.research.real_kv_transfer.modeling import (
    PinnedCheckpoint,
    QwenRotaryAdapter,
    load_pinned_checkpoint,
)


def calibration_texts(count: int) -> list[str]:
    templates = [
        "Repository module {i} parses request metadata, validates normalized paths, checks capability scopes, and records an immutable audit event. The implementation must preserve valid nested paths while rejecting absolute and parent-directory traversal. ",
        "Python service {i} processes queues, retries transient failures with bounded exponential backoff, and emits structured metrics for accepted, rejected, and delayed work. Zero is a valid numeric value and must not be removed by truthiness checks. ",
        "Code review {i} requires a minimal patch, focused regression tests, explicit error handling, deterministic output, and no unrelated refactoring. Security-sensitive transformations must occur before validation decisions. ",
        "Operational record {i} maps services to queues, owners, verification codes, deployment revisions, and incident counts. Every value is authoritative for the bounded lookup task and should remain distinguishable from neighboring records. ",
    ]
    rows: list[str] = []
    for index in range(count):
        base = templates[index % len(templates)].format(i=index)
        rows.append((base * 12) + f" Final calibration identifier CAL-{index:03d}.")
    return rows


def clone_native(cache: object) -> object:
    pairs = tuple((key.detach().clone(), value.detach().clone()) for key, value in to_legacy_cache(cache))
    return create_cache(pairs, dynamic=is_dynamic_cache(cache))


def content_capture(
    model: Any,
    tokenizer: Any,
    rope: QwenRotaryAdapter,
    text: str,
    *,
    device: str,
    length: int,
    stride: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    ids = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=length,
    ).input_ids
    if ids.shape[1] != length:
        raise RuntimeError(f"calibration text produced {ids.shape[1]} tokens, expected {length}")
    ids = ids.to(device)
    out = prefill(model, ids)
    positions = torch.arange(length, device=device, dtype=torch.long)
    keys: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    for layer_index, (key, value) in enumerate(to_legacy_cache(out.past_key_values)):
        content_key = rope.strip_keys(key.float(), positions, layer_index)
        keys.append(content_key[:, :, ::stride, :].cpu().contiguous())
        values.append(value.float()[:, :, ::stride, :].cpu().contiguous())
    del out, ids
    return keys, values


def stack_captures(captures: list[tuple[list[torch.Tensor], list[torch.Tensor]]]) -> tuple[torch.Tensor, torch.Tensor]:
    layer_count = len(captures[0][0])
    keys = torch.stack(
        [torch.cat([capture[0][layer] for capture in captures], dim=0) for layer in range(layer_count)],
        dim=0,
    )
    values = torch.stack(
        [torch.cat([capture[1][layer] for capture in captures], dim=0) for layer in range(layer_count)],
        dim=0,
    )
    return keys, values


def source_content_on_target(
    source_cache: object,
    target_cache: object,
    source_rope: QwenRotaryAdapter,
    positions: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    target_pairs = to_legacy_cache(target_cache)
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_index, ((source_key, source_value), (target_key, target_value)) in enumerate(
        zip(to_legacy_cache(source_cache), target_pairs, strict=True)
    ):
        content_key = source_rope.strip_keys(source_key.float(), positions.to(source_key.device), layer_index)
        pairs.append(
            (
                content_key.to(device=target_key.device, dtype=torch.float32),
                source_value.to(device=target_value.device, dtype=torch.float32),
            )
        )
    return tuple(pairs)


def mapped_cache(
    source_cache: object,
    target_cache: object,
    artifact: Any,
    source_rope: QwenRotaryAdapter,
    target_rope: QwenRotaryAdapter,
    prefix_len: int,
) -> object:
    positions_source = torch.arange(prefix_len, device="cuda:0", dtype=torch.long)
    content = source_content_on_target(source_cache, target_cache, source_rope, positions_source)
    positions_target = torch.arange(prefix_len, device="cuda:1", dtype=torch.long)
    mapped = map_source_cache_to_target_cache(
        content,
        artifact,
        positions=positions_target,
        source_rope=None,
        target_rope=target_rope,
    )
    target_dynamic = is_dynamic_cache(target_cache)
    return create_cache(
        tuple((layer.keys.to(dtype=torch.bfloat16), layer.values.to(dtype=torch.bfloat16)) for layer in mapped),
        dynamic=target_dynamic,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--calibration-count", type=int, default=12)
    parser.add_argument("--calibration-length", type=int, default=128)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--eval-count", type=int, default=12)
    parser.add_argument("--records", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261021)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    common = {
        "cache_dir": args.cache_dir,
        "torch_dtype": "bfloat16",
        "local_files_only": True,
        "extra_model_kwargs": {"attn_implementation": "sdpa", "low_cpu_mem_usage": True},
    }
    source_pin = PinnedCheckpoint(SOURCE_ID, SOURCE_REV, 48, 4, 128, 10_000_000.0, 262_144)
    target_pin = PinnedCheckpoint(TARGET_ID, TARGET_REV, 48, 4, 128, 10_000_000.0, 262_144)
    emit("loading source and target for ridge fit")
    source = load_pinned_checkpoint(source_pin, **common, device_map={"": 0})
    target = load_pinned_checkpoint(target_pin, **common, device_map={"": 1})
    source.model.eval()
    target.model.eval()
    source_rope = QwenRotaryAdapter(source.model)
    target_rope = QwenRotaryAdapter(target.model)

    texts = calibration_texts(args.calibration_count)
    source_captures = []
    target_captures = []
    with torch.inference_mode():
        for index, text in enumerate(texts):
            emit(f"capturing calibration {index + 1}/{len(texts)}", index, len(texts))
            source_captures.append(
                content_capture(
                    source.model,
                    source.tokenizer,
                    source_rope,
                    text,
                    device="cuda:0",
                    length=args.calibration_length,
                    stride=args.stride,
                )
            )
            target_captures.append(
                content_capture(
                    target.model,
                    target.tokenizer,
                    target_rope,
                    text,
                    device="cuda:1",
                    length=args.calibration_length,
                    stride=args.stride,
                )
            )

    emit("stacking captures and fitting diagonal ridge mapper")
    source_keys, source_values = stack_captures(source_captures)
    target_keys, target_values = stack_captures(target_captures)
    del source_captures, target_captures
    source_keys = source_keys.to("cuda:1")
    source_values = source_values.to("cuda:1")
    target_keys = target_keys.to("cuda:1")
    target_values = target_values.to("cuda:1")
    layer_scores = tuple(
        LayerPairScore(layer, layer, 1.0, 1.0, 1.0) for layer in range(48)
    )
    fit_started = time.perf_counter()
    artifact = fit_transfer_map(
        source_keys,
        source_values,
        target_keys,
        target_values,
        layer_scores=layer_scores,
        k=1,
        ridge_lambda=1.0,
        solve_dtype="float64",
        standardize=True,
        source_model_id=SOURCE_ID,
        source_revision=SOURCE_REV,
        target_model_id=TARGET_ID,
        target_revision=TARGET_REV,
    )
    sync()
    fit_seconds = time.perf_counter() - fit_started
    mapper_path = output / "mapper-k1.safetensors"
    save_mapper_artifact(artifact, mapper_path)
    del source_keys, source_values, target_keys, target_values
    torch.cuda.empty_cache()

    cases = make_cases(args.eval_count, args.records, args.seed)
    (output / "cases.json").write_text(json.dumps(cases, indent=2, sort_keys=True) + "\n")
    labels = label_token_ids(target.tokenizer)
    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for index, case in enumerate(cases):
            emit(f"evaluating {case['case_id']}", index, len(cases))
            source_prefix = source.tokenizer(case["prefix"], return_tensors="pt", add_special_tokens=True).input_ids
            target_prefix = target.tokenizer(case["prefix"], return_tensors="pt", add_special_tokens=True).input_ids
            if not torch.equal(source_prefix, target_prefix):
                raise RuntimeError("prefix token IDs differ")
            suffix = target.tokenizer(case["suffix"], return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:1")
            source_prefix = source_prefix.to("cuda:0")
            target_prefix = target_prefix.to("cuda:1")
            source_out, source_prefill_ms = timed(lambda: prefill(source.model, source_prefix))
            target_out, target_prefill_ms = timed(lambda: prefill(target.model, target_prefix))
            mapped, mapping_ms = timed(
                lambda: mapped_cache(
                    source_out.past_key_values,
                    target_out.past_key_values,
                    artifact,
                    source_rope,
                    target_rope,
                    int(target_prefix.shape[1]),
                )
            )
            native_out, native_suffix_ms = timed(
                lambda: consume_suffix(
                    target.model,
                    suffix,
                    clone_native(target_out.past_key_values),
                    int(target_prefix.shape[1]),
                )
            )
            mapped_out, mapped_suffix_ms = timed(
                lambda: consume_suffix(
                    target.model, suffix, mapped, int(target_prefix.shape[1])
                )
            )
            native_label, native_scores = choose(native_out.logits[0, -1], labels)
            mapped_label, mapped_scores = choose(mapped_out.logits[0, -1], labels)
            gold = str(case["gold_label"])
            row = {
                "case_id": case["case_id"],
                "gold_label": gold,
                "native_label": native_label,
                "mapped_label": mapped_label,
                "native_correct": native_label == gold,
                "mapped_correct": mapped_label == gold,
                "mapped_native_agree": mapped_label == native_label,
                "prefix_tokens": int(target_prefix.shape[1]),
                "suffix_tokens": int(suffix.shape[1]),
                "source_prefill_ms": source_prefill_ms,
                "target_prefill_ms": target_prefill_ms,
                "mapping_ms": mapping_ms,
                "native_suffix_ms": native_suffix_ms,
                "mapped_suffix_ms": mapped_suffix_ms,
                "native_total_ms": target_prefill_ms + native_suffix_ms,
                "mapped_sunk_source_ms": mapping_ms + mapped_suffix_ms,
                "mapped_full_ms": source_prefill_ms + mapping_ms + mapped_suffix_ms,
                "native_scores": native_scores,
                "mapped_scores": mapped_scores,
            }
            rows.append(row)
            with (output / "rows.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

    measured = rows[1:] if len(rows) > 1 else rows
    native_times = [float(row["native_total_ms"]) for row in measured]
    sunk_times = [float(row["mapped_sunk_source_ms"]) for row in measured]
    full_times = [float(row["mapped_full_ms"]) for row in measured]
    summary = {
        "schema_version": "instruct-coder-ridge-lookup/v1",
        "status": "completed",
        "source": {"model_id": SOURCE_ID, "revision": SOURCE_REV},
        "target": {"model_id": TARGET_ID, "revision": TARGET_REV},
        "repo_head": subprocess.check_output(["git", "-C", args.repo, "rev-parse", "HEAD"], text=True).strip(),
        "calibration_count": args.calibration_count,
        "calibration_length": args.calibration_length,
        "capture_stride": args.stride,
        "fit_seconds": fit_seconds,
        "mapper_path": str(mapper_path),
        "mapper_digest": artifact.digest(),
        "case_count": len(rows),
        "native_accuracy": sum(bool(row["native_correct"]) for row in rows) / len(rows),
        "mapped_accuracy": sum(bool(row["mapped_correct"]) for row in rows) / len(rows),
        "mapped_native_agreement": sum(bool(row["mapped_native_agree"]) for row in rows) / len(rows),
        "native_p50_ms": statistics.median(native_times),
        "native_p95_ms": percentile(native_times, 0.95),
        "mapped_sunk_source_p50_ms": statistics.median(sunk_times),
        "mapped_sunk_source_p95_ms": percentile(sunk_times, 0.95),
        "mapped_full_p50_ms": statistics.median(full_times),
        "mapped_full_p95_ms": percentile(full_times, 0.95),
        "sunk_source_p50_speedup": statistics.median(native_times) / statistics.median(sunk_times),
        "full_p50_speedup": statistics.median(native_times) / statistics.median(full_times),
        "mean_mapping_ms": statistics.mean(float(row["mapping_ms"]) for row in measured),
        "rows": rows,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    emit("ridge lookup benchmark completed")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
