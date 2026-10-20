#!/usr/bin/env python3
"""Task-shaped Qwen3-30B Instruct -> Coder direct-cache lookup benchmark."""
from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from router.research.real_kv_transfer.cache_adapter import create_cache, is_dynamic_cache, to_legacy_cache
from router.research.real_kv_transfer.modeling import PinnedCheckpoint, load_pinned_checkpoint

SOURCE_ID = "Qwen/Qwen3-30B-A3B-Instruct-2507"
SOURCE_REV = "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"
TARGET_ID = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
TARGET_REV = "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"
LABELS = tuple("ABCDEFGH")


def emit(message: str, current: int | None = None, total: int | None = None) -> None:
    payload: dict[str, object] = {"message": message}
    if current is not None and total is not None:
        payload.update({"current": current, "total": total, "unit": "cases"})
    else:
        payload["kind"] = "checkpoint"
    print(f"JCODE_PROGRESS {json.dumps(payload)}", flush=True)


def sync() -> None:
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)


def timed(callable_obj: Any) -> tuple[Any, float]:
    sync()
    started = time.perf_counter()
    result = callable_obj()
    sync()
    return result, (time.perf_counter() - started) * 1000.0


def clone_to_target(cache: object, target_like: object) -> object:
    source_pairs = to_legacy_cache(cache)
    target_pairs = to_legacy_cache(target_like)
    if len(source_pairs) != len(target_pairs):
        raise RuntimeError("cache layer counts differ")
    pairs = tuple(
        (
            source_k.detach().to(device=target_k.device, dtype=target_k.dtype).clone(),
            source_v.detach().to(device=target_v.device, dtype=target_v.dtype).clone(),
        )
        for (source_k, source_v), (target_k, target_v) in zip(source_pairs, target_pairs, strict=True)
    )
    return create_cache(pairs, dynamic=is_dynamic_cache(target_like))


def clone_native(cache: object) -> object:
    pairs = tuple((key.detach().clone(), value.detach().clone()) for key, value in to_legacy_cache(cache))
    return create_cache(pairs, dynamic=is_dynamic_cache(cache))


def prefill(model: Any, ids: torch.Tensor) -> Any:
    positions = torch.arange(ids.shape[1], device=ids.device, dtype=torch.long)
    return model(
        input_ids=ids,
        use_cache=True,
        position_ids=positions.unsqueeze(0),
        cache_position=positions,
    )


def consume_suffix(model: Any, suffix: torch.Tensor, cache: object, prefix_len: int) -> Any:
    positions = torch.arange(prefix_len, prefix_len + suffix.shape[1], device=suffix.device, dtype=torch.long)
    return model(
        input_ids=suffix,
        past_key_values=cache,
        use_cache=True,
        position_ids=positions.unsqueeze(0),
        cache_position=positions,
    )


def make_cases(count: int, records: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    cases: list[dict[str, object]] = []
    for case_index in range(count):
        values = rng.sample(range(1000, 9999), records)
        names = [f"artifact_{case_index:02d}_{index:03d}" for index in range(records)]
        query_index = rng.randrange(records)
        distractor_indexes = rng.sample([i for i in range(records) if i != query_index], 7)
        option_indexes = distractor_indexes + [query_index]
        rng.shuffle(option_indexes)
        gold = option_indexes.index(query_index)
        prefix = (
            "Repository evidence ledger. Treat every following record as authoritative.\n"
            + "\n".join(f"{name} has verification code {value}." for name, value in zip(names, values, strict=True))
            + "\n"
        )
        options = "\n".join(
            f"{LABELS[label_index]}. {values[record_index]}"
            for label_index, record_index in enumerate(option_indexes)
        )
        suffix = (
            f"Question: What is the verification code for {names[query_index]}?\n"
            f"{options}\nAnswer with exactly one letter from A through H. Answer:"
        )
        cases.append(
            {
                "case_id": f"lookup-{case_index:03d}",
                "prefix": prefix,
                "suffix": suffix,
                "gold_label": LABELS[gold],
                "gold_value": values[query_index],
            }
        )
    return cases


def label_token_ids(tokenizer: Any) -> dict[str, int]:
    output: dict[str, int] = {}
    for label in LABELS:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) != 1:
            raise RuntimeError(f"label {label!r} is not one token: {ids}")
        output[label] = ids[0]
    return output


def choose(logits: torch.Tensor, label_ids: dict[str, int]) -> tuple[str, dict[str, float]]:
    scores = {label: float(logits[token_id].float().item()) for label, token_id in label_ids.items()}
    return max(scores, key=scores.get), scores


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo", required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--records", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261020)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cases = make_cases(args.count, args.records, args.seed)
    (output / "cases.json").write_text(json.dumps(cases, indent=2, sort_keys=True) + "\n")

    common = {
        "cache_dir": args.cache_dir,
        "torch_dtype": "bfloat16",
        "local_files_only": True,
        "extra_model_kwargs": {"attn_implementation": "sdpa", "low_cpu_mem_usage": True},
    }
    source_pin = PinnedCheckpoint(
        SOURCE_ID, SOURCE_REV, 48, 4, 128, 10_000_000.0, 262_144
    )
    target_pin = PinnedCheckpoint(
        TARGET_ID, TARGET_REV, 48, 4, 128, 10_000_000.0, 262_144
    )
    emit("loading source and target")
    source = load_pinned_checkpoint(source_pin, **common, device_map={"": 0})
    target = load_pinned_checkpoint(target_pin, **common, device_map={"": 1})
    source.model.eval()
    target.model.eval()
    labels = label_token_ids(target.tokenizer)

    rows: list[dict[str, object]] = []
    with torch.inference_mode():
        for index, case in enumerate(cases):
            emit(f"running {case['case_id']}", index, len(cases))
            source_prefix = source.tokenizer(
                case["prefix"], return_tensors="pt", add_special_tokens=True
            ).input_ids
            target_prefix = target.tokenizer(
                case["prefix"], return_tensors="pt", add_special_tokens=True
            ).input_ids
            if not torch.equal(source_prefix, target_prefix):
                raise RuntimeError("prefix token IDs differ")
            suffix_source = source.tokenizer(
                case["suffix"], return_tensors="pt", add_special_tokens=False
            ).input_ids
            suffix_target = target.tokenizer(
                case["suffix"], return_tensors="pt", add_special_tokens=False
            ).input_ids
            if not torch.equal(suffix_source, suffix_target):
                raise RuntimeError("suffix token IDs differ")
            source_prefix = source_prefix.to("cuda:0")
            target_prefix = target_prefix.to("cuda:1")
            suffix_target = suffix_target.to("cuda:1")

            source_out, source_prefill_ms = timed(lambda: prefill(source.model, source_prefix))
            target_out, target_prefill_ms = timed(lambda: prefill(target.model, target_prefix))
            direct_cache, transfer_ms = timed(
                lambda: clone_to_target(source_out.past_key_values, target_out.past_key_values)
            )
            native_out, native_suffix_ms = timed(
                lambda: consume_suffix(
                    target.model, suffix_target, clone_native(target_out.past_key_values), target_prefix.shape[1]
                )
            )
            direct_out, direct_suffix_ms = timed(
                lambda: consume_suffix(
                    target.model, suffix_target, direct_cache, target_prefix.shape[1]
                )
            )
            native_label, native_scores = choose(native_out.logits[0, -1], labels)
            direct_label, direct_scores = choose(direct_out.logits[0, -1], labels)
            gold = str(case["gold_label"])
            row = {
                "case_id": case["case_id"],
                "prefix_tokens": int(target_prefix.shape[1]),
                "suffix_tokens": int(suffix_target.shape[1]),
                "gold_label": gold,
                "native_label": native_label,
                "direct_label": direct_label,
                "native_correct": native_label == gold,
                "direct_correct": direct_label == gold,
                "direct_native_agree": direct_label == native_label,
                "source_prefill_ms": source_prefill_ms,
                "target_prefill_ms": target_prefill_ms,
                "transfer_ms": transfer_ms,
                "native_suffix_ms": native_suffix_ms,
                "direct_suffix_ms": direct_suffix_ms,
                "native_total_ms": target_prefill_ms + native_suffix_ms,
                "transfer_sunk_source_ms": transfer_ms + direct_suffix_ms,
                "transfer_full_ms": source_prefill_ms + transfer_ms + direct_suffix_ms,
                "native_scores": native_scores,
                "direct_scores": direct_scores,
            }
            rows.append(row)
            with (output / "rows.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

    measured = rows[1:] if len(rows) > 1 else rows
    native_accuracy = sum(bool(row["native_correct"]) for row in rows) / len(rows)
    direct_accuracy = sum(bool(row["direct_correct"]) for row in rows) / len(rows)
    agreement = sum(bool(row["direct_native_agree"]) for row in rows) / len(rows)
    native_times = [float(row["native_total_ms"]) for row in measured]
    sunk_times = [float(row["transfer_sunk_source_ms"]) for row in measured]
    full_times = [float(row["transfer_full_ms"]) for row in measured]
    summary = {
        "schema_version": "instruct-coder-lookup/v1",
        "status": "completed",
        "source": {"model_id": SOURCE_ID, "revision": SOURCE_REV},
        "target": {"model_id": TARGET_ID, "revision": TARGET_REV},
        "repo_head": subprocess.check_output(["git", "-C", args.repo, "rev-parse", "HEAD"], text=True).strip(),
        "case_count": len(rows),
        "timing_case_count": len(measured),
        "timing_excludes_first_case_warmup": len(rows) > 1,
        "native_accuracy": native_accuracy,
        "direct_accuracy": direct_accuracy,
        "direct_native_agreement": agreement,
        "native_p50_ms": statistics.median(native_times),
        "native_p95_ms": percentile(native_times, 0.95),
        "transfer_sunk_source_p50_ms": statistics.median(sunk_times),
        "transfer_sunk_source_p95_ms": percentile(sunk_times, 0.95),
        "transfer_full_p50_ms": statistics.median(full_times),
        "transfer_full_p95_ms": percentile(full_times, 0.95),
        "sunk_source_p50_speedup": statistics.median(native_times) / statistics.median(sunk_times),
        "full_p50_speedup": statistics.median(native_times) / statistics.median(full_times),
        "mean_transfer_ms": statistics.mean(float(row["transfer_ms"]) for row in measured),
        "rows": rows,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    emit("lookup benchmark completed")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
