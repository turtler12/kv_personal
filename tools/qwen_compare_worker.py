#!/usr/bin/env python3
"""Persistent JSON-lines worker for the two-GPU Qwen comparison UI."""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from router.research.real_kv_transfer import qwen3_three_arm_benchmark as benchmark

ROOT = Path("/home/ubuntu/kv_cache")
CONFIG = ROOT / "configs/kv-transfer/qwen3-32b-to-8b.yaml"
MAPPER = ROOT / "artifacts/qwen3-32b-to-8b-20260825T212500Z/fit/mapper-k2.safetensors"
TOKENIZER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
ARMS = ("8b_native", "32b_to_8b_mapped", "32b_native")

_ORIGINAL_LOAD = benchmark.load_pinned_checkpoint
_MODEL_CACHE: dict[str, Any] = {}


def _cached_load(pin: Any, **kwargs: Any) -> Any:
    key = json.dumps(
        {
            "model_id": pin.model_id,
            "revision": pin.revision,
            "kwargs": repr(sorted(kwargs.items(), key=lambda item: item[0])),
        },
        sort_keys=True,
    )
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = _ORIGINAL_LOAD(pin, **kwargs)
    return _MODEL_CACHE[key]


benchmark.load_pinned_checkpoint = _cached_load
TOKENIZER = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-8B", revision=TOKENIZER_REVISION, local_files_only=True
)


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return sum(values) / len(values) if values else None


def _summary(payload: dict[str, Any]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    all_rows = payload.get("results", [])
    for arm in ARMS:
        rows = [row for row in all_rows if row.get("arm") == arm]
        if not rows:
            raise RuntimeError(f"benchmark result omitted {arm}")
        latest = rows[-1]
        output.append(
            {
                "arm": arm,
                "output": latest.get("output_text", ""),
                "prompt_tokens": latest.get("prompt_tokens"),
                "generated_tokens": latest.get("generated_tokens"),
                "mean_ttft_ms": _mean(rows, "ttft_ms"),
                "mean_decode_tokens_per_sec": _mean(rows, "decode_tokens_per_sec"),
                "mean_total_latency_ms": _mean(rows, "total_latency_ms"),
                "repetitions": len(rows),
            }
        )
    return output


def compare(request: dict[str, Any]) -> dict[str, Any]:
    prompt = TOKENIZER.apply_chat_template(
        [{"role": "user", "content": request["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    run_id = f"persistent-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    relative_output = Path("interactive_runs") / f"{run_id}.json"
    args = argparse.Namespace(
        config=CONFIG,
        mapper=MAPPER,
        output=ROOT / relative_output,
        prompt=[prompt],
        prompts_file=None,
        prefix="",
        repetitions=int(request["repetitions"]),
        warmups=int(request["warmups"]),
        max_new_tokens=int(request["max_new_tokens"]),
        stop_at_eos=True,
        source_device="cuda:0",
        target_device="cuda:1",
        dtype="bfloat16",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    payload = benchmark.run(args)
    return {
        "results": _summary(payload),
        "remote_output": str(relative_output),
        "wall_seconds": time.perf_counter() - started,
        "models_reused": len(_MODEL_CACHE) >= 2,
    }


def main() -> None:
    print(json.dumps({"status": "ready"}), flush=True)
    for line in sys.stdin:
        try:
            request = json.loads(line)
            response = compare(request)
        except Exception as exc:
            response = {"error": f"{type(exc).__name__}: {exc}"}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
