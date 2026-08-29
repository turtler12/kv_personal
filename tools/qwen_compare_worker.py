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
FORWARD_CONFIG = ROOT / "configs/kv-transfer/qwen3-32b-to-8b.yaml"
FORWARD_MAPPER = ROOT / "artifacts/qwen3-32b-to-8b-20260825T212500Z/fit/mapper-k2.safetensors"
REVERSE_CONFIG = ROOT / "configs/kv-transfer/qwen3-8b-to-32b.yaml"
REVERSE_MAPPER = ROOT / "artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors"
TOKENIZER_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
FORWARD_ARMS = ("8b_native", "32b_to_8b_mapped", "32b_native")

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


def _summary(payload: dict[str, Any], arms: tuple[str, ...] = FORWARD_ARMS) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    all_rows = payload.get("results", [])
    for arm in arms:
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


def _run(
    request: dict[str, Any],
    prompt: str,
    *,
    run_id: str,
    config: Path,
    mapper: Path,
    source_device: str,
    target_device: str,
) -> tuple[dict[str, Any], Path]:
    relative_output = Path("interactive_runs") / f"{run_id}.json"
    args = argparse.Namespace(
        config=config,
        mapper=mapper,
        residual_checkpoint=None,
        residual_scale=None,
        output=ROOT / relative_output,
        prompt=[prompt],
        prompts_file=None,
        prefix="",
        repetitions=int(request["repetitions"]),
        warmups=int(request["warmups"]),
        max_new_tokens=int(request["max_new_tokens"]),
        stop_at_eos=True,
        source_device=source_device,
        target_device=target_device,
        dtype="bfloat16",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return benchmark.run(args), relative_output


def compare(request: dict[str, Any]) -> dict[str, Any]:
    prompt = TOKENIZER.apply_chat_template(
        [{"role": "user", "content": request["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    run_id = f"persistent-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    started = time.perf_counter()
    forward, forward_output = _run(
        request,
        prompt,
        run_id=f"{run_id}-32to8",
        config=FORWARD_CONFIG,
        mapper=FORWARD_MAPPER,
        source_device="cuda:0",
        target_device="cuda:1",
    )
    reverse, reverse_output = _run(
        request,
        prompt,
        run_id=f"{run_id}-8to32",
        config=REVERSE_CONFIG,
        mapper=REVERSE_MAPPER,
        source_device="cuda:1",
        target_device="cuda:0",
    )
    reverse_mapped = _summary(reverse, ("32b_to_8b_mapped",))[0]
    reverse_mapped["arm"] = "8b_to_32b_mapped"
    return {
        "results": [*_summary(forward), reverse_mapped],
        "remote_output": f"{forward_output}, {reverse_output}",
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
