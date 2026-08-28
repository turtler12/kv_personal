#!/usr/bin/env python3
"""Send a prompt to native Qwen3-8B and mapped Qwen3-32B -> 8B on the H100 host."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import uuid
from typing import Any


DEFAULT_HOST = "ubuntu@68.209.74.213"
REMOTE_ROOT = "/home/ubuntu/kv_cache"
ARMS = ("8b_native", "32b_to_8b_mapped")


def remote_command(
    prompt: str,
    *,
    max_new_tokens: int,
    warmups: int,
    repetitions: int,
    chat_template: bool = True,
) -> tuple[str, str]:
    run_id = f"interactive-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    output = f"interactive_runs/{run_id}.json"
    values = {
        "prompt": prompt,
        "output": output,
        "max_new_tokens": str(max_new_tokens),
        "warmups": str(warmups),
        "repetitions": str(repetitions),
    }
    q = {key: shlex.quote(value) for key, value in values.items()}
    prepare_prompt = "PROMPT=$RAW_PROMPT"
    if chat_template:
        prepare_prompt = """PROMPT=$(research/kv-transfer/.venv/bin/python - "$RAW_PROMPT" <<'PY'
import sys
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen3-8B",
    revision="b968826d9c46dd6066d109eabc6255188de91218",
    local_files_only=True,
)
print(
    tokenizer.apply_chat_template(
        [{"role": "user", "content": sys.argv[1]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
)
PY
)"""
    command = f"""set -euo pipefail
cd {shlex.quote(REMOTE_ROOT)}
mkdir -p interactive_runs
RAW_PROMPT={q['prompt']}
{prepare_prompt}
PYTHONPATH=research research/kv-transfer/.venv/bin/python \\
  -m router.research.real_kv_transfer.qwen3_three_arm_benchmark \\
  --config configs/kv-transfer/qwen3-32b-to-8b.yaml \\
  --mapper artifacts/qwen3-32b-to-8b-20260825T212500Z/fit/mapper-k2.safetensors \\
  --output {q['output']} \\
  --prompt "$PROMPT" \\
  --repetitions {q['repetitions']} \\
  --warmups {q['warmups']} \\
  --max-new-tokens {q['max_new_tokens']} \\
  --stop-at-eos >/dev/null
cat {q['output']}
"""
    return command, output


def selected_results(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("results")
    if not isinstance(rows, list):
        raise ValueError("remote result did not contain a results list")
    selected = [row for row in rows if row.get("arm") in ARMS]
    if not selected:
        raise ValueError("remote result did not contain either requested arm")
    return selected


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    for row in rows:
        arm = str(row.get("arm"))
        if arm in grouped:
            grouped[arm].append(row)
    summary: list[dict[str, Any]] = []
    for arm in ARMS:
        arm_rows = grouped[arm]
        if not arm_rows:
            continue
        latest = arm_rows[-1]
        numeric = lambda key: [float(row[key]) for row in arm_rows if row.get(key) is not None]
        mean = lambda values: sum(values) / len(values) if values else None
        summary.append(
            {
                "arm": arm,
                "output": latest.get("output_text", ""),
                "prompt_tokens": latest.get("prompt_tokens"),
                "generated_tokens": latest.get("generated_tokens"),
                "mean_ttft_ms": mean(numeric("ttft_ms")),
                "mean_decode_tokens_per_sec": mean(numeric("decode_tokens_per_sec")),
                "mean_total_latency_ms": mean(numeric("total_latency_ms")),
                "repetitions": len(arm_rows),
            }
        )
    return summary


def _number(value: Any, suffix: str = "") -> str:
    return "n/a" if value is None else f"{float(value):.2f}{suffix}"


def print_human(
    summary: list[dict[str, Any]], *, host: str, remote_output: str, wall_seconds: float
) -> None:
    labels = {"8b_native": "Native 8B", "32b_to_8b_mapped": "32B prefill → 8B decode"}
    print()
    for row in summary:
        print(f"## {labels.get(row['arm'], row['arm'])}")
        print(str(row["output"]).strip() or "(empty response)")
        print(
            "\n"
            f"TTFT: {_number(row['mean_ttft_ms'], ' ms')} | "
            f"Decode: {_number(row['mean_decode_tokens_per_sec'], ' tok/s')} | "
            f"Total: {_number(row['mean_total_latency_ms'], ' ms')} | "
            f"Tokens: {row['prompt_tokens']} in / {row['generated_tokens']} out"
        )
        print()
    print(f"Full result: {host}:{REMOTE_ROOT}/{remote_output}")
    print(f"Command wall time, including model loading: {wall_seconds:.2f} s")


def execute_comparison(
    prompt: str,
    *,
    host: str = DEFAULT_HOST,
    max_new_tokens: int = 128,
    warmups: int = 1,
    repetitions: int = 1,
    chat_template: bool = True,
) -> dict[str, Any]:
    """Run both requested arms and return their summarized results."""

    command, remote_output = remote_command(
        prompt,
        max_new_tokens=max_new_tokens,
        warmups=warmups,
        repetitions=repetitions,
        chat_template=chat_template,
    )
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", host, command],
            check=True,
            text=True,
            capture_output=True,
        )
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip() or str(exc)
        raise RuntimeError(f"remote comparison failed:\n{detail}") from exc
    wall_seconds = time.perf_counter() - started
    payload = json.loads(completed.stdout)
    return {
        "results": summarize(selected_results(payload)),
        "remote_output": remote_output,
        "wall_seconds": wall_seconds,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", help="Prompt to compare. Reads stdin when omitted.")
    parser.add_argument("--host", default=os.environ.get("QWEN_EXPERIMENT_HOST", DEFAULT_HOST))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--raw", action="store_true", help="Skip the Qwen chat template.")
    parser.add_argument("--json", action="store_true", help="Print compact machine-readable output.")
    args = parser.parse_args()
    if args.max_new_tokens <= 0 or args.repetitions <= 0 or args.warmups < 0:
        parser.error("token/repetition counts must be positive and warmups non-negative")
    if args.prompt is None:
        args.prompt = sys.stdin.read().strip()
    if not args.prompt:
        parser.error("provide a non-empty prompt as an argument or on stdin")
    return args


def main() -> None:
    args = parse_args()
    try:
        result = execute_comparison(
            args.prompt,
            host=args.host,
            max_new_tokens=args.max_new_tokens,
            warmups=args.warmups,
            repetitions=args.repetitions,
            chat_template=not args.raw,
        )
    except (RuntimeError, json.JSONDecodeError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.json:
        print(json.dumps(result))
    else:
        print_human(
            result["results"],
            host=args.host,
            remote_output=result["remote_output"],
            wall_seconds=result["wall_seconds"],
        )


if __name__ == "__main__":
    main()
