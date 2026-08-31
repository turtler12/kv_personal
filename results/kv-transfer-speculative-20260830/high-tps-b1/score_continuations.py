#!/usr/bin/env python3
"""Score saved free-running continuations under the native target model.

This is an independent quality proxy for the B1 generation experiments. It
reports continuation NLL under the pinned native 32B-FP8 target, using exactly
the saved prompt strings and token IDs. Lower NLL means the continuation is
more probable according to the native target. It is not a human quality score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--prompts-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction, default=True
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import torch
    import torch.nn.functional as functional
    from transformers import AutoModelForCausalLM, AutoTokenizer

    payload = json.loads(args.input.read_text())
    prompts = [
        line for line in args.prompts_file.read_text().splitlines() if line.strip()
    ]
    if len(prompts) != payload["prompt_count"]:
        raise ValueError("prompt count does not match benchmark artifact")

    target = payload["target_model"]
    tokenizer = AutoTokenizer.from_pretrained(
        target["model_id"],
        revision=target["revision"],
        local_files_only=args.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        target["model_id"],
        revision=target["revision"],
        device_map=args.device,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=args.local_files_only,
    ).eval()

    rows: list[dict[str, Any]] = []
    cache: dict[tuple[int, ...], tuple[float, int]] = {}
    wanted = {
        "native_draft_greedy",
        "native_target_greedy",
        "mapped_cache_approximate_speculative",
    }
    for row in payload["results"]:
        if row["arm"] not in wanted:
            continue
        prompt_index = int(row["prompt_index"])
        prompt_ids = tokenizer(
            prompts[prompt_index], return_tensors="pt", add_special_tokens=True
        ).input_ids.to(args.device)
        continuation = tuple(int(token) for token in row["token_ids"])
        key = tuple(int(token) for token in prompt_ids[0].tolist()) + continuation
        if key not in cache:
            continuation_ids = torch.tensor(
                [continuation], device=args.device, dtype=prompt_ids.dtype
            )
            input_ids = torch.cat((prompt_ids, continuation_ids), dim=1)
            attention_mask = torch.ones_like(input_ids)
            with torch.inference_mode():
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits[:, prompt_ids.shape[1] - 1 : -1, :]
                losses = functional.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    continuation_ids.reshape(-1),
                    reduction="none",
                )
            cache[key] = (float(losses.sum().item()), int(losses.numel()))
            del logits, losses, input_ids, attention_mask, continuation_ids
            torch.cuda.empty_cache()
        loss_sum, count = cache[key]
        rows.append(
            {
                "arm": row["arm"],
                "prompt_index": prompt_index,
                "repetition": int(row["repetition"]),
                "token_count": count,
                "target_nll": loss_sum / count,
                "target_perplexity": math.exp(min(loss_sum / count, 50.0)),
            }
        )

    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(float(row["target_nll"]))
    summary = {
        arm: {
            "runs": len(values),
            "macro_mean_target_nll": sum(values) / len(values),
            "macro_mean_target_perplexity": math.exp(
                min(sum(values) / len(values), 50.0)
            ),
        }
        for arm, values in sorted(grouped.items())
    }
    output = {
        "schema_version": "kv-transfer-continuation-target-nll/v1",
        "status": "complete",
        "definition": "Mean per-token negative log likelihood of each saved continuation under the pinned native target; lower is better.",
        "limitation": "Native-target likelihood is an objective model-relative proxy, not a human quality judgment.",
        "input": {"path": str(args.input), "sha256": sha256(args.input)},
        "prompts": {
            "path": str(args.prompts_file),
            "sha256": sha256(args.prompts_file),
        },
        "target_model": target,
        "summary": summary,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
