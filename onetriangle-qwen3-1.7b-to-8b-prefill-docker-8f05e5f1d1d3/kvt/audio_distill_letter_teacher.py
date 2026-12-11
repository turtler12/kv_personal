"""Capture concise option-letter targets from the pinned Qwen3-8B teacher.

The teacher is conditioned with an assistant-side ``Answer:`` prefix and scored
only over the four option-letter tokens. This avoids noisy truncated rationale
parsing while preserving a sparse teacher distribution for distillation.
Non-MCQ rows are passed through unchanged so task-shift evaluation remains
available from the original capture.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

from .audio_distill_data import (
    MODEL_ID as TEACHER_ID,
    MODEL_REVISION as TEACHER_REVISION,
    canonical_text,
    iter_jsonl,
    shard_for,
)


def _local_snapshot(model_id: str, revision: str) -> Path | None:
    cache_root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    snapshot = cache_root / "hub" / f"models--{model_id.replace('/', '--')}" / "snapshots" / revision
    return snapshot if snapshot.is_dir() else None


def _atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent, text=True)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _score_batches(
    rows: Sequence[dict[str, Any]],
    *,
    model: Any,
    tokenizer: Any,
    device: str,
    batch_size: int,
    assistant_prefix: str,
) -> list[dict[str, Any]]:
    import torch

    candidate_text = [" A", " B", " C", " D"]
    encoded_candidates = [tokenizer.encode(text, add_special_tokens=False) for text in candidate_text]
    if any(len(ids) != 1 for ids in encoded_candidates):
        raise ValueError(f"option letters must each be one token: {encoded_candidates}")
    candidate_ids = torch.tensor([ids[0] for ids in encoded_candidates], device=device)
    output: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": str(row["prompt"])}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            + assistant_prefix
            for row in batch
        ]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        positions = encoded["attention_mask"].sum(dim=1) - 1
        with torch.inference_mode():
            logits = model(**encoded).logits
        candidate_logits = logits[
            torch.arange(len(batch), device=device), positions
        ][:, candidate_ids].float()
        logprobs = candidate_logits.log_softmax(dim=-1)
        for row, scores in zip(batch, logprobs.cpu().tolist()):
            ranking = sorted(range(4), key=lambda index: scores[index], reverse=True)
            winner = ranking[0]
            prediction = "ABCD"[winner]
            updated = dict(row)
            updated.update(
                teacher_text=prediction,
                teacher_prediction=prediction,
                teacher_correct=prediction == canonical_text(row["reference"]).upper(),
                teacher_token_ids=[int(candidate_ids[winner].item())],
                teacher_token_topk=[
                    {
                        "token_id": int(candidate_ids[winner].item()),
                        "topk_token_ids": [int(candidate_ids[index].item()) for index in ranking],
                        "topk_logprobs": [float(scores[index]) for index in ranking],
                    }
                ],
                teacher_topk_ids=[[int(candidate_ids[index].item()) for index in ranking]],
                teacher_topk_logprobs=[[float(scores[index]) for index in ranking]],
                teacher_model_id=TEACHER_ID,
                teacher_revision=TEACHER_REVISION,
                teacher_method="assistant_prefix_option_scoring",
                teacher_assistant_prefix=assistant_prefix,
            )
            output.append(updated)
    return output


def capture(args: argparse.Namespace) -> None:
    if args.batch_size <= 0 or args.num_shards <= 0:
        raise SystemExit("--batch-size and --num-shards must be positive")
    if not 0 <= args.shard_id < args.num_shards:
        raise SystemExit("--shard-id must be in [0, --num-shards)")
    source_rows = [
        row
        for row in iter_jsonl(args.input)
        if shard_for(str(row["id"]), args.num_shards) == args.shard_id
    ]
    mcq_rows = [row for row in source_rows if row.get("task_type") == "mcq"]
    passthrough = {str(row["id"]): row for row in source_rows if row.get("task_type") != "mcq"}

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_snapshot = _local_snapshot(args.model_id, args.revision)
    source: str | Path = local_snapshot or args.model_id
    pin_kwargs = {} if local_snapshot else {"revision": args.revision}
    tokenizer = AutoTokenizer.from_pretrained(
        source, **pin_kwargs, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        source,
        **pin_kwargs,
        local_files_only=True,
        trust_remote_code=False,
        dtype=getattr(torch, args.dtype),
        attn_implementation="sdpa",
    ).to(args.device).eval()
    scored = _score_batches(
        mcq_rows,
        model=model,
        tokenizer=tokenizer,
        device=args.device,
        batch_size=args.batch_size,
        assistant_prefix=args.assistant_prefix,
    )
    by_id = {str(row["id"]): row for row in scored}
    by_id.update(passthrough)
    ordered = [by_id[str(row["id"])] for row in source_rows]
    _atomic_jsonl(args.output, ordered)
    print(json.dumps({"output": str(args.output), "rows": len(ordered), "mcq_scored": len(scored)}))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default=TEACHER_ID)
    parser.add_argument("--revision", default=TEACHER_REVISION)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--assistant-prefix", default="Answer:")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    capture(parse_args(argv))


if __name__ == "__main__":
    main()
