#!/usr/bin/env python3
"""Bounded Qwen3-30B Instruct -> Coder direct-cache diagnostic."""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

from router.research.real_kv_transfer.modeling import PinnedCheckpoint
from router.research.real_kv_transfer.same_geometry_diagnostic import (
    DiagnosticOptions,
    run_same_geometry_diagnostic,
    serializable_result,
)

SOURCE_ID = "Qwen/Qwen3-30B-A3B-Instruct-2507"
SOURCE_REV = "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"
TARGET_ID = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
TARGET_REV = "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"

PROMPTS = (
    """Repository incident report. The service validates signed upload manifests before extraction. A regression changed normalize_path so it decodes percent escapes after checking for parent-directory segments. The required fix is to decode first, reject absolute paths and any '..' segment, then normalize. Existing valid nested paths must continue to work. The security test should include %2e%2e/secret. Proposed implementation:""",
    """Shared project context. The Python function total_valid_orders accepts a list of integer order amounts. Negative amounts are invalid and must be ignored. Zero-valued orders are valid. The current implementation uses `if amount` and therefore silently drops zero. Write the smallest corrected condition and explain the edge case. Answer:""",
    """Operational ledger. Service atlas owns queue q17. Service birch owns queue q03. Service cedar owns queue q21. During incident INC-482, queue q17 accumulated 914 delayed jobs and queue q03 accumulated 27 delayed jobs. The responder assigned to atlas is Mira. Question: which queue and delayed-job count belong to atlas? Answer:""",
)


def emit(message: str) -> None:
    print(f"JCODE_PROGRESS {json.dumps({'kind': 'checkpoint', 'message': message})}", flush=True)


def model_shape(config: object) -> dict[str, object]:
    keys = (
        "architectures",
        "model_type",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "rope_theta",
        "max_position_embeddings",
        "vocab_size",
        "num_experts",
        "num_experts_per_tok",
    )
    return {key: getattr(config, key, None) for key in keys}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repo", required=True)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    emit("validating immutable configs and tokenizer identity")
    source_config = AutoConfig.from_pretrained(
        SOURCE_ID, revision=SOURCE_REV, cache_dir=args.cache_dir, trust_remote_code=False
    )
    target_config = AutoConfig.from_pretrained(
        TARGET_ID, revision=TARGET_REV, cache_dir=args.cache_dir, trust_remote_code=False
    )
    source_tokenizer = AutoTokenizer.from_pretrained(
        SOURCE_ID, revision=SOURCE_REV, cache_dir=args.cache_dir, trust_remote_code=False
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        TARGET_ID, revision=TARGET_REV, cache_dir=args.cache_dir, trust_remote_code=False
    )
    token_rows = []
    for prompt in PROMPTS:
        source_ids = source_tokenizer(prompt, add_special_tokens=True).input_ids
        target_ids = target_tokenizer(prompt, add_special_tokens=True).input_ids
        token_rows.append(
            {
                "source_tokens": len(source_ids),
                "target_tokens": len(target_ids),
                "identical": source_ids == target_ids,
            }
        )
    preflight = {
        "source": {"model_id": SOURCE_ID, "revision": SOURCE_REV, "shape": model_shape(source_config)},
        "target": {"model_id": TARGET_ID, "revision": TARGET_REV, "shape": model_shape(target_config)},
        "shape_identical": model_shape(source_config) == model_shape(target_config),
        "vocab_identical": source_tokenizer.get_vocab() == target_tokenizer.get_vocab(),
        "special_tokens_identical": source_tokenizer.special_tokens_map == target_tokenizer.special_tokens_map,
        "prompt_tokenization": token_rows,
    }
    (output / "preflight.json").write_text(json.dumps(preflight, indent=2, sort_keys=True) + "\n")
    if not preflight["shape_identical"]:
        raise RuntimeError("source and target model shapes differ")
    if not preflight["vocab_identical"] or not all(row["identical"] for row in token_rows):
        raise RuntimeError("source and target raw token IDs differ")

    emit("loading source on cuda:0 and coder target on cuda:1")
    source = PinnedCheckpoint(
        model_id=SOURCE_ID,
        revision=SOURCE_REV,
        expected_layers=48,
        expected_kv_heads=4,
        expected_head_dim=128,
        expected_rope_theta=10_000_000.0,
        expected_max_position_embeddings=262_144,
    )
    target = PinnedCheckpoint(
        model_id=TARGET_ID,
        revision=TARGET_REV,
        expected_layers=48,
        expected_kv_heads=4,
        expected_head_dim=128,
        expected_rope_theta=10_000_000.0,
        expected_max_position_embeddings=262_144,
    )
    result = run_same_geometry_diagnostic(
        source,
        target,
        PROMPTS,
        options=DiagnosticOptions(alphas=(), teacher_forced_tokens=8, greedy_tokens=16),
        loader_kwargs={
            "cache_dir": args.cache_dir,
            "torch_dtype": "bfloat16",
            "local_files_only": True,
            "extra_model_kwargs": {"attn_implementation": "sdpa", "low_cpu_mem_usage": True},
        },
        source_loader_kwargs={"device_map": {"": 0}},
        target_loader_kwargs={"device_map": {"": 1}},
    )
    serializable = serializable_result(result)
    (output / "diagnostic.json").write_text(json.dumps(serializable, indent=2, sort_keys=True) + "\n")

    summary_rows = []
    for index, row in enumerate(serializable["prompts"]):
        direct = row["arms"]["source_direct"]
        summary_rows.append(
            {
                "prompt_index": index,
                "token_count": row["token_count"],
                "boundary_top1": direct["boundary"]["top1"],
                "boundary_kl": direct["boundary"]["kl"],
                "boundary_logit_cosine": direct["boundary"]["logit_cosine"],
                "teacher_forced_agreement": direct["teacher_forced_agreement"],
                "greedy_common_prefix": direct["greedy_common_prefix"],
                "greedy_exact": direct["greedy_exact"],
            }
        )
    summary = {
        "schema_version": "instruct-coder-smoke/v1",
        "status": "completed",
        "started_unix": started,
        "finished_unix": time.time(),
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "repo_head": subprocess.check_output(["git", "-C", args.repo, "rev-parse", "HEAD"], text=True).strip(),
        "rows": summary_rows,
        "mean_boundary_top1": sum(row["boundary_top1"] for row in summary_rows) / len(summary_rows),
        "mean_teacher_forced_agreement": sum(row["teacher_forced_agreement"] for row in summary_rows) / len(summary_rows),
        "mean_greedy_common_prefix": sum(row["greedy_common_prefix"] for row in summary_rows) / len(summary_rows),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    emit("diagnostic completed and summary written")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
