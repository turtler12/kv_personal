#!/usr/bin/env python3
"""Compare native, FP32-mapped, and serving-BF16 caches on dev only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
from typing import Any, Mapping

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import train_mapper as trainer  # noqa: E402


def _load(args: argparse.Namespace) -> tuple[Any, Any, Any, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    trainer._validate_snapshot(args.source, args.source_revision, "source")
    trainer._validate_snapshot(args.target, args.target_revision, "target")
    source_tokenizer = AutoTokenizer.from_pretrained(
        args.source, local_files_only=True, trust_remote_code=False
    )
    target_tokenizer = AutoTokenizer.from_pretrained(
        args.target, local_files_only=True, trust_remote_code=False
    )
    source = AutoModelForCausalLM.from_pretrained(
        args.source,
        torch_dtype=torch.bfloat16,
        device_map={"": args.source_device},
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    )
    config = AutoConfig.from_pretrained(
        args.target, local_files_only=True, trust_remote_code=False
    )
    target_map = trainer._target_device_map(
        int(config.num_hidden_layers), tuple(args.target_devices.split(",")), 32
    )
    target = AutoModelForCausalLM.from_pretrained(
        args.target,
        torch_dtype=torch.bfloat16,
        device_map=target_map,
        low_cpu_mem_usage=True,
        local_files_only=True,
        trust_remote_code=False,
        attn_implementation="sdpa",
    )
    source.eval().requires_grad_(False)
    target.eval().requires_grad_(False)
    trainer._validate_models(source, target, production=True)
    return source_tokenizer, target_tokenizer, source, target


def _load_mappers(
    checkpoint: Path, device: torch.device
) -> tuple[Any, Any, Mapping[str, Any]]:
    from router.research.real_kv_transfer.cross_family_optimized import fold_mapper

    CacheTranslator = trainer._runtime_imports()[0]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metadata = payload["metadata"]
    if metadata.get("schema") != "onetriangle.qwen-cache-translator.v1":
        raise ValueError("unsupported mapper checkpoint")
    mapper = CacheTranslator(
        int(metadata["source_layers"]),
        int(metadata["source_width"]),
        int(metadata["target_layers"]),
        int(metadata["target_width"]),
        int(metadata["rank"]),
    ).to(device)
    mapper.load_state_dict(payload["state_dict"], strict=True)
    mapper.eval()
    folded = fold_mapper(mapper, torch.bfloat16, layer_chunk_size=8)
    return mapper, folded, metadata


def _eos_ids(target: Any) -> set[int]:
    value = target.generation_config.eos_token_id
    if value is None:
        value = target.config.eos_token_id
    return {int(value)} if isinstance(value, int) else {int(item) for item in value}


@torch.no_grad()
def _generate(
    target: Any,
    tokenizer: Any,
    content: torch.Tensor,
    query: str,
    *,
    folded: bool,
    max_new_tokens: int,
) -> tuple[str, bool, int]:
    suffix, _ = trainer._decode_suffix_ids(
        tokenizer, query, thinking=True, close_thinking=True
    )
    input_device = trainer._model_input(target)
    result = target(
        input_ids=torch.tensor([suffix], dtype=torch.long, device=input_device),
        past_key_values=trainer._build_cache(content, target, folded=folded),
        use_cache=True,
        logits_to_keep=1,
    )
    first_token = int(result.logits[:, -1].argmax(-1).item())
    generated: list[int] = []
    ended = False
    eos = _eos_ids(target)
    for _ in range(max_new_tokens):
        token = int(result.logits[:, -1].argmax(-1).item())
        if token in eos:
            ended = True
            break
        generated.append(token)
        result = target(
            input_ids=torch.tensor([[token]], dtype=torch.long, device=input_device),
            past_key_values=result.past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
    return tokenizer.decode(generated, skip_special_tokens=True).strip(), ended, first_token


def _supervised_first(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    labels = labels.to(logits.device)
    positions = labels.ne(-100).to(torch.int64).argmax(dim=1)
    rows = torch.arange(logits.shape[0], device=logits.device)
    return logits[rows, positions]


def _arm_metrics(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    selected = [row for row in rows if row["arm"] == arm]
    return {
        "questions": len(selected),
        "correct": sum(int(row["correct"]) for row in selected),
        "accuracy": sum(int(row["correct"]) for row in selected)
        / max(1, len(selected)),
        "eos_rate": sum(int(row["eos"]) for row in selected)
        / max(1, len(selected)),
    }


def diagnose(args: argparse.Namespace) -> dict[str, Any]:
    source_tokenizer, target_tokenizer, source, target = _load(args)
    device = torch.device(args.source_device)
    mapper, folded, metadata = _load_mappers(Path(args.checkpoint), device)
    splits = trainer.load_training_splits(args.dataset)
    documents = list(splits["dev"])
    random.Random(args.seed + 1).shuffle(documents)
    documents = documents[: args.dev_documents]

    rows: list[dict[str, Any]] = []
    document_metrics: list[dict[str, Any]] = []
    for document in documents:
        capture = trainer._capture_document(
            source,
            target,
            source_tokenizer,
            target_tokenizer,
            document,
            device,
        )
        source_content = capture["source"].to(device, dtype=torch.float32)
        native_content = capture["target"].to(device, dtype=torch.float32)
        with torch.no_grad():
            fp32_content = mapper(source_content)
            bf16_content = folded(source_content)
        packed = trainer._pack_questions(
            target_tokenizer,
            capture["questions"],
            trainer._model_input(target),
            int(target.config.eos_token_id),
        )
        with torch.no_grad():
            native_logits = trainer._forward_with_content(
                target, native_content, packed
            )
            fp32_logits = trainer._forward_with_content(
                target, fp32_content, packed
            )
            bf16_logits = trainer._forward_with_content(
                target, bf16_content, packed, folded=True
            )
        labels = packed["labels"]
        native_first = _supervised_first(native_logits, labels)
        fp32_first = _supervised_first(fp32_logits, labels)
        bf16_first = _supervised_first(bf16_logits, labels)
        document_metrics.append(
            {
                "document_id": capture["id"],
                "tokens": capture["tokens"],
                "fp32_first_token_kl_native": float(
                    F.kl_div(
                        F.log_softmax(fp32_first, -1),
                        F.softmax(native_first, -1),
                        reduction="batchmean",
                    )
                ),
                "bf16_first_token_kl_native": float(
                    F.kl_div(
                        F.log_softmax(bf16_first, -1),
                        F.softmax(native_first, -1),
                        reduction="batchmean",
                    )
                ),
                "fp32_bf16_first_token_top1_equal": float(
                    (fp32_first.argmax(-1) == bf16_first.argmax(-1)).float().mean()
                ),
                "fp32_bf16_content_max_abs": float(
                    (fp32_content - bf16_content.float()).abs().max()
                ),
                "fp32_bf16_content_relative_l2": float(
                    (fp32_content - bf16_content.float()).norm()
                    / fp32_content.norm().clamp_min(1e-12)
                ),
            }
        )
        for question_index, question in enumerate(capture["questions"]):
            generated: dict[str, tuple[str, bool, int]] = {}
            for arm, content, is_folded in (
                ("native", native_content, False),
                ("mapped_fp32", fp32_content, False),
                ("mapped_bf16", bf16_content, True),
            ):
                generated[arm] = _generate(
                    target,
                    target_tokenizer,
                    content,
                    str(question["query"]),
                    folded=is_folded,
                    max_new_tokens=args.max_new_tokens,
                )
            for arm, (answer, ended, first_token) in generated.items():
                rows.append(
                    {
                        "document_id": capture["id"],
                        "question_index": question_index,
                        "category": question.get("category"),
                        "arm": arm,
                        "gold": question["answer"],
                        "answer": answer,
                        "eos": ended,
                        "correct": ended and answer == str(question["answer"]),
                        "first_token": first_token,
                        "fp32_bf16_first_token_equal": generated["mapped_fp32"][2]
                        == generated["mapped_bf16"][2],
                    }
                )
        print(
            json.dumps(
                {
                    "event": "diagnostic_document",
                    **document_metrics[-1],
                }
            ),
            flush=True,
        )
    return {
        "schema": "onetriangle.mapper-dev-diagnostic.v1",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_step": metadata.get("step"),
        "dataset_dev_sha256": trainer._digest(splits["dev"]),
        "test_accessed": False,
        "documents": len(documents),
        "arms": {
            arm: _arm_metrics(rows, arm)
            for arm in ("native", "mapped_fp32", "mapped_bf16")
        },
        "document_metrics": document_metrics,
        "rows": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-revision", default=trainer.SOURCE_REVISION)
    parser.add_argument("--target-revision", default=trainer.TARGET_REVISION)
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-devices", default="cuda:1,cuda:2")
    parser.add_argument("--dev-documents", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261003)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 1 <= args.dev_documents <= 16:
        raise ValueError("dev-documents must be in [1, 16]")
    result = diagnose(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    print(json.dumps({"event": "complete", "output": str(output), "arms": result["arms"]}), flush=True)


if __name__ == "__main__":
    main()
