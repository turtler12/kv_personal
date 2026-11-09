"""Run one preregistered arm at a time and emit strict JSONL predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import ARMS
from .io import read_jsonl, seed_everything
from .modeling import load_mapper


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--source-model")
    parser.add_argument("--source-revision")
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--target-revision", required=True)
    parser.add_argument("--target-lora", type=Path)
    parser.add_argument("--mapper", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261109)
    args = parser.parse_args()
    mapper_arm = args.arm.endswith("mapper")
    if args.arm != "base_target" and not args.target_lora:
        parser.error("all non-base arms require --target-lora")
    if mapper_arm and (not args.mapper or not args.source_model or not args.source_revision):
        parser.error("mapper arms require --mapper, --source-model, and --source-revision")
    seed_everything(args.seed)
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    target = AutoModelForCausalLM.from_pretrained(
        args.target_model, revision=args.target_revision, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory={0: "76GiB", 1: "76GiB"}, attn_implementation="flash_attention_2",
    ).eval()
    if args.arm != "base_target":
        target = PeftModel.from_pretrained(target, args.target_lora).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, revision=args.target_revision)
    input_device = target.get_input_embeddings().weight.device
    source = mapper = None
    if mapper_arm:
        source = AutoModel.from_pretrained(
            args.source_model, revision=args.source_revision, torch_dtype=torch.bfloat16,
        ).to("cuda:0").eval()
        mapper, _ = load_mapper(args.mapper, source, target, torch.device("cuda:0"))

    def greedy(prompt: str) -> str:
        prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(input_device)
        with torch.inference_mode():
            if mapper is None:
                output = target(input_ids=prompt_ids, use_cache=True)
            else:
                source_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda:0")
                pooled = source(input_ids=source_ids).last_hidden_state.mean(dim=1).float()
                prefix = mapper(pooled).to(input_device, dtype=target.get_input_embeddings().weight.dtype)
                prompt_embeds = target.get_input_embeddings()(prompt_ids)
                output = target(inputs_embeds=torch.cat((prefix, prompt_embeds), dim=1), use_cache=True)
            generated = []
            token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            for _ in range(args.max_new_tokens):
                if token.item() == tokenizer.eos_token_id:
                    break
                generated.append(token.item())
                output = target(input_ids=token, past_key_values=output.past_key_values, use_cache=True)
                token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
        return tokenizer.decode(generated, skip_special_tokens=True).strip()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in read_jsonl(args.data):
            handle.write(json.dumps({"id": row["id"], "prediction": greedy(str(row["prompt"]))}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
