"""Train target-specific soft-prefix mappers from a general warm start or scratch."""

from __future__ import annotations

import argparse
from pathlib import Path

from .io import read_jsonl, seed_everything
from .modeling import build_mapper, mapper_metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-model", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--target-revision", required=True)
    parser.add_argument("--target-lora", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init", choices=("general", "scratch"), required=True)
    parser.add_argument("--general-checkpoint", type=Path)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--prefix-tokens", type=int, default=8)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=20261109)
    args = parser.parse_args()
    if args.init == "general" and not args.general_checkpoint:
        parser.error("--general-checkpoint is required for warm-start training")
    seed_everything(args.seed)
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda:0")
    source = AutoModel.from_pretrained(args.source_model, revision=args.source_revision, torch_dtype=torch.bfloat16).to(device).eval()
    target = AutoModelForCausalLM.from_pretrained(
        args.target_model, revision=args.target_revision, torch_dtype=torch.bfloat16,
        device_map="auto", max_memory={0: "76GiB", 1: "76GiB"}, attn_implementation="flash_attention_2",
    ).eval()
    target = PeftModel.from_pretrained(target, args.target_lora).eval()
    for parameter in source.parameters():
        parameter.requires_grad_(False)
    for parameter in target.parameters():
        parameter.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, revision=args.target_revision)
    mapper = build_mapper(source.config.hidden_size, target.config.hidden_size, args.rank, args.prefix_tokens).to(device)
    if args.init == "general":
        payload = torch.load(args.general_checkpoint, map_location="cpu", weights_only=True)
        mapper.load_state_dict(payload["state_dict"], strict=True)
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=args.learning_rate)
    rows = read_jsonl(args.train)
    target_device = target.get_input_embeddings().weight.device
    for step in range(args.steps):
        row = rows[step % len(rows)]
        prompt_ids = tokenizer(str(row["prompt"]), return_tensors="pt").input_ids.to(device)
        answer_ids = tokenizer(str(row["answer"]) + tokenizer.eos_token, return_tensors="pt", add_special_tokens=False).input_ids.to(target_device)
        with torch.no_grad():
            hidden = source(input_ids=prompt_ids).last_hidden_state.mean(dim=1).float()
            prompt_target = tokenizer(str(row["prompt"]), return_tensors="pt").input_ids.to(target_device)
            prompt_embeds = target.get_input_embeddings()(prompt_target)
            answer_embeds = target.get_input_embeddings()(answer_ids)
        prefix = mapper(hidden).to(target_device, dtype=prompt_embeds.dtype)
        embeds = torch.cat((prefix, prompt_embeds, answer_embeds), dim=1)
        ignore = torch.full((1, prefix.shape[1] + prompt_target.shape[1]), -100, device=target_device, dtype=torch.long)
        labels = torch.cat((ignore, answer_ids), dim=1)
        loss = target(inputs_embeds=embeds, labels=labels, use_cache=False).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 25 == 0:
            print(f"step={step} loss={loss.item():.6f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"metadata": mapper_metadata(source, target, args.rank, args.prefix_tokens), "state_dict": mapper.state_dict(), "init": args.init}, args.output)


if __name__ == "__main__":
    main()
