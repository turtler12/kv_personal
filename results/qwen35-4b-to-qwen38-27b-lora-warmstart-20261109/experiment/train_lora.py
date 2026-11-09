"""Two-H100 BF16 LoRA trainer. Imports heavyweight dependencies only at runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import read_jsonl, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Pinned local snapshot path or model ID plus --revision")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16, use_cache=False,
        attn_implementation="flash_attention_2",
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora = LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none",
        task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            prompt = str(row["prompt"])
            answer = str(row["answer"]) + tokenizer.eos_token
            prompt_ids = tokenizer(prompt, add_special_tokens=True)["input_ids"]
            full = tokenizer(prompt + answer, truncation=True, max_length=args.max_length)
            labels = list(full["input_ids"])
            labels[: min(len(prompt_ids), len(labels))] = [-100] * min(len(prompt_ids), len(labels))
            return {"input_ids": full["input_ids"], "attention_mask": full["attention_mask"], "labels": labels}

    def collate(features):
        width = max(len(item["input_ids"]) for item in features)
        result = {key: [] for key in ("input_ids", "attention_mask", "labels")}
        for item in features:
            pad = width - len(item["input_ids"])
            result["input_ids"].append(item["input_ids"] + [tokenizer.pad_token_id] * pad)
            result["attention_mask"].append(item["attention_mask"] + [0] * pad)
            result["labels"].append(item["labels"] + [-100] * pad)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in result.items()}

    training_args = TrainingArguments(
        output_dir=str(args.output_dir), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate, bf16=True, tf32=False,
        optim="adamw_torch_fused", lr_scheduler_type="cosine", warmup_ratio=0.05,
        logging_steps=10, save_strategy="epoch", save_total_limit=2,
        ddp_find_unused_parameters=False, data_seed=args.seed, seed=args.seed,
        report_to=[], remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=Dataset(read_jsonl(args.train)), data_collator=collate)
    trainer.train()
    trainer.save_model(str(args.output_dir / "adapter-final"))
    if trainer.is_world_process_zero():
        (args.output_dir / "run-metadata.json").write_text(json.dumps(vars(args), default=str, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

