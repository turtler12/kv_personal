# pyright: reportMissingImports=false
"""Score native Qwen3-32B on the campaign's exact frozen task samples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from router.research.real_kv_transfer.artifacts import write_json_atomic
from router.research.real_kv_transfer.config import load_config
from router.research.real_kv_transfer.execution import _score_continuation, _task_rows
from router.research.real_kv_transfer.pipeline import RealKvTransferPipeline


def run(config: Path, run_dir: Path, output: Path) -> dict[str, Any]:
    import torch

    pipeline = RealKvTransferPipeline(load_config(config), run_dir)
    loaded = pipeline._load_model(pipeline.config.source, device_index=0)
    model = loaded.model.eval().requires_grad_(False)
    tokenizer = loaded.tokenizer
    device = next(model.parameters()).device
    tasks: dict[str, Any] = {}

    for task_name, rows in _task_rows(pipeline).items():
        correct: list[bool] = []
        details: list[dict[str, Any]] = []
        for row in rows:
            prompt_ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
            if len(prompt_ids) < 2:
                prompt_ids = tokenizer.encode("Question: " + row["prompt"], add_special_tokens=False)
            prompt = torch.tensor([prompt_ids], device=device, dtype=torch.long)
            with torch.inference_mode():
                prefix = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
            choices = [
                torch.tensor(
                    [tokenizer.encode(choice, add_special_tokens=False)],
                    device=device,
                    dtype=torch.long,
                )
                for choice in row["choices"]
            ]
            scores = [
                _score_continuation(
                    model,
                    prefix.logits[:, -1, :],
                    prefix.past_key_values,
                    choice,
                )
                for choice in choices
            ]
            predicted = int(np.argmin(np.asarray(scores)))
            is_correct = predicted == row["label"]
            correct.append(is_correct)
            details.append(
                {
                    "exact_id": row["exact_id"],
                    "label": row["label"],
                    "predicted_choice": predicted,
                    "correct": is_correct,
                    "choice_nll": scores,
                }
            )
            tasks[task_name] = {
                "completed": len(correct),
                "expected": len(rows),
                "accuracy": float(np.mean(correct)),
                "correct": correct,
                "details": details,
            }
            write_json_atomic(
                output,
                {
                    "schema_version": "qwen3-native32-quality/v1",
                    "status": "in_progress",
                    "model_id": pipeline.config.source.model_id,
                    "revision": pipeline.config.source.revision,
                    "tasks": tasks,
                },
            )

    payload = {
        "schema_version": "qwen3-native32-quality/v1",
        "status": "complete",
        "model_id": pipeline.config.source.model_id,
        "revision": pipeline.config.source.revision,
        "tasks": tasks,
    }
    write_json_atomic(output, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.config, args.run_dir, args.output)
    print(json.dumps({name: task["accuracy"] for name, task in result["tasks"].items()}))


if __name__ == "__main__":
    main()
