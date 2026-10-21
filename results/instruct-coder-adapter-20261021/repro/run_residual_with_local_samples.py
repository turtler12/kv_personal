#!/usr/bin/env python3
"""Run residual_rollout with deterministic token samples from a local JSONL file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from router.research.real_kv_transfer import residual_rollout


def make_loader(path: Path, text_key: str):
    def load_token_samples(
        cfg: Any,
        tokenizer: Any,
        count: int,
        max_seq_len: int,
        *,
        sample_offset: int = 0,
    ) -> list[Any]:
        if sample_offset < 0:
            raise ValueError("sample_offset must be non-negative")
        samples: list[Any] = []
        usable_index = 0
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if text_key not in row:
                    raise KeyError(f"{path}:{line_number} is missing {text_key!r}")
                ids = tokenizer(
                    str(row[text_key]),
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_seq_len,
                ).input_ids
                if ids.shape[1] > 1 and usable_index >= sample_offset:
                    samples.append(ids)
                if ids.shape[1] > 1:
                    usable_index += 1
                if len(samples) >= count:
                    break
        if len(samples) < count:
            raise ValueError(
                f"only loaded {len(samples)} usable samples from {path}, need {count}"
            )
        return samples

    return load_token_samples


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--samples-jsonl", type=Path, required=True)
    pre.add_argument("--samples-text-key", default="text")
    known, remaining = pre.parse_known_args()
    if not known.samples_jsonl.is_file():
        raise FileNotFoundError(known.samples_jsonl)
    residual_rollout._load_token_samples = make_loader(  # type: ignore[attr-defined]
        known.samples_jsonl, known.samples_text_key
    )
    config = residual_rollout.parse_args(remaining)
    summary = residual_rollout.run(config)
    from dataclasses import asdict

    print(json.dumps(asdict(summary), sort_keys=True))


if __name__ == "__main__":
    main()
