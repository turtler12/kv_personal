"""Build a pinned blind-judge corpus from retained KV-transfer rollouts."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .config import load_config
from .offline_rollout_judge import CORPUS_SCHEMA


def token_hash(tokens: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(token)) for token in tokens).encode("utf-8")).hexdigest()


def build_corpus_payload(
    *,
    progress: dict[str, Any],
    all_token_ids: Sequence[int],
    tokenizer: Any,
    source_run: str,
    source_progress_sha256: str,
    prefix_tokens: int,
    continuation_tokens: int,
    judge_model_id: str,
    judge_model_revision: str,
) -> dict[str, Any]:
    """Reconstruct prompt text and decode retained oracle/direct/mapped rollouts."""

    wikitext = progress["wikitext"]
    sample_ids = wikitext["completed_sample_ids"]
    rollouts = wikitext["rollout"]
    required = ("oracle", "mapped", "direct")
    count = len(sample_ids)
    if count != int(wikitext["expected_samples"]):
        raise ValueError("judge corpus requires a complete WikiText evaluation")
    if any(len(rollouts.get(name, ())) != count for name in required):
        raise ValueError("rollout count does not match completed samples")

    chunk_tokens = prefix_tokens + continuation_tokens
    cases: list[dict[str, Any]] = []
    for index, sample_id in enumerate(sample_ids):
        start = int(sample_id["token_offset"])
        chunk = [int(token) for token in all_token_ids[start : start + chunk_tokens]]
        if len(chunk) != chunk_tokens or token_hash(chunk) != sample_id["token_sha256"]:
            raise ValueError(f"token reconstruction failed for sample {index}")
        prompt = chunk[:prefix_tokens]
        outputs: dict[str, Any] = {}
        for name in required:
            output_ids = [int(token) for token in rollouts[name][index]["candidate_token_ids"]]
            outputs[name] = {
                "token_ids": output_ids,
                "text": tokenizer.decode(output_ids, skip_special_tokens=True),
            }
        cases.append(
            {
                "index": index,
                "sample_id": sample_id,
                "prompt_token_ids": prompt,
                "prompt_text": tokenizer.decode(prompt, skip_special_tokens=True),
                "outputs": outputs,
            }
        )

    return {
        "schema_version": CORPUS_SCHEMA,
        "source_run": source_run,
        "source_progress_sha256": source_progress_sha256,
        "judge_model_id": judge_model_id,
        "judge_model_revision": judge_model_revision,
        "case_count": count,
        "rollout_tokens": len(cases[0]["outputs"]["oracle"]["token_ids"]) if cases else 0,
        "cases": cases,
    }


def build_from_artifacts(
    *,
    progress_path: Path,
    config_path: Path,
    output_path: Path,
    judge_model_id: str,
    judge_model_revision: str,
) -> dict[str, Any]:
    """Load pinned data/tokenizer artifacts and write a compressed judge corpus."""

    from datasets import load_dataset
    from transformers import AutoTokenizer

    config = load_config(config_path)
    if config.data is None or config.runtime is None:
        raise ValueError("judge corpus requires full real-transfer data/runtime config")
    data = config.data
    pin = data.wikitext
    tokenizer = AutoTokenizer.from_pretrained(
        config.target.model_id,
        revision=config.target.revision,
        local_files_only=config.runtime.local_files_only,
        trust_remote_code=False,
    )
    dataset = load_dataset(
        pin.dataset_id,
        name=pin.name,
        split=pin.split,
        revision=pin.revision,
    )
    text = "\n\n".join(str(row[pin.text_key]) for row in dataset if row[pin.text_key].strip())
    all_token_ids = tokenizer.encode(text, add_special_tokens=False)
    progress_bytes = progress_path.read_bytes()
    progress = json.loads(progress_bytes)
    payload = build_corpus_payload(
        progress=progress,
        all_token_ids=all_token_ids,
        tokenizer=tokenizer,
        source_run=str(progress_path.parents[1]),
        source_progress_sha256=hashlib.sha256(progress_bytes).hexdigest(),
        prefix_tokens=data.wikitext_prefix_length,
        continuation_tokens=data.wikitext_continuation_length,
        judge_model_id=judge_model_id,
        judge_model_revision=judge_model_revision,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if output_path.suffix == ".gz" else open
    with opener(output_path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progress", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge-model-id", default="Qwen/Qwen3-4B")
    parser.add_argument(
        "--judge-model-revision",
        default="1cfa9a7208912126459214e8b04321603b3df60c",
    )
    args = parser.parse_args()
    payload = build_from_artifacts(
        progress_path=args.progress,
        config_path=args.config,
        output_path=args.output,
        judge_model_id=args.judge_model_id,
        judge_model_revision=args.judge_model_revision,
    )
    print(json.dumps({"output": str(args.output), "case_count": payload["case_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
