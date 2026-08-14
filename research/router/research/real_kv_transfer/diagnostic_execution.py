"""Real-checkpoint diagnostic execution for fitted KV-transfer mappers.

This module is deliberately isolated from the existing pipeline entrypoints.  It
uses their public and private helpers, but keeps replay orchestration injectable
so CPU tests can validate the metric wiring without loading large checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .evaluate import (
    kl_divergence_from_logits,
    oracle_forced_multistep_fidelity,
    top1_agreement,
)
from .execution import (
    _attention_cosines_by_layer,
    _boundary_variants,
    _clone_legacy,
    _greedy_rollout,
    _score_continuation,
)
from .k_replay import ReplayMetrics, run_replay
from .mapper import load_mapper_artifact
from .modeling import QwenRotaryAdapter
from .pipeline import RealKvTransferPipeline
from .cache_adapter import create_dynamic_cache, to_legacy_cache

SCHEMA_VERSION = "kv-transfer-diagnostic-execution/v1"
DIAGNOSTIC_SPLIT = "diagnostic_validation"


def _torch() -> Any:
    import torch

    return torch


def token_hash(tokens: Sequence[int]) -> str:
    return hashlib.sha256(",".join(str(int(token)) for token in tokens).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class DiagnosticChunk:
    tokens: tuple[int, ...]
    token_offset: int
    token_sha256: str
    exact_id: str
    split: str = DIAGNOSTIC_SPLIT

    def to_sample(self) -> dict[str, Any]:
        return {
            "tokens": list(self.tokens),
            "token_offset": self.token_offset,
            "token_hash": self.token_sha256,
            "token_sha256": self.token_sha256,
            "exact_id": self.exact_id,
            "split": self.split,
        }


def load_diagnostic_validation_chunks(
    *,
    tokenizer: Any,
    dataset_loader: Callable[..., Any] | None = None,
    dataset_id: str = "Salesforce/wikitext",
    name: str | None = "wikitext-103-raw-v1",
    split: str = "validation",
    revision: str | None = None,
    text_key: str = "text",
    chunk_length: int,
    count: int,
    chunk_offset: int,
) -> list[DiagnosticChunk]:
    """Load fresh disjoint WikiText chunks after ``chunk_offset``.

    ``chunk_offset`` is counted in complete chunks.  Starting after that offset
    makes it easy to reserve low-index chunks for final evaluation and prove the
    replay split never consumes them.  The returned samples retain token offsets
    and content hashes for auditability.
    """

    if chunk_length <= 0 or count < 0 or chunk_offset < 0:
        raise ValueError("chunk_length must be positive and count/chunk_offset non-negative")
    if dataset_loader is None:
        from datasets import load_dataset as dataset_loader

    kwargs: dict[str, Any] = {"path": dataset_id, "split": split}
    if name is not None:
        kwargs["name"] = name
    if revision is not None:
        kwargs["revision"] = revision
    dataset = dataset_loader(**kwargs)
    text = "\n\n".join(str(row[text_key]) for row in dataset if str(row[text_key]).strip())
    token_ids = [int(token) for token in tokenizer.encode(text, add_special_tokens=False)]
    chunks: list[DiagnosticChunk] = []
    first_chunk = chunk_offset + 1
    for sample_index in range(count):
        chunk_index = first_chunk + sample_index
        start = chunk_index * chunk_length
        chunk = token_ids[start : start + chunk_length]
        if len(chunk) != chunk_length:
            raise ValueError(f"WikiText diagnostic split supplied only {len(chunks)} complete chunks")
        digest = token_hash(chunk)
        chunks.append(
            DiagnosticChunk(
                tokens=tuple(chunk),
                token_offset=start,
                token_sha256=digest,
                exact_id=f"wikitext:{split}:chunk-{chunk_index}:offset-{start}:sha256-{digest[:16]}",
            )
        )
    return chunks


def _sync(device: Any | None = None) -> None:
    torch = _torch()
    if torch.cuda.is_available():
        torch.cuda.synchronize(device)


def oracle_forced_decode_logits(
    model: Any,
    oracle_logits: Any,
    oracle_cache: Any,
    candidate_logits: Any,
    candidate_cache: Any,
    *,
    steps: int,
) -> tuple[Any, Any, list[int]]:
    """True oracle-forced decoding.

    At every step the target oracle greedy token is fed into both caches.  The
    function returns the next-step logits collected from the oracle and candidate
    paths, plus the oracle tokens used for forcing.
    """

    torch = _torch()
    oracle_dynamic = create_dynamic_cache(_clone_legacy(oracle_cache))
    candidate_dynamic = create_dynamic_cache(_clone_legacy(candidate_cache))
    position = int(to_legacy_cache(oracle_cache)[0][0].shape[2])
    ref_next = oracle_logits
    cand_next = candidate_logits
    ref_logits = []
    cand_logits = []
    forced: list[int] = []
    for offset in range(steps):
        ref_logits.append(ref_next.detach())
        cand_logits.append(cand_next.detach())
        token = torch.argmax(ref_next, dim=-1, keepdim=True)
        forced.append(int(token.item()))
        cache_position = torch.tensor([position + offset], device=token.device, dtype=torch.long)
        with torch.inference_mode():
            ref_out = model(
                input_ids=token,
                past_key_values=oracle_dynamic,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
            )
            cand_out = model(
                input_ids=token,
                past_key_values=candidate_dynamic,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
            )
        oracle_dynamic = ref_out.past_key_values
        candidate_dynamic = cand_out.past_key_values
        ref_next = ref_out.logits[:, -1, :]
        cand_next = cand_out.logits[:, -1, :]
    return torch.stack(ref_logits, dim=-2), torch.stack(cand_logits, dim=-2), forced


def _common_prefix(first: Sequence[int], second: Sequence[int]) -> int:
    for index, (left, right) in enumerate(zip(first, second, strict=False)):
        if int(left) != int(right):
            return index
    return min(len(first), len(second))


class DiagnosticReplayEvaluator:
    """Stateful evaluator that loads each mapper-k artifact once."""

    def __init__(
        self,
        *,
        source_model: Any,
        target_model: Any,
        mapper_paths: Mapping[int, Path],
        device: str,
        source_rope: Any | None = None,
        target_rope: Any | None = None,
        rollout_tokens: int = 32,
        checkpoints: Sequence[int] = (1, 8, 32, 128),
        mapper_loader: Callable[..., Any] = load_mapper_artifact,
        boundary_fn: Callable[..., Any] = _boundary_variants,
        score_continuation_fn: Callable[..., float] = _score_continuation,
        greedy_rollout_fn: Callable[..., list[int]] = _greedy_rollout,
        oracle_forced_fn: Callable[..., tuple[Any, Any, list[int]]] = oracle_forced_decode_logits,
        attention_cosine_fn: Callable[..., list[float]] = _attention_cosines_by_layer,
    ) -> None:
        self.source_model = source_model
        self.target_model = target_model
        self.device = device
        self.source_rope = source_rope if source_rope is not None else QwenRotaryAdapter(source_model)
        self.target_rope = target_rope if target_rope is not None else QwenRotaryAdapter(target_model)
        self.rollout_tokens = int(rollout_tokens)
        self.checkpoints = tuple(int(item) for item in checkpoints)
        self.boundary_fn = boundary_fn
        self.score_continuation_fn = score_continuation_fn
        self.greedy_rollout_fn = greedy_rollout_fn
        self.oracle_forced_fn = oracle_forced_fn
        self.attention_cosine_fn = attention_cosine_fn
        self.mappers = {int(k): mapper_loader(path, device=device) for k, path in mapper_paths.items()}

    def __call__(self, k: int, sample: Mapping[str, Any]) -> ReplayMetrics:
        torch = _torch()
        mapper = self.mappers[int(k)]
        tokens = torch.tensor([list(map(int, sample["tokens"]))], device=self.device, dtype=torch.long)
        if tokens.shape[1] < 3:
            raise ValueError("diagnostic samples need at least prefix, boundary, and continuation tokens")
        midpoint = max(2, tokens.shape[1] // 2)
        prompt_tokens = tokens[:, :midpoint]
        continuation = tokens[:, midpoint:]
        _sync()
        started = time.perf_counter()
        variants = self.boundary_fn(
            self.source_model,
            self.target_model,
            mapper,
            prompt_tokens,
            source_rope=self.source_rope,
            target_rope=self.target_rope,
        )
        _sync()
        mapping_time = time.perf_counter() - started
        oracle_logits = variants.logits["oracle"]
        mapped_logits = variants.logits["mapped"]
        next_kl = kl_divergence_from_logits(oracle_logits, mapped_logits)
        next_top1 = top1_agreement(oracle_logits, mapped_logits)
        nll = self.score_continuation_fn(
            self.target_model,
            mapped_logits,
            variants.caches["mapped"],
            continuation,
        )
        oracle_nll = self.score_continuation_fn(
            self.target_model,
            oracle_logits,
            variants.caches["oracle"],
            continuation,
        )
        ppl = math.exp(float(nll)) if math.isfinite(float(nll)) else float("inf")
        oracle_ppl = math.exp(float(oracle_nll)) if math.isfinite(float(oracle_nll)) else float("inf")
        attention = self.attention_cosine_fn(variants.attentions["oracle"], variants.attentions["mapped"])
        attention_cosine = float(np.mean(attention)) if attention else None
        rollout_steps = min(self.rollout_tokens, max(1, int(continuation.shape[1])))
        oracle_rollout = self.greedy_rollout_fn(
            self.target_model, oracle_logits, variants.caches["oracle"], tokens=rollout_steps
        )
        mapped_rollout = self.greedy_rollout_fn(
            self.target_model, mapped_logits, variants.caches["mapped"], tokens=rollout_steps
        )
        prefix = _common_prefix(oracle_rollout, mapped_rollout)
        agreement = prefix / rollout_steps if rollout_steps else 1.0
        forced_steps = min(max(self.checkpoints), rollout_steps)
        ref, cand, forced_tokens = self.oracle_forced_fn(
            self.target_model,
            oracle_logits,
            variants.caches["oracle"],
            mapped_logits,
            variants.caches["mapped"],
            steps=forced_steps,
        )
        forced = oracle_forced_multistep_fidelity(ref, cand, checkpoints=self.checkpoints)
        checkpoint_kl = tuple(
            float(forced["checkpoints"][checkpoint]["mean_kl_from_oracle"])
            for checkpoint in self.checkpoints
        )
        final_checkpoint = self.checkpoints[-1]
        return ReplayMetrics(
            next_token_kl=float(next_kl),
            next_token_top1_agreement=float(next_top1),
            oracle_forced_checkpoint_kl=checkpoint_kl,
            continuation_nll=float(nll),
            continuation_perplexity=float(ppl),
            attention_cosine=attention_cosine,
            mapping_time_s=float(mapping_time),
            common_prefix_token_agreement=float(agreement),
            multistep_kl=float(forced["checkpoints"][final_checkpoint]["mean_kl_from_oracle"]),
            extras={
                "boundary_kl": float(next_kl),
                "boundary_top1_agreement": float(next_top1),
                "continuation_oracle_nll": float(oracle_nll),
                "continuation_nll_ratio": float(nll / oracle_nll) if oracle_nll else float("inf"),
                "continuation_oracle_perplexity": float(oracle_ppl),
                "continuation_perplexity_ratio": float(ppl / oracle_ppl) if oracle_ppl else float("inf"),
                "attention_cosines_by_layer": [float(value) for value in attention],
                "oracle_greedy_rollout": [int(value) for value in oracle_rollout],
                "mapped_greedy_rollout": [int(value) for value in mapped_rollout],
                "common_prefix_tokens": int(prefix),
                "oracle_forced_tokens": [int(value) for value in forced_tokens],
                "oracle_forced": forced,
            },
        )


def _mapper_paths(run_dir: Path, checkpoints: Sequence[int]) -> dict[int, Path]:
    result = {}
    for k in checkpoints:
        matches = sorted(run_dir.rglob(f"mapper-k{int(k)}.safetensors"))
        if not matches:
            raise FileNotFoundError(f"could not find mapper-k{int(k)}.safetensors under {run_dir}")
        result[int(k)] = matches[0]
    return result


def run_real_replay(
    *,
    config_path: Path,
    run_dir: Path,
    output: Path,
    count: int,
    chunk_offset: int,
    checkpoints: Sequence[int] | None = None,
    rollout_tokens: int = 32,
    baseline_k: int | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    pipeline = RealKvTransferPipeline(config, run_dir, enforce_acceptance_hardware=False)
    source = pipeline.load_model(config.source)
    target = pipeline.load_model(config.target)
    candidate_ks = tuple(int(k) for k in (checkpoints or config.transfer.k_candidates))
    baseline = int(baseline_k if baseline_k is not None else candidate_ks[0])
    chunk_length = config.data.wikitext_prefix_length + config.data.wikitext_continuation_length
    chunks = load_diagnostic_validation_chunks(
        tokenizer=target.tokenizer,
        dataset_id=config.data.wikitext.dataset_id,
        name=config.data.wikitext.name,
        split=config.data.wikitext.split,
        revision=config.data.wikitext.revision,
        text_key=config.data.wikitext.text_key,
        chunk_length=chunk_length,
        count=count,
        chunk_offset=chunk_offset,
    )
    device = "cuda" if _torch().cuda.is_available() else "cpu"
    evaluator = DiagnosticReplayEvaluator(
        source_model=source.model,
        target_model=target.model,
        mapper_paths=_mapper_paths(run_dir, candidate_ks),
        device=device,
        rollout_tokens=rollout_tokens,
    )
    return run_replay(
        [chunk.to_sample() for chunk in chunks],
        candidate_ks,
        baseline,
        output,
        evaluator,
        split=DIAGNOSTIC_SPLIT,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run real-checkpoint KV-transfer diagnostic replay")
    sub = parser.add_subparsers(dest="command")
    replay = sub.add_parser("replay", help="run diagnostic_validation k replay")
    replay.add_argument("--config", type=Path, required=True)
    replay.add_argument("--run-dir", type=Path, required=True)
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--count", type=int, required=True)
    replay.add_argument("--chunk-offset", type=int, required=True)
    replay.add_argument("--checkpoints", type=int, nargs="+", default=None, help="candidate k values")
    replay.add_argument("--rollout-tokens", type=int, default=32)
    replay.add_argument("--baseline-k", type=int, default=None)
    args = parser.parse_args(argv)
    if args.command != "replay":
        parser.print_help()
        raise SystemExit(2)
    result = run_real_replay(
        config_path=args.config,
        run_dir=args.run_dir,
        output=args.output,
        count=args.count,
        chunk_offset=args.chunk_offset,
        checkpoints=args.checkpoints,
        rollout_tokens=args.rollout_tokens,
        baseline_k=args.baseline_k,
    )
    print(json.dumps({"schema_version": SCHEMA_VERSION, "output": str(args.output), "selection": result.get("selection")}, indent=2))


if __name__ == "__main__":
    main()
