#!/usr/bin/env python3
"""Exact greedy DFlash block proposals with explicit target/cache authority.

This is an adjacent, transparent alternative to ``benchmark_dflash_transformers``.
The public DFlash checkpoint makes every block's proposals in one forward pass,
while Qwen3-8B verifies the whole block and is the only source of committed
corrections/bonus tokens. Target features and the two stateful KV caches are
advanced only over the target-authoritative prefix.

The module keeps Transformers/DFlash imports inside runtime functions so its
state machine and cache correction helpers can be tested on CPU-only hosts.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import math
import os
import platform
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_TARGET = "Qwen/Qwen3-8B"
DEFAULT_TARGET_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DEFAULT_DRAFT = "z-lab/Qwen3-8B-DFlash-b16"
DEFAULT_PROMPT = "Explain why the sky appears blue in three concise points."


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return parsed


def longest_matching_prefix(
    proposals: Sequence[int], authoritative: Sequence[int]
) -> int:
    """Number of consecutive DFlash proposals matching target greedy tokens."""
    if len(proposals) != len(authoritative):
        raise ValueError(
            "proposal and authoritative token lists must have equal length"
        )
    matched = 0
    while matched < len(proposals) and proposals[matched] == authoritative[matched]:
        matched += 1
    return matched


@dataclass(frozen=True)
class GreedyCommit:
    """Decision after one target verification forward.

    ``additions`` are tokens after the already-present anchor. ``consumed_inputs``
    is also the number of verified input positions safe to retain in target KV.
    """

    additions: tuple[int, ...]
    accepted_proposals: int
    matched_prefix: int
    consumed_inputs: int
    next_target_token: int
    outcome: str
    stopped: bool


def plan_greedy_commit(
    proposals: Sequence[int],
    posterior: Sequence[int],
    *,
    remaining: int,
    stop_token_ids: Iterable[int] = (),
) -> GreedyCommit:
    """Plan an exact target-authoritative commit for one anchor/proposal block.

    ``posterior[i]`` is the target argmax after verified block input position
    ``i``. Thus it verifies ``proposals[i]`` and ``posterior[prefix]`` is the
    correction (or full-accept bonus). ``remaining`` is the output budget after
    the anchor token that is already committed.
    """
    if remaining <= 0:
        raise ValueError("remaining must be positive")
    if len(posterior) != len(proposals) + 1:
        raise ValueError("posterior must contain one target token per block input")

    prefix = longest_matching_prefix(proposals, posterior[:-1])
    next_target = int(posterior[prefix])
    candidates = [int(token) for token in proposals[:prefix]] + [next_target]
    additions = candidates[:remaining]
    stop_ids = set(stop_token_ids)
    stopped = False
    for index, token in enumerate(additions):
        if token in stop_ids:
            additions = additions[: index + 1]
            stopped = True
            break

    accepted = min(prefix, len(additions))
    return GreedyCommit(
        additions=tuple(additions),
        accepted_proposals=accepted,
        matched_prefix=prefix,
        consumed_inputs=len(additions),
        next_target_token=next_target,
        outcome="correction" if prefix < len(proposals) else "full_accept_bonus",
        stopped=stopped,
    )


def cache_length(cache: Any) -> int:
    return int(cache.get_seq_length())


def crop_cache_to(cache: Any, desired_length: int) -> int:
    """Crop a cache to an absolute length and return discarded positions."""
    if desired_length < 0:
        raise ValueError("desired cache length cannot be negative")
    before = cache_length(cache)
    if before < desired_length:
        raise ValueError(f"cannot grow cache by cropping ({before} < {desired_length})")
    removed = before - desired_length
    if removed:
        cache.crop(desired_length)
        after = cache_length(cache)
        if after != desired_length:
            raise RuntimeError(
                f"cache crop produced length {after}, expected {desired_length}"
            )
    return removed


@dataclass
class HybridState:
    """CPU-testable mirror of target KV, DFlash KV, and pending feature rows."""

    prompt_length: int
    generated: list[int]
    target_cache_length: int
    draft_cache_length: int
    pending_feature_rows: int

    @classmethod
    def after_prefill(cls, prompt_length: int, first_token: int) -> "HybridState":
        state = cls(prompt_length, [int(first_token)], prompt_length, 0, prompt_length)
        state.validate()
        return state

    @property
    def expected_cache_length(self) -> int:
        # The final generated token is the unprocessed anchor.
        return self.prompt_length + len(self.generated) - 1

    def validate(self) -> None:
        expected = self.expected_cache_length
        if self.target_cache_length != expected:
            raise RuntimeError(
                f"target cache is {self.target_cache_length}, expected {expected}"
            )
        if self.draft_cache_length + self.pending_feature_rows != expected:
            raise RuntimeError(
                "draft cache plus pending target features must cover every token "
                f"before the anchor ({self.draft_cache_length} + "
                f"{self.pending_feature_rows} != {expected})"
            )

    def integrate_pending_features(self) -> None:
        self.draft_cache_length += self.pending_feature_rows
        self.pending_feature_rows = 0
        self.validate()

    def commit(self, decision: GreedyCommit) -> None:
        if decision.consumed_inputs != len(decision.additions):
            raise RuntimeError("commit plan has inconsistent consumed input count")
        self.generated.extend(decision.additions)
        self.target_cache_length += decision.consumed_inputs
        self.pending_feature_rows = decision.consumed_inputs
        self.validate()


def summarize(samples: Sequence[float]) -> dict[str, Any]:
    if not samples:
        return {"samples": [], "median": None, "mean": None, "p95": None}
    ordered = sorted(samples)
    p95_index = max(0, min(len(ordered) - 1, math.ceil(len(ordered) * 0.95) - 1))
    return {
        "samples": list(samples),
        "median": statistics.median(samples),
        "mean": statistics.fmean(samples),
        "p95": ordered[p95_index],
    }


def compare_token_ids(
    candidate: Sequence[int], native: Sequence[int]
) -> dict[str, Any]:
    common = 0
    for left, right in zip(candidate, native):
        if left != right:
            break
        common += 1
    return {
        "exact_match": list(candidate) == list(native),
        "common_prefix_tokens": common,
        "candidate_tokens": len(candidate),
        "native_tokens": len(native),
    }


def load_prompts(values: Sequence[str], prompts_file: Path | None) -> list[str]:
    prompts = [value for value in values if value.strip()]
    if prompts_file is not None:
        prompts.extend(
            line.strip()
            for line in prompts_file.read_text().splitlines()
            if line.strip()
        )
    return prompts or [DEFAULT_PROMPT]


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _draft_value(config: Any, name: str, default: Any = None) -> Any:
    nested = getattr(config, "dflash_config", None) or {}
    return nested.get(name, getattr(config, name, default))


def _target_feature(
    hidden_states: Sequence[Any], layer_ids: Sequence[int], torch: Any
) -> Any:
    """Capture the public DFlash target feature convention (layer id + 1)."""
    if not layer_ids:
        raise ValueError("DFlash target_layer_ids cannot be empty")
    highest = max(layer_ids) + 1
    if len(hidden_states) <= highest:
        raise ValueError(
            f"target returned {len(hidden_states)} hidden-state entries, need index {highest}"
        )
    return torch.cat([hidden_states[layer_id + 1] for layer_id in layer_ids], dim=-1)


def _new_dynamic_cache(config: Any) -> Any:
    from transformers import DynamicCache

    try:
        cache = DynamicCache(config=config)
    except TypeError as error:
        raise RuntimeError(
            "This harness requires the current DynamicCache(config=...) API. "
            "Install the DFlash package's Transformers dependency."
        ) from error
    activate = getattr(cache, "activate_past_recording", None)
    if activate is not None:
        activate()
    return cache


def _output_head(target: Any) -> Any:
    head = getattr(target, "lm_head", None)
    return head if head is not None else target.get_output_embeddings()


def _sync(torch: Any, devices: Sequence[Any]) -> None:
    seen: set[str] = set()
    for device in devices:
        if device.type == "cuda" and str(device) not in seen:
            torch.cuda.synchronize(device)
            seen.add(str(device))


def _stop_token_ids(target: Any, tokenizer: Any) -> list[int]:
    value = getattr(target.generation_config, "eos_token_id", None)
    if value is None:
        value = tokenizer.eos_token_id
    if value is None:
        return []
    return [int(value)] if isinstance(value, int) else [int(item) for item in value]


def _tokenize_prompt(tokenizer: Any, prompt: str, device: Any) -> Any:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(text, return_tensors="pt", add_special_tokens=False).to(
        device
    )


class ExactDFlashHybrid:
    """One-pass DFlash proposer plus exact, stateful greedy target verifier."""

    def __init__(
        self,
        *,
        torch: Any,
        target: Any,
        draft: Any,
        target_device: Any,
        draft_device: Any,
    ):
        self.torch = torch
        self.target = target
        self.draft = draft
        self.target_device = target_device
        self.draft_device = draft_device
        self.layer_ids = [int(value) for value in draft.target_layer_ids]
        self.block_size = int(draft.block_size)
        self.mask_token_id = int(draft.mask_token_id)
        self.embedding_scale = float(
            _draft_value(draft.config, "input_embedding_scale", 1.0)
        )
        architecture = type(draft).__name__
        if architecture != "DFlashDraftModel":
            raise ValueError(
                "This exact hybrid currently supports DFlashDraftModel checkpoints, "
                f"not {architecture}; use z-lab/Qwen3-8B-DFlash-b16."
            )

    def _transfer_feature(self, feature: Any) -> Any:
        return feature.to(
            self.draft_device, non_blocking=self.target_device != self.draft_device
        )

    def _parallel_proposals(
        self,
        *,
        anchor: int,
        width: int,
        absolute_anchor_position: int,
        pending_target_feature: Any,
        draft_cache: Any,
    ) -> tuple[list[int], dict[str, Any]]:
        """Produce all ``width - 1`` tokens in exactly one DFlash forward."""
        torch = self.torch
        block_ids = torch.full(
            (1, width), self.mask_token_id, dtype=torch.long, device=self.target_device
        )
        block_ids[:, 0] = anchor
        embedding = self.target.get_input_embeddings()(block_ids) * self.embedding_scale
        noise_embedding = embedding.to(
            self.draft_device, non_blocking=self.target_device != self.draft_device
        )
        context_rows = int(pending_target_feature.shape[1])
        position_ids = torch.arange(
            absolute_anchor_position - context_rows,
            absolute_anchor_position + width,
            dtype=torch.long,
            device=self.draft_device,
        ).unsqueeze(0)
        before = cache_length(draft_cache)
        draft_hidden = self.draft(
            target_hidden=pending_target_feature,
            noise_embedding=noise_embedding,
            position_ids=position_ids,
            past_key_values=draft_cache,
            use_cache=True,
        )[:, 1 - width :, :]
        speculative_length = cache_length(draft_cache)
        discarded = crop_cache_to(draft_cache, absolute_anchor_position)

        # DFlash shares the target LM head. For split devices, transfer the small
        # block hidden state instead of duplicating the full vocabulary head.
        head_hidden = draft_hidden.to(
            self.target_device, non_blocking=self.target_device != self.draft_device
        )
        logits = self.draft.compute_logits(head_hidden, _output_head(self.target))
        proposals = logits.argmax(dim=-1)[0].tolist()
        if len(proposals) != width - 1:
            raise RuntimeError(
                f"DFlash returned {len(proposals)} proposals for width {width}"
            )
        return [int(token) for token in proposals], {
            "draft_cache_before": before,
            "draft_cache_speculative": speculative_length,
            "draft_cache_kept": absolute_anchor_position,
            "draft_cache_discarded": discarded,
            "target_feature_rows": context_rows,
            "target_feature_width": int(pending_target_feature.shape[-1]),
            "proposal_forward_calls": 1,
        }

    def generate(
        self,
        input_ids: Any,
        *,
        max_new_tokens: int,
        block_size: int,
        stop_token_ids: Sequence[int],
    ) -> dict[str, Any]:
        with self.torch.inference_mode():
            return self._generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                block_size=block_size,
                stop_token_ids=stop_token_ids,
            )

    def _generate(
        self,
        input_ids: Any,
        *,
        max_new_tokens: int,
        block_size: int,
        stop_token_ids: Sequence[int],
    ) -> dict[str, Any]:
        torch = self.torch
        if input_ids.shape[0] != 1:
            raise ValueError("exact DFlash hybrid currently requires batch size 1")
        if not 2 <= block_size <= self.block_size:
            raise ValueError(f"block_size must be in [2, {self.block_size}]")

        input_ids = input_ids.to(self.target_device)
        prompt_length = int(input_ids.shape[1])
        target_cache = _new_dynamic_cache(self.target.config)
        draft_cache = _new_dynamic_cache(self.draft.config)
        devices = [self.target_device, self.draft_device]

        _sync(torch, devices)
        started = time.perf_counter()
        prefill_output = self.target(
            input_ids,
            position_ids=torch.arange(
                prompt_length, device=self.target_device
            ).unsqueeze(0),
            past_key_values=target_cache,
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=True,
            return_dict=True,
        )
        first_token = int(prefill_output.logits[:, -1].argmax(dim=-1).item())
        pending_feature = self._transfer_feature(
            _target_feature(prefill_output.hidden_states, self.layer_ids, torch)
        )
        crop_cache_to(target_cache, prompt_length)
        state = HybridState.after_prefill(prompt_length, first_token)
        _sync(torch, devices)
        prefill_seconds = time.perf_counter() - started

        stop_ids = set(stop_token_ids)
        stopped = first_token in stop_ids
        trace: list[dict[str, Any]] = []
        proposed_total = 0
        accepted_total = 0
        verifier_calls = 0
        feature_rows_total = prompt_length
        feature_bytes = pending_feature.numel() * pending_feature.element_size()
        feature_bytes_captured = feature_bytes
        cross_device_feature_bytes = (
            feature_bytes if self.target_device != self.draft_device else 0
        )
        decode_started = time.perf_counter()

        while len(state.generated) < max_new_tokens and not stopped:
            state.validate()
            remaining = max_new_tokens - len(state.generated)
            width = min(block_size, remaining + 1)
            proposals, proposal_trace = self._parallel_proposals(
                anchor=state.generated[-1],
                width=width,
                absolute_anchor_position=state.expected_cache_length,
                pending_target_feature=pending_feature,
                draft_cache=draft_cache,
            )
            state.integrate_pending_features()
            if cache_length(draft_cache) != state.draft_cache_length:
                raise RuntimeError("runtime DFlash cache diverged from state ledger")

            block_ids = torch.tensor(
                [[state.generated[-1], *proposals]],
                dtype=torch.long,
                device=self.target_device,
            )
            positions = torch.arange(
                state.expected_cache_length,
                state.expected_cache_length + width,
                dtype=torch.long,
                device=self.target_device,
            ).unsqueeze(0)
            target_before = cache_length(target_cache)
            output = self.target(
                block_ids,
                position_ids=positions,
                past_key_values=target_cache,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            verifier_calls += 1
            target_speculative = cache_length(target_cache)
            posterior = [
                int(token) for token in output.logits.argmax(dim=-1)[0].tolist()
            ]
            decision = plan_greedy_commit(
                proposals,
                posterior,
                remaining=remaining,
                stop_token_ids=stop_ids,
            )
            desired_target_length = (
                state.expected_cache_length + decision.consumed_inputs
            )
            target_discarded = crop_cache_to(target_cache, desired_target_length)
            next_feature = _target_feature(output.hidden_states, self.layer_ids, torch)[
                :, : decision.consumed_inputs, :
            ]
            pending_feature = self._transfer_feature(next_feature)

            proposed_total += len(proposals)
            accepted_total += decision.accepted_proposals
            feature_rows_total += decision.consumed_inputs
            next_feature_bytes = (
                pending_feature.numel() * pending_feature.element_size()
            )
            feature_bytes_captured += next_feature_bytes
            if self.target_device != self.draft_device:
                cross_device_feature_bytes += next_feature_bytes
            trace.append(
                {
                    "iteration": len(trace),
                    "anchor_position": state.expected_cache_length,
                    "verify_width": width,
                    "proposed_tokens": len(proposals),
                    "matched_prefix": decision.matched_prefix,
                    "accepted_proposals": decision.accepted_proposals,
                    "committed_after_anchor": len(decision.additions),
                    "outcome": decision.outcome,
                    "correction_or_bonus_token": decision.next_target_token,
                    "target_cache_before": target_before,
                    "target_cache_speculative": target_speculative,
                    "target_cache_kept": desired_target_length,
                    "target_cache_discarded": target_discarded,
                    **proposal_trace,
                }
            )
            state.commit(decision)
            if cache_length(target_cache) != state.target_cache_length:
                raise RuntimeError("runtime target cache diverged from state ledger")
            stopped = decision.stopped

        _sync(torch, devices)
        total_seconds = time.perf_counter() - started
        decode_seconds = time.perf_counter() - decode_started
        tokens = state.generated[:max_new_tokens]
        return {
            "token_ids": tokens,
            "num_input_tokens": prompt_length,
            "num_output_tokens": len(tokens),
            "elapsed_ms": total_seconds * 1000.0,
            "prefill_ms": prefill_seconds * 1000.0,
            "decode_ms": decode_seconds * 1000.0,
            "decode_tokens_per_second": len(tokens) / decode_seconds
            if decode_seconds
            else None,
            "proposed_tokens": proposed_total,
            "accepted_proposals": accepted_total,
            "proposal_acceptance_rate": accepted_total / proposed_total
            if proposed_total
            else None,
            "target_verifier_calls": verifier_calls,
            "target_feature_rows_captured": feature_rows_total,
            "target_feature_bytes_captured": feature_bytes_captured,
            "cross_device_target_feature_bytes": cross_device_feature_bytes,
            "target_feature_layer_ids": self.layer_ids,
            "one_pass_proposal_forwards": sum(
                row["proposal_forward_calls"] for row in trace
            ),
            "stopped_on_target_eos": stopped,
            "final_state": asdict(state),
            "iterations": trace,
        }


def _native_once(
    *,
    torch: Any,
    target: Any,
    input_ids: Any,
    max_new_tokens: int,
    seed: int,
    device: Any,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    _sync(torch, [device])
    started = time.perf_counter()
    output = target.generate(
        input_ids,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        use_cache=True,
    )
    _sync(torch, [device])
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    tokens = [int(token) for token in output[0, input_ids.shape[1] :].tolist()]
    return {
        "token_ids": tokens,
        "num_input_tokens": int(input_ids.shape[1]),
        "num_output_tokens": len(tokens),
        "elapsed_ms": elapsed_ms,
    }


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "source-tree/uninstalled"


def _model_metadata(
    model: Any, requested_id: str, revision: str | None
) -> dict[str, Any]:
    parameters = list(model.parameters())
    config = model.config
    return {
        "requested_id": requested_id,
        "requested_revision": revision,
        "resolved_revision": getattr(config, "_commit_hash", None),
        "architecture": type(model).__name__,
        "parameter_count": sum(parameter.numel() for parameter in parameters),
        "dtype": str(parameters[0].dtype) if parameters else None,
        "device": str(parameters[0].device) if parameters else None,
    }


def _hardware_metadata(torch: Any, devices: Sequence[Any]) -> dict[str, Any]:
    unique = list(dict.fromkeys(str(device) for device in devices))
    cuda_devices = []
    for value in unique:
        device = torch.device(value)
        index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        props = torch.cuda.get_device_properties(index)
        cuda_devices.append(
            {
                "device": value,
                "name": props.name,
                "total_memory_bytes": props.total_memory,
                "compute_capability": f"{props.major}.{props.minor}",
            }
        )
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "visible_cuda_device_count": torch.cuda.device_count(),
        "devices": cuda_devices,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_TARGET)
    parser.add_argument("--draft", default=DEFAULT_DRAFT)
    parser.add_argument("--model-revision", default=DEFAULT_TARGET_REVISION)
    parser.add_argument("--draft-revision")
    parser.add_argument("--target-device", default="cuda:0")
    parser.add_argument("--draft-device", default="cuda:0")
    parser.add_argument("--block-size", type=positive_int, default=16)
    parser.add_argument("--max-new-tokens", type=positive_int, default=256)
    parser.add_argument("--warmups", type=positive_int, default=1)
    parser.add_argument("--repetitions", type=positive_int, default=3)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not args.target_device.startswith("cuda") or not args.draft_device.startswith(
        "cuda"
    ):
        raise ValueError("benchmark timing requires CUDA target and draft devices")
    if args.block_size < 2:
        raise ValueError("block size must be at least 2 for parallel DFlash proposals")


def _load_models(args: argparse.Namespace, torch: Any) -> tuple[Any, Any, Any]:
    try:
        from dflash.model import DFlashDraftModel
    except ImportError as error:
        raise RuntimeError(
            "Install the public DFlash source first: pip install git+https://github.com/z-lab/dflash.git"
        ) from error
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    common = {"local_files_only": args.local_files_only}
    target = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            revision=args.model_revision,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            **common,
        )
        .to(torch.device(args.target_device))
        .eval()
        .requires_grad_(False)
    )
    config = AutoConfig.from_pretrained(
        args.draft, revision=args.draft_revision, **common
    )
    if "DFlashDraftModel" not in (config.architectures or []):
        raise ValueError(
            f"{args.draft} is not a DFlashDraftModel checkpoint: {config.architectures}"
        )
    draft = (
        DFlashDraftModel.from_pretrained(
            args.draft,
            revision=args.draft_revision,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            **common,
        )
        .to(torch.device(args.draft_device))
        .eval()
        .requires_grad_(False)
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.model_revision, **common
    )
    return target, draft, tokenizer


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers

    validate_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the DFlash hybrid benchmark")
    target, draft, tokenizer = _load_models(args, torch)
    target_device = torch.device(args.target_device)
    draft_device = torch.device(args.draft_device)
    engine = ExactDFlashHybrid(
        torch=torch,
        target=target,
        draft=draft,
        target_device=target_device,
        draft_device=draft_device,
    )
    if args.block_size > engine.block_size:
        raise ValueError(
            f"block size {args.block_size} exceeds checkpoint maximum {engine.block_size}"
        )

    prompts = load_prompts(args.prompt, args.prompts_file)
    stop_ids = _stop_token_ids(target, tokenizer)
    native_runs: list[dict[str, Any]] = []
    hybrid_runs: list[dict[str, Any]] = []
    exact_failure_count = 0

    for prompt_index, prompt in enumerate(prompts):
        input_ids = _tokenize_prompt(tokenizer, prompt, target_device)
        for warmup in range(args.warmups):
            seed = args.seed + warmup
            _native_once(
                torch=torch,
                target=target,
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                seed=seed,
                device=target_device,
            )
            torch.manual_seed(seed)
            engine.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                block_size=args.block_size,
                stop_token_ids=stop_ids,
            )

        for repetition in range(args.repetitions):
            seed = args.seed + repetition
            native = _native_once(
                torch=torch,
                target=target,
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                seed=seed,
                device=target_device,
            )
            native.update(
                {
                    "prompt_index": prompt_index,
                    "prompt": prompt,
                    "repetition": repetition,
                }
            )
            torch.manual_seed(seed)
            hybrid = engine.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                block_size=args.block_size,
                stop_token_ids=stop_ids,
            )
            comparison = compare_token_ids(hybrid["token_ids"], native["token_ids"])
            hybrid.update(
                {
                    "prompt_index": prompt_index,
                    "prompt": prompt,
                    "repetition": repetition,
                    "native_comparison": comparison,
                    "paired_speedup_vs_native": native["elapsed_ms"]
                    / hybrid["elapsed_ms"],
                }
            )
            exact_failure_count += not comparison["exact_match"]
            native_runs.append(native)
            hybrid_runs.append(hybrid)

    payload = {
        "schema_version": "exact-dflash-hybrid/v1",
        "created_at_unix": time.time(),
        "configuration": {
            "block_size": args.block_size,
            "checkpoint_block_size": engine.block_size,
            "max_new_tokens": args.max_new_tokens,
            "warmups": args.warmups,
            "repetitions": args.repetitions,
            "seed": args.seed,
            "temperature": 0.0,
            "reasoning": "off",
            "prompt_count": len(prompts),
            "target_device": args.target_device,
            "draft_device": args.draft_device,
            "stop_token_ids": stop_ids,
            "target_authority": "target greedy argmax at every committed position",
            "proposal_mode": "one DFlash forward for all non-anchor block positions",
        },
        "models": {
            "target": _model_metadata(target, args.model, args.model_revision),
            "draft": _model_metadata(draft, args.draft, args.draft_revision),
        },
        "dflash_public_interface": {
            "target_layer_ids": engine.layer_ids,
            "mask_token_id": engine.mask_token_id,
            "input_embedding_scale": engine.embedding_scale,
            "source_file": inspect.getsourcefile(type(draft)),
        },
        "software": {
            "dflash": _package_version("dflash"),
            "transformers": transformers.__version__,
        },
        "hardware": _hardware_metadata(torch, [target_device, draft_device]),
        "exactness": {
            "all_runs_exact": exact_failure_count == 0,
            "exact_matches": len(hybrid_runs) - exact_failure_count,
            "comparisons": len(hybrid_runs),
        },
        "summary": {
            "native_elapsed_ms": summarize([row["elapsed_ms"] for row in native_runs]),
            "hybrid_elapsed_ms": summarize([row["elapsed_ms"] for row in hybrid_runs]),
            "paired_speedup_vs_native": summarize(
                [row["paired_speedup_vs_native"] for row in hybrid_runs]
            ),
            "proposal_acceptance_rate": summarize(
                [
                    row["proposal_acceptance_rate"]
                    for row in hybrid_runs
                    if row["proposal_acceptance_rate"] is not None
                ]
            ),
            "accepted_proposals": summarize(
                [row["accepted_proposals"] for row in hybrid_runs]
            ),
        },
        "native_target_generate_runs": native_runs,
        "exact_dflash_hybrid_runs": hybrid_runs,
    }
    atomic_write_json(args.output, payload)
    if exact_failure_count:
        raise RuntimeError(
            f"exactness invariant failed in {exact_failure_count}/{len(hybrid_runs)} runs; "
            f"diagnostic JSON was written to {args.output}"
        )
    return payload


def main() -> int:
    args = build_parser().parse_args()
    run(args)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
