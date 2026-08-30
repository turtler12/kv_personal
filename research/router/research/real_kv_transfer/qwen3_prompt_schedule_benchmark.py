# pyright: reportMissingImports=false
"""Prompt-level Qwen3 8B -> 32B speculative schedule benchmark.

Mapped caches are used only to score the first proposal block. They are discarded
before generation and can never become authoritative target state. The selected
route is either a fresh native ``target.generate`` or Transformers' upstream
``assistant_model`` path, also from the original prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from .artifacts import sha256_file, write_json_atomic
from .config import load_config
from .modeling import QwenRotaryAdapter, load_pinned_checkpoint
from .qwen3_speculative_greedy_benchmark import (
    DEFAULT_CONFIG,
    HfGreedyBackend,
    _load_prompts,
    _mapped_states,
    _model_pin,
    _source_cache_rope_for_device,
    _token_ids,
    _tokenize,
)
from .mapper import load_mapper_artifact

SCHEMA_VERSION = "qwen3-prompt-schedule-signal/v1"


@dataclass(frozen=True, slots=True)
class GateSignal:
    gate_width: int
    native_agreement: int
    ridge_agreement: int
    direct_agreement: int

    @property
    def mapped_agreement(self) -> int:
        return max(self.ridge_agreement, self.direct_agreement)

    @property
    def mapped_fraction(self) -> float:
        return self.mapped_agreement / self.gate_width


@dataclass(frozen=True, slots=True)
class RouteDecision:
    route: str
    selected_k: int | None
    reason: str


def prefix_agreement(proposals: Sequence[int], predictions: Sequence[int]) -> int:
    """Return consecutive agreement from the start of a proposal block."""

    if len(proposals) != len(predictions):
        raise ValueError("proposals and predictions must have equal length")
    agreed = 0
    for proposal, prediction in zip(proposals, predictions, strict=True):
        if int(proposal) != int(prediction):
            break
        agreed += 1
    return agreed


def select_route(
    signal: GateSignal,
    *,
    assistant_k: int,
    min_mapped_agreement: int,
    require_native_agreement: int = 0,
) -> RouteDecision:
    """Pure scheduling policy. Agreement is a signal, never generated state."""

    if assistant_k <= 0:
        raise ValueError("assistant_k must be positive")
    if not 0 <= min_mapped_agreement <= signal.gate_width:
        raise ValueError("min_mapped_agreement must be within gate width")
    if not 0 <= require_native_agreement <= signal.gate_width:
        raise ValueError("require_native_agreement must be within gate width")
    if signal.mapped_agreement < min_mapped_agreement:
        return RouteDecision("native", None, "mapped_agreement_below_threshold")
    if signal.native_agreement < require_native_agreement:
        return RouteDecision("native", None, "native_agreement_below_threshold")
    return RouteDecision("assistant_model", assistant_k, "agreement_gate_passed")


def _generate(
    model: Any,
    input_ids: Any,
    *,
    max_new_tokens: int,
    eos_token_id: int | None,
    assistant_model: Any | None = None,
    assistant_k: int | None = None,
) -> tuple[int, ...]:
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": input_ids.new_ones(input_ids.shape),
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": eos_token_id,
    }
    if assistant_model is not None:
        assistant_model.generation_config.num_assistant_tokens = assistant_k
        assistant_model.generation_config.num_assistant_tokens_schedule = "constant"
        assistant_model.generation_config.assistant_confidence_threshold = 0.0
        kwargs["assistant_model"] = assistant_model
    output = model.generate(**kwargs)
    prompt_length = int(input_ids.shape[-1])
    return tuple(int(token) for token in output[0, prompt_length:].detach().cpu().tolist())


def _sync(torch: Any, *devices: str) -> None:
    for device in devices:
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(device)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    cfg = load_config(args.config)
    draft_bundle = load_pinned_checkpoint(
        _model_pin(cfg.source), torch_dtype=args.dtype,
        device_map={"": args.draft_device}, local_files_only=args.local_files_only,
    )
    target_bundle = load_pinned_checkpoint(
        _model_pin(cfg.target), torch_dtype=args.dtype,
        device_map={"": args.target_device}, local_files_only=args.local_files_only,
    )
    draft_bundle.model.eval().requires_grad_(False)
    target_bundle.model.eval().requires_grad_(False)
    dtype = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
             "float16": torch.float16, "fp16": torch.float16,
             "float32": torch.float32, "fp32": torch.float32}.get(args.dtype, torch.bfloat16)
    mapper = load_mapper_artifact(args.mapper, device=args.target_device, dtype=dtype)
    draft = HfGreedyBackend(draft_bundle.model, torch=torch, device=args.draft_device)
    target = HfGreedyBackend(target_bundle.model, torch=torch, device=args.target_device)
    source_rope = QwenRotaryAdapter(draft_bundle.model)
    target_rope = QwenRotaryAdapter(target_bundle.model)
    mapping_source_rope = _source_cache_rope_for_device(
        source_model=draft_bundle.model, target_model=target_bundle.model,
        source_rope=source_rope, target_rope=target_rope,
        source_device=args.draft_device, target_device=args.target_device,
    )
    rows: list[dict[str, Any]] = []
    for prompt_index, prompt in enumerate(_load_prompts(args)):
        draft_ids = _tokenize(draft_bundle.tokenizer, prompt, torch=torch, device=args.draft_device)
        target_ids = _tokenize(target_bundle.tokenizer, prompt, torch=torch, device=args.target_device)
        if _token_ids(draft_ids) != _token_ids(target_ids):
            raise ValueError("draft and target token IDs differ")
        eos = target_bundle.tokenizer.eos_token_id
        for repetition in range(-args.warmups, args.repetitions):
            request_started = time.perf_counter()
            # All gate states are temporary. No cache below is passed to generate().
            mapped_draft, mapped_target, _timings = _mapped_states(
                draft_backend=draft, target_backend=target, draft_ids=draft_ids,
                mapper=mapper, source_rope=mapping_source_rope, target_rope=target_rope,
                target_device=args.target_device, torch=torch, mapping_mode=args.mapping_mode,
            )
            proposals = draft.propose(mapped_draft, args.gate_width).tokens
            mapped_predictions = target.verify(mapped_target, proposals).predictions
            _sync(torch, args.draft_device, args.target_device)
            gate_finished = time.perf_counter()
            signal = GateSignal(
                gate_width=args.gate_width,
                native_agreement=0,
                ridge_agreement=(
                    prefix_agreement(proposals, mapped_predictions)
                    if args.mapping_mode == "ridge" else 0
                ),
                direct_agreement=(
                    prefix_agreement(proposals, mapped_predictions)
                    if args.mapping_mode == "direct" else 0
                ),
            )
            decision = select_route(
                signal, assistant_k=args.assistant_k,
                min_mapped_agreement=args.min_mapped_agreement,
                require_native_agreement=args.require_native_agreement,
            )
            gate_overhead_ms = (gate_finished - request_started) * 1000.0
            generation_started = time.perf_counter()
            selected_tokens = _generate(
                target_bundle.model, target_ids, max_new_tokens=args.max_new_tokens,
                eos_token_id=eos,
                assistant_model=(draft_bundle.model if decision.route == "assistant_model" else None),
                assistant_k=decision.selected_k,
            )
            _sync(torch, args.draft_device, args.target_device)
            finished = time.perf_counter()
            total_latency_ms = (finished - request_started) * 1000.0
            generation_ms = (finished - generation_started) * 1000.0
            # Untimed correctness reference, deliberately fresh and authoritative.
            native_tokens = _generate(
                target_bundle.model, target_ids, max_new_tokens=args.max_new_tokens,
                eos_token_id=eos,
            )
            if repetition >= 0:
                rows.append({
                    "prompt_index": prompt_index, "repetition": repetition,
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "gate_overhead_ms": gate_overhead_ms,
                    "selected_route": decision.route, "selected_k": decision.selected_k,
                    "route_reason": decision.reason,
                    "exact_token_equality": selected_tokens == native_tokens,
                    "oracle_native_prefix_agreement": prefix_agreement(
                        proposals, native_tokens[: len(proposals)]
                    ),
                    "total_latency_ms": total_latency_ms,
                    "ttft_proxy_ms": gate_overhead_ms + generation_ms / max(len(selected_tokens), 1),
                    "ttft_proxy_definition": "gate overhead + mean selected-generation time per output token",
                    "generated_tokens": len(selected_tokens),
                    "signal": asdict(signal) | {
                        "mapped_agreement": signal.mapped_agreement,
                        "mapped_fraction": signal.mapped_fraction,
                    },
                })
            write_json_atomic(args.output, {"schema_version": SCHEMA_VERSION, "status": "running", "results": rows})
    payload = {
        "schema_version": SCHEMA_VERSION, "status": "complete",
        "config": str(args.config), "mapper": str(args.mapper),
        "mapper_sha256": sha256_file(args.mapper),
        "draft_model": asdict(cfg.source), "target_model": asdict(cfg.target),
        "draft_device": args.draft_device, "target_device": args.target_device,
        "gate_width": args.gate_width, "assistant_k": args.assistant_k,
        "mapping_mode": args.mapping_mode,
        "min_mapped_agreement": args.min_mapped_agreement,
        "require_native_agreement": args.require_native_agreement,
        "max_new_tokens": args.max_new_tokens,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__},
        "results": rows,
    }
    write_json_atomic(args.output, payload)
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--prompts-file", type=Path)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--gate-width", type=int, default=4)
    parser.add_argument("--mapping-mode", choices=("ridge", "direct"), default="ridge")
    parser.add_argument("--assistant-k", type=int, default=4)
    parser.add_argument("--min-mapped-agreement", type=int, default=2)
    parser.add_argument("--require-native-agreement", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--draft-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    for name in ("gate_width", "assistant_k", "max_new_tokens", "repetitions"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmups < 0:
        parser.error("--warmups must be non-negative")
    for name in ("min_mapped_agreement", "require_native_agreement"):
        if not 0 <= getattr(args, name) <= args.gate_width:
            parser.error(f"--{name.replace('_', '-')} must be between zero and --gate-width")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    payload = run(args)
    print(json.dumps({"status": payload["status"], "rows": len(payload["results"]), "output": str(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
