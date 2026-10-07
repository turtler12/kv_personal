"""Explicit-position autoregressive decoding for OneTriangle chat requests."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from kv_transfer import (
    CachePairs,
    dynamic_cache_from_pairs,
    input_device,
    validate_cache,
)


@dataclass(frozen=True, slots=True)
class DecodeResult:
    token_ids: tuple[int, ...]
    visible_token_ids: tuple[int, ...]
    finish_reason: str
    first_logits: torch.Tensor


def generate_tokens(
    runtime: Any,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int,
    sampling: Mapping[str, Any],
    select_token: Callable[
        [torch.Tensor, Mapping[str, Any], torch.Generator | None], int
    ],
    eos_ids: set[int],
    injected_pairs: CachePairs | None = None,
    prefix_length: int | None = None,
) -> DecodeResult:
    """Convenience entry point shared by benchmarks and the serving engine."""

    initial = initial_target_forward(
        runtime,
        prompt_ids,
        prefix_pairs=injected_pairs,
        prefix_length=prefix_length,
    )
    return generate_from_output(
        runtime,
        initial,
        prompt_length=len(prompt_ids),
        max_tokens=max_tokens,
        sampling=sampling,
        select_token=select_token,
        eos_ids=eos_ids,
    )


def teacher_forced_logits(
    runtime: Any,
    prompt_ids: Sequence[int],
    continuation_ids: Sequence[int],
    *,
    injected_pairs: CachePairs | None = None,
    prefix_length: int | None = None,
) -> torch.Tensor:
    """Return one next-token logit row per teacher-forced continuation token."""

    if not continuation_ids:
        raise ValueError("continuation_ids must contain at least one token")
    initial = initial_target_forward(
        runtime,
        prompt_ids,
        prefix_pairs=injected_pairs,
        prefix_length=prefix_length,
    )
    rows = [initial.logits[0, -1].detach()]
    if len(continuation_ids) == 1:
        return torch.stack(rows)
    device = input_device(runtime)
    step_ids = list(continuation_ids[:-1])
    start = len(prompt_ids)
    positions = torch.arange(
        start, start + len(step_ids), dtype=torch.long, device=device
    )
    attention_mask = torch.ones(
        (1, start + len(step_ids)), dtype=torch.long, device=device
    )
    with torch.inference_mode():
        output = runtime.model(
            input_ids=torch.tensor([step_ids], dtype=torch.long, device=device),
            attention_mask=attention_mask,
            past_key_values=initial.past_key_values,
            cache_position=positions,
            position_ids=positions.unsqueeze(0),
            use_cache=True,
        )
    rows.extend(output.logits[0].unbind(0))
    return torch.stack(rows)


def initial_target_forward(
    runtime: Any,
    prompt_ids: Sequence[int],
    *,
    prefix_pairs: CachePairs | None,
    prefix_length: int | None = None,
    on_prepared: Callable[[], None] | None = None,
) -> Any:
    """Run native full prefill or replay a suffix after an injected prefix.

    With injected cache and no explicit ``prefix_length``, the established N-1
    boundary remains the default.  An explicit P replays ``prompt_ids[P:]`` on
    the target, which lets benchmarks preserve a mapper's trained semantic
    context/query boundary.
    """

    if not prompt_ids:
        raise ValueError("chat template produced no prompt tokens")
    device = input_device(runtime)
    prompt_length = len(prompt_ids)
    if prefix_pairs is None:
        if prefix_length is not None:
            raise ValueError("prefix_length requires injected prefix_pairs")
        input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
        positions = torch.arange(prompt_length, dtype=torch.long, device=device)
        cache = None
    else:
        resolved_prefix = prompt_length - 1 if prefix_length is None else prefix_length
        if isinstance(resolved_prefix, bool) or not isinstance(resolved_prefix, int):
            raise ValueError("prefix_length must be an integer")
        if not 0 <= resolved_prefix < prompt_length:
            raise ValueError("prefix_length must satisfy 0 <= P < prompt length")
        validate_cache(prefix_pairs, runtime, expected_length=resolved_prefix)
        input_ids = torch.tensor(
            [list(prompt_ids[resolved_prefix:])], dtype=torch.long, device=device
        )
        positions = torch.arange(
            resolved_prefix, prompt_length, dtype=torch.long, device=device
        )
        if resolved_prefix == 0:
            cache = None
        else:
            cache = dynamic_cache_from_pairs(prefix_pairs)
            if int(cache.get_seq_length()) != resolved_prefix:
                raise ValueError(
                    "injected cache length does not match prefix_length"
                )
    attention_mask = torch.ones((1, prompt_length), dtype=torch.long, device=device)
    if on_prepared is not None:
        on_prepared()
    with torch.inference_mode():
        return runtime.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            cache_position=positions,
            position_ids=positions.unsqueeze(0),
            use_cache=True,
            logits_to_keep=1,
        )


def generate_from_output(
    runtime: Any,
    initial_output: Any,
    *,
    prompt_length: int,
    max_tokens: int,
    sampling: Mapping[str, Any],
    select_token: Callable[
        [torch.Tensor, Mapping[str, Any], torch.Generator | None], int
    ],
    eos_ids: set[int],
    on_first_token: Callable[[], None] | None = None,
) -> DecodeResult:
    """Sample from boundary logits and advance the request-local mutable cache."""

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    first_logits = initial_output.logits[0, -1].detach()
    generator = None
    if sampling["mode"] == "sample":
        generator = torch.Generator(device=first_logits.device)
        generator.manual_seed(int(sampling["seed"]))
    generated: list[int] = []
    token = select_token(first_logits, sampling, generator)
    generated.append(token)
    if on_first_token is not None:
        on_first_token()
    cache = initial_output.past_key_values
    device = input_device(runtime)
    while len(generated) < max_tokens and token not in eos_ids:
        position = prompt_length + len(generated) - 1
        position_tensor = torch.tensor([position], dtype=torch.long, device=device)
        attention_mask = torch.ones((1, position + 1), dtype=torch.long, device=device)
        step = torch.tensor([[token]], dtype=torch.long, device=device)
        with torch.inference_mode():
            output = runtime.model(
                input_ids=step,
                attention_mask=attention_mask,
                past_key_values=cache,
                cache_position=position_tensor,
                position_ids=position_tensor.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
        token = select_token(output.logits[0, -1], sampling, generator)
        generated.append(token)
        cache = output.past_key_values
    stopped = bool(generated and generated[-1] in eos_ids)
    visible = generated[:-1] if stopped else generated
    return DecodeResult(
        token_ids=tuple(generated),
        visible_token_ids=tuple(visible),
        finish_reason="stop" if stopped else "length",
        first_logits=first_logits,
    )


__all__ = [
    "DecodeResult",
    "generate_from_output",
    "generate_tokens",
    "initial_target_forward",
    "teacher_forced_logits",
]
