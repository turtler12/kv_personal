"""Minimal real-weight Qwen3.5 source-to-receiver continuation path.

The transfer boundary is explicit: the source prefills a non-empty prefix, its
native cache is snapshotted as :class:`Qwen35Cache`, the structured mapper fills
a receiver ``DynamicCache``, and the receiver consumes a non-empty continuation.
An optional receiver-native suffix can be replayed between mapping and that
continuation. This avoids pretending that a mapped cache contains receiver
boundary logits, which it does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .qwen35 import Qwen35Cache, input_device, prefill, to_dynamic
from .qwen35_map import Qwen35Map, map_state


@dataclass(frozen=True, slots=True)
class MappedBoundary:
    """Receiver state and logits after one mapped handoff."""

    logits: Any
    target_cache: Any
    source_cache: Qwen35Cache
    source_prefix_tokens: int
    target_replay_tokens: int


@dataclass(frozen=True, slots=True)
class ArmComparison:
    """Greedy tokens plus the number of prompt tokens run by the arm model."""

    token_ids: tuple[int, ...]
    prompt_tokens: int


def _token_row(ids: Any, *, name: str, device: Any | None = None) -> Any:
    import torch

    row = torch.as_tensor(ids, dtype=torch.long).reshape(1, -1)
    if row.shape[1] == 0:
        raise ValueError(f"{name} needs at least one token")
    return row if device is None else row.to(device)


def _forward_dynamic(
    model: Any,
    ids: Any,
    cache: Any,
    *,
    start: int,
    chunk: int | None = None,
) -> tuple[Any, Any]:
    """Run non-empty ``ids`` on a receiver-native DynamicCache."""

    import torch

    device = input_device(model)
    row = _token_row(ids, name="target continuation", device=device)
    if chunk is None:
        chunk = int(row.shape[1])
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError(f"chunk must be positive, got {chunk}")

    output = None
    with torch.inference_mode():
        for offset in range(0, row.shape[1], chunk):
            piece = row[:, offset : offset + chunk]
            positions = torch.arange(
                start + offset,
                start + offset + piece.shape[1],
                device=device,
                dtype=torch.long,
            )
            output = model(
                input_ids=piece,
                past_key_values=cache,
                cache_position=positions,
                position_ids=positions.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
            cache = output.past_key_values

    if output is None:  # pragma: no cover - guarded by _token_row
        raise RuntimeError("Qwen3.5 target did not run a continuation")
    return output.logits[:, -1, :].detach(), cache


def _artifact_on_target(artifact: Qwen35Map, target_model: Any) -> Qwen35Map:
    """Place mapper weights beside the single-device receiver before mapping."""

    device = target_model.get_input_embeddings().weight.device
    devices = {weight.device for weight in artifact.weights.values()}
    return artifact if devices == {device} else artifact.to(device=device)


def mapped_boundary(
    source_model: Any,
    target_model: Any,
    artifact: Qwen35Map,
    source_prefix_ids: Any,
    continuation_ids: Any,
    *,
    native_suffix_ids: Any | None = None,
    source_chunk: int | None = None,
    target_chunk: int | None = None,
    compute_dtype: Any | None = None,
) -> MappedBoundary:
    """Prefill, type, map, optionally replay, and continue on the receiver.

    ``continuation_ids`` is deliberately required. A mapped cache contains state
    after the source prefix, but it does not contain the receiver's next-token
    logits. The receiver must process at least one real token before greedy
    decoding or continuation scoring can begin.
    """

    import torch

    prefix = _token_row(source_prefix_ids, name="source prefix")
    continuation = _token_row(continuation_ids, name="target continuation")
    suffix = None
    if native_suffix_ids is not None:
        candidate = torch.as_tensor(native_suffix_ids, dtype=torch.long).reshape(1, -1)
        if candidate.shape[1]:
            suffix = candidate

    _source_logits, source_cache = prefill(source_model, prefix, chunk=source_chunk)
    target_cache = to_dynamic(target_model, None)
    embedding = target_model.get_input_embeddings().weight
    artifact = _artifact_on_target(artifact, target_model)
    map_state(
        artifact,
        source_cache,
        target_cache,
        device=embedding.device,
        dtype=embedding.dtype,
        compute_dtype=compute_dtype,
    )

    position = source_cache.length
    replayed = 0
    if suffix is not None:
        _suffix_logits, target_cache = _forward_dynamic(
            target_model,
            suffix,
            target_cache,
            start=position,
            chunk=target_chunk,
        )
        replayed = int(suffix.shape[1])
        position += replayed

    logits, target_cache = _forward_dynamic(
        target_model,
        continuation,
        target_cache,
        start=position,
        chunk=target_chunk,
    )
    replayed += int(continuation.shape[1])
    return MappedBoundary(
        logits=logits,
        target_cache=target_cache,
        source_cache=source_cache,
        source_prefix_tokens=source_cache.length,
        target_replay_tokens=replayed,
    )


def greedy_continuation(
    model: Any,
    logits: Any,
    cache: Any,
    *,
    position: int,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> tuple[int, ...]:
    """Greedily continue from boundary logits on a native DynamicCache."""

    import torch

    max_new_tokens = int(max_new_tokens)
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    generated: list[int] = []
    next_logits = logits
    dynamic = cache
    device = input_device(model)
    for step in range(max_new_tokens):
        token_id = int(next_logits.argmax(dim=-1).item())
        generated.append(token_id)
        if token_id == eos_token_id or step + 1 == max_new_tokens:
            break
        token = torch.tensor([[token_id]], device=device, dtype=torch.long)
        next_logits, dynamic = _forward_dynamic(
            model,
            token,
            dynamic,
            start=position + step,
        )
    return tuple(generated)


def _native_arm(
    model: Any,
    ids: Any,
    *,
    chunk: int | None,
    max_new_tokens: int,
    eos_token_id: int | None,
) -> ArmComparison:
    row = _token_row(ids, name="native prompt")
    logits, typed = prefill(model, row, chunk=chunk)
    tokens = greedy_continuation(
        model,
        logits,
        to_dynamic(model, typed),
        position=typed.length,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )
    return ArmComparison(tokens, typed.length)


def compare_continuations(
    tokenizer: Any,
    source_model: Any,
    target_model: Any,
    artifact: Qwen35Map,
    prompt: str,
    *,
    native_tail_tokens: int,
    max_new_tokens: int,
    source_chunk: int | None = None,
    target_chunk: int | None = None,
    compute_dtype: Any | None = None,
) -> tuple[Any, dict[str, ArmComparison]]:
    """Tokenize once and compare native source/target, M0, and native-tail arms.

    The final prompt token is the mandatory receiver continuation at the mapped
    boundary. M0 maps after all earlier prompt tokens and runs only that token on
    the receiver. ``native_tail_tokens`` counts the total trailing prompt tokens
    run by the receiver in the native-tail arm, including that final boundary
    token, so ``1024`` maps exactly at ``len(prompt) - 1024``.
    """

    encoded = tokenizer(prompt, return_tensors="pt")
    if "input_ids" not in encoded:
        raise ValueError("receiver tokenizer did not return input_ids")
    ids = _token_row(encoded["input_ids"], name="prompt")
    prompt_tokens = int(ids.shape[1])
    if prompt_tokens < 2:
        raise ValueError("mapped continuation needs a prompt with at least two tokens")

    native_tail_tokens = int(native_tail_tokens)
    if not 1 <= native_tail_tokens < prompt_tokens:
        raise ValueError(
            f"native_tail_tokens must satisfy 1 <= value < {prompt_tokens}, got {native_tail_tokens}"
        )
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    artifact = _artifact_on_target(artifact, target_model)

    arms: dict[str, ArmComparison] = {}
    arms["native_target"] = _native_arm(
        target_model,
        ids,
        chunk=target_chunk,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )
    arms["source"] = _native_arm(
        source_model,
        ids,
        chunk=source_chunk,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_token_id,
    )

    m0 = mapped_boundary(
        source_model,
        target_model,
        artifact,
        ids[:, :-1],
        ids[:, -1:],
        source_chunk=source_chunk,
        target_chunk=target_chunk,
        compute_dtype=compute_dtype,
    )
    arms["mapped_m0"] = ArmComparison(
        greedy_continuation(
            target_model,
            m0.logits,
            m0.target_cache,
            position=prompt_tokens,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        ),
        m0.target_replay_tokens,
    )
    del m0

    split = prompt_tokens - native_tail_tokens
    tail = mapped_boundary(
        source_model,
        target_model,
        artifact,
        ids[:, :split],
        ids[:, -1:],
        native_suffix_ids=ids[:, split:-1],
        source_chunk=source_chunk,
        target_chunk=target_chunk,
        compute_dtype=compute_dtype,
    )
    arms["mapped_native_tail"] = ArmComparison(
        greedy_continuation(
            target_model,
            tail.logits,
            tail.target_cache,
            position=prompt_tokens,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        ),
        tail.target_replay_tokens,
    )
    return ids, arms


def validate_artifact_pair(artifact: Qwen35Map, source: Any, target: Any) -> None:
    """Fail closed when a map does not match the two pinned loaded checkpoints."""

    expected = (
        artifact.source_model_id,
        artifact.source_revision,
        artifact.target_model_id,
        artifact.target_revision,
    )
    actual = (
        source.spec.model_id,
        source.spec.revision,
        target.spec.model_id,
        target.spec.revision,
    )
    if expected != actual:
        raise ValueError(f"mapper checkpoint pins {expected!r} do not match loaded pair {actual!r}")


__all__ = [
    "ArmComparison",
    "MappedBoundary",
    "compare_continuations",
    "greedy_continuation",
    "mapped_boundary",
    "validate_artifact_pair",
]
