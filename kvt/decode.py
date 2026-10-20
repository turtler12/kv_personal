"""Boundary-decode and scoring primitives, ported cleanly from the research pipeline.

These are the small, load-bearing functions for decoding a single "boundary" token on
an injected KV cache and scoring continuations/choices. Ported verbatim (minus the
PipelineError coupling) from the validated real_kv_transfer execution/pipeline code.
"""

from __future__ import annotations

from typing import Any

from .cache_adapter import create_dynamic_cache, to_legacy_cache


def _torch() -> Any:
    import torch  # lazy: torch only needed for GPU work

    return torch


def model_device(model: Any) -> Any:
    return next(model.parameters()).device


def runtime_dtype(name: str) -> Any:
    torch = _torch()
    return torch.bfloat16 if name == "bfloat16" else torch.float32


def empty_cuda() -> None:
    import gc

    gc.collect()
    try:
        torch = _torch()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except RuntimeError:
        pass


def clone_legacy(cache: Any) -> tuple[tuple[Any, Any], ...]:
    return tuple(
        (key.detach().clone(), value.detach().clone()) for key, value in to_legacy_cache(cache)
    )


def decode_boundary(model: Any, boundary: Any, legacy_cache: Any) -> Any:
    """Decode the boundary span ``boundary`` (shape [1, T], T>=1) on ``legacy_cache``.

    Supports a multi-token boundary so the transfer arm can run a whole tail (e.g. a question)
    on the decode model after the prefix cache was bridged from the prefill model. Positions
    continue right after the prefix, so a T=1 boundary is identical to the old single-token path.

    The cache is moved to the boundary device before building the DynamicCache so a
    CPU-serialized prefix cache does not get concatenated with CUDA decode updates.

    A ``list`` of (key, value) pairs is TAKEN OVER: it is emptied before the forward, so when the caller holds no
    other reference each layer's prefix tensor is freed as soon as the DynamicCache concatenates the boundary onto it
    (no second full copy of the cache at long contexts). Same computation.
    """

    torch = _torch()
    from .glm5 import RowCache
    from .qwen35 import Qwen35Cache

    if isinstance(legacy_cache, RowCache):  # GLM-5 pair: compressed MLA + indexer cache (kvt/glm5.py), chunked
        from .glm5 import forward_on_cache

        return forward_on_cache(model, boundary, legacy_cache)
    if isinstance(legacy_cache, Qwen35Cache):
        from .qwen35 import forward_on_cache

        return forward_on_cache(model, boundary, legacy_cache)
    owned = isinstance(legacy_cache, list)
    legacy = to_legacy_cache(legacy_cache)
    prefix_length = int(legacy[0][0].shape[2])
    # a multi-GPU model (accelerate device_map): layer i's prefix goes to layer i's device (its DynamicCache layer
    # concatenates the new keys there); one device: everything on the boundary's device, as always
    devices = layer_devices(model)
    if len(set(devices)) <= 1 or len(devices) != len(legacy):
        devices = [boundary.device] * len(legacy)
    device_legacy = tuple(
        (key.to(device=dev), value.to(device=dev)) for (key, value), dev in zip(legacy, devices)
    )
    cache = create_dynamic_cache(device_legacy)
    del legacy, device_legacy
    if owned:
        legacy_cache.clear()
    positions = torch.arange(
        prefix_length, prefix_length + boundary.shape[1], device=boundary.device, dtype=torch.long
    )
    with torch.inference_mode():
        return model(
            input_ids=boundary,
            past_key_values=cache,
            cache_position=positions,
            position_ids=positions.unsqueeze(0),
            use_cache=True,
        )


def score_continuation(
    model: Any,
    boundary_logits: Any,
    boundary_cache: Any,
    continuation: Any,
    *,
    chunk_size: int = 64,
) -> float:
    """Mean NLL of ``continuation`` (shape [1, T]) given a boundary decode state."""

    torch = _torch()
    if continuation.ndim != 2 or continuation.shape[0] != 1 or continuation.shape[1] < 1:
        raise ValueError("continuation must have shape [1, tokens] with at least one token")
    # labels on the logits' device (a multi-GPU model's lm_head sits on its last GPU; one device: a no-op)
    total_nll = torch.nn.functional.cross_entropy(
        boundary_logits.float(), continuation[:, 0].to(boundary_logits.device), reduction="sum"
    )
    token_count = 1
    if continuation.shape[1] == 1:
        return float(total_nll.item())
    from .glm5 import RowCache
    from .qwen35 import Qwen35Cache

    if isinstance(boundary_cache, RowCache):
        raise NotImplementedError("multi-token continuations on a GLM-5 RowCache: score single-token letters "
                                  "(--option-format letters --bos)")
    if isinstance(boundary_cache, Qwen35Cache):
        # Letter-scored Qwen campaign rows are single-token continuations. Keep
        # this fail-closed until the typed-cache multi-token scorer is exercised.
        if continuation.shape[1] != 1:
            raise NotImplementedError(
                "multi-token continuations on a Qwen3.5 hybrid cache are not yet supported; "
                "use --option-format letters"
            )
        return float(total_nll.item())
    # create_dynamic_cache already copies (DynamicCache concatenates into new tensors and
    # never writes into the source), so the boundary cache stays intact for the next choice
    # without an extra clone -- which on a 15k-token prefix cost another ~2 GB.
    cache = create_dynamic_cache(to_legacy_cache(boundary_cache))
    prefix_length = int(to_legacy_cache(boundary_cache)[0][0].shape[2])
    feed = continuation[:, :-1]
    labels = continuation[:, 1:]
    for start in range(0, feed.shape[1], chunk_size):
        end = min(start + chunk_size, feed.shape[1])
        positions = torch.arange(
            prefix_length + start, prefix_length + end, device=feed.device, dtype=torch.long
        )
        with torch.inference_mode():
            output = model(
                input_ids=feed[:, start:end],
                past_key_values=cache,
                cache_position=positions,
                position_ids=positions.unsqueeze(0),
                use_cache=True,
            )
        cache = output.past_key_values
        logits = output.logits.float().reshape(-1, output.logits.shape[-1])
        expected = labels[:, start:end].reshape(-1).to(logits.device)
        total_nll = total_nll + torch.nn.functional.cross_entropy(logits, expected, reduction="sum").to(total_nll.device)
        token_count += int(expected.numel())
    return float((total_nll / token_count).item())


def greedy_rollout(model: Any, logits: Any, cache: Any, *, tokens: int) -> list[int]:
    """Greedy-decode ``tokens`` steps starting from boundary ``logits``/``cache``."""

    torch = _torch()
    dynamic = create_dynamic_cache(clone_legacy(cache))
    position = int(to_legacy_cache(cache)[0][0].shape[2])
    next_logits = logits
    generated: list[int] = []
    for offset in range(tokens):
        token = torch.argmax(next_logits, dim=-1, keepdim=True)
        generated.append(int(token.item()))
        cache_position = torch.tensor([position + offset], device=token.device)
        with torch.inference_mode():
            output = model(
                input_ids=token,
                past_key_values=dynamic,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
            )
        dynamic = output.past_key_values
        next_logits = output.logits[:, -1, :]
    return generated


def common_prefix_length(first: list[int], second: list[int]) -> int:
    count = 0
    for left, right in zip(first, second, strict=False):
        if left != right:
            break
        count += 1
    return count


def token_agreement(first: list[int], second: list[int]) -> float:
    pairs = list(zip(first, second, strict=False))
    if not pairs:
        return 0.0
    return sum(left == right for left, right in pairs) / len(pairs)


# ---- multi-GPU placement (1018: the mistral-128B receiver spans several GPUs via an accelerate device_map) ----

_LAYER_PATHS = ("model.layers", "model.language_model.layers", "language_model.model.layers", "language_model.layers",
                "layers")


def decoder_layers(model: Any) -> list[Any]:
    """The model's decoder layers in order ([] when none are found, e.g. a test double)."""
    for path in _LAYER_PATHS:
        obj = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            try:
                return list(obj)
            except TypeError:
                continue
    return []


def _hook_device(module: Any) -> Any:
    hook = getattr(module, "_hf_hook", None)
    for h in [hook, *getattr(hook, "hooks", ())]:  # accelerate AlignDevicesHook, possibly inside a SequentialHook
        dev = getattr(h, "execution_device", None)
        if dev is not None:
            torch = _torch()
            return torch.device(f"cuda:{dev}" if isinstance(dev, int) else dev)
    return None


def layer_device(model: Any, index: int) -> Any:
    """The device layer ``index`` RUNS on: its accelerate hook's execution device (also for CPU-offloaded layers,
    whose parameters sit on meta/cpu), else its first parameter's device, else the model's device."""
    layer = decoder_layers(model)[index]
    dev = _hook_device(layer)
    if dev is not None:
        return dev
    param = next(layer.parameters(), None) if hasattr(layer, "parameters") else None
    return param.device if param is not None else model_device(model)


def layer_devices(model: Any) -> list[Any]:
    """:func:`layer_device` of every decoder layer, in order."""
    return [layer_device(model, i) for i in range(len(decoder_layers(model)))]


def is_multi_device(model: Any) -> bool:
    """The decoder layers run on more than one device (a device_map split; offload to one GPU is NOT multi-device)."""
    return len(set(layer_devices(model))) > 1
