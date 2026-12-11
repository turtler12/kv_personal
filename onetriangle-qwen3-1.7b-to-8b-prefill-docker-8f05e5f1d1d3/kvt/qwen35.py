"""Typed cache bridge for Transformers 5 Qwen3.5 hybrid text models.

Qwen3.5 alternates token-indexed full-attention caches with fixed-size Gated
DeltaNet convolution and recurrent states.  Passing those states through the
legacy ``tuple[(key, value), ...]`` representation silently drops every linear
attention layer, so this module keeps the two layer shapes explicit.

The conversion functions target ``transformers.DynamicCache(config=...)``.
Linear states are cloned when rebuilding a DynamicCache because Transformers
updates them in place; full-attention keys and values are shared because the
dynamic attention layer grows them by assigning concatenated tensors.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Iterator, Literal, TypeAlias


@dataclass(frozen=True, slots=True)
class FullAttentionState:
    """One Qwen3.5 ``full_attention`` layer."""

    keys: Any | None
    values: Any | None
    is_initialized: bool
    layer_type: Literal["full_attention"] = "full_attention"

    def __post_init__(self) -> None:
        if (self.keys is None) != (self.values is None):
            raise ValueError("full-attention keys and values must both be present or both be None")
        if self.is_initialized and self.keys is None:
            raise ValueError("an initialized full-attention layer needs keys and values")

    def detach(self) -> "FullAttentionState":
        return FullAttentionState(
            None if self.keys is None else self.keys.detach(),
            None if self.values is None else self.values.detach(),
            self.is_initialized,
        )


@dataclass(frozen=True, slots=True)
class LinearAttentionState:
    """State index 0 of one Qwen3.5 ``linear_attention`` layer."""

    conv_state: Any | None
    recurrent_state: Any | None
    is_conv_state_initialized: bool
    is_recurrent_state_initialized: bool
    has_previous_state: bool
    layer_type: Literal["linear_attention"] = "linear_attention"

    def __post_init__(self) -> None:
        if self.is_conv_state_initialized and self.conv_state is None:
            raise ValueError("an initialized convolution state needs a tensor")
        if self.is_recurrent_state_initialized and self.recurrent_state is None:
            raise ValueError("an initialized recurrent state needs a tensor")

    def detach(self) -> "LinearAttentionState":
        return LinearAttentionState(
            None if self.conv_state is None else self.conv_state.detach(),
            None if self.recurrent_state is None else self.recurrent_state.detach(),
            self.is_conv_state_initialized,
            self.is_recurrent_state_initialized,
            self.has_previous_state,
        )


LayerState: TypeAlias = FullAttentionState | LinearAttentionState


def is_qwen35_model(model: Any) -> bool:
    """Whether ``model`` uses the Qwen3.5 hybrid text cache implemented here."""

    return getattr(getattr(model, "config", None), "model_type", "") in {
        "qwen3_5",
        "qwen3_5_text",
    }


@dataclass(frozen=True, slots=True)
class Qwen35Cache:
    """Immutable, typed snapshot of every layer in a Qwen3.5 DynamicCache."""

    layers: tuple[LayerState, ...]
    sequence_length: int

    def __init__(self, layers: Any, sequence_length: int | None = None) -> None:
        layer_tuple = tuple(layers)
        inferred = _attention_length(layer_tuple)
        if sequence_length is None:
            sequence_length = inferred if inferred is not None else 0
        sequence_length = int(sequence_length)
        if sequence_length < 0:
            raise ValueError(f"cache sequence length must be non-negative, got {sequence_length}")
        if inferred is not None and inferred != sequence_length:
            raise ValueError(
                f"cache sequence length is {sequence_length}, but full-attention tensors have length {inferred}"
            )
        object.__setattr__(self, "layers", layer_tuple)
        object.__setattr__(self, "sequence_length", sequence_length)

    def __len__(self) -> int:
        return len(self.layers)

    def __iter__(self) -> Iterator[LayerState]:
        return iter(self.layers)

    def __getitem__(self, index: int) -> LayerState:
        return self.layers[index]

    @property
    def length(self) -> int:
        return self.sequence_length

    def detach(self) -> "Qwen35Cache":
        return Qwen35Cache((layer.detach() for layer in self.layers), self.sequence_length)


def _attention_length(layers: tuple[LayerState, ...]) -> int | None:
    lengths = {
        int(layer.keys.shape[-2])
        for layer in layers
        if isinstance(layer, FullAttentionState) and layer.keys is not None
    }
    if len(lengths) > 1:
        raise ValueError(f"full-attention layers disagree on cache length: {sorted(lengths)}")
    return next(iter(lengths)) if lengths else None


def _slot(values: Any, index: int, default: Any = None) -> Any:
    if values is None:
        return default
    try:
        return values[index]
    except (KeyError, IndexError, TypeError):
        return default


def _set_slot(values: Any, index: int, value: Any) -> None:
    try:
        values[index] = value
    except (KeyError, IndexError, TypeError) as exc:  # pragma: no cover - defensive API guard
        raise TypeError(f"unsupported Transformers cache state container: {type(values).__name__}") from exc


def _is_linear_layer(layer: Any) -> bool:
    return hasattr(layer, "conv_states") and hasattr(layer, "recurrent_states")


def from_dynamic(dyn: Any) -> Qwen35Cache:
    """Snapshot a Transformers 5 Qwen3.5 ``DynamicCache`` without dropping linear state."""

    native_layers = tuple(getattr(dyn, "layers", ()))
    states: list[LayerState] = []
    for layer in native_layers:
        if _is_linear_layer(layer):
            states.append(
                LinearAttentionState(
                    conv_state=_slot(layer.conv_states, 0),
                    recurrent_state=_slot(layer.recurrent_states, 0),
                    is_conv_state_initialized=bool(_slot(layer.is_conv_states_initialized, 0, False)),
                    is_recurrent_state_initialized=bool(
                        _slot(layer.is_recurrent_states_initialized, 0, False)
                    ),
                    has_previous_state=bool(_slot(layer.has_previous_state, 0, False)),
                )
            )
        else:
            states.append(
                FullAttentionState(
                    keys=getattr(layer, "keys", None),
                    values=getattr(layer, "values", None),
                    is_initialized=bool(getattr(layer, "is_initialized", False)),
                )
            )

    native_length = int(dyn.get_seq_length()) if hasattr(dyn, "get_seq_length") else None
    return Qwen35Cache(states, native_length)


def _config_for(model_or_config: Any) -> Any:
    return getattr(model_or_config, "config", model_or_config)


def to_dynamic(model_or_config: Any, cache: Qwen35Cache | None) -> Any:
    """Build a native ``DynamicCache(config=...)`` from ``cache``.

    The cache's linear tensors are cloned because Qwen3.5 updates both the
    convolution history and recurrent matrix in place during continuation.
    This keeps the typed parent cache reusable and immutable.
    """

    from transformers import DynamicCache

    dyn = DynamicCache(config=_config_for(model_or_config))
    if cache is None:
        return dyn
    if len(dyn.layers) != len(cache):
        raise ValueError(f"cache has {len(cache)} layers, model DynamicCache has {len(dyn.layers)}")

    for index, (native, state) in enumerate(zip(dyn.layers, cache.layers, strict=True)):
        native_is_linear = _is_linear_layer(native)
        if isinstance(state, LinearAttentionState):
            if not native_is_linear:
                raise ValueError(f"cache layer {index} is linear_attention, but the model layer is full_attention")
            conv = None if state.conv_state is None else state.conv_state.clone()
            recurrent = None if state.recurrent_state is None else state.recurrent_state.clone()
            _set_slot(native.conv_states, 0, conv)
            _set_slot(native.recurrent_states, 0, recurrent)
            _set_slot(native.is_conv_states_initialized, 0, state.is_conv_state_initialized)
            _set_slot(native.is_recurrent_states_initialized, 0, state.is_recurrent_state_initialized)
            _set_slot(native.has_previous_state, 0, state.has_previous_state)
            if hasattr(native, "conv_kernel_size"):
                _set_slot(native.conv_kernel_size, 0, None if conv is None else int(conv.shape[-1]))
            tensor = conv if conv is not None else recurrent
            if tensor is not None:
                native.device, native.dtype = tensor.device, tensor.dtype
        else:
            if native_is_linear:
                raise ValueError(f"cache layer {index} is full_attention, but the model layer is linear_attention")
            if state.keys is not None:
                native.lazy_initialization(state.keys, state.values)
                native.keys, native.values = state.keys, state.values
            native.is_initialized = state.is_initialized
    return dyn


def length(cache: Qwen35Cache | None) -> int:
    """Return the token length of ``cache`` (zero for ``None``)."""

    return 0 if cache is None else cache.length


def input_device(model: Any) -> Any:
    return model.get_input_embeddings().weight.device


def _cache_only_base_model(model: Any) -> Any:
    """Return the verified Qwen3.5 text backbone, excluding the causal LM head."""

    base = getattr(model, "base_model", None)
    if base is None or base is model:
        base = getattr(model, "model", None)
    if base is None or base is model:
        raise TypeError("Qwen3.5 cache-only prefill requires a separate base text model")
    return base


def _prefill(
    model: Any,
    ids: Any,
    cache: Qwen35Cache | None,
    *,
    chunk: int | None,
    return_logits: bool,
) -> tuple[Any | None, Qwen35Cache]:
    import torch

    device = input_device(model)
    ids_t = torch.as_tensor(ids, dtype=torch.long).reshape(1, -1).to(device)
    if ids_t.shape[1] == 0:
        raise ValueError("prefill needs at least one token")
    if chunk is None:
        chunk = int(ids_t.shape[1])
    chunk = int(chunk)
    if chunk < 1:
        raise ValueError(f"chunk must be positive, got {chunk}")

    start = length(cache)
    dyn = to_dynamic(model, cache)
    forward = model if return_logits else _cache_only_base_model(model)
    logits = None
    ran = False
    with torch.inference_mode():
        for offset in range(0, ids_t.shape[1], chunk):
            piece = ids_t[:, offset : offset + chunk]
            positions = torch.arange(
                start + offset,
                start + offset + piece.shape[1],
                device=device,
            ).unsqueeze(0)
            kwargs = {
                "input_ids": piece,
                "past_key_values": dyn,
                "position_ids": positions,
                "use_cache": True,
            }
            if return_logits:
                kwargs["logits_to_keep"] = 1
            out = forward(**kwargs)
            dyn = getattr(out, "past_key_values", None)
            if return_logits:
                logits = out.logits[:, -1, :].detach()
            ran = True
            del out

    if not ran or dyn is None:  # pragma: no cover - loop/model contract guard
        raise RuntimeError("Qwen3.5 model did not return a cache")
    return logits, from_dynamic(dyn)


def prefill(
    model: Any,
    ids: Any,
    cache: Qwen35Cache | None = None,
    *,
    chunk: int | None = None,
) -> tuple[Any, Qwen35Cache]:
    """Run one non-empty token sequence on an optional typed prefix cache.

    Returns detached last-position logits ``[1, vocab]`` and the extended typed
    cache.  ``chunk`` can bound the number of query tokens per model call.
    """

    logits, typed = _prefill(model, ids, cache, chunk=chunk, return_logits=True)
    if logits is None:  # pragma: no cover - internal contract guard
        raise RuntimeError("Qwen3.5 logits prefill did not return logits")
    return logits, typed


def prefill_cache(
    model: Any,
    ids: Any,
    cache: Qwen35Cache | None = None,
    *,
    chunk: int | None = None,
) -> Qwen35Cache:
    """Return the exact typed cache without running the unused causal LM head."""

    return _prefill(model, ids, cache, chunk=chunk, return_logits=False)[1]


def _transition_forward(model: Any, ids: Any, cache: Qwen35Cache) -> Qwen35Cache:
    """Run one differentiable native receiver forward over ``ids``."""

    import torch

    if not isinstance(cache, Qwen35Cache):
        raise TypeError(f"receiver transition needs a Qwen35Cache, got {type(cache).__name__}")
    if ids.ndim != 2 or ids.shape[1] < 1:
        raise ValueError(f"receiver transition token IDs must be [batch, sequence], got {tuple(ids.shape)}")
    batch = next(
        (
            int(tensor.shape[0])
            for layer in cache.layers
            for tensor in (
                layer.keys if isinstance(layer, FullAttentionState) else layer.conv_state,
                layer.values if isinstance(layer, FullAttentionState) else layer.recurrent_state,
            )
            if tensor is not None
        ),
        None,
    )
    if batch is not None and ids.shape[0] != batch:
        raise ValueError(
            f"receiver transition token batch is {ids.shape[0]}, but cache batch is {batch}"
        )

    dynamic_cache = to_dynamic(model, cache)
    # The official cache writes the new recurrent matrix back in place. That
    # mutates an autograd input saved by the chunk kernel, so make only this
    # update functional. The returned state still comes from the exact native
    # recurrence and remains attached to the mapped boundary state.
    for layer in dynamic_cache.layers:
        if hasattr(layer, "recurrent_states"):
            def update_recurrent_state(
                new: Any,
                state_idx: int = 0,
                **_kwargs: Any,
            ) -> Any:
                del state_idx
                return new

            layer.update_recurrent_state = update_recurrent_state
    device = ids.device
    positions = torch.arange(
        cache.length,
        cache.length + ids.shape[1],
        device=device,
        dtype=torch.long,
    )
    # Transformers normally selects the fused recurrent kernel for cached
    # one-token decode. Its current backward cannot compute gradients through
    # the decay gate ``g``, which makes an otherwise correct transition loss
    # fail on the first optimizer step. The chunk kernel implements the same
    # one-token recurrence and has the required backward, so use it only for
    # this differentiable training helper and restore the module immediately.
    import importlib

    modeling = importlib.import_module(type(model).__module__)
    recurrent = getattr(modeling, "torch_recurrent_gated_delta_rule", None)
    chunk = getattr(modeling, "torch_chunk_gated_delta_rule", None)
    if recurrent is not None and chunk is not None:
        setattr(modeling, "torch_recurrent_gated_delta_rule", chunk)
    try:
        output = model(
            input_ids=ids,
            past_key_values=dynamic_cache,
            cache_position=positions,
            position_ids=positions.unsqueeze(0).expand(ids.shape[0], -1),
            use_cache=True,
            **({"logits_to_keep": 1} if ids.shape[1] > 1 else {}),
        )
    finally:
        if recurrent is not None and chunk is not None:
            setattr(modeling, "torch_recurrent_gated_delta_rule", recurrent)
    dynamic = getattr(output, "past_key_values", None)
    if dynamic is None:
        raise RuntimeError("Qwen3.5 receiver transition did not return a cache")
    return from_dynamic(dynamic)


def one_step_transition(model: Any, token_ids: Any, cache: Qwen35Cache) -> Qwen35Cache:
    """Apply exactly one differentiable receiver-native transition to ``cache``.

    ``token_ids`` supplies one token per cache batch row (a scalar is accepted
    for the stage-2 batch-size-one path). The model's official forward computes
    the token-dependent DeltaNet components and applies its native convolution
    and recurrent update, while :func:`to_dynamic` keeps the typed parent cache
    immutable. Unlike :func:`prefill`, this helper intentionally does not enter
    inference mode or detach the result, so stage-2 transition loss can
    backpropagate into the mapped boundary state.
    """

    import torch

    device = input_device(model)
    ids = torch.as_tensor(token_ids, dtype=torch.long, device=device)
    if ids.ndim == 0:
        ids = ids.reshape(1, 1)
    elif ids.ndim == 1:
        ids = ids.reshape(-1, 1)
    elif ids.ndim != 2 or ids.shape[1] != 1:
        raise ValueError(f"one_step_transition needs exactly one token per row, got {tuple(ids.shape)}")
    return _transition_forward(model, ids, cache)


def multi_step_transition(model: Any, token_ids: Any, cache: Qwen35Cache) -> Qwen35Cache:
    """Replay a non-empty token sequence through the differentiable receiver.

    A one-dimensional sequence is treated as the single-row stage-2 path;
    two-dimensional input is ``[batch, sequence]``. The whole horizon is sent
    through one native receiver forward, so 16/64/256-token replay objectives
    do not pay Python-level decode overhead for every transition. The returned
    typed cache remains attached to the mapped boundary state and the parent
    cache remains immutable.
    """

    import torch

    device = input_device(model)
    ids = torch.as_tensor(token_ids, dtype=torch.long, device=device)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    elif ids.ndim != 2:
        raise ValueError(
            f"multi_step_transition needs [sequence] or [batch, sequence], got {tuple(ids.shape)}"
        )
    if ids.shape[1] < 1:
        raise ValueError("multi_step_transition needs at least one token")
    return _transition_forward(model, ids, cache)


@dataclass(frozen=True, slots=True)
class ForwardOutput:
    """The output fields used by kvt decode helpers."""

    logits: Any
    past_key_values: Qwen35Cache


def forward_on_cache(model: Any, tail: Any, cache: Qwen35Cache) -> ForwardOutput:
    """Run ``tail`` on ``cache`` and return one-position logits plus the extended cache."""

    logits, extended = prefill(model, tail, cache)
    return ForwardOutput(logits=logits.unsqueeze(1), past_key_values=extended)


def generate(
    model: Any,
    jobs: Any,
    *,
    slots: int,
    stop_ids: set[int],
    on_done: Callable[..., None],
    greedy: bool = False,
    sampling: dict | None = None,
    label: str = "",
    stop_loops: bool = True,
    **_ignored: Any,
) -> dict[str, float]:
    """Continuous-batch generation for Qwen3.5 hybrid caches.

    Full-attention histories are left padded to the longest live row while the
    fixed-size convolution and recurrent states are stacked by batch row.  The
    native ``DynamicCache`` is reused between decode steps, avoiding a clone of
    every recurrent matrix on every generated token.  It is rebuilt only when a
    row finishes and is replaced by another prompt.
    """
    import gc
    import time

    import torch

    from .reason import _pick, _Row, _uniforms

    if slots < 1:
        raise ValueError(f"slots must be positive, got {slots}")
    gc.collect()
    jobs = iter(jobs)
    dev = input_device(model)
    rows: list[Any] = [None] * slots
    lens = [0] * slots
    feed, pos = [0] * slots, [0] * slots
    dynamic = None
    stats = {"steps": 0, "live_row_steps": 0, "prefill_s": 0.0, "jobs": 0}

    def place(b: int) -> Qwen35Cache | None:
        rows[b], feed[b], pos[b], lens[b] = None, 0, 0, 0
        while (job := next(jobs, None)) is not None:
            t0 = time.time()
            logits, cache = job.start()
            if not isinstance(cache, Qwen35Cache):
                raise TypeError(
                    f"job {job.key}: Qwen3.5 generation needs a Qwen35Cache prefix "
                    f"(got {type(cache).__name__})"
                )
            if cache.length != job.length:
                raise ValueError(
                    f"job {job.key}: prefix cache has {cache.length} positions, expected {job.length}"
                )
            row = _Row(job, None if greedy else _uniforms(job.seed, job.budget), stop_loops=stop_loops)
            u = None if greedy else torch.tensor(row.u[:1], device=logits.device)
            token = int(_pick(logits.reshape(1, -1), u, sampling)[0, 0])
            stats["prefill_s"] += time.time() - t0
            stats["jobs"] += 1
            if row.push(token, stop_ids):
                on_done(job, row.out, row.finished)
                continue
            rows[b], feed[b], pos[b], lens[b] = row, token, cache.length, cache.length
            return cache
        return None

    def rebuild(old: Qwen35Cache | None, new: dict[int, Qwen35Cache]) -> Qwen35Cache | None:
        live = [b for b in range(slots) if rows[b] is not None]
        if not live:
            return None
        width = max(lens[b] for b in live)
        ref = new[next(iter(new))] if new else old
        if ref is None:  # pragma: no cover - guarded by live rows
            raise RuntimeError("cannot rebuild a Qwen cache without a reference cache")
        old_width = 0 if old is None else old.length
        layers: list[LayerState] = []
        for layer_index, ref_state in enumerate(ref.layers):
            if isinstance(ref_state, FullAttentionState):
                if ref_state.keys is None or ref_state.values is None:
                    raise ValueError(f"Qwen full-attention layer {layer_index} is uninitialized")
                keys = ref_state.keys.new_zeros((slots, *ref_state.keys.shape[1:2], width, ref_state.keys.shape[-1]))
                values = ref_state.values.new_zeros(
                    (slots, *ref_state.values.shape[1:2], width, ref_state.values.shape[-1])
                )
                for b in live:
                    n = lens[b]
                    source = new[b] if b in new else old
                    if source is None:  # pragma: no cover - guarded by live rows
                        raise RuntimeError(f"missing source cache for live row {b}")
                    state = source.layers[layer_index]
                    if not isinstance(state, FullAttentionState) or state.keys is None or state.values is None:
                        raise TypeError(f"Qwen cache layer {layer_index} changed type while batching")
                    hi = state.length if hasattr(state, "length") else (n if b in new else old_width)
                    lo = hi - n
                    keys[b, :, width - n:] = state.keys[0, :, lo:hi].to(keys.device)
                    values[b, :, width - n:] = state.values[0, :, lo:hi].to(values.device)
                layers.append(FullAttentionState(keys, values, True))
                continue

            conv_ref = ref_state.conv_state
            recurrent_ref = ref_state.recurrent_state
            conv = None if conv_ref is None else conv_ref.new_zeros((slots, *conv_ref.shape[1:]))
            recurrent = None if recurrent_ref is None else recurrent_ref.new_zeros((slots, *recurrent_ref.shape[1:]))
            for b in live:
                source = new[b] if b in new else old
                if source is None:  # pragma: no cover - guarded by live rows
                    raise RuntimeError(f"missing source cache for live row {b}")
                state = source.layers[layer_index]
                if not isinstance(state, LinearAttentionState):
                    raise TypeError(f"Qwen cache layer {layer_index} changed type while batching")
                if conv is not None and state.conv_state is not None:
                    conv[b] = state.conv_state[0].to(conv.device)
                if recurrent is not None and state.recurrent_state is not None:
                    recurrent[b] = state.recurrent_state[0].to(recurrent.device)
            layers.append(LinearAttentionState(conv, recurrent, conv is not None, recurrent is not None, True))
        return Qwen35Cache(layers, width)

    def mask_for(width: int) -> Any:
        mask = torch.zeros(slots, width + 1, dtype=torch.long, device=dev)
        for b in range(slots):
            visible = lens[b] + 1 if rows[b] is not None else 1
            mask[b, width + 1 - visible:] = 1
        return mask

    t_start, step = time.time(), 0
    try:
        placed = {b: cache for b in range(slots) if (cache := place(b)) is not None}
        batch = rebuild(None, placed)
        dynamic = None if batch is None else to_dynamic(model, batch)
        while dynamic is not None:
            width = int(dynamic.get_seq_length())
            with torch.inference_mode():
                output = model(
                    input_ids=torch.tensor(feed, device=dev)[:, None],
                    attention_mask=mask_for(width),
                    position_ids=torch.tensor(pos, device=dev)[:, None],
                    past_key_values=dynamic,
                    use_cache=True,
                    logits_to_keep=1,
                )
            dynamic = output.past_key_values
            logits = output.logits[:, -1, :]
            u = None if greedy else torch.tensor(
                [row.u[len(row.out)] if row else 0.5 for row in rows], device=logits.device
            )
            nxt = _pick(logits, u, sampling)[:, 0].tolist()
            del output
            step += 1
            live = sum(row is not None for row in rows)
            stats["steps"], stats["live_row_steps"] = step, stats["live_row_steps"] + live
            for b in range(slots):
                if rows[b] is not None:
                    lens[b] += 1
            ended = []
            for b, row in enumerate(rows):
                if row is None:
                    continue
                if row.push(nxt[b], stop_ids):
                    on_done(row.job, row.out, row.finished)
                    ended.append(b)
                else:
                    feed[b], pos[b] = nxt[b], pos[b] + 1
            if ended:
                current = from_dynamic(dynamic)
                placed = {b: cache for b in ended if (cache := place(b)) is not None}
                batch = rebuild(current, placed)
                dynamic = None if batch is None else to_dynamic(model, batch)
            if step % 1024 == 0:
                elapsed = time.time() - t_start
                print(
                    f"[qwen35] {label} step {step}: {live}/{slots} rows live, {stats['jobs']} started, "
                    f"{1000 * (elapsed - stats['prefill_s']) / step:.1f} ms/step, width {width}",
                    flush=True,
                )
    finally:
        dynamic = None
    stats["wall_s"] = time.time() - t_start
    stats["slots"], stats["cache_len"] = slots, 0
    return stats


__all__ = [
    "ForwardOutput",
    "FullAttentionState",
    "LayerState",
    "LinearAttentionState",
    "Qwen35Cache",
    "forward_on_cache",
    "from_dynamic",
    "generate",
    "is_qwen35_model",
    "length",
    "multi_step_transition",
    "one_step_transition",
    "prefill",
    "to_dynamic",
]
