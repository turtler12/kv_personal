# pyright: reportMissingImports=false, reportUnknownMemberType=false
"""Inference-only grouped Llama-to-Qwen first-forward pipeline.

The synchronous path is a parity oracle for the manual Hugging Face 4.57.3
decoder loops. When sender and receiver reside on distinct CUDA devices, the
same loop uses source, transfer, and receiver streams with readiness events;
there is no host synchronization between decoder layers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import torch

from .cross_family_alignment_fast import token_overlap_plan
from .cross_family_multigpu import (
    _content_layer,
    _head_dim,
    _rotary_cos_sin,
    _target_layer_device,
    build_cache_from_content,
)
from .cross_family_optimized import (
    PrecisionMode,
    mapper_precision as scoped_mapper_precision,
)
from .cross_family_prefill import pairs, rotate_half


@dataclass(frozen=True)
class LayerGroup:
    target_layers: tuple[int, ...]
    source_layers: tuple[int, ...]


@dataclass
class _SourceState:
    hidden: torch.Tensor
    cache: Any
    attention_mask: torch.Tensor | None
    position_ids: torch.Tensor
    cache_position: torch.Tensor
    position_embeddings: tuple[torch.Tensor, torch.Tensor]
    weights: torch.Tensor
    aligned: dict[int, torch.Tensor]
    next_layer: int = 0


@dataclass
class _TargetState:
    hidden: torch.Tensor
    cache: Any
    attention_masks: dict[str, torch.Tensor | None]
    position_ids: torch.Tensor
    cache_position: torch.Tensor
    position_embeddings: tuple[torch.Tensor, torch.Tensor]


def _lookahead_steps(group_count: int) -> tuple[tuple[str, int], ...]:
    """Queue each next producer before dispatching the current consumer."""

    if group_count <= 0:
        return ()
    steps: list[tuple[str, int]] = [("source", 0)]
    for index in range(group_count):
        steps.append(("transfer", index))
        if index + 1 < group_count:
            steps.append(("source", index + 1))
        steps.append(("target", index))
    return tuple(steps)


def _dynamic_cache(model: Any) -> Any:
    from transformers.cache_utils import DynamicCache

    return DynamicCache(config=model.config)


def _causal_masks(
    model: Any,
    hidden: torch.Tensor,
    cache: Any,
    cache_position: torch.Tensor,
    position_ids: torch.Tensor,
) -> dict[str, torch.Tensor | None]:
    from transformers.masking_utils import (
        create_causal_mask,
        create_sliding_window_causal_mask,
    )

    kwargs = {
        "config": model.config,
        "input_embeds": hidden,
        "attention_mask": None,
        "cache_position": cache_position,
        "past_key_values": cache,
        "position_ids": position_ids,
    }
    masks = {"full_attention": create_causal_mask(**kwargs)}
    if getattr(model, "has_sliding_layers", False):
        masks["sliding_attention"] = create_sliding_window_causal_mask(**kwargs)
    return masks


class CrossFamilyLayerPipeline:
    """Translate target groups when their selected source layers become ready."""

    mapper_precision: PrecisionMode

    def __init__(
        self,
        runtime: Any,
        *,
        group_size: int = 2,
        mapper_precision: str = "fp32",
    ) -> None:
        if group_size <= 0:
            raise ValueError("group_size must be positive")
        if mapper_precision not in {"fp32", "tf32"}:
            raise ValueError("mapper_precision must be 'fp32' or 'tf32'")
        self.runtime = runtime
        self.group_size = int(group_size)
        self.mapper_precision = cast(PrecisionMode, mapper_precision)
        self._selected = self._validate_layers()
        # Keep source-side tensors alive until the receiver's final event has
        # completed.  In particular, a Python reference disappearing after a
        # nonblocking peer copy must not let the caching allocator recycle its
        # storage while that copy is still in flight.
        self._inflight: list[tuple[Any, tuple[Any, ...]]] = []

    def _validate_layers(self) -> tuple[int, ...]:
        source_layers = int(self.runtime.source.config.num_hidden_layers)
        target_layers = int(self.runtime.target.config.num_hidden_layers)
        selected = getattr(self.runtime.mapper, "selected", None)
        if selected is None or len(selected) != target_layers:
            raise ValueError("mapper.selected must cover every target layer")
        values = tuple(int(x) for x in selected.detach().cpu().tolist())
        if values[0] != 0 or any(a > b for a, b in zip(values, values[1:])):
            raise ValueError("selected source layers must be monotone and start at zero")
        if any(x < 0 or x >= source_layers for x in values):
            raise ValueError("mapper.selected contains an invalid source layer")
        if self.runtime.normalize_target_keys:
            raise ValueError("layer pipeline currently requires unnormalized target keys")
        return values

    def groups(self) -> tuple[LayerGroup, ...]:
        count = len(self._selected)
        return tuple(
            LayerGroup(
                tuple(range(start, min(start + self.group_size, count))),
                tuple(sorted({0, *self._selected[start : start + self.group_size]})),
            )
            for start in range(0, count, self.group_size)
        )

    def _encodings(self, prefix: str) -> tuple[dict[str, Any], dict[str, Any]]:
        source = self.runtime.source_tokenizer(
            prefix, add_special_tokens=False, return_offsets_mapping=True
        )
        target = self.runtime.target_tokenizer(
            prefix, add_special_tokens=False, return_offsets_mapping=True
        )
        return source, target

    def _source_state(self, prefix: str) -> tuple[_SourceState, int]:
        source_model = self.runtime.source.model
        source_encoding, target_encoding = self._encodings(prefix)
        ids = torch.tensor(
            [source_encoding["input_ids"]],
            dtype=torch.long,
            device=self.runtime.source_device,
        )
        hidden = source_model.embed_tokens(ids)
        cache = _dynamic_cache(source_model)
        cache_position = torch.arange(
            hidden.shape[1], dtype=torch.long, device=hidden.device
        )
        position_ids = cache_position.unsqueeze(0)
        masks = _causal_masks(source_model, hidden, cache, cache_position, position_ids)
        position_embeddings = source_model.rotary_emb(hidden, position_ids)
        weights = token_overlap_plan(
            source_encoding["offset_mapping"],
            target_encoding["offset_mapping"],
            text_length=len(prefix),
        ).to(self.runtime.source_device).to_dense()
        state = _SourceState(
            hidden,
            cache,
            masks["full_attention"],
            position_ids,
            cache_position,
            position_embeddings,
            weights,
            {},
        )
        return state, len(target_encoding["input_ids"])

    def _advance_source(self, state: _SourceState, through_layer: int) -> None:
        source_model = self.runtime.source.model
        source_cos_sin = (
            state.position_embeddings[0][:, None],
            state.position_embeddings[1][:, None],
        )
        while state.next_layer <= through_layer:
            layer_index = state.next_layer
            state.hidden = source_model.layers[layer_index](
                state.hidden,
                attention_mask=state.attention_mask,
                position_ids=state.position_ids,
                past_key_values=state.cache,
                cache_position=state.cache_position,
                position_embeddings=state.position_embeddings,
            )
            key, value = pairs(state.cache)[layer_index]
            content = _content_layer(
                key,
                value,
                self.runtime.source,
                cos_sin=source_cos_sin,
            )
            state.aligned[layer_index] = torch.matmul(state.weights, content)
            state.next_layer += 1

    def _map_group(
        self,
        state: _SourceState,
        target_layers: tuple[int, ...],
        *,
        source_zero: bool,
    ) -> torch.Tensor:
        mapper = self.runtime.mapper
        target_index = torch.tensor(
            target_layers, dtype=torch.long, device=self.runtime.mapper_device
        )
        matched = torch.stack(
            [state.aligned[self._selected[index]] for index in target_layers]
        ).to(self.runtime.mapper_device)
        source0 = state.aligned[0].to(self.runtime.mapper_device)
        source0 = source0[None].expand(len(target_layers), -1, -1)
        features = torch.cat((matched, source0), dim=-1)
        if source_zero:
            features = torch.zeros_like(features)
        x_mean = mapper.x_mean.index_select(0, target_index)
        x_scale = mapper.x_scale.index_select(0, target_index)
        y_mean = mapper.y_mean.index_select(0, target_index)
        y_scale = mapper.y_scale.index_select(0, target_index)
        x = (features.float() - x_mean) / x_scale
        with scoped_mapper_precision(self.mapper_precision):
            mapped = (
                torch.bmm(x, mapper.weight.index_select(0, target_index))
                + mapper.bias.index_select(0, target_index)
            )
            mapped = mapped + torch.bmm(
                torch.nn.functional.silu(
                    torch.bmm(x, mapper.down.index_select(0, target_index))
                ),
                mapper.up.index_select(0, target_index),
            )
        return (mapped * y_scale + y_mean).float()

    def _materialize_prefix_group(
        self,
        prediction: torch.Tensor,
        target_layers: tuple[int, ...],
        cache: Any,
        prefix_tokens: int,
        rotary_by_device: dict[
            torch.device, tuple[torch.Tensor, torch.Tensor]
        ],
    ) -> tuple[torch.Tensor, ...]:
        target = self.runtime.target
        heads = int(target.config.num_key_value_heads)
        dim = _head_dim(target.config)
        dtype = target.dtype
        materialized: list[torch.Tensor] = []
        for local_index, layer_index in enumerate(target_layers):
            device = _target_layer_device(target, layer_index)
            content = prediction[local_index]
            if content.device != device or content.dtype != torch.float32:
                content = content.to(
                    device=device, dtype=torch.float32, non_blocking=True
                )
            key, value = content.chunk(2, dim=-1)
            key = key.reshape(prefix_tokens, heads, dim).transpose(0, 1)[None]
            value = value.reshape(prefix_tokens, heads, dim).transpose(0, 1)[None]
            cos_sin = rotary_by_device.get(device)
            if cos_sin is None:
                cos_sin = _rotary_cos_sin(target, prefix_tokens, output_device=device)
                rotary_by_device[device] = cos_sin
            cos, sin = cos_sin
            key = key * cos + rotate_half(key) * sin
            cache_key = key.to(dtype)
            cache_value = value.to(dtype)
            stored_key, stored_value = cache.update(
                cache_key, cache_value, layer_index
            )
            materialized.extend((stored_key, stored_value))
        return tuple(materialized)

    def _target_state(
        self, question: str, cache: Any, prefix_tokens: int
    ) -> _TargetState:
        target_model = self.runtime.target.model
        hidden = target_model.embed_tokens(self.runtime.target_ids(question))
        cache_position = torch.arange(
            prefix_tokens,
            prefix_tokens + hidden.shape[1],
            dtype=torch.long,
            device=hidden.device,
        )
        position_ids = cache_position.unsqueeze(0)
        masks = _causal_masks(target_model, hidden, cache, cache_position, position_ids)
        position_embeddings = target_model.rotary_emb(hidden, position_ids)
        return _TargetState(
            hidden, cache, masks, position_ids, cache_position, position_embeddings
        )

    def _advance_target(
        self, state: _TargetState, target_layers: tuple[int, ...]
    ) -> None:
        target_model = self.runtime.target.model
        for layer_index in target_layers:
            layer = target_model.layers[layer_index]
            state.hidden = layer(
                state.hidden,
                attention_mask=state.attention_masks[layer.attention_type],
                position_ids=state.position_ids,
                past_key_values=state.cache,
                use_cache=True,
                cache_position=state.cache_position,
                position_embeddings=state.position_embeddings,
            )

    def _finish_target(self, state: _TargetState) -> Any:
        from transformers.modeling_outputs import CausalLMOutputWithPast

        hidden = self.runtime.target.model.norm(state.hidden)
        logits = self.runtime.target.lm_head(hidden[:, -1:, :])
        return CausalLMOutputWithPast(logits=logits, past_key_values=state.cache)

    def _first_forward_synchronous(
        self, prefix: str, question: str, *, source_zero: bool
    ) -> Any:
        source, prefix_tokens = self._source_state(prefix)
        target_cache = _dynamic_cache(self.runtime.target.model)
        rotary_by_device: dict[
            torch.device, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        target_state: _TargetState | None = None
        for group in self.groups():
            self._advance_source(source, max(group.source_layers))
            prediction = self._map_group(
                source, group.target_layers, source_zero=source_zero
            )
            self._materialize_prefix_group(
                prediction,
                group.target_layers,
                target_cache,
                prefix_tokens,
                rotary_by_device,
            )
            if target_state is None:
                target_state = self._target_state(question, target_cache, prefix_tokens)
            self._advance_target(target_state, group.target_layers)
        if target_state is None:
            raise AssertionError("pipeline has no receiver layers")
        return self._finish_target(target_state)

    def _async_devices(self) -> tuple[torch.device, torch.device] | None:
        source_device = self.runtime.source_device
        target_devices = {
            _target_layer_device(self.runtime.target, index)
            for index in range(int(self.runtime.target.config.num_hidden_layers))
        }
        if source_device.type != "cuda" or len(target_devices) != 1:
            return None
        target_device = next(iter(target_devices))
        if target_device.type != "cuda" or target_device == source_device:
            return None
        if self.runtime.mapper_device != source_device:
            raise ValueError("asynchronous pipeline requires mapper on source device")
        if self.runtime.target_input_device != target_device:
            raise ValueError("receiver embeddings must share the receiver layer device")
        return source_device, target_device

    @property
    def execution_mode(self) -> str:
        """Return the path that :meth:`first_forward` will execute."""

        return "cuda_async" if self._async_devices() is not None else "synchronous"

    def _retire_inflight(self) -> None:
        self._inflight = [item for item in self._inflight if not item[0].query()]

    def release_completed(self) -> int:
        """Release side-stream buffers after their receiver completion event."""

        before = len(self._inflight)
        self._retire_inflight()
        return before - len(self._inflight)

    @staticmethod
    def _adopt_output_on_stream(output: Any, stream: Any) -> None:
        output.logits.record_stream(stream)
        for key, value in pairs(output.past_key_values):
            key.record_stream(stream)
            value.record_stream(stream)

    def _first_forward_cuda(
        self, prefix: str, question: str, *, source_zero: bool
    ) -> Any:
        devices = self._async_devices()
        if devices is None:
            return self._first_forward_synchronous(
                prefix, question, source_zero=source_zero
            )
        source_device, target_device = devices
        self.release_completed()
        source_owner = torch.cuda.current_stream(source_device)
        target_owner = torch.cuda.current_stream(target_device)
        source_stream: Any = torch.cuda.Stream(device=source_device)
        copy_stream: Any = torch.cuda.Stream(device=source_device)
        transfer_stream: Any = torch.cuda.Stream(device=target_device)
        target_stream: Any = torch.cuda.Stream(device=target_device)
        # Model loading and checkpoint restoration normally happen on the
        # current streams.  Establish ownership before any newly created stream
        # consumes weights or buffers.
        source_stream.wait_stream(source_owner)
        copy_stream.wait_stream(source_owner)
        transfer_stream.wait_stream(target_owner)
        target_stream.wait_stream(target_owner)
        groups = self.groups()
        source_ready: list[Any] = [
            torch.cuda.Event(enable_timing=False) for _ in groups
        ]
        copy_ready: list[Any] = [
            torch.cuda.Event(enable_timing=False) for _ in groups
        ]
        cache_ready: list[Any] = [
            torch.cuda.Event(enable_timing=False) for _ in groups
        ]

        with torch.cuda.stream(source_stream):
            source, prefix_tokens = self._source_state(prefix)
        target_cache = _dynamic_cache(self.runtime.target.model)
        rotary_by_device: dict[
            torch.device, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        predictions: list[torch.Tensor | None] = [None] * len(groups)
        target_predictions: list[torch.Tensor | None] = [None] * len(groups)
        group_chunks: list[tuple[torch.Tensor, ...] | None] = [None] * len(groups)
        prefix_chunks: list[torch.Tensor] = []
        target_state: _TargetState | None = None
        for stage, group_index in _lookahead_steps(len(groups)):
            group = groups[group_index]
            if stage == "source":
                with torch.cuda.stream(source_stream):
                    self._advance_source(source, max(group.source_layers))
                    prediction = self._map_group(
                        source, group.target_layers, source_zero=source_zero
                    )
                    predictions[group_index] = prediction
                    source_ready[group_index].record(source_stream)
                continue
            if stage == "transfer":
                prediction = predictions[group_index]
                if prediction is None:
                    raise AssertionError("source prediction was not enqueued")
                # PyTorch may dispatch a peer copy on the source device's
                # current stream even when the destination tensor is on the
                # receiver.  Make both current streams explicit, then bridge
                # the actual copy to receiver-side cache construction.
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_event(source_ready[group_index])
                    prediction.record_stream(copy_stream)
                    with torch.cuda.device(target_device), torch.cuda.stream(
                        transfer_stream
                    ):
                        target_prediction = torch.empty_like(
                            prediction, device=target_device
                        )
                        target_prediction.copy_(prediction, non_blocking=True)
                    copy_ready[group_index].record(copy_stream)
                with torch.cuda.device(target_device), torch.cuda.stream(transfer_stream):
                    transfer_stream.wait_event(copy_ready[group_index])
                    target_predictions[group_index] = target_prediction
                    chunks = self._materialize_prefix_group(
                        target_prediction,
                        group.target_layers,
                        target_cache,
                        prefix_tokens,
                        rotary_by_device,
                    )
                    group_chunks[group_index] = chunks
                    prefix_chunks.extend(chunks)
                    cache_ready[group_index].record(transfer_stream)
                continue
            if stage != "target":
                raise AssertionError(f"unknown pipeline stage {stage!r}")
            chunks = group_chunks[group_index]
            if chunks is None:
                raise AssertionError("target cache group was not enqueued")
            with torch.cuda.stream(target_stream):
                target_stream.wait_event(cache_ready[group_index])
                for chunk in chunks:
                    chunk.record_stream(target_stream)
                if target_state is None:
                    target_state = self._target_state(
                        question, target_cache, prefix_tokens
                    )
                self._advance_target(target_state, group.target_layers)

        if target_state is None:
            raise AssertionError("pipeline has no receiver layers")
        with torch.cuda.stream(target_stream):
            output = self._finish_target(target_state)
            finished: Any = torch.cuda.Event(enable_timing=False)
            finished.record(target_stream)
        target_owner.wait_event(finished)
        self._adopt_output_on_stream(output, target_owner)
        self._inflight.append(
            (
                finished,
                (
                    source,
                    *(prediction for prediction in predictions if prediction is not None),
                    *(
                        prediction
                        for prediction in target_predictions
                        if prediction is not None
                    ),
                    *prefix_chunks,
                ),
            )
        )
        return output

    @torch.no_grad()
    def source_layer_capture(self, prefix: str) -> Any:
        """Run the installed Llama decoder loop manually for parity auditing."""

        state, _ = self._source_state(prefix)
        self._advance_source(
            state, int(self.runtime.source.config.num_hidden_layers) - 1
        )
        return {
            "past_key_values": state.cache,
            "last_hidden_state": self.runtime.source.model.norm(state.hidden),
        }

    @torch.no_grad()
    def first_forward_hf(
        self,
        prefix: str,
        question: str,
        *,
        source_zero: bool = False,
        mapper_precision: str = "fp32",
    ) -> Any:
        """Serial runtime oracle with mapper-only precision control."""

        if mapper_precision not in {"fp32", "tf32"}:
            raise ValueError("mapper_precision must be 'fp32' or 'tf32'")
        capture = self.runtime.capture_source(prefix)
        with scoped_mapper_precision(cast(PrecisionMode, mapper_precision)):
            prediction = self.runtime.predict_content(
                capture.features, source_zero=source_zero
            )
        cache = build_cache_from_content(
            prediction,
            self.runtime.target,
            normalize_keys=self.runtime.normalize_target_keys and not source_zero,
        )
        return self.runtime.target(
            input_ids=self.runtime.target_ids(question),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )

    @torch.no_grad()
    def first_forward(
        self, prefix: str, question: str, *, source_zero: bool = False
    ) -> Any:
        """Run grouped execution, choosing asynchronous CUDA only when valid."""

        if self._async_devices() is not None:
            return self._first_forward_cuda(
                prefix, question, source_zero=source_zero
            )
        return self._first_forward_synchronous(
            prefix, question, source_zero=source_zero
        )

    @torch.no_grad()
    def first_forward_sync(
        self, prefix: str, question: str, *, source_zero: bool = False
    ) -> Any:
        """Run the same manual grouped loop without auxiliary CUDA streams."""

        return self._first_forward_synchronous(
            prefix, question, source_zero=source_zero
        )


__all__ = ["CrossFamilyLayerPipeline", "LayerGroup"]
