"""Memory-streamed runtime with target-only post-cache SDPA recomputation.

This is new experimental integration code.  It does not modify the frozen
scale-72 implementation and has only been verified on tiny CPU models.  GPU
capacity, multi-device autograd, and a complete 64K receiver update remain
unverified.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from router.research.real_kv_transfer.cross_family_alignment_fast import (
    SparseTokenAlignment,
    apply_alignment,
    token_overlap_plan,
)
from router.research.real_kv_transfer.cross_family_multigpu import (
    _head_dim,
    _model_input_device,
    _target_layer_device,
)
from router.research.real_kv_transfer.cross_family_prefill import (
    CacheTranslator,
    pairs,
    rotate_half,
)

from attention_recompute_v1 import (
    ATTENTION_ALIAS,
    attention_recompute_registration,
    register_attention_recompute,
)

from canonical_mapper import (
    backward_global_cache_mse,
    configure_residual_only,
    detached_cpu_bf16_capture,
    iter_layer_chunks,
)


@dataclass(frozen=True)
class QuestionBatch:
    """One teacher-forced question and its hardest-color candidates."""

    input_ids: Tensor
    attention_mask: Tensor
    labels: Tensor
    gold_token: int
    negative_tokens: tuple[int, ...]


@dataclass(frozen=True)
class StreamedObjectiveResult:
    ce: float
    mse: float
    hinge: float
    loss: float
    gradient_norm: float
    contexts: int
    questions: int
    supervised_tokens: int


def qwen_yarn_config(
    base_config: Any,
    *,
    factor: float = 2.0,
    max_position_embeddings: int = 65_536,
) -> Any:
    """Derive, rather than mutate, a Qwen2 YaRN configuration."""

    if getattr(base_config, "model_type", None) != "qwen2":
        raise ValueError("YaRN derivation requires a Qwen2 configuration")
    if not math.isfinite(factor) or factor <= 1:
        raise ValueError("YaRN factor must be finite and greater than one")
    original = int(base_config.max_position_embeddings)
    if max_position_embeddings <= original:
        raise ValueError("derived maximum must exceed the original maximum")
    config = copy.deepcopy(base_config)
    config.max_position_embeddings = int(max_position_embeddings)
    config.rope_scaling = {
        "rope_type": "yarn",
        "factor": float(factor),
        "original_max_position_embeddings": original,
    }
    return config


def contiguous_balanced_qwen_device_map(
    layer_count: int, *, devices: Sequence[int] = tuple(range(1, 8))
) -> dict[str, int]:
    """Assign contiguous, near-equal decoder blocks and fixed edge modules."""

    if layer_count <= 0 or not devices or len(set(devices)) != len(devices):
        raise ValueError("layer_count and distinct devices must be nonempty")
    quotient, remainder = divmod(layer_count, len(devices))
    result = {"model.embed_tokens": int(devices[0])}
    layer = 0
    for position, device in enumerate(devices):
        count = quotient + int(position < remainder)
        for _ in range(count):
            result[f"model.layers.{layer}"] = int(device)
            layer += 1
    result["model.norm"] = int(devices[-1])
    result["lm_head"] = int(devices[-1])
    if layer != layer_count:
        raise AssertionError("device-map layer accounting differs")
    return result


def _rotary_positions(
    model: Any, start: int, stop: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Evaluate the model's actual RoPE, including YaRN amplitude scaling."""

    positions = torch.arange(start, stop, dtype=torch.long, device=device)[None]
    dummy = torch.zeros(1, stop - start, 1, dtype=torch.float32, device=device)
    cos, sin = model.model.rotary_emb(dummy, positions)
    # Accelerate hooks may execute rotary_emb on the receiver's main device
    # even when this cache layer lives elsewhere.  Route both tensors back to
    # the actual layer device explicitly, as the frozen multi-GPU runtime does.
    return (
        cos[:, None].to(device=device, dtype=torch.float32),
        sin[:, None].to(device=device, dtype=torch.float32),
    )


def _unrotated_content_chunk(
    model: Any, key: Tensor, value: Tensor, start: int, stop: int
) -> Tensor:
    cos, sin = _rotary_positions(model, start, stop, key.device)
    key_float = key[..., start:stop, :].float()
    if key_float.shape[-1] != cos.shape[-1]:
        raise ValueError("partial rotary embeddings are not supported")
    # YaRN scales both cos and sin, hence the explicit amplitude denominator.
    unrotated = (key_float * cos - rotate_half(key_float) * sin) / (
        cos.square() + sin.square()
    )
    return torch.cat(
        (
            unrotated[0].transpose(0, 1).flatten(1),
            value[..., start:stop, :][0].float().transpose(0, 1).flatten(1),
        ),
        dim=-1,
    )


@torch.no_grad()
def capture_cache_content_cpu(
    cache: Any,
    model: Any,
    *,
    token_chunk_size: int,
    alignment: SparseTokenAlignment | None = None,
    alignment_edge_chunk_size: int = 1024,
) -> Tensor:
    """Unrotate one layer at a time and retain only detached CPU BF16 content.

    Source alignment uses the sparse plan directly; no dense target-by-source
    matrix is constructed.  At most one layer's alignment result is materialized
    in FP32 before it is converted to CPU BF16.
    """

    if token_chunk_size <= 0:
        raise ValueError("token_chunk_size must be positive")
    layers: list[Tensor] = []
    for key, value in pairs(cache):
        if key.ndim != 4 or value.shape != key.shape or key.shape[0] != 1:
            raise ValueError("cache layers must be matching batch-one rank-four tensors")
        # Alignment must consume the FP32 unrotated source, matching the
        # original capture path.  Only the aligned result is quantized to BF16.
        # Native target capture needs no alignment and can compact each chunk
        # immediately.
        capture_dtype = torch.float32 if alignment is not None else torch.bfloat16
        chunks = [
            _unrotated_content_chunk(
                model,
                key,
                value,
                start,
                min(start + token_chunk_size, key.shape[-2]),
            ).to(device="cpu", dtype=capture_dtype)
            for start in range(0, key.shape[-2], token_chunk_size)
        ]
        if not chunks:
            raise ValueError("cache must contain at least one token")
        layer = torch.cat(chunks, dim=0)
        if alignment is not None:
            layer = apply_alignment(
                layer, alignment, edge_chunk_size=alignment_edge_chunk_size
            ).to(torch.bfloat16)
        layers.append(layer.contiguous())
    if not layers:
        raise ValueError("cache must contain at least one layer")
    return torch.stack(layers).detach()


@torch.no_grad()
def prefill_content_cpu(
    model: Any,
    input_ids: Tensor,
    *,
    token_chunk_size: int,
    alignment: SparseTokenAlignment | None = None,
) -> Tensor:
    """Prefill a frozen model while requesting only its last vocabulary logit."""

    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ValueError("capture model must be frozen")
    output = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    logits = getattr(output, "logits", None)
    if logits is not None and logits.ndim >= 2 and logits.shape[-2] > 1:
        raise ValueError("prefill model returned more than the requested last logit")
    return capture_cache_content_cpu(
        output.past_key_values,
        model,
        token_chunk_size=token_chunk_size,
        alignment=alignment,
    )


@torch.no_grad()
def capture_training_pair_cpu(
    source_model: Any,
    target_model: Any,
    source_ids: Tensor,
    target_ids: Tensor,
    alignment: SparseTokenAlignment,
    *,
    token_chunk_size: int,
) -> dict[str, Tensor]:
    """Capture aligned source and native target caches in CPU BF16."""

    source = prefill_content_cpu(
        source_model,
        source_ids,
        token_chunk_size=token_chunk_size,
        alignment=alignment,
    )
    target = prefill_content_cpu(
        target_model, target_ids, token_chunk_size=token_chunk_size
    ).to(torch.bfloat16)
    return detached_cpu_bf16_capture(source, target)


def _mapped_chunk_to_kv(
    prediction: Tensor,
    target: Any,
    *,
    layer: int,
    start: int,
    stop: int,
    normalize_keys: bool,
) -> tuple[Tensor, Tensor]:
    device = _target_layer_device(target, layer)
    prediction = prediction.to(device=device, dtype=torch.float32)
    heads = int(target.config.num_key_value_heads)
    dim = _head_dim(target.config)
    key, value = prediction.chunk(2, dim=-1)
    key = key.reshape(stop - start, heads, dim).transpose(0, 1)[None]
    value = value.reshape(stop - start, heads, dim).transpose(0, 1)[None]
    if normalize_keys:
        norm = getattr(target.model.layers[layer].self_attn, "k_norm", None)
        if norm is None:
            raise ValueError("key normalization requires explicit receiver k_norm")
        weight = norm.weight.to(device=device, dtype=torch.float32)
        if bool((weight.abs() < 1e-6).any()):
            raise ValueError("receiver k_norm has a near-zero weight")
        normalized = key / weight
        key = key * torch.rsqrt(
            normalized.square().mean(-1, keepdim=True).clamp_min(1e-8)
        )
    cos, sin = _rotary_positions(target, start, stop, device)
    key = key * cos + rotate_half(key) * sin
    dtype = getattr(target, "dtype", prediction.dtype)
    return key.to(dtype=dtype), value.to(dtype=dtype)


def _dynamic_from_fresh_layers(layers: Sequence[tuple[Tensor, Tensor]]) -> DynamicCache:
    """Adopt fresh cache tensors without ``dynamic()``'s defensive full clone.

    Callers must not mutate the supplied tensors after adoption.  The chunked
    builder creates them solely for this cache, so cloning would only double the
    live KV allocation while preserving the same autograd graph.
    """

    cache = DynamicCache()
    for key, value in layers:
        layer = DynamicLayer()
        # DynamicLayer.update concatenates onto an empty tensor even on first
        # use, allocating another full cache.  These tensors are freshly built,
        # so direct adoption is safe under this helper's no-mutation contract.
        layer.keys = key
        layer.values = value
        layer.dtype = key.dtype
        layer.device = key.device
        layer.is_initialized = True
        cache.layers.append(layer)
    return cache


def build_mapped_cache_chunked(
    mapper: nn.Module,
    source: Tensor,
    target: Any,
    *,
    token_chunk_size: int,
    normalize_keys: bool = False,
    batch_size: int = 1,
    use_checkpoint: bool = True,
) -> Any:
    """Build a differentiable receiver cache without a full mapper prediction."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    expected_layers = int(target.config.num_hidden_layers)
    if mapper.weight.shape[0] != expected_layers:
        raise ValueError("mapper and receiver layer counts differ")
    result: list[tuple[Tensor, Tensor]] = []
    current_layer = -1
    key_chunks: list[Tensor] = []
    value_chunks: list[Tensor] = []

    def finish_layer() -> None:
        if current_layer < 0:
            return
        key = torch.cat(key_chunks, dim=-2)
        value = torch.cat(value_chunks, dim=-2)
        result.append(
            (
                key.expand(batch_size, -1, -1, -1),
                value.expand(batch_size, -1, -1, -1),
            )
        )

    for chunk in iter_layer_chunks(
        mapper,
        source,
        token_chunk_size=token_chunk_size,
        use_checkpoint=use_checkpoint,
    ):
        if chunk.layer != current_layer:
            finish_layer()
            current_layer = chunk.layer
            key_chunks = []
            value_chunks = []
        key, value = _mapped_chunk_to_kv(
            chunk.value,
            target,
            layer=chunk.layer,
            start=chunk.start,
            stop=chunk.stop,
            normalize_keys=normalize_keys,
        )
        key_chunks.append(key)
        value_chunks.append(value)
    finish_layer()
    if len(result) != expected_layers:
        raise AssertionError("chunked cache did not emit every receiver layer")
    return _dynamic_from_fresh_layers(result)


def hardest_color_hinge(logits: Tensor, gold: int, negatives: Sequence[int], margin: float) -> Tensor:
    if not negatives or gold in negatives or margin <= 0 or not math.isfinite(margin):
        raise ValueError("invalid hardest-color candidates or margin")
    highest = logits[..., list(negatives)].max(dim=-1).values
    return torch.relu(logits.new_tensor(margin) - (logits[..., gold] - highest))


def _labels_on_logits_device(labels: Tensor, logits: Tensor) -> Tensor:
    """Route supervision to the sharded LM-head device before CE."""

    return labels.to(device=logits.device)


def _target_eos_id(target: Any) -> int:
    generation_config = getattr(target, "generation_config", None)
    eos = getattr(generation_config, "eos_token_id", None)
    eos = eos[0] if isinstance(eos, list) and eos else eos
    if isinstance(eos, bool) or not isinstance(eos, int) or eos < 0:
        raise ValueError("receiver generation config requires a valid EOS token")
    return eos


def _validate_question_batch(question: QuestionBatch, eos: int) -> None:
    tensors = (question.input_ids, question.attention_mask, question.labels)
    if any(tensor.ndim != 2 or tensor.shape[0] != 1 for tensor in tensors):
        raise ValueError("question tensors must be rank-two with batch size one")
    if len({tuple(tensor.shape) for tensor in tensors}) != 1:
        raise ValueError("question input, mask, and label geometry differs")
    if question.input_ids.shape[1] < 2 or not bool((question.attention_mask == 1).all()):
        raise ValueError("question must be one unpadded production-packed sequence")
    supervised = torch.nonzero(question.labels[0] != -100).flatten()
    expected_positions = torch.tensor(
        [question.labels.shape[1] - 2, question.labels.shape[1] - 1],
        dtype=supervised.dtype,
        device=supervised.device,
    )
    if not torch.equal(supervised, expected_positions):
        raise ValueError("question must supervise exactly the final answer/EOS pair")
    expected_labels = question.labels.new_tensor([question.gold_token, eos])
    if not torch.equal(question.labels[0, -2:], expected_labels):
        raise ValueError("question labels must end with the declared gold token and EOS")
    if int(question.input_ids[0, -1]) != question.gold_token:
        raise ValueError("question final input must be the declared gold answer token")


def streamed_four_context_update(
    mapper: nn.Module,
    target: Any,
    captures: Sequence[Mapping[str, Tensor]],
    question_groups: Sequence[Sequence[QuestionBatch]],
    optimizer: torch.optim.Optimizer,
    *,
    token_chunk_size: int,
    mse_weight: float = 0.05,
    margin_weight: float = 0.1,
    margin: float = 1.0,
    gradient_clip: float = 1.0,
    use_checkpoint: bool = True,
) -> StreamedObjectiveResult:
    """Run the original four-context objective with immediate graph release."""

    if len(captures) != 4 or len(question_groups) != 4:
        raise ValueError("objective requires exactly four captures and question groups")
    if any(len(group) != 8 for group in question_groups):
        raise ValueError("each context requires exactly eight questions")
    if any(parameter.requires_grad or parameter.grad is not None for parameter in target.parameters()):
        raise AssertionError("receiver must be frozen and gradient-free")
    if any(not math.isfinite(value) or value < 0 for value in (mse_weight, margin_weight)):
        raise ValueError("objective weights must be finite and nonnegative")
    if not math.isfinite(margin) or margin <= 0:
        raise ValueError("margin must be finite and positive")

    eos = _target_eos_id(target)
    for questions in question_groups:
        for question in questions:
            _validate_question_batch(question, eos)

    optimizer.zero_grad(set_to_none=True)
    ce_total = mse_total = hinge_total = 0.0
    supervised_total = 0
    context_weight = 0.25
    target_input_device = _model_input_device(target)

    for capture, questions in zip(captures, question_groups, strict=True):
        # The original adds normalized cache MSE once per context.  Stream it
        # separately with its exact 0.25 * mse_weight objective coefficient.
        mse_result = backward_global_cache_mse(
            mapper,
            [capture],
            token_chunk_size=token_chunk_size,
            loss_coefficient=context_weight * mse_weight,
            use_checkpoint=use_checkpoint,
        )
        mse_total += context_weight * mse_result.mean
        supervised = sum(int((question.labels != -100).sum()) for question in questions)
        if supervised != 16:
            raise ValueError("each context must supervise eight answer/EOS pairs")
        supervised_total += supervised
        context_ce = context_hinge = 0.0

        for question in questions:
            cache = build_mapped_cache_chunked(
                mapper,
                capture["source"],
                target,
                token_chunk_size=token_chunk_size,
                use_checkpoint=use_checkpoint,
            )
            labels = question.labels.to(target_input_device)
            input_ids = question.input_ids.to(target_input_device)
            suffix_mask = question.attention_mask.to(target_input_device)
            prefix_length = int(capture["source"].shape[1])
            prefix_mask = suffix_mask.new_ones((suffix_mask.shape[0], prefix_length))
            attention_mask = torch.cat((prefix_mask, suffix_mask), dim=-1)
            first = int(torch.nonzero((labels != -100).any(dim=0))[0])
            keep = input_ids.shape[1] - first
            output = target(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=cache,
                use_cache=False,
                logits_to_keep=keep,
            )
            answer_labels = labels[:, first:]
            if answer_labels.shape[0] != 1 or int(answer_labels[0, 0]) != question.gold_token:
                raise ValueError("hardest-color gold token differs from first supervised label")
            logits = output.logits.float()
            # With the fixed sharded placement, inputs/labels enter on cuda:1
            # while lm_head logits are produced on cuda:7.
            answer_labels = _labels_on_logits_device(answer_labels, logits)
            if logits.shape[:2] != answer_labels.shape:
                raise ValueError("receiver logits do not match supervised answer geometry")
            ce = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                answer_labels.reshape(-1),
                reduction="sum",
            ) / supervised
            hinge = hardest_color_hinge(
                logits[0, 0],
                question.gold_token,
                question.negative_tokens,
                margin,
            ) / len(questions)
            loss = context_weight * (ce + margin_weight * hinge)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite streamed objective")
            context_ce += float(ce.detach())
            context_hinge += float(hinge.detach())
            loss.backward()
            del output, cache, logits, loss, ce, hinge

        ce_total += context_weight * context_ce
        hinge_total += context_weight * context_hinge

    parameters = [parameter for parameter in mapper.parameters() if parameter.requires_grad]
    if not parameters or any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in parameters):
        raise AssertionError("trainable mapper parameters require finite gradients")
    if any(parameter.grad is not None for parameter in mapper.parameters() if not parameter.requires_grad):
        raise AssertionError("frozen mapper state accumulated gradients")
    norm = torch.nn.utils.clip_grad_norm_(parameters, gradient_clip, error_if_nonfinite=True)
    optimizer.step()
    total = ce_total + mse_weight * mse_total + margin_weight * hinge_total
    return StreamedObjectiveResult(
        ce=ce_total,
        mse=mse_total,
        hinge=hinge_total,
        loss=total,
        gradient_norm=float(norm),
        contexts=4,
        questions=32,
        supervised_tokens=supervised_total,
    )


class LongContextRuntime:
    """Frozen source/receiver placement plus a residual-only mapper."""

    def __init__(self, source: Any, target: Any, mapper: CacheTranslator) -> None:
        self.source = source.eval().requires_grad_(False)
        self.target = target.eval().requires_grad_(False)
        self.mapper = mapper
        configure_residual_only(self.mapper)
        self.target_device_map = copy.deepcopy(getattr(target, "hf_device_map", None))
        if getattr(source.config, "_attn_implementation", None) != "sdpa":
            raise ValueError("source must retain standard SDPA")
        if getattr(target.config, "_attn_implementation", None) != ATTENTION_ALIAS:
            raise ValueError("target must use the registered post-cache SDPA alias")
        registration = attention_recompute_registration()
        if not registration["registered"]:
            raise RuntimeError("target attention recompute alias is not fully registered")
        self.attention_recompute_provenance = registration

    @classmethod
    def from_pretrained(
        cls,
        source_path: str,
        target_path: str,
        *,
        rank: int = 64,
        local_files_only: bool = True,
        target_gradient_checkpointing: bool = False,
    ) -> "LongContextRuntime":
        """Load Llama on cuda:0 and an 80-layer Qwen contiguously on cuda:1-7."""

        if target_gradient_checkpointing:
            raise ValueError(
                "receiver gradient checkpointing is not verified cache-compatible"
            )
        from transformers import AutoConfig, AutoModelForCausalLM

        # Registration must precede model construction: config validation and mask
        # selection both resolve the implementation name during from_pretrained.
        registration = register_attention_recompute()
        if not registration["registered"]:
            raise RuntimeError("attention recompute registration failed")

        target_base = AutoConfig.from_pretrained(
            target_path, trust_remote_code=False, local_files_only=local_files_only
        )
        if int(target_base.num_hidden_layers) != 80:
            raise ValueError("the fixed eight-A100 placement requires 80 Qwen layers")
        target_config = qwen_yarn_config(target_base)
        device_map = contiguous_balanced_qwen_device_map(80)
        source = AutoModelForCausalLM.from_pretrained(
            source_path,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            trust_remote_code=False,
            local_files_only=local_files_only,
            attn_implementation="sdpa",
        )
        target = AutoModelForCausalLM.from_pretrained(
            target_path,
            config=target_config,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=False,
            local_files_only=local_files_only,
            attn_implementation=ATTENTION_ALIAS,
        )
        source_width = 2 * int(source.config.num_key_value_heads) * _head_dim(source.config)
        target_width = 2 * int(target.config.num_key_value_heads) * _head_dim(target.config)
        mapper = CacheTranslator(
            int(source.config.num_hidden_layers),
            source_width,
            int(target.config.num_hidden_layers),
            target_width,
            rank,
        ).to("cuda:0")
        return cls(source, target, mapper)


__all__ = [
    "ATTENTION_ALIAS",
    "LongContextRuntime",
    "QuestionBatch",
    "StreamedObjectiveResult",
    "build_mapped_cache_chunked",
    "capture_cache_content_cpu",
    "capture_training_pair_cpu",
    "contiguous_balanced_qwen_device_map",
    "hardest_color_hinge",
    "prefill_content_cpu",
    "qwen_yarn_config",
    "register_attention_recompute",
    "streamed_four_context_update",
    "token_overlap_plan",
]
