"""Frozen-Qwen runtime helpers for Dense Latent Communication replication.

The training boundary is deliberately explicit: sender prefills run under
``torch.no_grad`` (rather than inference mode), cache reconstruction retains
autograd history, and receiver suffix forwards are grad-enabled so losses can
flow through an injected cache into the adapter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from .modeling import (
    CachePair,
    LegacyCache,
    apply_rope,
    cache_to_legacy,
    legacy_to_dynamic_cache,
    remove_rope,
)


PROMPT_VERSION = "dense-latent-qwen-v1"
_TASK_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _manifest_records(manifest: Mapping[str, Any] | str | Path) -> Mapping[str, Any]:
    if isinstance(manifest, Mapping):
        return manifest
    path = Path(manifest)
    value = json.loads(path.read_text())
    if not isinstance(value, Mapping):
        raise ValueError("model manifest must contain a JSON object")
    return value


def load_model(
    manifest: Mapping[str, Any] | str | Path,
    model_id: str,
    device: str | torch.device = "cuda:0",
) -> tuple[Any, Any]:
    """Load a frozen Qwen checkpoint from an immutable manifest path.

    Network model identifiers are intentionally rejected.  ``models.json``
    records must contain both a resolved local ``path`` and immutable
    ``revision``.  CUDA loads use BF16; CPU controls use FP32.
    """
    records = _manifest_records(manifest)
    if model_id not in records or not isinstance(records[model_id], Mapping):
        raise KeyError(f"model {model_id!r} is absent from the manifest")
    record = records[model_id]
    revision = str(record.get("revision", "")).strip()
    raw_path = str(record.get("path", "")).strip()
    if not revision or not raw_path:
        raise ValueError(f"manifest record for {model_id!r} requires revision and path")
    checkpoint = Path(raw_path).expanduser().resolve(strict=True)
    if not checkpoint.is_dir():
        raise ValueError(f"checkpoint path is not a directory: {checkpoint}")
    if checkpoint.name != revision:
        raise ValueError(
            f"checkpoint path must end in its immutable revision {revision!r}: {checkpoint}"
        )

    from transformers import (  # pyright: ignore[reportMissingImports]
        AutoModelForCausalLM,
        AutoTokenizer,
    )

    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested but is unavailable: {target_device}")
    dtype = torch.bfloat16 if target_device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint,
        local_files_only=True,
        trust_remote_code=False,
    )
    model: Any = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    model.to(target_device)
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _model_dtype(model: Any) -> torch.dtype:
    try:
        return next(model.parameters()).dtype
    except StopIteration:
        return torch.float32


def _positions(batch: int, length: int, offset: int, device: torch.device) -> Tensor:
    if offset < 0:
        raise ValueError("position_offset must be non-negative")
    return torch.arange(offset, offset + length, device=device).unsqueeze(0).expand(batch, -1)


def _rope_angles(model: Any, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    # Qwen rotary_emb uses x only to select dtype/device.  A compact [B,S,1]
    # tensor avoids allocating hidden-size activations in this helper.
    anchor = torch.zeros(
        positions.shape[0], positions.shape[1], 1, device=positions.device, dtype=dtype
    )
    return model.model.rotary_emb(anchor, positions)


def _cache_length(cache: Any | None) -> int:
    if cache is None:
        return 0
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    return int(cache_to_legacy(cache)[0][0].shape[-2])


def _empty_cache(config: Any | None = None) -> Any:
    from transformers import DynamicCache  # pyright: ignore[reportMissingImports]

    return DynamicCache(config=config) if config is not None else DynamicCache()


def _clone_cache(cache: Any | None, config: Any | None = None) -> Any:
    if cache is None:
        return _empty_cache(config=config)
    layers = tuple((key.clone(), value.clone()) for key, value in cache_to_legacy(cache))
    return legacy_to_dynamic_cache(layers, config=config)


def prefill_content(model: Any, ids: Tensor) -> LegacyCache:
    """Capture unrotated Qwen content K/V without constructing LM logits.

    ``no_grad`` is used intentionally instead of inference mode: returned
    tensors remain ordinary tensors that can participate in later autograd
    graphs when passed through the learned adapter.
    """
    if ids.ndim != 2 or ids.shape[1] == 0:
        raise ValueError("ids must be non-empty and shaped [B,S]")
    device = _model_device(model)
    ids = ids.to(device=device, dtype=torch.long)
    attention_mask = torch.ones_like(ids)
    positions = _positions(ids.shape[0], ids.shape[1], 0, device)
    with torch.no_grad():
        output = model.model(
            input_ids=ids,
            attention_mask=attention_mask,
            position_ids=positions,
            cache_position=positions[0],
            use_cache=True,
            return_dict=True,
        )
        pairs = cache_to_legacy(output.past_key_values)
        cos, sin = _rope_angles(model, positions, pairs[0][0].dtype)
        return tuple(
            (
                remove_rope(key.float(), cos.float(), sin.float()),
                value.clone(),
            )
            for key, value in pairs
        )


def content_to_cache(
    model: Any,
    content_pairs: Sequence[CachePair],
    position_offset: int = 0,
) -> Any:
    """Apply the receiver's actual RoPE and build a differentiable cache."""
    if not content_pairs:
        raise ValueError("content_pairs must contain at least one layer")
    first_key = content_pairs[0][0]
    if first_key.ndim != 4:
        raise ValueError("content cache tensors must be shaped [B,H,S,D]")
    batch, _, length, _ = first_key.shape
    positions = _positions(batch, length, position_offset, first_key.device)
    model_dtype = _model_dtype(model)
    cos, sin = _rope_angles(model, positions, model_dtype)
    layers: list[CachePair] = []
    for layer, (key, value) in enumerate(content_pairs):
        if key.shape != first_key.shape or value.shape != first_key.shape:
            raise ValueError(f"content layer {layer} has inconsistent K/V geometry")
        # Rotation creates new tensors; cloning values protects caller-owned
        # tensors from DynamicCache's subsequent append operations.
        layers.append(
            (
                apply_rope(key, cos, sin).to(dtype=model_dtype),
                value.to(dtype=model_dtype),
            )
        )
    return legacy_to_dynamic_cache(tuple(layers), config=getattr(model, "config", None))


def _suffix_forward(model: Any, ids: Tensor, cache: Any) -> Any:
    cache_length = _cache_length(cache)
    batch, suffix_length = ids.shape
    positions = _positions(batch, suffix_length, cache_length, ids.device)
    attention_mask = torch.ones(
        batch,
        cache_length + suffix_length,
        device=ids.device,
        dtype=torch.long,
    )
    return model.model(
        input_ids=ids,
        attention_mask=attention_mask,
        position_ids=positions,
        cache_position=positions[0],
        past_key_values=cache,
        use_cache=True,
        return_dict=True,
    )


def _checkpointed_suffix_hidden(model: Any, ids: Tensor, cache: Any) -> Tensor:
    """Mirror Transformers 4.57.3 Qwen3Model.forward with layer checkpoints.

    Every checkpoint closure receives its layer's prefix K/V as explicit tensor
    arguments and creates a fresh ``DynamicCache`` on both the original forward
    and backward recomputation.  The shared caller cache is never appended, and
    recomputation cannot double-append suffix K/V.
    """
    from torch.utils.checkpoint import checkpoint
    from transformers import DynamicCache  # pyright: ignore[reportMissingImports]
    from transformers.masking_utils import (  # pyright: ignore[reportMissingImports]
        create_causal_mask,
        create_sliding_window_causal_mask,
    )

    core = model.model
    prefix_pairs = cache_to_legacy(cache)
    prefix_length = int(prefix_pairs[0][0].shape[-2])
    batch, suffix_length = ids.shape
    cache_position = torch.arange(
        prefix_length,
        prefix_length + suffix_length,
        device=ids.device,
    )
    position_ids = cache_position.unsqueeze(0).expand(batch, -1)
    attention_mask = torch.ones(
        batch,
        prefix_length + suffix_length,
        device=ids.device,
        dtype=torch.long,
    )
    hidden_states = core.embed_tokens(ids)
    mask_kwargs = {
        "config": core.config,
        "input_embeds": hidden_states,
        "attention_mask": attention_mask,
        "cache_position": cache_position,
        "past_key_values": cache,
        "position_ids": position_ids,
    }
    causal_masks = {"full_attention": create_causal_mask(**mask_kwargs)}
    if core.has_sliding_layers:
        causal_masks["sliding_attention"] = create_sliding_window_causal_mask(
            **mask_kwargs
        )
    position_embeddings = core.rotary_emb(hidden_states, position_ids)

    for layer_index, decoder_layer in enumerate(
        core.layers[: core.config.num_hidden_layers]
    ):
        prefix_key, prefix_value = prefix_pairs[layer_index]
        layer_mask = causal_masks[decoder_layer.attention_type]

        def layer_forward(
            layer_hidden: Tensor,
            layer_prefix_key: Tensor,
            layer_prefix_value: Tensor,
            *,
            _decoder_layer: Any = decoder_layer,
            _layer_index: int = layer_index,
            _layer_mask: Any = layer_mask,
        ) -> Tensor:
            layer_cache = DynamicCache(config=core.config)
            layer_cache.update(
                layer_prefix_key,
                layer_prefix_value,
                _layer_index,
            )
            return _decoder_layer(
                layer_hidden,
                attention_mask=_layer_mask,
                position_ids=position_ids,
                past_key_values=layer_cache,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        hidden_states = checkpoint(
            layer_forward,
            hidden_states,
            prefix_key,
            prefix_value,
            use_reentrant=False,
        )
    return core.norm(hidden_states)


def _suffix_hidden(
    model: Any,
    ids: Tensor,
    cache: Any,
    *,
    checkpoint_layers: bool,
) -> Tensor:
    if ids.ndim != 2 or ids.shape[1] == 0:
        raise ValueError("ids must be non-empty and shaped [B,S]")
    device = _model_device(model)
    ids = ids.to(device=device, dtype=torch.long)
    working_cache = _clone_cache(cache, config=getattr(model, "config", None))
    if checkpoint_layers:
        return _checkpointed_suffix_hidden(model, ids, working_cache)
    return _suffix_forward(model, ids, working_cache).last_hidden_state


def suffix_hidden(
    model: Any,
    ids: Tensor,
    cache: Any,
    *,
    checkpoint_layers: bool = False,
) -> Tensor:
    """Run a receiver suffix, optionally checkpointing every decoder layer."""
    return _suffix_hidden(
        model,
        ids,
        cache,
        checkpoint_layers=checkpoint_layers,
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def greedy_generate(
    model: Any,
    tokenizer: Any,
    prefix_cache: Any | None,
    suffix_ids: Sequence[int] | Tensor,
    max_new_tokens: int,
) -> dict[str, Any]:
    """Deterministically decode from a cloned prefix cache."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if not isinstance(suffix_ids, Tensor):
        suffix_ids = torch.tensor([list(suffix_ids)], dtype=torch.long)
    elif suffix_ids.ndim == 1:
        suffix_ids = suffix_ids.unsqueeze(0)
    if suffix_ids.ndim != 2 or suffix_ids.shape[0] != 1 or suffix_ids.shape[1] == 0:
        raise ValueError("suffix_ids must be non-empty and shaped [1,S]")
    device = _model_device(model)
    ids = suffix_ids.to(device=device, dtype=torch.long)
    _synchronize(device)
    total_start = time.perf_counter()
    clone_start = total_start
    cache = _clone_cache(prefix_cache, config=getattr(model, "config", None))
    _synchronize(device)
    cache_clone_seconds = time.perf_counter() - clone_start
    eos_id = getattr(tokenizer, "eos_token_id", None)
    generated: list[int] = []
    forward_lengths: list[int] = []
    forward_seconds: list[float] = []
    ended = False
    first_token_seconds: float | None = None
    for _ in range(max_new_tokens):
        _synchronize(device)
        start = time.perf_counter()
        output = _suffix_forward(model, ids, cache)
        logits = model.lm_head(output.last_hidden_state[:, -1])
        token = int(logits.argmax(dim=-1).item())
        _synchronize(device)
        forward_seconds.append(time.perf_counter() - start)
        forward_lengths.append(int(ids.shape[1]))
        generated.append(token)
        if first_token_seconds is None:
            first_token_seconds = time.perf_counter() - total_start
        cache = output.past_key_values
        if eos_id is not None and token == int(eos_id):
            ended = True
            break
        ids = torch.tensor([[token]], device=device, dtype=torch.long)
    _synchronize(device)
    total_seconds = time.perf_counter() - total_start
    return {
        "text": tokenizer.decode(generated, skip_special_tokens=True),
        "token_ids": generated,
        "eos": ended,
        "truncated": not ended and len(generated) == max_new_tokens,
        "forward_lengths": forward_lengths,
        "timing": {
            "total_seconds": total_seconds,
            "first_token_seconds": first_token_seconds,
            "cache_clone_seconds": cache_clone_seconds,
            "forward_seconds": forward_seconds,
        },
    }


def _chat_ids(
    tokenizer: Any, messages: list[dict[str, str]], *, generation: bool
) -> list[int]:
    kwargs = {
        "tokenize": True,
        "add_generation_prompt": generation,
        "return_tensors": "pt",
    }
    try:
        ids = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(ids, Tensor):
        ids = torch.tensor(ids, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0:
        raise ValueError("chat template must produce non-empty token IDs shaped [1,S]")
    return [int(token) for token in ids[0].tolist()]


def _task_label(task: str) -> str:
    if not _TASK_NAME.fullmatch(task):
        raise ValueError("task must be a short identifier, not prompt content")
    return task.replace("_", " ")


def source_ids(tokenizer: Any, question: str) -> list[int]:
    """Render a complete source user message without an assistant prefix."""
    if not question.strip():
        raise ValueError("question must be non-empty")
    return _chat_ids(tokenizer, [{"role": "user", "content": question.strip()}], generation=False)


def receiver_ids(tokenizer: Any, question_or_none: str | None, task: str) -> list[int]:
    """Render the versioned aware or context-unaware receiver prompt."""
    label = _task_label(task)
    system = (
        f"Prompt protocol {PROMPT_VERSION}. Solve the {label} task. "
        "Give concise step-by-step reasoning and end with exactly `Answer: <answer>`."
    )
    if question_or_none is None:
        user = "Use only the problem information provided through the transferred memory."
    else:
        if not question_or_none.strip():
            raise ValueError("aware receiver question must be non-empty")
        user = question_or_none.strip()
    return _chat_ids(
        tokenizer,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        generation=True,
    )


def trace_prompt_ids(tokenizer: Any, row: Mapping[str, Any]) -> list[int]:
    """Render the versioned gold-guided self-trace generation prompt."""
    required = ("task", "question", "gold_answer")
    if any(name not in row or not str(row[name]).strip() for name in required):
        raise ValueError(f"trace row requires non-empty fields {required}")
    label = _task_label(str(row["task"]))
    system = (
        f"Prompt protocol {PROMPT_VERSION}. Create a correct training trace for a {label} task. "
        "Explain the solution step by step and finish with exactly `Answer: <answer>`."
    )
    user = (
        f"Problem:\n{str(row['question']).strip()}\n\n"
        f"Known correct final answer:\n{str(row['gold_answer']).strip()}\n\n"
        "Write a step-by-step solution that reaches that final answer."
    )
    return _chat_ids(
        tokenizer,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        generation=True,
    )


@torch.no_grad()
def native_controls(model: Any, tokenizer: Any) -> dict[str, Any]:
    """Run small native split, reinsertion, and RoPE round-trip controls."""
    ids = torch.tensor(
        [source_ids(tokenizer, "Compute 2 + 3 and state the result.")],
        device=_model_device(model),
        dtype=torch.long,
    )
    if ids.shape[1] < 2:
        raise ValueError("native control prompt must contain at least two tokens")
    split = max(1, ids.shape[1] // 2)
    prefix, suffix = ids[:, :split], ids[:, split:]
    full = model.model(input_ids=ids, use_cache=True, return_dict=True)
    native_prefix = model.model(input_ids=prefix, use_cache=True, return_dict=True)
    direct_cache = _clone_cache(native_prefix.past_key_values, config=model.config)
    split_hidden = _suffix_forward(model, suffix, direct_cache).last_hidden_state

    legacy = cache_to_legacy(native_prefix.past_key_values)
    reinserted = legacy_to_dynamic_cache(
        tuple((key.clone(), value.clone()) for key, value in legacy), config=model.config
    )
    reinserted_before_forward = cache_to_legacy(reinserted)
    native_reinsert_cache_max_abs = max(
        float((native - copied).abs().max())
        for native_pair, copied_pair in zip(legacy, reinserted_before_forward, strict=True)
        for native, copied in zip(native_pair, copied_pair, strict=True)
    )
    reinsert_hidden = _suffix_forward(model, suffix, reinserted).last_hidden_state

    positions = _positions(1, split, 0, ids.device)
    cos, sin = _rope_angles(model, positions, legacy[0][0].dtype)
    content = tuple(
        (remove_rope(key.float(), cos.float(), sin.float()), value.clone())
        for key, value in legacy
    )
    restored = content_to_cache(model, content)
    restored_pairs = cache_to_legacy(restored)
    restored_hidden = _suffix_forward(model, suffix, _clone_cache(restored, model.config)).last_hidden_state

    native_keys = torch.cat([key.flatten() for key, _ in legacy])
    restored_keys = torch.cat([key.flatten() for key, _ in restored_pairs])
    expected = full.last_hidden_state[:, split:]
    errors = {
        "full_split_hidden_max_abs": float((expected - split_hidden).abs().max()),
        "native_reinsert_hidden_max_abs": float((split_hidden - reinsert_hidden).abs().max()),
        "strip_reapply_key_max_abs": float((native_keys - restored_keys).abs().max()),
        "strip_reapply_hidden_max_abs": float((split_hidden - restored_hidden).abs().max()),
    }
    cache_relative_error = float(
        (native_keys - restored_keys).abs().max()
        / native_keys.abs().max().clamp_min(torch.finfo(native_keys.dtype).eps)
    )
    full_log_probs = F.log_softmax(model.lm_head(expected).float(), dim=-1)
    split_log_probs = F.log_softmax(model.lm_head(split_hidden).float(), dim=-1)
    reinsert_log_probs = F.log_softmax(model.lm_head(reinsert_hidden).float(), dim=-1)
    restored_log_probs = F.log_softmax(model.lm_head(restored_hidden).float(), dim=-1)

    def kl(candidate: Tensor, reference: Tensor) -> float:
        return float(F.kl_div(candidate, reference.exp(), reduction="batchmean").abs())

    native_full_split_kl = kl(split_log_probs, full_log_probs)
    native_reinsertion_kl = kl(reinsert_log_probs, split_log_probs)
    restoration_full_kl = kl(restored_log_probs, full_log_probs)
    low_precision = _model_dtype(model) in {torch.float16, torch.bfloat16}
    hidden_report_tolerance = 5e-3 if low_precision else 1e-5
    exact_reinsertion_kl_tolerance = 1e-4 if low_precision else 1e-6
    restoration_kl_margin = 1e-3 if low_precision else 1e-6
    restoration_kl_bound = native_full_split_kl + restoration_kl_margin
    metrics = (
        *errors.values(),
        native_reinsert_cache_max_abs,
        cache_relative_error,
        native_full_split_kl,
        native_reinsertion_kl,
        restoration_full_kl,
        restoration_kl_bound,
    )
    finite = all(math.isfinite(value) for value in metrics)
    return {
        "prompt_version": PROMPT_VERSION,
        "tokens": int(ids.shape[1]),
        "split": split,
        "dtype": str(_model_dtype(model)).removeprefix("torch."),
        # The hidden tolerance is reported for diagnosis only. Native full vs
        # split execution can exceed it in BF16 without any cache corruption.
        "hidden_report_tolerance": hidden_report_tolerance,
        "errors": errors,
        "native_reinsert_cache_max_abs": native_reinsert_cache_max_abs,
        "strip_reapply_key_relative_max": cache_relative_error,
        "native_full_split_kl": native_full_split_kl,
        "native_reinsertion_kl": native_reinsertion_kl,
        "exact_reinsertion_kl_tolerance": exact_reinsertion_kl_tolerance,
        "restoration_full_kl": restoration_full_kl,
        "restoration_kl_margin": restoration_kl_margin,
        "restoration_kl_bound": restoration_kl_bound,
        "forward_audit": {
            "full": [int(ids.shape[1])],
            "split": [int(prefix.shape[1]), int(suffix.shape[1])],
        },
        "finite": finite,
        "passed": (
            finite
            and native_reinsert_cache_max_abs == 0.0
            and native_reinsertion_kl <= exact_reinsertion_kl_tolerance
            and cache_relative_error < 1e-3
            and restoration_full_kl <= restoration_kl_bound
        ),
    }
