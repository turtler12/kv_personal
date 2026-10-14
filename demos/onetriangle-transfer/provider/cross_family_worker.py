"""Source-only Llama-to-Qwen mapped prefill for the validated cross-family pairs."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from cache_exchange import digest_file, publish_cache
from profiles import validate_snapshot_path

from research.router.research.real_kv_transfer.cross_family_alignment_fast import (
    apply_alignment,
    token_overlap_plan,
)

SYSTEM_PROMPT = (
    "Use the supplied box records. Answer with exactly one lowercase color word. "
    "Do not add punctuation or explanation."
)
ASSISTANT_ACKNOWLEDGEMENT = "I will use these records."
USER_BOUNDARY = "<|im_start|>user\n"


def _head_dim(config: Any) -> int:
    return int(
        getattr(
            config,
            "head_dim",
            int(config.hidden_size) // int(config.num_attention_heads),
        )
    )


def _transformer_classes() -> tuple[Any, Any, Any]:
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    return AutoConfig, AutoModelForCausalLM, AutoTokenizer


def _mapper_types() -> tuple[Any, Any]:
    from research.router.research.real_kv_transfer.cross_family_optimized import (
        fold_mapper,
    )
    from research.router.research.real_kv_transfer.cross_family_prefill import (
        CacheTranslator,
    )

    return CacheTranslator, fold_mapper


def _target_rotary(config: Any, target_type: str, device: torch.device) -> Any:
    if target_type == "qwen3":
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

        return Qwen3RotaryEmbedding(config, device=device)
    if target_type == "qwen2":
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

        return Qwen2RotaryEmbedding(config, device=device)
    raise ValueError("unsupported target architecture")


def _capture_source_content(
    cache: Any, model: Any, device: torch.device
) -> torch.Tensor:
    from research.router.research.real_kv_transfer.cross_family_multigpu import (
        _capture_content_to_device,
    )

    return _capture_content_to_device(cache, model, device)


def _target_cos_sin(
    geometry: Any, length: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    rotary = geometry.model.rotary_emb
    positions = torch.arange(length, device=device, dtype=torch.long)[None]
    dummy = torch.zeros(1, length, 1, device=device, dtype=torch.float32)
    cos, sin = rotary(dummy, positions)
    return cos[:, None].float(), sin[:, None].float()


def _rotate_half(tensor: torch.Tensor) -> torch.Tensor:
    left, right = tensor.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def _resolve_snapshot(
    model: str,
    revision: str,
    override: str | Path | None,
    *,
    local_files_only: bool,
    allow_patterns: Sequence[str] | None = None,
) -> str:
    """Resolve one immutable snapshot without allowing an override to evade its pin."""

    if override is not None:
        return str(validate_snapshot_path(override, model, revision))

    from huggingface_hub import snapshot_download

    kwargs: dict[str, Any] = {
        "revision": revision,
        "local_files_only": local_files_only,
    }
    if allow_patterns is not None:
        kwargs["allow_patterns"] = list(allow_patterns)
    return snapshot_download(model, **kwargs)


def _validate_config(config: Any, profile: Any, *, source: bool) -> None:
    if source:
        if getattr(config, "model_type", None) != "llama":
            raise ValueError("source snapshot must use the Llama architecture")
        if int(config.num_hidden_layers) != 32:
            raise ValueError("source layer geometry differs from the trained mapper")
        if int(config.num_key_value_heads) != 8 or _head_dim(config) != 128:
            raise ValueError("source KV geometry differs from the trained mapper")
        return

    if getattr(config, "model_type", None) != profile.target_type:
        raise ValueError("target architecture differs from the selected profile")
    expected = {
        "num_hidden_layers": profile.layers,
        "num_key_value_heads": profile.kv_heads,
        "head_dim": profile.head_dim,
        "max_position_embeddings": profile.max_position_embeddings,
    }
    actual = {
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_key_value_heads": int(config.num_key_value_heads),
        "head_dim": _head_dim(config),
        "max_position_embeddings": int(config.max_position_embeddings),
    }
    if actual != expected:
        raise ValueError("target geometry differs from the selected profile")
    if int(config.vocab_size) != profile.vocab_size:
        raise ValueError("target vocabulary differs from the selected profile")
    rope_parameters = getattr(config, "rope_parameters", None)
    rope_theta = (
        rope_parameters.get("rope_theta")
        if isinstance(rope_parameters, Mapping)
        else getattr(config, "rope_theta", None)
    )
    rope_type = (
        rope_parameters.get("rope_type", "default")
        if isinstance(rope_parameters, Mapping)
        else "default"
    )
    if float(rope_theta) != float(profile.rope_theta) or rope_type != "default":
        raise ValueError("target RoPE differs from the trained mapper")
    if getattr(config, "partial_rotary_factor", 1.0) not in (None, 1.0):
        raise ValueError("partial rotary embeddings are unsupported")
    if bool(getattr(config, "use_sliding_window", False)):
        raise ValueError("sliding-window attention is unsupported")
    if any(
        layer_type != "full_attention"
        for layer_type in (getattr(config, "layer_types", None) or ())
    ):
        raise ValueError("hybrid target attention is unsupported")


def _checkpoint_state(checkpoint: Path, profile: Any) -> tuple[Mapping[str, Any], int]:
    if digest_file(checkpoint) != profile.mapper_sha256:
        raise ValueError("mapper checkpoint SHA256 differs from the selected profile")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or not isinstance(
        payload.get("state_dict"), Mapping
    ):
        raise ValueError("mapper checkpoint must contain a state_dict")
    state = payload["state_dict"]
    if payload.get("alignment", "overlap") != "overlap":
        raise ValueError("mapper checkpoint was not trained with overlap alignment")
    down = state.get("down")
    if not isinstance(down, torch.Tensor) or down.ndim != 3:
        raise ValueError("mapper checkpoint has no valid low-rank projection")
    rank = int(down.shape[-1])
    if rank <= 0 or (
        "rank" in payload
        and (type(payload["rank"]) is not int or payload["rank"] != rank)
    ):
        raise ValueError("mapper checkpoint rank metadata differs from its state")
    if any(
        not isinstance(value, torch.Tensor)
        or (value.is_floating_point() and not bool(torch.isfinite(value).all()))
        for value in state.values()
    ):
        raise ValueError("mapper checkpoint contains invalid or non-finite state")
    return state, rank


def _render_prompt(tokenizer: Any, context: str, query: str) -> tuple[str, str]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": context},
        {"role": "assistant", "content": ASSISTANT_ACKNOWLEDGEMENT},
    ]
    question = {"role": "user", "content": query}
    whole = tokenizer.apply_chat_template(
        messages + [question],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(whole, str) or USER_BOUNDARY not in whole:
        raise ValueError(
            "target tokenizer did not render the pinned Qwen chat contract"
        )
    prefix = whole[: whole.rindex(USER_BOUNDARY)]
    if not prefix or not whole.startswith(prefix):
        raise ValueError("target tokenizer produced an unstable history prefix")
    return prefix, whole


class CrossFamilyPrefillWorker:
    """Map a Llama 3.1 8B prefix into a pinned Qwen receiver cache."""

    def __init__(
        self,
        checkpoint: Path,
        *,
        profile: Any,
        device: str = "cuda:0",
        local_files_only: bool = True,
        transport: str = "filesystem",
        decoder_tp: int = 1,
        source_path: str | Path | None = None,
        target_path: str | Path | None = None,
    ) -> None:
        AutoConfig, AutoModelForCausalLM, AutoTokenizer = _transformer_classes()
        CacheTranslator, fold_mapper = _mapper_types()

        if transport not in {"filesystem", "cuda-ipc"}:
            raise ValueError("unsupported cache transport")
        if type(decoder_tp) is not int or decoder_tp not in {1, 2, 4}:
            raise ValueError("decoder_tp must be 1, 2, or 4")
        if profile.kv_heads % decoder_tp:
            raise ValueError("decoder_tp must divide the target KV-head count")
        self.profile = profile
        self.transport = transport
        self.decoder_tp = decoder_tp
        self.ipc_owners: dict[str, torch.Tensor] = {}
        if transport == "cuda-ipc":
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            os.environ.pop("PYTORCH_ALLOC_CONF", None)
        self.device = torch.device(device)

        source_snapshot = _resolve_snapshot(
            profile.source_model,
            profile.source_revision,
            source_path,
            local_files_only=local_files_only,
        )
        target_snapshot = _resolve_snapshot(
            profile.target_model,
            profile.target_revision,
            target_path,
            local_files_only=local_files_only,
            allow_patterns=(
                "config.json",
                "generation_config.json",
                "tokenizer*",
                "vocab.json",
                "merges.txt",
                "special_tokens_map.json",
                "added_tokens.json",
            ),
        )
        source_config = AutoConfig.from_pretrained(
            source_snapshot, local_files_only=True, trust_remote_code=False
        )
        target_config = AutoConfig.from_pretrained(
            target_snapshot, local_files_only=True, trust_remote_code=False
        )
        _validate_config(source_config, profile, source=True)
        _validate_config(target_config, profile, source=False)

        self.source_tokenizer = AutoTokenizer.from_pretrained(
            source_snapshot,
            local_files_only=True,
            trust_remote_code=False,
            use_fast=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            target_snapshot,
            local_files_only=True,
            trust_remote_code=False,
            use_fast=True,
        )
        source_model = (
            AutoModelForCausalLM.from_pretrained(
                source_snapshot,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
            .requires_grad_(False)
        )
        self.source = source_model

        state, rank = _checkpoint_state(Path(checkpoint), profile)
        source_width = (
            2 * int(source_config.num_key_value_heads) * _head_dim(source_config)
        )
        target_width = 2 * profile.kv_heads * profile.head_dim
        mapper = CacheTranslator(
            int(source_config.num_hidden_layers),
            source_width,
            profile.layers,
            target_width,
            rank=rank,
        )
        mapper.load_state_dict(state, strict=True)
        mapper.to(self.device).eval()
        self.mapper = fold_mapper(mapper, torch.bfloat16, layer_chunk_size=8).eval()
        self.mapper_digest = profile.mapper_sha256

        rotary = _target_rotary(target_config, profile.target_type, self.device)
        self.target_geometry = SimpleNamespace(
            config=target_config,
            model=SimpleNamespace(rotary_emb=rotary),
        )

    def _encoded(
        self, context: str, query: str, max_tokens: int
    ) -> tuple[str, dict[str, Any], dict[str, Any], list[int]]:
        if (
            not isinstance(context, str)
            or not context.strip()
            or not isinstance(query, str)
            or not query.strip()
        ):
            raise ValueError("context and query must be nonempty strings")
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        prefix, whole = _render_prompt(self.tokenizer, context, query)
        source_encoding = self.source_tokenizer(
            prefix, add_special_tokens=False, return_offsets_mapping=True
        )
        target_encoding = self.tokenizer(
            prefix, add_special_tokens=False, return_offsets_mapping=True
        )
        context_ids = list(target_encoding["input_ids"])
        prompt_ids = list(self.tokenizer.encode(whole, add_special_tokens=False))
        suffix_ids = list(
            self.tokenizer.encode(whole[len(prefix) :], add_special_tokens=False)
        )
        if context_ids + suffix_ids != prompt_ids:
            raise ValueError("target tokenization crosses the cache/query boundary")
        if len(context_ids) > self.profile.max_context_tokens:
            raise ValueError("context exceeds the mapped-prefill profile limit")
        if len(prompt_ids) + max_tokens > self.profile.max_model_len:
            raise ValueError("request exceeds the target model token budget")
        return prefix, source_encoding, target_encoding, prompt_ids

    def encode(
        self, context: str, query: str, max_tokens: int
    ) -> tuple[list[int], list[int]]:
        _, _, target_encoding, prompt_ids = self._encoded(context, query, max_tokens)
        return list(target_encoding["input_ids"]), prompt_ids

    def _mapped_pairs(
        self,
        prefix: str,
        source_encoding: Mapping[str, Any],
        target_encoding: Mapping[str, Any],
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        plan = token_overlap_plan(
            source_encoding["offset_mapping"],
            target_encoding["offset_mapping"],
            text_length=len(prefix),
        ).to(self.device)
        ids = torch.tensor(
            [source_encoding["input_ids"]], dtype=torch.long, device=self.device
        )
        positions = torch.arange(ids.shape[-1], device=self.device, dtype=torch.long)
        output = self.source(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            cache_position=positions,
            position_ids=positions.unsqueeze(0),
            use_cache=True,
            logits_to_keep=1,
        )
        content = _capture_source_content(
            output.past_key_values, self.source, self.device
        )
        aligned = apply_alignment(content, plan)
        prediction = self.mapper(aligned)
        del content, aligned

        length = int(prediction.shape[1])
        if tuple(prediction.shape) != (
            self.profile.layers,
            length,
            2 * self.profile.kv_heads * self.profile.head_dim,
        ):
            raise ValueError("mapped cache geometry differs from the selected profile")
        cos, sin = _target_cos_sin(self.target_geometry, length, self.device)
        result = []
        for layer in prediction:
            key, value = layer.float().chunk(2, dim=-1)
            key = key.reshape(
                length, self.profile.kv_heads, self.profile.head_dim
            ).transpose(0, 1)[None]
            value = value.reshape(
                length, self.profile.kv_heads, self.profile.head_dim
            ).transpose(0, 1)[None]
            key = key * cos + _rotate_half(key) * sin
            result.append((key.bfloat16(), value.bfloat16()))
        return tuple(result)

    @torch.inference_mode()
    def export(
        self,
        context: str,
        query: str,
        root: Path,
        *,
        block_size: int = 16,
        max_tokens: int = 64,
    ) -> dict[str, Any]:
        prefix, source_encoding, target_encoding, prompt_ids = self._encoded(
            context, query, max_tokens
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        mapped = self._mapped_pairs(prefix, source_encoding, target_encoding)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        translated = time.perf_counter()
        context_ids = list(target_encoding["input_ids"])
        manifest = publish_cache(
            root,
            context_ids,
            mapped,
            block_size=block_size,
            identity=self.profile.identity,
            ipc_owners=(self.ipc_owners if self.transport == "cuda-ipc" else None),
            consumer_count=self.decoder_tp,
        )
        finished = time.perf_counter()
        return {
            "cache_id": manifest["cache_id"],
            "prompt_token_ids": prompt_ids,
            "context_tokens": len(context_ids),
            "source_tokens": len(source_encoding["input_ids"]),
            "imported_prefix_tokens": manifest["prefix_length"],
            "target_prompt_tokens": len(prompt_ids) - manifest["prefix_length"],
            "context_tail_tokens": len(context_ids) - manifest["prefix_length"],
            "source_prefill_and_map_ms": (translated - started) * 1000,
            "publish_ms": (finished - translated) * 1000,
            "target_weights_loaded": False,
            "mapper_sha256": self.mapper_digest,
            "profile": self.profile.name,
        }


__all__ = ["CrossFamilyPrefillWorker"]
