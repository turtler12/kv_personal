"""Resident two-GPU runtime for source-guided target-native sparse prefill."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

RESEARCH_ROOT = Path(__file__).resolve().parents[3] / "research"
if str(RESEARCH_ROOT) not in sys.path:
    sys.path.insert(0, str(RESEARCH_ROOT))

from router.research.real_kv_transfer.llama_8b_to_70b_attention_bridge import (  # noqa: E402
    select_attention_blocks,
)
from router.research.real_kv_transfer.functional_benchmark_runner import (  # noqa: E402
    _eos_token_ids,
)
from router.research.real_kv_transfer.llama_8b_to_70b_probe import (  # noqa: E402
    SOURCE_MODEL_ID,
    SOURCE_REVISION,
    TARGET_MODEL_ID,
    TARGET_REVISION,
    target_loader_kwargs,
)
from router.research.real_kv_transfer.llama_8b_to_70b_saliency_longbench_v2 import (  # noqa: E402
    _prefill_cache_chunked,
    _score_prefix_attention_query_chunked,
    _state_with_split_positions,
    expand_positions_with_halo,
    validate_candidate_selected_positions,
)
from router.research.real_kv_transfer.llama_8b_to_70b_saliency_repair import (  # noqa: E402
    prefill_selected_at_original_positions,
)
from router.research.real_kv_transfer.longbench_v2_runner import (  # noqa: E402
    _argmax_choice,
    _choice_token_ids,
    _encode_boundary,
)
from router.research.real_kv_transfer.llama_8b_to_70b_sequential_longbench_v2 import (  # noqa: E402
    _greedy_generate_at_split_positions,
    effective_attention_query_chunk_size,
)

from .policy import (  # noqa: E402
    BLOCK_HALO,
    BLOCK_SIZE,
    CHOICE_SOURCE_WEIGHTS,
    RAW_HEAD,
    RAW_TAIL,
    ChatRequest,
    positions_sha256,
    render_query,
    selected_budget,
    selected_fraction,
)

ATTENTION_LAYERS = 4
ATTENTION_QUERY_CHUNK = 16
PREFILL_CHUNK = 2048


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    source_model: str = SOURCE_MODEL_ID
    source_revision: str = SOURCE_REVISION
    target_model: str = TARGET_MODEL_ID
    target_revision: str = TARGET_REVISION
    source_device: str = "cuda:0"
    target_device: str = "cuda:1"


def _validate_model_reference(
    model: str, revision: str, *, expected_model: str, expected_revision: str
) -> None:
    if revision != expected_revision:
        raise ValueError(
            f"revision must remain pinned to {expected_revision} for {expected_model}"
        )
    if model == expected_model:
        return
    path = Path(model)
    if not path.is_dir() or path.resolve().name != expected_revision:
        raise ValueError(
            "local model paths must be exact Hugging Face snapshot directories "
            f"ending in the pinned revision {expected_revision}"
        )


def _load_tokenizer(model: str, revision: str) -> Any:
    from transformers import AutoTokenizer

    local_snapshot = Path(model).exists()
    return AutoTokenizer.from_pretrained(
        model,
        revision=None if local_snapshot else revision,
        local_files_only=True,
        use_fast=True,
    )


def _load_causal_lm(
    model: str,
    revision: str,
    *,
    device: str,
    nf4: bool,
) -> Any:
    import torch
    from transformers import AutoModelForCausalLM

    if nf4:
        kwargs = target_loader_kwargs(
            torch,
            load_in_4bit=True,
            max_memory=None,
        )
        kwargs["device_map"] = {"": device}
    else:
        kwargs = {
            "torch_dtype": torch.bfloat16,
            "device_map": {"": device},
            "attn_implementation": "sdpa",
        }
    local_snapshot = Path(model).exists()
    return AutoModelForCausalLM.from_pretrained(
        model,
        revision=None if local_snapshot else revision,
        local_files_only=True,
        **kwargs,
    ).eval()


def _sync(torch_module: Any | None = None) -> None:
    """Synchronize every GPU visible to this two-model process."""

    if torch_module is None:
        import torch as torch_module

    if torch_module.cuda.is_available():
        for device_index in range(torch_module.cuda.device_count()):
            torch_module.cuda.synchronize(device_index)


def _timed(function: Any) -> tuple[Any, float]:
    _sync()
    started = time.perf_counter()
    value = function()
    _sync()
    return value, (time.perf_counter() - started) * 1000.0


def _truncation_metadata(finish_reason: str) -> dict[str, bool]:
    if finish_reason not in ("stop", "length"):
        raise ValueError("finish_reason must be 'stop' or 'length'")
    output_truncated = finish_reason == "length"
    return {
        "context_truncated": False,
        "output_truncated": output_truncated,
        "truncated": output_truncated,
    }


def _generation_finish_reason(
    generated: Sequence[int], tokenizer: Any, model: Any
) -> str:
    eos_ids = _eos_token_ids(tokenizer, model)
    return "stop" if generated and int(generated[-1]) in eos_ids else "length"


class SparseContextRuntime:
    """Keep the pinned BF16 source and NF4 target resident on separate GPUs."""

    def __init__(
        self,
        config: RuntimeConfig,
        *,
        source_model: Any | None = None,
        target_model: Any | None = None,
        source_tokenizer: Any | None = None,
        target_tokenizer: Any | None = None,
    ) -> None:
        self.config = config
        _validate_model_reference(
            config.source_model,
            config.source_revision,
            expected_model=SOURCE_MODEL_ID,
            expected_revision=SOURCE_REVISION,
        )
        _validate_model_reference(
            config.target_model,
            config.target_revision,
            expected_model=TARGET_MODEL_ID,
            expected_revision=TARGET_REVISION,
        )
        self.source_tokenizer = source_tokenizer or _load_tokenizer(
            config.source_model, config.source_revision
        )
        self.target_tokenizer = target_tokenizer or _load_tokenizer(
            config.target_model, config.target_revision
        )
        self.source = source_model or _load_causal_lm(
            config.source_model,
            config.source_revision,
            device=config.source_device,
            nf4=False,
        )
        self.target = target_model or _load_causal_lm(
            config.target_model,
            config.target_revision,
            device=config.target_device,
            nf4=True,
        )

    def identity(self) -> dict[str, Any]:
        return {
            "runtime": "custom-source-guided-sparse-context",
            "provider_managed_decoder": False,
            "source": {
                "model": SOURCE_MODEL_ID,
                "revision": SOURCE_REVISION,
                "configured_model": self.config.source_model,
                "device": self.config.source_device,
                "dtype": "bfloat16",
            },
            "target": {
                "model": TARGET_MODEL_ID,
                "revision": TARGET_REVISION,
                "configured_model": self.config.target_model,
                "device": self.config.target_device,
                "weights": "nf4-double-quant",
                "compute_dtype": "bfloat16",
            },
        }

    def _tokens(self, request: ChatRequest) -> tuple[list[int], list[int]]:
        query_text = render_query(request)
        source_document, source_query = _encode_boundary(
            self.source_tokenizer, request.context, query_text
        )
        target_document, target_query = _encode_boundary(
            self.target_tokenizer, request.context, query_text
        )
        if source_document != target_document or source_query != target_query:
            raise ValueError("pinned source and target tokenizers produced different tokens")
        limit = int(getattr(self.target.config, "max_position_embeddings", 131072))
        if len(target_document) + len(target_query) + request.max_tokens > limit:
            raise ValueError("request exceeds the target model context window")
        return target_document, target_query

    def _source_selection(
        self, document: Sequence[int], query: Sequence[int], request: ChatRequest
    ) -> tuple[tuple[int, ...], Any, dict[str, float]]:
        import torch

        budget = selected_budget(len(document), request.category)
        if budget >= len(document):
            raise ValueError(
                "optimized mode requires a context longer than its selected-token budget; use native mode"
            )
        prefix_output, prefix_ms = _timed(
            lambda: _prefill_cache_chunked(
                self.source,
                torch.tensor([list(document)], dtype=torch.long),
                PREFILL_CHUNK,
            )
        )
        effective_chunk = effective_attention_query_chunk_size(
            prefix_token_count=len(document),
            configured_max_chunk_size=ATTENTION_QUERY_CHUNK,
        )
        scored, score_ms = _timed(
            lambda: _score_prefix_attention_query_chunked(
                self.source,
                torch.tensor([list(query)], dtype=torch.long),
                prefix_output.past_key_values,
                len(document),
                ATTENTION_LAYERS,
                effective_chunk,
                preserve_query_tokens=False,
                query_reduction="mean",
                return_final_logits=request.choices is not None,
            )
        )
        if request.choices is not None:
            token_scores, source_logits = scored
        else:
            token_scores, source_logits = scored, None
        selection = select_attention_blocks(
            token_scores,
            block_size=BLOCK_SIZE,
            token_budget=budget,
            raw_head=RAW_HEAD,
            raw_tail=RAW_TAIL,
        )
        positions = expand_positions_with_halo(
            selection.positions,
            token_count=len(document),
            block_halo=BLOCK_HALO,
        )
        validate_candidate_selected_positions(
            positions, document_token_count=len(document)
        )
        source_choice_logits: dict[str, float] = {}
        if source_logits is not None:
            _, source_choice_logits = _argmax_choice(
                source_logits, _choice_token_ids(self.source_tokenizer)
            )
        return positions, source_choice_logits, {
            "source_document_prefill_ms": prefix_ms,
            "source_query_attention_ms": score_ms,
        }

    def _target_state(
        self,
        document: Sequence[int],
        query: Sequence[int],
        positions: Sequence[int] | None,
    ) -> tuple[Any, Any, dict[str, float], int]:
        import torch

        if positions is None:
            prefix, prefill_ms = _timed(
                lambda: _prefill_cache_chunked(
                    self.target,
                    torch.tensor([list(document)], dtype=torch.long),
                    PREFILL_CHUNK,
                )
            )
            compact_count = len(document)
        else:
            selected = [document[position] for position in positions]
            prefix, prefill_ms = _timed(
                lambda: prefill_selected_at_original_positions(
                    self.target,
                    torch.tensor([selected], dtype=torch.long),
                    torch.tensor(list(positions), dtype=torch.long),
                )
            )
            compact_count = len(selected)
        state, query_ms = _timed(
            lambda: _state_with_split_positions(
                self.target,
                torch.tensor([list(query)], dtype=torch.long),
                prefix.past_key_values,
                original_position=len(document),
                compact_cache_position=compact_count,
            )
        )
        logits, cache, _ = state
        return logits, cache, {
            "target_document_prefill_ms": prefill_ms,
            "target_query_ms": query_ms,
        }, compact_count

    def complete(self, request: ChatRequest) -> dict[str, Any]:
        document, query = self._tokens(request)
        started = time.perf_counter()
        source_timings: dict[str, float] = {}
        positions: tuple[int, ...] | None = None
        source_choice_logits: Mapping[str, float] = {}
        if request.mode == "optimized":
            positions, source_choice_logits, source_timings = self._source_selection(
                document, query, request
            )
        logits, cache, target_timings, compact_count = self._target_state(
            document, query, positions
        )
        if request.choices is not None:
            _, target_scores = _argmax_choice(
                logits, _choice_token_ids(self.target_tokenizer)
            )
            scores = target_scores
            fusion = False
            if request.mode == "optimized":
                from router.research.real_kv_transfer.llama_8b_to_70b_saliency_longbench_v2 import blend_choice_logprobs

                scores = blend_choice_logprobs(
                    target_scores,
                    source_choice_logits,
                    source_weight=CHOICE_SOURCE_WEIGHTS[request.category or ""],
                )
                fusion = True
            answer = max(scores, key=scores.__getitem__)
            generated_count = 1
            finish_reason = "stop"
        else:
            generated, generation_ms = _timed(
                lambda: _greedy_generate_at_split_positions(
                    self.target,
                    logits,
                    cache,
                    tokenizer=self.target_tokenizer,
                    max_new_tokens=request.max_tokens,
                    original_next_position=len(document) + len(query),
                    compact_next_position=compact_count + len(query),
                )
            )
            target_timings["target_generation_ms"] = generation_ms
            answer = self.target_tokenizer.decode(
                generated, skip_special_tokens=True
            )
            generated_count = len(generated)
            finish_reason = _generation_finish_reason(
                generated, self.target_tokenizer, self.target
            )
            fusion = False
        elapsed = (time.perf_counter() - started) * 1000.0
        selected = positions or ()
        return {
            "answer": answer,
            "finish_reason": finish_reason,
            "usage": {
                "context_tokens": len(document),
                "query_tokens": len(query),
                "completion_tokens": generated_count,
            },
            "onetriangle": {
                "mode": request.mode,
                "method": "source-guided-sparse-target-native-prefill",
                "custom_runtime": True,
                "provider_managed_decoder": False,
                "selected_token_count": len(selected),
                "selected_token_fraction": selected_fraction(request.category)
                if positions is not None
                else None,
                "selected_positions": list(selected),
                "selected_positions_sha256": positions_sha256(selected),
                "original_rope_positions_preserved": positions is not None,
                **_truncation_metadata(finish_reason),
                "choice_logit_fusion": fusion,
                "category": request.category,
                "phase_timings_ms": {**source_timings, **target_timings},
                "request_ms": elapsed,
            },
        }
