"""Qualified runtime-v7 no-grad long-context evaluation adapter.

This module is intentionally limited to one fresh case/arm evaluation.  Stage
orchestration, checkpoint admission, private-case loading, and scientific
aggregation belong to the separately versioned evaluator. Runtime checks here
bind the supplied models and reviewed method; they do not admit a checkpoint,
private split, capacity proof, or production run.
The admitting executor must call ``verify_pre_cuda_method`` before model load;
the adapter checks the supplied resident runtime outside every timed interval.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
from torch import Tensor
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask_recent_torch
from transformers.modeling_utils import AttentionInterface

from router.research.real_kv_transfer.cross_family_alignment_fast import (
    SparseTokenAlignment,
    apply_alignment,
    token_overlap_plan,
)
from router.research.real_kv_transfer.cross_family_multigpu import (
    _model_input_device,
)
from router.research.real_kv_transfer.cross_family_prefill import pairs

import attention_recompute_v1 as attention
import canonical_mapper
import long_context_runtime_v3 as runtime_v3
import long_context_runtime_v7 as runtime_v7

# Runtime v6 deliberately reuses these exact private v3 operations without
# exporting them; keep their reviewed origin explicit.
from long_context_runtime_v3 import (
    _dynamic_from_fresh_layers,
    _mapped_chunk_to_kv,
    _unrotated_content_chunk,
)
from long_context_runtime_v7 import (
    LongContextRuntime,
    build_mapped_cache_chunked,
)


AlignmentMode = Literal["dense", "sparse"]
ARMS = (
    "native",
    "dense",
    "sparse",
    "split_native",
    "wrong_source",
    "wrong_native",
    "source_zero",
    "target_zero",
    "no_context",
)
TRANSFER_ARMS = {"dense", "sparse", "wrong_source", "source_zero", "target_zero"}
SCHEMA_VERSION = "scale72-long-context-evaluation-adapter/v4"
METHOD_SOURCE_SHA256 = {
    "long_context_runtime_v3.py": "b60182c27abfe925aa36f2d3e9a80fd9a6ffe5afa149a772df564fe48fb9bc65",
    "long_context_runtime_v7.py": "1ff3a2a165135dbf07d155b8a3bac1a1a6b3db58495447f9feee2b222e2ed70a",
    "attention_recompute_v1.py": "1e6054688156ebcd0cbe54ba07aaab5e0174e24ac588be1e161f3b809981dde3",
    "canonical_mapper.py": "986de00fe88b40fa877a22658ac3bfb3be717fa048e8d845bbf0b0dc934d45dd",
}


def _method_sources() -> dict[str, str]:
    """Verify the imported reviewed method, independent of deployment location."""
    result = {}
    for module in (runtime_v3, runtime_v7, attention, canonical_mapper):
        filename = module.__file__
        if not isinstance(filename, str):
            raise ValueError("evaluation method source origin is missing")
        path = Path(filename).resolve()
        expected_path = Path(__file__).resolve().parent / path.name
        expected = METHOD_SOURCE_SHA256.get(path.name)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if path != expected_path or expected is None or digest != expected:
            raise ValueError("evaluation method source origin/hash differs")
        result[path.name] = digest
    return result


def verify_pre_cuda_method() -> dict[str, Any]:
    """Read-only method check for the separately admitted model-loading executor.

    This neither sets numerical flags nor registers attention, acquires leases,
    reads cases/checkpoints, or authorizes a production run.
    """
    if torch.cuda.is_initialized():
        raise ValueError("evaluation method admission must precede CUDA initialization")
    if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is not True:
        raise ValueError("evaluation requires the default BF16 reduction policy")
    return {
        "schema_version": "scale72-long-context-evaluation-method/v4",
        "method_source_sha256": _method_sources(),
        "cuda_initialized": False,
        "bf16_reduced_precision_reduction": True,
        "production_admission_verified": False,
    }


def _rebalanced_binding(runtime: LongContextRuntime) -> dict[str, Any]:
    current = runtime_v7.verify_vjp_runtime(
        runtime,
        {
            "target_runtime_config": copy.deepcopy(
                runtime_v7.predecessor.EXPECTED_TARGET_RUNTIME
            )
        },
    )
    # Process-local VJP counters are observations. They are not part of the
    # immutable inference method identity and inference imposes no training
    # counter threshold.
    return {
        key: value
        for key, value in current.items()
        if key != "detached_cache_vjp_counters"
    }


def _configuration(runtime: LongContextRuntime) -> dict[str, Any]:
    return {
        "source": runtime.source.config.to_dict(),
        "target": runtime.target.config.to_dict(),
        "target_generation": runtime.target.generation_config.to_dict(),
    }


def _registration() -> dict[str, Any]:
    current = attention.attention_recompute_registration()
    if (AttentionInterface._global_mapping.get("sdpa") is not sdpa_attention_forward
            or AttentionMaskInterface._global_mapping.get("sdpa") is not sdpa_mask_recent_torch):
        raise ValueError("evaluation requires the original SDPA attention and mask callables")
    if current["registered"] is not True or current["mask_is_sdpa_mask"] is not True:
        raise ValueError("evaluation requires the exact registered attention and SDPA mask")
    # Counters are live process-local observations, not immutable method identity.
    return {key: value for key, value in current.items() if key != "counters"}


@dataclass(frozen=True)
class SourceCapture:
    features: Tensor
    source_tokens: int
    target_tokens: int


def _canonical_placement(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("receiver placement must be a mapping or null")
    result: dict[str, str] = {}
    for key, device in sorted(value.items(), key=lambda item: str(item[0])):
        normalized = (
            torch.device(f"cuda:{device}")
            if isinstance(device, int)
            else torch.device(device)
        )
        result[str(key)] = str(normalized)
    return result


def _placement_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _cache_length(cache: Any) -> int:
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    layers = pairs(cache)
    if not layers:
        raise ValueError("cache contains no layers")
    lengths = {int(key.shape[-2]) for key, _value in layers}
    if len(lengths) != 1:
        raise ValueError("cache layers have inconsistent sequence lengths")
    return lengths.pop()


def _normalized(value: str) -> str:
    return value.casefold().strip().strip(". !\n")


def _eos_ids(model: Any) -> tuple[int, ...]:
    generation = getattr(model, "generation_config", None)
    value = getattr(generation, "eos_token_id", None)
    values = (
        [value] if isinstance(value, int) and not isinstance(value, bool) else value
    )
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("receiver generation config requires EOS token ids")
    result = tuple(dict.fromkeys(values))
    if any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for item in result
    ):
        raise ValueError("receiver EOS token ids must be non-negative integers")
    return result


def _validate_case(case: Mapping[str, Any]) -> None:
    required = {
        "id",
        "prefix",
        "suffix",
        "empty",
        "answer",
        "wrong_prefix",
        "wrong_answer",
    }
    missing = sorted(required - case.keys())
    if missing:
        raise ValueError(f"case missing required fields: {', '.join(missing)}")
    if not isinstance(case["id"], str) or not case["id"]:
        raise ValueError("case id must be a non-empty string")
    for field in required - {"id"}:
        if not isinstance(case[field], str):
            raise ValueError(f"case field {field!r} must be a string")
    if not case["answer"].strip() or not case["wrong_answer"].strip():
        raise ValueError("case answers must be non-empty")


def _apply_dense_alignment_chunked(
    features: Tensor,
    plan: SparseTokenAlignment,
    *,
    target_chunk_size: int,
) -> Tensor:
    """Apply the exact dense alignment in bounded target-row chunks.

    The full ``[target_tokens, source_tokens]`` matrix is never materialized.
    ``features`` and arithmetic remain FP32 until each output chunk is compacted.
    """

    if features.device.type != "cpu" or features.dtype != torch.float32:
        raise ValueError("dense alignment expects CPU FP32 features")
    if features.ndim != 2 or features.shape[0] != plan.source_tokens:
        raise ValueError("dense alignment source geometry differs")
    if target_chunk_size <= 0:
        raise ValueError("dense target chunk size must be positive")
    result = torch.empty(
        (plan.target_tokens, features.shape[1]), dtype=torch.bfloat16, device="cpu"
    )
    target_index = plan.target_index.cpu()
    source_index = plan.source_index.cpu()
    weight = plan.weight.cpu()
    for start in range(0, plan.target_tokens, target_chunk_size):
        stop = min(start + target_chunk_size, plan.target_tokens)
        selected = (target_index >= start) & (target_index < stop)
        matrix = torch.zeros(
            (stop - start, plan.source_tokens), dtype=torch.float32, device="cpu"
        )
        matrix.index_put_(
            (target_index[selected] - start, source_index[selected]),
            weight[selected],
            accumulate=True,
        )
        result[start:stop].copy_(torch.matmul(matrix, features).to(torch.bfloat16))
    return result


class LongContextEvaluationAdapterV4:
    """One-case evaluator over supplied frozen models, tokenizer snapshots, and mapper."""

    def __init__(
        self,
        runtime: LongContextRuntime,
        source_tokenizer: Any,
        target_tokenizer: Any,
        *,
        alignment_mode: AlignmentMode,
        token_chunk_size: int = 1024,
        dense_target_chunk_size: int = 256,
        normalize_target_keys: bool = False,
        clock: Callable[[], float] = time.perf_counter,
        event_hook: Callable[[str], None] | None = None,
    ) -> None:
        if alignment_mode not in {"dense", "sparse"}:
            raise ValueError("alignment_mode must be dense or sparse")
        if token_chunk_size <= 0 or dense_target_chunk_size <= 0:
            raise ValueError("chunk sizes must be positive")
        if not isinstance(runtime, LongContextRuntime):
            raise ValueError("evaluation requires a runtime-v7 instance")
        self._method_source_sha256 = _method_sources()
        self._runtime_binding = copy.deepcopy(_rebalanced_binding(runtime))
        self.runtime = runtime
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self.alignment_mode = alignment_mode
        self.token_chunk_size = int(token_chunk_size)
        self.dense_target_chunk_size = int(dense_target_chunk_size)
        self.normalize_target_keys = bool(normalize_target_keys)
        self.clock = clock
        self.event_hook = event_hook
        self._placement = _canonical_placement(runtime.target_device_map)
        self._actual_placement = _canonical_placement(
            getattr(runtime.target, "hf_device_map", None)
        )
        if self._actual_placement != self._placement:
            raise ValueError(
                "runtime placement snapshot differs from receiver device map"
            )
        self._placement_sha256 = _placement_sha256(self._placement)
        self._generation = 0
        self._case_metadata: dict[str, Any] = {}
        self._configuration = copy.deepcopy(_configuration(runtime))
        self._registration = _registration()
        self._assert_runtime()

    def _assert_runtime(self) -> None:
        if self.runtime.source.config._attn_implementation != "sdpa":
            raise ValueError("evaluation source must use standard SDPA")
        if self.runtime.target.config._attn_implementation != attention.ATTENTION_ALIAS:
            raise ValueError("evaluation receiver must use the unchanged runtime-v3 attention alias")
        for name, model in (("source", self.runtime.source), ("receiver", self.runtime.target)):
            if any(module.training for module in model.modules()):
                raise ValueError(f"{name} model must remain in eval mode")
            if any(parameter.requires_grad for parameter in model.parameters()):
                raise ValueError(f"{name} model must remain frozen")
        if self.runtime.target.config.attention_dropout != 0.0:
            raise ValueError("evaluation receiver attention dropout must be zero")
        if _registration() != self._registration:
            raise ValueError("evaluation attention registration changed")
        if _configuration(self.runtime) != self._configuration:
            raise ValueError("evaluation model/generation configuration changed")
        self._assert_placement()
        if _rebalanced_binding(self.runtime) != self._runtime_binding:
            raise ValueError("evaluation rebalanced runtime binding changed")

    def runtime_provenance(self) -> dict[str, Any]:
        """Metadata for the admitting executor; this is not production admission."""
        self._assert_runtime()
        if _method_sources() != self._method_source_sha256:
            raise ValueError("evaluation method sources changed")
        target = self.runtime.target.config
        return {
            "schema_version": "scale72-long-context-evaluation-runtime/v4",
            "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "method_source_sha256": copy.deepcopy(self._method_source_sha256),
            "source_attention": "sdpa",
            "target_attention": attention.ATTENTION_ALIAS,
            "attention_registration": copy.deepcopy(self._registration),
            "attention_counters": attention.attention_recompute_counters(),
            "detached_cache_vjp_counters": runtime_v7.vjp_counters(),
            "configuration_sha256": _placement_sha256(self._configuration),
            "target_max_position_embeddings": target.max_position_embeddings,
            "target_rope_scaling": copy.deepcopy(target.rope_scaling),
            "target_eos_token_ids": list(_eos_ids(self.runtime.target)),
            "receiver_placement": copy.deepcopy(self._placement),
            "receiver_placement_sha256": self._placement_sha256,
            "runtime_binding": copy.deepcopy(self._runtime_binding),
            "receiver_layer_counts": list(runtime_v7.predecessor.QWEN_LAYER_COUNTS),
            "bf16_reduced_precision_reduction": True,
            "native_qwen_mlp": True,
            "placement_change_only": True,
            "evaluation_uses_no_grad": True,
            "production_admission_verified": False,
        }

    def _event(self, name: str) -> None:
        if self.event_hook is not None:
            self.event_hook(name)

    def _assert_placement(self) -> None:
        current = _canonical_placement(self.runtime.target_device_map)
        actual = _canonical_placement(
            getattr(self.runtime.target, "hf_device_map", None)
        )
        if current != self._placement or actual != self._actual_placement:
            raise RuntimeError("receiver placement changed after adapter construction")

    def _sync(self) -> None:
        devices: set[torch.device] = set()
        for module in (self.runtime.source, self.runtime.target, self.runtime.mapper):
            for tensor in (*module.parameters(), *module.buffers()):
                if tensor.device.type == "cuda":
                    devices.add(tensor.device)
        if self._placement is not None:
            devices.update(
                torch.device(value)
                for value in self._placement.values()
                if torch.device(value).type == "cuda"
            )
        for device in sorted(devices, key=lambda item: int(item.index or 0)):
            torch.cuda.synchronize(device)

    def reset_cold_metadata(self, case_id: str) -> dict[str, Any]:
        """Drop all adapter-owned case state and issue a unique cold receipt."""

        if not isinstance(case_id, str) or not case_id:
            raise ValueError("case_id must be a non-empty string")
        previous_cleared = bool(self._case_metadata)
        self._case_metadata.clear()
        self._generation += 1
        receipt = {
            "generation": self._generation,
            "case_id_sha256": hashlib.sha256(case_id.encode()).hexdigest(),
            "previous_case_metadata_cleared": previous_cleared,
            "scope": "adapter_case_state",
        }
        self._case_metadata["receipt"] = receipt
        self._event("cold_metadata_reset")
        return copy.deepcopy(receipt)

    def _ids(self, tokenizer: Any, text: str, model: Any) -> Tensor:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("evaluation text tokenized to an empty sequence")
        return torch.tensor([ids], dtype=torch.long, device=_model_input_device(model))

    def _offset_encoding(self, tokenizer: Any, text: str) -> dict[str, Any]:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded.get("input_ids")
        offsets = encoded.get("offset_mapping")
        if not isinstance(ids, Sequence) or not isinstance(offsets, Sequence):
            raise ValueError("tokenizer must return input_ids and offset_mapping")
        if not ids or len(ids) != len(offsets):
            raise ValueError("tokenizer offset geometry differs")
        return {"input_ids": list(ids), "offset_mapping": list(offsets)}

    def _capture_source(self, prefix: str) -> SourceCapture:
        self._event("source_capture_start")
        source_encoding = self._offset_encoding(self.source_tokenizer, prefix)
        target_encoding = self._offset_encoding(self.target_tokenizer, prefix)
        plan = token_overlap_plan(
            source_encoding["offset_mapping"],
            target_encoding["offset_mapping"],
            text_length=len(prefix),
        )
        ids = torch.tensor(
            [source_encoding["input_ids"]],
            dtype=torch.long,
            device=_model_input_device(self.runtime.source),
        )
        output = self.runtime.source(input_ids=ids, use_cache=True, logits_to_keep=1)
        layers: list[Tensor] = []
        for key, value in pairs(output.past_key_values):
            chunks = [
                _unrotated_content_chunk(
                    self.runtime.source,
                    key,
                    value,
                    start,
                    min(start + self.token_chunk_size, key.shape[-2]),
                ).to(device="cpu", dtype=torch.float32)
                for start in range(0, key.shape[-2], self.token_chunk_size)
            ]
            if not chunks:
                raise ValueError("source cache contained an empty layer")
            layer = torch.cat(chunks, dim=0)
            if self.alignment_mode == "sparse":
                aligned = apply_alignment(layer, plan).to(torch.bfloat16)
            else:
                aligned = _apply_dense_alignment_chunked(
                    layer, plan, target_chunk_size=self.dense_target_chunk_size
                )
            layers.append(aligned.contiguous())
        if len(layers) != int(self.runtime.source.config.num_hidden_layers):
            raise ValueError("source cache layer count differs from source config")
        features = torch.stack(layers).detach()
        self._event("source_capture_end")
        return SourceCapture(
            features=features,
            source_tokens=len(source_encoding["input_ids"]),
            target_tokens=len(target_encoding["input_ids"]),
        )

    def _zero_target_cache(self, tokens: int) -> Any:
        if tokens <= 0:
            raise ValueError("zero target cache requires positive token count")
        layers: list[tuple[Tensor, Tensor]] = []
        width = (
            2
            * int(self.runtime.target.config.num_key_value_heads)
            * int(
                getattr(
                    self.runtime.target.config,
                    "head_dim",
                    self.runtime.target.config.hidden_size
                    // self.runtime.target.config.num_attention_heads,
                )
            )
        )
        for layer in range(int(self.runtime.target.config.num_hidden_layers)):
            keys: list[Tensor] = []
            values: list[Tensor] = []
            for start in range(0, tokens, self.token_chunk_size):
                stop = min(start + self.token_chunk_size, tokens)
                prediction = torch.zeros((stop - start, width), dtype=torch.float32)
                key, value = _mapped_chunk_to_kv(
                    prediction,
                    self.runtime.target,
                    layer=layer,
                    start=start,
                    stop=stop,
                    normalize_keys=False,
                )
                keys.append(key)
                values.append(value)
            layers.append((torch.cat(keys, dim=-2), torch.cat(values, dim=-2)))
        return _dynamic_from_fresh_layers(layers)

    def _target_forward(
        self,
        ids: Tensor,
        cache: Any,
        forward_lengths: list[int],
    ) -> Any:
        forward_lengths.append(int(ids.shape[-1]))
        return self.runtime.target(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )

    @torch.no_grad()
    def evaluate_case(
        self,
        case: Mapping[str, Any],
        arm: str,
        *,
        max_new_tokens: int = 8,
        instrument: bool = False,
        allow_unchanged_counterfactual: bool = False,
    ) -> dict[str, Any]:
        """Evaluate one arm with cold adapter metadata and fresh source capture."""

        _validate_case(case)
        if arm not in ARMS:
            raise ValueError(f"unknown evaluation arm {arm!r}")
        if arm in {"dense", "sparse"} and arm != self.alignment_mode:
            raise ValueError("mapped arm must match the adapter alignment mode")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if not isinstance(allow_unchanged_counterfactual, bool):
            raise ValueError("allow_unchanged_counterfactual must be a boolean")
        eos_ids = _eos_ids(self.runtime.target)
        answers_differ = _normalized(case["answer"]) != _normalized(
            case["wrong_answer"]
        )
        if arm in {"wrong_source", "wrong_native"} and not answers_differ:
            if not allow_unchanged_counterfactual:
                raise ValueError("wrong-prefix controls require a changed answer")

        self._assert_runtime()
        self._sync()
        wall_started = self.clock()
        self._event("first_logit_timer_start")
        receipt = self.reset_cold_metadata(case["id"])
        stage_ms: dict[str, float] = {}

        def stage(name: str, function: Callable[[], Any]) -> Any:
            if not instrument:
                return function()
            self._sync()
            started = self.clock()
            result = function()
            self._sync()
            elapsed = (self.clock() - started) * 1000.0
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("stage clock returned invalid elapsed time")
            stage_ms[name] = elapsed
            return result

        forward_lengths: list[int] = []
        source_tokens = 0
        prefix_cache_tokens = 0
        target_context_prefilled = arm in {"native", "split_native", "wrong_native"}
        source_prefill_performed = False
        cache = None

        prefix_ids_list = self.target_tokenizer.encode(
            case["prefix"], add_special_tokens=False
        )
        wrong_prefix_ids_list = self.target_tokenizer.encode(
            case["wrong_prefix"], add_special_tokens=False
        )
        suffix_ids_list = self.target_tokenizer.encode(
            case["suffix"], add_special_tokens=False
        )
        prefix_tokens = len(prefix_ids_list)
        wrong_prefix_tokens = len(wrong_prefix_ids_list)
        suffix_tokens = len(suffix_ids_list)
        if (
            prefix_tokens <= 0
            or suffix_tokens <= 0
            or wrong_prefix_tokens != prefix_tokens
        ):
            raise ValueError("case prefix/suffix geometry is invalid")
        if prefix_ids_list + suffix_ids_list != self.target_tokenizer.encode(
            case["prefix"] + case["suffix"], add_special_tokens=False
        ) or wrong_prefix_ids_list + suffix_ids_list != self.target_tokenizer.encode(
            case["wrong_prefix"] + case["suffix"], add_special_tokens=False
        ):
            raise ValueError(
                "separate prefix/suffix tokenization differs from concatenation"
            )
        maximum = getattr(self.runtime.target.config, "max_position_embeddings", None)
        if maximum is not None and prefix_tokens + suffix_tokens + max_new_tokens > int(
            maximum
        ):
            raise ValueError(
                "target context plus requested decode exceeds receiver maximum"
            )

        if arm in {"native", "wrong_native"}:
            prefix = case["wrong_prefix"] if arm == "wrong_native" else case["prefix"]
            ids = self._ids(
                self.target_tokenizer, prefix + case["suffix"], self.runtime.target
            )
            result = stage(
                "qwen_prefix_and_suffix",
                lambda: self._target_forward(ids, None, forward_lengths),
            )
        elif arm == "split_native":
            prefix_ids = self._ids(
                self.target_tokenizer, case["prefix"], self.runtime.target
            )
            native = stage(
                "qwen_prefix_prefill",
                lambda: self._target_forward(prefix_ids, None, forward_lengths),
            )
            cache = native.past_key_values
            prefix_cache_tokens = _cache_length(cache)
            ids = self._ids(self.target_tokenizer, case["suffix"], self.runtime.target)
            result = stage(
                "qwen_suffix",
                lambda: self._target_forward(ids, cache, forward_lengths),
            )
        elif arm == "no_context":
            ids = self._ids(self.target_tokenizer, case["empty"], self.runtime.target)
            result = stage(
                "qwen_no_context",
                lambda: self._target_forward(ids, None, forward_lengths),
            )
        else:
            source_prefix = (
                case["wrong_prefix"] if arm == "wrong_source" else case["prefix"]
            )
            capture = stage(
                "fresh_source_prefill", lambda: self._capture_source(source_prefix)
            )
            source_prefill_performed = True
            source_tokens = capture.source_tokens
            if capture.target_tokens != prefix_tokens:
                raise ValueError("source capture target geometry differs from prefix")
            original_source_tokens = len(
                self.source_tokenizer.encode(case["prefix"], add_special_tokens=False)
            )
            if source_tokens != original_source_tokens:
                raise ValueError("counterfactual source token count differs")
            if arm == "target_zero":
                cache = stage(
                    "target_cache_construction",
                    lambda: self._zero_target_cache(prefix_tokens),
                )
            else:
                features = (
                    torch.zeros_like(capture.features)
                    if arm == "source_zero"
                    else capture.features
                )
                cache = stage(
                    "translation_and_target_cache",
                    lambda: build_mapped_cache_chunked(
                        self.runtime.mapper,
                        features,
                        self.runtime.target,
                        token_chunk_size=self.token_chunk_size,
                        normalize_keys=self.normalize_target_keys
                        and arm != "source_zero",
                        use_checkpoint=False,
                    ),
                )
            prefix_cache_tokens = _cache_length(cache)
            if prefix_cache_tokens != prefix_tokens:
                raise AssertionError("mapped cache length differs from target prefix")
            ids = self._ids(self.target_tokenizer, case["suffix"], self.runtime.target)
            result = stage(
                "qwen_suffix",
                lambda: self._target_forward(ids, cache, forward_lengths),
            )

        self._sync()
        first_logit_ms = (self.clock() - wall_started) * 1000.0
        self._event("first_logit_ready")
        if not math.isfinite(first_logit_ms) or first_logit_ms < 0:
            raise ValueError("first-logit clock returned invalid elapsed time")
        first = result.logits[:, -1].float()
        if not bool(torch.isfinite(first).all()):
            raise FloatingPointError("first-token logits are nonfinite")
        first_result_cache_tokens = _cache_length(result.past_key_values)
        if first_result_cache_tokens != prefix_cache_tokens + int(ids.shape[-1]):
            raise AssertionError(
                "first-result cache geometry differs from supplied context"
            )

        generated: list[int] = []
        generated_with_terminal: list[int] = []
        terminal: int | None = None
        decode_started = self.clock()
        for token_index in range(max_new_tokens):
            token = result.logits[:, -1].argmax(-1)
            token_id = int(token)
            generated_with_terminal.append(token_id)
            if token_id in eos_ids:
                terminal = token_id
                break
            generated.append(token_id)
            if token_index + 1 == max_new_tokens:
                break
            result = self._target_forward(
                token[:, None], result.past_key_values, forward_lengths
            )
            if not bool(torch.isfinite(result.logits).all()):
                raise FloatingPointError("decode logits are nonfinite")
        self._sync()
        decode_ms = (self.clock() - decode_started) * 1000.0
        final_cache_tokens = _cache_length(result.past_key_values)
        decode_forwards = len(forward_lengths) - (2 if arm == "split_native" else 1)
        if final_cache_tokens != first_result_cache_tokens + decode_forwards:
            raise AssertionError("final cache geometry differs from decode forwards")
        if maximum is not None and final_cache_tokens > int(maximum):
            raise AssertionError("final cache exceeds receiver maximum")
        self._assert_runtime()

        if arm in TRANSFER_ARMS:
            if forward_lengths[0] != suffix_tokens or any(
                length != 1 for length in forward_lengths[1:]
            ):
                raise AssertionError("mapped receiver forwards have invalid geometry")
        gold_ids = self.target_tokenizer.encode(
            case["answer"], add_special_tokens=False
        )
        if not gold_ids:
            raise ValueError("gold answer tokenized to an empty sequence")
        gold_nll = float(-first.log_softmax(-1)[0, gold_ids[0]])
        answer = self.target_tokenizer.decode(
            generated, skip_special_tokens=True
        ).strip()
        return {
            "schema_version": SCHEMA_VERSION,
            "case": case["id"],
            "arm": arm,
            "alignment_mode": self.alignment_mode if arm in TRANSFER_ARMS else None,
            "answer": answer,
            "correct": terminal is not None
            and _normalized(answer) == _normalized(case["answer"]),
            "counterfactual_correct": terminal is not None
            and _normalized(answer) == _normalized(case["wrong_answer"]),
            "generated_ids": generated,
            "generated_ids_with_terminal": generated_with_terminal,
            "terminal_token_id": terminal,
            "eos_token_ids": list(eos_ids),
            "terminated": terminal is not None,
            "finite_logits": True,
            "gold_first_token_nll": gold_nll,
            "source_tokens": source_tokens,
            "target_prefix_tokens": prefix_tokens,
            "suffix_tokens": suffix_tokens,
            "prefix_cache_tokens": prefix_cache_tokens,
            "target_input_tokens": int(ids.shape[-1]),
            "first_result_cache_tokens": first_result_cache_tokens,
            "final_cache_tokens": final_cache_tokens,
            "target_forward_lengths": forward_lengths,
            "target_context_prefilled": target_context_prefilled,
            "requested_max_new_tokens": max_new_tokens,
            "total_first_logit_ms": first_logit_ms,
            "decode_ms": decode_ms,
            "stage_ms": stage_ms if instrument else None,
            "timing_mode": "instrumented_breakdown"
            if instrument
            else "end_to_end_noninstrumented",
            "cold_metadata": True,
            "cold_metadata_scope": "adapter_case_state",
            "cold_metadata_receipt": receipt,
            "metadata_built_after_timer_start": True,
            "source_prefill_performed": source_prefill_performed,
            "fresh_source_prefill": True if source_prefill_performed else None,
            "receiver_placement": copy.deepcopy(self._placement),
            "receiver_placement_sha256": self._placement_sha256,
        }


__all__ = [
    "ARMS",
    "LongContextEvaluationAdapterV4",
    "SCHEMA_VERSION",
    "SourceCapture",
    "verify_pre_cuda_method",
]
