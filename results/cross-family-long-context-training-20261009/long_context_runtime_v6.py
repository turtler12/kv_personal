"""Placement-only successor to the qualified v3 long-context runtime.

The source model, mapper, YaRN configuration, attention recomputation,
capture/cache operations, objective, BF16 arithmetic, and optimizer-facing
behavior remain v3.  Only the receiver's contiguous layer placement changes.
"""

from __future__ import annotations

import hashlib
import inspect
from typing import Any, Mapping

import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP

import long_context_runtime_v3 as predecessor
from long_context_runtime_v3 import (  # noqa: F401
    ATTENTION_ALIAS,
    QuestionBatch,
    StreamedObjectiveResult,
    build_mapped_cache_chunked,
    capture_cache_content_cpu,
    capture_training_pair_cpu,
    configure_residual_only,
    hardest_color_hinge,
    prefill_content_cpu,
    qwen_yarn_config,
    register_attention_recompute,
    streamed_four_context_update,
)

token_overlap_plan = predecessor.token_overlap_plan


QWEN_LAYER_COUNTS = (10, 12, 12, 12, 12, 11, 11)
QWEN_DEVICES = tuple(range(1, 8))
QWEN_CORE_FORWARD_SHA256 = "03df2d7685cf8446594448cbd33ef676a2b088779d99d9803abe3bed2ec7ad9b"
QWEN_CLASS_SOURCE_SHA256 = "b730c73312e802d9d8b7234a5bf789ee8b1737bd85909f6d910550f51fcedbbf"
EXPECTED_TARGET_RUNTIME = {
    "max_position_embeddings": 65536,
    "rope_scaling": {
        "type": "yarn",
        "factor": 2.0,
        "original_max_position_embeddings": 32768,
    },
}


def _sha_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _require_default_bf16_reduction(stage: str) -> None:
    if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is not True:
        raise ValueError(f"default BF16 reduction policy differs at {stage}")


def contiguous_rebalanced_qwen_device_map(layer_count: int) -> dict[str, int]:
    """Place the fixed 80 Qwen layers contiguously across GPUs 1 through 7."""

    if type(layer_count) is not int or layer_count != sum(QWEN_LAYER_COUNTS):
        raise ValueError("rebalanced placement requires exactly 80 Qwen layers")
    result = {"model.embed_tokens": 1}
    layer = 0
    for device, count in zip(QWEN_DEVICES, QWEN_LAYER_COUNTS, strict=True):
        for _ in range(count):
            result[f"model.layers.{layer}"] = device
            layer += 1
    result["model.norm"] = 7
    result["lm_head"] = 7
    if layer != layer_count:
        raise AssertionError("rebalanced Qwen layer accounting differs")
    return result


def _verify_original_qwen_mlps(target: Any) -> dict[str, Any]:
    if (
        _sha_text(inspect.getsource(Qwen2MLP.forward)) != QWEN_CORE_FORWARD_SHA256
        or _sha_text(inspect.getsource(Qwen2MLP)) != QWEN_CLASS_SOURCE_SHA256
    ):
        raise ValueError("installed Qwen2MLP core source differs")
    layers = getattr(getattr(target, "model", None), "layers", None)
    if not isinstance(layers, torch.nn.ModuleList) or len(layers) != 80:
        raise ValueError("receiver must expose exactly 80 Qwen decoder layers")
    expected_map = contiguous_rebalanced_qwen_device_map(80)
    receipts = []
    for index, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        original = getattr(mlp, "_old_forward", None)
        hook = getattr(mlp, "_hf_hook", None)
        forward = getattr(mlp, "forward", None)
        expected_device = expected_map[f"model.layers.{index}"]
        execution_device = getattr(hook, "execution_device", None)
        if (
            type(mlp) is not Qwen2MLP
            or any(name.startswith("_qwen_mlp_chunk") for name in vars(mlp))
            or hook is None
            or not callable(original)
            or getattr(original, "__func__", None) is not Qwen2MLP.forward
            or not callable(forward)
            or getattr(forward, "__func__", None) is Qwen2MLP.forward
            or str(execution_device) not in {str(expected_device), f"cuda:{expected_device}"}
        ):
            raise ValueError("receiver Qwen2MLP original/hook execution differs")
        receipts.append(
            {
                "layer": index,
                "device": expected_device,
                "hook": type(hook).__name__,
                "original_forward": "Qwen2MLP.forward",
            }
        )
    return {
        "layers": 80,
        "core_forward_sha256": QWEN_CORE_FORWARD_SHA256,
        "class_source_sha256": QWEN_CLASS_SOURCE_SHA256,
        "chunk_wrapper_installed": False,
        "hooked_original_forward_layers": receipts,
    }


class LongContextRuntime(predecessor.LongContextRuntime):
    """The v3 runtime with only a rebalanced receiver placement."""

    def __init__(self, source: Any, target: Any, mapper: Any) -> None:
        _require_default_bf16_reduction("runtime-construction")
        super().__init__(source, target, mapper)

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
        """Load the unchanged public models with the rebalanced Qwen map."""

        _require_default_bf16_reduction("loader-entry")
        if target_gradient_checkpointing:
            raise ValueError(
                "receiver gradient checkpointing is not verified cache-compatible"
            )
        from transformers import AutoConfig, AutoModelForCausalLM

        registration = register_attention_recompute()
        if not registration["registered"]:
            raise RuntimeError("attention recompute registration failed")
        target_base = AutoConfig.from_pretrained(
            target_path, trust_remote_code=False, local_files_only=local_files_only
        )
        if int(target_base.num_hidden_layers) != 80:
            raise ValueError("the fixed eight-A100 placement requires 80 Qwen layers")
        target_config = qwen_yarn_config(target_base)
        device_map = contiguous_rebalanced_qwen_device_map(80)
        _require_default_bf16_reduction("before-model-load")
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
        _require_default_bf16_reduction("after-model-load")
        source_width = (
            2
            * int(source.config.num_key_value_heads)
            * predecessor._head_dim(source.config)
        )
        target_width = (
            2
            * int(target.config.num_key_value_heads)
            * predecessor._head_dim(target.config)
        )
        mapper = predecessor.CacheTranslator(
            int(source.config.num_hidden_layers),
            source_width,
            int(target.config.num_hidden_layers),
            target_width,
            rank,
        ).to("cuda:0")
        runtime = cls(source, target, mapper)
        _require_default_bf16_reduction("loader-return")
        return runtime


def _verify_attention_provenance(initial: Mapping[str, Any], current: Mapping[str, Any]) -> None:
    """Bind immutable method identity; execution counters legitimately advance."""
    initial_identity = {key: value for key, value in initial.items() if key != "counters"}
    current_identity = {key: value for key, value in current.items() if key != "counters"}
    if (
        current.get("registered") is not True
        or current.get("mask_is_sdpa_mask") is not True
        or initial_identity != current_identity
    ):
        raise ValueError("target attention recompute provenance differs")


def verify_rebalanced_runtime(
    runtime: LongContextRuntime, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Verify v3 model semantics and the sole prospective placement change."""

    _require_default_bf16_reduction("runtime-verification")
    expected_map = contiguous_rebalanced_qwen_device_map(80)
    target = runtime.target
    source = runtime.source
    source_parameter_devices = {str(parameter.device) for parameter in source.parameters()}
    rope = target.config.rope_scaling
    actual_runtime = {
        "max_position_embeddings": int(target.config.max_position_embeddings),
        "rope_scaling": {
            "type": rope.get("type", rope.get("rope_type")),
            "factor": float(rope["factor"]),
            "original_max_position_embeddings": int(
                rope["original_max_position_embeddings"]
            ),
        },
    }
    if (
        runtime.target_device_map != expected_map
        or config.get("target_runtime_config") != EXPECTED_TARGET_RUNTIME
        or actual_runtime != EXPECTED_TARGET_RUNTIME
        or getattr(source, "hf_device_map", None) != {"": 0}
        or source_parameter_devices != {"cuda:0"}
        or int(source.config.num_hidden_layers) != 32
        or int(target.config.num_hidden_layers) != 80
        or target.generation_config.eos_token_id != [151645, 151643]
        or getattr(source.config, "_attn_implementation", None) != "sdpa"
        or getattr(target.config, "_attn_implementation", None) != ATTENTION_ALIAS
        or runtime.mapper.weight.device != torch.device("cuda:0")
        or runtime.mapper.down.shape[-1] != 64
    ):
        raise ValueError("rebalanced runtime model/configuration binding differs")
    for model in (source, target):
        if any(
            parameter.dtype != torch.bfloat16
            or parameter.requires_grad
            or parameter.grad is not None
            or parameter.device.type != "cuda"
            for parameter in model.parameters()
        ):
            raise ValueError("runtime models must remain frozen CUDA BF16")
    modules = dict(target.named_modules())
    for name, device in expected_map.items():
        module = modules[name]
        if {str(parameter.device) for parameter in module.parameters()} != {
            f"cuda:{device}"
        }:
            raise ValueError("receiver parameter placement differs")
    registration = predecessor.attention_recompute_registration()
    _verify_attention_provenance(runtime.attention_recompute_provenance, registration)
    return {
        "source_device_map": source.hf_device_map,
        "source_parameter_devices": sorted(source_parameter_devices),
        "expected_target_device_map": expected_map,
        "actual_target_device_map": runtime.target_device_map,
        "prepared_target_runtime_config": config["target_runtime_config"],
        "actual_target_runtime_config": actual_runtime,
        "qwen_mlp": _verify_original_qwen_mlps(target),
        "bf16_reduced_precision_reduction": True,
        "placement_change_only": True,
    }


__all__ = [
    "ATTENTION_ALIAS",
    "LongContextRuntime",
    "QuestionBatch",
    "StreamedObjectiveResult",
    "build_mapped_cache_chunked",
    "capture_cache_content_cpu",
    "capture_training_pair_cpu",
    "contiguous_rebalanced_qwen_device_map",
    "hardest_color_hinge",
    "prefill_content_cpu",
    "qwen_yarn_config",
    "register_attention_recompute",
    "streamed_four_context_update",
    "token_overlap_plan",
    "verify_rebalanced_runtime",
]
