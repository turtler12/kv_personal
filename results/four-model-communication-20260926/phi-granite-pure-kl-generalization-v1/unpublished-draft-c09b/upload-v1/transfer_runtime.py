"""FP16 source runtime and exact natural-continuation cache helpers."""

from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

import mesh_architectures  # pyright: ignore[reportMissingImports]
import mesh_rendering  # pyright: ignore[reportMissingImports]
import roster_runtime  # pyright: ignore[reportMissingImports]


class TransferRuntimeError(RuntimeError):
    """The source runtime or continuation-forward contract changed."""


class SourceRuntime(roster_runtime.NativeRuntime):
    """NativeRuntime-compatible source that preserves the FP16 checkpoint domain."""

    def __init__(
        self,
        torch: Any,
        transformers: Any,
        rendering: Any,
        manifest: Mapping[str, Any],
        alias: str,
        device: str,
    ) -> None:
        self.torch = torch
        self.rendering = rendering
        self.spec = manifest["models"][alias]
        roster_runtime._verify_model_spec(self.spec)
        self.alias = alias
        self.identity = self.spec["identity"]
        self.model_artifacts_sha256 = self.spec["artifact_manifest"]["manifest_sha256"]
        self.device = torch.device("cpu")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.spec["path"], use_fast=True, trust_remote_code=False, local_files_only=True
        )
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            self.spec["path"], dtype=torch.float16, attn_implementation="eager",
            trust_remote_code=False, use_safetensors=True, local_files_only=True,
        )
        if self.model.config.model_type != self.spec["model_type"]:
            raise TransferRuntimeError("loaded source architecture differs from manifest")
        # Deliberately omit a dtype argument: parameters loaded in FP16 remain FP16,
        # while architecture-owned FP32 rotary buffers retain their native dtype.
        buffers_before = {
            name: (tuple(value.shape), value.dtype)
            for name, value in self.model.named_buffers()
            if value.is_floating_point()
        }
        self.model.to(device=torch.device(device)).eval().requires_grad_(False)
        buffers_after = {
            name: (tuple(value.shape), value.dtype)
            for name, value in self.model.named_buffers()
            if value.is_floating_point()
        }
        if buffers_after != buffers_before:
            raise TransferRuntimeError("source floating-buffer dtype inventory changed on device move")
        self.device = torch.device(device)
        parameters = [value for value in self.model.parameters() if value.is_floating_point()]
        if (
            not parameters
            or any(value.dtype != torch.float16 or value.device != self.device for value in parameters)
        ):
            raise TransferRuntimeError("source parameters are not frozen FP16 on the active device")
        self.geometry = mesh_architectures.geometry(self.model)
        self.maximum_prefix = 1024
        self.maximum_total = 1200
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = {int(eos)} if isinstance(eos, int) else {int(value) for value in (eos or [])}
        if not self.eos_ids:
            raise TransferRuntimeError("source model has no accepted EOS token")
        self.primary_eos_id = int(eos) if isinstance(eos, int) else int(eos[0])
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 0
        self._forward_purpose: str | None = None
        self.last_answer_evidence: dict[str, Any] | None = None

        def hook(_module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            ids = kwargs.get("input_ids")
            if ids is None:
                raise TransferRuntimeError("source forward requires explicit input IDs")
            cache = kwargs.get("past_key_values")
            cache_length = int(cache.get_seq_length()) if cache is not None else 0
            row = {
                "model_id": alias,
                "process_id": os.getpid(),
                "model_artifacts_sha256": self.model_artifacts_sha256,
                "input_tokens": int(ids.shape[-1]),
                "input_ids_sha256": roster_runtime.canonical_sha256(
                    ids.detach().cpu().tolist()
                ),
                "cache_present": cache is not None,
                "cache_seq_length": cache_length,
                "prefix_tokens_forwarded": self._native_prefix_length,
                "used_native_prefix": bool(self._native_prefix_length),
                "generated_native_prefix": bool(self._native_prefix_length),
            }
            if self._forward_purpose is not None:
                row["purpose"] = self._forward_purpose
            self.trace.append(row)

        self.model.register_forward_pre_hook(hook, with_kwargs=True)

    def render(self, case: Mapping[str, Any], counterfactual: bool = False) -> dict[str, Any]:
        if counterfactual:
            raise TransferRuntimeError("natural transfer source has no counterfactual variant")
        rendered = mesh_rendering.render_natural(self.tokenizer, case, scored_tokens=64)
        if (
            len(rendered["target_ids"]) != 64
            or len(rendered["continuation_ids"]) != 65
            or len(rendered["prefix_ids"]) > self.maximum_prefix
            or len(rendered["prefix_ids"]) + len(rendered["continuation_ids"]) > self.maximum_total
        ):
            raise TransferRuntimeError("natural source rendering exceeds frozen geometry")
        return rendered


def _ids(runtime: Any, values: Sequence[int]) -> Any:
    return runtime.torch.tensor(
        [[int(value) for value in values]], dtype=runtime.torch.long, device=runtime.device
    )


def _validate_rendered(rendered: Mapping[str, Any]) -> tuple[list[int], list[int], list[int]]:
    try:
        prefix = [int(value) for value in rendered["prefix_ids"]]
        continuation = [int(value) for value in rendered["continuation_ids"]]
        targets = [int(value) for value in rendered["target_ids"]]
    except (KeyError, TypeError, ValueError) as error:
        raise TransferRuntimeError("natural rendered token inventory changed") from error
    if (
        not prefix
        or len(continuation) != 65
        or len(targets) != 64
        or continuation[1:] != targets
        or rendered.get("decoder_seed_id") != continuation[0]
    ):
        raise TransferRuntimeError("natural continuation geometry changed")
    return prefix, continuation, targets


def _trace(runtime: Any, *, purpose: str, tokens: int, cache: bool, cache_length: int,
           prefix_tokens: int) -> None:
    if len(runtime.trace) != 1:
        raise TransferRuntimeError("source forward trace count changed")
    row = runtime.trace[0]
    if (
        row.get("purpose") != purpose
        or row.get("input_tokens") != tokens
        or row.get("cache_present") is not cache
        or row.get("cache_seq_length") != cache_length
        or row.get("prefix_tokens_forwarded") != prefix_tokens
        or row.get("used_native_prefix") is not bool(prefix_tokens)
        or row.get("generated_native_prefix") is not bool(prefix_tokens)
    ):
        raise TransferRuntimeError("source forward trace changed")


def prefix_cache(runtime: Any, rendered: Mapping[str, Any], purpose: str) -> Any:
    """Run exactly one native prefix forward and return its frozen cache."""

    prefix, _, _ = _validate_rendered(rendered)
    if not isinstance(purpose, str) or not purpose:
        raise TransferRuntimeError("prefix purpose must be nonempty")
    runtime.trace.clear()
    runtime._native_prefix_length = len(prefix)
    runtime._forward_purpose = purpose
    try:
        with runtime.torch.no_grad():
            output = runtime.model(input_ids=_ids(runtime, prefix), use_cache=True, logits_to_keep=1)
    finally:
        runtime._native_prefix_length = 0
        runtime._forward_purpose = None
    cache = getattr(output, "past_key_values", None)
    if cache is None or int(cache.get_seq_length()) != len(prefix):
        raise TransferRuntimeError("prefix cache length changed")
    _trace(runtime, purpose=purpose, tokens=len(prefix), cache=False, cache_length=0,
           prefix_tokens=len(prefix))
    return cache


def continuation_logits(
    runtime: Any,
    rendered: Mapping[str, Any],
    cache: Any | None = None,
    purpose: str = "continuation",
) -> Any:
    """Return FP32 logits for exactly64 natural targets, native or cache-prefilled."""

    prefix, continuation, _ = _validate_rendered(rendered)
    if not isinstance(purpose, str) or not purpose:
        raise TransferRuntimeError("continuation purpose must be nonempty")
    cached = cache is not None
    expected_cache = len(prefix) if cached else 0
    if cached and int(cache.get_seq_length()) != expected_cache:
        raise TransferRuntimeError("provided cache length differs from natural prefix")
    values = continuation[:-1] if cached else [*prefix, *continuation[:-1]]
    runtime.trace.clear()
    runtime._native_prefix_length = 0 if cached else len(prefix)
    runtime._forward_purpose = purpose
    try:
        with runtime.torch.no_grad():
            output = runtime.model(
                input_ids=_ids(runtime, values), past_key_values=cache,
                use_cache=False, logits_to_keep=64,
            )
    finally:
        runtime._native_prefix_length = 0
        runtime._forward_purpose = None
    logits = output.logits[:, -64:].detach().float()
    if logits.ndim != 3 or tuple(logits.shape[:2]) != (1, 64) or not bool(runtime.torch.isfinite(logits).all()):
        raise TransferRuntimeError("continuation logits geometry or finiteness changed")
    _trace(runtime, purpose=purpose, tokens=len(values), cache=cached,
           cache_length=expected_cache, prefix_tokens=0 if cached else len(prefix))
    return logits


def capture_source(runtime: Any, rendered: Mapping[str, Any]) -> Any:
    """Capture detached, de-RoPE source content from one exact native prefix."""

    with runtime.torch.no_grad():
        cache = prefix_cache(runtime, rendered, "source-prefix-capture")
        content = mesh_architectures.cache_to_content(cache, runtime.model).detach()
    expected = (
        int(runtime.geometry.layers), len(rendered["prefix_ids"]),
        2 * int(runtime.geometry.kv_heads) * int(runtime.geometry.head_dim),
    )
    if (
        tuple(content.shape) != expected
        or content.dtype != runtime.torch.float32
        or content.requires_grad
        or not bool(runtime.torch.isfinite(content).all())
    ):
        raise TransferRuntimeError("captured source content geometry changed")
    return content


__all__ = [
    "SourceRuntime", "TransferRuntimeError", "capture_source", "continuation_logits",
    "prefix_cache",
]
