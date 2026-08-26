# pyright: reportMissingImports=false
"""Qwen3 prompt benchmark for native, mapped, and residual KV transfer.

Compares matched prompts across:
  * 8B native on the target GPU
  * 32B-to-8B mapped KV transfer with 32B prefill on source GPU and 8B decode on target GPU
  * optional 32B-to-8B ridge+residual KV transfer using a trained residual checkpoint
  * 32B native on the source GPU

The CLI is intentionally GPU-runner friendly but testable without CUDA by keeping
measurement, prompt loading, and summary logic pure where practical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .artifacts import sha256_file, write_json_atomic
from .cache_adapter import create_dynamic_cache
from .config import load_config
from .mapper import load_mapper_artifact, map_source_cache_to_target_cache, normalise_cache_layers
from .modeling import PinnedCheckpoint, QwenRotaryAdapter, load_pinned_checkpoint
from .residual_rollout import (
    _apply_residual_to_base,
    _cache_to_device,
    _source_cache_rope_for_device,
    load_residual_for_inference,
    mapper_provenance,
)


@dataclass(frozen=True, slots=True)
class PhaseMeasurement:
    name: str
    wall_ms: float
    source_gpu_ms: float | None = None
    target_gpu_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_ms": self.wall_ms,
            "source_gpu_ms": self.source_gpu_ms,
            "target_gpu_ms": self.target_gpu_ms,
        }


@dataclass(frozen=True, slots=True)
class ArmResult:
    arm: str
    prompt_index: int
    repetition: int
    prompt_text_sha256: str
    prompt_token_sha256: str
    prompt_tokens: int
    generated_tokens: int
    output_text: str
    output_text_sha256: str
    exact_output_match_8b_native: bool | None
    exact_output_match_32b_native: bool | None
    ttft_ms: float
    decode_tokens_per_sec: float
    total_latency_ms: float
    phases: dict[str, PhaseMeasurement]
    peak_vram_bytes: dict[str, int | None]
    transferred_cache_bytes: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "prompt_index": self.prompt_index,
            "repetition": self.repetition,
            "prompt_text_sha256": self.prompt_text_sha256,
            "prompt_token_sha256": self.prompt_token_sha256,
            "prompt_tokens": self.prompt_tokens,
            "generated_tokens": self.generated_tokens,
            "output_text": self.output_text,
            "output_text_sha256": self.output_text_sha256,
            "quality_evidence": {
                "exact_output_match_8b_native": self.exact_output_match_8b_native,
                "exact_output_match_32b_native": self.exact_output_match_32b_native,
            },
            "ttft_ms": self.ttft_ms,
            "decode_tokens_per_sec": self.decode_tokens_per_sec,
            "total_latency_ms": self.total_latency_ms,
            "phases": {name: phase.to_dict() for name, phase in self.phases.items()},
            "peak_vram_bytes": self.peak_vram_bytes,
            "transferred_cache_bytes": self.transferred_cache_bytes,
        }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_tokens(token_ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest()


def _load_prompts(args: argparse.Namespace) -> list[str]:
    prompts: list[str] = []
    if args.prompt:
        prompts.extend(args.prompt)
    if args.prompts_file:
        prompts.extend(line.rstrip("\n") for line in args.prompts_file.read_text().splitlines() if line.strip())
    if not prompts:
        raise ValueError("provide at least one --prompt or --prompts-file line")
    return [(args.prefix or "") + prompt for prompt in prompts]


def _cache_nbytes(cache: Any) -> int:
    total = 0
    for layer in normalise_cache_layers(cache):
        total += int(layer.keys.numel() * layer.keys.element_size())
        total += int(layer.values.numel() * layer.values.element_size())
    return total


def _cuda_peak_bytes(torch: Any, devices: list[str]) -> dict[str, int | None]:
    out: dict[str, int | None] = {}
    for device in devices:
        if str(device).startswith("cuda") and torch.cuda.is_available():
            out[device] = int(torch.cuda.max_memory_allocated(device))
        else:
            out[device] = None
    return out


def _reset_cuda_peaks(torch: Any, devices: list[str]) -> None:
    for device in devices:
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)


def _sync(torch: Any, devices: list[str]) -> None:
    for device in devices:
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize(device)


def _measure(fn: Callable[[], Any], *, torch: Any, devices: list[str], name: str) -> tuple[Any, PhaseMeasurement]:
    _sync(torch, devices)
    events: list[Any] = []
    for device in devices:
        if str(device).startswith("cuda") and torch.cuda.is_available():
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(device))
            events.append((device, start, end))
    start_wall = time.perf_counter()
    value = fn()
    for device, _start, end in events:
        end.record(torch.cuda.current_stream(device))
    _sync(torch, devices)
    wall_ms = (time.perf_counter() - start_wall) * 1000.0
    gpu_by_device = {device: float(start.elapsed_time(end)) for device, start, end in events}
    return value, PhaseMeasurement(
        name=name,
        wall_ms=wall_ms,
        source_gpu_ms=gpu_by_device.get(devices[0]) if devices else None,
        target_gpu_ms=gpu_by_device.get(devices[-1]) if devices else None,
    )


def _model_pin(pin: Any) -> PinnedCheckpoint:
    return PinnedCheckpoint(model_id=pin.model_id, revision=pin.revision)


def _tokenize(tokenizer: Any, prompt: str, *, torch: Any, device: str) -> Any:
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
    return encoded.input_ids.to(device)


def _decode_step(model: Any, input_ids: Any, past_key_values: Any | None = None) -> Any:
    return model(input_ids=input_ids, past_key_values=past_key_values, use_cache=True)


def _prefill_step(model: Any, input_ids: Any) -> Any:
    """Build a prefix cache without materializing vocabulary logits at every token."""

    return model(input_ids=input_ids, use_cache=True, logits_to_keep=1)


def _token_ids_list(input_ids: Any) -> list[int]:
    return [int(token) for token in input_ids[0].detach().cpu().tolist()]


def _enforce_token_id_parity(source_ids: Any, target_ids: Any) -> None:
    source_tokens = _token_ids_list(source_ids)
    target_tokens = _token_ids_list(target_ids)
    if source_tokens != target_tokens:
        mismatch_index = next(
            (
                index
                for index, (source, target) in enumerate(zip(source_tokens, target_tokens, strict=False))
                if source != target
            ),
            min(len(source_tokens), len(target_tokens)),
        )
        raise ValueError(
            "source and target tokenizer token IDs differ before KV transfer "
            f"at index {mismatch_index}: source_len={len(source_tokens)} target_len={len(target_tokens)}"
        )


def _config_int(model: Any, name: str) -> int | None:
    value = getattr(getattr(model, "config", None), name, None)
    return None if value is None else int(value)


def _target_geometry(target_model: Any, mapper: Any) -> dict[str, int]:
    layer_maps = tuple(getattr(mapper, "layer_maps"))
    if not layer_maps:
        raise ValueError("mapper must contain at least one target layer map")
    mapper_heads = {int(layer.kv_heads) for layer in layer_maps}
    if len(mapper_heads) != 1:
        raise ValueError("mapper target KV head counts differ across layers")
    config_layers = _config_int(target_model, "num_hidden_layers")
    config_heads = _config_int(target_model, "num_key_value_heads")
    config_head_dim = _config_int(target_model, "head_dim")
    hidden_size = _config_int(target_model, "hidden_size")
    attention_heads = _config_int(target_model, "num_attention_heads")
    if config_head_dim is None and hidden_size is not None and attention_heads:
        config_head_dim = hidden_size // attention_heads
    layers = config_layers if config_layers is not None else len(layer_maps)
    heads = config_heads if config_heads is not None else next(iter(mapper_heads))
    mapper_head_dim = int(getattr(mapper, "head_dim"))
    head_dim = config_head_dim if config_head_dim is not None else mapper_head_dim
    if layers != len(layer_maps):
        raise ValueError(
            f"mapper layer count {len(layer_maps)} does not match target config layers {layers}"
        )
    if heads != next(iter(mapper_heads)):
        raise ValueError(
            f"mapper KV heads {next(iter(mapper_heads))} do not match target config KV heads {heads}"
        )
    if mapper_head_dim != head_dim:
        raise ValueError(
            f"mapper head_dim {mapper_head_dim} does not match target config head_dim {head_dim}"
        )
    return {"layers": layers, "heads": heads, "head_dim": head_dim}


def _expected_residual_input_dim(feature_mode: str, head_dim: int) -> int:
    if feature_mode == "source_base":
        return 2 * head_dim
    return head_dim


def _validate_residual_checkpoint_metadata(
    metadata: dict[str, Any],
    *,
    target_model: Any,
    mapper: Any,
) -> None:
    """Fail fast when a residual checkpoint cannot safely decorate ridge caches."""

    architecture = metadata.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError("residual checkpoint is missing architecture metadata")
    required = {"kind", "layers", "heads", "head_dim", "rank"}
    if not required.issubset(architecture):
        raise ValueError("residual checkpoint architecture metadata is incomplete")
    if architecture["kind"] not in {"linear", "quadratic", "mlp"}:
        raise ValueError("residual checkpoint architecture kind is unsupported")
    rank = int(architecture["rank"])
    if rank <= 0:
        raise ValueError("residual checkpoint rank must be positive")
    if metadata.get("base_mode") != "ridge":
        raise ValueError("residual checkpoint must use base_mode='ridge' for this benchmark")
    feature_mode = metadata.get("feature_mode", "base")
    deployable_features = {"base", "source", "source_minus_base", "source_base"}
    if feature_mode not in deployable_features:
        raise ValueError(f"residual checkpoint feature_mode {feature_mode!r} is not deployable")
    expected = _target_geometry(target_model, mapper)
    for field in ("layers", "heads", "head_dim"):
        if int(architecture[field]) != expected[field]:
            raise ValueError(
                f"residual checkpoint architecture {field}={architecture[field]} "
                f"does not match target {field}={expected[field]}"
            )
    input_dim = int(architecture.get("input_dim", architecture["head_dim"]))
    expected_input_dim = _expected_residual_input_dim(feature_mode, expected["head_dim"])
    if input_dim != expected_input_dim:
        raise ValueError(
            f"residual checkpoint input_dim={input_dim} does not match "
            f"feature_mode={feature_mode!r} expected input_dim={expected_input_dim}"
        )


def _greedy_from_cache(
    model: Any,
    tokenizer: Any,
    input_ids: Any,
    *,
    max_new_tokens: int,
    past_key_values: Any | None = None,
    torch: Any,
    stop_at_eos: bool = False,
) -> tuple[list[int], str, Any, PhaseMeasurement, PhaseMeasurement]:
    generated: list[int] = []
    next_input = input_ids[:, -1:]
    first_out, first_phase = _measure(lambda: _decode_step(model, next_input, past_key_values), torch=torch, devices=[str(next_input.device)], name="first_decode")
    next_token = int(first_out.logits[:, -1, :].argmax(dim=-1).item())
    generated.append(next_token)
    past = first_out.past_key_values
    decode_start = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        step_input = torch.tensor([[generated[-1]]], device=next_input.device, dtype=torch.long)
        out = _decode_step(model, step_input, past)
        next_token = int(out.logits[:, -1, :].argmax(dim=-1).item())
        generated.append(next_token)
        past = out.past_key_values
        if stop_at_eos and tokenizer.eos_token_id is not None and next_token == int(tokenizer.eos_token_id):
            break
    _sync(torch, [str(next_input.device)])
    decode_phase = PhaseMeasurement("remaining_decode", (time.perf_counter() - decode_start) * 1000.0)
    return generated, tokenizer.decode(generated, skip_special_tokens=True), past, first_phase, decode_phase


def _native_arm(
    bundle: Any,
    tokenizer: Any,
    input_ids: Any,
    *,
    arm: str,
    prompt_index: int,
    repetition: int,
    max_new_tokens: int,
    torch: Any,
    device: str,
    stop_at_eos: bool,
    baseline_8b: str | None,
    baseline_32b: str | None,
) -> ArmResult:
    _reset_cuda_peaks(torch, [device])
    prefill_input = input_ids[:, :-1] if input_ids.shape[-1] > 1 else input_ids
    prefill_out, prefill_phase = _measure(lambda: _prefill_step(bundle.model, prefill_input), torch=torch, devices=[device], name="native_prefill")
    generated, text, _past, first_phase, decode_phase = _greedy_from_cache(bundle.model, tokenizer, input_ids, max_new_tokens=max_new_tokens, past_key_values=prefill_out.past_key_values, torch=torch, stop_at_eos=stop_at_eos)
    total_ms = prefill_phase.wall_ms + first_phase.wall_ms + decode_phase.wall_ms
    return ArmResult(arm, prompt_index, repetition, _sha256_text(tokenizer.decode(input_ids[0].tolist())), _sha256_tokens(input_ids[0].tolist()), int(input_ids.shape[-1]), len(generated), text, _sha256_text(text), None if baseline_8b is None else text == baseline_8b, None if baseline_32b is None else text == baseline_32b, prefill_phase.wall_ms + first_phase.wall_ms, (max(0, len(generated) - 1) / (decode_phase.wall_ms / 1000.0)) if decode_phase.wall_ms > 0 else math.inf, total_ms, {"prefill": prefill_phase, "first_decode": first_phase, "remaining_decode": decode_phase}, _cuda_peak_bytes(torch, [device]), None)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    cfg = load_config(args.config)
    source_device = args.source_device
    target_device = args.target_device
    dtype = args.dtype
    source = load_pinned_checkpoint(_model_pin(cfg.source), torch_dtype=dtype, device_map={"": source_device}, local_files_only=True)
    target = load_pinned_checkpoint(_model_pin(cfg.target), torch_dtype=dtype, device_map={"": target_device}, local_files_only=True)
    source.model.eval().requires_grad_(False)
    target.model.eval().requires_grad_(False)
    mapper = load_mapper_artifact(args.mapper, device=target_device, dtype=getattr(torch, "bfloat16" if dtype in {"bf16", "bfloat16"} else "float32"))
    mapper_metadata = mapper_provenance(args.mapper)
    residual = None
    residual_metadata: dict[str, Any] | None = None
    if args.residual_checkpoint is not None:
        residual, residual_metadata = load_residual_for_inference(
            args.residual_checkpoint,
            torch=torch,
            device=target_device,
            dtype=torch.float32,
            base_mode="ridge",
            mapper_digest=mapper_metadata["mapper_digest"],
            residual_scale=args.residual_scale,
        )
        _validate_residual_checkpoint_metadata(
            residual_metadata,
            target_model=target.model,
            mapper=mapper,
        )
    source_rope = QwenRotaryAdapter(source.model)
    target_rope = QwenRotaryAdapter(target.model)
    mapping_source_rope = _source_cache_rope_for_device(
        source_model=source.model,
        target_model=target.model,
        source_rope=source_rope,
        target_rope=target_rope,
        source_device=source_device,
        target_device=target_device,
    )
    prompts = _load_prompts(args)
    rows: list[dict[str, Any]] = []
    for prompt_index, prompt in enumerate(prompts):
        source_ids = _tokenize(source.tokenizer, prompt, torch=torch, device=source_device)
        target_ids = _tokenize(target.tokenizer, prompt, torch=torch, device=target_device)
        _enforce_token_id_parity(source_ids, target_ids)
        for repetition in range(-args.warmups, args.repetitions):
            native8 = _native_arm(target, target.tokenizer, target_ids, arm="8b_native", prompt_index=prompt_index, repetition=repetition, max_new_tokens=args.max_new_tokens, torch=torch, device=target_device, stop_at_eos=args.stop_at_eos, baseline_8b=None, baseline_32b=None)
            native32 = _native_arm(source, source.tokenizer, source_ids, arm="32b_native", prompt_index=prompt_index, repetition=repetition, max_new_tokens=args.max_new_tokens, torch=torch, device=source_device, stop_at_eos=args.stop_at_eos, baseline_8b=native8.output_text, baseline_32b=None)
            _reset_cuda_peaks(torch, [source_device, target_device])
            prefill_input = source_ids[:, :-1] if source_ids.shape[-1] > 1 else source_ids
            source_prefill, source_prefill_phase = _measure(lambda: _prefill_step(source.model, prefill_input), torch=torch, devices=[source_device], name="source_prefill")
            positions = torch.arange(prefill_input.shape[-1], device=target_device)
            source_cache_on_target = _cache_to_device(source_prefill.past_key_values, target_device)
            mapped_cache, map_phase = _measure(lambda: map_source_cache_to_target_cache(source_cache_on_target, mapper, positions=positions, source_rope=mapping_source_rope, target_rope=target_rope), torch=torch, devices=[source_device, target_device], name="cache_transfer_and_map")
            mapped_runtime_cache = create_dynamic_cache(
                tuple((layer.keys, layer.values) for layer in mapped_cache)
            )
            generated, mapped_text, _past, first_phase, decode_phase = _greedy_from_cache(target.model, target.tokenizer, target_ids, max_new_tokens=args.max_new_tokens, past_key_values=mapped_runtime_cache, torch=torch, stop_at_eos=args.stop_at_eos)
            mapped_total = source_prefill_phase.wall_ms + map_phase.wall_ms + first_phase.wall_ms + decode_phase.wall_ms
            mapped = ArmResult("32b_to_8b_mapped", prompt_index, repetition, _sha256_text(prompt), _sha256_tokens(target_ids[0].tolist()), int(target_ids.shape[-1]), len(generated), mapped_text, _sha256_text(mapped_text), mapped_text == native8.output_text, mapped_text == native32.output_text, source_prefill_phase.wall_ms + map_phase.wall_ms + first_phase.wall_ms, (max(0, len(generated) - 1) / (decode_phase.wall_ms / 1000.0)) if decode_phase.wall_ms > 0 else math.inf, mapped_total, {"source_prefill": source_prefill_phase, "cache_transfer_and_map": map_phase, "first_decode": first_phase, "remaining_decode": decode_phase}, _cuda_peak_bytes(torch, [source_device, target_device]), _cache_nbytes(source_prefill.past_key_values))
            residual_result = None
            if residual is not None and residual_metadata is not None:
                residual_cache, residual_phase = _measure(
                    lambda: _apply_residual_to_base(
                        mapped_cache,
                        residual,
                        positions=positions,
                        base_mode="ridge",
                        source_rope=mapping_source_rope,
                        target_rope=target_rope,
                        source_cache=source_cache_on_target,
                        target_cache=None,
                        feature_mode=residual_metadata["feature_mode"],
                    ),
                    torch=torch,
                    devices=[source_device, target_device],
                    name="residual_application",
                )
                residual_runtime_cache = create_dynamic_cache(
                    tuple((layer.keys, layer.values) for layer in residual_cache)
                )
                residual_generated, residual_text, _past, residual_first_phase, residual_decode_phase = _greedy_from_cache(target.model, target.tokenizer, target_ids, max_new_tokens=args.max_new_tokens, past_key_values=residual_runtime_cache, torch=torch, stop_at_eos=args.stop_at_eos)
                residual_total = source_prefill_phase.wall_ms + map_phase.wall_ms + residual_phase.wall_ms + residual_first_phase.wall_ms + residual_decode_phase.wall_ms
                residual_result = ArmResult("32b_to_8b_ridge_residual", prompt_index, repetition, _sha256_text(prompt), _sha256_tokens(target_ids[0].tolist()), int(target_ids.shape[-1]), len(residual_generated), residual_text, _sha256_text(residual_text), residual_text == native8.output_text, residual_text == native32.output_text, source_prefill_phase.wall_ms + map_phase.wall_ms + residual_phase.wall_ms + residual_first_phase.wall_ms, (max(0, len(residual_generated) - 1) / (residual_decode_phase.wall_ms / 1000.0)) if residual_decode_phase.wall_ms > 0 else math.inf, residual_total, {"source_prefill": source_prefill_phase, "cache_transfer_and_map": map_phase, "residual_application": residual_phase, "first_decode": residual_first_phase, "remaining_decode": residual_decode_phase}, _cuda_peak_bytes(torch, [source_device, target_device]), _cache_nbytes(source_prefill.past_key_values))
            if repetition >= 0:
                batch = [native8.to_dict(), mapped.to_dict()]
                if residual_result is not None:
                    batch.append(residual_result.to_dict())
                batch.append(native32.to_dict())
                rows.extend(batch)
            write_json_atomic(args.output, {"schema_version": "qwen3-three-arm-cli-benchmark/v1", "status": "running", "results": rows})
    payload = {
        "schema_version": "qwen3-three-arm-cli-benchmark/v1",
        "status": "complete",
        "config": str(args.config),
        "mapper": mapper_metadata,
        "mapper_size_bytes": args.mapper.stat().st_size,
        "residual_checkpoint": None if args.residual_checkpoint is None else {
            "path": str(args.residual_checkpoint),
            "sha256": sha256_file(args.residual_checkpoint),
            "metadata": residual_metadata,
        },
        "source_device": source_device,
        "target_device": target_device,
        "dtype": dtype,
        "decoding": {"strategy": "greedy", "temperature": 0.0, "max_new_tokens": args.max_new_tokens, "fixed_length": not args.stop_at_eos, "stop_at_eos": args.stop_at_eos},
        "prompt_count": len(prompts),
        "repetitions": args.repetitions,
        "warmups": args.warmups,
        "provenance": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": getattr(torch, "__version__", None),
            "source_checkpoint": {"model_id": cfg.source.model_id, "revision": cfg.source.revision},
            "target_checkpoint": {"model_id": cfg.target.model_id, "revision": cfg.target.revision},
            "config_sha256": sha256_file(args.config),
            "mapper_sha256": sha256_file(args.mapper),
        },
        "cost_accounting_fields": ["total_latency_ms", "phases.*.source_gpu_ms", "phases.*.target_gpu_ms", "peak_vram_bytes", "prompt_tokens", "generated_tokens", "transferred_cache_bytes"],
        "results": rows,
    }
    write_json_atomic(args.output, payload)
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/kv-transfer/qwen3-32b-to-8b.yaml"))
    parser.add_argument("--mapper", type=Path, required=True)
    parser.add_argument(
        "--residual-checkpoint",
        type=Path,
        help="Optional trained ridge-base residual checkpoint to add a fourth ridge+residual arm.",
    )
    parser.add_argument(
        "--residual-scale",
        type=float,
        default=None,
        help="Override the residual scale stored in --residual-checkpoint.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", action="append", help="Prompt text. Repeatable.")
    parser.add_argument("--prompts-file", type=Path, help="UTF-8 file with one prompt per non-empty line.")
    parser.add_argument("--prefix", default="", help="Optional prefix prepended to every prompt.")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=1, help="Full three-arm warmup runs excluded from results.")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--stop-at-eos", action="store_true", help="Stop generation at EOS instead of fixed length.")
    parser.add_argument("--source-device", default="cuda:0")
    parser.add_argument("--target-device", default="cuda:1")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args(argv)
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    if args.warmups < 0:
        parser.error("--warmups must be non-negative")
    if args.residual_scale is not None and args.residual_scale < 0:
        parser.error("--residual-scale must be non-negative")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return args


def main() -> None:
    args = parse_args()
    payload = run(args)
    print(
        json.dumps(
            {"status": payload["status"], "results": len(payload["results"]), "output": str(args.output)},
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
