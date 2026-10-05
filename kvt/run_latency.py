"""run_latency: CUDA-synced mapper/boundary/transfer vs baseline-prefill, reusing latency.py."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .cache_adapter import slice_cache, to_legacy_cache
from .decode import _torch, decode_boundary, empty_cuda, model_device, runtime_dtype
from .latency import benchmark_transfer_phases, torch_cuda_synchronizer
from .learn import learn
from .modeling import QwenRotaryAdapter
from .registry import load_model


def run_latency(
    prefill_name: str,
    decode_name: str,
    *,
    prefix_lengths: Sequence[int] = (128, 512, 2048, 8192),
    warmups: int = 50,
    repetitions: int = 100,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
) -> dict[str, Any]:
    torch = _torch()
    max_len = max(prefix_lengths)
    rt_dtype = runtime_dtype(dtype)

    # 1) Prefill the source once; strip RoPE -> resident content-space cache; free source.
    prefill = load_model(prefill_name, device=device, dtype=dtype)
    source_model = prefill.model.eval()
    src_device = model_device(source_model)
    vocab = source_model.config.vocab_size
    gen = torch.Generator(device="cpu").manual_seed(0)
    tokens = torch.randint(0, vocab, (1, max_len), generator=gen, dtype=torch.long)
    rotary = QwenRotaryAdapter(source_model)
    with torch.inference_mode():
        source_output = source_model(input_ids=tokens.to(src_device), use_cache=True)
    positions = torch.arange(max_len, device=src_device)
    content = tuple(
        (rotary.strip_keys(key.float(), positions).to(dtype=rt_dtype), value.to(dtype=rt_dtype))
        for key, value in to_legacy_cache(source_output.past_key_values)
    )
    del prefill, source_model, source_output
    empty_cuda()

    # 2) Load decode model + mapper.
    decode = load_model(decode_name, device=device, dtype=dtype)
    decode_model = decode.model.eval()
    tgt_device = model_device(decode_model)
    target_rope = QwenRotaryAdapter(decode_model)
    artifact = learn(prefill_name, decode_name, device=device, dtype=dtype).artifact
    resident = tuple((k.to(tgt_device), v.to(tgt_device)) for k, v in content)
    from .mapper import map_source_cache_to_target_cache  # local to avoid cycle at import

    cells: list[dict[str, Any]] = []
    sync = torch_cuda_synchronizer(tgt_device)
    for prefix_length in prefix_lengths:
        prefix_content = slice_cache(resident, end=prefix_length - 1)
        position_ids = torch.arange(prefix_length - 1, device=tgt_device)
        boundary_token = tokens[:, prefix_length - 1 : prefix_length].to(tgt_device)
        full_prefix = tokens[:, :prefix_length].to(tgt_device)

        def mapper(_pc=prefix_content, _pos=position_ids) -> Any:
            mapped = map_source_cache_to_target_cache(
                _pc, artifact, positions=_pos, source_rope=None, target_rope=target_rope
            )
            return tuple((layer.keys, layer.values) for layer in mapped)

        def boundary(mapped_cache: Any, _bt=boundary_token) -> Any:
            return decode_boundary(decode_model, _bt, mapped_cache).logits[:, -1, :]

        def baseline(_fp=full_prefix) -> Any:
            with torch.inference_mode():
                return decode_model(input_ids=_fp, use_cache=True).logits[:, -1, :]

        result = benchmark_transfer_phases(
            mapper=mapper,
            boundary=boundary,
            baseline_prefill=baseline,
            prefix_length=prefix_length,
            warmups=warmups,
            repetitions=repetitions,
            synchronize=sync,
            metadata={"batch_size": 1, "source_prefill_included": False},
        )
        cells.append({
            "prefix_length": prefix_length,
            "mapper_p50": result.mapper.p50_ms,
            "boundary_p50": result.boundary.p50_ms,
            "transfer_p50": result.transfer.p50_ms,
            "transfer_p95": result.transfer.p95_ms,
            "baseline_p50": result.baseline_prefill.p50_ms,
            "speedup_p50": result.speedup_p50,
            "speedup_p95": result.speedup_p95,
        })
        empty_cuda()

    return {
        "command": "latency",
        "prefill": prefill_name,
        "decode": decode_name,
        "warmups": warmups,
        "repetitions": repetitions,
        "cells": cells,
    }
