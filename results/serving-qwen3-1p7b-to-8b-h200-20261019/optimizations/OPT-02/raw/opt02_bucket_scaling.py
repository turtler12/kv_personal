#!/usr/bin/env python3
from __future__ import annotations

import gc
import json
import statistics
import time
from pathlib import Path

import torch
from transformers import StaticCache

from kvt.arm import bridged_prefix_cache, run_on_prefix
from kvt.cache_adapter import create_dynamic_cache, to_legacy_cache
from kvt.serve import ChatRequest, KVTChatRuntime, ServiceLimits

MAPPER = "/opt/kvt-artifacts/G2n8sup1k.safetensors"
DIGEST = "b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a"
DEVICE = torch.device("cuda:0")
STEPS = 128
CAPACITIES = (256, 1024, 4096, 16384, 32768)


def clone_legacy(cache: object) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple((key.clone(), value.clone()) for key, value in to_legacy_cache(cache))


def cache_pairs(cache: object) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return tuple((layer.keys, layer.values) for layer in layers if getattr(layer, "is_initialized", True))
    return tuple(to_legacy_cache(cache))


def make_static(model: object, legacy: tuple[tuple[torch.Tensor, torch.Tensor], ...], capacity: int) -> StaticCache:
    cache = StaticCache(model.config, max_cache_len=capacity)
    positions = torch.arange(legacy[0][0].shape[-2], dtype=torch.long, device=DEVICE)
    for layer, (key, value) in enumerate(legacy):
        cache.update(key, value, layer, {"cache_position": positions})
    return cache


def timed_forward(model: object, **kwargs: object) -> tuple[object, float, float]:
    started_wall = time.perf_counter()
    started = torch.cuda.Event(enable_timing=True)
    ended = torch.cuda.Event(enable_timing=True)
    started.record()
    output = model(**kwargs)
    ended.record()
    ended.synchronize()
    return output, float(started.elapsed_time(ended)), (time.perf_counter() - started_wall) * 1000.0


def dynamic_reference(model: object, initial_logits: torch.Tensor, legacy: tuple[tuple[torch.Tensor, torch.Tensor], ...], prompt_len: int) -> dict[str, object]:
    cache = create_dynamic_cache(clone_legacy(legacy))
    token = int(torch.argmax(initial_logits, dim=-1).item())
    tokens = [token]
    cuda_ms: list[float] = []
    wall_ms: list[float] = []
    with torch.inference_mode():
        for step in range(STEPS - 1):
            position = prompt_len + step
            position_tensor = torch.tensor([position], dtype=torch.long, device=DEVICE)
            output, gpu, wall = timed_forward(
                model,
                input_ids=torch.tensor([[token]], dtype=torch.long, device=DEVICE),
                past_key_values=cache,
                cache_position=position_tensor,
                position_ids=position_tensor.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
            cache = output.past_key_values
            token = int(torch.argmax(output.logits[:, -1, :], dim=-1).item())
            tokens.append(token)
            cuda_ms.append(gpu)
            wall_ms.append(wall)
    return {"tokens": tokens, "cuda_ms": cuda_ms, "wall_ms": wall_ms}


def static_eager(model: object, initial_logits: torch.Tensor, legacy: tuple[tuple[torch.Tensor, torch.Tensor], ...], prompt_len: int, capacity: int) -> dict[str, object]:
    cache = make_static(model, clone_legacy(legacy), capacity)
    token_buffer = torch.empty((1, 1), dtype=torch.long, device=DEVICE)
    position_buffer = torch.empty((1,), dtype=torch.long, device=DEVICE)
    position_ids = position_buffer.unsqueeze(0)
    token = int(torch.argmax(initial_logits, dim=-1).item())
    tokens = [token]
    cuda_ms: list[float] = []
    wall_ms: list[float] = []
    with torch.inference_mode():
        for step in range(STEPS - 1):
            token_buffer.fill_(token)
            position_buffer.fill_(prompt_len + step)
            output, gpu, wall = timed_forward(
                model,
                input_ids=token_buffer,
                past_key_values=cache,
                cache_position=position_buffer,
                position_ids=position_ids,
                use_cache=True,
                logits_to_keep=1,
            )
            token = int(torch.argmax(output.logits[:, -1, :], dim=-1).item())
            tokens.append(token)
            cuda_ms.append(gpu)
            wall_ms.append(wall)
    bytes_used = sum((key.numel() + value.numel()) * key.element_size() for key, value in cache_pairs(cache))
    return {"tokens": tokens, "cuda_ms": cuda_ms, "wall_ms": wall_ms, "cache_mib": bytes_used / 1024**2}


def graph_replay(model: object, initial_logits: torch.Tensor, legacy: tuple[tuple[torch.Tensor, torch.Tensor], ...], prompt_len: int, capacity: int) -> dict[str, object]:
    warm_cache = make_static(model, clone_legacy(legacy), capacity)
    warm_input = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
    warm_position = torch.tensor([prompt_len], dtype=torch.long, device=DEVICE)
    with torch.inference_mode():
        for _ in range(3):
            model(
                input_ids=warm_input,
                past_key_values=warm_cache,
                cache_position=warm_position,
                position_ids=warm_position.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
    del warm_cache
    torch.cuda.synchronize(DEVICE)

    cache = make_static(model, clone_legacy(legacy), capacity)
    initial_pointers = [(key.data_ptr(), value.data_ptr()) for key, value in cache_pairs(cache)]
    token_buffer = torch.empty((1, 1), dtype=torch.long, device=DEVICE)
    position_buffer = torch.empty((1,), dtype=torch.long, device=DEVICE)
    position_ids = position_buffer.unsqueeze(0)
    token = int(torch.argmax(initial_logits, dim=-1).item())
    tokens = [token]
    token_buffer.fill_(token)
    position_buffer.fill_(prompt_len)
    torch.cuda.synchronize(DEVICE)

    graph = torch.cuda.CUDAGraph()
    capture_started = time.perf_counter()
    with torch.inference_mode(), torch.cuda.graph(graph):
        output = model(
            input_ids=token_buffer,
            past_key_values=cache,
            cache_position=position_buffer,
            position_ids=position_ids,
            use_cache=True,
            logits_to_keep=1,
        )
    capture_ms = (time.perf_counter() - capture_started) * 1000.0
    torch.cuda.synchronize(DEVICE)

    cuda_ms: list[float] = []
    wall_ms: list[float] = []
    for step in range(STEPS - 1):
        token_buffer.fill_(token)
        position_buffer.fill_(prompt_len + step)
        wall_started = time.perf_counter()
        started = torch.cuda.Event(enable_timing=True)
        ended = torch.cuda.Event(enable_timing=True)
        started.record()
        graph.replay()
        ended.record()
        ended.synchronize()
        wall = (time.perf_counter() - wall_started) * 1000.0
        token = int(torch.argmax(output.logits[:, -1, :], dim=-1).item())
        tokens.append(token)
        cuda_ms.append(float(started.elapsed_time(ended)))
        wall_ms.append(wall)

    final_pointers = [(key.data_ptr(), value.data_ptr()) for key, value in cache_pairs(cache)]
    bytes_used = sum((key.numel() + value.numel()) * key.element_size() for key, value in cache_pairs(cache))
    return {
        "tokens": tokens,
        "cuda_ms": cuda_ms,
        "wall_ms": wall_ms,
        "capture_ms": capture_ms,
        "pointers_stable": initial_pointers == final_pointers,
        "cache_mib": bytes_used / 1024**2,
    }


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "p50": statistics.median(values),
        "p95": sorted(values)[min(len(values) - 1, int(0.95 * len(values)))],
    }


started = time.perf_counter()
runtime = KVTChatRuntime(
    mapper_path=MAPPER,
    mapper_digest=DIGEST,
    device="cuda:0",
    dtype="bfloat16",
    model_id="kvt-qwen3-1.7b-to-8b",
    limits=ServiceLimits(max_context_tokens=32768, max_new_tokens=1024),
    local_files_only=True,
)
request = ChatRequest(
    model=runtime.model_id,
    messages=({"role": "user", "content": "Name one benefit of prefix caching in one sentence."},),
    max_tokens=STEPS,
    stream=False,
    include_usage=False,
)
prepared = runtime.prepare(request)
prompt = torch.tensor([prepared.token_ids], dtype=torch.long, device=DEVICE)
with torch.inference_mode():
    prefix_cache = bridged_prefix_cache(
        runtime.source.model,
        runtime.target.model,
        runtime.artifact,
        prompt[:, :-1],
        bridge="mapped",
        source_rope=runtime.source_rope,
        target_rope=runtime.target_rope,
    )
    boundary = run_on_prefix(runtime.target.model, prompt[:, -1:], prefix_cache)
legacy = clone_legacy(boundary.cache)
initial_logits = boundary.logits
torch.cuda.synchronize(DEVICE)

reference = dynamic_reference(runtime.target.model, initial_logits, legacy, len(prepared.token_ids))
result: dict[str, object] = {
    "schema_version": 1,
    "prompt_tokens": len(prepared.token_ids),
    "steps": STEPS,
    "model": runtime.health(),
    "dynamic": {
        "cuda_ms": summarize(reference["cuda_ms"]),
        "wall_ms": summarize(reference["wall_ms"]),
        "token_digest": __import__("hashlib").sha256(json.dumps(reference["tokens"]).encode()).hexdigest(),
    },
    "capacities": {},
}
for capacity in CAPACITIES:
    eager = static_eager(runtime.target.model, initial_logits, legacy, len(prepared.token_ids), capacity)
    graph = graph_replay(runtime.target.model, initial_logits, legacy, len(prepared.token_ids), capacity)
    result["capacities"][str(capacity)] = {
        "static_eager_tokens_equal": eager["tokens"] == reference["tokens"],
        "graph_tokens_equal": graph["tokens"] == reference["tokens"],
        "static_eager_cuda_ms": summarize(eager["cuda_ms"]),
        "static_eager_wall_ms": summarize(eager["wall_ms"]),
        "graph_cuda_ms": summarize(graph["cuda_ms"]),
        "graph_wall_ms": summarize(graph["wall_ms"]),
        "capture_ms": graph["capture_ms"],
        "pointers_stable": graph["pointers_stable"],
        "cache_mib": graph["cache_mib"],
    }
    print(json.dumps({"capacity": capacity, **result["capacities"][str(capacity)]}, sort_keys=True), flush=True)
    del eager, graph
    gc.collect()

result["elapsed_seconds"] = time.perf_counter() - started
result["peak_allocated_mib"] = torch.cuda.max_memory_allocated(DEVICE) / 1024**2
result["peak_reserved_mib"] = torch.cuda.max_memory_reserved(DEVICE) / 1024**2
output = Path("/opt/opt02-bucket-scaling.json")
output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps({"output": str(output), "elapsed_seconds": result["elapsed_seconds"]}, indent=2), flush=True)
