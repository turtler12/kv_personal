#!/usr/bin/env python3
from __future__ import annotations

import json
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
STEPS = 8


def cache_pairs(cache: object) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    layers = getattr(cache, "layers", None)
    if layers is not None:
        return tuple((layer.keys, layer.values) for layer in layers if getattr(layer, "is_initialized", True))
    return tuple(to_legacy_cache(cache))


def pointers(cache: object) -> list[tuple[int, int]]:
    return [(int(key.data_ptr()), int(value.data_ptr())) for key, value in cache_pairs(cache)]


def sequence_lengths(cache: object) -> list[int]:
    return [int(key.shape[-2]) for key, _ in cache_pairs(cache)]


def clone_legacy(cache: object) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    return tuple((key.clone(), value.clone()) for key, value in to_legacy_cache(cache))


def make_static(model: object, legacy: tuple[tuple[torch.Tensor, torch.Tensor], ...], max_len: int) -> StaticCache:
    cache = StaticCache(model.config, max_cache_len=max_len)
    positions = torch.arange(legacy[0][0].shape[-2], dtype=torch.long, device=DEVICE)
    for layer, (key, value) in enumerate(legacy):
        cache.update(key, value, layer, {"cache_position": positions})
    return cache


def greedy_dynamic(model: object, initial_logits: torch.Tensor, legacy: tuple[tuple[torch.Tensor, torch.Tensor], ...], prompt_len: int) -> dict[str, object]:
    cache = create_dynamic_cache(clone_legacy(legacy))
    before = pointers(cache)
    token = int(torch.argmax(initial_logits, dim=-1).item())
    tokens = [token]
    pointer_history = [before]
    length_history = [sequence_lengths(cache)]
    with torch.inference_mode():
        for step in range(STEPS - 1):
            position = prompt_len + step
            input_ids = torch.tensor([[token]], dtype=torch.long, device=DEVICE)
            cache_position = torch.tensor([position], dtype=torch.long, device=DEVICE)
            output = model(
                input_ids=input_ids,
                past_key_values=cache,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
            cache = output.past_key_values
            token = int(torch.argmax(output.logits[:, -1, :], dim=-1).item())
            tokens.append(token)
            pointer_history.append(pointers(cache))
            length_history.append(sequence_lengths(cache))
    changed_layers = []
    for step in range(1, len(pointer_history)):
        changed_layers.append(
            sum(1 for old, new in zip(pointer_history[step - 1], pointer_history[step], strict=True) if old != new)
        )
    return {
        "tokens": tokens,
        "changed_layers_per_step": changed_layers,
        "sequence_lengths_layer0": [length[0] for length in length_history],
        "all_layer_pointers_initial": before,
        "all_layer_pointers_final": pointer_history[-1],
    }


def greedy_static(model: object, initial_logits: torch.Tensor, legacy: tuple[tuple[torch.Tensor, torch.Tensor], ...], prompt_len: int) -> dict[str, object]:
    cache = make_static(model, clone_legacy(legacy), prompt_len + STEPS + 4)
    before = pointers(cache)
    token = int(torch.argmax(initial_logits, dim=-1).item())
    tokens = [token]
    pointer_history = [before]
    with torch.inference_mode():
        for step in range(STEPS - 1):
            position = prompt_len + step
            input_ids = torch.tensor([[token]], dtype=torch.long, device=DEVICE)
            cache_position = torch.tensor([position], dtype=torch.long, device=DEVICE)
            output = model(
                input_ids=input_ids,
                past_key_values=cache,
                cache_position=cache_position,
                position_ids=cache_position.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
            cache = output.past_key_values
            token = int(torch.argmax(output.logits[:, -1, :], dim=-1).item())
            tokens.append(token)
            pointer_history.append(pointers(cache))
    changed_layers = []
    for step in range(1, len(pointer_history)):
        changed_layers.append(
            sum(1 for old, new in zip(pointer_history[step - 1], pointer_history[step], strict=True) if old != new)
        )
    return {
        "tokens": tokens,
        "changed_layers_per_step": changed_layers,
        "all_layer_pointers_initial": before,
        "all_layer_pointers_final": pointer_history[-1],
    }


def greedy_graph(model: object, initial_logits: torch.Tensor, legacy: tuple[tuple[torch.Tensor, torch.Tensor], ...], prompt_len: int) -> dict[str, object]:
    # Warm the exact static-cache call shape outside capture.
    warm_cache = make_static(model, clone_legacy(legacy), prompt_len + STEPS + 4)
    warm_input = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
    warm_position = torch.tensor([prompt_len], dtype=torch.long, device=DEVICE)
    with torch.inference_mode():
        for _ in range(3):
            _ = model(
                input_ids=warm_input,
                past_key_values=warm_cache,
                cache_position=warm_position,
                position_ids=warm_position.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
    del warm_cache
    torch.cuda.synchronize(DEVICE)

    cache = make_static(model, clone_legacy(legacy), prompt_len + STEPS + 4)
    initial_pointers = pointers(cache)
    input_ids = torch.empty((1, 1), dtype=torch.long, device=DEVICE)
    cache_position = torch.empty((1,), dtype=torch.long, device=DEVICE)
    position_ids = cache_position.unsqueeze(0)
    token = int(torch.argmax(initial_logits, dim=-1).item())
    tokens = [token]
    input_ids.fill_(token)
    cache_position.fill_(prompt_len)
    torch.cuda.synchronize(DEVICE)

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        output = model(
            input_ids=input_ids,
            past_key_values=cache,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=True,
            logits_to_keep=1,
        )
    torch.cuda.synchronize(DEVICE)
    graph.replay()
    torch.cuda.synchronize(DEVICE)
    token = int(torch.argmax(output.logits[:, -1, :], dim=-1).item())
    tokens.append(token)

    replay_ms: list[float] = []
    for step in range(1, STEPS - 1):
        input_ids.fill_(token)
        cache_position.fill_(prompt_len + step)
        started = torch.cuda.Event(enable_timing=True)
        ended = torch.cuda.Event(enable_timing=True)
        started.record()
        graph.replay()
        ended.record()
        ended.synchronize()
        replay_ms.append(float(started.elapsed_time(ended)))
        token = int(torch.argmax(output.logits[:, -1, :], dim=-1).item())
        tokens.append(token)

    final_pointers = pointers(cache)
    return {
        "tokens": tokens,
        "capture_succeeded": True,
        "cache_pointers_stable": initial_pointers == final_pointers,
        "replay_cuda_ms": replay_ms,
        "graph_pool_handle": str(graph.pool()),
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

result: dict[str, object] = {
    "schema_version": 1,
    "prompt_tokens": len(prepared.token_ids),
    "steps": STEPS,
    "model": runtime.health(),
    "dynamic": greedy_dynamic(runtime.target.model, initial_logits, legacy, len(prepared.token_ids)),
    "static": greedy_static(runtime.target.model, initial_logits, legacy, len(prepared.token_ids)),
}
try:
    result["graph"] = greedy_graph(runtime.target.model, initial_logits, legacy, len(prepared.token_ids))
except Exception as exc:
    result["graph"] = {
        "capture_succeeded": False,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }
result["dynamic_static_tokens_equal"] = result["dynamic"]["tokens"] == result["static"]["tokens"]
result["static_graph_tokens_equal"] = (
    result["graph"].get("capture_succeeded")
    and result["static"]["tokens"] == result["graph"].get("tokens")
)
result["elapsed_seconds"] = time.perf_counter() - started
result["peak_allocated_mib"] = torch.cuda.max_memory_allocated(DEVICE) / 1024**2
result["peak_reserved_mib"] = torch.cuda.max_memory_reserved(DEVICE) / 1024**2

output_path = Path("/opt/opt02-feasibility.json")
output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps({
    "output": str(output_path),
    "dynamic_static_tokens_equal": result["dynamic_static_tokens_equal"],
    "static_graph_tokens_equal": result["static_graph_tokens_equal"],
    "dynamic_changed_layers_per_step": result["dynamic"]["changed_layers_per_step"],
    "static_changed_layers_per_step": result["static"]["changed_layers_per_step"],
    "graph": result["graph"],
    "elapsed_seconds": result["elapsed_seconds"],
}, indent=2, sort_keys=True))
