#!/usr/bin/env python3
from __future__ import annotations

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
CAPACITY = 2048
STEPS = 16


def clone_legacy(cache):
    return tuple((k.clone(), v.clone()) for k, v in to_legacy_cache(cache))


def make_boundary(runtime, content):
    request = ChatRequest(
        model=runtime.model_id,
        messages=({"role": "user", "content": content},),
        max_tokens=STEPS,
        stream=False,
        include_usage=False,
    )
    prepared = runtime.prepare(request)
    prompt = torch.tensor([prepared.token_ids], dtype=torch.long, device=DEVICE)
    with torch.inference_mode():
        prefix = bridged_prefix_cache(
            runtime.source.model,
            runtime.target.model,
            runtime.artifact,
            prompt[:, :-1],
            bridge="mapped",
            source_rope=runtime.source_rope,
            target_rope=runtime.target_rope,
        )
        boundary = run_on_prefix(runtime.target.model, prompt[:, -1:], prefix)
    return len(prepared.token_ids), boundary.logits, clone_legacy(boundary.cache)


def dynamic_tokens(model, logits, legacy, prompt_len):
    cache = create_dynamic_cache(clone_legacy(legacy))
    token = int(torch.argmax(logits, dim=-1).item())
    tokens = [token]
    with torch.inference_mode():
        for step in range(STEPS - 1):
            pos = torch.tensor([prompt_len + step], dtype=torch.long, device=DEVICE)
            output = model(
                input_ids=torch.tensor([[token]], dtype=torch.long, device=DEVICE),
                past_key_values=cache,
                cache_position=pos,
                position_ids=pos.unsqueeze(0),
                use_cache=True,
                logits_to_keep=1,
            )
            cache = output.past_key_values
            token = int(torch.argmax(output.logits[:, -1, :], dim=-1).item())
            tokens.append(token)
    return tokens


def seed(cache, legacy, mask, prompt_len):
    cache.reset()
    positions = torch.arange(prompt_len, dtype=torch.long, device=DEVICE)
    for layer, (keys, values) in enumerate(legacy):
        cache.update(keys, values, layer, {"cache_position": positions})
    mask.zero_()
    mask[..., :prompt_len].fill_(True)


runtime = KVTChatRuntime(
    mapper_path=MAPPER,
    mapper_digest=DIGEST,
    device="cuda:0",
    dtype="bfloat16",
    model_id="kvt-qwen3-1.7b-to-8b",
    limits=ServiceLimits(max_context_tokens=32768, max_new_tokens=1024),
    local_files_only=True,
)
model = runtime.target.model
first = make_boundary(runtime, "epsilon " * 700)
second = make_boundary(runtime, "zeta " * 850)
assert first[0] + STEPS <= CAPACITY and second[0] + STEPS <= CAPACITY, (first[0], second[0])
references = [dynamic_tokens(model, logits, legacy, length) for length, logits, legacy in (first, second)]

cache = StaticCache(model.config, max_cache_len=CAPACITY)
# Initialize persistent storage before capture.
mask = torch.zeros((1, 1, 1, CAPACITY), dtype=torch.bool, device=DEVICE)
seed(cache, first[2], mask, first[0])
input_ids = torch.empty((1, 1), dtype=torch.long, device=DEVICE)
cache_position = torch.empty((1,), dtype=torch.long, device=DEVICE)
position_ids = cache_position.unsqueeze(0)
selected = torch.empty((1,), dtype=torch.long, device=DEVICE)

# Disposable explicit-mask warmup.
warm_cache = StaticCache(model.config, max_cache_len=CAPACITY)
warm_mask = torch.zeros_like(mask)
seed(warm_cache, first[2], warm_mask, first[0])
warm_input = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
warm_pos = torch.tensor([first[0]], dtype=torch.long, device=DEVICE)
with torch.inference_mode():
    for _ in range(3):
        warm_mask.index_fill_(-1, warm_pos, True)
        warm_output = model(
            input_ids=warm_input,
            past_key_values=warm_cache,
            attention_mask=warm_mask,
            cache_position=warm_pos,
            position_ids=warm_pos.unsqueeze(0),
            use_cache=True,
            logits_to_keep=1,
        )
del warm_cache, warm_mask, warm_output
torch.cuda.synchronize(DEVICE)

graph = torch.cuda.CUDAGraph()
with torch.inference_mode(), torch.cuda.graph(graph):
    mask.index_fill_(-1, cache_position, True)
    output = model(
        input_ids=input_ids,
        past_key_values=cache,
        attention_mask=mask,
        cache_position=cache_position,
        position_ids=position_ids,
        use_cache=True,
        logits_to_keep=1,
    )
    selected.copy_(torch.argmax(output.logits[:, -1, :], dim=-1))
torch.cuda.synchronize(DEVICE)

rows = []
for index, (length, logits, legacy) in enumerate((first, second)):
    seed(cache, legacy, mask, length)
    token = int(torch.argmax(logits, dim=-1).item())
    tokens = [token]
    replay_ms = []
    for step in range(STEPS - 1):
        input_ids.fill_(token)
        cache_position.fill_(length + step)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        replay_ms.append(float(start.elapsed_time(end)))
        token = int(selected.item())
        tokens.append(token)
    rows.append({
        "prompt_tokens": length,
        "equal": tokens == references[index],
        "tokens": tokens,
        "reference": references[index],
        "replay_p50_ms": statistics.median(replay_ms),
    })

result = {"capacity": CAPACITY, "rows": rows, "all_equal": all(row["equal"] for row in rows)}
path = Path("/opt/opt02-mask-reuse.json")
path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, indent=2, sort_keys=True))
raise SystemExit(0 if result["all_equal"] else 1)
