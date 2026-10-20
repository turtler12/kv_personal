"""GPU check for gen-eval round 1 (run on the H200 with podtest.sh; not a pytest file). Qwen3-8B, bf16:
(1) decode-state logits (extend + graphed / eager steps) vs a native full forward of the same sequence;
(2) graphed step ms per (slots, capacity, filled length) and the first-call (compile) seconds of each new shape;
(3) extend seconds for long tails. Prints JSON lines."""

from __future__ import annotations

import json
import sys
import time

import torch

from kvt.config.load import load_models
from kvt.config.schema import SpeedConfig
from kvt.engine.ring import _compiled_forward
from kvt.models import registry
from kvt.models.base import Placement


def sync_time(fn) -> float:  # noqa: ANN001
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def closeness(a, graphed: bool) -> dict[str, object]:  # noqa: ANN001
    g = torch.Generator().manual_seed(0)
    lens, tail, steps = (300, 2100, 9000), 40, 24
    prompts = [torch.randint(1000, 100_000, (n,), generator=g) for n in lens]
    ds = a.new_decode_state(len(lens), max(lens) + steps + 8)
    if graphed:
        ds.compile_step(_compiled_forward(a.model))
    got: list[list[torch.Tensor]] = [[] for _ in lens]
    seqs = []
    for s, p in enumerate(prompts):
        ds.insert(s, a.prefill(p[None, :-tail].cuda()).cache, len(p) - tail)
        got[s].append(ds.extend(s, p[-tail:].cuda()).float().cpu())
        seqs.append(p.tolist())
    for _ in range(steps):
        ids = torch.tensor([int(got[s][-1].argmax()) for s in range(len(lens))])
        out = ds.step(ids, torch.ones(len(lens), dtype=torch.bool)).clone().float().cpu()
        for s in range(len(lens)):
            seqs[s].append(int(ids[s]))
            got[s].append(out[s])
    rels, agree = [], []
    for s, seq in enumerate(seqs):
        ref = a.prefill(torch.tensor([seq]).cuda(), logits_to_keep=steps + 1).logits[0].float().cpu()
        mine = torch.stack(got[s])
        rels.append(float(((mine - ref).abs().amax(-1) / ref.abs().amax(-1)).max()))
        agree.append(float((mine.argmax(-1) == ref.argmax(-1)).float().mean()))
    return {"check": "closeness", "graphed": graphed, "max_rel_err": rels, "argmax_agree": agree}


def step_ms(a, shapes, dynamic: bool = False) -> list[dict[str, object]]:  # noqa: ANN001
    out = []
    fwd = (torch.compile(a.model.forward, mode="reduce-overhead", fullgraph=True, dynamic=True) if dynamic
           else _compiled_forward(a.model))
    for s, c, length in shapes:
        ds = a.new_decode_state(s, c)
        ds.compile_step(fwd)
        ids, act = torch.zeros(s, dtype=torch.long), torch.ones(s, dtype=torch.bool)

        def one() -> None:
            ds._len.fill_(length)   # noqa: B023
            ds.step(ids, act)       # noqa: B023

        first = sync_time(one)
        for _ in range(3):
            one()
        n = 30
        t = sync_time(lambda: [one() for _ in range(n)]) / n   # noqa: B023
        out.append({"check": "step", "dynamic": dynamic, "slots": s, "capacity": c, "filled": length, "first_call_s": round(first, 2),
                    "step_ms": round(1e3 * t, 2)})
        print(json.dumps(out[-1]), flush=True)
        ds = None
        torch.cuda.empty_cache()
    return out


def extend_s(a) -> list[dict[str, object]]:  # noqa: ANN001
    g = torch.Generator().manual_seed(1)
    out = []
    ds = a.new_decode_state(2, 36000)
    for prefix, tail in ((30000, 300), (8000, 300), (500, 7000)):
        p = torch.randint(1000, 100_000, (prefix + tail,), generator=g).cuda()
        cache = a.prefill(p[None, :prefix]).cache
        ds.insert(0, cache, prefix)
        ds.extend(0, p[prefix:])       # warm
        ds.insert(0, cache, prefix)
        t = sync_time(lambda: ds.extend(0, p[prefix:]))   # noqa: B023
        out.append({"check": "extend", "prefix": prefix, "tail": tail, "s": round(t, 3)})
        print(json.dumps(out[-1]), flush=True)
    return out


def old_option_scores(decoder, cache, prompt) -> list[float]:  # noqa: ANN001
    """The round-0 per-token loop (boundary prefill, then teacher-forced decode-state steps), for timing."""
    opts = [list(o) for o in prompt.options]
    n = len(prompt.ids)
    tail = torch.tensor([prompt.ids[prompt.context_len:]], device=decoder.input_device)
    boundary = decoder.clone_cache(cache)
    logp = decoder.prefill(tail, cache=boundary).logits[0, -1].float().log_softmax(-1)
    sums = [-float(logp[o[0]]) for o in opts]
    state = decoder.new_decode_state(len(opts), n + max(map(len, opts)))
    for s in range(len(opts)):
        state.insert(s, boundary, n)
    for t in range(1, max(map(len, opts))):
        live = torch.tensor([t < len(o) for o in opts])
        feed = torch.tensor([o[t - 1] if t < len(o) else 0 for o in opts])
        step = state.step(feed, live).float().log_softmax(-1)
        for s, o in enumerate(opts):
            if t < len(o):
                sums[s] -= float(step[s, o[t]])
    return [x / len(o) for x, o in zip(sums, opts, strict=True)]


def choice_s(a) -> dict[str, object]:  # noqa: ANN001
    """option_nll items shaped like HellaSwag (60-token context, 4 endings of 20-40 tokens): s/item, old vs new."""
    from kvt.evals.choice import option_scores
    from kvt.evals.protocol import Prompt

    g = torch.Generator().manual_seed(2)
    items = []
    for _ in range(20):
        ids = torch.randint(1000, 100_000, (60,), generator=g).tolist()
        opts = tuple(tuple(torch.randint(1000, 100_000, (int(n),), generator=g).tolist())
                     for n in torch.randint(20, 41, (4,), generator=g))
        items.append(Prompt(ids=tuple(ids), context_len=59, options=opts))
    caches = [a.prefill(torch.tensor([p.ids[:59]]).cuda()).cache for p in items]
    old_option_scores(a, caches[0], items[0])
    option_scores(a, caches[0], items[0], option_batch=None)
    old, new = [], []
    t_old = sync_time(lambda: [old.append(old_option_scores(a, c, p)) for c, p in zip(caches, items, strict=True)])
    t_new = sync_time(lambda: [new.append(option_scores(a, c, p, option_batch=None)[0])
                               for c, p in zip(caches, items, strict=True)])
    diff = max(abs(x - y) for o, n in zip(old, new, strict=True) for x, y in zip(o, n, strict=True))
    agree = sum(min(range(4), key=o.__getitem__) == min(range(4), key=n.__getitem__) for o, n in zip(old, new,
                                                                                                    strict=True))
    return {"check": "choice", "items": len(items), "old_s_per_item": round(t_old / len(items), 4),
            "new_s_per_item": round(t_new / len(items), 4), "max_abs_nll_diff": round(diff, 4), "argmin_agree": agree}


def main() -> None:
    a = registry.load(load_models()["qwen3-8b"], Placement(devices=("cuda:0",)), speed=SpeedConfig())
    which = sys.argv[1:] or ["close", "step", "extend"]
    if "static" in which:
        torch._dynamo.config.automatic_dynamic_shapes = False
    with torch.no_grad():
        if "close" in which:
            for graphed in (False, True):
                print(json.dumps(closeness(a, graphed)), flush=True)
        if "choice" in which:
            print(json.dumps(choice_s(a)), flush=True)
        if "extend" in which:
            extend_s(a)
        if "step" in which:
            step_ms(a, [(32, 4096, 2000), (32, 8192, 1000), (32, 8192, 4000), (8, 8192, 4000), (16, 36000, 20000),
                        (64, 4600, 2000), (128, 4600, 2000)])
        if "dyn" in which:
            step_ms(a, [(32, 4096, 2000), (16, 8192, 4000), (24, 12000, 4000), (32, 4096, 2000)], dynamic=True)
    print(json.dumps({"peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}))


if __name__ == "__main__":
    main()
