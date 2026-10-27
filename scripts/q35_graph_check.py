"""GPU check of the Qwen3.5 / 3.8 captured decode step on one GPU: captured vs eager steps of one decode state (teacher
forced, logits compared), then the padded engine with ``cuda_graphs`` False vs True (greedy tokens, decode tokens/s).
   CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python scripts/q35_graph_check.py [--model qwen3.5-4b] [--steps 256]
Prints one ``Q35-GRAPH {json}`` line per part; exits 1 when the captured and eager tokens differ."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time

import torch

LENGTHS = (300, 700, 1200, 2000, 3200, 4500, 6200, 8000)   # prompt tokens (chat-rendered)


def _prompts(a, n: int) -> list[list[int]]:  # noqa: ANN001
    """Chat prompts of about ``LENGTHS`` tokens: a slice of the model's pinned README, then a question."""
    from huggingface_hub import hf_hub_download

    from kvt import paths
    from kvt.models import chat

    path = hf_hub_download(a.spec.hf_id, "README.md", revision=a.spec.revision,
                           cache_dir=str(paths.weights_cache(a.spec.hf_cache)))
    with open(path, encoding="utf-8") as f:
        text = f.read()
    doc = chat.encode(a.tok, text)
    fmt = chat.for_spec(a.spec, a.tok)
    out = []
    for j, want in enumerate(LENGTHS[:n]):
        lo = (j * 997) % max(1, len(doc) // 2)
        body = a.tok.decode((doc * (2 + want // len(doc)))[lo:lo + want])
        content = body + "\n\nSummarize the text above in detail, section by section."
        ids, _ = chat.prompt_ids(fmt, a.tok, first="", rest=content, thinking=False)
        out.append(ids)
    return out


def _kernels(a, dev: torch.device) -> dict[str, object]:  # noqa: ANN001
    """Which DeltaNet / attention kernels the decode step runs."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    from kvt.models import gated_delta, paged

    rec, chk = gated_delta.recurrent(), gated_delta.chunk()
    return {"recurrent_rule": "fla" if rec.fast is not rec.ref else "torch reference",
            "chunk_rule": "fla" if chk.fast is not chk.ref else "torch reference",
            "conv1d_update": "torch reference" if gated_delta.falls_back(M.causal_conv1d_update) else "causal_conv1d",
            "chunk_backward_probe": "fast kernel" if gated_delta.probe(dev) else "torch reference",
            "paged_decode_triton": paged.fast(dev, wide=a.head_dim > 128)}


@torch.inference_mode()
def state_check(a, prompts: list[list[int]], steps: int) -> dict[str, object]:  # noqa: ANN001
    """One state stepped eagerly, one by a captured graph, from the same fills, both fed the eager greedy tokens."""
    dev = torch.device(a.input_device)
    cap = max(map(len, prompts)) + steps + 2
    n = len(prompts)
    states = [a.new_decode_state(n, cap) for _ in range(2)]
    for s in states:
        s.reserve(0, 1)   # driven like the engine: no per-step capacity sync
    if not states[1].graphable:
        return {"part": "state", "error": "decode state not graphable on this device"}
    firsts = [s.fill(list(range(n)), [torch.tensor(p) for p in prompts]) for s in states]
    first_diff = float((firsts[0] - firsts[1]).abs().max())
    feed = torch.zeros(n, dtype=torch.long, device=dev)
    active = torch.ones(n, dtype=torch.bool, device=dev)
    eager, graphed = states
    side = torch.cuda.Stream(dev)   # warm-up off the capture stream, like the engine
    side.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(side):
        graphed.step(feed, torch.zeros(n, dtype=torch.bool, device=dev))
    torch.cuda.current_stream(dev).wait_stream(side)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = graphed.step(feed, active)
    tok = firsts[0].argmax(-1)
    diverge = [None] * n
    worst = [0.0] * n
    t_eager = t_graph = 0.0
    for i in range(steps):
        feed.copy_(tok)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        ref = eager.step(feed, active)
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize(dev)
        t2 = time.perf_counter()
        t_eager, t_graph = t_eager + t1 - t0, t_graph + t2 - t1
        d = (ref - out).abs().amax(-1).tolist()
        same = (ref.argmax(-1) == out.argmax(-1)).tolist()
        for r in range(n):
            if diverge[r] is None:
                worst[r] = max(worst[r], d[r])
                if not same[r]:
                    diverge[r] = i
        tok = ref.argmax(-1)
    if not torch.equal(eager.lengths(), graphed.lengths()):
        raise AssertionError(f"lengths differ: {eager.lengths().tolist()} vs {graphed.lengths().tolist()}")
    return {"part": "state", "rows": [len(p) for p in prompts], "steps": steps, "first_logits_maxabs": first_diff,
            "first_divergence": diverge, "logits_maxabs_before": worst,
            "bitwise": all(w == 0.0 for w in worst) and first_diff == 0.0,
            "step_ms_eager": round(1000 * t_eager / steps, 2), "step_ms_graph": round(1000 * t_graph / steps, 2)}


def engine_check(a, prompts: list[list[int]], steps: int) -> dict[str, object]:  # noqa: ANN001
    """The padded engine (auto slots) with ``cuda_graphs`` False vs True: greedy ids and decode tokens/s."""
    from kvt.engine.padded import PaddedEngine
    from kvt.gen.base import GenRequest

    def reqs(tag: str, max_new: int, ps: list[list[int]]) -> list[GenRequest]:
        return [GenRequest(row_id=f"{tag}{j}", prompt_ids=tuple(p), messages=None, thinking=False, max_new=max_new,
                           sampling=None, seed=0, stop_ids=frozenset(), prefix=None) for j, p in enumerate(ps)]

    def run(graphs: bool, rs: list[GenRequest]) -> tuple[dict[str, tuple[int, ...]], float, int]:
        out: dict[str, tuple[int, ...]] = {}
        eng = PaddedEngine(a, loop=None, slots="auto", cuda_graphs=graphs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        with torch.inference_mode():
            eng.generate(rs, lambda r: out.__setitem__(r.row_id, r.ids) or [], done=frozenset())
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0, int(eng.stats["graphs"])

    res: dict[str, object] = {"part": "engine", "rows": [len(p) for p in prompts], "max_new": steps}
    for graphs in (False, True):
        run(graphs, reqs("warm", 8, prompts[:2]))                  # Triton autotune / first capture outside timing
        _, prefill_s, _ = run(graphs, reqs("pre", 1, prompts))     # the same fills, one token each
        ids, total_s, n_graphs = run(graphs, reqs("gen", steps, prompts))
        decode_s = max(1e-9, total_s - prefill_s)
        new = sum(len(v) for v in ids.values()) - len(ids)
        res[f"graphs={graphs}"] = {"total_s": round(total_s, 2), "prefill_s": round(prefill_s, 2),
                                   "decode_tok_per_s": round(new / decode_s, 1), "graphs": n_graphs,
                                   "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        res[f"ids_{graphs}"] = ids
    a_ids, b_ids = res.pop("ids_False"), res.pop("ids_True")
    first = {k: next((i for i, (x, y) in enumerate(zip(a_ids[k], b_ids[k], strict=False)) if x != y),
                     None if len(a_ids[k]) == len(b_ids[k]) else min(len(a_ids[k]), len(b_ids[k])))
             for k in a_ids}
    res["identical"] = a_ids == b_ids
    res["first_divergence"] = {k: v for k, v in first.items() if v is not None}
    res["speedup"] = round(res["graphs=True"]["decode_tok_per_s"] / res["graphs=False"]["decode_tok_per_s"], 2)
    return res


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="qwen3.5-4b")
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--prompts", type=int, default=len(LENGTHS))
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from kvt.config.load import load_model
    from kvt.config.schema import SpeedConfig
    from kvt.models import registry
    from kvt.models.base import Placement
    from kvt.pipeline.steps import fetch_weights

    if not torch.cuda.is_available():
        print("needs a GPU", file=sys.stderr)
        return 2
    spec = load_model(args.model)
    fetch_weights(spec)
    a = registry.load(spec, Placement(("cuda:0",)), speed=SpeedConfig())
    a.record_inputs = False   # what kvt.evals.run sets on hybrid decoders
    dev = torch.device(a.input_device)
    prompts = _prompts(a, args.prompts)
    print("Q35-GRAPH " + json.dumps({"part": "kernels", "model": spec.name, **_kernels(a, dev)}), flush=True)
    st = state_check(a, prompts, args.steps)
    print("Q35-GRAPH " + json.dumps(st), flush=True)
    torch.cuda.empty_cache()
    en = engine_check(a, prompts, args.steps)
    print("Q35-GRAPH " + json.dumps(en), flush=True)
    return 0 if en["identical"] and all(d is None for d in st.get("first_divergence", [])) else 1


if __name__ == "__main__":
    sys.exit(main())
