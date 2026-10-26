"""GPU smoke of CUDA-graph MLA decode steps (GLM-4.7-Flash on one GPU, GLM-5.3 under ``torchrun``). Not a pytest module;
rank 0 prints JSON lines.

* ``--eq L1,L2,..``: one slot per prompt of real text (L tokens each), greedy ``--new`` tokens with eager steps, then
  the same from the same filled state with captured steps (one graph per window): tokens equal? max |logit diff|
  over the steps where both runs fed the same tokens; then the engine end to end (``cuda_graphs`` False vs True).
* ``--bench NxT,..``: ms per decode step (step + greedy draw) of N slots holding T tokens, eager vs graph.
* ``--model glm5.3@<dir>``: a truncated GLM-5.3 checkpoint (``test_glm.py prep5``) on one GPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_validate import _engine_run, _load, _requests  # noqa: E402, I001


def emit(tp, **row) -> None:  # noqa: ANN001
    if tp.is_main:
        print(json.dumps(row), flush=True)


def text_ids(a, n_tokens: int, offset: int) -> list[int]:  # noqa: ANN001
    """``n_tokens`` tokens of this repository's sources (cycled), starting ``offset`` tokens in."""
    root = Path(__file__).resolve().parents[2]
    files = sorted(root.glob("kvt/**/*.py")) + sorted(root.glob("docs/*.md"))
    text = "\n".join(p.read_text(errors="ignore") for p in files)
    ids = list(a.tok(text).input_ids)
    need = offset + n_tokens
    ids = (ids * (need // len(ids) + 1))[offset:need]
    return ids


class Stepper:
    """Greedy one-token steps on a decode state: eager (as the engine, inside ``fuse.eager``) or one captured graph
    per window (as the engine captures: warm-up on a side stream, thread-local capture under TP)."""

    def __init__(self, ds, dev: torch.device) -> None:  # noqa: ANN001
        self.ds, self.dev = ds, dev
        n = ds.n_slots
        self.feed = torch.zeros(n, dtype=torch.long, device=dev)
        self.active = torch.ones(n, dtype=torch.bool, device=dev)
        self.graphs: dict[object, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self.pool = None

    def reserve(self) -> None:
        lens = self.ds.lengths().tolist()
        for s, n in enumerate(lens):
            if n:
                self.ds.reserve(s, n + 1)

    def eager(self) -> torch.Tensor:
        from kvt.models import fuse

        with fuse.eager():
            logits = self.ds.step(self.feed, self.active)
        self.feed.copy_(logits.argmax(-1))
        return logits

    def graph(self) -> torch.Tensor:
        from kvt.dist import tp

        key = self.ds.mode
        if key not in self.graphs:
            side = torch.cuda.Stream(self.dev)
            side.wait_stream(torch.cuda.current_stream(self.dev))
            with torch.cuda.stream(side):
                self.ds.step(torch.zeros_like(self.feed), torch.zeros_like(self.active))
            torch.cuda.current_stream(self.dev).wait_stream(side)
            g = torch.cuda.CUDAGraph()
            if self.pool is None:
                self.pool = torch.cuda.graph_pool_handle()
            mode = {"capture_error_mode": "thread_local"} if tp.world > 1 else {}
            t0 = time.perf_counter()
            with torch.cuda.graph(g, pool=self.pool, **mode):
                logits = self.ds.step(self.feed, self.active)
                self.feed.copy_(logits.argmax(-1))
            torch.cuda.synchronize(self.dev)
            emit(tp, event="captured", window=key, s=round(time.perf_counter() - t0, 2))
            self.graphs[key] = (g, logits)
        g, logits = self.graphs[key]
        g.replay()
        tp.graph_launched()
        return logits


def fill(a, ds, prompts: list[list[int]]) -> list[int]:  # noqa: ANN001
    """Prefill slot j with prompt j in ``prefill_chunk`` pieces; returns each first greedy token."""
    chunk = a.prefill_chunk or 2048
    first = []
    with torch.no_grad():
        for j, p in enumerate(prompts):
            t = torch.tensor(p)
            ds.evict(j)
            logits = ds.fill([j], [t[:chunk]], 0)[0]
            for i in range(chunk, len(p), chunk):
                logits = ds.extend(j, t[i:i + chunk])
            first.append(int(logits.argmax()))
    return first


def run_eq(a, args, tp) -> None:  # noqa: ANN001
    lens = [int(x) for x in args.eq.split(",")]
    prompts = [text_ids(a, n, 997 * j) for j, n in enumerate(lens)]
    dev = a.input_device
    ds = a.new_decode_state(len(prompts), max(lens) + args.new + 2)
    t0 = time.perf_counter()
    first = fill(a, ds, prompts)
    filled = ds.lengths().tolist()
    emit(tp, event="filled", lens=filled, s=round(time.perf_counter() - t0, 1))
    runs: dict[str, tuple[list[list[int]], list[torch.Tensor]]] = {}
    for kind in ("eager", "graph"):
        ds._set_len(list(range(len(prompts))), filled)   # decode writes only past the prompts: same state again
        st = Stepper(ds, dev)
        st.feed.copy_(torch.tensor(first))
        toks, logits = [list(first)], []
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(args.new):
                st.reserve()
                lg = st.eager() if kind == "eager" else st.graph()
                logits.append(lg.detach().float().cpu())
                toks.append(st.feed.tolist())
        torch.cuda.synchronize(dev)
        emit(tp, event="decoded", kind=kind, steps=args.new, s=round(time.perf_counter() - t0, 2),
             graphs=len(st.graphs))
        runs[kind] = ([list(c) for c in zip(*toks, strict=True)], logits)
    (te, le), (tg, lg) = runs["eager"], runs["graph"]
    for j, n in enumerate(lens):
        same = next((i for i, (x, y) in enumerate(zip(te[j], tg[j], strict=True)) if x != y), None)
        upto = args.new if same is None else max(0, same - 1)   # steps fed identical tokens
        diff = max([float((le[i][j] - lg[i][j]).abs().max()) for i in range(upto)], default=0.0)
        emit(tp, event="eq", prompt_tokens=n, tokens_equal=same is None, first_diff_at=same,
             max_abs_logit_diff=diff, logit_scale=float(le[0][j].abs().max()), text=a.tok.decode(tg[j][:40]))
    if args.engine:
        reqs = _requests(prompts, args.new, "e")
        out = {}
        for graphs in (False, True):
            got, s, stats = _engine_run(a, _requests(prompts, args.new, "e"), graphs)
            out[graphs] = got
            emit(tp, event="engine", cuda_graphs=graphs, s=round(s, 1), graphs=stats["graphs"], steps=stats["steps"])
        emit(tp, event="engine_eq", rows=len(reqs), tokens_equal=sum(out[False][r] == out[True][r] for r in out[False]))
    if args.fail_capture:   # every capture raises: the engine logs the fallback and decodes eagerly
        from kvt.models import kernels

        def refuse(*_a, **_k) -> None:  # noqa: ANN002, ANN003
            raise RuntimeError("forced capture failure (smoke)")

        torch.cuda.CUDAGraph.capture_begin = refuse
        got, s, stats = _engine_run(a, _requests(prompts, args.new, "f"), True)
        want = {f"f{r[1:]}": v for r, v in out[False].items()} if args.engine else got
        emit(tp, event="fallback", s=round(s, 1), graphs=stats["graphs"], tokens_equal=got == want,
             verdicts={k: v for k, v in kernels.report().items() if k.startswith("cuda graphs")})


def run_bench(a, args, tp) -> None:  # noqa: ANN001
    import gc

    from kvt.models import moe_decode

    gc.collect()
    torch.cuda.empty_cache()
    dev = a.input_device
    for cfg in args.bench.split(","):
        n, t = (int(x) for x in cfg.lower().split("x"))
        ds = a.new_decode_state(n, t + 2 * args.steps + 8)
        ds._set_len(list(range(n)), [t] * n)
        for s in range(n):
            ds.reserve(s, t + 2 * args.steps + 4)   # one window for every timed step
        row = {"event": "bench", "slots": n, "tokens": t, "window": ds.mode}
        kinds = ["eager", "graph"] + (["eager_loop_experts"] if args.old_experts else [])
        for kind in kinds:
            ds._set_len(list(range(n)), [t] * n)
            st = Stepper(ds, dev)
            if kind == "eager_loop_experts":
                moe_decode.install(a.model)
                orig = moe_decode.decode
                moe_decode.decode = lambda: __import__("contextlib").nullcontext()   # transformers' experts path
            fn = st.graph if kind == "graph" else st.eager
            with torch.no_grad():
                for _ in range(3):
                    fn()
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                for _ in range(args.steps):
                    fn()
                torch.cuda.synchronize(dev)
            if kind == "eager_loop_experts":
                moe_decode.decode = orig
            ms = (time.perf_counter() - t0) / args.steps * 1e3
            row[f"{kind}_ms"] = round(ms, 2)
            row[f"{kind}_tok_s"] = round(n * 1e3 / ms, 1)
        row["mem_gib"] = round(torch.cuda.max_memory_allocated(dev) / 2**30, 1)
        emit(tp, **row)
        del ds, st
        torch.cuda.empty_cache()


def main() -> None:
    from kvt.dist import tp
    from kvt.pipeline.tensor_parallel import join

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="glm4.7-flash")
    ap.add_argument("--eq", default="")
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--engine", action="store_true")
    ap.add_argument("--fused", action="store_true", help="captured steps run the fused (compiled) pieces")
    ap.add_argument("--fail-capture", action="store_true", help="engine run whose captures all raise (eager fallback)")
    ap.add_argument("--bench", default="")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--old-experts", action="store_true", help="bench also eager steps on transformers' experts path")
    args = ap.parse_args()
    from kvt.models.mla_dsa import MlaDecodeState

    MlaDecodeState.fused = args.fused
    join()
    logging.basicConfig(level=logging.INFO if tp.is_main else logging.ERROR,
                        format=f"%(asctime)s r{tp.rank} %(name)s %(levelname)s %(message)s")
    t0 = time.perf_counter()
    if "@" in args.model:   # a truncated checkpoint (test_glm.py prep5) on this one GPU, FP8 via Triton as under TP
        from test_glm import _gpu_spec

        from kvt.config.schema import SpeedConfig
        from kvt.models import registry
        from kvt.models.base import Placement
        from kvt.models.mla_dsa import triton_fp8

        a = registry.load(_gpu_spec(args.model), Placement(devices=(str(tp.device()),)), speed=SpeedConfig())
        triton_fp8(a.model)
    else:
        _spec, a = _load(args.model)
    emit(tp, event="loaded", model=args.model, world=tp.world, s=round(time.perf_counter() - t0, 1),
         mem_gib=round(torch.cuda.memory_allocated() / 2**30, 1))
    if args.eq:
        run_eq(a, args, tp)
    if args.bench:
        run_bench(a, args, tp)


if __name__ == "__main__":
    main()
