"""Decode-step profile of a (tensor-parallel) GQA receiver: where one graphed decode step's GPU time goes. Not a pytest
module: a scratch script for the round-7 perf scout, run on a GPU pod under ``torchrun`` (or plain ``python`` for TP1 /
``--layer-split``), every rank in lockstep, rank 0 printing JSON.

Protocol: load ``--model`` head-sharded (``tests/tp/gpu_validate._load``), open a paged decode state of ``--rows``
slots (every slot's pages taken up front), fill each slot with a ``--prompt-len`` random-token prompt, then

* ``step``: the step + a greedy draw (argmax, broadcast from rank 0, fed back) captured as ONE CUDA graph exactly as
  the engine captures it (thread-local capture under TP), ``--blocks`` blocks of ``--steps`` replays, ms / step by CUDA
  events per block (eager steps when the state is not graphable, e.g. the layer split);
* ``profile``: ``--prof-steps`` replays under ``torch.profiler`` (CUPTI sees the kernels inside graph replays); GPU time
  per step by kernel class (GEMM, NCCL, attention, element-wise / other) and the top kernels;
* ``allreduce``: the all-reduces of one step alone (2 per layer of ``[rows, hidden]`` bf16) captured in a graph, ms /
  step, so the communication share is known without the profiler;
* ``--symm``: the same step re-captured with each listed torch symmetric-memory all-reduce patched into
  ``kvt.dist.group._all_reduce_`` (decode-sized messages; NCCL for larger ones), then NCCL again as a drift check.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch
from torch import Tensor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_validate import _engine_run, _load, _requests  # noqa: E402, I001

CLASSES = (("nccl", re.compile(r"nccl|allreduce|cross_device|one_shot|two_shot|multimem", re.I)),
           ("gemm", re.compile(r"gemm|nvjet|cutlass|sm90_|sm100_|xmma|cublas|splitk|gemv", re.I)),
           ("attention", re.compile(r"_decode|paged|attn|flash|_merge|split_kv", re.I)),
           ("sampling", re.compile(r"topk|argmax|sort|radix|cumsum|softmax", re.I)))


def _cls(name: str) -> str:
    return next((c for c, rx in CLASSES if rx.search(name)), "other")


def _timed(fn, n: int) -> float:  # noqa: ANN001
    """ms per call of ``fn`` over ``n`` calls (CUDA events, after a synchronize)."""
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n


def _symm_all_reduce(kind: str, max_numel: int, dtype: torch.dtype, dev: torch.device,
                     nccl: Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]:
    """An in-place SUM all-reduce through torch's symmetric-memory kernel ``kind`` over the world group (copy into a
    symmetric buffer, reduce, copy back) for contiguous ``dtype`` tensors of at most ``max_numel`` elements; NCCL
    (``nccl``) otherwise (prefill-sized messages)."""
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    name = dist.group.WORLD.group_name
    symm_mem.enable_symm_mem_for_group(name)
    buf = symm_mem.empty(max_numel, dtype=dtype, device=dev)
    symm_mem.rendezvous(buf, name)
    ops = torch.ops.symm_mem

    @torch.compiler.disable
    def all_reduce_(t: Tensor) -> Tensor:
        n = t.numel()
        if n > max_numel or t.dtype != dtype or not t.is_contiguous():
            return nccl(t)
        v = buf[:n]
        v.copy_(t.view(-1))
        if kind == "one_shot":
            t.view(-1).copy_(ops.one_shot_all_reduce(v, "sum", name))
        else:
            (ops.two_shot_all_reduce_ if kind == "two_shot" else ops.multimem_all_reduce_)(v, "sum", name)
            t.view(-1).copy_(v)
        return t

    return all_reduce_


class _One:
    """``get_llama_4_attn_scale``'s value when beta is 0: ``.to(dtype)`` gives the int 1 (``q * 1``, no scale chain)."""

    def to(self, *_: object, **__: object) -> int:
        return 1


def _patch(name: str, a, tp) -> None:  # noqa: ANN001
    """Measurement-only patches (``--patches``): ``noscale`` = skip Ministral3's per-layer Llama-4 query-scale chain
    when its beta is 0 (scale = 1 + 0 * log(...) = 1 exactly); ``vocab`` = a vocab-parallel ``lm_head`` (rank r holds
    vocab rows r / world, the logits all-gathered on the last dim)."""
    import sys as _sys

    if name == "noscale":
        mod = _sys.modules[type(a.model).__module__]
        beta = a.model.config.get_text_config().rope_parameters.get("llama_4_scaling_beta")
        orig = mod.get_llama_4_attn_scale
        mod.get_llama_4_attn_scale = lambda pos, b, m: _One() if not b else orig(pos, b, m)
        if tp.is_main:
            print(f"patch noscale: beta {beta}", flush=True)
    elif name == "vocab":
        from kvt.dist.shard import ColumnParallelLinear

        head = a.model.lm_head
        v = head.weight.shape[0]
        per = v // tp.world
        a.model.lm_head = ColumnParallelLinear.from_linear(head, slice(tp.rank * per, (tp.rank + 1) * per),
                                                           gather_output=True, copy_input=False)
        del head
        torch.cuda.empty_cache()
    else:
        raise ValueError(name)


def _engine(args: argparse.Namespace, a, rows: list[list[int]], tp) -> None:  # noqa: ANN001
    """``--engine``: the real ``PaddedEngine`` (greedy, stop ids off, every row its full budget), ms per decode step
    = the wall-time difference of ``--engine`` new-token budgets (prefill cancels), per all-reduce variant; then
    exit. Rank 0 prints ``ENGINE`` JSON (greedy tokens of each variant compared with NCCL's)."""
    from kvt.dist import group as grp

    n1, n2 = (int(x) for x in args.engine.split(","))
    nccl = grp._all_reduce_
    out: dict[str, dict] = {}
    ref = None
    kinds = ["nccl", *[k for k in args.symm.split(",") if k], *[f"+{k}" for k in args.patches.split(",") if k]]
    for kind in kinds:
        if kind.startswith("+"):
            _patch(kind[1:], a, tp)
        elif kind != "nccl":
            hidden = a.model.config.get_text_config().hidden_size
            grp._all_reduce_ = _symm_all_reduce(kind, 256 * hidden, a.dtype, torch.device(a.input_device), nccl)
        _engine_run(a, _requests(rows, 16, "w"), "auto")
        walls = {}
        for n in (n1, n2, n1, n2):
            got, wall, stats = _engine_run(a, _requests(rows, n, "d"), "auto")
            walls.setdefault(n, []).append(wall)
            if n == n2:
                toks = [got[f"d{i}"] for i in range(len(rows))]
        ms = (min(walls[n2]) - min(walls[n1])) * 1e3 / (n2 - n1)
        ref = toks if ref is None else ref
        out[kind] = {"walls": {k: [round(w, 3) for w in v] for k, v in walls.items()}, "ms_per_step": round(ms, 3),
                     "decode_tok_per_s": round(len(rows) * 1e3 / ms, 1), "graphs": stats["graphs"],
                     "greedy_rows_identical_to_nccl": sum(t == r for t, r in zip(toks, ref, strict=True))}
        if not kind.startswith("+"):
            grp._all_reduce_ = nccl
    if tp.is_main:
        print("ENGINE " + json.dumps({"model": args.model, "tp": tp.world, "rows": len(rows), "budgets": [n1, n2],
                                      "variants": out}), flush=True)
    torch.cuda.synchronize()
    sys.stdout.flush()
    os._exit(0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--prof-steps", type=int, default=8)
    ap.add_argument("--layer-split", action="store_true")
    ap.add_argument("--no-graph", action="store_true", help="eager steps even when the state is graphable")
    ap.add_argument("--trace", help="rank 0 writes a chrome trace here")
    ap.add_argument("--patches", default="", help="cumulative measurement-only patches after the base timing "
                    "(comma list of noscale, vocab): each re-captured and timed, last-token logits compared (with "
                    "--engine: engine timings and greedy tokens vs NCCL)")
    ap.add_argument("--engine", help="N1,N2: time the real engine at these new-token budgets instead (then exit)")
    ap.add_argument("--blocks", type=int, default=3, help="timed blocks of --steps steps per variant")
    ap.add_argument("--symm", default="", help="also time the step with these torch symmetric-memory all-reduces "
                    "patched in (comma list of one_shot, two_shot, multimem)")
    args = ap.parse_args()

    from kvt.dist import tp
    from kvt.pipeline.tensor_parallel import join

    join()
    t0 = time.perf_counter()
    spec, a = _load(args.model, layer_split=args.layer_split)
    load_s = time.perf_counter() - t0
    a.prepare_decode()
    dev = torch.device(a.input_device)
    g = torch.Generator().manual_seed(0)
    hi = min(len(a.tok), 100_000)
    prompts = [torch.randint(1000, hi, (args.prompt_len,), generator=g) for _ in range(args.rows)]
    if args.engine:
        _engine(args, a, [p.tolist() for p in prompts], tp)
    n_var = 2 + len([k for k in args.symm.split(",") if k]) + len([k for k in args.patches.split(",") if k])
    budget = n_var * ((args.blocks + 1) * args.steps + 8) + args.prof_steps + 64
    state = a.new_decode_state(args.rows, args.prompt_len + budget)
    t1 = time.perf_counter()
    with torch.inference_mode():
        state.fill(list(range(args.rows)), prompts)
    torch.cuda.synchronize()
    fill_s = time.perf_counter() - t1
    ids = torch.zeros(args.rows, dtype=torch.long, device=dev)
    act = torch.ones(args.rows, dtype=torch.bool, device=dev)

    def step() -> None:
        logits = state.step(ids, act)
        tok = logits.argmax(-1)
        if tp.world > 1:
            tok = tp.broadcast(tok.contiguous())
        ids.copy_(tok)

    graph = state.graphable and not args.no_graph
    hidden = a.model.config.get_text_config().hidden_size
    n_layers = len(a.decoder_layers())

    def capture() -> Callable[[], None]:
        """The step (+ draw) as one CUDA graph, captured as the engine does; eager ``step`` when not graphable."""
        if not graph:
            return step
        state.prepare()
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side), torch.inference_mode():
            state.step(ids, torch.zeros_like(act))   # warm-up on inactive slots (the engine's protocol)
        torch.cuda.current_stream(dev).wait_stream(side)
        cg = torch.cuda.CUDAGraph()
        mode = {"capture_error_mode": "thread_local"} if tp.world > 1 else {}
        with torch.inference_mode(), torch.cuda.graph(cg, **mode):
            step()
        return cg.replay

    def blocks(run: Callable[[], None]) -> list[float]:
        """ms / step of ``args.blocks`` blocks of ``args.steps`` steps (min = least disturbed)."""
        with torch.inference_mode():
            for _ in range(3):
                run()
            return [round(_timed(run, args.steps), 3) for _ in range(args.blocks)]

    def ar_only() -> float:
        """ms of one step's all-reduces alone (2 per layer, [rows, hidden]), graphed back to back."""
        x = torch.randn(args.rows, 1, hidden, dtype=a.dtype, device=dev)
        for _ in range(3):
            tp.all_reduce(x)
        ag = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(ag, capture_error_mode="thread_local"):
            for _ in range(2 * n_layers):
                tp.all_reduce(x)
        ag.replay()
        return _timed(ag.replay, 10)

    t1 = time.perf_counter()
    run = capture()
    torch.cuda.synchronize()
    capture_s = time.perf_counter() - t1
    variants: dict[str, dict] = {"nccl": {"ms_blocks": blocks(run)}}
    if tp.world > 1:
        variants["nccl"]["ar_only_ms"] = round(ar_only(), 3)
    prof_rows: list[tuple[str, float, int]] = []
    if args.prof_steps:
        from torch.profiler import ProfilerActivity, profile

        with torch.inference_mode(), profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(args.prof_steps):
                run()
            torch.cuda.synchronize()
        for e in prof.key_averages():
            dt = getattr(e, "device_time_total", 0) or getattr(e, "cuda_time_total", 0)
            if dt and e.device_type == torch.autograd.DeviceType.CUDA:
                prof_rows.append((e.key, dt / 1e3 / args.prof_steps, e.count // args.prof_steps))
        if tp.is_main and args.trace:
            prof.export_chrome_trace(args.trace)
    if tp.world > 1 and args.symm:
        from kvt.dist import group as grp

        nccl = grp._all_reduce_
        for kind in args.symm.split(","):
            grp._all_reduce_ = _symm_all_reduce(kind, args.rows * hidden, a.dtype, dev, nccl)
            del run
            torch.cuda.synchronize()
            run = capture()
            variants[kind] = {"ms_blocks": blocks(run), "ar_only_ms": round(ar_only(), 3)}
            grp._all_reduce_ = nccl
        run = capture()
        variants["nccl_again"] = {"ms_blocks": blocks(run)}
    if args.patches:
        probe = prompts[0][None]

        def last_logits() -> Tensor:
            with torch.inference_mode():
                out = a.forward(probe, a.new_cache(), position_ids=torch.arange(probe.shape[1]))
            return out.logits[0, -1].float()

        base = last_logits()
        done = []
        for name in args.patches.split(","):
            _patch(name, a, tp)
            done.append(name)
            del run
            torch.cuda.synchronize()
            run = capture()
            diff = (last_logits() - base).abs().max().item()
            variants["+".join(done)] = {"ms_blocks": blocks(run), "logits_maxdiff_vs_base": diff}
    by_cls: dict[str, float] = collections.defaultdict(float)
    for k, ms, _ in prof_rows:
        by_cls[_cls(k)] += ms
    res = {"model": args.model, "tp": tp.world, "layer_split": args.layer_split, "rows": args.rows,
           "prompt_len": args.prompt_len, "graph": graph, "load_s": round(load_s, 1),
           "fill_s": round(fill_s, 3), "first_capture_s": round(capture_s, 3),
           "variants": {k: v | {"tok_per_s": round(args.rows * 1e3 / min(v["ms_blocks"]), 1)} for k, v in variants.items()},
           "gpu_ms_per_step_by_class": {k: round(v, 3) for k, v in sorted(by_cls.items(), key=lambda kv: -kv[1])},
           "gpu_ms_per_step_total": round(sum(by_cls.values()), 3),
           "weights_gib_local": round(sum(p.numel() * p.element_size() for p in a.model.parameters()) / 2**30, 2),
           "top": [(k[:110], round(ms, 3), n, _cls(k)) for k, ms, n in sorted(prof_rows, key=lambda r: -r[1])[:25]]}
    if tp.is_main:
        print("RESULT " + json.dumps(res), flush=True)
    torch.cuda.synchronize()
    sys.stdout.flush()
    os._exit(0)   # destroying the NCCL group with live captured graphs hangs at exit


if __name__ == "__main__":
    main()
