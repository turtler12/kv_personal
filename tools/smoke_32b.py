#!/usr/bin/env python3
"""32B max-length smokes on an H200 (instructions/1013_code_DONE.md §P0.7) -- memory/time only, through the REAL code
paths, into SEPARATE dev roots (never the sweep's stores; refused unless every KVT root contains ``/smoke``).

Subcommands (each prints torch peak allocated / reserved and wall time):

  stub-maps   STUB 8B->32B maps (NOT learned; shape-faithful), registered in the dev mapper store under the generic
              ridge run config's key for k = 1, 2, 4, and the k=4 / k=2 files copied to the dev reasoning-mapper store
              as ``file:stub-<A>to<B>-k<k>``. Stub = "depth-proportional identity": target layer t reads the k source
              layers nearest c = round(t (LA-1)/(LB-1)) (c first), each target head h = source head h of layer c
              (identity), zero weight on the other k-1 layers' features, zero means. Same tensor shapes / feature
              widths as a ridge map with that k (both models have 8 KV heads x 128), so mapping cost and memory equal
              a real fit's; the numbers it produces (NLL, answers) are meaningless.
  select-k    exactly what `kvt learn --prefill 8B --decode 32B --run-config <generic ridge> --device cuda:0
              --fit-device cuda:0` runs after the statistics are freed: both models via select_k.load_pair (A on
              $KVT_PREFILL_DEVICE if set, else the same GPU), select_k.heldout_nrmse over the selection docs, then
              select_k.select_k(models=...) -- on --docs synthetic selection docs of --length tokens (random token
              ids; select_calibration_tokens is replaced for the smoke only).
  gen         kvt.reason.run (the sweep's generation path: lazy rows, StaticCache, CUDA graphs) for ONE arm on the
              --k-longest items of the benchmark by prompt length (so the prompt pad length = the benchmark's maximum,
              as in the real run, and two batches = 2 x batch items exercise the second-batch path). --arm B (native)
              or --arm xfer (A->B@file:stub-..-k4). Also prints kvt.reason.auto_batch for this device.
  distill     kvt.reason_distill.distill_traces (task KVLingo stage 2, P2) with synthetic TraceItems: --prefix mapped
              tokens + --q question tokens + --trace trace tokens, --train items (one fwd+bwd each, eff_batch =
              --train), 1 val item (TraceKL forward at step 0 and step 1).
  auto-table  kvt.reason.auto_batch for the 32B rows of the code_DONE table (gen 32B native; gen 32B + prefill 8B),
              at max_new 4096 and 8192, from every item's prompt length (CPU only; --gpu-bytes).

Example (pod; dev roots):
  export KVT_ROOT=/workspace/lambda_OT/dev1013/smoke32/kvt KVT_MAPPER_ROOT=$KVT_ROOT/mappers \\
         KVT_CACHE_ROOT=$KVT_ROOT/cache KVT_RUNCONFIG_ROOT=$KVT_ROOT/runconfigs
  python tools/smoke_32b.py stub-maps --prefill 8B --decode 32B --run-config sweeps/1013_generic_ridge.json
  python tools/smoke_32b.py select-k --prefill 8B --decode 32B --run-config sweeps/1013_generic_ridge.json --docs 3
  python tools/smoke_32b.py gen --bench longbench2_28k_think --prefill 8B --decode 32B --arm B --batch 4 \\
         --max-new 4096 --k-longest 8
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_ROOT_VARS = ("KVT_ROOT", "KVT_MAPPER_ROOT", "KVT_CACHE_ROOT")


def guard_roots() -> None:
    """Refuse to run against the sweep's real stores."""
    for var in _ROOT_VARS + ("KVT_RUNCONFIG_ROOT", "KVT_REASON_ROOT", "KVT_REASON_MAPPER_ROOT"):
        val = os.environ.get(var)
        if var in _ROOT_VARS and not val:
            raise SystemExit(f"{var} must be set (to a dev root containing '/smoke')")
        if val and "/smoke" not in val:
            raise SystemExit(f"{var}={val} does not look like a dev root (must contain '/smoke'): refusing")


def mem(dev: Any = None) -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    free, total = torch.cuda.mem_get_info(dev)
    return (f"peak alloc {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB, peak reserved "
            f"{torch.cuda.max_memory_reserved(dev) / 2**30:.1f} GiB, device used now {(total - free) / 2**30:.1f}"
            f"/{total / 2**30:.1f} GiB")


def reset_peak(dev: Any) -> None:
    import torch

    if torch.cuda.is_available() and str(dev).startswith("cuda"):
        torch.empty(1, device=dev)  # the allocator must be initialised (else "Invalid device argument")
        torch.cuda.reset_peak_memory_stats(torch.device(dev))


# ------------------------------------------------------------------------------------------------- stub maps
def stub_layers(t: int, k: int, n_src: int, n_tgt: int) -> tuple[int, ...]:
    if not 1 <= k <= n_src:
        raise ValueError(f"k={k} must be in [1, {n_src}] source layers")
    c = round(t * (n_src - 1) / max(1, n_tgt - 1))
    out = [c]
    d = 1
    while len(out) < k:
        for cand in (c + d, c - d):
            if 0 <= cand < n_src and len(out) < k:
                out.append(cand)
        d += 1
    return tuple(out)


def stub_artifact(k: int, *, n_src: int, n_tgt: int, heads: int, head_dim: int, ids: tuple[str, str, str, str]) -> Any:
    import numpy as np

    from kvt.mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    feat = k * heads * head_dim
    maps = []
    for t in range(n_tgt):
        src = stub_layers(t, k, n_src, n_tgt)
        per_kind = {}
        for kind in ("key", "value"):
            hm = []
            for h in range(heads):
                w = np.zeros((feat, head_dim), dtype=np.float32)
                w[h * head_dim:(h + 1) * head_dim, :] = np.eye(head_dim, dtype=np.float32)  # head h of layer src[0]
                hm.append(LinearHeadMap(weights=w, x_mean=np.zeros(feat, dtype=np.float32),
                                        y_mean=np.zeros(head_dim, dtype=np.float32), source_layers=src,
                                        target_layer=t, target_head=h, kind=kind))
            per_kind[kind] = tuple(hm)
        maps.append(TargetLayerMap(target_layer=t, source_layers=src, key_maps=per_kind["key"],
                                   value_maps=per_kind["value"]))
    return TransferMapArtifact(source_model_id=ids[0], source_revision=ids[1], target_model_id=ids[2],
                               target_revision=ids[3], layer_maps=tuple(maps), source_kv_heads=heads,
                               head_dim=head_dim, metadata={"method": "smoke-stub", "stub": f"depth-identity k{k}"})


def load_spec(run_config: str) -> Any:
    from kvt.runconfig import RunConfig

    return RunConfig.from_dict(json.loads(Path(run_config).read_text())).calibration_spec()


def cmd_stub_maps(a: argparse.Namespace) -> None:
    from kvt import reason as R
    from kvt import store
    from kvt.artifacts import sha256_file
    from kvt.mapper import save_mapper_artifact
    from kvt.registry import resolve

    guard_roots()
    pa, pb = resolve(a.prefill), resolve(a.decode)
    if (pa.expected_kv_heads, pa.expected_head_dim) != (pb.expected_kv_heads, pb.expected_head_dim):
        raise SystemExit("stub maps need equal KV head count / head dim")
    spec = load_spec(a.run_config)
    for k in a.ks:
        t0 = time.time()
        art = stub_artifact(k, n_src=pa.expected_layers, n_tgt=pb.expected_layers, heads=pa.expected_kv_heads,
                            head_dim=pa.expected_head_dim, ids=(pa.model_id, pa.revision, pb.model_id, pb.revision))
        kw = dict(lam=0.01, stride=spec.capture_stride, standardize=False, calib_key=spec.key(), method="ridge")
        path = store.mapper_path(a.prefill, a.decode, k=k, **kw)
        save_mapper_artifact(art, path)
        store.record(store.MapperRecord(
            prefill=a.prefill, decode=a.decode, k=k, nrmse=float("nan"), ridge_lambda=0.01,
            capture_stride=spec.capture_stride, standardize=False, calib_key=spec.key(), source_model_id=pa.model_id,
            source_revision=pa.revision, target_model_id=pb.model_id, target_revision=pb.revision, path=str(path),
            sha256=sha256_file(path), digest=art.digest(), method="ridge"))
        rpath = R.reason_mapper_path(f"stub-{a.prefill}to{a.decode}-k{k}")
        rpath.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, rpath)
        print(f"stub k={k}: {path} (+ {rpath}), {path.stat().st_size / 2**30:.2f} GiB, {time.time() - t0:.0f}s",
              flush=True)


# ------------------------------------------------------------------------------------------------- select_k
def cmd_select_k(a: argparse.Namespace) -> None:
    import torch

    import kvt.select_k as SK

    guard_roots()
    spec = load_spec(a.run_config)
    g = torch.Generator().manual_seed(0)
    docs = [torch.randint(0, a.vocab, (a.length,), generator=g).tolist() for _ in range(a.docs)]
    SK.select_calibration_tokens = lambda spec_, tok: (None, docs)  # smoke only: synthetic selection docs
    calls = {"n": 0}
    orig_capture = SK.capture_content_cache
    t_phase = time.time()

    def capture(model: Any, docs_: Any, **kw: Any) -> Any:  # per-call timestamps + memory (one per doc and model)
        calls["n"] += 1
        out = orig_capture(model, docs_, **kw)
        print(f"  capture #{calls['n']} ({type(model).__name__}, {len(docs_[0])} tok) done at "
              f"{time.time() - t_phase:.1f}s; {mem(a.device)}", flush=True)
        return out

    SK.capture_content_cache = capture
    reset_peak(a.device)
    t0 = time.time()
    models = SK.load_pair(a.prefill, a.decode, device=a.device, dtype="bfloat16")
    print(f"load_pair ({a.prefill} on {os.environ.get('KVT_PREFILL_DEVICE') or a.device}, {a.decode} on {a.device}): "
          f"{time.time() - t0:.0f}s; {mem(a.device)}", flush=True)
    from kvt import store
    from kvt.mapper import load_mapper_artifact

    kw = dict(lam=0.01, stride=spec.capture_stride, standardize=False, calib_key=spec.key(), method="ridge")
    if not a.skip_nrmse:
        # learn() hands heldout_nrmse the fitted artifacts on the host (CPU tensors)
        fitted = {k: load_mapper_artifact(store.find(a.prefill, a.decode, k=k, **kw).path, device="cpu")
                  for k in a.ks}
        t_phase = t0 = time.time()
        nr = SK.heldout_nrmse(models, docs, fitted, device=a.device, dtype="bfloat16")
        dt = time.time() - t0
        print(f"heldout_nrmse: {a.docs} docs x {a.length} tok, {dt:.0f}s ({dt / a.docs:.1f}s/doc); {nr}; "
              f"{mem(a.device)}", flush=True)
        del fitted
    sel = store.selection_path(a.prefill, a.decode, **kw)
    if sel.exists():
        sel.unlink()  # dev store only (guarded): force the per-doc boundary pass
    reset_peak(a.device)
    t_phase = t0 = time.time()
    try:
        res = SK.select_k(a.prefill, a.decode, candidates=tuple(a.ks), calibration=spec, device=a.device,
                          dtype="bfloat16", force=True, models=models)
        status = f"selected k={res['selected_k']}"
    except RuntimeError as exc:  # e.g. every stub NLL non-finite -> no valid k; memory/time still measured
        status = f"RuntimeError: {exc}"
    dt = time.time() - t0
    print(f"SELECT_K RESULT: {status}; {a.docs} docs x {a.length} tok, {dt:.0f}s ({dt / a.docs:.1f}s/doc); "
          f"{mem(a.device)}", flush=True)


# ------------------------------------------------------------------------------------------------- generation
def longest_bench(bench_name: str, model: str, n: int) -> tuple[Any, int, int]:
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401  (registers the benchmarks)
    from kvt.registry import load_tokenizer

    bench = R.REASON_BENCHES[bench_name]
    tok = load_tokenizer(model)
    items = bench.load()
    lens = {it.id: len(R.build_ids(tok, it, thinking=bench.thinking)[0]) for it in items}
    top = sorted(items, key=lambda it: -lens[it.id])[:n]
    R.REASON_BENCHES[bench_name] = dataclasses.replace(bench, load=lambda: list(top))
    return [(it, lens[it.id]) for it in top], max(lens.values()), len(items)


def big_cuda_tensors(min_bytes: int = 64 * 2**20) -> str:
    """Live CUDA tensors >= min_bytes reachable by the GC: count, GiB, shapes, and their referrers' types."""
    import gc
    from collections import Counter

    import torch

    found = []
    for o in gc.get_objects():
        try:
            if isinstance(o, torch.Tensor) and o.is_cuda and o.numel() * o.element_size() >= min_bytes:
                found.append(o)
        except Exception:  # noqa: BLE001
            continue
    if not found:
        return "none"
    shapes = Counter(tuple(t.shape) for t in found)
    refs = Counter(type(r).__name__ for t in found[:8] for r in gc.get_referrers(t) if r is not found)
    gib = sum(t.numel() * t.element_size() for t in found) / 2**30
    return f"{len(found)} tensors {gib:.1f} GiB; shapes {dict(shapes.most_common(4))}; referrers {dict(refs)}"


def wrap_generate_batch(R: Any, dev: str) -> None:
    """Diagnostic: allocated memory (and big live CUDA tensors) at entry / exit of every generate_batch call."""
    import gc

    import torch

    orig = R.generate_batch

    def wrapped(*args: Any, **kw: Any) -> Any:
        gc.collect()
        print(f"[diag] generate_batch entry: allocated {torch.cuda.memory_allocated(dev) / 2**30:.1f} GiB, reserved "
              f"{torch.cuda.memory_reserved(dev) / 2**30:.1f} GiB; big tensors: {big_cuda_tensors()}", flush=True)
        out = orig(*args, **kw)
        gc.collect()
        print(f"[diag] generate_batch exit (after gc): allocated {torch.cuda.memory_allocated(dev) / 2**30:.1f} GiB; "
              f"big tensors: {big_cuda_tensors()}", flush=True)
        return out

    R.generate_batch = wrapped


def cmd_gen(a: argparse.Namespace) -> None:
    import torch

    from kvt import reason as R

    guard_roots()
    top, pad_all, n_all = longest_bench(a.bench, a.decode, a.k_longest)
    gpu_bytes = float(torch.cuda.get_device_properties(torch.device(a.device)).total_memory)
    arm = "B" if a.arm == "B" else f"A->B@file:stub-{a.prefill}to{a.decode}-k{a.stub_k}"
    prefill_name = a.prefill if a.arm == "xfer" else None
    auto = R.auto_batch(a.decode, prefill_name, pad_to=pad_all, max_new=a.max_new, gpu_bytes=gpu_bytes)
    print(f"gen smoke {a.bench} arm {arm}: {len(top)} longest of {n_all} items (prompt tokens "
          f"{[n for _it, n in top]}), benchmark max prompt {pad_all}; device {gpu_bytes:.4g} B -> auto_batch({a.decode}, {prefill_name}, "
          f"max_new {a.max_new}) = {auto}; running batch {a.batch}", flush=True)
    if a.diag:
        wrap_generate_batch(R, a.device)
    t0 = time.time()
    R.run(a.bench, a.prefill, a.decode, [arm], examples=len(top), batch=a.batch, max_new=a.max_new, seed=0,
          device=a.device, compiled=not a.no_compile)
    print(f"GEN RESULT: OK {a.bench} {arm} batch {a.batch} max_new {a.max_new}: {time.time() - t0:.0f}s total; "
          f"{mem(a.device)}", flush=True)


# ------------------------------------------------------------------------------------------------- distill
def cmd_distill(a: argparse.Namespace) -> None:
    import torch

    from kvt import reason as R
    from kvt.mapper import load_mapper_artifact
    from kvt.reason_distill import distill_traces
    from kvt.runconfig import BaseFit, DistillStage, RunConfig
    from kvt.task_stage2 import TraceItem

    guard_roots()
    d = json.loads(Path(a.run_config).read_text())
    if d.get("learned_kind") != "DistillStage":
        raise SystemExit("--run-config must be a KVLingo (DistillStage) run config")
    # the learned-stage config only (RunConfig.from_dict would also rebuild the task corpus key -- not needed here)
    rc = RunConfig(method=d["method"], base=BaseFit(**d["base"]), learned=DistillStage(**d["learned"]),
                   ridge_lambda=d["ridge_lambda"], k_candidates=tuple(d["k_candidates"]), kv_nu=d["kv_nu"],
                   kv_center_ridge=d["kv_center_ridge"], store_tag=d["store_tag"], seed=d.get("seed"))
    cfg = rc.stage_configs()[1]
    print(f"distill smoke: run config trace_tokens {cfg.trace_tokens}, rank {cfg.distill_rank}; running --trace "
          f"{a.trace}, steps 1, eff_batch {a.train}", flush=True)
    cfg = dataclasses.replace(cfg, steps=1, eff_batch=a.train, eval_every=1, trace_tokens=a.trace)
    g = torch.Generator().manual_seed(0)

    def item(i: int) -> Any:
        ids = torch.randint(0, a.vocab, (a.prefix + a.q + a.trace,), generator=g).tolist()
        return TraceItem(id=f"syn{i}", doc_id=f"syn{i}", ids=tuple(ids), split=a.prefix, q_len=a.q, t_len=a.trace)

    train, val = [item(i) for i in range(a.train)], [item(100)]
    info = {"used": 1, "path": "synthetic", "sha256": "0" * 64, "looped": [], "mean_trace_tokens": float(a.trace)}
    base = load_mapper_artifact(str(R.reason_mapper_path(f"stub-{a.prefill}to{a.decode}-k{a.stub_k}")), device="cpu")
    reset_peak(a.device)
    t0 = time.time()
    distill_traces(a.prefill, a.decode, base, spec=None, cfg=cfg, device=a.device, dtype="bfloat16",
                   items=(train, val, {**info, "used": len(train)}, info),
                   on_check=lambda step, kl, art: print(f"  check {step} at {time.time() - t0:.0f}s: {mem(a.device)}",
                                                        flush=True))
    print(f"DISTILL RESULT: OK prefix {a.prefix} + q {a.q} + trace {a.trace}, {a.train} fwd+bwd + 2 val checks: "
          f"{time.time() - t0:.0f}s; {mem(a.device)}", flush=True)


# ------------------------------------------------------------------------------------------------- auto table
TABLE_32B = {  # instructions/1013_code_DONE.md P0.5 table: (32B native first/retry, 8B->32B first/retry)
    "zebralogic": ((32, 28), (32, 20)), "quality_d50q10_think": ((17, 13), (12, 9)),
    "contractnli_d50q10_think": ((18, 13), (13, 9)), "bamboo_paperqa_16k_think": ((12, 10), (8, 6)),
    "longhealth_test_think": ((11, 9), (7, 6)), "longbench2_28k_think": ((4, 4), (2, 2)),
}


def cmd_auto_table(a: argparse.Namespace) -> None:
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401
    from kvt.registry import load_tokenizer

    tok = load_tokenizer("32B")
    print(f"auto_batch on {a.gpu_bytes:.6g} B; table = instructions/1013_code_DONE.md (32B native | 8B->32B)")
    for name, (nat, xf) in TABLE_32B.items():
        bench = R.REASON_BENCHES[name]
        pad = max(len(R.build_ids(tok, it, thinking=bench.thinking)[0]) for it in bench.load())
        got_n = tuple(R.auto_batch("32B", None, pad_to=pad, max_new=m, gpu_bytes=a.gpu_bytes) for m in (4096, 8192))
        got_x = tuple(R.auto_batch("32B", "8B", pad_to=pad, max_new=m, gpu_bytes=a.gpu_bytes) for m in (4096, 8192))
        print(f"{name:28s} max prompt {pad:6d}: 32B native auto {got_n[0]}/{got_n[1]} (table {nat[0]}/{nat[1]}) | "
              f"8B->32B auto {got_x[0]}/{got_x[1]} (table {xf[0]}/{xf[1]})"
              f"{'' if (got_n, got_x) == (nat, xf) else '  <-- differs'}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/smoke_32b.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stub-maps")
    s.add_argument("--prefill", required=True)
    s.add_argument("--decode", required=True)
    s.add_argument("--run-config", required=True)
    s.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4])
    s = sub.add_parser("select-k")
    s.add_argument("--prefill", required=True)
    s.add_argument("--decode", required=True)
    s.add_argument("--run-config", required=True)
    s.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4])
    s.add_argument("--docs", type=int, required=True)
    s.add_argument("--length", type=int, default=32768)
    s.add_argument("--skip-nrmse", action="store_true")
    s.add_argument("--vocab", type=int, default=151000, help="synthetic token ids in [0, vocab)")
    s.add_argument("--device", default="cuda:0")
    s = sub.add_parser("gen")
    s.add_argument("--bench", required=True)
    s.add_argument("--prefill", required=True)
    s.add_argument("--decode", required=True)
    s.add_argument("--arm", choices=["B", "xfer"], required=True)
    s.add_argument("--stub-k", type=int, default=4)
    s.add_argument("--batch", type=int, required=True)
    s.add_argument("--max-new", type=int, required=True)
    s.add_argument("--k-longest", type=int, required=True)
    s.add_argument("--no-compile", action="store_true")
    s.add_argument("--diag", action="store_true", help="print allocated memory / big live CUDA tensors per batch")
    s.add_argument("--device", default="cuda:0")
    s = sub.add_parser("distill")
    s.add_argument("--prefill", required=True)
    s.add_argument("--decode", required=True)
    s.add_argument("--run-config", required=True, help="a task KVLingo run config (data=traces)")
    s.add_argument("--stub-k", type=int, default=2)
    s.add_argument("--prefix", type=int, default=28000)
    s.add_argument("--q", type=int, default=64)
    s.add_argument("--trace", type=int, default=1024)
    s.add_argument("--train", type=int, default=2)
    s.add_argument("--vocab", type=int, default=151000, help="synthetic token ids in [0, vocab)")
    s.add_argument("--device", default="cuda:0")
    s = sub.add_parser("auto-table")
    s.add_argument("--gpu-bytes", type=float, default=143771 * 2**20, help="H200: 143,771 MiB")
    a = ap.parse_args(argv)
    {"stub-maps": cmd_stub_maps, "select-k": cmd_select_k, "gen": cmd_gen, "distill": cmd_distill,
     "auto-table": cmd_auto_table}[a.cmd](a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
