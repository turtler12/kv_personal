"""GPU check of the fast stage-1 moments (branch fast-moments) against the old path (lily 8b7c61db): the same
synthetic docs (``kvt.perf.Perf``: seeded random tokens at the recipe's context length / stride) of the same pair
through the real ``kvt.stats.capture.capture_moments`` under ``torchrun`` (TP = nproc), timed per doc.

  run OUT.pt     moments of --docs docs; rank 0 prints a RESULT JSON line (steady s/doc, every doc's gap, peak GPU /
                 host GiB per rank, the moments' layout line) and writes a fingerprint: every vector sum and G diagonal
                 whole, 2^20 seeded sample entries + the Frobenius norm of every matrix, the counts n. The script only
                 uses API that both trees have, so the SAME file runs on the old and the new checkout (PYTHONPATH).
  compare A B    per tensor: max |a - b| / max |b| over the stored entries and the Frobenius relative difference.
                 PASS = every tensor <= 1e-5 (fp32 chunk products of other GEMM blockings; the vector sums are the
                 same float64 reductions, expect 0) and equal counts.

Usage (pod)::

    cd $TREE && PYTHONPATH=$TREE $PY -m torch.distributed.run --standalone --nproc-per-node 2 \\
        $NEW/scratchpads/fast_moments/gpu_check.py run /root/fm/new.pt --pair qwen3.5-2b__qwen3.5-27b \\
        --map sup1k_s2 --docs 4 [--speed moments_device=cpu | moments_shard=false | moments_gpu_shard=true]
    $PY $NEW/scratchpads/fast_moments/gpu_check.py compare /root/fm/old.pt /root/fm/new.pt
"""

from __future__ import annotations

import argparse
import inspect
import json
import resource
import shutil
import sys
import time
import zlib
from dataclasses import fields, replace
from typing import Any

import torch

SAMPLES = 1 << 20


def _parse(v: str) -> Any:
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v)
    except ValueError:
        return v


def fingerprint(m: Any) -> dict[str, Any]:
    from kvt.stats.moments import moment_tensors

    out: dict[str, Any] = {"n": {g: gm.n for g, gm in m.groups.items()}, "t": {}}
    for name, t in moment_tensors(m.groups).items():
        t = t.detach()
        if t.ndim == 1:
            out["t"][name] = {"whole": t.cpu().clone()}
            continue
        flat = t.reshape(-1)
        gen = torch.Generator().manual_seed(zlib.crc32(name.encode()))
        idx = torch.randint(0, flat.numel(), (min(SAMPLES, flat.numel()),), generator=gen)
        rec = {"sample": flat[idx.to(flat.device)].cpu().clone(), "fro": float(t.double().norm())}
        if name.endswith(".G"):
            rec["diag"] = t.diagonal().cpu().clone()
        out["t"][name] = rec
    return out


def run(args: argparse.Namespace) -> None:
    from kvt import perf as kperf
    from kvt.config.load import load_pair
    from kvt.dist import tp
    from kvt.pipeline.tensor_parallel import join
    from kvt.stats import capture, slot_cache

    join()
    logs: list[str] = []

    def log(s: str) -> None:
        logs.append(s)
        if tp.is_main:
            print(s, flush=True)

    p = load_pair(args.pair, maps=(args.map,))
    pf = kperf.Perf(p, args.map, 2, None, log=log)
    names = {f.name for f in fields(pf.speed)}
    over = dict(kv.split("=", 1) for kv in args.speed)
    unknown = set(over) - names
    if unknown:
        raise SystemExit(f"this tree's SpeedConfig has no {sorted(unknown)}")
    pf.speed = replace(pf.speed, **{k: _parse(v) for k, v in over.items()})
    from pathlib import Path

    private = Path(args.slots) / args.tag                        # never the pipeline's slot cache
    slot_cache.root = lambda: private                            # type: ignore[assignment]
    if tp.is_main:
        shutil.rmtree(private, ignore_errors=True)               # every doc a miss: prefills timed, as a fresh pass
    tp.agree_min(0)
    stamps: list[float] = []
    real_free = capture.free_device_memory

    def free() -> None:
        real_free()
        torch.cuda.synchronize()
        stamps.append(time.perf_counter())

    capture.free_device_memory = free
    keep = "keep" in inspect.signature(capture.capture_moments).parameters
    if keep:   # new tree: the stats step's gather (rank 0's host only), not every rank's whole copy
        real_cm = capture.capture_moments
        capture.capture_moments = lambda *a, **k: real_cm(*a, **{**k, "keep": False})   # type: ignore[assignment]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    stamps.append(time.perf_counter())
    t0 = time.perf_counter()
    _ctx, out, mom, _rel = pf._stage1_context(args.docs, args.ctx)
    m = mom()
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    gaps = [b - a for a, b in zip(stamps, stamps[1:], strict=False)]
    res = {"tree": args.tag, "tp": tp.world, "rank": tp.rank, "docs": args.docs, "speed_over": over,
           "load_s": pf.load_s, "pass_s": round(total, 1), "doc_gaps_s": [round(g, 2) for g in gaps],
           "steady_s_per_doc": round(sum(gaps[1:]) / max(1, len(gaps) - 1), 2),
           "end_s": round(total - sum(gaps), 1),       # after the last doc: final gather / result
           "layout": [s for s in logs if "moment sums" in s or "blocks of" in s or "docs per add" in s],
           "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
           "peak_host_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
    print("RESULT " + json.dumps(res), flush=True)
    if m is not None and tp.is_main:
        torch.save({"result": res, **fingerprint(m)}, args.out)
        print(f"fingerprint -> {args.out}", flush=True)
    tp.agree_min(0)
    tp.shutdown()


def compare(a_path: str, b_path: str, tol: float) -> int:
    a, b = torch.load(a_path, weights_only=False), torch.load(b_path, weights_only=False)
    bad = 0
    if a["n"] != b["n"]:
        print(f"counts differ: {a['n']} vs {b['n']}")
        bad += 1
    if set(a["t"]) != set(b["t"]):
        print(f"tensor names differ: {sorted(set(a['t']) ^ set(b['t']))}")
        return 1
    for name in sorted(a["t"]):
        ra, rb = a["t"][name], b["t"][name]
        errs = {}
        for k in ("whole", "sample", "diag"):
            if k in rb:
                ref = rb[k].double()
                errs[k] = float((ra[k].double() - ref).abs().max() / ref.abs().max().clamp_min(1e-300))
        if "fro" in rb:
            errs["fro"] = abs(ra["fro"] - rb["fro"]) / max(rb["fro"], 1e-300)
        worst = max(errs.values())
        flag = "ok " if worst <= tol else "BAD"
        bad += worst > tol
        print(f"{flag} {name:28s} " + "  ".join(f"{k} {v:.2e}" for k, v in errs.items()))
    for tag, r in (("A", a["result"]), ("B", b["result"])):
        print(f"{tag} {r['tree']}: steady {r['steady_s_per_doc']} s/doc, gaps {r['doc_gaps_s']}, end {r['end_s']} s, "
              f"peak GPU {r['peak_gpu_gib']} GiB, host RSS {r['peak_host_rss_gib']} GiB (rank 0)")
    print("PASS" if not bad else f"FAIL ({bad})")
    return int(bad > 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--pair", required=True)
    r.add_argument("--map", required=True)
    r.add_argument("--docs", type=int, default=4, help="train docs (the first gap includes warm-up)")
    r.add_argument("--ctx", type=int, default=None, help="context length (default: the recipe's)")
    r.add_argument("--speed", action="append", default=[], help="SpeedConfig override key=value (repeatable)")
    r.add_argument("--tag", default="run", help="label in the RESULT line (old / new / new-host)")
    r.add_argument("--slots", default="/root/fm-slots", help="private slot-cache root (wiped per tag)")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b", help="the reference (old path)")
    c.add_argument("--tol", type=float, default=1e-5)
    args = ap.parse_args()
    if args.cmd == "run":
        run(args)
    else:
        sys.exit(compare(args.a, args.b, args.tol))


if __name__ == "__main__":
    main()
