#!/usr/bin/env python3
"""1015 latency (instructions/1015_finetune_vs_transfer.md §6 + §11.6): ONE engine for every arm = kvt.reason's
generation path on one GPU.

Measured (GPU, ``measure``), per decode kind -- ``native:<model>`` (1.7B: A, every fine-tuned 1.7B and LoRA arm; 4B; 8B)
and ``transfer:<cfg>`` (1.7B prefill + the map + 8B):
  * TTFT per eval item at batch 1 = the first token of kvt.reason's ``start``: prefill of the context span (transfer:
    1.7B prefill + ``kvt.arm.bridged_prefix_cache`` = map application + cache move into the 8B), then the question tail
    on it, then the first token's pick; CUDA-synchronized wall time, after warm-up items.
  * decode step time at batch 1 on a grid of static-cache lengths (kvt.reason.generate: compiled CUDA-graph forward,
    StaticCache, one slot, greedy, no stop token, 128 steps; the second run of each shape is timed) -> ms/token as a
    function of the cache length; and throughput at batch 16 (16 slots, cache = 4,096 + 1,024) with the peak memory.
Per-arm latency (``tools/ft1015/report.py``): total(item) = TTFT(kind, item) + gen_tokens(arm, item) x step_ms(model,
cache length = prompt + gen tokens), gen_tokens = the arm's own merged (first pass / retry) output length averaged over
its k samples (a single pass with the 4,096 cap; the wasted out-of-budget first pass is not charged -- same rule for
every arm).

    python tools/ft1015/latency.py measure --bench deveval --kinds native:1.7B native:4B native:8B \\
        transfer:rc-90962817986b --out /root/ft1015/latency_deveval.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

GRID = (1024, 2048, 4096, 8192, 16384, 32768)
STEPS = 128


def load_transfer(prefill: str, decode: str, cfg: str, device: str) -> Any:
    from kvt import store
    from kvt.evaluate_benchmark import _LAMBDA, _STANDARDIZE
    from kvt.mapper import load_mapper_artifact
    from kvt.reason import resolve_cfg

    method, _preset, spec = resolve_cfg(cfg)
    rec = store.find(prefill, decode, lam=_LAMBDA, stride=spec.capture_stride, standardize=_STANDARDIZE,
                     calib_key=spec.key(), method=method, k=None)
    if rec is None:
        raise SystemExit(f"no stored mapper for {cfg}")
    return load_mapper_artifact(rec.path, device=device), rec.digest


def measure(a: argparse.Namespace) -> int:
    import torch

    import kvt.reason_benches  # noqa: F401
    from kvt import arm as arm_mod
    from kvt import reason as R
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model

    dev = torch.device(a.device)
    items = R.REASON_BENCHES[a.bench].load()[:a.examples]
    out: dict[str, Any] = {"bench": a.bench, "gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__,
                           "date": time.strftime("%Y-%m-%d %H:%M:%S"), "kinds": {}}
    if Path(a.out).exists():
        out = json.loads(Path(a.out).read_text())
    models: dict[str, Any] = {}

    def get(name: str) -> tuple[Any, Any, Any]:
        if name not in models:
            b = load_model(name, device=a.device, dtype="bfloat16")
            models[name] = (b.model.eval(), b.tokenizer, QwenRotaryAdapter(b.model))
        return models[name]

    def sync() -> None:
        torch.cuda.synchronize(dev)

    for kind in a.kinds:
        if kind in out["kinds"] and not a.force:
            print(f"[latency] {kind}: already measured", flush=True)
            continue
        typ, name = kind.split(":", 1)
        for k in list(models):  # only this kind's models resident
            if (typ == "native" and k != name) or (typ == "transfer" and k not in (a.prefill, a.decode)):
                R._COMPILED.pop(id(models.pop(k)[0]), None)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        gen_name = name if typ == "native" else a.decode
        gm, tok, trope = get(gen_name)
        art = digest = None
        if typ == "transfer":
            pm, _ptok, srope = get(a.prefill)
            art, digest = load_transfer(a.prefill, a.decode, name, a.device)
        resident_gb = torch.cuda.memory_allocated(dev) / 1e9

        def first_token(ids: list[int], split: int) -> float:
            sync()
            t0 = time.perf_counter()
            t = torch.tensor([ids[:split]], dtype=torch.long)
            if typ == "transfer":
                c = arm_mod.bridged_prefix_cache(pm, gm, art, t, bridge="mapped", source_rope=srope, target_rope=trope)
            else:
                c = arm_mod.native_prefix_cache(gm, t)
            res = arm_mod.run_on_prefix(gm, torch.tensor([ids[split:]], dtype=torch.long), c)
            _tok = int(res.logits[0].reshape(-1).float().argmax())
            sync()
            return (time.perf_counter() - t0) * 1000

        prepared = [(it, *R.build_ids(tok, it, thinking=False)) for it in items]
        for it, ids, split in prepared[:a.warmup]:
            first_token(ids, split)
        ttft = {}
        t_all = time.time()
        for it, ids, split in prepared:
            ttft[it.id] = {"ms": first_token(ids, split), "prompt_tokens": len(ids), "context_tokens": split}
        print(f"[latency] {kind}: TTFT over {len(ttft)} items in {time.time() - t_all:.0f}s; median "
              f"{sorted(v['ms'] for v in ttft.values())[len(ttft) // 2]:.1f} ms", flush=True)
        # decode step time (batch 1) on a cache-length grid, and batch-16 throughput: the generation engine itself
        stop: set[int] = set()
        ex_ids = prepared[0][1]

        def step_ms(slots: int, length: int, n_steps: int) -> tuple[float, float]:
            prompt = (ex_ids * (length // len(ex_ids) + 1))[:length]

            def start(p: list[int] = prompt) -> tuple[Any, Any]:
                c = arm_mod.native_prefix_cache(gm, torch.tensor([p[:-1]], dtype=torch.long))
                res = arm_mod.run_on_prefix(gm, torch.tensor([p[-1:]], dtype=torch.long), c)
                return res.logits[0], res.cache

            clen = R.cache_len(length, n_steps)
            best = None
            for _rep in range(2):  # the first run compiles the CUDA graph of this shape
                jobs = [R.GenJob(key=j, seed=j, length=length, budget=n_steps, start=start) for j in range(slots)]
                torch.cuda.reset_peak_memory_stats(dev)
                stt = R.generate(gm, iter(jobs), slots=slots, cache_len=clen, stop_ids=stop, on_done=lambda *x: None,
                                 greedy=True, compiled=True, label=f"latency {kind}", stop_loops=False)
                dec = (stt["wall_s"] - stt["prefill_s"]) * 1000 / max(1, stt["steps"])
                best = dec if best is None else min(best, dec)
            return best, torch.cuda.max_memory_allocated(dev) / 1e9

        grid = {}
        for length in (GRID if typ == "native" else ()):  # transfer decodes on the 8B: its grid = native:8B's
            if length + STEPS > R.CONTEXT_CAP + 1024:
                continue
            ms, _peak = step_ms(1, length, STEPS)
            grid[str(length)] = ms
            print(f"[latency] {kind}: decode batch 1 at cache {length}: {ms:.2f} ms/token", flush=True)
        ms16, peak16 = step_ms(16, 4096, 256)
        out["kinds"][kind] = {
            "decode_model": gen_name, "prefill_model": a.prefill if typ == "transfer" else gen_name,
            "mapper_digest": digest, "resident_weights_gb": resident_gb, "ttft": ttft,
            "decode_step_ms_batch1": grid, "decode_batch16": {"cache_prompt": 4096, "steps": 256, "ms_per_step": ms16,
                                                              "tokens_per_s": 16 * 1000 / ms16, "peak_gb": peak16}}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"[latency] {kind}: batch 16 {16 * 1000 / ms16:.0f} tok/s, peak {peak16:.1f} GB; wrote {a.out}",
              flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/ft1015/latency.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--bench", required=True)
    m.add_argument("--kinds", nargs="+", required=True, help="native:<model> | transfer:<cfg>")
    m.add_argument("--prefill", default="1.7B")
    m.add_argument("--decode", default="8B")
    m.add_argument("--examples", type=int, default=100000)
    m.add_argument("--warmup", type=int, default=5)
    m.add_argument("--device", default="cuda:0")
    m.add_argument("--out", required=True)
    m.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    return measure(a)


if __name__ == "__main__":
    raise SystemExit(main())
