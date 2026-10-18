#!/usr/bin/env python3
"""1017 receiver-size study: measured prefill cost of "1.7B prefill + map" vs the receiver's own prefill, per receiver,
with the FUSED map apply (kvt/map_fused.py, KVT_MAP_FUSED=1) through the eval path (kvt.arm.bridge_cache) -- the
receiver-generic version of tools/why_round3.py maptime (which is fixed to 1.7B -> 8B).

Per receiver M and context length T (synthetic token ids, as maptime): median of --reps (after one warm-up) of
  * 1.7B prefill (use_cache, logits_to_keep=1), * M prefill (same), * the fused map apply on 1.7B's cache;
speedup = M prefill / (1.7B prefill + fused apply). Also the map's parameters / FLOPs per token. All on one GPU
(1018: ``--source``; a receiver too big for one GPU spreads over all visible GPUs, and timing syncs every GPU).

    python tools/receiver_maptime.py --map 4B=<mapper.safetensors> --map 32B=<...> --tokens 1000 8000 --out t.json
(``--map M=rc-<hash>`` looks the mapper up in the store of pair 1.7B-to-M.)
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCE = "1.7B"


def mapper_path(decode: str, spec: str) -> str:
    if not spec.startswith("rc-"):
        return spec
    from kvt import store
    from kvt.evaluate_benchmark import _LAMBDA, _STANDARDIZE
    from kvt.reason import resolve_cfg

    method, _preset, cal = resolve_cfg(spec)
    rec = store.find(SOURCE, decode, lam=_LAMBDA, stride=cal.capture_stride, standardize=_STANDARDIZE,
                     calib_key=cal.key(), method=method, k=None)
    if rec is None:
        raise SystemExit(f"no stored mapper for {spec} ({SOURCE}->{decode})")
    return rec.path


def main(argv: list[str] | None = None) -> int:
    import torch

    from kvt.arm import bridge_cache
    from kvt.map_fused import FusedLinearMapper, clear_fused_cache, get_fused
    from kvt.mapper import load_mapper_artifact
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--map", action="append", required=True, help="M=<mapper file | rc-hash>")
    ap.add_argument("--tokens", type=int, nargs="+", default=[1000, 8000])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--source", default="1.7B", help="1018: ernie-0.3B / ministral-3B")
    a = ap.parse_args(argv)
    global SOURCE
    SOURCE = a.source
    dev = torch.device(a.device)
    torch.set_grad_enabled(False)

    def sync() -> None:  # every visible GPU (1018: a receiver spread over several GPUs); one GPU = as before
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)

    def timed(fn) -> float:
        fn()
        sync()
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            fn()
            sync()
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts)

    A = load_model(SOURCE, device=a.device, dtype="bfloat16").model.eval()
    srope = QwenRotaryAdapter(A)
    out = {"gpu": torch.cuda.get_device_name(dev), "torch": torch.__version__, "reps": a.reps, "rows": []}
    for spec in a.map:
        decode, _, ref = spec.partition("=")
        path = mapper_path(decode, ref)
        B = load_model(decode, device=a.device, dtype="bfloat16").model.eval()
        trope = QwenRotaryAdapter(B)
        art = load_mapper_artifact(path, device=a.device)
        n_par = sum(int(torch.as_tensor(h.weights).numel()) for l in art.layer_maps for h in (*l.key_maps, *l.value_maps))
        packed = get_fused(art, device=dev, dtype=torch.bfloat16)
        mode = packed.mode if isinstance(packed, FusedLinearMapper) else f"not fused: {packed}"
        for T in a.tokens:
            x = torch.tensor([list(range(1000, 1000 + T))], device=dev)
            tA = timed(lambda: A(input_ids=x, use_cache=True, logits_to_keep=1))
            tB = timed(lambda: B(input_ids=x, use_cache=True, logits_to_keep=1))
            src = A(input_ids=x, use_cache=True, logits_to_keep=1).past_key_values
            old = os.environ.get("KVT_MAP_FUSED")
            os.environ["KVT_MAP_FUSED"] = "1"
            try:
                tf = timed(lambda: bridge_cache(A, B, art, src, bridge="mapped", source_rope=srope, target_rope=trope))
            finally:
                if old is None:
                    os.environ.pop("KVT_MAP_FUSED", None)
                else:
                    os.environ["KVT_MAP_FUSED"] = old
            row = {"decode": decode, "mapper": path, "digest": art.digest(), "layers": len(art.layer_maps),
                   "params_B": round(n_par / 1e9, 4), "gflop_per_tok": round(2 * n_par / 1e9, 3), "fused_mode": mode,
                   "tokens": T, "ms_per_1k_prefill_src": 1e6 * tA / T, "ms_per_1k_prefill_recv": 1e6 * tB / T,
                   "ms_per_1k_fused_apply": 1e6 * tf / T, "speedup_prefill": tB / (tA + tf)}
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
            del src
        del B, art, packed
        clear_fused_cache()
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
