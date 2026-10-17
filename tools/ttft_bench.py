#!/usr/bin/env python3
"""TTFT timing for the 72B source sweep (1015 plan, tier 3).

Measures, per context length, CUDA-synced wall time of:
  native : B prefills the full prompt and emits 1 token's logits.
  transfer: A prefills -> RoPE strip -> map -> B RoPE apply -> B decodes 1 token.
            Source prefill is INCLUDED (CLAUDE.md rule 6: end-to-end vs the bigger model).
Also reports the mapping phase alone. Equal B hardware for both arms (same loaded instance).

--anchor-m (round 2 coordinator extras): additionally time the anchor-tail recompute arm.
For each m > 0, A prefills + maps only positions [0, L-m); B then natively recomputes the
last m context tokens ON TOP of the mapped cache and decodes 1 token (one run_on_prefix call
with m+1 tail tokens) -- exactly anchor_eval.py / evaluate-benchmark --native-window semantics,
timed end to end. m=0 is the plain transfer arm (identical path to the historical bench) and
serves as the in-run control.

    python tools/ttft_bench.py --prefill q25-1.5B --decode q25-72B \
        --run-config sweeps/1015_generic_kvlingo.json --lengths 4096 32768 \
        --reps 10 --warmup 3 --device cuda:3 --out ~/results/ttft-1.5b.json

Prompts: the longest held-out FineWeb docs (identical token sequences for both arms and
all sources at a given length).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _sync_all() -> None:
    import torch

    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--lengths", nargs="+", type=int, default=[4096, 32768])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--anchor-m", nargs="*", type=int, default=[0],
                    help="anchor-tail sizes m; B natively recomputes the last m context tokens "
                         "on top of the mapped cache (0 = plain transfer control)")
    ap.add_argument("--phases", action="store_true",
                    help="per-phase p50 breakdown (A_prefill / transfer / strip / map / reapply / "
                         "per_layer_moves / B_decode) via kvt.timing.PhaseTimer; phase syncs add a "
                         "few ms, so e2e numbers for the frontier come from runs WITHOUT --phases")
    ap.add_argument("--skip-native", action="store_true",
                    help="skip the native-B timing arm (reuse historical numbers)")
    ap.add_argument("--mapper-path", default=None,
                    help="explicit mapper artifact path (bypasses the store selection lookup). "
                         "Round-4 early-TTFT use: time the stage-1-only base from _base_cache/ "
                         "(identical map FLOPs to the folded stage-2 mapper) before the fit finishes.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    from kvt import store
    from kvt.arm import bridged_prefix_cache, run_on_prefix, run_native
    from kvt.mapper import load_mapper_artifact
    from kvt.calibration import disjoint_docs
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model, load_tokenizer
    from kvt.runconfig import RunConfig
    from kvt.timing import PhaseTimer

    rc = RunConfig.from_dict(json.loads(open(args.run_config).read()))
    spec = rc.calibration_spec()
    if args.mapper_path:
        mapper = Path(args.mapper_path)
        if not mapper.exists():
            raise SystemExit(f"--mapper-path {mapper} does not exist")
        k = None  # read off the artifact below; the run config only supplies the calibration docs
    else:
        sel = store.selection_path(args.prefill, args.decode, lam=rc.ridge_lambda,
                                   stride=spec.capture_stride, standardize=False,
                                   calib_key=spec.key(), method=rc.method)
        k = json.loads(sel.read_text())["selected_k"]
        mapper = store.mapper_path(args.prefill, args.decode, k=k, lam=rc.ridge_lambda,
                                   stride=spec.capture_stride, standardize=False,
                                   calib_key=spec.key(), method=rc.method)
    artifact = load_mapper_artifact(mapper, device=args.device)
    if k is None:
        k = len(artifact.layer_maps[0].source_layers)

    tok = load_tokenizer(args.prefill)
    A = load_model(args.prefill, device=args.device, dtype="bfloat16")
    B = load_model(args.decode, device=args.device, dtype="bfloat16")  # KVT_SHARD reroutes
    rope_a, rope_b = QwenRotaryAdapter(A.model), QwenRotaryAdapter(B.model)
    one = torch.tensor([[tok.encode("?")[0]]])

    out = {"prefill": args.prefill, "decode": args.decode, "method": rc.method, "k": k,
           "run_hash": rc.run_hash(), "reps": args.reps, "lengths": {},
           "mapper_path": str(mapper),
           "packed": os.environ.get("KVT_PACKED", "1") != "0",
           "map_fp32": os.environ.get("KVT_MAP_FP32") == "1"}
    timer = PhaseTimer(synchronize=_sync_all) if args.phases else None
    for length in args.lengths:
        docs = disjoint_docs(spec, tok, n_train=0, n_heldout=3, length=length + 8,
                             draw_length=0, overlap="allow", heldout_first=True)[1]
        prompt = torch.tensor([docs[0][:length]])
        entry: dict = {"anchor": {}}
        if not args.skip_native:
            natives = []
            for rep in range(args.warmup + args.reps):
                _sync_all(); t0 = time.perf_counter()
                run_native(B.model, prompt)
                _sync_all(); t1 = time.perf_counter()
                if rep >= args.warmup:
                    natives.append((t1 - t0) * 1e3)
            entry["native_ms_p50"] = st.median(natives)
            entry["native_ms_all"] = natives
        for m in args.anchor_m:
            if not 0 <= m < length:
                raise SystemExit(f"--anchor-m {m} must satisfy 0 <= m < length {length}")
            prefix, tail = prompt[:, : length - m], prompt[:, length - m :]
            tail = torch.cat([tail, one], dim=1)  # m recomputed ctx tokens + 1 question token on B
            transfers, maps, phase_reps = [], [], []
            for rep in range(args.warmup + args.reps):
                if timer is not None:
                    timer.reset()
                _sync_all(); t0 = time.perf_counter()
                cache = bridged_prefix_cache(A.model, B.model, artifact, prefix, bridge="mapped",
                                             source_rope=rope_a, target_rope=rope_b, timer=timer)
                _sync_all(); t_mapped = time.perf_counter()
                if timer is not None:
                    with timer.phase("B_decode"):
                        run_on_prefix(B.model, tail, cache)
                else:
                    run_on_prefix(B.model, tail, cache)
                _sync_all(); t2 = time.perf_counter()
                if rep >= args.warmup:
                    transfers.append((t2 - t0) * 1e3)
                    maps.append((t_mapped - t0) * 1e3)
                    if timer is not None:
                        phase_reps.append(timer.snapshot())
                del cache
            arm = {
                "transfer_ms_p50": st.median(transfers), "transfer_ms_all": transfers,
                "prefill_plus_map_ms_p50": st.median(maps),
            }
            if phase_reps:
                names = sorted({name for rep_totals in phase_reps for name in rep_totals})
                arm["phases_ms_p50"] = {
                    name: st.median([rep_totals.get(name, 0.0) for rep_totals in phase_reps])
                    for name in names
                }
                arm["phases_ms_all"] = phase_reps
                breakdown = " ".join(f"{n} {v:.0f}" for n, v in arm["phases_ms_p50"].items())
                print(f"[ttft]   phases p50 (ms): {breakdown}", flush=True)
            if "native_ms_p50" in entry:
                arm["speedup_p50"] = entry["native_ms_p50"] / arm["transfer_ms_p50"]
            entry["anchor"][str(m)] = arm
            if m == 0:  # keep the historical flat schema for the plain arm
                entry.update({k: v for k, v in arm.items()})
            native_txt = f"native {entry['native_ms_p50']:.0f} ms, " if "native_ms_p50" in entry else ""
            speed_txt = f", speedup x{arm['speedup_p50']:.2f}" if "speedup_p50" in arm else ""
            print(f"[ttft] {args.prefill}->{args.decode} L={length} m={m}: {native_txt}"
                  f"transfer {arm['transfer_ms_p50']:.0f} ms{speed_txt}", flush=True)
        out["lengths"][str(length)] = entry

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[ttft] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
