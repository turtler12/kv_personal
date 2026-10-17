#!/usr/bin/env python3
"""Native-model TTFT baselines (round-4 eval farm).

Times run_native (full prefill + 1 token's logits) for one or more models on identical
prompts (the same held-out doc selection as tools/ttft_bench.py: disjoint_docs on the
run config's calibration spec). Produces the raw/wc/ttft-3b-native.json schema per model:
{"<length>": {"native_ms_p50": ..., "all": [...]}}.

    python tools/ttft_native.py --models q25-7B q25-14B --run-config sweeps/1015_generic_kvlingo.json \
        --lengths 4096 32768 --reps 10 --warmup 3 --device cuda:3 --out ~/results/ttft-natives.json
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--lengths", nargs="+", type=int, default=[4096, 32768])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    from kvt.arm import run_native
    from kvt.calibration import disjoint_docs
    from kvt.registry import load_model, load_tokenizer
    from kvt.runconfig import RunConfig

    def _sync_all() -> None:
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)

    rc = RunConfig.from_dict(json.loads(open(args.run_config).read()))
    spec = rc.calibration_spec()
    out: dict = {"models": {}, "reps": args.reps, "device": args.device,
                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    for name in args.models:
        tok = load_tokenizer(name)
        model = load_model(name, device=args.device, dtype="bfloat16")  # KVT_SHARD reroutes
        entry: dict = {}
        for length in args.lengths:
            docs = disjoint_docs(spec, tok, n_train=0, n_heldout=3, length=length + 8,
                                 draw_length=0, overlap="allow", heldout_first=True)[1]
            prompt = torch.tensor([docs[0][:length]])
            times = []
            for rep in range(args.warmup + args.reps):
                _sync_all(); t0 = time.perf_counter()
                run_native(model.model, prompt)
                _sync_all(); t1 = time.perf_counter()
                if rep >= args.warmup:
                    times.append((t1 - t0) * 1e3)
            entry[str(length)] = {"native_ms_p50": st.median(times), "all": times}
            print(f"[ttft-native] {name} L={length}: {st.median(times):.0f} ms", flush=True)
        out["models"][name] = entry
        del model
        torch.cuda.empty_cache()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[ttft-native] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
