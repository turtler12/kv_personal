#!/usr/bin/env python3
"""Long-context ladder for YaRN-extended KV transfer (16k -> 128k).

Same quantities as tools/kl_ladder.py + tools/ttft_bench.py, at prefix lengths past 32k:
per length, N held-out docs (concatenated deterministically when no single doc is long
enough -- documented deviation, same token streams for every arm/source), A prefills,
the FITTED map (from the repo store) bridges, B decodes `cont` tokens:
  - full-vocab KL(B native || mapped)  [quality proxy, comparable to the 32k ladders]
  - needle check: a key fact planted at depth 10%/50%/90% of the prefix; B must decode it
    (greedy) from the mapped cache [direct long-range retrieval signal]
  - end-to-end TTFT p50 (A prefill + map + B 1-token decode) vs B native prefill.
Set KVT_YARN=factor=4 (and matching KVT_SHARD) in the environment; this script records it.

  python tools/long_ladder.py --prefill q25-7B --decode q25-72B \
      --run-config sweeps/1015v_nu4.json --lengths 16384 32768 65536 98304 126976 \
      --cont 128 --docs 6 --reps 3 --device cuda:3 --out ~/results/yarn-7b-nu4.json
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

NEEDLE_FACT = "The access code for the vault in Zurich is {}."
NEEDLE_Q = "\n\nQuestion: What is the access code for the vault in Zurich? Answer: The access code for the vault in Zurich is"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--lengths", nargs="+", type=int, required=True)
    ap.add_argument("--cont", type=int, default=128)
    ap.add_argument("--docs", type=int, default=6)
    ap.add_argument("--reps", type=int, default=3, help="TTFT reps (after 1 warmup)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    from kvt import store
    from kvt.arm import bridged_prefix_cache, run_native
    from kvt.calibration import disjoint_docs
    from kvt.decode import decode_boundary
    from kvt.mapper import load_mapper_artifact
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model, load_tokenizer
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(open(args.run_config).read()))
    spec = rc.calibration_spec()
    sel = store.selection_path(args.prefill, args.decode, lam=rc.ridge_lambda,
                               stride=spec.capture_stride, standardize=False,
                               calib_key=spec.key(), method=rc.method)
    k = json.loads(sel.read_text())["selected_k"]
    mp = store.mapper_path(args.prefill, args.decode, k=k, lam=rc.ridge_lambda,
                           stride=spec.capture_stride, standardize=False,
                           calib_key=spec.key(), method=rc.method)
    artifact = load_mapper_artifact(mp, device=args.device)

    tok = load_tokenizer(args.prefill)
    A = load_model(args.prefill, device=args.device, dtype="bfloat16", local_files_only=True)
    B = load_model(args.decode, device=args.device, dtype="bfloat16", local_files_only=True)
    rope_a, rope_b = QwenRotaryAdapter(A.model), QwenRotaryAdapter(B.model)
    bdev = next(B.model.parameters()).device

    # one deterministic long token pool: held-out docs at 32k, concatenated
    pool_docs = disjoint_docs(spec, tok, n_train=0, n_heldout=24, length=32768,
                              draw_length=0, overlap="allow", heldout_first=True)[1]
    pool = [t for doc in pool_docs for t in doc]
    print(f"[long_ladder] pool {len(pool)} tokens from {len(pool_docs)} held-out docs", flush=True)

    out = {"prefill": args.prefill, "decode": args.decode, "method": rc.method, "k": k,
           "run_hash": rc.run_hash(), "mapper": str(mp),
           "yarn": os.environ.get("KVT_YARN", ""), "shard": os.environ.get("KVT_SHARD", ""),
           "cont": args.cont, "docs": args.docs, "lengths": {}}

    def sync() -> None:
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)

    for L in args.lengths:
        kls, needles, t_native, t_transfer = [], [], [], []
        for d in range(args.docs):
            start = (d * 37 + 11) * 1013 % max(1, len(pool) - L - args.cont - 1)
            ids = torch.tensor([pool[start:start + L + args.cont]])
            prefix, tail = ids[:, :L], ids[:, L:]
            # KL
            cache = bridged_prefix_cache(A.model, B.model, artifact, prefix, bridge="mapped",
                                         source_rope=rope_a, target_rope=rope_b)
            with torch.inference_mode():
                stu = decode_boundary(B.model, tail.to(bdev), cache)
                nat = B.model(input_ids=ids.to(bdev), logits_to_keep=args.cont)
            s = F.log_softmax(stu.logits.float(), -1)
            t = F.log_softmax(nat.logits.float(), -1)
            n = min(s.shape[1], t.shape[1])
            kls.append(float(F.kl_div(s[:, -n:], t[:, -n:], log_target=True, reduction="none").sum(-1).mean()))
            del cache, stu, nat
            torch.cuda.empty_cache()
            # needle at 3 depths
            code = f"{7000 + d * 13}-{d + 3}"
            fact_ids = tok.encode(" " + NEEDLE_FACT.format(code), add_special_tokens=False)
            q_ids = tok.encode(NEEDLE_Q, add_special_tokens=False)
            hits = 0
            for depth in (0.10, 0.50, 0.90):
                body = pool[start:start + L - len(fact_ids)]
                cut = int(len(body) * depth)
                nprefix = torch.tensor([body[:cut] + fact_ids + body[cut:]])
                ncache = bridged_prefix_cache(A.model, B.model, artifact, nprefix, bridge="mapped",
                                              source_rope=rope_a, target_rope=rope_b)
                want = tok.encode(" " + code, add_special_tokens=False)
                cur = torch.tensor([q_ids]).to(bdev)
                got = []
                c = ncache
                with torch.inference_mode():
                    o = decode_boundary(B.model, cur, c)
                    for _ in range(len(want)):
                        nxt = int(o.logits[0, -1].argmax())
                        got.append(nxt)
                        o = decode_boundary(B.model, torch.tensor([[nxt]], device=bdev), o.past_key_values)
                hits += int(got[:len(want)] == want)
                del ncache, c, o
                torch.cuda.empty_cache()
            needles.append(hits / 3)
            # TTFT (1 warmup + reps, only for the first doc to bound wall time)
            if d == 0:
                for r in range(1 + args.reps):
                    sync(); t0 = time.perf_counter()
                    run_native(B.model, prefix)
                    sync(); t1 = time.perf_counter()
                    if r:
                        t_native.append((t1 - t0) * 1e3)
                one = torch.tensor([[tok.encode("?")[0]]])
                for r in range(1 + args.reps):
                    sync(); t0 = time.perf_counter()
                    c2 = bridged_prefix_cache(A.model, B.model, artifact, prefix, bridge="mapped",
                                              source_rope=rope_a, target_rope=rope_b)
                    decode_boundary(B.model, one.to(bdev), c2)
                    sync(); t1 = time.perf_counter()
                    if r:
                        t_transfer.append((t1 - t0) * 1e3)
                    del c2
                    torch.cuda.empty_cache()
        entry = {"kl_mean": st.mean(kls), "kl_median": st.median(kls), "kl_per_doc": kls,
                 "needle_acc": st.mean(needles), "needle_per_doc": needles,
                 "ttft_native_ms_p50": st.median(t_native) if t_native else None,
                 "ttft_transfer_ms_p50": st.median(t_transfer) if t_transfer else None,
                 "speedup": (st.median(t_native) / st.median(t_transfer)) if t_native and t_transfer else None}
        out["lengths"][str(L)] = entry
        print(f"[long_ladder] L={L}: KL med {entry['kl_median']:.4f} | needle {entry['needle_acc']:.2f} | "
              f"TTFT {entry['ttft_native_ms_p50']:.0f}->{entry['ttft_transfer_ms_p50']:.0f} ms "
              f"(x{entry['speedup']:.2f})", flush=True)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[long_ladder] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
