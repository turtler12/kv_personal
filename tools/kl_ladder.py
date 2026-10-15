#!/usr/bin/env python3
"""KL ladder for the 72B source sweep (1015 plan, tier 1).

For a fitted map (looked up by run-config), score on N held-out FineWeb docs at several
prefix lengths: A prefills `prefix`, the map bridges, B decodes the next `cont` tokens,
report mean full-vocab KL(B native || mapped) per doc, plus per-position NLL deltas.

    python tools/kl_ladder.py --prefill q25-1.5B --decode q25-72B \
        --run-config sweeps/1015_generic_kvlingo.json --lengths 896 4096 8192 \
        --cont 128 --docs 24 --device cuda:3 --out ~/results/kl-1.5b-kvlingo.json

Doc selection: the SAME held-out protocol as the distill stage (first n docs of the corpus
in key order at the probe length, held out before train; kvt.calibration.disjoint_docs
heldout_first), so every source's map is scored on identical token sequences per length.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--lengths", nargs="+", type=int, default=[896, 4096, 8192])
    ap.add_argument("--cont", type=int, default=128)
    ap.add_argument("--docs", type=int, default=24)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    from kvt import store
    from kvt.arm import bridged_prefix_cache, run_on_prefix
    from kvt.calibration import disjoint_docs
    from kvt.modeling import QwenRotaryAdapter
    from kvt.artifacts import load_mapper_artifact
    from kvt.registry import load_model, load_tokenizer
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(open(args.run_config).read()))
    spec = rc.calibration_spec()
    sel = store.selection_path(args.prefill, args.decode, lam=rc.ridge_lambda,
                               stride=spec.capture_stride, standardize=False,
                               calib_key=spec.key(), method=rc.method)
    sel_data = json.loads(sel.read_text())
    k = sel_data["selected_k"]
    mapper_path = store.mapper_path(args.prefill, args.decode, k=k, lam=rc.ridge_lambda,
                                    stride=spec.capture_stride, standardize=False,
                                    calib_key=spec.key(), method=rc.method)
    artifact = load_mapper_artifact(mapper_path, device=args.device)

    tok = load_tokenizer(args.prefill)
    A = load_model(args.prefill, device=args.device, dtype="bfloat16")
    B = load_model(args.decode, device=args.device, dtype="bfloat16")  # KVT_SHARD may reroute
    rope_a, rope_b = QwenRotaryAdapter(A.model), QwenRotaryAdapter(B.model)

    results = {"prefill": args.prefill, "decode": args.decode, "method": rc.method,
               "run_hash": rc.run_hash(), "mapper": str(mapper_path), "k": k,
               "cont": args.cont, "docs": args.docs, "lengths": {}}
    for length in args.lengths:
        docs = disjoint_docs(spec, tok, n_train=0, n_heldout=args.docs,
                             length=length + args.cont, draw_length=0,
                             overlap="allow", heldout_first=True)[1]
        kls, t_map = [], []
        for ids in docs:
            ids = torch.tensor([ids[: length + args.cont]])
            prefix, tail = ids[:, :length], ids[:, length:]
            t0 = time.time()
            cache = bridged_prefix_cache(A.model, B.model, artifact, prefix, bridge="mapped",
                                         source_rope=rope_a, target_rope=rope_b)
            t_map.append(time.time() - t0)
            # student: B over tail on the mapped prefix (all cont rows); teacher: B native whole-doc
            with torch.inference_mode():
                dev = next(B.model.parameters()).device
                from kvt.decode import decode_boundary
                stu_out = decode_boundary(B.model, tail.to(dev), cache)
                nat = B.model(input_ids=ids.to(dev), logits_to_keep=args.cont)
            s = F.log_softmax(stu_out.logits.float(), dim=-1)
            t = F.log_softmax(nat.logits.float(), dim=-1)
            n = min(s.shape[1], t.shape[1])
            kl = F.kl_div(s[:, -n:], t[:, -n:], log_target=True, reduction="none").sum(-1).mean()
            kls.append(float(kl))
        import statistics as st
        results["lengths"][str(length)] = {
            "kl_mean": st.mean(kls), "kl_median": st.median(kls),
            "kl_per_doc": kls, "map_s_median": st.median(t_map),
        }
        print(f"[kl_ladder] {args.prefill}->{args.decode} {rc.method} L={length}: "
              f"KL mean {st.mean(kls):.4f} median {st.median(kls):.4f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(f"[kl_ladder] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
