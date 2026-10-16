"""GPU numerical-equivalence gate for the packed bridge (round 3 W-B).

Loads A, B and the mapper once; for each of the first --docs held-out FineWeb docs at
--length, computes boundary logits through the bridged path with KVT_PACKED=0 and =1
and reports max|Δlogits| and top-1 agreement. Gate: identical top-1 and maxΔ within
bf16 noise (the packed path differs only in GEMM batching order on GPU).

    KVT_SHARD="q25-72B=cuda:0,1,2" python tools/packed_equiv_gpu.py \
        --prefill q25-7B --decode q25-72B --run-config sweeps/1015v_nu4.json \
        --length 32768 --docs 2 --device cuda:3 --out ~/results/.../packed-equiv.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--length", type=int, default=32768)
    ap.add_argument("--docs", type=int, default=2)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch

    from kvt import store
    from kvt.arm import bridged_prefix_cache, run_on_prefix
    from kvt.calibration import disjoint_docs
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
    mapper = store.mapper_path(args.prefill, args.decode, k=k, lam=rc.ridge_lambda,
                               stride=spec.capture_stride, standardize=False,
                               calib_key=spec.key(), method=rc.method)
    artifact = load_mapper_artifact(mapper, device=args.device)
    tok = load_tokenizer(args.prefill)
    A = load_model(args.prefill, device=args.device, dtype="bfloat16")
    B = load_model(args.decode, device=args.device, dtype="bfloat16")
    rope_a, rope_b = QwenRotaryAdapter(A.model), QwenRotaryAdapter(B.model)
    one = torch.tensor([[tok.encode("?")[0]]])

    docs = disjoint_docs(spec, tok, n_train=0, n_heldout=args.docs + 1, length=args.length + 8,
                         draw_length=0, overlap="allow", heldout_first=True)[1]
    rows = []
    for d in range(args.docs):
        prompt = torch.tensor([docs[d][: args.length]])
        logits = {}
        for packed in ("0", "1"):
            os.environ["KVT_PACKED"] = packed
            cache = bridged_prefix_cache(A.model, B.model, artifact, prompt, bridge="mapped",
                                         source_rope=rope_a, target_rope=rope_b)
            logits[packed] = run_on_prefix(B.model, one, cache).logits.float().cpu()
            del cache
        delta = (logits["0"] - logits["1"]).abs().max().item()
        rms = logits["0"].pow(2).mean().sqrt().item()
        agree = bool(logits["0"].argmax(-1).item() == logits["1"].argmax(-1).item())
        rows.append({"doc": d, "max_abs_logit_delta": delta, "logit_rms": rms, "top1_agree": agree})
        print(f"[equiv] doc{d} L={args.length}: maxΔ={delta:.5f} rms={rms:.2f} top1={agree}", flush=True)
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"prefill": args.prefill, "decode": args.decode,
                               "length": args.length, "rows": rows}, indent=1))
    print(f"[equiv] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
