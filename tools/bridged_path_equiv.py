"""Worker 5 micro-diagnostic (manifold-20261015): numerical equivalence of the bridged
decode CODE PATH vs a native full-prompt forward, on the real decode model.

For each of the first --docs QuALITY (letters, ctx split) documents and its first
question: compare
  (a) B native full prompt:    run_native(B, ctx + tail)
  (b) B decode-on-own-prefix:  run_on_prefix(B, tail, native_prefix_cache(B, ctx))
(b) is exactly what the anchor f=1.0 arm does mechanically (same tuple format, same
decode_boundary position/cache bookkeeping), minus any mapped content. If the bridged
code path itself were buggy (positions, dtype, masks, logits_to_keep), (a) and (b)
would diverge beyond bf16 chunked-prefill tolerance and flip argmaxes.

Reports per doc: max|Δlogits|, top-1 agreement, per-choice NLL deltas, choice-pick
agreement. JSON to --out.

Usage (hannah):
    KVT_SHARD="q25-72B=cuda:0,1,2" python tools/bridged_path_equiv.py \
        --model q25-72B --docs 5 --device cuda:3 --out ~/results/.../equiv-72b.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/bridged_path_equiv.py")
    ap.add_argument("--model", default="q25-72B")
    ap.add_argument("--benchmark", default="quality_d50q10")
    ap.add_argument("--docs", type=int, default=5)
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import torch

    from kvt import arm as arm_mod
    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_letter_options
    from kvt.decode import score_continuation
    from kvt.registry import load_model

    spec = with_letter_options(get_specs([a.benchmark])[0])
    rows = load_benchmark_rows(spec, examples=150)
    # first question of each of the first --docs documents
    seen: dict[str, object] = {}
    for row in rows:
        if row.context is not None and row.context not in seen:
            seen[row.context] = row
        if len(seen) >= a.docs:
            break
    bundle = load_model(a.model, device=a.device, dtype="bfloat16")
    model, tok = bundle.model.eval(), bundle.tokenizer

    report = []
    for row in list(seen.values()):
        ctx_ids = tok.encode(row.context, add_special_tokens=False)
        tail_ids = tok.encode(row.tail, add_special_tokens=False)
        full = torch.tensor([ctx_ids + tail_ids], dtype=torch.long)
        native = arm_mod.run_native(model, full)
        prefix = arm_mod.native_prefix_cache(model, torch.tensor([ctx_ids], dtype=torch.long))
        onpref = arm_mod.run_on_prefix(model, torch.tensor([tail_ids], dtype=torch.long), prefix)
        la, lb = native.logits.float().cpu(), onpref.logits.float().cpu()
        choices = [torch.tensor([tok.encode(c, add_special_tokens=False)], dtype=torch.long,
                                device=la.device) for c in row.choices]
        nll_a = [score_continuation(model, native.logits, native.cache, c.to(native.logits.device))
                 for c in choices]
        nll_b = [score_continuation(model, onpref.logits, onpref.cache, c.to(onpref.logits.device))
                 for c in choices]
        report.append({
            "doc_len": len(ctx_ids), "tail_len": len(tail_ids),
            "max_abs_logit_delta": float((la - lb).abs().max()),
            "logit_rms": float(la.pow(2).mean().sqrt()),
            "top1_agree": bool(la.argmax(-1).item() == lb.argmax(-1).item()),
            "nll_native": nll_a, "nll_on_prefix": nll_b,
            "pick_agree": bool(int(torch.tensor(nll_a).argmin()) == int(torch.tensor(nll_b).argmin())),
        })
        print(f"[equiv] L={len(ctx_ids)} maxΔ={report[-1]['max_abs_logit_delta']:.4f} "
              f"top1={report[-1]['top1_agree']} pick={report[-1]['pick_agree']}", flush=True)
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": a.model, "benchmark": spec.name, "rows": report}, indent=1))
    print(f"[equiv] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
