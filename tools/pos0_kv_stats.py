"""Worker 5 micro-diagnostic (manifold-20261015): what is wrong with the MAPPED KV at
position 0 (the attention-sink token)?

Arm 1 (f=1.0 + sink1) showed the f=1.0 anchor residual (.833 vs .880) is entirely the one
mapped token at position 0. This script quantifies HOW the mapped position-0 K/V differs
from B's native K/V of the same token, per layer:

  For each of the first --docs QuALITY (letters) documents:
    - A prefills ctx[:1]  -> bridge via the ν4 mapper (same run-config mapper the eval used)
    - B prefills ctx[:1]  -> native reference
    - per layer, per kind: ||mapped|| / ||native|| (RMS ratio) and cosine similarity,
      both on the post-RoPE cache tensors exactly as the decode consumes them.
      (Position 0 RoPE is identity, so post-RoPE == pre-RoPE here.)
    - if A and B have the same kv head count/dim, also the DIRECT nearest-layer copy stats
      (else records "direct_compatible": false -- 7B has 4 KV heads vs 72B's 8, so the
      unmapped direct bridge cannot even be formed and the direct arm is impossible).

JSON to --out. Needs the mapper in the store (run on hannah with ~/kvenv.sh sourced).

Usage:
    KVT_SHARD="q25-72B=cuda:0,1,2" python tools/pos0_kv_stats.py \
        --prefill q25-7B --decode q25-72B --run-config sweeps/1015v_nu4.json \
        --docs 15 --device cuda:3 --out ~/results/manifold-20261015-w5/pos0-kv-stats.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def _stats(mapped: "object", native: "object") -> dict:
    import torch

    m, n = mapped.float().flatten(), native.float().flatten()
    cos = torch.nn.functional.cosine_similarity(m, n, dim=0)
    return {
        "rms_ratio": float((m.pow(2).mean().sqrt() / n.pow(2).mean().sqrt().clamp_min(1e-12))),
        "cosine": float(cos),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tools/pos0_kv_stats.py")
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--benchmark", default="quality_d50q10")
    ap.add_argument("--docs", type=int, default=15)
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import torch

    from kvt import arm as arm_mod
    from kvt import store
    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_letter_options
    from kvt.mapper import load_mapper_artifact
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model

    cfg = json.loads(Path(a.run_config).read_text())
    # find the mapper the same way evaluate_benchmark does (run-config carries the knobs)
    rec = store.find(
        a.prefill, a.decode,
        lam=cfg["ridge_lambda"],
        stride=cfg["base"]["stride"],
        standardize=False,
        calib_key=cfg["calib_key"],
        method=cfg["method"],
    )
    if rec is None:
        raise SystemExit("mapper not found in store for this run-config")
    artifact = load_mapper_artifact(rec.path, device=a.device)

    spec = with_letter_options(get_specs([a.benchmark])[0])
    rows = load_benchmark_rows(spec, examples=150)
    contexts: list[str] = []
    for row in rows:
        if row.context is not None and row.context not in contexts:
            contexts.append(row.context)
        if len(contexts) >= a.docs:
            break

    pb = load_model(a.prefill, device=a.device, dtype="bfloat16")
    db = load_model(a.decode, device=a.device, dtype="bfloat16")
    A, B = pb.model.eval(), db.model.eval()
    srope, trope = QwenRotaryAdapter(A), QwenRotaryAdapter(B)
    direct_ok = (A.config.num_key_value_heads == B.config.num_key_value_heads
                 and A.config.hidden_size // A.config.num_attention_heads
                 == B.config.hidden_size // B.config.num_attention_heads)

    per_doc = []
    for ctx in contexts:
        ids = db.tokenizer.encode(ctx, add_special_tokens=False)
        tok0 = torch.tensor([ids[:1]], dtype=torch.long)
        with torch.inference_mode():
            a_out = A(input_ids=tok0.to(next(A.parameters()).device), use_cache=True, logits_to_keep=1)
        mapped = arm_mod.bridge_cache(A, B, artifact, a_out.past_key_values, bridge="mapped",
                                      source_rope=srope, target_rope=trope)
        native = arm_mod.native_prefix_cache(B, tok0)
        layers = []
        for (mk, mv), (nk, nv) in zip(mapped, native):
            layers.append({"key": _stats(mk, nk.to(mk.device)), "value": _stats(mv, nv.to(mv.device))})
        entry = {"token0_id": ids[0], "layers": layers}
        if direct_ok:
            direct = arm_mod.bridge_cache(A, B, None, a_out.past_key_values, bridge="direct",
                                          source_rope=srope, target_rope=trope)
            entry["direct_layers"] = [
                {"key": _stats(dk, nk.to(dk.device)), "value": _stats(dv, nv.to(dv.device))}
                for (dk, dv), (nk, nv) in zip(direct, native)]
        per_doc.append(entry)
        km = [l["key"] for l in layers]
        print(f"[pos0] tok={ids[0]} key rms_ratio med={sorted(x['rms_ratio'] for x in km)[len(km)//2]:.3f} "
              f"cos med={sorted(x['cosine'] for x in km)[len(km)//2]:.3f}", flush=True)

    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "prefill": a.prefill, "decode": a.decode, "mapper": rec.digest,
        "direct_compatible": bool(direct_ok),
        "a_kv_heads": int(A.config.num_key_value_heads), "b_kv_heads": int(B.config.num_key_value_heads),
        "docs": per_doc,
    }, indent=1))
    print(f"[pos0] wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
