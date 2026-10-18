"""1018 diagnostic: where does a stage-1 map's continuation KL come from? (pair-generic; multi-GPU receiver OK)

    python tools/map_diag.py --prefill ministral-3B --decode mistral-128B --mapper <file> [--docs 2] [--ctx 2048]

On the first --docs held-out stage-2 prompts of the run (prompt = the mapped prefix, continuation = the receiver's own
cached turn; falls back to real text) compares the receiver's next-token distributions over the continuation, KL(native
|| variant), for cache variants built from the native receiver cache N and the bridged (mapped) cache M:
  all-mapped; mapped but position 0 native (BOS / sink); keys mapped + values native; values mapped + keys native;
  only layer L mapped (every layer, the worst listed); and the per-layer relative error ||M - N|| / ||N|| of K and V
  (keys compared after RoPE, i.e. as the receiver reads them), with position 0 split out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--mapper", required=True)
    ap.add_argument("--docs", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--cont", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--layers", action="store_true", help="also the only-layer-L-mapped sweep (slow: one pass per layer)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    import torch
    from transformers import DynamicCache

    from kvt.arm import bridge_cache
    from kvt.cache_adapter import to_legacy_cache
    from kvt.decode import layer_devices
    from kvt.mapper import load_mapper_artifact
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model

    torch.set_grad_enabled(False)
    src = load_model(a.prefill, device=a.device)
    tgt = load_model(a.decode, device=a.device)
    tok = tgt.tokenizer
    art = load_mapper_artifact(a.mapper, device=a.device)
    srope, trope = QwenRotaryAdapter(src.model), QwenRotaryAdapter(tgt.model)
    ldev = layer_devices(tgt.model)
    dev0 = torch.device(a.device)

    docs = []
    text = Path(__file__).resolve().parents[1].joinpath("METHODS.md").read_text()
    ids = tok.encode(text, add_special_tokens=False)
    from kvt.chat import for_tokenizer
    head = tok.encode(for_tokenizer(tok).head, add_special_tokens=False)
    for i in range(a.docs):
        body = ids[i * (a.ctx + a.cont):(i + 1) * (a.ctx + a.cont)]
        docs.append(head + body)

    def cont_logits(layers, prefix_len, cont_ids):
        c = DynamicCache()
        for li, (k, v) in enumerate(layers):
            c.update(k.clone(), v.clone(), li)
        pos = torch.arange(prefix_len, prefix_len + len(cont_ids), device=dev0)
        return tgt.model(input_ids=torch.tensor([cont_ids], device=dev0), past_key_values=c, cache_position=pos,
                         position_ids=pos.unsqueeze(0), use_cache=True).logits[0].float()

    def kl(p_logits, q_logits):
        p = p_logits.log_softmax(-1)
        q = q_logits.to(p.device).log_softmax(-1)
        return (p.exp() * (p - q)).sum(-1).mean().item()

    rows = []
    for d, doc in enumerate(docs):
        L = len(doc) - a.cont
        pre, cont = doc[:L], doc[L:]
        x = torch.tensor([pre], device=dev0)
        nat = [(k, v) for k, v in to_legacy_cache(tgt.model(input_ids=x, use_cache=True, logits_to_keep=1).past_key_values)]
        scache = src.model(input_ids=x.to(next(src.model.parameters()).device), use_cache=True, logits_to_keep=1).past_key_values
        mp = [(k.to(ldev[i]), v.to(ldev[i])) for i, (k, v) in
              enumerate(bridge_cache(src.model, tgt.model, art, scache, bridge="mapped", source_rope=srope, target_rope=trope))]
        ref = cont_logits(nat, L, cont)
        res = {"doc": d, "prefix": L}
        res["kl_native_rebuilt"] = kl(ref, cont_logits(nat, L, cont))
        res["kl_all_mapped"] = kl(ref, cont_logits(mp, L, cont))

        def pos0_native(layers):
            out = []
            for (mk, mv), (nk, nv) in zip(layers, nat):
                mk, mv = mk.clone(), mv.clone()
                mk[:, :, :1], mv[:, :, :1] = nk[:, :, :1], nv[:, :, :1]
                out.append((mk, mv))
            return out
        res["kl_mapped_pos0_native"] = kl(ref, cont_logits(pos0_native(mp), L, cont))
        res["kl_keys_mapped_values_native"] = kl(ref, cont_logits([(mk, nv) for (mk, _), (_, nv) in zip(mp, nat)], L, cont))
        res["kl_values_mapped_keys_native"] = kl(ref, cont_logits([(nk, mv) for (_, mv), (nk, _) in zip(mp, nat)], L, cont))
        per = []
        for li, ((mk, mv), (nk, nv)) in enumerate(zip(mp, nat)):
            e = lambda m, n: ((m.float() - n.float()).norm() / n.float().norm()).item()  # noqa: E731
            per.append({"layer": li, "k_rel": e(mk[:, :, 1:], nk[:, :, 1:]), "v_rel": e(mv[:, :, 1:], nv[:, :, 1:]),
                        "k0_rel": e(mk[:, :, :1], nk[:, :, :1]), "v0_rel": e(mv[:, :, :1], nv[:, :, :1]),
                        "k0_norm_ratio": (nk[:, :, :1].float().norm() / nk[:, :, 1:].float().norm(dim=-1).mean()).item(),
                        "v0_norm_ratio": (nv[:, :, :1].float().norm() / nv[:, :, 1:].float().norm(dim=-1).mean()).item()})
        res["per_layer"] = per
        if a.layers:
            only = []
            for li in range(len(nat)):
                mix = [mp[j] if j == li else nat[j] for j in range(len(nat))]
                only.append((kl(ref, cont_logits(mix, L, cont)), li))
            res["only_layer_mapped_worst"] = sorted(only, reverse=True)[:10]
        rows.append(res)
        print(json.dumps({k: v for k, v in res.items() if k != "per_layer"}), flush=True)
        worst = sorted(per, key=lambda r: -max(r["k_rel"], r["v_rel"]))[:6]
        print("  worst layers (pos >= 1):", [(r["layer"], round(r["k_rel"], 3), round(r["v_rel"], 3)) for r in worst])
        print("  pos-0 rel err K/V (mean over layers): %.3f / %.3f" % (
            sum(r["k0_rel"] for r in per) / len(per), sum(r["v0_rel"] for r in per) / len(per)), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
