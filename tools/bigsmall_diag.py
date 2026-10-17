"""1017 big->small diagnostic: reference KLs on the held-out docs of a natural-policy chat stage 2 (store turns must exist
under KVT_POLICY_STORE), all over each doc's supervised continuation (tail + turn), per-doc mean then mean over docs:

  native  KL(T native || D native)          T = teacher (e.g. 8B), D = decode model (e.g. 1.7B), both on the whole doc
  self    KL(T || T)                         sanity: 0
  mapped  KL(T || D on the mapped prompt)    the training objective at the base (DocObjective, adapters at 0)
  mapself KL(D native || D on the mapped)    map quality alone (decode model as its own teacher)

    python tools/bigsmall_diag.py --rc bigsmall.json --mapper <safetensors> --prefill 8B --decode 1.7B --teacher 8B \\
        [--n 4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    import torch
    from truncate_policy_store import fit_inputs

    from kvt.decode import runtime_dtype
    from kvt.distill import DocObjective, full_forward_kl, init_trainable, mixed_thinking_turns
    from kvt.mapper import load_mapper_artifact
    from kvt.registry import load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--rc", required=True)
    ap.add_argument("--mapper", required=True)
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--n", type=int, default=4, help="held-out docs (the first n)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)
    dev = a.device
    src = load_model(a.prefill, device=dev)
    tgt = load_model(a.decode, device=dev)
    tea = src if a.teacher == a.prefill else (tgt if a.teacher == a.decode else load_model(a.teacher, device=dev))
    fi = fit_inputs(a.rc, a.prefill, a.teacher, src.tokenizer)
    d = fi["d"]
    tails, pol = mixed_thinking_turns(None, a.teacher, src.tokenizer, fi["prompts"], fi["thinking"], d.continuation_len)
    n_tr = fi["n_train"]
    docs = [p + t + c for p, t, c in zip(fi["prompts"], tails, pol)]
    conts = [len(t) + len(c) for t, c in zip(tails, pol)]
    he = list(range(n_tr, len(docs)))[: a.n]
    base = load_mapper_artifact(a.mapper, device="cpu")
    print(f"mapper {a.mapper}: {len(base.layer_maps)} target layers, source kv heads {base.source_kv_heads}, head_dim "
          f"{base.head_dim}; target layer -> source layers: "
          + ", ".join(f"{m.target_layer}:{list(m.source_layers)}" for m in sorted(base.layer_maps,
                                                                                    key=lambda m: m.target_layer)))
    w = sorted(base.layer_maps, key=lambda m: m.target_layer)[0].key_maps[0].weights
    print(f"  layer-0 key head-0 W {tuple(w.shape)} |W| {float(w.float().norm()):.3f}; metadata "
          f"{ {k: v for k, v in base.metadata.items() if 'nrmse' in k or 'r2' in k.lower()} }")
    rt = runtime_dtype("bfloat16")
    tdev = torch.device(dev)
    res = {}
    for name, teacher_model in (("mapped", tea.model), ("mapself", None)):
        params, coefs, lora, means = init_trainable(base, d, tdev)
        obj = DocObjective(src.model, tgt.model, base, d, coefs=coefs, lora=lora, means=means, teacher=None, plc=None,
                           train_dev=tdev, rt_dtype=rt,
                           teacher_model=None if teacher_model is tgt.model else teacher_model)
        obj.doc_conts = conts
        obj.teacher_memo_budget = 0
        with torch.no_grad():
            res[name] = [float(obj.loss(docs[i], i, pure_kl=True)) for i in he]
    nat, slf = [], []
    with torch.no_grad():
        for i in he:
            ids = torch.tensor([docs[i]], device=dev)
            c = conts[i]
            t = tea.model(input_ids=ids, use_cache=False, logits_to_keep=c).logits[0, -c:].float()
            s = tgt.model(input_ids=ids, use_cache=False, logits_to_keep=c).logits[0, -c:].float()
            nat.append(float(full_forward_kl(t, s)))
            slf.append(float(full_forward_kl(t, t)))
            agree = float((t.argmax(-1) == s.argmax(-1)).float().mean())
            print(f"  doc {i}: len {len(docs[i])} cont {c} thinking {fi['thinking'][i]}: native {nat[-1]:.4f} self "
                  f"{slf[-1]:.4f} mapped {res['mapped'][he.index(i)]:.4f} mapself {res['mapself'][he.index(i)]:.4f} "
                  f"(top-1 agree T vs D native {agree:.3f})")
    mean = lambda v: sum(v) / len(v)
    out = {"native": mean(nat), "self": mean(slf), "mapped": mean(res["mapped"]), "mapself": mean(res["mapself"]),
           "n": len(he)}
    print("MEANS " + json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
