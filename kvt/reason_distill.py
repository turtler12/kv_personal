"""Reasoning distillation of a KV map (a KVLingo variant): train the map on what reasoning actually needs.

KVLingo's stage 2 (kvt/distill.py) matches the decode model's next-token distributions on the last 128 tokens of
plain FineWeb text. Reasoning evals (kvt/reason.py) instead hand the mapped cache a CHAT-formatted context, then the
decode model reads the question and generates a long thinking trace that must recall the context EXACTLY. This module
trains on that situation directly. One training item =

    prefix       = <|im_start|>user\\n{context}\\n\\n                      (prefilled by A, mapped -> B)
    continuation = {question}<|im_end|>\\n<|im_start|>assistant\\n{B's own native thinking trace, first T tokens}

with the SAME loss as KVLingo (exact full-vocab forward KL between B over the mapped prefix and B over its native
cache, at every continuation position) via :class:`kvt.distill.DocObjective`; only the per-item handoff point differs
(the context/question boundary of each item instead of "last 128 tokens"). The trace is the teacher's own sampled
output (``kvt.reason`` arm ``B`` on the training items), re-tokenised; correctness of the trace is irrelevant (it is
teacher-forced), it only has to be text the decode model would produce.

Starts from an existing mapper (``--base``: a campaign config id like ``kv_r16_d500_v2@fineweb-16k-s16-n200`` or a
reasoning-store name ``file:<name>``) and trains a low-rank residual on top of it (rank 0 = full weights). The best
checkpoint by held-out KL (step -1 = the unchanged base) is saved to the reasoning store
(``kvt.reason.reason_mapper_path``) with a ``.json`` record of every setting, plus ``.sample.txt`` with two decoded
training items (the boundary marked) so a reader can verify the chat/thinking format.

    python -m kvt.reason_distill --base kv_r16_d500_v2@fineweb-16k-s16-n200 --train-bench zebralogic_train \\
        --traces <arm-B results jsonl> --n-train 450 --n-heldout 40 --trace-tokens 1536 --rank 16 --steps 240 \\
        --eff-batch 8 --lr 3e-4 --out kvr_zebra_r16
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .distill import DistillConfig, DocObjective, _cosine_lr, init_trainable, reslice_layer_affine


class SplitObjective(DocObjective):
    """DocObjective with a per-item handoff: docs are (token ids, split) and the continuation is ids[split:].
    ``weights[di]`` (optional) = per-continuation-position KL weights for TRAINING (selection stays unweighted)."""

    weights: dict = {}
    src_trainable: bool = False  # True: A carries a trainable LoRA (--prefill-lora-rank) -> prefill WITH grad

    def source_layers(self, prefix: list[int]) -> list:  # type: ignore[override]
        if not self.src_trainable:
            return super().source_layers(prefix)
        from .distill import CacheLayer

        # Memory-lean, WITH grad (A's LoRA trains): no cache in the graph. Hooks take each layer's RoPE-free key
        # (= k_norm output, exactly what strip_keys recovers from the cached RoPE'd key) and value (v_proj output);
        # every decoder layer is recomputed in backward (a 1.7B prefill of an 11k-token record otherwise OOMs).
        from .distill import recompute_layers_in_backward

        torch = self.torch
        prefix_ids = torch.tensor([prefix], device=self.src_dev, dtype=torch.long)
        n_kv, d = self.n_kv, self.head_dim
        caps: dict = {}
        hooks = []
        for li, layer in enumerate(self.source_model.model.layers):
            att = layer.self_attn
            hooks.append(att.k_norm.register_forward_hook(lambda m, i, o, li=li: caps.__setitem__((li, "k"), o)))
            hooks.append(att.v_proj.register_forward_hook(lambda m, i, o, li=li: caps.__setitem__((li, "v"), o)))
        try:
            with recompute_layers_in_backward(self.source_model):
                self.source_model(input_ids=prefix_ids, use_cache=False, logits_to_keep=1)
        finally:
            for h in hooks:  # removed before backward: the recompute must not overwrite the captured tensors
                h.remove()
        s = len(prefix)
        out = []
        for li in range(len(self.source_model.model.layers)):
            k = caps[(li, "k")].view(1, s, n_kv, d).transpose(1, 2)
            v = caps[(li, "v")].view(1, s, n_kv, d).transpose(1, 2)
            out.append(CacheLayer(keys=k.float().to(self.train_dev, self.rt_dtype),
                                  values=v.to(self.train_dev, self.rt_dtype)))
        return out

    def loss(self, doc: Any, di: int, pure_kl: bool = False) -> Any:  # type: ignore[override]
        ids, split = doc
        self.cont_len = len(ids) - split
        self.pos_weight = None if pure_kl else self.weights.get(di)
        return super().loss(ids, di, pure_kl)


COPY_INSTR = "Repeat the puzzle above exactly, word for word."


def copy_doc(tok: Any, item: Any) -> tuple[list[int], int]:
    """Restatement item: prefix = the chat-formatted context; continuation = B re-emitting it verbatim (non-thinking
    answer format: empty think block) -- trains the map to keep what exact recall needs."""
    from . import reason as R

    ids, split = R.build_ids(tok, item)
    cont = tok.encode(COPY_INSTR + R.TAIL + "<think>\n\n</think>\n\n" + item.context.strip() + "<|im_end|>",
                      add_special_tokens=False)
    return ids[:split] + cont, split


def copy_weights(ids: list[int], split: int, beta: float, n: int = 4) -> Any:
    """KL weight per continuation row (row j predicts ids[split + j + 1]): 1 + beta where that token completes an n-gram
    that occurs in the prefix (a COPY from the context), else 1."""
    import torch

    pre = ids[:split]
    grams = {tuple(pre[i:i + n]) for i in range(len(pre) - n + 1)}
    m = len(ids) - split
    w = torch.ones(m)
    for j in range(m - 1):
        t = split + j + 1
        if t - n + 1 >= split and tuple(ids[t - n + 1:t + 1]) in grams:
            w[j] = 1 + beta
    return w


def build_docs(tok: Any, bench_name: str, traces: list[Path], trace_tokens: int,
               drop_looped: bool = True) -> tuple[list[tuple[list[int], int]], list[str]]:
    """One doc per item and trace file: (chat prefix + question + trace[:trace_tokens], split). Several trace files
    (e.g. B's native traces and on-policy traces sampled through a mapped cache) are INTERLEAVED per item; the item
    order is the benchmark's, so the held-out block (first items) is the same whatever the files. Looped rows are
    skipped (loops are never a training signal)."""
    from . import reason as R
    from . import reason_benches  # noqa: F401

    bench = R.REASON_BENCHES[bench_name]
    items = {it.id: it for it in bench.load()}
    order = {k: i for i, k in enumerate(items)}
    files = [R.read_results(Path(t)) for t in traces]
    docs, ids_ = [], []
    for iid in sorted(set().union(*files), key=lambda k: order.get(k, 10**9)):
        if iid not in items:
            continue
        ids, split = R.build_ids(tok, items[iid], thinking=bench.thinking)  # same template as the eval
        for rows in files:
            row = rows.get(iid)
            if row is None or (drop_looped and row.get("looped")):
                continue
            trace = tok.encode(row["text"], add_special_tokens=False)[:trace_tokens]
            if len(trace) < 32:
                continue
            docs.append((ids + trace, split))
            ids_.append(iid)
    return docs, ids_


def load_base(base: str, prefill: str, decode: str, device: str) -> Any:
    from . import reason as R
    from . import store
    from .evaluate_benchmark import _LAMBDA, _STANDARDIZE
    from .mapper import load_mapper_artifact

    if base.startswith("file:"):
        return load_mapper_artifact(str(R.reason_mapper_path(base[5:])), device="cpu")
    method, _preset, spec = R.resolve_cfg(base)
    rec = store.find(prefill, decode, lam=_LAMBDA, stride=spec.capture_stride, standardize=_STANDARDIZE,
                     calib_key=spec.key(), method=method, k=None)
    if rec is None:
        raise SystemExit(f"no stored mapper for {base}")
    return load_mapper_artifact(rec.path, device="cpu")


def main(argv: list[str] | None = None) -> int:
    import torch

    from . import reason as R
    from .decode import runtime_dtype
    from .mapper import TargetLayerMap, TransferMapArtifact, save_mapper_artifact
    from .registry import load_model

    ap = argparse.ArgumentParser(prog="python -m kvt.reason_distill")
    ap.add_argument("--base", required=True)
    ap.add_argument("--prefill", required=True, help="A (registry name), e.g. 1.7B or 8B")
    ap.add_argument("--decode", required=True, help="B (registry name), e.g. 8B or 32B")
    ap.add_argument("--train-bench", default=None)
    ap.add_argument("--docs-jsonl", default=None, nargs="+",
                    help="pre-built docs (kvt/qa_onpolicy.py: rows id/split/ids, first n_heldout = held-out); "
                         "replaces --train-bench/--traces")
    ap.add_argument("--traces", default=None, nargs="+",
                    help="kvt.reason results jsonl(s) on the train bench: B's native traces and/or on-policy traces "
                         "sampled through a mapped cache (interleaved per item)")
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--n-heldout", type=int, required=True)
    ap.add_argument("--trace-tokens", type=int, required=True)
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--eff-batch", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="print the base mapper's held-out KL and exit (no training)")
    ap.add_argument("--key-renorm", action="store_true", help="re-impose B's key RMS-norm on mapped keys (train + infer)")
    ap.add_argument("--copy-docs", action="store_true", help="interleave restatement (copy) items with the trace items")
    ap.add_argument("--alpha", type=float, default=None, help="LoRA scaling alpha (residual x alpha/rank); default none")
    ap.add_argument("--loss-kl", type=float, default=1.0, help="weight of the final-logit KL (KVLingo objective)")
    ap.add_argument("--loss-attn-out", type=float, default=0.0,
                    help="weight of per-layer attention-output relative MSE (HeteroFold's calibration objective)")
    ap.add_argument("--loss-every", type=int, default=1, help="per-layer terms on every N-th layer (+ the last)")
    ap.add_argument("--copy-only", action="store_true", help="train ONLY on restatement items (no traces); held-out "
                    "selection still on trace items (ablation: is recall training alone enough?)")
    ap.add_argument("--prefill-lora-rank", type=int, default=0,
                    help="ALSO train a LoRA on A (every linear layer, alpha = rank) jointly with the map, through the frozen "
                         "B: A learns to write a cache B can read (KV-Prediction style). Saved as <out>.prefill.lora.*; "
                         "kvt.reason transfer arms merge it into A automatically (mapper metadata prefill_lora)")
    ap.add_argument("--copy-beta", type=float, default=0.0, help="KL weight 1+beta on continuation tokens that copy a "
                    "4-gram of the context (training only)")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    out = R.reason_mapper_path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    src = load_model(a.prefill, device=a.device, dtype="bfloat16")
    tgt = load_model(a.decode, device=a.device, dtype="bfloat16")
    for p in (*src.model.parameters(), *tgt.model.parameters()):
        p.requires_grad_(False)
    if a.docs_jsonl:
        docs, doc_ids = [], []
        for fp in a.docs_jsonl:
            for line in Path(fp).read_text().splitlines()[1:]:
                r = json.loads(line)
                docs.append((r["ids"], r["split"]))
                doc_ids.append(r["id"])
    else:
        if not (a.train_bench and a.traces):
            raise SystemExit("pass --train-bench + --traces, or --docs-jsonl")
        docs, doc_ids = build_docs(tgt.tokenizer, a.train_bench, [Path(t) for t in a.traces], a.trace_tokens)
    need = a.n_train + a.n_heldout
    if len(docs) < need:
        raise SystemExit(f"only {len(docs)} training items with traces; need {need}")
    # held-out = whole ITEMS (all of an item's traces) from the front until >= n_heldout docs; never split an item
    ho_ids: list[str] = []
    for iid in doc_ids:
        if sum(i in ho_ids for i in doc_ids) >= a.n_heldout:
            break
        if iid not in ho_ids:
            ho_ids.append(iid)
    ho = set(ho_ids)
    heldout = [d for d, i in zip(docs, doc_ids) if i in ho]
    rest = [(d, i) for d, i in zip(docs, doc_ids) if i not in ho][:a.n_train]
    train, train_ids = [d for d, _ in rest], [i for _, i in rest]
    doc_ids = [i for i in doc_ids if i in ho] + train_ids
    if a.copy_docs or a.copy_only:  # trace, copy, trace, copy, ... (same steps: each trace doc gets half the passes)
        from . import reason as R
        from . import reason_benches  # noqa: F401

        items = {it.id: it for it in R.REASON_BENCHES[a.train_bench].load()}
        copies = [copy_doc(tgt.tokenizer, items[i]) for i in train_ids]
        train = copies if a.copy_only else [d for pair in zip(train, copies) for d in pair]
    with open(out.with_suffix(".sample.txt"), "w") as f:  # for the independent reader: is it really chat + thinking?
        for ids, split in train[:3]:
            f.write("=== PREFIX (A prefills, mapped) ===\n" + tgt.tokenizer.decode(ids[:split]) +
                    "\n=== CONTINUATION (B, supervised) ===\n" + tgt.tokenizer.decode(ids[split:]) + "\n\n")
    base = load_base(a.base, a.prefill, a.decode, a.device)
    cfg = DistillConfig(distill_rank=a.rank, steps=a.steps, lr=a.lr, eff_batch=a.eff_batch, eval_every=a.eval_every,
                        continuation_len=1, key_renorm=a.key_renorm, loss_kl=a.loss_kl, distill_alpha=a.alpha,
                        loss_attn_out=a.loss_attn_out, loss_every=a.loss_every)
    train_dev = torch.device(a.device)
    params, coefs, lora, means = init_trainable(base, cfg, train_dev)
    src_lora: dict = {}
    if a.prefill_lora_rank > 0:
        from .reason_sft import add_lora

        src_lora = add_lora(src.model, a.prefill_lora_rank, float(a.prefill_lora_rank), 0.02, train_dev)
        params = params + [t for ab in src_lora.values() for t in ab]
        print(f"[reason_distill] + prefill LoRA on A: rank {a.prefill_lora_rank}, "
              f"{sum(t.numel() for ab in src_lora.values() for t in ab) / 1e6:.2f}M params", flush=True)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    from .distill import PerLayerCapture

    plc = PerLayerCapture(tgt.model, cfg, train_dev) if a.loss_attn_out > 0 else None
    obj = SplitObjective(src.model, tgt.model, base, cfg, coefs=coefs, lora=lora, means=means, teacher=None, plc=plc,
                         train_dev=train_dev, rt_dtype=runtime_dtype("bfloat16"))
    obj.src_trainable = bool(src_lora)
    all_docs = [*train, *heldout]
    nt = len(train)
    if a.copy_beta > 0:
        obj.weights = {di: copy_weights(ids, split, a.copy_beta) for di, (ids, split) in enumerate(train)}
        frac = sum(float((w > 1).float().mean()) for w in obj.weights.values()) / nt
        print(f"[reason_distill] copy-weighted KL: beta {a.copy_beta}, {frac:.3f} of continuation positions copy", flush=True)

    def heldout_kl() -> float:
        with torch.no_grad():
            v = [float(obj.loss(all_docs[nt + j], nt + j, pure_kl=True)) for j in range(len(heldout))]
        return sum(v) / len(v)

    def snapshot() -> dict:
        src = {("src", k): (x.detach().clone(), y.detach().clone()) for k, (x, y) in src_lora.items()}
        if a.rank > 0:
            return {**src, **{k: (x.detach().clone(), y.detach().clone()) for k, (x, y) in lora.items()}}
        return {**src, **{k: c.detach().clone() for k, c in coefs.items()}}

    curve = []
    best = {"loss": heldout_kl(), "step": -1, "state": snapshot()}
    curve.append((-1, best["loss"]))
    print(f"[reason_distill] {a.out}: base held-out KL {best['loss']:.4f}; {nt} train / {len(heldout)} held-out items, "
          f"mean prefix {sum(s for _, s in train) / nt:.0f} tok, mean continuation "
          f"{sum(len(i) - s for i, s in train) / nt:.0f} tok", flush=True)
    if a.eval_only:
        rec = {"base": a.base, "heldout_kl": best["loss"], "n_heldout": len(heldout), "trace_tokens": a.trace_tokens,
               "traces": a.traces}
        print("[reason_distill] EVAL-ONLY " + json.dumps(rec), flush=True)
        return 0
    t0 = time.time()
    for step in range(a.steps):
        for g in opt.param_groups:
            g["lr"] = _cosine_lr(step, cfg)
        opt.zero_grad()
        tot = 0.0
        for j in range(a.eff_batch):
            di = (step * a.eff_batch + j) % nt
            loss = obj.loss(train[di], di) / a.eff_batch
            loss.backward()
            tot += float(loss)
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
            hk = heldout_kl()
            curve.append((step, hk))
            if hk < best["loss"]:
                best.update(loss=hk, step=step, state=snapshot())
            print(f"[reason_distill] step {step + 1}/{a.steps} train KL {tot:.4f} held-out KL {hk:.4f} "
                  f"(best {best['loss']:.4f} @ {best['step']}) {time.time() - t0:.0f}s "
                  f"gpu_peak {torch.cuda.max_memory_allocated(train_dev) / 2**30:.1f}GiB", flush=True)

    def eff(key: tuple) -> Any:
        if a.rank > 0:
            x, y = best["state"][key]
            return coefs[key] + (1.0 if a.alpha is None else a.alpha / a.rank) * (x @ y)
        return best["state"][key]

    layer_maps = []
    for li, lm in enumerate(base.layer_maps):
        _xk, yk = means[(li, "key")]
        _xv, yv = means[(li, "value")]
        layer_maps.append(TargetLayerMap(target_layer=lm.target_layer, source_layers=lm.source_layers,
                                         key_maps=reslice_layer_affine(lm.key_maps, eff((li, "key")), yk, base.head_dim),
                                         value_maps=reslice_layer_affine(lm.value_maps, eff((li, "value")), yv,
                                                                         base.head_dim)))
    meta = {**base.metadata, "stage": "reason_distilled", "reason_distill": json.dumps(vars(a)),
            "reason_distill_best_step": str(best["step"]), "key_renorm": "1" if a.key_renorm else "0"}
    if src_lora:  # A's LoRA (best step), in kvt/reason_sft.py's format so merge_lora folds it into A at eval
        from safetensors.torch import save_file

        pl = R.reason_mapper_path(f"{a.out}.prefill").with_suffix(".lora.safetensors")
        tensors = {}
        for (_tag, k), (x, y) in [(k, v) for k, v in best["state"].items() if isinstance(k, tuple) and k[0] == "src"]:
            tensors[f"{k}.A"], tensors[f"{k}.B"] = x.contiguous().cpu(), y.contiguous().cpu()
        save_file(tensors, str(pl))
        pl.with_suffix(".json").write_text(json.dumps({"args": {"rank": a.prefill_lora_rank,
                                                                "alpha": float(a.prefill_lora_rank)},
                                                       "trained_with_map": a.out, "best_step": best["step"]}))
        meta["prefill_lora"] = f"{a.out}.prefill"
    art = TransferMapArtifact(source_model_id=base.source_model_id, source_revision=base.source_revision,
                              target_model_id=base.target_model_id, target_revision=base.target_revision,
                              layer_maps=tuple(layer_maps), source_kv_heads=base.source_kv_heads,
                              head_dim=base.head_dim, metadata=meta)
    save_mapper_artifact(art, out)
    record = {"args": vars(a), "best_step": best["step"], "best_heldout_kl": best["loss"], "curve": curve,
              "n_train": nt, "n_heldout": len(heldout), "train_ids": train_ids, "heldout_ids": sorted(ho),
              "digest": art.digest(), "base_digest": base.digest()}
    out.with_suffix(".json").write_text(json.dumps(record, indent=1))
    print(f"[reason_distill] saved {out} (best step {best['step']}, held-out KL {best['loss']:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
