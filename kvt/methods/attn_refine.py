"""Stage-1 attention-output refinement (``ReldepthRidgeConfig.attn_refine``, improve round 4).

The ridge fits each receiver attention slot ``k`` / ``v`` by L2 on its own. Retrieval reads the coupled quantity
``o = softmax(q K^T * scale) V`` under the receiver's queries, so this step refines ``W_k`` and ``W_v`` of every
receiver attention layer jointly for it: Adam on delta-W (init 0, i.e. the ridge) minimises per layer

    L_l = sum ||o_hat - o||^2 / sum ||o||^2,   K_hat = X_k W_k,  V_hat = X_v W_v  (the map's own bf16 apply),

with ``q`` the receiver's NATIVE queries (after q-norm; RoPE applied at their positions, K_hat re-roped at its rows),
causal, GQA grouped as the receiver does it, pre-gate / pre-o_proj; ``o`` the attention output of the receiver's
native ``k`` / ``v``. Layers are independent (native q), so all are trained in one loop over docs. The features X are
built from the source's captured RoPE-free slots and token features exactly as the map reads them at decode. Every
other slot (the DeltaNet targets) is left unchanged.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import Tensor

from kvt.maps import tokfeat
from kvt.maps.artifact import SlotLayerMap, SlotMap

SLOTS = ("k", "v")


def query_positions(length: int, n: int, lo: int, seed: int) -> Tensor:
    """Sorted unique [P] positions, ``n`` stratified uniform draws over ``[lo, length)`` (``lo`` clipped)."""
    lo = max(0, min(lo, length - 1))
    g = torch.Generator().manual_seed(int(seed))
    u = torch.rand(n, generator=g, dtype=torch.float64)
    pos = lo + ((torch.arange(n, dtype=torch.float64) + u) * (length - lo) / n).floor().long()
    return pos.clamp(max=length - 1).unique()


@dataclass
class DocData:
    """One doc's training data: source slot rows by ``(layer, slot)`` ([T, w], RoPE-free, cache dtype), the token ids,
    native queries at ``qpos`` per receiver layer ([P, Hq, D], RoPE-free), the native attention output ``o`` per layer
    ([P, Hq, D] fp32) and its squared norm; optionally the native k / v rows (NRMSE)."""

    ids: Tensor
    src: dict[tuple[int, str], Tensor]
    qpos: Tensor
    q: dict[int, Tensor]
    o: dict[int, Tensor] = field(default_factory=dict)
    o_sq: dict[int, float] = field(default_factory=dict)
    nat: dict[tuple[int, str], Tensor] | None = None

    def nbytes(self) -> int:
        ts = [*self.src.values(), *self.q.values(), *self.o.values(), *(self.nat or {}).values()]
        return sum(t.numel() * t.element_size() for t in ts)


@dataclass
class Geometry:
    """Receiver attention geometry: query / kv heads, head dim, scale and the RoPE codec of ``k``."""

    hq: int
    hkv: int
    d: int
    scale: float
    codec: Any


def receiver_geometry(receiver: Any) -> Geometry:
    attn = receiver._layers()[receiver.attn_layers[0]].self_attn
    hq = int(receiver.model.config.num_attention_heads)
    return Geometry(hq=hq, hkv=int(receiver.n_kv), d=int(receiver.head_dim), scale=float(attn.scaling),
                    codec=receiver.codec)


def rope_rows(codec: Any, x: Tensor, positions: Tensor) -> Tensor:
    """RoPE at ``positions`` [T] on ``x`` [T, H, D] (fp32 in, fp32 out)."""
    return codec.apply(x.transpose(0, 1), positions).transpose(0, 1)


def attend(q: Tensor, K: Tensor, V: Tensor, qpos: Tensor, scale: float) -> Tensor:
    """Causal GQA attention output [P, Hq, D] of roped queries ``q`` [P, Hq, D] at ``qpos`` over roped keys ``K`` and
    values ``V`` [T, Hkv, D] (query head h reads kv head h // (Hq / Hkv), as HF ``repeat_kv``); fp32."""
    P, hq, D = q.shape
    T, hkv, _ = K.shape
    g = hq // hkv
    qg = q.reshape(P, hkv, g, D).permute(1, 2, 0, 3).reshape(hkv, g * P, D)
    s = torch.matmul(qg, K.permute(1, 2, 0)) * scale                               # [hkv, g P, T]
    mask = torch.arange(T, device=q.device)[None, :] > qpos.to(q.device)[:, None]  # [P, T]
    s = s.masked_fill(mask.repeat(g, 1)[None], float("-inf"))
    o = torch.matmul(s.softmax(-1), V.permute(1, 0, 2))                             # [hkv, g P, D]
    return o.reshape(hkv, g, P, D).permute(2, 0, 1, 3).reshape(P, hq, D)


# ------------------------------------------------------------------------------------------------- capture
def capture_doc(source: Any, receiver: Any, ids: Sequence[int], *, src_inputs: Sequence[tuple[int, str]],
                layers: Sequence[int], qpos: Tensor, chunk: int, geo: Geometry, keep_native: bool = False,
                check: bool = False, store: str | torch.device = "cpu") -> tuple[DocData, dict[int, float] | None]:
    """Capture one doc: the source's slot rows ``src_inputs`` (its streamed capture, as the decode-time bridge), the
    receiver's native queries at ``qpos`` (q-norm output hooks) and native k / v of ``layers``; returns the doc with
    ``o`` computed and, with ``check``, the per-layer relative error of the receiver's own post-gate attention output
    vs ``attend(native q, native K, native V) * sigmoid(gate)`` (o_proj input hooks)."""
    x = torch.tensor([list(ids)], dtype=torch.long)
    T = int(x.shape[1])
    rows: dict[tuple[int, str], list[Tensor]] = {k: [] for k in src_inputs if k[1] != tokfeat.TOK}
    with torch.no_grad():
        for part in source.capture_chunks(x.to(source.input_device), stride=1, chunk=chunk):
            for layer, slot in rows:
                rows[(layer, slot)].append(part[slot][layer][0].to(store))
            del part
    src = {k: torch.cat(v) for k, v in rows.items()}
    del rows
    qs: dict[int, list[Tensor]] = {l: [] for l in layers}
    gates: dict[int, list[Tensor]] = {l: [] for l in layers}
    oins: dict[int, list[Tensor]] = {l: [] for l in layers}
    seen = {("q", l): 0 for l in layers} | {("g", l): 0 for l in layers} | {("o", l): 0 for l in layers}
    qcpu = qpos.cpu()

    def pick(kind: str, l: int, m: int) -> Tensor:
        a = seen[(kind, l)]
        seen[(kind, l)] = a + m
        return qcpu[(qcpu >= a) & (qcpu < a + m)] - a

    def qhook(l: int) -> Callable[..., None]:
        def h(_m: Any, _a: tuple, out: Tensor) -> None:      # [B, m, Hq, D]
            sel = pick("q", l, int(out.shape[1]))
            if len(sel):
                qs[l].append(out[0, sel.to(out.device)].detach().to(store))
        return h

    def ghook(l: int) -> Callable[..., None]:
        def h(_m: Any, _a: tuple, out: Tensor) -> None:      # q_proj out [B, m, Hq * 2D]
            sel = pick("g", l, int(out.shape[1]))
            if len(sel):
                o = out[0, sel.to(out.device)].view(len(sel), geo.hq, 2 * geo.d)[..., geo.d:]
                gates[l].append(o.detach().float().cpu())
        return h

    def ohook(l: int) -> Callable[..., None]:
        def h(_m: Any, args: tuple) -> None:                  # o_proj in [B, m, Hq * D]
            a0 = args[0]
            sel = pick("o", l, int(a0.shape[1]))
            if len(sel):
                oins[l].append(a0[0, sel.to(a0.device)].detach().float().cpu().view(len(sel), geo.hq, geo.d))
        return h

    mods = receiver._layers()
    handles = [mods[l].self_attn.q_norm.register_forward_hook(qhook(l)) for l in layers]
    if check:
        handles += [mods[l].self_attn.q_proj.register_forward_hook(ghook(l)) for l in layers]
        handles += [mods[l].self_attn.o_proj.register_forward_pre_hook(ohook(l)) for l in layers]
    natk: dict[int, list[Tensor]] = {l: [] for l in layers}
    natv: dict[int, list[Tensor]] = {l: [] for l in layers}
    rec = getattr(receiver, "record_inputs", None)
    if rec is False:
        receiver.record_inputs = True
    try:
        with torch.no_grad():
            for part in receiver.capture_chunks(x.to(receiver.input_device), stride=1, chunk=chunk):
                for l in layers:
                    natk[l].append(part["k"][l][0])
                    natv[l].append(part["v"][l][0])
                del part
    finally:
        for hd in handles:
            hd.remove()
        if rec is False:
            receiver.record_inputs = False
    doc = DocData(ids=x[0].clone(), src=src, qpos=qcpu.clone(), q={l: torch.cat(qs[l]) for l in layers},
                  nat={} if keep_native else None)
    errs: dict[int, float] | None = {} if check else None
    pos = torch.arange(T)
    with torch.no_grad():
        for l in layers:
            K = torch.cat(natk.pop(l)).float().view(T, geo.hkv, geo.d)
            V = torch.cat(natv.pop(l)).float().view(T, geo.hkv, geo.d)
            dev = K.device
            q = rope_rows(geo.codec, doc.q[l].to(dev).float(), doc.qpos.to(dev))
            o = attend(q, rope_rows(geo.codec, K, pos.to(dev)), V, doc.qpos.to(dev), geo.scale)
            doc.o[l] = o.to(store)
            doc.o_sq[l] = float(o.double().pow(2).sum())
            if keep_native:
                doc.nat[(l, "k")] = K.view(T, -1).to(torch.bfloat16).to(store)    # type: ignore[index]
                doc.nat[(l, "v")] = V.view(T, -1).to(torch.bfloat16).to(store)    # type: ignore[index]
            if errs is not None:
                g = torch.cat(gates[l]).to(dev)
                ref = torch.cat(oins[l]).to(dev)
                mine = o * torch.sigmoid(g)
                errs[l] = float((mine - ref).norm() / ref.norm())
            del K, V, q, o
    return doc, errs


# ------------------------------------------------------------------------------------------------- refine
@dataclass
class LayerMaps:
    """One receiver attention layer's ``k`` and ``v`` ridge maps."""

    layer: int
    k: SlotLayerMap
    v: SlotLayerMap


def doc_features(doc: DocData, lm: SlotLayerMap, tok: Tensor | None, dev: torch.device) -> Tensor:
    """X [T, d_in] bf16 on ``dev`` of ``lm``'s inputs in concat order (``tok`` = the doc's token features)."""
    parts = []
    for layer, slot in lm.inputs:
        if slot == tokfeat.TOK:
            assert tok is not None
            parts.append(tok)
        else:
            parts.append(doc.src[(layer, slot)].to(dev, non_blocking=True))
    return torch.cat([p.to(torch.bfloat16) for p in parts], -1)


def token_block(doc: DocData, emb: Tensor | None, dev: torch.device) -> Tensor | None:
    if emb is None:
        return None
    T = int(doc.ids.shape[0])
    return tokfeat.features(emb, doc.ids[None].to(dev), torch.arange(T, device=dev))[0]


def predict(X: Tensor, W0: Tensor, dW: Tensor | None) -> Tensor:
    """The map's bf16 apply ``X @ W`` (W = W0 + dW rounded to bf16), fp32 out."""
    W = W0 if dW is None else W0 + dW
    return (X @ W.to(torch.bfloat16)).float()


def layer_loss(doc: DocData, l: int, Xk: Tensor, Xv: Tensor, Wk: tuple[Tensor, Tensor | None],
               Wv: tuple[Tensor, Tensor | None], geo: Geometry, dev: torch.device) -> Tensor:
    T = int(Xk.shape[0])
    pos = torch.arange(T, device=dev)
    K = rope_rows(geo.codec, predict(Xk, *Wk).view(T, geo.hkv, geo.d), pos)
    V = predict(Xv, *Wv).view(T, geo.hkv, geo.d)
    qpos = doc.qpos.to(dev)
    q = rope_rows(geo.codec, doc.q[l].to(dev, non_blocking=True).float(), qpos)
    o_hat = attend(q, K, V, qpos, geo.scale)
    return (o_hat - doc.o[l].to(dev, non_blocking=True)).pow(2).sum() / doc.o_sq[l]


def refine(layers: Sequence[LayerMaps], train: Sequence[DocData], held: Sequence[DocData], cfg: Any, geo: Geometry,
           emb: Tensor | None, dev: torch.device, log: Callable[[str], None]) -> tuple[dict[int, tuple[Tensor, Tensor]],
                                                                                       dict[str, Any]]:
    """Adam on delta-W per layer (one step per (doc, layer), all ``queries_per_doc`` queries), epoch chosen by mean
    held-out loss (epoch 0 = the ridge). Returns the chosen fp32 (W_k, W_v) per layer and the record."""
    W0 = {lm.layer: (lm.k.W.to(dev, torch.float32), lm.v.W.to(dev, torch.float32)) for lm in layers}
    dW = {l: (torch.zeros_like(a, requires_grad=True), torch.zeros_like(b, requires_grad=True))
          for l, (a, b) in W0.items()}
    opt = {l: torch.optim.Adam(list(p), lr=cfg.lr, weight_decay=cfg.weight_decay_to_init) for l, p in dW.items()}
    maps = {lm.layer: lm for lm in layers}

    def held_loss(use_delta: bool) -> dict[int, float]:
        acc = {l: 0.0 for l in maps}
        with torch.no_grad():
            for doc in held:
                tok = token_block(doc, emb, dev)
                for l, lm in maps.items():
                    Xk, Xv = doc_features(doc, lm.k, tok, dev), doc_features(doc, lm.v, tok, dev)
                    d = dW[l] if use_delta else (None, None)
                    acc[l] += float(layer_loss(doc, l, Xk, Xv, (W0[l][0], d[0]), (W0[l][1], d[1]), geo, dev))
                    del Xk, Xv
        return {l: v / len(held) for l, v in acc.items()}

    t0 = time.time()
    h0 = held_loss(False)
    mean0 = sum(h0.values()) / len(h0)
    log(f"attn_refine: epoch 0 (ridge) held-out L mean {mean0:.4f} " + " ".join(f"L{l}={v:.4f}" for l, v in h0.items()))
    best = (mean0, 0, {l: v for l, v in h0.items()}, {l: (a.detach().clone(), b.detach().clone()) for l, (a, b) in dW.items()})
    epochs: list[dict[str, Any]] = [{"epoch": 0, "held": h0, "held_mean": mean0, "train": None, "train_mean": None,
                                     "seconds": round(time.time() - t0, 1)}]
    bad = 0
    g = torch.Generator().manual_seed(int(cfg.seed))
    for ep in range(1, int(cfg.epochs_max) + 1):
        t1 = time.time()
        order = torch.randperm(len(train), generator=g).tolist()
        tr = {l: 0.0 for l in maps}
        for i in order:
            doc = train[i]
            with torch.no_grad():
                tok = token_block(doc, emb, dev)
            for l, lm in maps.items():
                Xk, Xv = doc_features(doc, lm.k, tok, dev), doc_features(doc, lm.v, tok, dev)
                loss = layer_loss(doc, l, Xk, Xv, (W0[l][0], dW[l][0]), (W0[l][1], dW[l][1]), geo, dev)
                opt[l].zero_grad(set_to_none=True)
                loss.backward()
                opt[l].step()
                tr[l] += float(loss.detach())
                del Xk, Xv, loss
        tr = {l: v / len(train) for l, v in tr.items()}
        h = held_loss(True)
        hm, tm = sum(h.values()) / len(h), sum(tr.values()) / len(tr)
        epochs.append({"epoch": ep, "held": h, "held_mean": hm, "train": tr, "train_mean": tm,
                       "seconds": round(time.time() - t1, 1)})
        log(f"attn_refine: epoch {ep} ({time.time() - t1:.0f}s) train L mean {tm:.4f} held-out L mean {hm:.4f} "
            + " ".join(f"L{l}={v:.4f}" for l, v in h.items()))
        if hm < best[0]:
            best = (hm, ep, h, {l: (a.detach().clone(), b.detach().clone()) for l, (a, b) in dW.items()})
            bad = 0
        else:
            bad += 1
            if bad >= int(cfg.patience):
                log(f"attn_refine: no new best for {bad} epochs: stop")
                break
    _, ep_best, h_best, d_best = best
    if ep_best == 0:   # the ridge itself, exactly
        out = {l: (maps[l].k.W.float().cpu(), maps[l].v.W.float().cpu()) for l in maps}
    else:
        out = {l: ((W0[l][0] + d_best[l][0]).to(torch.bfloat16).float().cpu(),
                   (W0[l][1] + d_best[l][1]).to(torch.bfloat16).float().cpu()) for l in maps}
    rec: dict[str, Any] = {
        "objective": "per attention layer sum ||softmax(q K_hat^T * scale) V_hat - o||^2 / sum ||o||^2, native q",
        "epoch": ep_best, "held_init": h0, "held_chosen": h_best,
        "held_init_mean": mean0, "held_chosen_mean": best[0],
        "held_rel_drop": 1.0 - best[0] / mean0 if mean0 > 0 else 0.0,
        "epochs": epochs, "train_docs": len(train), "heldout_docs": len(held),
        "W_dtype": "bf16 (rounded, stored fp32)", "seconds": round(time.time() - t0, 1)}
    log(f"attn_refine: chosen epoch {ep_best}: held-out L mean {mean0:.4f} -> {best[0]:.4f} "
        f"({100 * rec['held_rel_drop']:.1f}% lower)")
    return out, rec


def nrmse(docs: Sequence[DocData], layers: Sequence[LayerMaps], Ws: dict[int, tuple[Tensor, Tensor]] | None,
          emb: Tensor | None, dev: torch.device) -> dict[str, Any]:
    """NRMSE of k / v (pooled and per layer) of the ridge (``Ws`` None) or refined maps on docs with native rows."""
    sums: dict[tuple[str, int], list[float]] = {}
    with torch.no_grad():
        for doc in docs:
            assert doc.nat is not None
            tok = token_block(doc, emb, dev)
            for lm in layers:
                for slot, m in (("k", lm.k), ("v", lm.v)):
                    W = m.W.to(dev, torch.float32) if Ws is None else Ws[lm.layer][0 if slot == "k" else 1].to(dev)
                    y = predict(doc_features(doc, m, tok, dev), W, None)
                    nat = doc.nat[(lm.layer, slot)].to(dev).float()
                    a = sums.setdefault((slot, lm.layer), [0.0, 0.0])
                    a[0] += float((y - nat).double().pow(2).sum())
                    a[1] += float(nat.double().pow(2).sum())
    out: dict[str, Any] = {}
    for slot in SLOTS:
        e = sum(v[0] for (s, _), v in sums.items() if s == slot)
        r = sum(v[1] for (s, _), v in sums.items() if s == slot)
        out[slot] = math.sqrt(e / r) if r > 0 else math.nan
        out[f"{slot}_layers"] = {str(l): math.sqrt(v[0] / v[1]) for (s, l), v in sorted(sums.items()) if s == slot}
    return out


def attention_layers(base: SlotMap) -> list[LayerMaps]:
    """The (k, v) map pairs of every receiver attention layer of ``base``."""
    by = {(m.target_layer, m.target_slot): m for m in base.layers if m.target_slot in SLOTS}
    ls = sorted({l for l, _ in by})
    return [LayerMaps(layer=l, k=by[(l, "k")], v=by[(l, "v")]) for l in ls]


def with_weights(base: SlotMap, Ws: dict[int, tuple[Tensor, Tensor]]) -> SlotMap:
    """``base`` with the k / v W of each layer in ``Ws`` replaced; every other layer map unchanged."""
    out = []
    for m in base.layers:
        if m.target_slot in SLOTS and m.target_layer in Ws:
            W = Ws[m.target_layer][SLOTS.index(m.target_slot)]
            out.append(replace(m, W=W.to(m.W.dtype).cpu()))
        else:
            out.append(m)
    return replace(base, layers=tuple(out))


def run(base: SlotMap, cfg: Any, source: Any, receiver: Any, train_ids: Sequence[Sequence[int]],
        held_ids: Sequence[Sequence[int]], *, chunk: int, log: Callable[[str], None],
        nrmse_docs: int = 4, sanity: bool = True) -> tuple[SlotMap, dict[str, Any]]:
    """Capture + refine end to end on loaded ``source`` (token features enabled) and ``receiver``; returns the refined
    map and its record. ``sanity``: the first train doc's native-q reconstruction of the receiver's own attention output
    must be within 1e-2 (relative) on every layer, else RuntimeError."""
    geo = receiver_geometry(receiver)
    layers = attention_layers(base)
    ls = [lm.layer for lm in layers]
    if ls != list(receiver.attn_layers):
        raise ValueError(f"attn_refine: map attention layers {ls} != receiver attention layers {receiver.attn_layers}")
    src_inputs = sorted({i for lm in layers for i in (*lm.k.inputs, *lm.v.inputs)})
    emb = tokfeat.table(source).detach() if any(s == tokfeat.TOK for _, s in src_inputs) else None
    dev = torch.device(receiver.input_device)
    if emb is not None:
        emb = emb.to(dev)
    rec: dict[str, Any] = {"cfg": {k: getattr(cfg, k) for k in cfg.__dataclass_fields__}, "chunk": chunk,
                           "geometry": {"hq": geo.hq, "hkv": geo.hkv, "head_dim": geo.d, "scale": geo.scale}}
    docs: list[DocData] = []
    t0 = time.time()
    all_ids = [*train_ids, *held_ids]
    for i, ids in enumerate(all_ids):
        qpos = query_positions(len(ids), int(cfg.queries_per_doc), int(cfg.query_min), int(cfg.seed) * 100003 + i)
        keep = i < nrmse_docs or i >= len(train_ids)
        doc, errs = capture_doc(source, receiver, ids, src_inputs=src_inputs, layers=ls, qpos=qpos, chunk=chunk,
                                geo=geo, keep_native=keep, check=sanity and i == 0)
        if errs is not None:
            worst = max(errs.values())
            rec["sanity"] = {"doc_tokens": len(ids), "rel_err": errs, "max": worst, "bar": 1e-2}
            log(f"attn_refine sanity: native-q attention output vs the receiver's own (post-gate) rel err max "
                f"{worst:.2e} " + " ".join(f"L{l}={e:.1e}" for l, e in errs.items()))
            if not worst < 1e-2:
                raise RuntimeError(f"attn_refine sanity failed: max rel err {worst:.3e} >= 1e-2 (q / RoPE / scale)")
        for k in list(doc.src):
            doc.src[k] = doc.src[k].pin_memory()
        docs.append(doc)
        log(f"attn_refine capture: doc {i + 1}/{len(all_ids)} ({len(ids)} tokens, {len(qpos)} queries, "
            f"{doc.nbytes() / 2**30:.2f} GiB) at {time.time() - t0:.0f}s")
    rec["capture_seconds"] = round(time.time() - t0, 1)
    train, held = docs[:len(train_ids)], docs[len(train_ids):]
    Ws, rrec = refine(layers, train, held, cfg, geo, emb, dev, log)
    rec.update(rrec)
    nd = [d for d in docs if d.nat is not None]
    rec["nrmse"] = {"docs": {"train": min(nrmse_docs, len(train_ids)), "heldout": len(held_ids)},
                    "ridge_train": nrmse(nd[:min(nrmse_docs, len(train_ids))], layers, None, emb, dev),
                    "refined_train": nrmse(nd[:min(nrmse_docs, len(train_ids))], layers, Ws, emb, dev),
                    "ridge_heldout": nrmse(held, layers, None, emb, dev),
                    "refined_heldout": nrmse(held, layers, Ws, emb, dev)}
    n = rec["nrmse"]
    log(f"attn_refine NRMSE k / v: train ridge {n['ridge_train']['k']:.3f} / {n['ridge_train']['v']:.3f} -> refined "
        f"{n['refined_train']['k']:.3f} / {n['refined_train']['v']:.3f}; held-out ridge {n['ridge_heldout']['k']:.3f} / "
        f"{n['ridge_heldout']['v']:.3f} -> refined {n['refined_heldout']['k']:.3f} / {n['refined_heldout']['v']:.3f}")
    return with_weights(base, Ws), rec
