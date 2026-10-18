"""KVLingo generic map for the GLM-5 pair (1018): glm4.7-flash (47 layers) -> glm5.3 (78 layers), ENTIRE cache mapped.

Both models cache compressed MLA state (kvt/glm5.py). Per layer the map's slots are

* ``key``   = the shared rope key (64 dims): RoPE-stripped with the SOURCE's rotation (theta 1e6), mapped, re-rotated
  with the RECEIVER's (theta 8e6). The models' interleaved RoPE writes the rotated pairs de-interleaved
  (``cat(x_even*cos - x_odd*sin, x_odd*cos + x_even*sin)``), which IS the half-split rotation of the de-interleaved
  content -- so the kvt.rope half-split strip / apply (kvt.modeling.QwenRotaryAdapter, the default convention for these
  model types) inverts / re-applies it exactly, on the model's own cos / sin;
* ``value`` = the latent ``kv_a_layernorm(c_kv)`` (512 dims, no RoPE), mapped as is;
* ``index`` = GLM-5.3's DSA indexer key (128 dims; RoPE on the first 64, the rest pass through: the adapter's partial
  path) on its 21 "full" indexer layers, from the SAME source features as the other two slots ([keys | latents] of the
  band). The indexer only feeds a top-k selection (non-differentiable): it is fitted in stage 1 and NOT trained in
  stage 2 (declared).

Recipe = the generic KVLingo ridge_distill (G2n8-sup1k, sweeps/1018_glm5_sup1k.json), unchanged where it applies:
stage 1 = relative-depth band (target t reads the nu = 8 source layers nearest t*(S-1)/(T-1),
kvt.layer_selection.relative_depth_scores) uncentered ridge (lambda on the raw Gram), from float64 moments over the
base docs at the capture stride; key from the band's keys, latent from the band's latents (as kvt maps K from K and V
from V), index from both. Stage 2 = a rank-16 low-rank correction (A @ B, B = 0 at init) on the key and latent maps,
forward KL to the receiver's own logits over the natural policy turn (tail + turn) of the generic-selfstudy prompts,
AdamW, early stop on the held-out KL (step 0 = the stage-1 map), the receiver frozen (FP8: kvt/fp8_grad.py).

Policy turns (stage-2 data, all THINKING ON -- user decision 2026-10-18): one JSON file ``KVT_GLM5_POLICY``
({"decode", "chat_family", "cont_len", "source", "sampling", "rows": {corpus row id: turn token ids}}): the turn after
``<|assistant|><think>``, ending at a chat stop id or capped at cont_len - 2 (longer turns are truncated to the cap and
counted). Its sha256 goes into the artifact metadata.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FORMAT = "glm5-mla-v1"
KINDS = ("key", "value", "index")
TRAINED_KINDS = ("key", "value")


def is_glm5_pair(prefill: str, decode: str) -> bool:
    from .registry import CUSTOM_LOADERS

    return CUSTOM_LOADERS.get(prefill) == "glm5" and CUSTOM_LOADERS.get(decode) == "glm5"


# ---------------------------------------------------------------------------------------------- artifact
@dataclass
class Glm5Map:
    """Per target layer t: ``source_layers[t]`` (the band) and weights ``"<t>.key"`` [nu*64, 64], ``"<t>.value"``
    [nu*512, 512], ``"<t>.index"`` [nu*576, 128] (index layers only). x @ W, no bias (uncentered)."""

    source_model_id: str
    source_revision: str
    target_model_id: str
    target_revision: str
    source_layers: list[tuple[int, ...]]
    weights: dict[str, Any]
    metadata: dict[str, str] = field(default_factory=dict)

    def digest(self) -> str:
        h = hashlib.sha256()
        h.update(json.dumps({"ids": [self.source_model_id, self.source_revision, self.target_model_id,
                                     self.target_revision], "layers": [list(s) for s in self.source_layers]},
                            sort_keys=True).encode())
        for name in sorted(self.weights):
            t = self.weights[name].detach().to("cpu").contiguous()
            h.update(name.encode())
            h.update(str(tuple(t.shape)).encode())
            h.update(t.float().numpy().tobytes())
        return h.hexdigest()

    @property
    def n_target(self) -> int:
        return len(self.source_layers)

    def has_index(self, t: int) -> bool:
        return f"{t}.index" in self.weights

    def to(self, device: Any) -> "Glm5Map":
        return Glm5Map(self.source_model_id, self.source_revision, self.target_model_id, self.target_revision,
                       list(self.source_layers), {k: v.to(device) for k, v in self.weights.items()},
                       dict(self.metadata))

    def save(self, path: str | Path) -> None:
        from safetensors.torch import save_file

        meta = {"glm5_map": FORMAT, "source_model_id": self.source_model_id, "source_revision": self.source_revision,
                "target_model_id": self.target_model_id, "target_revision": self.target_revision,
                "source_layers": json.dumps([list(s) for s in self.source_layers]),
                "metadata": json.dumps(self.metadata, sort_keys=True), "digest": self.digest()}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        save_file({k: v.detach().to("cpu").float().contiguous() for k, v in self.weights.items()}, str(tmp),
                  metadata=meta)
        tmp.replace(path)

    @classmethod
    def from_tensors(cls, tensors: dict[str, Any], meta: dict[str, str]) -> "Glm5Map":
        if meta.get("glm5_map") != FORMAT:
            raise ValueError(f"not a {FORMAT} map: {meta.get('glm5_map')!r}")
        art = cls(meta["source_model_id"], meta["source_revision"], meta["target_model_id"], meta["target_revision"],
                  [tuple(s) for s in json.loads(meta["source_layers"])], dict(tensors),
                  json.loads(meta.get("metadata", "{}")))
        if meta.get("digest") and art.digest() != meta["digest"]:
            raise ValueError("GLM-5 map digest mismatch (corrupt file?)")
        return art


def load(path: str | Path, *, device: str = "cpu") -> Glm5Map:
    from .artifacts import load_safetensors_robust

    tensors, meta = load_safetensors_robust(path, device=device)
    return Glm5Map.from_tensors(tensors, meta)


# ---------------------------------------------------------------------------------------------- features
def _rope(model: Any) -> Any:
    from .modeling import QwenRotaryAdapter

    return QwenRotaryAdapter(model)


def cache_features(model: Any, rc: Any, *, positions: Any | None = None, index: bool = False) -> dict[str, list]:
    """RoPE-free float32 slots of a RowCache (batch 1): ``key`` [T, 64] and ``value`` [T, 512] per layer, plus
    ``index`` [T, 128] (None on layers without indexer keys) when ``index``; ``positions`` (a slice/index) subsamples
    T, applied after the strip."""
    import torch

    rope = _rope(model)
    out: dict[str, list] = {"key": [], "value": [], "index": []}
    for li, (lat, k_rot) in enumerate(rc):
        pos = torch.arange(int(k_rot.shape[2]), device=k_rot.device)
        kc = rope.strip_keys(k_rot.float(), pos)[0, 0]
        out["key"].append(kc if positions is None else kc[positions])
        lt = lat.float()[0, 0]
        out["value"].append(lt if positions is None else lt[positions])
        if index:
            ix = rc.indexer[li]
            if ix is None:
                out["index"].append(None)
            else:
                ic = rope.strip_keys(ix.float().unsqueeze(1), pos)[0, 0]
                out["index"].append(ic if positions is None else ic[positions])
    return out


def band_inputs(feats: dict[str, list], band: tuple[int, ...]) -> tuple[Any, Any]:
    """(X_key [T, nu*64], X_value [T, nu*512]) of a band; the index slot reads cat(X_key, X_value)."""
    import torch

    return (torch.cat([feats["key"][s] for s in band], dim=-1), torch.cat([feats["value"][s] for s in band], dim=-1))


# ---------------------------------------------------------------------------------------------- stage 1
class Moments:
    """float64 raw moments over all source features X = [key_s | value_s] per source layer (64 + 512 for GLM) and all
    target slots Y (per target layer [key | value | index?]): G = X'X, C = X'Y, Y'Y diagonal, Y sums, n."""

    def __init__(self, n_src: int, src_dims: tuple[int, int], tgt_dims: list[tuple[int, int, int]],
                 device: Any) -> None:
        import torch

        self.n_src, self.src_dims, self.tgt_dims = n_src, src_dims, tgt_dims
        self.fx = sum(src_dims) * n_src
        self.offsets, at = [], 0
        for dk, dv, di in tgt_dims:
            self.offsets.append(at)
            at += dk + dv + di
        self.fy = at
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)  # noqa: E731
        self.G, self.C, self.yy, self.ys, self.n = z(self.fx, self.fx), z(self.fx, self.fy), z(self.fy), z(self.fy), 0
        self.xs = z(self.fx)

    def add(self, src: dict[str, list], tgt: dict[str, list]) -> None:
        import torch

        dev = self.G.device
        x = torch.cat([torch.cat([src["key"][s], src["value"][s]], -1).to(dev, torch.float64)
                       for s in range(self.n_src)], -1)
        ys = []
        for t in range(len(self.tgt_dims)):
            ys += [tgt["key"][t], tgt["value"][t]]
            if tgt["index"] and tgt["index"][t] is not None:
                ys.append(tgt["index"][t])
        y = torch.cat([v.to(dev, torch.float64) for v in ys], -1)
        if x.shape[1] != self.fx or y.shape[1] != self.fy:
            raise ValueError(f"feature widths {x.shape[1]}/{y.shape[1]}, expected {self.fx}/{self.fy}")
        self.G.addmm_(x.T, x)
        self.C.addmm_(x.T, y)
        self.yy += (y * y).sum(0)
        self.ys += y.sum(0)
        self.xs += x.sum(0)
        self.n += int(x.shape[0])

    def x_index(self, band: tuple[int, ...], kind: str) -> Any:
        import torch

        dk, dv = self.src_dims
        parts = []
        for s in band:
            base = (dk + dv) * s
            parts.append(torch.arange(base, base + dk) if kind == "key" else torch.arange(base + dk, base + dk + dv))
        if kind == "index":
            return torch.cat([self.x_index(band, "key"), self.x_index(band, "value")])
        return torch.cat(parts)

    def y_index(self, t: int, kind: str) -> Any:
        import torch

        dk, dv, di = self.tgt_dims[t]
        o = self.offsets[t]
        lo, hi = {"key": (o, o + dk), "value": (o + dk, o + dk + dv), "index": (o + dk + dv, o + dk + dv + di)}[kind]
        return torch.arange(lo, hi)


def _augmented(m: Moments, xi: Any, yi: Any, intercept: bool) -> tuple[Any, Any]:
    """(G, C) of the design restricted to ``xi`` (+ a constant column of ones when ``intercept``: [[G, xs], [xs', n]],
    [[C], [ys]])."""
    import torch

    g, c = m.G[xi][:, xi], m.C[xi][:, yi]
    if not intercept:
        return g, c
    xs = m.xs[xi]
    g = torch.cat([torch.cat([g, xs[:, None]], 1), torch.cat([xs, xs.new_tensor([float(m.n)])])[None]], 0)
    return g, torch.cat([c, m.ys[yi][None]], 0)


def solve_base(acc: Moments, nu: int, lam: float, *, held: Moments | None = None,
               ids: tuple[str, str, str, str], index_intercept: str = "select") -> tuple[Glm5Map, dict]:
    """Uncentered ridge per target layer and slot from the moments: W = (G_II + lam I)^-1 C_IJ. With ``held``:
    held-out NRMSE per slot sqrt(SSE / SST), SSE = sum(yy) - 2 <W, C> + <W, G W> on the held-out moments.

    Index slot only (declared): the indexer key is a LayerNorm WITH bias of a linear map, so it carries a constant the
    uncentered (no-intercept) map of the other slots cannot express. ``index_intercept`` = "select" fits it both
    without and with a per-layer constant term (``"<t>.index_bias"``) and keeps the one with the lower pooled held-out
    index NRMSE (needs ``held``; no held-out -> without); "on" / "off" force it. Both NRMSEs are reported."""
    import torch

    from .layer_selection import relative_depth_scores, select_top_k_source_layers

    n_tgt = len(acc.tgt_dims)
    scores = relative_depth_scores(acc.n_src, n_tgt)
    weights: dict[str, Any] = {}
    bands: list[tuple[int, ...]] = []
    variants = {"key": (False,), "value": (False,), "index": (False, True) if index_intercept == "select" and held
                is not None else ((index_intercept == "on"),)}
    sse = {(k, b): 0.0 for k in KINDS for b in (False, True)}
    sst = {k: 0.0 for k in KINDS}
    fitted: dict[tuple[int, str, bool], Any] = {}
    for t in range(n_tgt):
        band = tuple(select_top_k_source_layers(scores, target_layer=t, k=nu))
        bands.append(band)
        for kind in KINDS:
            if kind == "index" and acc.tgt_dims[t][2] == 0:
                continue
            xi, yi = acc.x_index(band, kind).to(acc.G.device), acc.y_index(t, kind).to(acc.G.device)
            for bias in variants[kind]:
                g, c = _augmented(acc, xi, yi, bias)
                w = torch.linalg.solve(g + lam * torch.eye(g.shape[0], dtype=g.dtype, device=g.device), c)
                fitted[(t, kind, bias)] = w
                if held is not None:
                    hg, hc = _augmented(held, xi, yi, bias)
                    sse[(kind, bias)] += float(held.yy[yi].sum() - 2 * (w * hc).sum() + (w * (hg @ w)).sum())
            if held is not None:
                yy, ys = held.yy[yi], held.ys[yi]
                sst[kind] += float((yy - ys * ys / max(held.n, 1)).sum())
    nr = lambda k, b: math.sqrt(max(sse[(k, b)], 0.0) / sst[k]) if sst[k] > 0 else float("nan")  # noqa: E731
    use_bias = variants["index"][-1] if len(variants["index"]) == 1 else nr("index", True) < nr("index", False)
    for (t, kind, bias), w in fitted.items():
        if kind == "index" and bias != use_bias:
            continue
        if bias:
            weights[f"{t}.{kind}"], weights[f"{t}.{kind}_bias"] = w[:-1].float().cpu(), w[-1].float().cpu()
        else:
            weights[f"{t}.{kind}"] = w.float().cpu()
    art = Glm5Map(*ids, source_layers=bands, weights=weights,
                  metadata={"fit": "ridge_distill", "stage": "base", "center": "false", "nu": str(nu),
                            "layer_scheme": "relative-depth", "ridge_lambda": str(lam), "format": FORMAT,
                            "index_intercept": str(bool(use_bias)).lower(), "index_intercept_rule": index_intercept})
    nrmse: dict = {}
    if held is not None:
        nrmse = {"key": nr("key", False), "value": nr("value", False), "index": nr("index", bool(use_bias))}
        if len(variants["index"]) == 2:
            nrmse["index_no_intercept"], nrmse["index_intercept"] = nr("index", False), nr("index", True)
        tot_sse = sse[("key", False)] + sse[("value", False)] + sse[("index", bool(use_bias))]
        nrmse["pooled"] = math.sqrt(max(tot_sse, 0.0) / sum(sst.values()))
    return art, nrmse


def capture_moments(source: Any, target: Any, docs: list[list[int]], *, stride: int, device: Any,
                    label: str = "") -> Moments:
    """Prefill every doc on both models (chunked, kvt.glm5.prefill), keep positions [::stride] of every slot and
    accumulate the moments on ``device``."""
    import torch

    from .glm5 import prefill

    acc = None
    t0 = time.time()
    for i, doc in enumerate(docs):
        sel = slice(0, len(doc), stride)
        _, src_rc = prefill(source, doc)
        src = cache_features(source, src_rc, positions=sel)
        del src_rc
        _, tgt_rc = prefill(target, doc)
        tgt = cache_features(target, tgt_rc, positions=sel, index=True)
        del tgt_rc
        if acc is None:
            dims = [(int(tgt["key"][t].shape[-1]), int(tgt["value"][t].shape[-1]),
                     0 if tgt["index"][t] is None else int(tgt["index"][t].shape[-1])) for t in range(len(tgt["key"]))]
            acc = Moments(len(src["key"]), (int(src["key"][0].shape[-1]), int(src["value"][0].shape[-1])), dims,
                          device)
        acc.add(src, tgt)
        del src, tgt
        if (i + 1) % 10 == 0 or i + 1 == len(docs):
            print(f"[glm5-map] {label} stage-1 capture {i + 1}/{len(docs)} docs, {acc.n} rows, "
                  f"{time.time() - t0:.0f}s", flush=True)
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return acc


# ---------------------------------------------------------------------------------------------- apply
def map_cache(art: Glm5Map, source: Any, target: Any, src_rc: Any, *, adapters: dict | None = None,
              train_dev: Any = None) -> Any:
    """The receiver's RowCache for the source cache ``src_rc`` (batch 1): every target layer's latent, rope key
    (receiver RoPE re-applied) and, on index layers, indexer key -- placed on that layer's device in the receiver's
    dtype. ``adapters`` {(t, kind): (A, B)} add the trainable low-rank correction (stage 2; differentiable)."""
    import torch

    from .decode import layer_devices
    from .glm5 import RowCache

    dev = train_dev or next(iter(art.weights.values())).device
    feats = cache_features(source, src_rc)
    feats = {k: [None if v is None else v.to(dev).clone() for v in vs] for k, vs in feats.items()}
    T = int(feats["key"][0].shape[0])
    trope = _rope(target)
    devs = layer_devices(target)
    if len(devs) != art.n_target:
        devs = [next(target.parameters()).device] * art.n_target
    dtype = target.get_input_embeddings().weight.dtype
    pairs, index = [], []
    for t, band in enumerate(art.source_layers):
        xk, xv = band_inputs(feats, band)
        out = {}
        for kind, x in (("key", xk), ("value", xv)):
            y = x @ art.weights[f"{t}.{kind}"]
            if adapters is not None and (t, kind) in adapters:
                a, b = adapters[(t, kind)]
                y = y + (x @ a) @ b
            out[kind] = y
        tdev = devs[t]
        pos = torch.arange(T, device=tdev)
        k_rot = trope.apply_keys(out["key"].to(tdev)[None, None], pos).to(dtype)
        lat = out["value"].to(tdev, dtype)[None, None]
        pairs.append((lat, k_rot))
        if art.has_index(t):
            ix = torch.cat([xk, xv], -1) @ art.weights[f"{t}.index"]
            if f"{t}.index_bias" in art.weights:
                ix = ix + art.weights[f"{t}.index_bias"]
            index.append(trope.apply_keys(ix.to(tdev)[None, None], pos)[0, 0].to(dtype)[None])
        else:
            index.append(None)
    return RowCache(pairs, index)


def bridged_prefix_cache(source: Any, target: Any, art: Glm5Map, prefix_tokens: Any) -> Any:
    """kvt.arm.bridged_prefix_cache for the GLM-5 pair: the source prefills (chunked), the map writes the receiver's
    whole cache (latent, rope key, indexer keys)."""
    import torch

    from .glm5 import prefill

    _, src_rc = prefill(source, prefix_tokens)
    with torch.no_grad():
        return map_cache(art, source, target, src_rc).detach()


# ---------------------------------------------------------------------------------------------- stage 2
def frozen_cache(model: Any, rc: Any) -> Any:
    """A DynamicCache of ``model``'s layer types over ``rc`` whose ``update`` / ``update_indexer`` RETURN cat(prefix,
    new) without storing it (kvt.distill.prefix_cache for the GLM-5 cache): a decoder layer re-run in backward
    (activation checkpointing) sees the identical prefix; gradients reach the prefix tensors."""
    import torch

    from .glm5 import to_dynamic

    dyn = to_dynamic(model, rc)
    for layer, (k, v), ix in zip(dyn.layers, rc, rc.indexer):
        layer.update = (lambda ks, vs, *a, _k=k, _v=v, **kw: (torch.cat([_k, ks], dim=-2), torch.cat([_v, vs], dim=-2)))
        if ix is not None:
            layer.update_indexer = lambda new, _i=ix: torch.cat([_i, new], dim=1)
    return dyn


def _logits_on(model: Any, ids: list[int], cache: Any, start: int) -> Any:
    """[m, vocab] logits of ``ids`` (one piece) on ``cache`` at positions start.. (grad as the caller's mode)."""
    import torch

    from .glm5 import input_device

    dev = input_device(model)
    t = torch.tensor([ids], dtype=torch.long, device=dev)
    pos = torch.arange(start, start + len(ids), device=dev).unsqueeze(0)
    return model(input_ids=t, past_key_values=cache, position_ids=pos, use_cache=True).logits[0]


def teacher_logits(target: Any, doc: list[int], cont: int) -> Any:
    """The receiver's own logits over the doc's last ``cont`` positions (native: chunked prefix, then the span)."""
    import torch

    from .glm5 import prefill, to_dynamic

    split = len(doc) - cont
    _, rc = prefill(target, doc[:split])
    with torch.inference_mode():
        return _logits_on(target, doc[split:], to_dynamic(target, rc), split).float()


def doc_kl(source: Any, target: Any, art: Glm5Map, doc: list[int], cont: int, *, adapters: dict | None,
           teacher: Any, train_dev: Any) -> Any:
    """Forward KL(teacher || student) over the doc's last ``cont`` positions; student = the receiver on the mapped
    cache of the prefix (gradients to ``adapters`` when grad is enabled)."""
    from .distill import full_forward_kl, recompute_layers_in_backward
    from .glm5 import prefill

    split = len(doc) - cont
    _, src_rc = prefill(source, doc[:split])
    mapped = map_cache(art, source, target, src_rc, adapters=adapters, train_dev=train_dev)
    del src_rc
    import torch

    with recompute_layers_in_backward(target, enabled=torch.is_grad_enabled()):
        student = _logits_on(target, doc[split:], frozen_cache(target, mapped), split)
    return full_forward_kl(teacher.to(train_dev), student.to(train_dev))


def read_policy(path: str | Path, *, n_rows: int, cap: int, stop_ids: set[int], decode: str = "glm5.3",
                chat_family: str | None = None) -> tuple[dict[int, list[int]], dict]:
    """The KVT_GLM5_POLICY turns by corpus row id (validated: ``decode`` / ``chat_family`` must match the fit; longer
    turns truncated to ``cap``) + stats."""
    raw = Path(path).read_bytes()
    rec = json.loads(raw)
    if rec.get("decode") != decode:
        raise ValueError(f"{path}: policy turns of decode {rec.get('decode')!r}, the fit's receiver is {decode!r}")
    if chat_family is not None and rec.get("chat_family") != chat_family:
        raise ValueError(f"{path}: policy turns in chat family {rec.get('chat_family')!r}, the fit uses {chat_family!r}"
                         " (KVT_GLM5_EFFORT)")
    rows = {int(k): [int(x) for x in v] for k, v in rec["rows"].items()}
    missing = [i for i in range(n_rows) if i not in rows]
    if missing:
        raise ValueError(f"{path}: {len(missing)} of {n_rows} corpus rows have no turn (e.g. {missing[:5]})")
    truncated = 0
    for i, turn in rows.items():
        if not turn:
            raise ValueError(f"{path}: row {i} has an empty turn")
        if any(t in stop_ids for t in turn[:-1]):
            raise ValueError(f"{path}: row {i} has a stop id before its end")
        if len(turn) > cap:
            rows[i], truncated = turn[:cap], truncated + 1
    stats = {"sha256": hashlib.sha256(raw).hexdigest(), "source": rec.get("source"), "rows": n_rows,
             "truncated_to_cap": truncated, "stopped": sum(r[-1] in stop_ids for r in rows.values()),
             "mean_len": sum(map(len, rows.values())) / max(len(rows), 1), "decode": rec.get("decode"),
             "chat_family": rec.get("chat_family")}
    return rows, stats


def stage2_docs(cfg: Any, tok: Any, policy_path: str | Path) -> tuple[list, list, list, list, dict]:
    """(train docs, held-out docs, train conts, held-out conts, policy stats): the generic-selfstudy prompts in the
    GLM5 markup (kvt.reasoning_corpus.distill_docs, the kvt order: train = rows n_heldout.., held-out = rows
    0..n_heldout-1), + the thinking-on tail ``<|assistant|><think>`` + the policy turn; cont = tail + turn."""
    from .chat import for_tokenizer
    from .reasoning_corpus import distill_docs as chat_docs

    fmt = for_tokenizer(tok)
    if not fmt.family.startswith("glm5"):
        raise ValueError(f"GLM-5 stage 2 needs the GLM5 markup, tokenizer family is {fmt.family}")
    tr, he, trc, hec = chat_docs(cfg.data, tok, n_train=cfg.distill_docs, n_heldout=cfg.heldout_docs,
                                 cont_len=cfg.continuation_len, max_len=cfg.distill_seq_len,
                                 mode=cfg.continuation_mode, layout=cfg.chat_layout, draw_len=cfg.distill_draw_len,
                                 min_response=cfg.min_response)
    prompts = [d[:-c] for d, c in zip([*tr, *he], [*trc, *hec])]
    tail = tok.encode(fmt.assistant_open(True), add_special_tokens=False)
    cap = cfg.continuation_len - len(tail)
    n_tr, n_he = len(tr), len(he)
    rows, stats = read_policy(policy_path, n_rows=n_tr + n_he, cap=cap, stop_ids=fmt.stop_ids(tok),
                              chat_family=fmt.family)
    row_of = [n_he + i for i in range(n_tr)] + list(range(n_he))  # fit index -> corpus row id
    docs = [p + tail + rows[r] for p, r in zip(prompts, row_of)]
    conts = [len(tail) + len(rows[r]) for r in row_of]
    stats.update(tail_tokens=len(tail), cap=cap, thinking="all on")
    return docs[:n_tr], docs[n_tr:], conts[:n_tr], conts[n_tr:], stats


def distill(source: Any, target: Any, base: Glm5Map, cfg: Any, train: tuple[list, list], heldout: tuple[list, list],
            *, train_dev: Any, log: Any = print) -> tuple[Glm5Map, dict]:
    """Stage 2 (see the module docstring). Returns (best map with the correction folded in, summary)."""
    from .fp8_grad import fp8_input_grads

    with fp8_input_grads(target):  # EVERY pass (step-0 eval, teacher memo, training) on the same (eager) experts
        return _distill(source, target, base, cfg, train, heldout, train_dev=train_dev, log=log)


def _distill(source: Any, target: Any, base: Glm5Map, cfg: Any, train: tuple[list, list],
             heldout: tuple[list, list], *, train_dev: Any, log: Any) -> tuple[Glm5Map, dict]:
    import random

    import torch

    from .distill import _cosine_lr

    for m in (source, target):  # frozen (kvt.distill does the same): only the adapters train
        for p in m.parameters():
            p.requires_grad_(False)
    rank, init_std = int(cfg.distill_rank), float(cfg.distill_init_std)
    art = base.to(train_dev)
    adapters: dict = {}
    params = []
    for t in range(art.n_target):
        for kind in TRAINED_KINDS:
            w = art.weights[f"{t}.{kind}"]
            a = (torch.randn(w.shape[0], rank, device=train_dev) * init_std).requires_grad_(True)
            b = torch.zeros(rank, w.shape[1], device=train_dev).requires_grad_(True)
            adapters[(t, kind)] = (a, b)
            params += [a, b]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    he_docs, he_conts = heldout
    memo_gb = float(os.environ.get("KVT_TEACHER_MEMO_GB", "64"))
    memo: dict[int, Any] = {}

    def teacher(i: int, doc: list[int], cont: int, held: bool) -> Any:
        key = (held, i)
        if key in memo:
            return memo[key]
        tl = teacher_logits(target, doc, cont).to("cpu", torch.bfloat16)
        used = sum(v.numel() * 2 for v in memo.values()) / 2**30
        if used + tl.numel() * 2 / 2**30 <= memo_gb:  # held-out first (they are asked first), then train docs
            memo[key] = tl
        return tl

    def heldout_kl() -> float:
        with torch.no_grad():
            kls = [float(doc_kl(source, target, art, d, c, adapters=adapters, teacher=teacher(i, d, c, True).float(),
                                train_dev=train_dev)) for i, (d, c) in enumerate(zip(he_docs, he_conts))]
        return sum(kls) / len(kls)

    def snapshot() -> dict:
        return {k: (a.detach().clone(), b.detach().clone()) for k, (a, b) in adapters.items()}

    tr_docs, tr_conts = train
    rng = random.Random(0)
    order: list[int] = []
    best_kl, best_step, best_state = heldout_kl(), 0, snapshot()
    log(f"[glm5-map] stage 2: step 0 (stage-1 map) held-out KL {best_kl:.5f}")
    history = [(0, best_kl)]
    bad, t0, step = 0, time.time(), 0
    for step in range(1, cfg.steps + 1):
        for g in opt.param_groups:
            g["lr"] = _cosine_lr(step - 1, cfg)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(cfg.eff_batch):
            if not order:
                order = list(range(len(tr_docs)))
                rng.shuffle(order)
            i = order.pop()
            loss = doc_kl(source, target, art, tr_docs[i], tr_conts[i], adapters=adapters,
                          teacher=teacher(i, tr_docs[i], tr_conts[i], False).float(),
                          train_dev=train_dev) / cfg.eff_batch
            loss.backward()
            tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            kl = heldout_kl()
            history.append((step, kl))
            improved = kl < best_kl - float(getattr(cfg, "es_min_delta", 0.0) or 0.0)
            if improved:
                best_kl, best_step, best_state, bad = kl, step, snapshot(), 0
            else:
                bad += 1
            log(f"[glm5-map] stage 2 step {step}: train KL {tot:.5f}, held-out KL {kl:.5f} (best {best_kl:.5f} @ "
                f"{best_step}), {time.time() - t0:.0f}s")
            if cfg.stopping == "early_stop" and bad >= cfg.es_patience:
                log(f"[glm5-map] stage 2 early stop at step {step} (patience {cfg.es_patience})")
                break
    weights = dict(art.weights)
    for (t, kind), (a, b) in best_state.items():
        weights[f"{t}.{kind}"] = (art.weights[f"{t}.{kind}"] + a @ b).detach()
    out = Glm5Map(art.source_model_id, art.source_revision, art.target_model_id, art.target_revision,
                  list(art.source_layers), {k: v.cpu() for k, v in weights.items()},
                  {**art.metadata, "stage": "distilled", "distill_best_step": str(best_step),
                   "distill_best_kl": f"{best_kl:.6f}", "distill_step0_kl": f"{history[0][1]:.6f}",
                   "distill_improved": "true" if best_step > 0 else "false", "distill_rank": str(rank),
                   "index_trained": "false"})
    return out, {"history": history, "best_step": best_step, "best_kl": best_kl, "steps_run": step}


# ---------------------------------------------------------------------------------------------- kvt learn
def calib_key(spec: Any) -> str:
    """The store key of a GLM-5 map: the calibration key + the chat family (the effort line is part of every
    stage-2 prompt and eval prompt, so maps fitted under different KVT_GLM5_EFFORT never share a slot)."""
    from .chat import glm5_format

    return f"{spec.key()}-{glm5_format().family}"


def learn(prefill_name: str, decode_name: str, *, spec: Any, ridge_lambda: float, standardize: bool, reuse: bool,
          device: str, dtype: str, fit_device: str | None, calibrate: bool, distill_config: Any) -> Any:
    """``kvt learn --map-method ridge_distill`` for the GLM-5 pair (kvt.learn dispatches here): stage 1 (cached under
    the pair's _base_cache), stage 2 (unless --no-calibrate), recorded in the store like every ridge_distill run."""
    import torch

    from . import store
    from .artifacts import sha256_file
    from .calibration import select_calibration_tokens
    from .distill import DistillConfig
    from .learn import LearnedMapper
    from .registry import load_model, load_tokenizer, resolve

    if standardize:
        raise ValueError("GLM-5 map: standardize is not supported (the recipe is uncentered, unstandardised)")
    cfg = DistillConfig.resolve(distill_config)
    if cfg.center_ridge:
        raise ValueError("GLM-5 map: only the uncentered (paper) base is implemented")
    nu = int(cfg.nu)
    find_kw = dict(lam=ridge_lambda, stride=spec.capture_stride, standardize=standardize, calib_key=calib_key(spec),
                   method="ridge_distill")
    if reuse and (existing := store.find(prefill_name, decode_name, **find_kw)) is not None:
        # the generic guard (kvt.learn._learn_ridge_distill): a base-only request never reuses a distilled map and a
        # distilled request never reuses a base-only one
        sel_path = store.selection_path(prefill_name, decode_name, **find_kw)
        try:
            stored_distilled = bool(json.loads(sel_path.read_text()).get("distilled"))
        except (json.JSONDecodeError, OSError):
            stored_distilled = False
        if not calibrate and stored_distilled:
            raise ValueError(f"{prefill_name}->{decode_name} GLM-5 slot {find_kw['calib_key']} holds a distilled map "
                             "but --no-calibrate was requested (same key, different run)")
        if stored_distilled or not calibrate:
            return LearnedMapper(load(existing.path, device=device), prefill_name, decode_name, existing.k,
                                 existing.path)
    sp, tp = resolve(prefill_name), resolve(decode_name)
    tok = load_tokenizer(prefill_name)
    train_tokens, selection_tokens = select_calibration_tokens(spec, tok)
    dig = hashlib.sha256(json.dumps([train_tokens, selection_tokens]).encode()).hexdigest()[:16]
    base_path = store.pair_dir(prefill_name, decode_name) / "_base_cache" / (
        f"glm5-base-nu{nu}-l{ridge_lambda}-s{spec.capture_stride}-{dig}.safetensors")
    source = load_model(prefill_name, device=device, dtype=dtype).model.eval()
    target = load_model(decode_name, device=device, dtype=dtype).model.eval()
    for m in (source, target):
        for p in m.parameters():
            p.requires_grad_(False)
    stats_dev = torch.device(fit_device or device)
    ids = (sp.model_id, sp.revision, tp.model_id, tp.revision)
    if base_path.exists():
        base = load(base_path)
        nrmse = json.loads(base.metadata.get("heldout_nrmse", "{}"))
        print(f"[glm5-map] stage-1 base from {base_path} (held-out NRMSE {nrmse})", flush=True)
    else:
        acc = capture_moments(source, target, train_tokens, stride=spec.capture_stride, device=stats_dev,
                              label="train")
        held = capture_moments(source, target, selection_tokens, stride=spec.capture_stride, device=stats_dev,
                               label="held-out")
        base, nrmse = solve_base(acc, nu, ridge_lambda, held=held, ids=ids)
        print(f"[glm5-map] stage-1 held-out NRMSE per slot {nrmse}; index intercept "
              f"{base.metadata['index_intercept']} (rule: lower held-out index NRMSE)", flush=True)
        del acc, held
        torch.cuda.empty_cache()
        base.metadata.update(heldout_nrmse=json.dumps(nrmse), base_docs=str(len(train_tokens)),
                             heldout_docs=str(len(selection_tokens)), stride=str(spec.capture_stride))
        base.save(base_path)
        print(f"[glm5-map] stage-1 base: held-out NRMSE {nrmse} -> {base_path}", flush=True)
    art = base
    summary: dict = {}
    if calibrate:
        policy = os.environ.get("KVT_GLM5_POLICY")
        if not policy:
            raise SystemExit("GLM-5 stage 2 needs the policy turns: set KVT_GLM5_POLICY (kvt/glm5_map.py docstring)")
        tr, he, trc, hec, pstats = stage2_docs(cfg, tok, policy)
        if cfg.max_train_docs is not None:
            tr, trc = tr[: cfg.max_train_docs], trc[: cfg.max_train_docs]
        print(f"[glm5-map] stage 2 data: {len(tr)} train + {len(he)} held-out docs, policy {pstats}", flush=True)
        art, summary = distill(source, target, base, cfg, (tr, trc), (he, hec), train_dev=stats_dev)
        art.metadata.update(policy=json.dumps(pstats, sort_keys=True))
    path = store.mapper_path(prefill_name, decode_name, k=nu, **find_kw)
    art.save(path)
    store.record(store.MapperRecord(
        prefill=prefill_name, decode=decode_name, k=nu, nrmse=float(nrmse.get("pooled", float("nan"))),
        ridge_lambda=ridge_lambda, capture_stride=spec.capture_stride, standardize=standardize, calib_key=spec.key(),
        source_model_id=sp.model_id, source_revision=sp.revision, target_model_id=tp.model_id,
        target_revision=tp.revision, path=str(path), sha256=sha256_file(path), digest=art.digest(),
        method="ridge_distill"))
    sel = store.selection_path(prefill_name, decode_name, **find_kw)
    sel.parent.mkdir(parents=True, exist_ok=True)
    sel.write_text(json.dumps({
        "selection_rule": f"ridge_distill (GLM-5 MLA map, kvt/glm5_map.py): relative-depth nu={nu}, then KV-Lingo "
                          "logit-KL self-distillation of the key / latent maps (indexer map: stage 1 only)",
        "calibration": spec.key(), "selected_k": nu, "selected_path": str(path), "selected_digest": art.digest(),
        "distilled": bool(calibrate), "heldout_nrmse": nrmse, "stage2": summary,
        "distill_improved_over_ridge": (summary.get("best_step", 0) > 0) if calibrate else None}, indent=1))
    print(f"[glm5-map] {prefill_name}->{decode_name} nu={nu} {'DISTILLED' if calibrate else 'BASE'} -> "
          f"{art.digest()[:12]} {path}", flush=True)
    return LearnedMapper(art, prefill_name, decode_name, nu, str(path))
