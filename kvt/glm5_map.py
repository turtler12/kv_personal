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
    """RoPE-free slots of a RowCache (batch 1) as float32 tensors holding bf16 values (the stripped keys are rounded
    to bf16, as the Qwen capture stores them): ``key`` [T, 64] and ``value`` [T, 512] per layer, plus ``index``
    [T, 128] (None on layers without indexer keys) when ``index``; ``positions`` (a slice/index) subsamples T, applied
    after the strip."""
    import torch

    rope = _rope(model)
    out: dict[str, list] = {"key": [], "value": [], "index": []}
    for li, (lat, k_rot) in enumerate(rc):
        pos = torch.arange(int(k_rot.shape[2]), device=k_rot.device)
        kc = rope.strip_keys(k_rot.float(), pos)[0, 0].to(torch.bfloat16).float()  # rounded like the Qwen capture
        out["key"].append(kc if positions is None else kc[positions])
        lt = lat.float()[0, 0]
        out["value"].append(lt if positions is None else lt[positions])
        if index:
            ix = rc.indexer[li]
            if ix is None:
                out["index"].append(None)
            else:
                ic = rope.strip_keys(ix.float().unsqueeze(1), pos)[0, 0].to(torch.bfloat16).float()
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


def solve_base(acc: Moments, nu: int, lam: float, *, ids: tuple[str, str, str, str],
               index_intercept: bool = False) -> Glm5Map:
    """Uncentered ridge per target layer and slot from the float64 moments, solved in float32 like the Qwen base
    (kvt.ridge._solve_spd: Cholesky, direct-solve fallback): W = (G_II + lam I)^-1 C_IJ.

    ``index_intercept`` (index slot only, declared): the indexer key is a LayerNorm WITH bias of a linear map, so it
    carries a constant the uncentered (no-intercept) map of the other slots cannot express; True adds a per-layer
    constant term (``"<t>.index_bias"``; a column of ones in the design). :func:`learn` fits both and keeps the one
    with the lower held-out index NRMSE (:func:`heldout_nrmse`)."""
    import torch

    from .layer_selection import relative_depth_scores, select_top_k_source_layers
    from .ridge import _solve_spd

    n_tgt = len(acc.tgt_dims)
    scores = relative_depth_scores(acc.n_src, n_tgt)
    weights: dict[str, Any] = {}
    bands: list[tuple[int, ...]] = []
    for t in range(n_tgt):
        band = tuple(select_top_k_source_layers(scores, target_layer=t, k=nu))
        bands.append(band)
        for kind in KINDS:
            if kind == "index" and acc.tgt_dims[t][2] == 0:
                continue
            bias = kind == "index" and index_intercept
            xi, yi = acc.x_index(band, kind).to(acc.G.device), acc.y_index(t, kind).to(acc.G.device)
            g, c = _augmented(acc, xi, yi, bias)
            g = g.float() + lam * torch.eye(g.shape[0], dtype=torch.float32, device=g.device)
            w = _solve_spd(g, c.float())
            if bias:
                weights[f"{t}.{kind}"], weights[f"{t}.{kind}_bias"] = w[:-1].cpu(), w[-1].cpu()
            else:
                weights[f"{t}.{kind}"] = w.cpu()
    return Glm5Map(*ids, source_layers=bands, weights=weights,
                   metadata={"fit": "ridge_distill", "stage": "base", "center": "false", "nu": str(nu),
                             "layer_scheme": "relative-depth", "ridge_lambda": str(lam), "format": FORMAT,
                             "index_intercept": str(bool(index_intercept)).lower()})


def heldout_nrmse(source: Any, target: Any, arts: dict[str, Glm5Map], docs: list[list[int]], *,
                  label: str = "", resume: Any = None) -> dict[str, dict[str, float]]:
    """Content-space reconstruction NRMSE of each map on the held-out docs at stride 1, as the Qwen base reports it
    (kvt.learn._heldout_nrmse): sqrt(sum (pred - ref)^2 / sum ref^2) per slot and pooled over every slot. ``resume``:
    the running float64 sums are checkpointed after every doc (floats as hex) and a re-run continues."""
    import torch

    from .glm5 import prefill, sync_all
    from .resume import hexf, unhexf

    sums = {n: {k: [0.0, 0.0] for k in KINDS} for n in arts}
    start = 0
    if resume is not None and (st := resume.get("nrmse")) is not None:
        sums = {n: {k: [unhexf(a), unhexf(b)] for k, (a, b) in per.items()} for n, per in st["sums"].items()}
        start = int(st["docs_done"])
    t0 = time.time()
    for i, doc in enumerate(docs):
        if i < start:
            continue
        src = cache_features(source, prefill(source, doc)[1])
        tgt = cache_features(target, prefill(target, doc)[1], index=True)
        with torch.no_grad():
            for name, art in arts.items():
                w = {k: v for k, v in art.weights.items()}
                for t, band in enumerate(art.source_layers):
                    dev = w[f"{t}.key"].device
                    xk, xv = (x.to(dev) for x in band_inputs(src, band))
                    preds = {"key": xk @ w[f"{t}.key"], "value": xv @ w[f"{t}.value"]}
                    if art.has_index(t):
                        preds["index"] = torch.cat([xk, xv], -1) @ w[f"{t}.index"]
                        if f"{t}.index_bias" in w:
                            preds["index"] = preds["index"] + w[f"{t}.index_bias"]
                    for kind, pred in preds.items():
                        ref = tgt[kind][t].to(dev).double()
                        sums[name][kind][0] += float(((pred.double() - ref) ** 2).sum())
                        sums[name][kind][1] += float((ref * ref).sum())
        del src, tgt
        sync_all()
        if resume is not None:
            resume.put("nrmse", {"docs_done": i + 1, "sums": {n: {k: [hexf(a), hexf(b)] for k, (a, b) in per.items()}
                                                             for n, per in sums.items()}})
        if (i + 1) % 8 == 0 or i + 1 == len(docs):
            print(f"[glm5-map] {label} held-out NRMSE docs {i + 1}/{len(docs)}, {time.time() - t0:.0f}s", flush=True)
    out = {}
    for name, per in sums.items():
        r = {k: math.sqrt(a / b) for k, (a, b) in per.items() if b > 0}
        r["pooled"] = math.sqrt(sum(a for a, _ in per.values()) / max(sum(b for _, b in per.values()), 1e-30))
        out[name] = r
    return out


_MOMENT_FIELDS = ("G", "C", "yy", "ys", "xs")


def capture_moments(source: Any, target: Any, docs: list[list[int]], *, stride: int, device: Any,
                    label: str = "", resume: Any = None, every: int = 0) -> Moments:
    """Prefill every doc on both models (chunked, kvt.glm5.prefill), keep positions [::stride] of every slot and
    accumulate the moments on ``device``. ``resume`` (a kvt.resume.ResumeState keyed by the exact docs, models,
    dtype, device and GPU): the moments are checkpointed every ``every`` docs (KVT_GLM5_MOMENTS_EVERY, default 20) and
    a re-run continues after the last checkpointed doc with the stored float64 sums (bitwise the same moments)."""
    import torch

    from .glm5 import prefill, sync_all
    from .resume import crash_point

    every = every or int(os.environ.get("KVT_GLM5_MOMENTS_EVERY", "20"))
    acc, start = None, 0
    if resume is not None and (got := resume.load_tensors("moments")) is not None:
        tensors, entry = got
        acc = Moments(int(entry["n_src"]), tuple(entry["src_dims"]), [tuple(d) for d in entry["tgt_dims"]], device)
        for f in _MOMENT_FIELDS:
            getattr(acc, f).copy_(tensors[f].to(device))
        acc.n, start = int(entry["n"]), int(entry["docs_done"])
        print(f"[glm5-map] {label} stage-1 capture RESUMED after {start}/{len(docs)} docs ({acc.n} rows)", flush=True)
    t0 = time.time()
    for i, doc in enumerate(docs):
        if i < start:
            continue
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
        if resume is not None and ((i + 1) % every == 0 or i + 1 == len(docs)):
            resume.save_tensors("moments", {f: getattr(acc, f) for f in _MOMENT_FIELDS}, docs_done=i + 1, n=acc.n,
                                n_src=acc.n_src, src_dims=list(acc.src_dims),
                                tgt_dims=[list(d) for d in acc.tgt_dims])
        crash_point(f"glm5_stage1:doc{i + 1}")
        if torch.cuda.is_available():
            sync_all()  # the features were copied from the receiver GPUs; finish before releasing their memory
            torch.cuda.empty_cache()
    return acc


# ---------------------------------------------------------------------------------------------- apply
def map_cache(art: Glm5Map, source: Any, target: Any, src_rc: Any, *, adapters: dict | None = None,
              train_dev: Any = None, compute_dtype: Any = None) -> Any:
    """The receiver's RowCache for the source cache ``src_rc`` (batch 1): every target layer's latent, rope key
    (receiver RoPE re-applied) and, on index layers, indexer key -- placed on that layer's device in the receiver's
    dtype. ``adapters`` {(t, kind): (A, B)} add the trainable low-rank correction (stage 2; differentiable).
    ``compute_dtype`` of the features x W products: float32 (default: training and the held-out checks, as Qwen's
    stage 2) or the cache dtype (the eval bridge, as Qwen's; :func:`bridged_prefix_cache`)."""
    import torch

    from .decode import layer_devices
    from .glm5 import RowCache

    dev = train_dev or next(iter(art.weights.values())).device
    feats = cache_features(source, src_rc)
    cdt = compute_dtype or torch.float32
    feats = {k: [None if v is None else v.to(dev, cdt).clone() for v in vs] for k, vs in feats.items()}
    wts = {k: v.to(dev, cdt) for k, v in art.weights.items()}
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
            y = x @ wts[f"{t}.{kind}"]
            if adapters is not None and (t, kind) in adapters:
                a, b = adapters[(t, kind)]
                y = y + (x @ a) @ b
            out[kind] = y
        tdev = devs[t]
        pos = torch.arange(T, device=tdev)
        k_rot = trope.apply_keys(out["key"].to(tdev, torch.float32)[None, None], pos).to(dtype)
        lat = out["value"].to(tdev, dtype)[None, None]
        pairs.append((lat, k_rot))
        if art.has_index(t):
            ix = torch.cat([xk, xv], -1) @ wts[f"{t}.index"]
            if f"{t}.index_bias" in wts:
                ix = ix + wts[f"{t}.index_bias"]
            index.append(trope.apply_keys(ix.to(tdev, torch.float32)[None, None], pos)[0, 0].to(dtype)[None])
        else:
            index.append(None)
    return RowCache(pairs, index)


def bridged_prefix_cache(source: Any, target: Any, art: Glm5Map, prefix_tokens: Any) -> Any:
    """kvt.arm.bridged_prefix_cache for the GLM-5 pair: the source prefills (chunked), the map writes the receiver's
    whole cache (latent, rope key, indexer keys)."""
    import torch

    from .glm5 import prefill

    _, src_rc = prefill(source, prefix_tokens)
    cdt = torch.float32 if os.environ.get("KVT_MAP_FP32") == "1" else target.get_input_embeddings().weight.dtype
    with torch.no_grad():  # the map in the cache dtype, as the Qwen eval bridge (fp32: the KVT_MAP_FP32 diagnostic)
        return map_cache(art, source, target, src_rc, compute_dtype=cdt).detach()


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
        return _logits_on(target, doc[split:], to_dynamic(target, rc), split)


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


def _pad_left_cat(caches: list, width: int) -> Any:
    """One batch RowCache from per-doc RowCaches (batch 1 each), every row's window right-aligned at ``width`` and the
    left filled with zeros (masked by the caller); differentiable in the cached tensors."""
    import torch

    from .glm5 import RowCache

    pairs, index = [], []
    for li in range(len(caches[0])):
        ks, vs, ixs = [], [], []
        for rc in caches:
            k, v = rc[li]
            n = int(k.shape[2])
            ks.append(torch.cat([k.new_zeros((1, 1, width - n, k.shape[-1])), k], dim=2))
            vs.append(torch.cat([v.new_zeros((1, 1, width - n, v.shape[-1])), v], dim=2))
            ix = rc.indexer[li]
            if ix is not None:
                ixs.append(torch.cat([ix.new_zeros((1, width - n, ix.shape[-1])), ix], dim=1))
        pairs.append((torch.cat(ks), torch.cat(vs)))
        index.append(torch.cat(ixs) if ixs else None)
    return RowCache(pairs, index)


def doc_kl_many(source: Any, target: Any, art: Glm5Map, docs: list[list[int]], conts: list[int], *,
                adapters: dict | None, teachers: list, train_dev: Any, pad_id: int = 0) -> list:
    """:func:`doc_kl` for several docs in ONE student forward of the receiver (float-tolerance equal to one doc at a
    time, as kvt.distill's KVT_DISTILL_BATCH): each doc's mapped prefix is left-padded to the longest, its supervised
    span right-padded to the longest; a 2-D mask hides every pad and each row has its own positions. Returns the
    per-doc KLs (differentiable in ``adapters`` when grad is enabled)."""
    import torch

    from .distill import full_forward_kl, recompute_layers_in_backward
    from .glm5 import input_device, prefill

    splits = [len(d) - c for d, c in zip(docs, conts)]
    mapped = []
    for d, sp in zip(docs, splits):
        _, src_rc = prefill(source, d[:sp])
        mapped.append(map_cache(art, source, target, src_rc, adapters=adapters, train_dev=train_dev))
        del src_rc
    width, m = max(splits), max(conts)
    batch = _pad_left_cat(mapped, width)
    del mapped
    dev = input_device(target)
    ids = torch.full((len(docs), m), pad_id, dtype=torch.long, device=dev)
    mask = torch.zeros((len(docs), width + m), dtype=torch.long, device=dev)
    pos = torch.zeros((len(docs), m), dtype=torch.long, device=dev)
    for i, (d, sp, c) in enumerate(zip(docs, splits, conts)):
        ids[i, :c] = torch.tensor(d[sp:], device=dev)
        mask[i, width - sp: width + c] = 1
        pos[i] = sp + torch.arange(m, device=dev)
    with recompute_layers_in_backward(target, enabled=torch.is_grad_enabled()):
        logits = target(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=frozen_cache(target, batch),
                        use_cache=True).logits
    return [full_forward_kl(t.to(train_dev), logits[i, :c].to(train_dev)) for i, (t, c) in enumerate(zip(teachers, conts))]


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
            *, train_dev: Any, log: Any = print, resume: Any = None) -> tuple[Glm5Map, dict]:
    """Stage 2 (see the module docstring). Returns (best map with the correction folded in, summary)."""
    from .fp8_grad import fp8_input_grads

    with fp8_input_grads(target):  # EVERY pass (step-0 eval, teacher memo, training) on the same (eager) experts
        return _distill(source, target, base, cfg, train, heldout, train_dev=train_dev, log=log, resume=resume)


def _save_stage2(resume: Any, step: int, adapters: dict, best_state: dict, opt: Any, tracker: Any,
                 history: list) -> None:
    """Checkpoint the whole stage-2 state at a held-out check (adapters, best snapshot, AdamW state, tracker)."""
    from .resume import hexf

    tensors = {}
    for (t, kind), (a, b) in adapters.items():
        tensors[f"cur.{t}.{kind}.A"], tensors[f"cur.{t}.{kind}.B"] = a, b
    for (t, kind), (a, b) in best_state.items():
        tensors[f"best.{t}.{kind}.A"], tensors[f"best.{t}.{kind}.B"] = a, b
    for i, st in opt.state_dict()["state"].items():
        for name, v in st.items():
            tensors[f"opt.{i}.{name}"] = v.reshape(-1) if v.ndim == 0 else v
    resume.save_tensors("stage2", tensors, step=step)
    resume.put("stage2_meta", {"step": step, "history": [[s, hexf(k)] for s, k in history],
                               "tracker": {"best": hexf(tracker.best), "best_step": tracker.best_step,
                                           "bad": tracker.bad, "curve": {str(k): hexf(v)
                                                                         for k, v in tracker.curve.items()}}})


def _load_stage2(resume: Any, adapters: dict, opt: Any, tracker: Any) -> tuple[int, dict, list] | None:
    """(step, best snapshot, history) of a checkpointed stage 2 (adapters / optimizer / tracker restored in place),
    or None."""
    import torch

    from .resume import unhexf

    meta = resume.get("stage2_meta")
    got = resume.load_tensors("stage2")
    if meta is None or got is None or int(got[1].get("step", -1)) != int(meta["step"]):
        return None
    tensors, _ = got
    best = {}
    with torch.no_grad():
        for (t, kind), (a, b) in adapters.items():
            a.copy_(tensors[f"cur.{t}.{kind}.A"].to(a.device))
            b.copy_(tensors[f"cur.{t}.{kind}.B"].to(b.device))
            best[(t, kind)] = (tensors[f"best.{t}.{kind}.A"].to(a.device), tensors[f"best.{t}.{kind}.B"].to(b.device))
    sd = opt.state_dict()
    for i, p in enumerate(sd["param_groups"][0]["params"]):
        names = sorted({k.split(".", 2)[2] for k in tensors if k.startswith(f"opt.{i}.")})
        if names:
            sd["state"][p] = {n: (tensors[f"opt.{i}.{n}"].reshape(()) if n == "step" else tensors[f"opt.{i}.{n}"])
                              for n in names}
    opt.load_state_dict(sd)
    tr = meta["tracker"]
    tracker.best, tracker.best_step, tracker.bad = unhexf(tr["best"]), tr["best_step"], int(tr["bad"])
    tracker.curve = {int(k): unhexf(v) for k, v in tr["curve"].items()}
    return int(meta["step"]), best, [(int(s), unhexf(k)) for s, k in meta["history"]]


def _distill(source: Any, target: Any, base: Glm5Map, cfg: Any, train: tuple[list, list],
             heldout: tuple[list, list], *, train_dev: Any, log: Any, resume: Any = None) -> tuple[Glm5Map, dict]:
    import torch

    from .distill import _cosine_lr
    from .early_stop import PatienceTracker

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
    # teacher memo (as kvt.distill): the receiver's logits over each doc's supervised span, in the model's dtype, in
    # host RAM up to KVT_TEACHER_MEMO_GB (default 24); held-out docs are asked first
    memo_budget = float(os.environ.get("KVT_TEACHER_MEMO_GB", "24")) * 2**30
    memo: dict = {}
    memo_bytes = [0]

    def teacher(i: int, doc: list[int], cont: int, held: bool) -> Any:
        key = (held, i)
        if key in memo:
            return memo[key]
        tl = teacher_logits(target, doc, cont).to("cpu")
        nb = tl.numel() * tl.element_size()
        if memo_bytes[0] + nb <= memo_budget:
            memo[key], memo_bytes[0] = tl, memo_bytes[0] + nb
        return tl

    hb = max(1, int(os.environ.get("KVT_GLM5_HELDOUT_BATCH", "1")))  # held-out docs per student forward
    tb = max(1, int(os.environ.get("KVT_GLM5_TRAIN_BATCH", "1")))  # training docs per student forward (<= eff_batch)

    def heldout_kl() -> float:
        kls: list[float] = []
        with torch.no_grad():
            for g0 in range(0, len(he_docs), hb):
                idx = list(range(g0, min(g0 + hb, len(he_docs))))
                if len(idx) == 1:
                    i = idx[0]
                    kls.append(float(doc_kl(source, target, art, he_docs[i], he_conts[i], adapters=adapters,
                                            teacher=teacher(i, he_docs[i], he_conts[i], True), train_dev=train_dev)))
                    continue
                ts = [teacher(i, he_docs[i], he_conts[i], True) for i in idx]
                kls += [float(k) for k in doc_kl_many(source, target, art, [he_docs[i] for i in idx],
                                                      [he_conts[i] for i in idx], adapters=adapters, teachers=ts,
                                                      train_dev=train_dev)]
        return sum(kls) / len(kls)

    def snapshot() -> dict:
        return {k: (a.detach().clone(), b.detach().clone()) for k, (a, b) in adapters.items()}

    tr_docs, tr_conts = train
    n_train = len(tr_docs)
    # early stop (as kvt.distill): kvt.early_stop.PatienceTracker over the held-out KL, step 0 = the stage-1 map
    tracker = PatienceTracker(cfg.es_patience, cfg.es_min_delta)
    from .resume import crash_point

    loaded = _load_stage2(resume, adapters, opt, tracker) if resume is not None else None
    if loaded is not None:
        start, best_state, history = loaded
        log(f"[glm5-map] stage 2 RESUMED after step {start} (best held-out KL {tracker.best:.5f} @ "
            f"{tracker.best_step}, {tracker.bad} checks without a new best)")
    else:
        kl0 = heldout_kl()
        tracker.update(0, kl0)
        best_state = snapshot()
        log(f"[glm5-map] stage 2: step 0 (stage-1 map) held-out KL {kl0:.5f}")
        history, start = [(0, kl0)], 0
        if resume is not None:
            _save_stage2(resume, 0, adapters, best_state, opt, tracker, history)
    stopped_by_file = False
    t0, step = time.time(), start
    for step in range(start + 1, cfg.steps + 1):
        if cfg.stopping == "early_stop" and tracker.exhausted:  # a resume after the stopping check
            step -= 1
            break
        for g in opt.param_groups:
            g["lr"] = _cosine_lr(step - 1, cfg)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        idx = [((step - 1) * cfg.eff_batch + j) % n_train for j in range(cfg.eff_batch)]  # the Qwen order
        if tb > 1:  # equal-length docs share a forward (sum over docs is order-free), as kvt.distill's batch path
            idx = sorted(idx, key=lambda i: (len(tr_docs[i]), tr_conts[i]))
        for g0 in range(0, len(idx), tb):
            grp = idx[g0:g0 + tb]
            if len(grp) == 1:
                i = grp[0]
                losses = [doc_kl(source, target, art, tr_docs[i], tr_conts[i], adapters=adapters,
                                 teacher=teacher(i, tr_docs[i], tr_conts[i], False), train_dev=train_dev)]
            else:
                losses = doc_kl_many(source, target, art, [tr_docs[i] for i in grp], [tr_conts[i] for i in grp],
                                     adapters=adapters, teachers=[teacher(i, tr_docs[i], tr_conts[i], False)
                                                                  for i in grp], train_dev=train_dev)
            loss = torch.stack([x.reshape(()) for x in losses]).sum() / cfg.eff_batch
            loss.backward()
            tot += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            kl = heldout_kl()
            history.append((step, kl))
            if tracker.update(step, kl):
                best_state = snapshot()
            log(f"[glm5-map] stage 2 step {step}: train KL {tot:.5f}, held-out KL {kl:.5f} (best {tracker.best:.5f} @ "
                f"{tracker.best_step}), {time.time() - t0:.0f}s")
            if resume is not None:
                _save_stage2(resume, step, adapters, best_state, opt, tracker, history)
            crash_point(f"glm5_stage2:step{step}")
            if cfg.stopping == "early_stop" and tracker.exhausted:
                log(f"[glm5-map] stage 2 early stop at step {step} (patience {cfg.es_patience})")
                break
            stop_file = os.environ.get("KVT_DISTILL_STOP_FILE")  # wall-clock stop at a held-out check (as kvt.distill)
            if stop_file and os.path.exists(stop_file):
                stopped_by_file = True
                log(f"[glm5-map] stage 2 STOPPED by {stop_file} at step {step} (NOT converged: {tracker.bad} checks "
                    f"without a new best); best held-out KL {tracker.best:.5f} @ {tracker.best_step}")
                break
    best_kl, best_step = tracker.best, int(tracker.best_step or 0)
    weights = dict(art.weights)
    for (t, kind), (a, b) in best_state.items():
        weights[f"{t}.{kind}"] = (art.weights[f"{t}.{kind}"] + a @ b).detach()
    out = Glm5Map(art.source_model_id, art.source_revision, art.target_model_id, art.target_revision,
                  list(art.source_layers), {k: v.cpu() for k, v in weights.items()},
                  {**art.metadata, "stage": "distilled", "distill_best_step": str(best_step),
                   "distill_best_kl": f"{best_kl:.6f}", "distill_step0_kl": f"{history[0][1]:.6f}",
                   "distill_improved": "true" if best_step > 0 else "false", "distill_rank": str(rank),
                   "index_trained": "false", "distill_es_curve": tracker.curve_json(),
                   "distill_stop_step": str(step), "distill_stopped_by_file": str(stopped_by_file).lower()})
    return out, {"history": history, "best_step": best_step, "best_kl": best_kl, "steps_run": step,
                 "stopped_by_file": stopped_by_file}


# ---------------------------------------------------------------------------------------------- kvt learn
def calib_key(spec: Any) -> str:
    """The store key of a GLM-5 map: the calibration key + the chat family (the effort line is part of every
    stage-2 prompt and eval prompt, so maps fitted under different KVT_GLM5_EFFORT never share a slot)."""
    from .chat import glm5_format

    return f"{spec.key()}-{glm5_format().family}"


# DistillConfig fields this path reads (with the values it accepts); every other field must be at its default,
# else the run would silently differ from what its config says (kvt.distill reads them; this path does not)
_READ = {"nu", "distill_rank", "distill_init_std", "steps", "lr", "weight_decay", "warmup_frac", "lr_schedule",
         "stopping", "es_patience", "es_min_delta", "grad_clip", "eff_batch", "distill_docs", "heldout_docs",
         "distill_seq_len", "distill_draw_len", "continuation_len", "eval_every", "max_train_docs", "data",
         "chat_layout", "min_response", "continuation_mode", "continuation_source",
         "doc_overlap"}  # doc_overlap: not read by the chat-corpus path (Qwen's neither)
_REQUIRED = {"continuation_source": "policy", "continuation_mode": "natural", "chat_layout": "prompt"}


def check_config(cfg: Any) -> None:
    """Raise unless ``cfg`` is a configuration this path implements (see _READ / _REQUIRED)."""
    import dataclasses

    from .distill import DistillConfig

    default = DistillConfig()
    bad = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)
           if f.name not in _READ and getattr(cfg, f.name) != getattr(default, f.name)}
    bad.update({k: getattr(cfg, k) for k, v in _REQUIRED.items() if getattr(cfg, k) != v})
    if not str(cfg.data).startswith("reasoning:"):
        bad["data"] = cfg.data
    if cfg.lr_schedule not in ("constant", "cosine") or cfg.stopping not in ("early_stop", "fixed_best"):
        bad.update(lr_schedule=cfg.lr_schedule, stopping=cfg.stopping)
    if bad:
        raise ValueError(f"GLM-5 map (kvt/glm5_map.py) does not implement these learned-stage settings: {bad}")


def stage1_states(prefill: str, decode: str, spec: Any, train_tokens: Any, selection_tokens: Any, *, bkey: str,
                  ridge_lambda: float, standardize: bool, dtype: str, fit_device_type: str, chat: str,
                  stats_dev: Any) -> tuple[Any, Any]:
    """(moments state, held-out NRMSE state) of a stage-1 fit.

    The moments (G = X'X over EVERY source feature, 47 layers x 576, and C = X'Y over EVERY receiver slot) do not
    depend on nu, lambda or the index intercept: their state is keyed by ``kvt.basecache.base_key("glm5_moments", ...)``
    WITHOUT nu / chat, so a fit with another nu on the same docs / models / dtype / device / GPU / torch re-solves from
    them (minutes) instead of recapturing (~3.5 h). Found, in order: that state; the pre-2026-10-19 state of this fit's
    own base key (``glm5_stage1-<base key>``: a restart of a fit begun with older code); a kept copy named by
    KVT_GLM5_MOMENTS_IMPORT (a directory with that older state.json + its moments file; accepted only if its base key
    equals this run's base key at SOME nu -- i.e. every other key field matches). The NRMSE sums depend on the maps,
    so they are keyed by the full base key (nu included)."""
    import shutil

    from . import basecache
    from .resume import ResumeState, device_identity

    gpu = device_identity(stats_dev)
    tsha = basecache.tokens_digest(train_tokens, selection_tokens)
    mkey, _ = basecache.base_key("glm5_moments", prefill, decode, spec, ridge_lambda=ridge_lambda,
                                 standardize=standardize, dtype=dtype, fit_device_type=fit_device_type,
                                 tokens_sha=tsha)
    rs_mom = ResumeState(prefill, decode, f"glm5_moments-{mkey}", {"kind": "glm5_moments", "moments_key": mkey,
                                                                     "gpu": gpu})
    if rs_mom.get("tensors:moments") is None:
        legacy = ResumeState(prefill, decode, f"glm5_stage1-{bkey}", {"kind": "glm5_stage1", "base_key": bkey,
                                                                      "gpu": gpu})
        entry = legacy.get("tensors:moments")
        imp = os.environ.get("KVT_GLM5_MOMENTS_IMPORT")
        if entry is None and imp:
            raw = json.loads((Path(imp) / "state.json").read_text())
            want = raw.get("fields", {}).get("base_key")
            n_src = 64  # any nu the import could have been fitted with
            ok = raw.get("fields", {}).get("gpu") == gpu and any(
                basecache.base_key("glm5_base", prefill, decode, spec, ridge_lambda=ridge_lambda,
                                   standardize=standardize, dtype=dtype, fit_device_type=fit_device_type,
                                   tokens_sha=tsha, nu=n, chat=chat)[0] == want for n in range(1, n_src + 1))
            if not ok:
                raise ValueError(f"KVT_GLM5_MOMENTS_IMPORT={imp}: its base key {want} is not this run's at any nu "
                                 "(other docs / models / dtype / device / GPU / torch)")
            entry = dict(raw["entries"]["tensors:moments"])
            src = Path(imp) / Path(entry["path"]).name
            rs_mom.dir.mkdir(parents=True, exist_ok=True)
            dst = rs_mom.dir / "moments.safetensors"
            if not dst.exists():
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copyfile(src, dst)
            entry["path"] = str(dst)
            print(f"[glm5-map] stage-1 moments imported from {imp} ({entry.get('docs_done')} docs)", flush=True)
        if entry is not None:
            rs_mom.put("tensors:moments", entry)
    rs_nr = ResumeState(prefill, decode, f"glm5_nrmse-{bkey}", {"kind": "glm5_nrmse", "base_key": bkey, "gpu": gpu})
    return rs_mom, rs_nr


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
    check_config(cfg)  # center_ridge / adapter / losses / teacher / ... at the implemented values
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
    from . import basecache

    sp, tp = resolve(prefill_name), resolve(decode_name)
    tok = load_tokenizer(prefill_name)
    train_tokens, selection_tokens = select_calibration_tokens(spec, tok)
    # the base-cache key of the Qwen path (kvt.basecache.base_key: docs digest, revisions, dtype, device, GPU, torch)
    bkey, bfields = basecache.base_key("glm5_base", prefill_name, decode_name, spec, ridge_lambda=ridge_lambda,
                                       standardize=standardize, dtype=dtype, fit_device_type=torch.device(
                                           fit_device or device).type,
                                       tokens_sha=basecache.tokens_digest(train_tokens, selection_tokens), nu=nu,
                                       chat=calib_key(spec).rsplit("-", 1)[-1])
    base_path = store.pair_dir(prefill_name, decode_name) / "_base_cache" / f"glm5_base-{bkey}.safetensors"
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
        rs_mom, rs_nr = stage1_states(prefill_name, decode_name, spec, train_tokens, selection_tokens, bkey=bkey,
                                      ridge_lambda=ridge_lambda, standardize=standardize, dtype=dtype,
                                      fit_device_type=torch.device(fit_device or device).type,
                                      chat=calib_key(spec).rsplit("-", 1)[-1], stats_dev=stats_dev)
        acc = capture_moments(source, target, train_tokens, stride=spec.capture_stride, device=stats_dev,
                              label="train", resume=rs_mom)
        arts = {"no_intercept": solve_base(acc, nu, ridge_lambda, ids=ids, index_intercept=False),
                "index_intercept": solve_base(acc, nu, ridge_lambda, ids=ids, index_intercept=True)}
        del acc
        torch.cuda.empty_cache()
        arts = {k: v.to(stats_dev) for k, v in arts.items()}
        per = heldout_nrmse(source, target, arts, selection_tokens, label="stage-1", resume=rs_nr)
        pick = "index_intercept" if per["index_intercept"]["index"] < per["no_intercept"]["index"] else "no_intercept"
        base = arts[pick].to("cpu")
        nrmse = {**per[pick], "index_no_intercept": per["no_intercept"]["index"],
                 "index_intercept": per["index_intercept"]["index"]}
        print(f"[glm5-map] stage-1 held-out NRMSE (stride 1, sqrt(sum err^2 / sum ref^2)) {nrmse}; index intercept "
              f"{base.metadata['index_intercept']} (rule: lower held-out index NRMSE)", flush=True)
        del arts
        base.metadata.update(heldout_nrmse=json.dumps(nrmse), base_docs=str(len(train_tokens)),
                             heldout_docs=str(len(selection_tokens)), stride=str(spec.capture_stride),
                             base_key=bkey, base_key_fields=json.dumps(bfields, sort_keys=True))
        base.save(base_path)
        rs_nr.clear()  # the base cache file is the stage-1 result; the MOMENTS are kept (nu-free: another nu
        # re-solves from them instead of recapturing; delete <resume root>/<pair>/glm5_moments-* to free ~16 GB)
        print(f"[glm5-map] stage-1 base -> {base_path}", flush=True)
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
        from .resume import ResumeState, device_identity, tokens_sha

        rs2 = ResumeState(prefill_name, decode_name, f"glm5_stage2-{find_kw['calib_key']}",
                          {"kind": "glm5_stage2", "base": base.digest(), "cfg": repr(cfg), "docs": tokens_sha(tr + he),
                           "conts": [*trc, *hec], "policy": pstats["sha256"], "gpu": device_identity(stats_dev)})
        art, summary = distill(source, target, base, cfg, (tr, trc), (he, hec), train_dev=stats_dev, resume=rs2)
        art.metadata.update(policy=json.dumps(pstats, sort_keys=True))
    path = store.mapper_path(prefill_name, decode_name, k=nu, **find_kw)
    art.save(path)
    store.record(store.MapperRecord(
        prefill=prefill_name, decode=decode_name, k=nu, nrmse=float(nrmse.get("pooled", float("nan"))),
        ridge_lambda=ridge_lambda, capture_stride=spec.capture_stride, standardize=standardize,
        calib_key=find_kw["calib_key"],
        source_model_id=sp.model_id, source_revision=sp.revision, target_model_id=tp.model_id,
        target_revision=tp.revision, path=str(path), sha256=sha256_file(path), digest=art.digest(),
        method="ridge_distill"))
    sel = store.selection_path(prefill_name, decode_name, **find_kw)
    sel.parent.mkdir(parents=True, exist_ok=True)
    sel.write_text(json.dumps({
        "selection_rule": f"ridge_distill (GLM-5 MLA map, kvt/glm5_map.py): relative-depth nu={nu}, then KV-Lingo "
                          "logit-KL self-distillation of the key / latent maps (indexer map: stage 1 only)",
        "calibration": find_kw["calib_key"], "selected_k": nu, "selected_path": str(path), "selected_digest": art.digest(),
        "distilled": bool(calibrate), "heldout_nrmse": nrmse, "stage2": summary,
        "distill_improved_over_ridge": (summary.get("best_step", 0) > 0) if calibrate else None}, indent=1))
    if calibrate:
        rs2.clear()  # the map is saved and recorded
    print(f"[glm5-map] {prefill_name}->{decode_name} nu={nu} {'DISTILLED' if calibrate else 'BASE'} -> "
          f"{art.digest()[:12]} {path}", flush=True)
    return LearnedMapper(art, prefill_name, decode_name, nu, str(path))
