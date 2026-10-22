"""Stage-1 diagnostics of qwen3.5-0.8b__qwen3.5-4b:sup1k at given nu (blocks) on the 32 held-out select docs.

Reads the base maps the nu sweep wrote (stage-1 resume units of each nu's recipe) and, per select doc (32768 tokens):
* content space, per (slot, target layer): held-out R^2 centred (per-dim means of the held-out targets) and uncentred,
  NRMSE; maps applied in float32 to bf16-rounded features (as the canonical held-out NRMSE, select stride 1);
* DeltaNet derived (mapped slots in bf16 = the cache path): post conv1d+SiLU+L2 cosine of k (and q) per layer;
  per head bias / RMS of g = log alpha, beta error, alpha distribution / memory horizon;
* state level: rebuilt-S relative Frobenius error and readout error ||S^T q - S_true^T q|| / ||S_true^T q|| (q = B's
  true next-token q, post conv/SiLU/L2) at prefix lengths 1k / 4k / 16k / 32766, all DeltaNet slots mapped and one
  slot mapped at a time (others true);
* NLL of token L-1 (cache of [0, L-2), decode token L-2): natives 4B / 0.8B, oracle (true slots -> from_slots),
  all mapped, oracle-S + mapped attention, mapped-S + oracle attention, zero-S (+ mapped / oracle attention), and
  one DeltaNet slot mapped at a time (rest oracle).
Writes <out>/diag.json and <out>/diag.md.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

from kvt.config.keys import job_key
from kvt.config.schema import SpeedConfig
from kvt.fit import BASE_MAP, Models, config_context, fit_inputs, stage1_key
from kvt.maps.artifact import SlotMap
from kvt.methods.nrmse import _predict
from kvt.stats.moments import round_features
from kvt.store.checkpoint import Checkpoint

PAIR, MAP = "qwen3.5-0.8b__qwen3.5-4b", "sup1k"
DELTA = ("q_pre", "k_pre", "v_pre", "a", "b")
ATTN = ("k", "v")
LENGTHS = (1024, 4096, 16384, 32766)
S_VARIANTS = {"all": ("k_pre", "v_pre", "a", "b"), "k_pre": ("k_pre",), "v_pre": ("v_pre",), "a": ("a",),
              "b": ("b",)}


def load_map(fi, nu: int) -> SlotMap:
    key = stage1_key(fi.ctx, replace(fi.method.stage1, nu=nu), fi.src, fi.tgt, fi.schemes, fi.docs.sha, fi.stats_key)
    ck = Checkpoint(job_key("stage1", key, {}), {"docs": fi.docs.sha}, owner=key)
    return SlotMap.load(ck.root / BASE_MAP)


def conv_silu(la, qkv: torch.Tensor) -> torch.Tensor:
    from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn

    return causal_conv1d_fn(qkv.transpose(1, 2), la.conv1d.weight.squeeze(1), la.conv1d.bias,
                            activation=la.activation).transpose(1, 2)


class RefConv:
    """Inside: HF's torch reference conv (``causal_conv1d_fn`` / ``_update`` .__wrapped__), the path the running
    nu-sweep process took (causal-conv1d was not installed when it started); outside: the fused kernel."""

    def __enter__(self) -> None:
        import transformers.models.qwen3_5.modeling_qwen3_5 as mq

        self.saved = (mq.causal_conv1d_fn, mq.causal_conv1d_update)
        mq.causal_conv1d_fn = mq.causal_conv1d_fn.__wrapped__
        mq.causal_conv1d_update = mq.causal_conv1d_update.__wrapped__

    def __exit__(self, *a: object) -> None:
        import transformers.models.qwen3_5.modeling_qwen3_5 as mq

        mq.causal_conv1d_fn, mq.causal_conv1d_update = self.saved


def l2n(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def cat_qkv(sl, i: int) -> torch.Tensor:
    return torch.cat([sl["q_pre"][i], sl["k_pre"][i], sl["v_pre"][i]], dim=-1)


def mix(true, mapped, which: tuple[str, ...], P: int, zero: tuple[str, ...] = ()):
    out = {}
    for s, per in true.items():
        src = mapped if s in which else true
        out[s] = [None if t is None else (torch.zeros_like(t[:, :P]) if s in zero else src[s][i][:, :P])
                  for i, t in enumerate(per)]
    return out


def boundary_nll(tgt, cache, ids: torch.Tensor, P: int) -> float:
    logits = tgt.forward(ids[:, P:P + 1], cache, position_ids=torch.tensor([[P]], device=tgt.input_device)).logits
    return float(F.cross_entropy(logits[:, -1, :].float(), ids[:, P + 1]).item())


class Acc:
    """float64 accumulators on the device, keyed by name."""

    def __init__(self) -> None:
        self.t: dict[str, torch.Tensor] = {}

    def add(self, k: str, v: torch.Tensor) -> None:
        v = v.double()
        self.t[k] = v if k not in self.t else self.t[k] + v

    def get(self, k: str) -> torch.Tensor:
        return self.t[k].cpu()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nus", default="2")
    ap.add_argument("--docs", type=int, default=32)
    ap.add_argument("--s-docs", type=int, default=32, help="docs of the state-level part")
    ap.add_argument("--out", default="scratchpads/qwen35/results/diag")
    a = ap.parse_args()
    nus = [int(x) for x in a.nus.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fi = fit_inputs(config_context((PAIR,)), PAIR, MAP)
    src, tgt = Models(fi, SpeedConfig().over(fi.pair.speed), train=False, devices=None)()
    dev = tgt.input_device
    maps32 = {nu: load_map(fi, nu).to(dev) for nu in nus}
    maps16 = {nu: m.to(dev, torch.bfloat16) for nu, m in maps32.items()}
    tc = tgt.cache
    la_of = {i: tgt.model.model.layers[i].linear_attn for i in tgt.delta_layers}
    acc = {nu: Acc() for nu in nus}
    samples: dict[str, list[torch.Tensor]] = {}          # alpha / cosine subsamples (shared alpha; per nu cosines)
    nll: dict[str, list[float]] = {}
    docs = fi.docs.select[: a.docs]
    t0 = time.time()
    for di, d in enumerate(docs):
        ids = torch.tensor([list(d.ids)], dtype=torch.long, device=dev)
        T = ids.shape[1]
        P = T - 2
        with torch.no_grad():
            # natives (cache of [0, P), decode token P)
            for name, m in (("native_4b", tgt), ("native_0.8b", src)):
                c = m.prefill(ids[:, :P].to(m.input_device), logits_to_keep=1).cache
                nll.setdefault(name, []).append(boundary_nll(m, c, ids.to(m.input_device), P))
                del c
            s_full = src.capture_slots(ids.to(src.input_device), stride=1)
            t_full = tgt.capture_slots(ids, stride=1)
            pos = torch.arange(P, dtype=torch.long)
            c = tgt.from_slots(mix(t_full, t_full, (), P), positions=pos, dtype=tgt.dtype, frozen=False)
            nll.setdefault("oracle_slots", []).append(boundary_nll(tgt, c, ids, P))
            del c
            with RefConv():
                c = tgt.from_slots(mix(t_full, t_full, (), P), positions=pos, dtype=tgt.dtype, frozen=False)
                nll.setdefault("oracle_slots_refconv", []).append(boundary_nll(tgt, c, ids, P))
                del c
            c = tgt.from_slots(mix(t_full, t_full, (), P, zero=DELTA), positions=pos, dtype=tgt.dtype, frozen=False)
            nll.setdefault("zeroS_oracle_attn", []).append(boundary_nll(tgt, c, ids, P))
            del c
            # true per-layer quantities shared by every nu
            g_true, beta_true, x_true = {}, {}, {}
            for i, la in la_of.items():
                g_true[i] = -la.A_log.float().exp() * F.softplus(t_full["a"][i][0].float() + la.dt_bias)   # [T, Hv]
                beta_true[i] = t_full["b"][i][0].float().sigmoid()
                samples.setdefault(f"alpha.{i}", []).append(g_true[i][::16].exp().cpu())
            for nu in nus:
                A = acc[nu]
                # content space R^2 / NRMSE (fp32 maps on bf16-rounded features)
                s_r, t_r = ({k: [None if x is None else round_features(x) for x in v] for k, v in sl.items()}
                            for sl in (s_full, t_full))
                for lm in maps32[nu].layers:
                    x = torch.cat([s_r[s][l] for l, s in lm.inputs], dim=-1)
                    pred = _predict(lm, x.reshape(-1, x.shape[-1])).double()
                    y = t_r[lm.target_slot][lm.target_layer].reshape(pred.shape).double()
                    key = f"{lm.target_slot}.{lm.target_layer}"
                    A.add(f"sse.{key}", ((pred - y) ** 2).sum())
                    A.add(f"syy.{key}", (y * y).sum())
                    A.add(f"sy.{key}", y.sum(0))
                    A.add(f"n.{key}", torch.tensor(float(y.shape[0])))
                    del x, pred, y
                del s_r, t_r
                mapped = maps16[nu].apply(s_full, dtype=torch.bfloat16)
                # DeltaNet derived + state level
                for i, la in la_of.items():
                    qkv_t, qkv_m = cat_qkv(t_full, i), cat_qkv(mapped, i)
                    xt, xm = conv_silu(la, qkv_t), conv_silu(la, qkv_m)
                    kd = la.key_dim
                    for nm, sl in (("q", slice(0, kd)), ("k", slice(kd, 2 * kd))):
                        ct = l2n(xt[0, :, sl].reshape(T, -1, la.head_k_dim))
                        cm = l2n(xm[0, :, sl].reshape(T, -1, la.head_k_dim))
                        cos = (ct * cm).sum(-1)                                          # [T, Hk]
                        A.add(f"cos_{nm}.{i}", cos.sum())
                        A.add(f"cos_{nm}_n.{i}", torch.tensor(float(cos.numel())))
                        samples.setdefault(f"nu{nu}.cos_{nm}.{i}", []).append(cos[::8].flatten().cpu())
                    vt, vm = xt[0, :, 2 * kd:].float(), xm[0, :, 2 * kd:].float()
                    A.add(f"vpost_sse.{i}", ((vm - vt) ** 2).sum())
                    A.add(f"vpost_syy.{i}", (vt * vt).sum())
                    gm = -la.A_log.float().exp() * F.softplus(mapped["a"][i][0].float() + la.dt_bias)
                    e = gm - g_true[i]
                    A.add(f"g_err.{i}", e.sum(0))
                    A.add(f"g_err2.{i}", (e * e).sum(0))
                    A.add(f"g_true.{i}", g_true[i].sum(0))
                    A.add(f"g_n.{i}", torch.tensor(float(T)))
                    eb = mapped["b"][i][0].float().sigmoid() - beta_true[i]
                    A.add(f"b_err.{i}", eb.sum(0))
                    A.add(f"b_err2.{i}", (eb * eb).sum(0))
                    A.add(f"b_true.{i}", beta_true[i].sum(0))
                    if di < a.s_docs:
                        rep = la.num_v_heads // la.num_k_heads
                        variants = {"true": (qkv_t, t_full["a"][i], t_full["b"][i])}
                        for vn, which in S_VARIANTS.items():
                            q_ = t_full["q_pre"][i]
                            k_ = (mapped if "k_pre" in which else t_full)["k_pre"][i]
                            v_ = (mapped if "v_pre" in which else t_full)["v_pre"][i]
                            variants[vn] = (torch.cat([q_, k_, v_], -1), (mapped if "a" in which else t_full)["a"][i],
                                            (mapped if "b" in which else t_full)["b"][i])
                        for L in LENGTHS:
                            qn = l2n(xt[0, L, :kd].reshape(-1, la.head_k_dim)).repeat_interleave(rep, 0)  # [Hv, dk]
                            S = {vn: tgt.fold(i, q[:, :L], aa[:, :L], bb[:, :L])[0] for vn, (q, aa, bb) in
                                 variants.items()}                                                     # [Hv, dk, dv]
                            o_t = torch.einsum("hkv,hk->hv", S["true"], qn)
                            A.add(f"S_ref.{L}.{i}", (S["true"] ** 2).sum())
                            A.add(f"o_ref.{L}.{i}", (o_t ** 2).sum())
                            for vn in S_VARIANTS:
                                A.add(f"S_err.{vn}.{L}.{i}", ((S[vn] - S["true"]) ** 2).sum())
                                o = torch.einsum("hkv,hk->hv", S[vn], qn)
                                A.add(f"o_err.{vn}.{L}.{i}", ((o - o_t) ** 2).sum())
                            del S
                    del xt, xm, qkv_t, qkv_m
                # NLL decomposition
                combos = {"all_mapped": ((*ATTN, *DELTA), ()), "oracleS_mapped_attn": (ATTN, ()),
                          "mappedS_oracle_attn": (DELTA, ()), "zeroS_mapped_attn": (ATTN, DELTA),
                          **{f"only_{s}": ((s,), ()) for s in DELTA}}
                for cn, (which, zero) in combos.items():
                    c = tgt.from_slots(mix(t_full, mapped, which, P, zero=zero), positions=pos, dtype=tgt.dtype,
                                       frozen=False)
                    nll.setdefault(f"nu{nu}.{cn}", []).append(boundary_nll(tgt, c, ids, P))
                    del c
                with RefConv():
                    c = tgt.from_slots(mix(t_full, mapped, (*ATTN, *DELTA), P), positions=pos, dtype=tgt.dtype,
                                       frozen=False)
                    nll.setdefault(f"nu{nu}.all_mapped_refconv", []).append(boundary_nll(tgt, c, ids, P))
                    del c
                if di == 0:
                    for i, la in la_of.items():
                        for tag, sl in (("true", t_full), ("mapped", mapped)):
                            qkv = cat_qkv(sl, i)
                            fused = conv_silu(la, qkv).float()
                            with RefConv():
                                ref = conv_silu(la, qkv).float()
                            A.add(f"conv_gap.{tag}.err", ((fused - ref) ** 2).sum())
                            A.add(f"conv_gap.{tag}.ref", (ref ** 2).sum())
                            del qkv, fused, ref
                del mapped
            del s_full, t_full, g_true, beta_true
            torch.cuda.empty_cache()
        print(f"doc {di + 1}/{len(docs)} {time.time() - t0:.0f}s " +
              " ".join(f"{k}={v[-1]:.3f}" for k, v in nll.items()), flush=True)
    write(fi, tgt, acc, samples, nll, nus, len(docs), min(a.s_docs, len(docs)), out)


def write(fi, tgt, acc, samples, nll, nus, n_docs, s_docs, out: Path) -> None:
    tc = tgt.cache
    res: dict[str, object] = {"pair": PAIR, "map": MAP, "nus": nus, "docs": n_docs, "state_docs": s_docs,
                              "doc_set": fi.docs.spec, "docs_sha": fi.docs.sha, "stats_key": fi.stats_key,
                              "nll": {k: {"mean": sum(v) / len(v), "n": len(v), "per_doc": v} for k, v in nll.items()}}
    md = [f"# Stage-1 diagnostics {PAIR}:{MAP} (held-out select docs: {n_docs} x 32768 tokens; state level on "
          f"{s_docs})", ""]
    md += ["## NLL of token L-1 (cache of [0, L-2), decode token L-2), mean over docs", "",
           "| arm | mean NLL |", "|---|---|"]
    md += [f"| {k} | {v['mean']:.4f} |" for k, v in res["nll"].items()]  # type: ignore[union-attr]
    alpha = {}
    for i in tgt.delta_layers:
        al = torch.cat(samples[f"alpha.{i}"]).double()                     # [N, Hv]
        alpha[i] = {"mean": al.mean(0).tolist(), "median": al.median(0).values.tolist(),
                    "p99": al.quantile(0.99, dim=0).tolist() if al.shape[0] * al.shape[1] < 2 ** 24 else None,
                    "horizon_mean_alpha": (1 / (1 - al.mean(0)).clamp(min=1e-12)).tolist()}
    res["alpha"] = alpha
    for nu in nus:
        A = acc[nu]
        per: dict[str, dict[str, dict[str, float]]] = {}
        for s in tc.slot_names:
            per[s] = {}
            for i in tc.slot(s).layers:
                k = f"{s}.{i}"
                sse, syy, n = float(A.get(f"sse.{k}")), float(A.get(f"syy.{k}")), float(A.get(f"n.{k}"))
                sst = syy - float((A.get(f"sy.{k}") ** 2).sum()) / n
                per[s][str(i)] = {"r2_centred": 1 - sse / sst, "r2_uncentred": 1 - sse / syy,
                                  "nrmse": math.sqrt(sse / syy)}
        pooled = {}
        for s in tc.slot_names:
            ks = [f"{s}.{i}" for i in tc.slot(s).layers]
            sse = sum(float(A.get(f"sse.{k}")) for k in ks)
            syy = sum(float(A.get(f"syy.{k}")) for k in ks)
            sst = sum(float(A.get(f"syy.{k}")) - float((A.get(f"sy.{k}") ** 2).sum()) / float(A.get(f"n.{k}"))
                      for k in ks)
            pooled[s] = {"r2_centred": 1 - sse / sst, "r2_uncentred": 1 - sse / syy, "nrmse": math.sqrt(sse / syy)}
        dn = {}
        for i in tgt.delta_layers:
            gn = float(A.get(f"g_n.{i}"))
            ge, ge2, gt = A.get(f"g_err.{i}") / gn, A.get(f"g_err2.{i}") / gn, A.get(f"g_true.{i}") / gn
            be, be2, bt = A.get(f"b_err.{i}") / gn, A.get(f"b_err2.{i}") / gn, A.get(f"b_true.{i}") / gn
            row = {"cos_k": float(A.get(f"cos_k.{i}") / A.get(f"cos_k_n.{i}")),
                   "cos_q": float(A.get(f"cos_q.{i}") / A.get(f"cos_q_n.{i}")),
                   "cos_k_p05": float(torch.cat(samples[f"nu{nu}.cos_k.{i}"]).quantile(0.05)),
                   "cos_k_p01": float(torch.cat(samples[f"nu{nu}.cos_k.{i}"]).quantile(0.01)),
                   "vpost_nrmse": math.sqrt(float(A.get(f"vpost_sse.{i}") / A.get(f"vpost_syy.{i}"))),
                   "g_bias": ge.tolist(), "g_rms": ge2.sqrt().tolist(), "g_mean_true": gt.tolist(),
                   "beta_bias": be.tolist(), "beta_rms": be2.sqrt().tolist(), "beta_mean_true": bt.tolist()}
            if s_docs:
                row["S_relF"] = {vn: {str(L): math.sqrt(float(A.get(f"S_err.{vn}.{L}.{i}") / A.get(f"S_ref.{L}.{i}")))
                                      for L in LENGTHS} for vn in S_VARIANTS}
                row["readout_rel"] = {vn: {str(L): math.sqrt(float(A.get(f"o_err.{vn}.{L}.{i}") /
                                                                   A.get(f"o_ref.{L}.{i}")))
                                           for L in LENGTHS} for vn in S_VARIANTS}
            dn[str(i)] = row
        s_pooled = {}
        if s_docs:
            for vn in S_VARIANTS:
                s_pooled[vn] = {str(L): {
                    "S_relF": math.sqrt(sum(float(A.get(f"S_err.{vn}.{L}.{i}")) for i in tgt.delta_layers) /
                                        sum(float(A.get(f"S_ref.{L}.{i}")) for i in tgt.delta_layers)),
                    "readout_rel": math.sqrt(sum(float(A.get(f"o_err.{vn}.{L}.{i}")) for i in tgt.delta_layers) /
                                             sum(float(A.get(f"o_ref.{L}.{i}")) for i in tgt.delta_layers))}
                    for L in LENGTHS}
        conv_gap = {tag: math.sqrt(float(A.get(f"conv_gap.{tag}.err") / A.get(f"conv_gap.{tag}.ref")))
                    for tag in ("true", "mapped")}
        res[f"nu{nu}_conv_gap_doc0"] = conv_gap
        res[f"nu{nu}"] = {"per_layer": per, "pooled": pooled, "deltanet": dn, "state_pooled": s_pooled}
        md += ["", f"## nu = {nu} blocks", "", f"Fused vs torch-reference conv1d+SiLU output, relative Frobenius gap on "
               f"doc 0 (all DeltaNet layers): true inputs {conv_gap['true']:.2e}, mapped inputs {conv_gap['mapped']:.2e}",
               "", "### Pooled held-out content space (all select-doc tokens)", "",
               "| slot | R2 centred | R2 uncentred | NRMSE |", "|---|---|---|---|"]
        md += [f"| {s} | {v['r2_centred']:.4f} | {v['r2_uncentred']:.4f} | {v['nrmse']:.4f} |" for s, v in pooled.items()]
        md += ["", "### Per layer (R2c / R2u / NRMSE)", ""]
        for kind, slots in (("attention", ATTN), ("DeltaNet", DELTA)):
            layers = tc.slot(slots[0]).layers
            md += [f"{kind}:", "", "| layer | " + " | ".join(slots) + " |", "|---|" + "---|" * len(slots)]
            for i in layers:
                md.append(f"| {i} | " + " | ".join(
                    f"{per[s][str(i)]['r2_centred']:.3f} / {per[s][str(i)]['r2_uncentred']:.3f} / "
                    f"{per[s][str(i)]['nrmse']:.3f}" for s in slots) + " |")
            md.append("")
        md += ["### DeltaNet derived (per layer; g / beta: mean over heads of the per-head bias, RMS; alpha = exp(g) "
               "of the true 4B)", "",
               "| layer | cos k | cos k p05 | cos q | v post NRMSE | g bias mean / max abs | g RMS mean | mean g true | "
               "beta bias max abs | beta RMS mean | alpha median (min..max head) | horizon 1/(1-mean alpha) max |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for i in tgt.delta_layers:
            r = dn[str(i)]
            gb = torch.tensor(r["g_bias"])
            al = alpha[i]
            md.append(f"| {i} | {r['cos_k']:.4f} | {r['cos_k_p05']:.3f} | {r['cos_q']:.4f} | {r['vpost_nrmse']:.3f} | "
                      f"{gb.mean():+.4f} / {gb.abs().max():.4f} | {torch.tensor(r['g_rms']).mean():.4f} | "
                      f"{torch.tensor(r['g_mean_true']).mean():.4f} | "
                      f"{torch.tensor(r['beta_bias']).abs().max():.4f} | {torch.tensor(r['beta_rms']).mean():.4f} | "
                      f"{torch.tensor(al['median']).median():.3f} ({min(al['median']):.3f}..{max(al['median']):.3f})"
                      f" | {max(al['horizon_mean_alpha']):.0f} |")
        if s_docs:
            md += ["", "### State level (pooled over DeltaNet layers): rebuilt-S relative Frobenius error / readout "
                   "error", "", "| mapped slots | " + " | ".join(f"L={L}" for L in LENGTHS) + " |",
                   "|---|" + "---|" * len(LENGTHS)]
            for vn, v in s_pooled.items():
                md.append(f"| {vn} | " + " | ".join(f"{v[str(L)]['S_relF']:.3f} / {v[str(L)]['readout_rel']:.3f}"
                                                    for L in LENGTHS) + " |")
            md += ["", "Per layer, all mapped (S relF / readout at L=32766):", "",
                   "| layer | S relF 1k | 4k | 16k | 32766 | readout 1k | 4k | 16k | 32766 |", "|---|" + "---|" * 8]
            for i in tgt.delta_layers:
                r = dn[str(i)]
                md.append(f"| {i} | " + " | ".join(f"{r['S_relF']['all'][str(L)]:.3f}" for L in LENGTHS) + " | " +
                          " | ".join(f"{r['readout_rel']['all'][str(L)]:.3f}" for L in LENGTHS) + " |")
    (out / "diag.json").write_text(json.dumps(res, indent=1))
    (out / "diag.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
