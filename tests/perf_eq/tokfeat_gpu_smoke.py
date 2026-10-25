"""GPU (or ``--device cpu``) closeness smoke of the token-identity features (``ReldepthRidgeConfig.token_features``, ``kvt.maps.tokfeat``)
on the real pair Qwen3-1.7B -> Qwen3-8B, two docs (16k tokens each: more rows than the 12288 design features, so the
map is well posed; an interpolating map amplifies bf16 noise), one GPU. Not a pytest file (run by hand on the pod)::

    source scripts/env.sh; PY=$UV_PROJECT_ENVIRONMENT/bin/python
    KVT_HOT=/root/kvt-tokfeat KVT_DURABLE=/root/kvt-tokfeat-dur CUDA_VISIBLE_DEVICES=<free gpu> \\
        $PY tests/perf_eq/tokfeat_gpu_smoke.py [--tokens 16384] [--kind embed_win]

``--kind embed_win`` (the causal window, 5 x 2048 features): the same checks, the reference window computed here by
shifted copies of the looked-up rows (float32 sums in ascending lag order, as the definition says); its nu-8 design
has 8192 + 10240 = 18432 features, so ``--tokens`` must give 2 x tokens > 18432 rows.

1. moments of 2 train docs through ``capture_moments`` (the stats path: slot cache + ``Lookup`` + token features) vs
   the float64 Gram / cross moments of an explicit design built here (band KV slots of a plain prefill + the
   embedding rows looked up directly from ``model.embed_tokens.weight``), at a few target layers;
2. the stage-1 reldepth fit (nu 8) from those moments: its predictions vs the float64 ridge of the explicit design;
3. the eval path: ``bridge.mapped_prefix`` (whole build) and ``MappedPrefix.pieces`` (piecewise) vs the map applied by
   hand to [KV slots | explicit token features] -> receiver next-token distribution (KL) after each doc, and the
   receiver's logits after a native prefill for reference (no receiver layer ever runs on the context in the
   mapped arms: the token features are lookups of the ids);
4. stage 2: the trainable map at init == the base map on the packed source slots of the two docs;
5. timing: the mapped prefix of each doc with and without the token features (same docs, a token-free nu-8 map).
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from kvt.config.load import load_model
from kvt.config.schema import DocSetConfig, LowRankAdapter, ReldepthRidgeConfig, SpeedConfig
from kvt.data.base import Doc, DocSet
from kvt.maps import bridge, tokfeat
from kvt.methods.base import Stage1Context, stage1_plugin
from kvt.models import registry
from kvt.models.base import Placement, feature_groups, routing
from kvt.stats.capture import capture_moments
from kvt.store.checkpoint import Checkpoint

KIND = "embed_t_tm1"   # --kind
WINDOWS = {"embed_t_tm1": ((0, 0), (1, 1)), "embed_win": ((0, 0), (1, 1), (2, 5), (6, 13), (14, 29))}   # written out


def texts_ids(tok, n: int, length: int) -> list[list[int]]:  # noqa: ANN001
    """``n`` docs of ``length`` tokens from the repo's own markdown (real text, no dataset access)."""
    text = "\n\n".join(p.read_text() for p in sorted(Path(".").glob("*.md")) + sorted(Path("docs").glob("*.md")) + sorted(Path("reports").rglob("*.md")))
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) < n * length:
        raise SystemExit(f"only {len(ids)} tokens of text for {n} x {length}")
    return [ids[i * length:(i + 1) * length] for i in range(n)]


def ref_tok(emb: torch.Tensor, ids: list[int]) -> torch.Tensor:
    """[T, width] explicit features of ``KIND`` for one sequence, independent of kvt.maps.tokfeat: embed_t_tm1 =
    [E[id_t], E[id_{t-1}]] (zero previous token at t = 0); a window = per (lo, hi) the rows shifted down by each lag
    (zero rows before the start), float32 sums in ascending lag order / the number of lags inside the sequence."""
    t = torch.tensor(ids, device=emb.device)
    rows = emb[t]
    if KIND == "embed_t_tm1":
        prev = torch.cat([torch.zeros_like(emb[:1]), emb[t[:-1]]])
        return torch.cat([rows, prev], -1)

    def shifted(j: int) -> torch.Tensor:
        return torch.cat([torch.zeros_like(rows[:j]), rows[:len(ids) - j]]) if j else rows
    blocks = []
    for lo, hi in WINDOWS[KIND]:
        if lo == hi:
            blocks.append(shifted(lo))
            continue
        acc = torch.zeros(rows.shape, dtype=torch.float32, device=emb.device)
        for j in range(lo, hi + 1):
            acc = acc + shifted(j).float()
        n = (torch.arange(len(ids), device=emb.device)[:, None] - lo + 1).clamp(min=0, max=hi - lo + 1)
        blocks.append((acc / n.clamp(min=1).float()).to(emb.dtype))
    return torch.cat(blocks, -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=16384)   # 2 x 16k rows > the 12288 features of a nu-8 design
    ap.add_argument("--nu", type=int, default=8)
    ap.add_argument("--device", default="cuda:0", help="cpu: the same checks without a GPU (CUDA_VISIBLE_DEVICES=)")
    ap.add_argument("--kind", default="embed_t_tm1", choices=sorted(WINDOWS))
    args = ap.parse_args()
    dev = args.device
    global KIND
    KIND = args.kind
    slot = tokfeat.KINDS[KIND]

    def sync() -> None:
        if torch.device(dev).type == "cuda":
            torch.cuda.synchronize()
    s_spec, t_spec = load_model("qwen3-1.7b"), load_model("qwen3-8b")
    speed = SpeedConfig(moments_device="cpu")
    src = registry.load(s_spec, Placement((dev,)), speed=speed)
    tgt = registry.load(t_spec, Placement((dev,)), speed=speed)
    docs_ids = texts_ids(src.tok, 2, args.tokens)
    docs = DocSet.of("smoke:tokfeat", [Doc(id=f"d{i}", ids=tuple(d), family=None) for i, d in enumerate(docs_ids)], [])
    route = routing(type(src), type(tgt), src.cache, tgt.cache)
    hidden = tokfeat.hidden_size(src.model.config)
    groups = tokfeat.with_tokens(feature_groups(route, src.cache), KIND, hidden)
    tokfeat.enable(src, KIND)
    emb = src.model.model.embed_tokens.weight
    print(f"groups: {[(g.name, g.n_features) for g in groups]}")

    # 1. moments
    t0 = time.time()
    import os

    root = Path(os.environ["KVT_HOT"]) / "tokfeat-smoke-ckpt"
    m = capture_moments(src, tgt, docs, route, groups, stride=1, target_cov=False,
                        ckpt=Checkpoint("tokfeat-smoke", {"t": time.time()}, root=root), speed=speed, log=print)
    print(f"moments in {time.time() - t0:.1f}s")
    plain_src = {}
    for i, d in enumerate(docs_ids):
        with torch.no_grad():
            out = src.prefill(torch.tensor([d], device=dev))
            sl = src.to_slots(out.cache)
            out2 = tgt.prefill(torch.tensor([d], device=dev))
            plain_src[i] = (sl, tgt.to_slots(out2.cache))
    DOCS = DocSetConfig(source="pool", name="smoke", families={}, n_train=2, n_select=0, context_len=args.tokens,
                        stride=1, scan_limit=2, token_cap=0)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=args.nu, lam=0.01, center=False, intercept={"*": "none"},
                              token_features=KIND)
    ctx = Stage1Context(pair=None, map_name="smoke", method=None, src_spec=s_spec, tgt_spec=t_spec,  # type: ignore[arg-type]
                        src_cache=src.cache, tgt_cache=tgt.cache, routing=route, groups=groups, docs=lambda: docs,
                        moments=lambda: m, captures=None, models=lambda: (src, tgt),  # type: ignore[arg-type]
                        ckpt=Checkpoint("tokfeat-smoke-fit", {"t": time.time()}, root=root), speed=speed, log=print)
    t0 = time.time()
    smap, rec = stage1_plugin("reldepth_ridge")().fit(cfg, ctx)
    print(f"stage-1 fit in {time.time() - t0:.1f}s, record token_features={rec.get('token_features')}, "
          f"train NRMSE {rec['nrmse_train']['pooled']:.4f}")
    worst_g = worst_p = 0.0
    for lm in smap.layers:
        if lm.target_layer not in (0, 17, 35):
            continue
        assert lm.inputs[-1] == (0, slot) and lm.d_in == args.nu * 1024 + tokfeat.width(KIND, hidden), lm.inputs
        xs, ys = [], []
        for i, d in enumerate(docs_ids):
            sl, tsl = plain_src[i]
            parts = [sl[s][layer][0] if s != slot else ref_tok(emb, d) for layer, s in lm.inputs]
            xs.append(torch.cat([p.to(torch.bfloat16).double() for p in parts], -1))
            ys.append(tsl[lm.target_slot][lm.target_layer][0].to(torch.bfloat16).double())
        x, y = torch.cat(xs), torch.cat(ys)
        gm = m.group_of(lm.target_slot)
        idx = gm.group.index(lm.inputs)
        pos = tgt.cache.slot(lm.target_slot).layers.index(lm.target_layer)
        G = gm.G[idx[:, None], idx[None, :]].to(x.device)
        C = gm.C[lm.target_slot][idx][:, pos * lm.d_out:(pos + 1) * lm.d_out].to(x.device)
        xx, xy = x.T @ x, x.T @ y
        eg = float((G - xx).abs().max() / xx.abs().max())
        ec = float((C - xy).abs().max() / xy.abs().max())
        exact = torch.linalg.solve(xx + 0.01 * torch.eye(x.shape[1], dtype=torch.float64, device=x.device), xy)
        pred, ref = x @ lm.W.to(x.device).double(), x @ exact
        ep = float((pred - ref).norm() / ref.norm())
        worst_g, worst_p = max(worst_g, eg, ec), max(worst_p, ep)
        print(f"  L{lm.target_layer}.{lm.target_slot}: moments G rel {eg:.2e}, C rel {ec:.2e}; predictions vs float64 "
              f"ridge rel {ep:.2e}")
    print(f"MOMENTS max rel {worst_g:.2e}; PREDICTIONS max rel {worst_p:.2e}")
    m = None   # noqa: F841 - free the host sums (ctx's lambda reads the name)

    # the token-free nu-8 map of the same docs: the reference for the piecewise build's float noise and the timing
    off_groups = feature_groups(route, src.cache)
    tokfeat_off = ReldepthRidgeConfig(docs=DOCS, nu=args.nu, lam=0.01, center=False, intercept={"*": "none"})
    m_off = capture_moments(src, tgt, docs, route, off_groups, stride=1, target_cov=False,
                            ckpt=Checkpoint("tokfeat-smoke-off", {"t": time.time()}, root=root), speed=speed,
                            log=lambda s: None)
    ctx_off = Stage1Context(**{**ctx.__dict__, "groups": off_groups, "moments": lambda: m_off})
    plain_map, _ = stage1_plugin("reldepth_ridge")().fit(tokfeat_off, ctx_off)
    m_off = None   # noqa: F841
    plain_dev = plain_map.to(dev, torch.bfloat16)

    # 3. eval path
    smap_dev = smap.to(dev, torch.bfloat16)
    from kvt.evals.arms import MappedPrefix

    def kl(p_logits, q_logits) -> float:  # noqa: ANN001 - KL(p || q) of two next-token logit vectors
        return float(F.kl_div(F.log_softmax(q_logits, -1), F.log_softmax(p_logits, -1), log_target=True,
                              reduction="sum"))

    def assembled(pieces):  # noqa: ANN001, ANN202 - one cache from the pieces' RoPE'd K / V, positions 0..T-1
        cache = tgt.new_cache(1)
        kvs = [tgt._kv(pc) for pc in pieces]
        for layer_i, layer in enumerate(cache.layers[:tgt.cache.n_layers]):
            k = torch.cat([kv[layer_i][0] for kv in kvs], dim=2)
            v = torch.cat([kv[layer_i][1] for kv in kvs], dim=2)
            layer.lazy_initialization(k, v)
            layer.keys, layer.values = k, v
        return cache

    worst_kl = 0.0
    worst_pieces = {"token features": 0.0, "no token features": 0.0}
    for i, d in enumerate(docs_ids):
        ids = torch.tensor([d[:-1]])
        last = torch.tensor([[d[-1]]], device=dev)
        p_pos = torch.tensor([[len(d) - 1]], device=dev)

        def logits(cache):  # noqa: ANN001, ANN202
            return tgt.forward(last, cache, position_ids=p_pos).logits[0, -1].float()

        with torch.inference_mode():
            a = logits(bridge.mapped_prefix(src, tgt, smap_dev, ids, map_dtype=torch.bfloat16))
            sl = src.to_slots(src.prefill(ids.to(dev)).cache)
            tok = [ref_tok(emb, d[:-1])[None]] + [None] * (src.cache.n_layers - 1)
            b = logits(bridge.mapped_cache({**sl, slot: tok}, smap_dev, tgt, positions=torch.arange(len(d) - 1),
                                           map_dtype=torch.bfloat16, frozen=False))
            del sl
            native = logits(tgt.prefill(ids.to(dev)).cache)
            row = []
            for name, mdev in (("token features", smap_dev), ("no token features", plain_dev)):
                whole = a if mdev is smap_dev else logits(bridge.mapped_prefix(src, tgt, mdev, ids,
                                                                               map_dtype=torch.bfloat16))
                mp = MappedPrefix(key="d", ids=tuple(d[:-1]), source=src, slot_map=mdev, map_dtype="bf16")
                pc = logits(assembled(list(mp.pieces(tgt, chunk=args.tokens // 4))))
                worst_pieces[name] = max(worst_pieces[name], kl(whole, pc))
                row.append(f"{name}: KL(native || mapped) {kl(native, whole):.4f}, KL(whole || pieces) "
                           f"{kl(whole, pc):.2e}")
        worst_kl = max(worst_kl, kl(b, a))
        print(f"  doc {i}: KL(by-hand features || mapped_prefix) {kl(b, a):.3e}; " + "; ".join(row))
    print(f"EVAL PATH max KL {worst_kl:.3e} (whole build vs by-hand token features); piecewise vs whole build max KL "
          f"{worst_pieces['token features']:.2e} (token map) / {worst_pieces['no token features']:.2e} (token-free "
          f"map: the chunked source prefill's own float noise)")

    # 4. stage 2 init
    from kvt.maps.trainable import TrainableMap

    tm = TrainableMap(smap, LowRankAdapter(rank=16, init_std=0.02, alpha=None, train_means=False), ("k", "v"),
                      device=dev)
    with torch.no_grad():
        packed = bridge.packed_source_slots(src, [d[:512] for d in docs_ids])
        want = torch.cat([ref_tok(emb, d[:512]) for d in docs_ids])
        assert torch.equal(packed[slot][0][0], want), "packed token features differ"
        y_t, y_b = tm(packed), smap.to(dev).apply(packed, dtype=torch.float32)
        e2 = max(float((y_t[s][t] - y_b[s][t]).abs().max() / y_b[s][t].abs().max()) for s in ("k", "v")
                 for t in range(36))
    print(f"STAGE 2 init vs base map (packed 2 x 512, token features exact): max rel {e2:.2e}")

    # 5. timing with / without token features (GPU only)
    worst_kl_pieces = worst_pieces["token features"]
    ok = worst_g < 1e-5 and worst_kl < 1e-3 and worst_kl_pieces < max(1e-2, 10 * worst_pieces["no token features"]) \
        and e2 < 1e-2 and math.isfinite(worst_p)
    if torch.device(dev).type != "cuda":
        print("PASS" if ok else "FAIL")
        return
    for name, mp_ in (("token features", smap_dev), ("no token features", plain_dev)):
        ts = []
        for _rep in range(3):
            for d in docs_ids:
                sync()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    bridge.mapped_prefix(src, tgt, mp_, torch.tensor([d]), map_dtype=torch.bfloat16)
                sync()
                ts.append(time.perf_counter() - t0)
        print(f"TIMING mapped prefix ({name}): median {sorted(ts)[len(ts) // 2] * 1e3:.1f} ms per {args.tokens}-token "
              f"doc")
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
