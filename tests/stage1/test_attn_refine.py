"""``stage1.attn_refine`` (:mod:`kvt.methods.attn_refine`): the GQA causal attention equals a per-head loop; a refine
whose ridge already reproduces the target output keeps the ridge map exactly; unset is key-neutral."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from kvt.config.keys import plain
from kvt.config.load import load_pair
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.methods import attn_refine as ar

PAIR = "qwen3.5-4b__qwen3.8-27b"


class _NoRope:
    def apply(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return x


def test_attend_matches_per_head_loop() -> None:
    g = torch.Generator().manual_seed(0)
    T, hq, hkv, d = 23, 6, 2, 8
    q, K, V = (torch.randn(*s, generator=g) for s in ((5, hq, d), (T, hkv, d), (T, hkv, d)))
    qpos = torch.tensor([0, 3, 10, 17, 22])
    got = ar.attend(q, K, V, qpos, 0.3)
    for i, p in enumerate(qpos.tolist()):
        for h in range(hq):
            kv = h // (hq // hkv)
            w = (K[:p + 1, kv] @ q[i, h] * 0.3).softmax(0)
            torch.testing.assert_close(got[i, h], w @ V[:p + 1, kv], rtol=1e-5, atol=1e-5)


def test_query_positions_stratified() -> None:
    pos = ar.query_positions(32768, 512, 1024, 0)
    assert len(pos) == 512 and int(pos.min()) >= 1024 and int(pos.max()) < 32768
    assert bool((pos.diff() > 0).all())


def _tiny() -> tuple[SlotMap, list[ar.DocData], ar.Geometry]:
    g = torch.Generator().manual_seed(1)
    T, hq, hkv, d, w_in = 40, 4, 2, 8, 12
    geo = ar.Geometry(hq=hq, hkv=hkv, d=d, scale=d ** -0.5, codec=_NoRope())
    lms = [SlotLayerMap(target_layer=3, target_slot=s, inputs=((0, s),), heads=hkv,
                        W=torch.randn(w_in, hkv * d, generator=g).to(torch.bfloat16).float(), x_mean=None, y_mean=None)
           for s in ("k", "v")]
    dn = SlotLayerMap(target_layer=0, target_slot="a", inputs=((0, "k"),), heads=1, W=torch.randn(w_in, 2, generator=g),
                      x_mean=None, y_mean=None)
    base = SlotMap(source={"m": "s"}, receiver={"m": "r"}, n_target_layers=4, layers=(*lms, dn), meta={})
    docs = []
    for _ in range(3):
        src = {(0, s): torch.randn(T, w_in, generator=g).to(torch.bfloat16) for s in ("k", "v")}
        doc = ar.DocData(ids=torch.zeros(T, dtype=torch.long), src=src, qpos=ar.query_positions(T, 8, 4, 0),
                         q={3: torch.randn(8, hq, d, generator=g)})
        K = ar.predict(src[(0, "k")].to(torch.bfloat16), lms[0].W, None).view(T, hkv, d)
        V = ar.predict(src[(0, "v")].to(torch.bfloat16), lms[1].W, None).view(T, hkv, d)
        doc.o[3] = ar.attend(doc.q[3], K, V, doc.qpos, geo.scale)
        doc.o_sq[3] = float(doc.o[3].double().pow(2).sum())
        docs.append(doc)
    return base, docs, geo


def test_refine_keeps_an_exact_ridge() -> None:
    base, docs, geo = _tiny()
    cfg = SimpleNamespace(lr=1e-2, weight_decay_to_init=0.0, epochs_max=2, patience=1, seed=0)
    Ws, rec = ar.refine(ar.attention_layers(base), docs[:2], docs[2:], cfg, geo, None, torch.device("cpu"),
                        lambda _m: None)
    assert rec["epoch"] == 0 and rec["held_init_mean"] < 1e-10
    assert ar.with_weights(base, Ws).digest() == base.digest()


def test_refine_lowers_heldout_loss_from_a_perturbed_ridge() -> None:
    base, docs, geo = _tiny()
    noisy = SlotMap(source=base.source, receiver=base.receiver, n_target_layers=4, meta={},
                    layers=tuple(SlotLayerMap(**{**m.__dict__, "W": m.W * 0.5}) if m.target_slot in ("k", "v") else m
                                 for m in base.layers))
    cfg = SimpleNamespace(lr=3e-2, weight_decay_to_init=0.0, epochs_max=6, patience=2, seed=0)
    Ws, rec = ar.refine(ar.attention_layers(noisy), docs[:2], docs[2:], cfg, geo, None, torch.device("cpu"),
                        lambda _m: None)
    assert rec["epoch"] >= 1 and rec["held_chosen_mean"] < rec["held_init_mean"]
    out = ar.with_weights(noisy, Ws)
    assert out.layer(0, "a") is noisy.layer(0, "a")


def test_unset_is_key_neutral_and_set_changes_the_stage1_config() -> None:
    pair = load_pair(PAIR, maps=("sup1k_s1_tok", "sup1k_s1_tok_aout"))
    s1, aout = pair.maps["sup1k_s1_tok"].method.stage1, pair.maps["sup1k_s1_tok_aout"].method.stage1
    assert s1.attn_refine is None and "attn_refine" not in plain(s1)
    assert aout.attn_refine is not None and aout.attn_refine.queries_per_doc == 512
    assert plain(aout)["attn_refine"]["lr"] == 3e-4
    assert {k: v for k, v in plain(aout).items() if k != "attn_refine"} == plain(s1)


def test_run_keys() -> None:
    from kvt.fit import config_context, fit_inputs

    ctx = config_context((PAIR,), ("sup1k_s1_tok", "sup1k_s1_tok_aout"))
    assert fit_inputs(ctx, PAIR, "sup1k_s1_tok").run_key == "8c0caac26d6ecfb6"
    assert fit_inputs(ctx, PAIR, "sup1k_s1_tok_aout").run_key == "22f7ae6ece1ccfa7"
