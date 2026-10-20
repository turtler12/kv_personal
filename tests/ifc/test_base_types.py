"""Phase-1 interface behaviour: routing / feature groups (critic #1), capability gating (critic #16; Recolor runs on MLA,
DECISIONS #1), the start guard, chunked prefill, config validation and the evals row round trip."""

from __future__ import annotations

import dataclasses
import json

import pytest
import torch

from kvt.config import schema as s
from kvt.evals.base import ArmRef, ResultRow
from kvt.methods.base import check_capabilities
from kvt.models.base import (
    CacheSpec,
    Capability,
    CapabilityError,
    ForwardOut,
    Slot,
    StartTokenError,
    chunked_prefill,
    exactly_one_start,
    feature_groups,
    input_order,
    routing,
)
from kvt.models.gqa import GqaAdapter
from kvt.models.mla_dsa import MlaDsaAdapter

GQA = CacheSpec(n_layers=2, slots=(Slot("k", 16, 2, None, (0, 1)), Slot("v", 16, 2, None, (0, 1))))
MLA_SRC = CacheSpec(n_layers=3, slots=(Slot("rope_k", 4, 1, None, (0, 1, 2)), Slot("latent", 8, 1, None, (0, 1, 2))))
MLA_TGT = CacheSpec(n_layers=4, slots=(Slot("rope_k", 4, 1, None, (0, 1, 2, 3)), Slot("latent", 8, 1, None, (0, 1, 2, 3)),
                                       Slot("index", 6, 1, None, (1, 3), trainable=False)))


def test_routing_and_groups() -> None:
    assert routing("gqa", "gqa", GQA, GQA) == {"k": ("k",), "v": ("v",)}
    r = routing("mla_dsa", "mla_dsa", MLA_SRC, MLA_TGT)
    assert r == {"rope_k": ("rope_k",), "latent": ("latent",), "index": ("rope_k", "latent")}
    assert [g.name for g in feature_groups(routing("gqa", "gqa", GQA, GQA), GQA)] == ["k", "v"]
    (g,) = feature_groups(r, MLA_SRC)
    assert g.slots == ("rope_k", "latent") and g.n_features == 36
    inputs = input_order(r["index"], (1, 2))
    assert inputs == ((1, "rope_k"), (2, "rope_k"), (1, "latent"), (2, "latent"))
    assert g.index(inputs).tolist() == [4, 5, 6, 7, 8, 9, 10, 11, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
                                        33, 34, 35]
    with pytest.raises(NotImplementedError):
        routing("gqa", "mla_dsa", GQA, MLA_TGT)
    assert MLA_TGT.bytes_per_token() == (4 * (4 + 8) + 2 * 6) * 2


def _docs(**kw: object) -> s.DocSetConfig:
    base = dict(source="pool", name="generic-mix-v1", families={}, n_train=4, n_select=2, context_len=2048, stride=16,
                select_stride=1, scan_limit=100, token_cap=0)
    return s.DocSetConfig(**{**base, **kw})


THINK = s.Sampling(temperature=0.6, top_p=0.95, top_k=20)
NOTHINK = s.Sampling(temperature=0.7, top_p=0.8, top_k=20)


CONT = s.ContinuationConfig(source="stored", mode="natural", length=64, supervise="both", window="turn_prefix",
                            supervise_question=False, on_unclosed="drop")
HELDOUT = s.HeldoutConfig(every=1, at_step0=True, metric="forward_kl", source="same", path="train_fp32")
TERMS = {"attn_out": s.AttnOutTerm, "attn_map": s.AttnMapTerm, "hidden": s.HiddenTerm}


def _kl(**loss: float) -> s.KLDistillConfig:
    terms: dict[str, object] = {"kl": s.KLTerm(weight=1.0, divergence="forward", teacher_topk=None)}
    terms.update({k: TERMS[k](weight=w, layer_every=1) for k, w in loss.items()})
    return s.KLDistillConfig(
        data=s.SelfStudyData(prompts="p", mapped="context+instruction", n_train=8, n_heldout=2, prompt_cap=960,
                             context_len=1024, answers_cap=64, answers_sampling={"think": THINK, "nothink": NOTHINK}),
        cont=CONT,
        adapter=s.LowRankAdapter(rank=4, init_std=0.02, alpha=None, train_means=False),
        loss=s.LossConfig(terms=terms, reduce="example_mean"),
        optim=s.OptimConfig(steps=3, eff_batch=2, lr=3e-4, schedule="constant", warmup_steps=0, weight_decay=0.0,
                            grad_clip=1.0, betas=(0.9, 0.999), eps=1e-8),
        heldout=HELDOUT,
        stop=s.EarlyStop(patience=2, min_delta=0.0))


def test_capabilities() -> None:
    reldepth = s.ReldepthRidgeConfig(docs=_docs(), nu=2, lam=0.01, center=False, intercept={"*": "none", "index": "auto"},
                                     solve_dtype="float32")
    recolor = s.RecolorConfig(docs=_docs(), radius=4, jitter=1e-6, solve_dtype="float32")
    check_capabilities(s.MethodConfig(seed=0, stage1=reldepth, stage2=_kl()), MlaDsaAdapter, MlaDsaAdapter)
    check_capabilities(s.MethodConfig(seed=0, stage1=recolor, stage2=_kl(attn_map=1.0)), GqaAdapter, GqaAdapter)
    # DECISIONS #1: Recolor needs no capability (runs on MLA); attn_calib (ATTENTION_OUTPUT) stays gated
    check_capabilities(s.MethodConfig(seed=0, stage1=recolor, stage2=None), MlaDsaAdapter, MlaDsaAdapter)
    calib = s.AttnCalibConfig(
        data=s.CorpusData(source="pool", name="generic-mix-v1", families={}, n_train=4, n_heldout=2, context_len=1024,
                          scan_limit=100, doc_overlap="allow", prefix_mix=(), pair_shuffle="none"),
        cont=dataclasses.replace(CONT, source="document", mode="fixed", length=128), queries="native",
        rank=16, epochs=1, item_views=0, tail_window=64, lr=3e-4, weight_decay=1e-4, grad_clip=1.0, init_std=0.02,
        warmup_steps=1, key_kl_weight=1.0, key_out_weight=1.0, value_eps=1e-6, snapshot_every=2,
        select_metric="e2e_kl", stop=s.EarlyStop(patience=4, min_delta=0.0))
    with pytest.raises(CapabilityError, match="attn_calib"):
        check_capabilities(s.MethodConfig(seed=0, stage1=recolor, stage2=calib), MlaDsaAdapter, MlaDsaAdapter)
    with pytest.raises(CapabilityError):  # critic #16
        check_capabilities(s.MethodConfig(seed=0, stage1=reldepth, stage2=_kl(hidden=0.5)), MlaDsaAdapter,
                           MlaDsaAdapter)
    assert GqaAdapter.has(Capability.ATTENTION_PROBS) and not MlaDsaAdapter.has(Capability.ATTENTION_OUTPUT)


def test_config_rules() -> None:
    m = s.MethodConfig(seed=0, stage1=s.ReldepthRidgeConfig(docs=_docs(), nu=8, lam=0.01, center=False,
                                                            intercept={"*": "none"}, solve_dtype="float32"),
                       stage2=_kl())
    assert m.stage2 is not None and m.stage2.loss.terms["kl"].weight == 1.0 and isinstance(m.stage1.intercept, s.FrozenMap)
    json.dumps(dataclasses.asdict(m))
    hash(m)
    with pytest.raises(s.ConfigError):
        _docs(token_cap=5)                      # token_cap only for task sets
    with pytest.raises(s.ConfigError):
        s.OptimConfig(steps=3, eff_batch=2, lr="x", schedule="constant", warmup_steps=0, weight_decay=0.0,
                      grad_clip=1.0, betas=(0.9, 0.999), eps=1e-8)
    with pytest.raises(s.ConfigError):          # early_stop needs a constant schedule
        dataclasses.replace(_kl(), optim=dataclasses.replace(_kl().optim, schedule="cosine"))
    assert s.LossConfig(terms={"kl": s.KLTerm(weight=1, divergence="forward", teacher_topk=None)},
                        reduce="example_mean") == _kl().loss   # ints coerced to floats: same value, same hash input


def test_start_guard() -> None:
    exactly_one_start([1, 5, 6], [1])
    exactly_one_start([5, 6], [])
    with pytest.raises(StartTokenError):
        exactly_one_start([1, 1, 5], [1])
    with pytest.raises(StartTokenError):
        exactly_one_start([5, 1], [1])


class _Cache:
    def __init__(self) -> None:
        self.n = 0

    def get_seq_length(self) -> int:
        return self.n


class _Fake:
    """Logits = position id, to check chunk bookkeeping."""

    def new_cache(self, batch: int = 1) -> _Cache:
        return _Cache()

    def forward(self, ids, cache, *, position_ids, attention_mask=None, logits_to_keep=1, hidden_layers=()):
        cache.n += ids.shape[1]
        logits = position_ids[:, -logits_to_keep:, None].float()
        return ForwardOut(logits=logits, cache=cache)


def test_chunked_prefill() -> None:
    ids = torch.zeros(2, 10, dtype=torch.long)
    out = chunked_prefill(_Fake(), ids, cache=None, chunk=3, logits_to_keep=5)  # type: ignore[arg-type]
    assert out.logits[0, :, 0].tolist() == [5, 6, 7, 8, 9] and out.cache.n == 10


def test_rows_and_arms() -> None:
    row = ResultRow(id="q1", doc="d1", arm="map:sup1k", pass_="retry", pred="A", gold="B", correct=False, score=None,
                    finish="stop", looped=False, think_closed=True, think_tokens=10, gen_tokens=20, prompt_tokens=30,
                    context_tokens=25, max_new=8192, text="x", gen_ids=None, option_nll=None, option_mass=None,
                    sampler="continuous-v1", served={"gpu": "H200"})
    d = json.loads(json.dumps(row.to_json()))
    assert d["pass"] == "retry" and d["rid"] == "q1|retry" and ResultRow.from_json(d) == row
    assert ArmRef.parse("map:task_*").matches("task_zebralogic")
