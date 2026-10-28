"""No-generation proxies of map quality, one JSON per map at ``<hot>/proxy/<pair>/<run_key>.json``.

* fit: recorded stage-1 / stage-2 stats (``--fit-only``: no GPU). * cbr: true-token NLL of the stage-2 held-out rows
under native / mapped / no-context caches, CBR, KL. * long: NLL of a held-out doc's last 512 tokens after a prefix.
* rank: per-layer K / V energy rank of receiver and source, and the query-aware key rank. Models load once; maps swap.

    python scripts/proxy_score.py --pair qwen3-1.7b__qwen3-4b --map fcc01761d72cd20a [--map RUN_KEY:REF ...]
        [--parts cbr,long,rank] [--max-rows 8] [--map-dtype fp32] [--long-recipe R] [--restore] [--fit-only]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

FORMAT = "kvt-proxy-v1"
RUN_KEY = re.compile(r"[0-9a-f]{16}")
THRESHOLDS = (0.90, 0.95, 0.99)
N_BOOT, SEED = 2000, 0


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ------------------------------------------------------------------------------------------------- row statistics
def _ids(tokens: Sequence[int], device: torch.device | str) -> Tensor:
    return torch.tensor([list(tokens)], dtype=torch.long, device=device)


def nll_rows(logits: Tensor, cont: Sequence[int], rows: Sequence[int]) -> Tensor:
    """[n] true-token NLL at continuation ``rows`` (row j predicts ``cont[j + 1]``; rows without a next token drop)."""
    keep = [j for j in rows if j + 1 < len(cont)]
    if not keep:
        return torch.zeros(0)
    at = torch.tensor(keep, device=logits.device)
    tgt = torch.tensor([cont[j + 1] for j in keep], device=logits.device)
    lp = torch.log_softmax(logits[at].float(), dim=-1)
    return -lp.gather(-1, tgt[:, None])[:, 0].cpu()


def kl_mean(native: Tensor, other: Tensor, rows: Sequence[int], weights: Sequence[float] | None = None) -> float:
    """Row mean (``weights``: copy-weighted) of the exact forward KL(native || other) at ``rows``."""
    from kvt.train.loss_terms import forward_kl_rows

    at = torch.tensor(list(rows), device=native.device)
    kl = forward_kl_rows(native[at], other[at].to(native.device)).cpu().double()
    w = torch.ones_like(kl) if weights is None else torch.tensor(list(weights), dtype=torch.float64)
    return float((kl * w).sum() / w.sum())


def mean(xs: Tensor) -> float:
    return float(xs.double().mean()) if xs.numel() else float("nan")


# ------------------------------------------------------------------------------------------------- caches
def head_ids(ex_prefix: Sequence[int], head: int, seq_prefix: Sequence[int]) -> tuple[int, ...]:
    """The receiver-native head of a prefix: its chat head, else the raw ``seq_prefix`` it opens with, else none."""
    if head:
        return tuple(ex_prefix[:head])
    sp = tuple(seq_prefix)
    return sp if sp and tuple(ex_prefix[:len(sp)]) == sp else ()


def native_logits(tgt: Any, prefix: Sequence[int], cont: Sequence[int]) -> Tensor:
    """[c, V] receiver logits at every continuation row of its own prefill of ``prefix + cont``."""
    return tgt.prefill(_ids((*prefix, *cont), tgt.input_device), logits_to_keep=len(cont)).logits[0]


def cont_logits(tgt: Any, cache: Any, start: int, cont: Sequence[int]) -> Tensor:
    """[c, V] receiver logits of ``cont`` fed at positions ``start..`` on top of ``cache``."""
    dev = tgt.input_device
    pos = torch.arange(start, start + len(cont), device=dev)[None]
    return tgt.prefill(_ids(cont, dev), cache=cache, position_ids=pos, logits_to_keep=len(cont)).logits[0]


def mapped_logits(src: Any, tgt: Any, mapper: Any, map_dtype: torch.dtype | None, source_ids: Sequence[int],
                  prefix: Sequence[int], head: int, cont: Sequence[int], *, map_chunk: int | None) -> Tensor:
    """[c, V] receiver logits of ``cont`` on the mapped cache of ``source_ids`` (first ``head`` rows native), as in
    ``PairObjective.student``."""
    from kvt.maps import bridge

    p = len(prefix)
    slots = bridge.source_slots(src, _ids(source_ids, src.input_device))
    heads = bridge.HeadRows(slots=bridge.native_head_slots(tgt, prefix[:head]), length=head) if head else None
    cache = bridge.mapped_cache(slots, mapper, tgt, positions=torch.arange(p, device=tgt.input_device),
                                map_dtype=map_dtype, frozen=False, chunk=map_chunk, head=heads)
    del slots
    return cont_logits(tgt, cache, p, cont)


@contextmanager
def recording(adapter: Any) -> Iterator[None]:
    """A hybrid adapter records its slot inputs inside the block (``to_slots`` needs them)."""
    rec = getattr(adapter, "record_inputs", None)
    if rec is False:
        adapter.record_inputs = True
    try:
        yield
    finally:
        if rec is False:
            adapter.record_inputs = False


def roundtrip_logits(tgt: Any, prefix: Sequence[int], head: int, cont: Sequence[int]) -> Tensor:
    """[c, V] receiver logits of ``cont`` on its OWN prefix slots through an identity map: checks the cache path."""
    from kvt.maps import bridge

    names = {s.name for s in tgt.cache.mapped_slots}
    with recording(tgt):
        got = tgt.to_slots(tgt.prefill(_ids(prefix, tgt.input_device), logits_to_keep=1).cache)
    slots = {k: v for k, v in got.items() if k in names}
    heads = bridge.HeadRows(slots=bridge.native_head_slots(tgt, prefix[:head]), length=head) if head else None
    cache = bridge.mapped_cache(slots, lambda s: s, tgt, positions=torch.arange(len(prefix), device=tgt.input_device),
                                map_dtype=None, frozen=False, head=heads)
    return cont_logits(tgt, cache, len(prefix), cont)


# ------------------------------------------------------------------------------------------------- P-cbr
def cbr_example(src: Any, tgt: Any, mapper: Any, map_dtype: torch.dtype | None, ex: Any, *, seq_prefix: Sequence[int],
                copy: tuple[float, int], map_chunk: int | None = None, roundtrip: bool = False) -> dict[str, Any]:
    """Per-arm mean NLL and KL(native || arm) of one stage-2 example on its supervised rows."""
    from kvt.train.loss_terms import copy_rows

    rows = [j for j, b in enumerate(ex.mask) if b]
    cw, ngram = copy
    weights = None
    if cw > 0:
        flags = copy_rows(ex.prefix, ex.cont, ngram)
        weights = [1.0 + cw * flags[j] for j in rows]
    base = head_ids(ex.prefix, ex.head, seq_prefix)
    arms: dict[str, Callable[[], Tensor]] = {
        "map": lambda: mapped_logits(src, tgt, mapper, map_dtype, ex.source_ids, ex.prefix, ex.head, ex.cont,
                                     map_chunk=map_chunk),
        "noctx": lambda: native_logits(tgt, base, ex.cont)}
    if roundtrip:
        arms["roundtrip"] = lambda: roundtrip_logits(tgt, ex.prefix, ex.head, ex.cont)
    native = native_logits(tgt, ex.prefix, ex.cont)
    out: dict[str, Any] = {"id": ex.id, "group": ex.group, "prefix": len(ex.prefix), "cont": len(ex.cont),
                           "rows": len(rows), "head": len(base), "nll": {"native": mean(nll_rows(native, ex.cont, rows))},
                           "kl": {}}
    for name, run in arms.items():
        logits = run()
        out["nll"][name] = mean(nll_rows(logits, ex.cont, rows))
        out["kl"][name] = kl_mean(native, logits, rows, weights)
        del logits
    return out


def boot(rows: Sequence[Mapping[str, Any]]) -> Any:
    """One cluster bootstrap over examples (clustered by group) shared by every CBR statistic."""
    from kvt.analysis.stats import ClusterBoot

    return ClusterBoot([str(r["id"]) for r in rows], {str(r["id"]): str(r["group"]) for r in rows}, n_boot=N_BOOT,
                       seed=SEED)


def cbr_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Example-mean NLL per arm, CBR = (noctx - map) / (noctx - native), KLs and F_kl = KL_map / KL_noctx, with 95%
    cluster-bootstrap CIs over examples."""
    import numpy as np

    rows = [r for r in rows if all(math.isfinite(v) for v in r["nll"].values())]
    if not rows:
        return {"n": 0}
    b = boot(rows)

    def v(kind: str, arm: str) -> np.ndarray:
        return np.array([r[kind][arm] for r in rows], dtype=np.float64)

    arms = list(rows[0]["nll"])
    out: dict[str, Any] = {"n": len(rows), "nll": {a: b.mean_vec(v("nll", a)).to_json() for a in arms},
                           "kl": {a: b.mean_vec(v("kl", a)).to_json() for a in rows[0]["kl"]}}
    den = v("nll", "noctx") - v("nll", "native")
    for a in [a for a in arms if a not in ("native", "noctx")]:
        out[f"cbr_{a}" if a != "map" else "cbr"] = b.ratio_vec(v("nll", "noctx") - v("nll", a), den).to_json()
    out["f_kl"] = b.ratio_vec(v("kl", "map"), v("kl", "noctx")).to_json()
    return out


# ------------------------------------------------------------------------------------------------- P-long
def long_windows(ids: Sequence[int], head: Sequence[int], bins: Sequence[int], tail: int) -> list[tuple[int, int, int]]:
    """(bin, prefix length, body start) per bin: prefix = ``head`` + the doc tokens right before its last ``tail + 1``
    (the continuation fed natively; its last ``tail`` tokens are scored), at most ``bin`` tokens."""
    h, end = len(head), len(ids) - tail - 1
    out = []
    for b in bins:
        n = min(b, end)
        if n <= h:
            continue
        out.append((b, n, end - (n - h)))
    return out


def long_doc(src: Any, tgt: Any, mapper: Any, map_dtype: torch.dtype | None, doc: Any, *, head: Sequence[int],
             bins: Sequence[int], tail: int, source_chunk: int | None, memo: dict) -> list[dict[str, Any]]:
    """Per bin the mean NLL of the doc's last ``tail`` tokens after a native / mapped / no-context prefix; native and
    no-context come from ``memo`` when another map already scored them."""
    from kvt.maps import bridge

    ids, h = tuple(doc.ids), tuple(head)
    if h and ids[:len(h)] != h:
        h = ()
    cont = ids[-(tail + 1):]
    rows = list(range(tail))
    nkey = (doc.id, "noctx", len(cont))
    if nkey not in memo:
        memo[nkey] = mean(nll_rows(native_logits(tgt, h, cont), cont, rows))
    out = []
    for b, n, start in long_windows(ids, h, bins, tail):
        prefix = (*h, *ids[start:len(ids) - tail - 1])
        assert len(prefix) == n
        key = (doc.id, "native", n, len(cont))
        if key not in memo:
            memo[key] = mean(nll_rows(native_logits(tgt, prefix, cont), cont, rows))
        cache = bridge.mapped_prefix(src, tgt, mapper, _ids(prefix, src.input_device), map_dtype=map_dtype,
                                     head=h or None, source_chunk=source_chunk)
        nll_map = mean(nll_rows(cont_logits(tgt, cache, n, cont), cont, rows))
        del cache
        out.append({"doc": doc.id, "bin": b, "prefix": n, "nll": {"native": memo[key], "map": nll_map,
                                                                  "noctx": memo[nkey]}})
    return out


def long_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per bin: mean NLL per arm, mean prefix length and CBR with a bootstrap CI over docs."""
    import numpy as np

    from kvt.analysis.stats import ClusterBoot

    out: dict[str, Any] = {}
    for b in sorted({r["bin"] for r in rows}):
        rs = [r for r in rows if r["bin"] == b and all(math.isfinite(x) for x in r["nll"].values())]
        if not rs:
            continue
        bt = ClusterBoot([r["doc"] for r in rs], {r["doc"]: r["doc"] for r in rs}, n_boot=N_BOOT, seed=SEED)

        def v(arm: str, rs: Sequence[Mapping[str, Any]] = rs) -> np.ndarray:
            return np.array([r["nll"][arm] for r in rs], dtype=np.float64)

        out[str(b)] = {"n": len(rs), "prefix_mean": float(np.mean([r["prefix"] for r in rs])),
                       "nll": {a: bt.mean_vec(v(a)).to_json() for a in ("native", "map", "noctx")},
                       "gap_native": bt.mean_vec(v("noctx") - v("native")).to_json(),
                       "cbr": bt.ratio_vec(v("noctx") - v("map"), v("noctx") - v("native")).to_json()}
    return out


# ------------------------------------------------------------------------------------------------- P-rank
def energy_dims(eig: Tensor, thresholds: Sequence[float] = THRESHOLDS) -> dict[str, int]:
    """Fewest top eigen-directions holding each share of the total energy (eigenvalues clamped at 0)."""
    e = eig.double().clamp(min=0).sort(descending=True).values
    total = float(e.sum())
    if total <= 0:
        return {f"d{round(t * 100)}": 0 for t in thresholds}
    cum = (e.cumsum(0) / total).tolist()
    return {f"d{round(t * 100)}": next((i + 1 for i, c in enumerate(cum) if c >= t - 1e-12), len(cum))
            for t in thresholds}


def psd_sqrt(m: Tensor) -> Tensor:
    w, v = torch.linalg.eigh(m.double())
    return (v * w.clamp(min=0).sqrt()) @ v.T


def qk_dims(s_q: Tensor, s_k: Tensor) -> dict[str, int]:
    """Energy dims of the query-aware key spectrum: eigenvalues of S_q^1/2 S_k S_q^1/2 (their sum = E[(q.k)^2])."""
    r = psd_sqrt(s_q)
    return energy_dims(torch.linalg.eigvalsh(r @ s_k.double() @ r))


QK_IMPL = "kvt_proxy_qk"
_QK: list[tuple[str, dict[int, list[Tensor]]]] = []   # (wrapped impl, layer -> [S_q, S_k] per KV head)


def _qk_attention(module: Any, query: Tensor, key: Tensor, value: Tensor, attention_mask: Any, **kw: Any) -> Any:
    """Record post-RoPE query / new-key second moments per KV head, then run the wrapped attention."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    impl, acc = _QK[-1]
    with torch.no_grad():
        b, h, q, d = query.shape
        hkv = key.shape[1]
        qf = query.detach().float().reshape(b, hkv, h // hkv, q, d)
        kf = key.detach()[:, :, -q:].float()
        s_q = torch.einsum("bjgqd,bjgqe->jde", qf, qf) / (h // hkv)
        s_k = torch.einsum("bjqd,bjqe->jde", kf, kf)
        layer = int(getattr(module, "layer_idx", id(module)))
        if layer in acc:
            acc[layer][0] += s_q
            acc[layer][1] += s_k
        else:
            acc[layer] = [s_q, s_k]
    return ALL_ATTENTION_FUNCTIONS[impl](module, query, key, value, attention_mask, **kw)


@contextmanager
def qk_moments(adapter: Any) -> Iterator[dict[int, list[Tensor]]]:
    """Inside the block the adapter's attention records per-layer query / key moments (layer -> [S_q, S_k] [Hkv, d, d])."""
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    cfg = adapter.model.config
    prev = cfg._attn_implementation
    if prev not in ALL_ATTENTION_FUNCTIONS:
        raise ValueError(f"{adapter.spec.name}: attention {prev!r} is not a registered interface")
    if QK_IMPL not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(QK_IMPL, _qk_attention)
    if prev in ALL_MASK_ATTENTION_FUNCTIONS:
        ALL_MASK_ATTENTION_FUNCTIONS.register(QK_IMPL, ALL_MASK_ATTENTION_FUNCTIONS[prev])
    acc: dict[int, list[Tensor]] = {}
    _QK.append((prev, acc))
    cfg._attn_implementation = QK_IMPL
    try:
        yield acc
    finally:
        cfg._attn_implementation = prev
        _QK.pop()


def rank_stats(adapter: Any, docs: Sequence[Sequence[int]], *, query_aware: bool = True) -> dict[str, Any]:
    """Per mapped slot and layer the energy dims of the uncentred RoPE-free slot second moment over ``docs``, and per
    attention layer the query-aware key dims (mean over KV heads)."""
    names = {s.name for s in adapter.cache.mapped_slots}
    mom: dict[tuple[str, int], Tensor] = {}
    qk: dict[int, list[Tensor]] = {}
    for ids in docs:
        with torch.no_grad(), recording(adapter), (qk_moments(adapter) if query_aware else _null()) as acc:
            slots = adapter.capture_slots(_ids(ids, adapter.input_device))
        for name, per in slots.items():
            if name not in names:
                continue
            for i, x in enumerate(per):
                if x is None:
                    continue
                f = x.reshape(-1, x.shape[-1]).float()
                m = f.T @ f
                mom[(name, i)] = mom[(name, i)] + m if (name, i) in mom else m
        del slots
        for layer, (s_q, s_k) in (acc or {}).items():
            if layer in qk:
                qk[layer][0] += s_q
                qk[layer][1] += s_k
            else:
                qk[layer] = [s_q, s_k]
    out: dict[str, Any] = {"docs": len(docs), "tokens": sum(len(d) for d in docs), "slots": {}, "qk": {}}
    for (name, i), m in sorted(mom.items()):
        out["slots"].setdefault(name, {})[str(i)] = {"width": int(m.shape[0]),
                                                     **energy_dims(torch.linalg.eigvalsh(m.double()))}
    for layer, (s_q, s_k) in sorted(qk.items()):
        per = [qk_dims(s_q[j], s_k[j]) for j in range(s_q.shape[0])]
        out["qk"][str(layer)] = {"head_dim": int(s_q.shape[-1]), "kv_heads": len(per),
                                 **{k: sum(p[k] for p in per) / len(per) for k in per[0]}}
    out["totals"] = rank_totals(out)
    return out


@contextmanager
def _null() -> Iterator[None]:
    yield None


def rank_totals(r: Mapping[str, Any]) -> dict[str, Any]:
    """Per slot (and ``kv`` = k + v; ``qk``) the energy dims and widths summed over layers."""
    out: dict[str, Any] = {}
    for name, layers in r["slots"].items():
        out[name] = {k: sum(v[k] for v in layers.values()) for k in ("width", *(f"d{round(t * 100)}" for t in THRESHOLDS))}
    if "k" in out and "v" in out:
        out["kv"] = {k: out["k"][k] + out["v"][k] for k in out["k"]}
    if r["qk"]:
        out["qk"] = {k: sum(v[k] for v in r["qk"].values()) for k in ("head_dim", *(f"d{round(t * 100)}" for t in THRESHOLDS))}
    return out


def rank_expansion(recv: Mapping[str, Any], src: Mapping[str, Any]) -> dict[str, float]:
    """Receiver / source summed energy dims (and widths) of the k + v slots per threshold."""
    a, b = recv["totals"].get("kv"), src["totals"].get("kv")
    if not a or not b:
        return {}
    return {k: a[k] / b[k] for k in a if b[k]}


# ------------------------------------------------------------------------------------------------- P-fit
def map_params(path: Path) -> int:
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        return int(sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys()))


def fit_stats(rec: Mapping[str, Any], map_path: Path) -> dict[str, Any]:
    """The recorded fit statistics of a map (CPU)."""
    s1, s2 = rec.get("stage1") or {}, rec.get("stage2") or {}
    curve = s2.get("curve") or []
    kl = (((rec.get("method") or {}).get("stage2") or {}).get("loss") or {}).get("terms", {}).get("kl") or {}
    nrmse = s1.get("nrmse") or {}
    return {"best_kl": s2.get("best_kl"), "base_kl": curve[0][1] if curve else None, "best_step": s2.get("best_step"),
            "n_heldout": s2.get("n_heldout"), "selection": s2.get("selection"), "nrmse": nrmse,
            "nrmse_k": nrmse.get("k"), "nrmse_v": nrmse.get("v"), "nrmse_pooled": nrmse.get("pooled"),
            "map_params": map_params(map_path) if map_path.exists() else None,
            "copy_weight": float(kl.get("copy_weight", 0.0) or 0.0), "copy_ngram": int(kl.get("copy_ngram", 2) or 2),
            "trained_max_tokens": rec.get("trained_max_tokens")}


def geometry(ctx: Any, pair: Any) -> dict[str, Any]:
    """Nominal expansion: receiver / source mapped cache width per token (summed over layers)."""
    from kvt.models.registry import cache_spec

    w = {}
    for role, name in (("source", pair.source), ("receiver", pair.receiver)):
        cs = ctx.cached(("cache_spec", name), lambda name=name: cache_spec(ctx.models[name]))
        w[role] = {s.name: s.width * len(s.layers) for s in cs.mapped_slots}
    kv = {r: sum(v for k, v in w[r].items() if k in ("k", "v")) for r in w}
    return {"width": w, "kv": kv, "expansion_kv": kv["receiver"] / kv["source"] if kv["source"] else None,
            "expansion_all": sum(w["receiver"].values()) / max(1, sum(w["source"].values()))}


# ------------------------------------------------------------------------------------------------- I/O
def out_path(pair: str, run_key: str) -> Path:
    from kvt import paths

    return paths.hot(f"proxy/{pair}/{run_key}.json")


def finite(obj: Any) -> Any:
    """``obj`` with every non-finite float as None (strict JSON)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): finite(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [finite(v) for v in obj]
    return obj


def write(path: Path, obj: Mapping[str, Any]) -> None:
    from kvt.store import atomic

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_json_atomic(path, finite(obj))


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def restore(rels: Sequence[str]) -> None:
    """Copy durable ``rels`` (absent on hot) to hot, with the store's verified, hang-retried reads."""
    from kvt import paths
    from kvt.store import sync

    want = [r for r in dict.fromkeys(rels) if not paths.hot(r).exists()]
    if want:
        log(f"restore {len(want)}: {want}")
        rep = sync.restore_report(want)
        if rep.refused:
            raise RuntimeError(f"restore refused: {rep.refused}")


def data_pins(ctx: Any, method: Any) -> list[str]:
    """``data/<pin>`` of the durable pins ``method`` or its prompt set names."""
    from kvt import paths

    have = sorted(os.listdir(paths.durable("data")))
    prompts = getattr(getattr(method.stage2, "data", None), "prompts", None)
    text = repr(method) + repr(ctx.prompts.get(prompts))
    return [paths.data_rel(p) for p in have if f"'{p}'" in text]


def recorded_map(ctx: Any, pair_name: str, rec: Mapping[str, Any]) -> str | None:
    """Add the method ``rec`` was fitted with to the pair as recipe ``record-<run key>`` (the recipe of its name may
    have moved on); None when that method no longer builds."""
    from kvt.config.load import build
    from kvt.config.schema import MapEntry, MethodConfig

    name = f"record-{rec['run_key']}"
    pair = ctx.pairs[pair_name]
    if name in pair.maps:
        return name
    try:
        m = build(MethodConfig, rec["method"])
        entry = MapEntry(preset=rec.get("preset") or "kvlingo", task=rec.get("task"), override=rec.get("override") or {},
                         method=m, evals="selection")
    except (TypeError, ValueError, KeyError) as e:
        log(f"record {rec['run_key']}: its method no longer builds ({e}); using recipe {rec['map_name']}")
        return None
    ctx.pairs[pair_name] = replace(pair, maps={**pair.maps, name: entry})
    return name


def with_record_answers(fi: Any, rec: Mapping[str, Any] | None, restore_ok: bool) -> Any:
    """``fi`` reading the answer set ``rec`` was trained on (the recipe may now resolve another set)."""
    from kvt import paths
    from kvt.gen.answers import header_from_json

    want = ((rec or {}).get("stage2_inputs") or {}).get("answers")
    if not want or fi.answers is None or fi.answers.answers_key == want:
        return fi
    if restore_ok:
        restore([paths.policy_rel(fi.tgt.name, want)])
    h = header_from_json(json.loads(paths.hot(paths.answers_header_rel(fi.tgt.name, want)).read_text()))
    return replace(fi, answers=h, stage2_inputs={**fi.stage2_inputs, "answers": want})


def fit_input_rels(fi: Any) -> list[str]:
    """What building ``fi``'s stage-2 examples reads besides data pins (as ``kvt.pipeline.steps.FitBody.inputs``)."""
    from kvt import paths

    out = []
    if fi.answers is not None:
        out.append(paths.policy_rel(fi.tgt.name, fi.answers.answers_key))
    s2 = fi.method.stage2
    if s2 is not None and s2.data.kind == "traces":
        spec = fi.ctx.evals.evals[s2.data.traces_eval]
        out += [paths.result_rel(spec.id, f"native/{fi.tgt.name}", str(k)) for k in fi.stage2_inputs.values()]
    return out


# ------------------------------------------------------------------------------------------------- models
MAP_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def bind_map(source: Any, decoder: Any, path: Path, digest: str, dtype: str) -> Any:
    """The map part of ``kvt.evals.run.load_arm``: digest check, token / type-band features on, placed and cast."""
    from kvt.maps import tokfeat
    from kvt.maps.artifact import SlotMap
    from kvt.models.gemma4 import enable_type_bands_for

    m = SlotMap.load(path)
    if m.digest() != digest:
        raise ValueError(f"{path}: map digest {m.digest()} != record digest {digest}")
    kind = tokfeat.map_kind(m)
    if kind is not None and tokfeat.kind_of(source) not in (None, kind):
        setattr(source, tokfeat.ATTR, None)       # another map of this run read another token-feature kind
    tokfeat.enable(source, kind)
    enable_type_bands_for(source, {s for lm in m.layers for _, s in lm.inputs})
    m = m.shard(getattr(decoder, "tp", None))
    return m.to(lambda lm: source.layer_devices[lm.inputs[0][0]], MAP_DTYPES[dtype])


def load_pair_models(ctx: Any, pair: Any, run_key: str, digest: str, dtype: str, devices: tuple[str, ...]) -> Any:
    """Source + receiver + first map through ``kvt.evals.run.load_arm`` (no generator)."""
    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.base import ArmId
    from kvt.evals.run import load_arm

    arm = ArmId(kind="mapped", label=f"map:{run_key}", model=pair.receiver, backend=BackendId(kind="hf"),
                source=pair.source, pair=pair.name, map_digest=digest, map_dtype=dtype, map_run_key=run_key)
    spec = SimpleNamespace(id="proxy", mode="choice")   # choice: load_arm builds no generator
    return load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(), rules=ctx.rules,  # type: ignore[arg-type]
                    devices=devices)


# ------------------------------------------------------------------------------------------------- main
def parse_maps(specs: Sequence[str]) -> list[tuple[str, str | None]]:
    out = []
    for s in specs:
        rk, _, ref = s.partition(":")
        out.append((rk, ref or None))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--map", action="append", required=True, metavar="RUN_KEY[:REF]",
                    help="a map of the pair; REF = the recipe, or the run key of the map, whose stage-2 examples are "
                         "scored (default: this map's own; required for stage-1-only maps)")
    ap.add_argument("--parts", default="cbr,long,rank")
    ap.add_argument("--max-rows", type=int, default=None, help="cap examples / long docs / rank docs (smoke runs)")
    ap.add_argument("--map-dtype", choices=sorted(MAP_DTYPES), default="fp32",
                    help="fp32 = the stage-2 selection path (train_fp32); bf16 = the eval arms")
    ap.add_argument("--long-recipe", default=None, help="recipe or map run key whose stage-1 select docs P-long / "
                    "P-rank read (default: each map's own; pass one for maps compared together)")
    ap.add_argument("--long-bins", default="8192,16384,32768")
    ap.add_argument("--long-tail", type=int, default=512)
    ap.add_argument("--long-docs", type=int, default=32)
    ap.add_argument("--rank-docs", type=int, default=16)
    ap.add_argument("--rank-tokens", type=int, default=8192)
    ap.add_argument("--source-chunk", type=int, default=8192, help="P-long source prefill chunk (streamed map)")
    ap.add_argument("--roundtrip", action="store_true", help="also score the receiver's own slots through an identity "
                    "map (cache-path check: CBR 1, KL 0)")
    ap.add_argument("--restore", action="store_true", help="copy missing maps, data pins and answers from durable")
    ap.add_argument("--fit-only", action="store_true", help="recorded stats only (CPU, no models)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None, help="output dir (default <hot>/proxy/<pair>)")
    a = ap.parse_args(argv)

    from kvt import paths
    from kvt.config.load import load_pair
    from kvt.fit import config_context, fit_inputs, stage2_data
    from kvt.models.chat import seq_prefix_ids

    parts = set(a.parts.split(",")) - {""}
    unknown = parts - {"cbr", "long", "rank"}
    if unknown:
        ap.error(f"unknown parts {sorted(unknown)}")
    maps = parse_maps(a.map)
    if a.restore and not a.fit_only:
        restore([paths.map_rel(a.pair, rk) for rk, _ in maps])

    def record(rk: str) -> dict[str, Any]:
        if a.restore:
            restore([paths.map_record_rel(a.pair, rk)])
        return json.loads(paths.hot(paths.map_record_rel(a.pair, rk)).read_text())

    recs = {rk: record(rk) for rk, _ in maps}
    refs: dict[str, str] = {}   # run key -> the map run key or recipe whose stage-2 examples are scored
    for rk, ref in maps:
        refs[rk] = ref or rk
        if recs[rk].get("stage2") is None and not ref and "cbr" in parts:
            ap.error(f"map {rk} ({recs[rk]['map_name']}) has no stage 2: name the recipe or reference map whose "
                     f"examples to score ({rk}:<recipe or run key>)")
    named = [r for r in (*refs.values(), a.long_recipe) if r and not RUN_KEY.fullmatch(r)]
    ctx = config_context((a.pair,), maps=tuple(sorted(set(named))))
    pair = ctx.pairs[a.pair]
    out_dir = Path(a.out) if a.out else None
    header = {"format": FORMAT, "pair": a.pair, "source": pair.source, "receiver": pair.receiver, "code": git_sha(),
              "geometry": geometry(ctx, pair)}

    docs: dict[str, Any] = {}

    def fi_of(ref: str) -> tuple[Any, dict[str, Any] | None]:
        """(FitInputs, the record it reproduces) of a map run key (its recorded method) or a recipe name."""
        rec = (recs.get(ref) or record(ref)) if RUN_KEY.fullmatch(ref) else None
        name = recorded_map(ctx, a.pair, rec) if rec is not None else ref
        if name is None:
            name = rec["map_name"]   # type: ignore[index]
            cur = ctx.pairs[a.pair]
            if name not in cur.maps:
                ctx.pairs[a.pair] = replace(cur, maps={**cur.maps, name: load_pair(a.pair, maps=(name,)).maps[name]})
        if a.restore:
            answers = ((rec or {}).get("stage2_inputs") or {}).get("answers")
            restore([*data_pins(ctx, ctx.pairs[a.pair].maps[name].method),
                     *([paths.policy_rel(ctx.pairs[a.pair].receiver, answers)] if answers else [])])
        fi = with_record_answers(fit_inputs(ctx, a.pair, name), rec, a.restore)
        if a.restore:
            restore(fit_input_rels(fi))
        return fi, rec

    results: dict[str, dict[str, Any]] = {}
    for rk, _ in maps:
        rec = recs[rk]
        mp = paths.hot(paths.map_file_rel(a.pair, rk))
        results[rk] = {**header, "run_key": rk, "map_name": rec["map_name"], "data_recipe": refs[rk],
                       "digest": rec["digest"], "map_dtype": a.map_dtype, "fit": fit_stats(rec, mp),
                       "args": {k: v for k, v in vars(a).items() if k not in ("map",)}}
    if a.fit_only:
        for rk, r in results.items():
            write((out_dir / f"{rk}.json") if out_dir else out_path(a.pair, rk), r)
        log(f"wrote {len(results)} fit-only JSONs")
        return 0

    dev = (a.device,)
    first = maps[0][0]
    t0 = time.time()
    loaded = load_pair_models(ctx, pair, first, recs[first]["digest"], a.map_dtype, dev)
    src, tgt = loaded.source, loaded.decoder
    log(f"models loaded in {time.time() - t0:.0f}s: {pair.source} -> {pair.receiver}")
    tok = ctx.tokenizer(pair.receiver)
    seq_prefix = seq_prefix_ids(ctx.models[pair.receiver], tok)
    cap = (lambda xs: xs[:a.max_rows]) if a.max_rows else (lambda xs: xs)
    long_memo: dict = {}
    rank_cache: dict[str, Any] = {}

    for idx, (rk, _) in enumerate(maps):
        rec, res = recs[rk], results[rk]
        path = (out_dir / f"{rk}.json") if out_dir else out_path(a.pair, rk)
        mapper = loaded.slot_map if idx == 0 else bind_map(src, tgt, paths.hot(paths.map_file_rel(a.pair, rk)),
                                                           rec["digest"], a.map_dtype)
        dtype = MAP_DTYPES[a.map_dtype]
        fi, data_rec = fi_of(refs[rk])
        want = (data_rec or {}).get("stage2_inputs")
        res["data_check"] = {"data_ref": refs[rk], "run_key": fi.run_key,
                             "reproduces_record": data_rec is not None and fi.run_key == data_rec["run_key"],
                             "stage2_inputs": fi.stage2_inputs, "record_stage2_inputs": want,
                             "same_inputs": want is None or fi.stage2_inputs == want}
        with torch.no_grad():
            if "cbr" in parts:
                from kvt.models.base import sdpa_no_cudnn

                data = stage2_data(fi)
                exs = cap(list(data.heldout))
                sha = (((data_rec or {}).get("stage2") or {}).get("examples") or {}).get("sha")
                res["data_check"].update({"examples_sha": data.sha, "record_examples_sha": sha})
                t1, rows = time.time(), []
                for i, ex in enumerate(exs):
                    with sdpa_no_cudnn():
                        rows.append(cbr_example(src, tgt, mapper, dtype, ex, seq_prefix=seq_prefix,
                                                copy=(res["fit"]["copy_weight"], res["fit"]["copy_ngram"]),
                                                roundtrip=a.roundtrip))
                    if i % 10 == 0 or i == len(exs) - 1:
                        log(f"{rk} cbr {i + 1}/{len(exs)}: {rows[-1]['nll']} kl {rows[-1]['kl']}")
                res["cbr"] = {**cbr_summary(rows), "seconds": round(time.time() - t1, 1), "rows": rows}
                kl = res["cbr"].get("kl", {}).get("map", {}).get("mean")
                best = res["fit"]["best_kl"]
                res["cbr"]["kl_over_best_kl"] = kl / best if kl is not None and best else None
                write(path, res)
                log(f"{rk} cbr: CBR {res['cbr'].get('cbr')} KL {kl} (record best_kl {best})")
            long_fi = fi_of(a.long_recipe or rk)[0]
            dkey = long_fi.docs.sha
            if dkey not in docs:
                docs[dkey] = long_fi.docs.select
            if "long" in parts:
                t1, rows = time.time(), []
                bins = [int(b) for b in a.long_bins.split(",")]
                sel = cap(list(docs[dkey][:a.long_docs]))
                for i, d in enumerate(sel):
                    with sdpa_no_cudnn():
                        rows += long_doc(src, tgt, mapper, dtype, d, head=seq_prefix, bins=bins, tail=a.long_tail,
                                         source_chunk=a.source_chunk, memo=long_memo)
                    log(f"{rk} long {i + 1}/{len(sel)}: {rows[-1] if rows else None}")
                res["long"] = {"docs": long_fi.docs.spec, "docs_sha": dkey, "tail": a.long_tail,
                               **long_summary(rows), "seconds": round(time.time() - t1, 1), "rows": rows}
                write(path, res)
            if "rank" in parts:
                if dkey not in rank_cache:
                    t1 = time.time()
                    sel = [tuple(d.ids[:a.rank_tokens]) for d in cap(list(docs[dkey][:a.rank_docs]))]
                    rank_cache[dkey] = {"docs": long_fi.docs.spec, "docs_sha": dkey,
                                        "receiver": rank_stats(tgt, sel), "source": rank_stats(src, sel)}
                    rank_cache[dkey]["expansion"] = rank_expansion(rank_cache[dkey]["receiver"],
                                                                   rank_cache[dkey]["source"])
                    rank_cache[dkey]["seconds"] = round(time.time() - t1, 1)
                    log(f"rank: expansion {rank_cache[dkey]['expansion']}")
                res["rank"] = rank_cache[dkey]
        res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        write(path, res)
        log(f"wrote {path}")
        del mapper
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
    return 0


if __name__ == "__main__":
    sys.exit(main())
