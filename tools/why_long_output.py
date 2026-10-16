"""WHY do generic KV-cache maps work for short outputs but fail for long ones (where task maps work)? (report 1015)

Hypotheses: H1 COMPOUNDING (small uniform per-token error, accumulating along a long trajectory), H2 RECALL (error
concentrated on tokens that look up exact context details), H3 QUERY MISMATCH (the map is accurate for the queries it
was trained under -- document continuation -- but not for reasoning / coding / summarising queries).

Modes (all outputs on LOCAL disk, default /root/why_long; maps staged to /dev/shm/why_long_maps):

  stage      resolve every map from ITS OWN store (explicit mapper root + run-config root: the 1013 shared store
             $LOT/kvt and the H200 store $LOT/kvt_dc_h200), copy the mapper files to /dev/shm and the 8B native /
             mapped-arm eval result files (+ DevEval score files) to local disk, ONE serial reader. maps.json records
             rc, store, source path, digest; every result file's mapper_digest is checked against the staged map.
  tf         TEACHER-FORCED on 8B's OWN native responses (first <= 2,048 tokens; kvt.task_stage2.build_trace_items, the
             TraceKL item format): per item, arms
               native      8B over the whole item (= the teacher; kvt.task_stage2.teacher_rows)
               native_split  8B prefix cache of the context + tail decoded on it (numerics floor of the split path)
               <map>       A prefills the context, kvt.arm.bridge_cache maps it, 8B decodes question + response on it
                           (= kvt.task_stage2.student_rows, the eval path)
               A           1.7B natively over the whole item (KL of 1.7B's distribution vs 8B's on the same tokens)
               Bq          8B with the context ABSENT (kvt.reason.build_ids with_context=False): the "unreadable" floor
             per response token: KL(native || arm) over the full vocab, top-1 agreement, p(token), native entropy / top-1
             prob, position, copy flags (context copy = completes a context 4-gram NOT earlier in question+output;
             self copy = completes a 4-gram earlier in question+output; lookup position = the preceding 3-gram occurs in
             the context). Per SAMPLED layer and response query: attention mass on the context, JS of the context-
             restricted attention, top-8 attended context positions overlap, attention-output (o_proj input) relative
             error -- "sys" (the mapped run's own queries on its own cache vs native) and "iso" (NATIVE queries on
             [mapped context K/V ; native tail K/V] vs native: only the context cache differs) + the query-weighted
             attention-logit error q.dk/sqrt(d) (native-attention-weighted RMS over context positions). Per layer (all
             36): mapped vs native context K / V relative error and cosine (query-independent).
             H3 QUERY SWAP: the same iso metrics for "web" queries -- 8B's own sampled plain-text continuation of the
             SAME context prefix (special tokens banned; 256 tokens) -- vs the response queries above.
             quality_short = quality_d50q10 thinking OFF (letters prompt, kvt.evaluate_benchmark ctx split) on the same
             items as quality_d50q10_think: one row (the answer position), response token = 8B's letter.
  onpolicy   each arm's OWN sampled eval trajectories (merged with the budget retry like the eval) teacher-forced through
             native 8B and through the arm's mapped cache: native log p of the arm's token, KL(native || mapped) per
             position, native entropy, copy flags of the arm's token and of native's argmax. The native arm (B) is the
             base rate of "native finds the sampled token unlikely".
  reanchor   ZebraLogic: for failed mapped trajectories with a divergence onset (first native p(token) < .01), keep the
             trajectory up to the onset and continue decoding with the NATIVE cache vs (control) the MAPPED cache, same
             item seed stream (kvt.reason.item_seed salt "reanchor"), eval sampling, total budget = the eval's.
  summarize  tables (item-clustered bootstrap CIs) + plots -> summary.json / tables.md / plots.

    python tools/why_long_output.py stage
    CUDA_VISIBLE_DEVICES=0 python tools/why_long_output.py tf --bench zebralogic --n 50
    CUDA_VISIBLE_DEVICES=0 python tools/why_long_output.py onpolicy --bench zebralogic
    CUDA_VISIBLE_DEVICES=0 python tools/why_long_output.py reanchor --bench zebralogic --per-map 40
    python tools/why_long_output.py summarize
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LOT = Path(os.environ.get("LOT", "/workspace/lambda_OT"))
STORES = {"shared": LOT / "kvt", "h200": LOT / "kvt_dc_h200",
          # diagnostic controls fitted for 1015 (null map, oracle) live in a LOCAL store, never the shared one
          "local": Path(os.environ.get("WHY_LONG_LOCAL_STORE", "/dev/shm/why_long_store"))}
OUT = Path(os.environ.get("WHY_LONG_OUT", "/root/why_long"))
MAP_DIR = Path(os.environ.get("WHY_LONG_MAPS", "/dev/shm/why_long_maps"))
PREFILL, DECODE = "1.7B", "8B"

# generic maps: label -> (run config, store)
GENERIC = {"kvlingo_old": ("rc-a11b3dc31fd7", "shared"),
           "reason_nat4k": ("rc-3ba4e6d11ff0", "h200"),
           "fineweb1k": ("rc-ba298e701117", "h200")}
# per-bench TASK map (shared store)
TASK = {"zebralogic": "rc-d20f4e599ee7", "quality_d50q10_think": "rc-15cdc8b30cb2",
        "quality_short": "rc-15cdc8b30cb2", "deveval": "rc-90962817986b", "qmsum": "rc-4b3e9ddea946"}
TF_BENCHES = ("zebralogic", "quality_d50q10_think", "deveval", "qmsum", "quality_short")
ONPOLICY_BENCHES = ("zebralogic", "quality_d50q10_think", "deveval", "qmsum")
SAMPLED_LAYERS = (2, 9, 16, 23, 30, 35)
TRACE_TOKENS = 2048
WEB_TOKENS = 256
NGRAM = 4


# 1015 diagnostic controls (local store): label -> {bench or "*": rc}
EXTRA = {"null": {"*": "rc-a0df95f05330"},  # rc-a11b3dc31fd7 + learned.pair_shuffle=cross_doc (no-information map)
         "oracle": {"zebralogic": "rc-363f884710b4", "deveval": "rc-a196c7ba002c"}}  # in-sample task recipe


def extra_maps(bench: str, names: list[str] | None) -> dict[str, str]:
    out = {}
    for n in names or []:
        rc = EXTRA[n].get(bench, EXTRA[n].get("*"))
        if rc:
            out[n] = rc
    return out


def all_rcs() -> dict[str, str]:
    """rc -> store of every map used."""
    out = {rc: st for rc, st in GENERIC.values()}
    out.update({rc: "shared" for rc in TASK.values()})
    return out


def maps_for(bench: str) -> dict[str, str]:
    """label -> rc of the maps evaluated on ``bench`` (the 3 generic + the bench's task map)."""
    return {**{k: v[0] for k, v in GENERIC.items()}, "task": TASK[bench]}


# ============================================================================================ pure helpers (tested)
def copy_flags(ids: list[int], split: int, first: int, alt: list[int] | None = None, n: int = NGRAM
               ) -> dict[str, list[bool]]:
    """Per position t in [first, len(ids)): ``ctx`` = ids[t-n+1..t] is a context n-gram (context = ids[:split]) and NOT
    an n-gram of ids[split:t] (the native span so far: question + output), ``self`` = it IS one of ids[split:t],
    ``lookup`` = the preceding (n-1)-gram occurs in the context. The window must lie in [split, t] (as
    kvt.reason_distill.copy_weights). ``alt`` (one token per position): the same flags for that token in place of
    ids[t] (e.g. native's argmax), prefix unchanged."""
    pre = ids[:split]
    ctx = {tuple(pre[i:i + n]) for i in range(len(pre) - n + 1)}
    ctx3 = {tuple(pre[i:i + n - 1]) for i in range(len(pre) - n + 2)}
    seen: set[tuple[int, ...]] = set()
    out: dict[str, list[bool]] = {"ctx": [], "self": [], "lookup": []}
    if alt is not None:
        out.update(alt_ctx=[], alt_self=[])
    for t in range(split + n - 1, len(ids)):
        if t >= first:
            ok = t - n + 1 >= split
            g = tuple(ids[t - n + 1:t + 1])
            out["ctx"].append(ok and g in ctx and g not in seen)
            out["self"].append(ok and g in seen)
            out["lookup"].append(ok and g[:-1] in ctx3)
            if alt is not None:
                ga = g[:-1] + (alt[t - first],)
                out["alt_ctx"].append(ok and ga in ctx and ga not in seen)
                out["alt_self"].append(ok and ga in seen)
        if t - n + 1 >= split:
            seen.add(tuple(ids[t - n + 1:t + 1]))
    pad = (split + n - 1) - first  # positions before the first full window: no flags
    if pad > 0:
        for k in out:
            out[k] = [False] * pad + out[k]
    return out


def onset(p_native: Any, thr: float) -> int:
    """First position whose native probability of the trajectory's token is below ``thr`` (-1 = none)."""
    import numpy as np

    hit = np.nonzero(np.asarray(p_native) < thr)[0]
    return int(hit[0]) if hit.size else -1


def rotate_half(x: Any) -> Any:
    import torch

    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def queries(attn: Any, h: Any, cos: Any, sin: Any) -> Any:
    """Post-RoPE queries [n, Hq, d] (float) of a Qwen3 attention module from its (normed) input rows h [n, D]."""
    n, hd = h.shape[0], attn.head_dim
    q = attn.q_norm(attn.q_proj(h).view(n, -1, hd))
    q = q * cos[:, None, :] + rotate_half(q) * sin[:, None, :]
    return q.float()


def attend(q: Any, K: Any, V: Any, qpos: Any) -> tuple[Any, Any]:
    """Causal GQA attention of queries q [n, Hq, d] at absolute positions qpos [n] over keys/values [Hk, T, d]:
    (probabilities [n, Hq, T] float, output [n, Hq*d] float). Query head h uses KV head h // (Hq / Hk) (repeat_kv)."""
    import torch

    n, hq, d = q.shape
    hk, t = K.shape[0], K.shape[1]
    g = hq // hk
    s = torch.einsum("nkgd,ktd->nkgt", q.view(n, hk, g, d), K.float()) * d ** -0.5
    mask = torch.arange(t, device=q.device)[None, :] > qpos[:, None]
    s = s.masked_fill(mask[:, None, None, :], float("-inf"))
    p = torch.softmax(s, dim=-1)
    o = torch.einsum("nkgt,ktd->nkgd", p, V.float()).reshape(n, hq * d)
    return p.reshape(n, hq, t), o


def compare_attn(pn: Any, on: Any, pm: Any, om: Any, split: int) -> dict[str, Any]:
    """Per query row (mean over heads): context mass (native, mapped), JS of the context-restricted (renormalised)
    distributions [nats], top-8 attended context positions overlap, attention-output relative error."""
    import torch

    cn, cm = pn[..., :split], pm[..., :split]
    mn, mm = cn.sum(-1), cm.sum(-1)
    cn = cn / mn.clamp_min(1e-30)[..., None]
    cm = cm / mm.clamp_min(1e-30)[..., None]
    mid = 0.5 * (cn + cm)
    xl = torch.special.xlogy
    js = 0.5 * ((xl(cn, cn) - xl(cn, mid)).sum(-1) + (xl(cm, cm) - xl(cm, mid)).sum(-1))
    k = min(8, split)
    tn, tm = cn.topk(k, dim=-1).indices, cm.topk(k, dim=-1).indices
    ov = (tn[..., :, None] == tm[..., None, :]).any(-1).float().sum(-1) / k
    err = (om - on).norm(dim=-1) / on.norm(dim=-1).clamp_min(1e-30)
    return {"mass_n": mn.mean(-1), "mass_m": mm.mean(-1), "js": js.mean(-1), "top8": ov.mean(-1), "out_err": err}


def logit_error(q: Any, dK: Any, pn: Any, split: int) -> dict[str, Any]:
    """Attention-logit error of queries q [n, Hq, d] for a context key error dK [Hk, split, d]: per row (mean over
    heads) the native-attention-weighted RMS and the plain RMS of q.dk / sqrt(d) over the context positions."""
    import torch

    n, hq, d = q.shape
    hk = dK.shape[0]
    dl = torch.einsum("nkgd,ktd->nkgt", q.view(n, hk, hq // hk, d), dK.float()).reshape(n, hq, -1) * d ** -0.5
    cn = pn[..., :split]
    cn = cn / cn.sum(-1, keepdim=True).clamp_min(1e-30)
    return {"dlogit_wrms": (cn * dl.square()).sum(-1).sqrt().mean(-1), "dlogit_rms": dl.square().mean(-1).sqrt().mean(-1)}


def token_metrics(t_logp: Any, s_logits: Any, tokens: Any) -> dict[str, Any]:
    """Per row: KL(teacher || student) (full vocab, as kvt.distill.full_forward_kl), top-1 agreement, student p(token).
    ``t_logp`` = teacher log-softmax rows (float), ``s_logits`` student logits rows, ``tokens`` the realised tokens."""
    import torch

    sp = torch.log_softmax(s_logits.float(), dim=-1)
    kl = (t_logp.exp() * (t_logp - sp)).sum(-1)
    top1 = t_logp.argmax(-1) == sp.argmax(-1)
    p_tok = sp.gather(-1, tokens[:, None])[:, 0].exp()
    return {"kl": kl, "top1": top1, "p_tok": p_tok}


# ============================================================================================ map / file resolution
def resolve_map(rc_name: str, store: str) -> dict[str, Any]:
    """The canonically selected mapper of ``rc_name`` in ``store``: run config from <store>/runconfigs, mapper from
    <store>/mappers (kvt.store.find with its MAPPER_ROOT pointed at that store for the call)."""
    from kvt import store as kstore
    from kvt.evaluate_benchmark import _LAMBDA, _STANDARDIZE
    from kvt.runconfig import RunConfig

    root = STORES[store]
    rec_json = json.loads((root / "runconfigs" / f"{rc_name}.json").read_text())
    rc = RunConfig.from_dict(rec_json)
    if rc._preset:
        raise ValueError(f"{rc_name}: preset-backed run configs are not expected here")
    spec = rc.calibration_spec()
    old = kstore.MAPPER_ROOT
    kstore.MAPPER_ROOT = root / "mappers"
    try:
        rec = kstore.find(PREFILL, DECODE, lam=_LAMBDA, stride=spec.capture_stride, standardize=_STANDARDIZE,
                          calib_key=spec.key(), method=rc.method, k=None)
    finally:
        kstore.MAPPER_ROOT = old
    if rec is None:
        raise FileNotFoundError(f"{rc_name}: no selected mapper under {root / 'mappers'}")
    return {"rc": rc_name, "store": store, "slug": rc.slug(), "method": rc.method, "src": rec.path,
            "digest": rec.digest, "sha256": rec.sha256}


def _header(path: Path) -> dict:
    with path.open() as f:
        return json.loads(f.readline() or "{}")


def stage(args: argparse.Namespace) -> None:
    """Copy maps to MAP_DIR and the needed eval result files to OUT/results (serial; few big reads)."""
    from kvt.mapper import load_mapper_artifact

    MAP_DIR.mkdir(parents=True, exist_ok=True)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    maps_json = OUT / "maps.json"
    maps = json.loads(maps_json.read_text()) if maps_json.exists() else {}
    wanted = all_rcs()
    for n in args.extra or []:
        wanted.update({rc: "local" for rc in EXTRA[n].values()})
    for rc, st in wanted.items():
        if rc in maps and Path(maps[rc]["local"]).exists():
            continue
        info = resolve_map(rc, st)
        dst = MAP_DIR / f"{rc}.safetensors"
        t0 = time.time()
        shutil.copyfile(info["src"], dst)
        art = load_mapper_artifact(str(dst), device="cpu")
        if art.digest() != info["digest"]:
            raise ValueError(f"{rc}: staged digest {art.digest()} != store {info['digest']}")
        info["local"] = str(dst)
        maps[rc] = info
        print(f"[stage] {rc} ({st}) {info['slug']}\n        <- {info['src']} ({dst.stat().st_size / 1e9:.2f} GB, "
              f"{time.time() - t0:.0f}s)", flush=True)
        maps_json.write_text(json.dumps(maps, indent=1))
    # the stage-1 BASES (before the learned stage) of every map, from the store's _base_cache (kvt/basecache.py): the
    # ridge_distill base whose key fields match the run config (untagged base calib key, stride, nu, centering)
    import dataclasses

    from kvt.runconfig import RunConfig

    for rc, st in all_rcs().items():  # (bases of the 1015 controls are not needed)
        if f"base:{rc}" in maps and Path(maps[f"base:{rc}"]["local"]).exists():
            continue
        cfg = RunConfig.from_dict(json.loads((STORES[st] / "runconfigs" / f"{rc}.json").read_text()))
        spec = cfg.calibration_spec()
        want = dataclasses.replace(spec, tag="").key()
        hits = []
        for st2 in dict.fromkeys([st, "shared"]):
            d = STORES[st2] / "mappers" / f"{PREFILL}-to-{DECODE}" / "_base_cache"
            for js in sorted(d.glob("ridge_distill_base-*.json")):
                f = json.loads(js.read_text())
                if (f.get("base_calib_key") == want and f.get("capture_stride") == spec.capture_stride
                        and f.get("nu") == cfg.kv_nu and bool(f.get("center_ridge")) == bool(cfg.kv_center_ridge)):
                    hits.append((st2, js, f))
            if hits:
                break
        if len({h[2]["digest"] for h in hits}) != 1:
            raise ValueError(f"{rc}: expected one base, got {[str(h[1]) for h in hits]}")
        st2, js, f = hits[0]
        src = js.with_suffix(".safetensors")
        dst = MAP_DIR / f"base-{rc}.safetensors"
        shutil.copyfile(src, dst)
        art = load_mapper_artifact(str(dst), device="cpu")
        if art.digest() != f["digest"]:
            raise ValueError(f"base of {rc}: digest mismatch")
        maps[f"base:{rc}"] = {"rc": rc, "store": st2, "src": str(src), "digest": f["digest"], "local": str(dst),
                              "base_calib_key": want}
        print(f"[stage] base of {rc} <- {src}", flush=True)
        maps_json.write_text(json.dumps(maps, indent=1))
    # eval result files: 8B native (both stores have the shared native set; take the shared store's) + mapped arms
    index = {}
    for bench in ONPOLICY_BENCHES:
        want = {"B": None, "A": None, **{rc: maps[rc]["digest"] for rc in maps_for(bench).values()},
                **{rc: maps[rc]["digest"] for rc in extra_maps(bench, args.extra).values()}}
        optional = set(extra_maps(bench, args.extra).values())
        for label, digest in want.items():
            if (OUT / "results" / bench / f"{label}.first.jsonl").exists():
                continue
            found = []
            for st, root in STORES.items():
                if label in ("B", "A"):
                    if st != "shared":
                        continue
                    d = root / "reason" / bench / "native" / (DECODE if label == "B" else PREFILL)
                    cands = sorted(d.glob("full-*.jsonl")) if d.exists() else []
                else:
                    d = root / "reason" / bench / f"{PREFILL}-to-{DECODE}"
                    cands = sorted(d.glob(f"A-_B@{label}-*.jsonl")) if d.exists() else []
                for p in cands:
                    if p.name.endswith(".scores.jsonl"):
                        continue
                    s = _header(p).get("settings", {})
                    if s.get("seed") != 0 or (digest is not None and s.get("mapper_digest") != digest):
                        print(f"[stage] skip {p} (seed {s.get('seed')}, digest {s.get('mapper_digest')})")
                        continue
                    found.append((st, p, s))
            firsts = [f for f in found if "retry_of_max_new" not in f[2]]
            retries = [f for f in found if "retry_of_max_new" in f[2]]
            if label in optional and not firsts:
                print(f"[stage] {bench} {label}: no eval results yet, skipped", flush=True)
                continue
            if label == "A" and not firsts:
                print(f"[stage] {bench} A: no 1.7B native results, skipped", flush=True)
                continue
            if label in ("A", "B") and len(firsts) > 1:  # several native sets: the one at the eval's first budget
                firsts = [f for f in firsts if f[2].get("max_new") == min(x[2].get("max_new", 0) for x in firsts)]
            if len(firsts) != 1 or len(retries) > 1:
                raise ValueError(f"{bench} {label}: expected 1 first-pass (+<=1 retry) file, got "
                                 f"{[str(f[1]) for f in found]}")
            entry = {}
            for kind, (st, p, s) in [("first", firsts[0])] + ([("retry", retries[0])] if retries else []):
                dst = OUT / "results" / bench / f"{label}.{kind}.jsonl"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():  # staged already (never rewritten under running jobs)
                    entry[kind] = {"src": str(p), "store": st, "settings": s}
                    continue
                shutil.copyfile(p, dst)
                sc = p.with_name(p.name[:-len(".jsonl")] + ".scores.jsonl")
                if sc.exists():
                    shutil.copyfile(sc, dst.with_name(dst.name[:-len(".jsonl")] + ".scores.jsonl"))
                entry[kind] = {"src": str(p), "store": st, "settings": s}
            index.setdefault(bench, {})[label] = entry
            print(f"[stage] {bench} {label}: {[(k, v['src']) for k, v in entry.items()]}", flush=True)
    ip = OUT / "results" / "index.json"
    old_index = json.loads(ip.read_text()) if ip.exists() else {}
    for b_, v in index.items():
        old_index.setdefault(b_, {}).update(v)
    ip.write_text(json.dumps(old_index, indent=1))


def load_maps(device: str, rcs: list[str]) -> dict[str, Any]:
    from kvt.mapper import load_mapper_artifact

    maps = json.loads((OUT / "maps.json").read_text())
    out = {}
    for rc in rcs:
        art = load_mapper_artifact(maps[rc]["local"], device=device)
        if art.digest() != maps[rc]["digest"]:
            raise ValueError(f"{rc}: digest mismatch")
        out[rc] = art
    return out


def eval_rows(bench: str, label: str, items_by_id: dict[str, Any]) -> dict[str, dict]:
    """The eval's merged rows (first pass + budget retry) of arm ``label`` with re-extracted outcomes; DevEval pass@1
    joined from the score files (by id + text sha256) when present."""
    from kvt import reason as R

    b = R.REASON_BENCHES[bench]
    d = OUT / "results" / bench
    first = R.read_results(d / f"{label}.first.jsonl", b, items_by_id)
    retry_p = d / f"{label}.retry.jsonl"
    rows = R.merge_retry(first, R.read_results(retry_p, b, items_by_id)) if retry_p.exists() else first
    for kind in ("first", "retry"):
        sc = d / f"{label}.{kind}.scores.jsonl"
        if sc.exists():
            for line in sc.read_text().splitlines():
                r = json.loads(line)
                row = rows.get(r.get("id"))
                if row is not None and "pass" in r and \
                        r.get("text_sha256") == hashlib.sha256(row["text"].encode()).hexdigest():
                    row["pass"] = bool(r["pass"])
    return rows


# ============================================================================================ models + forwards
class Models:
    def __init__(self, device: str) -> None:
        import torch

        from kvt.modeling import QwenRotaryAdapter
        from kvt.registry import load_model

        self.device = device
        b = load_model(DECODE, device=device, dtype="bfloat16")
        a = load_model(PREFILL, device=device, dtype="bfloat16")
        self.B, self.tok, self.A = b.model.eval(), b.tokenizer, a.model.eval()
        self.trope, self.srope = QwenRotaryAdapter(self.B), QwenRotaryAdapter(self.A)
        if self.B.config.vocab_size != self.A.config.vocab_size:
            raise ValueError("vocab sizes differ")
        self.stop = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.convert_tokens_to_ids("<|endoftext|>")}
        torch.set_grad_enabled(False)


class Capture:
    """Forward hooks on the sampled layers: the attention module's (normed) input rows + RoPE cos/sin and the o_proj
    input at absolute positions ``qpos`` (the forward's first input token sits at absolute position ``offset``)."""

    def __init__(self, model: Any, layers: tuple[int, ...], qpos: Any, offset: int) -> None:
        self.model, self.layers, self.rel = model, layers, qpos - offset
        self.data: dict[int, dict[str, Any]] = {l: {} for l in layers}
        self.handles: list[Any] = []

    def __enter__(self) -> dict[int, dict[str, Any]]:
        for l in self.layers:
            attn = self.model.model.layers[l].self_attn

            def pre(_m: Any, args: tuple, kwargs: dict, *, l: int = l) -> None:
                hs = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
                cos, sin = kwargs["position_embeddings"]
                self.data[l]["h"] = hs[0, self.rel].detach().clone()
                self.data[l]["cos"] = cos[0, self.rel].detach().clone()
                self.data[l]["sin"] = sin[0, self.rel].detach().clone()

            def opre(_m: Any, args: tuple, *, l: int = l) -> None:
                self.data[l]["o"] = args[0][0, self.rel].detach().float()

            self.handles.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
            self.handles.append(attn.o_proj.register_forward_pre_hook(opre))
        return self.data

    def __exit__(self, *_: object) -> None:
        for h in self.handles:
            h.remove()


def _legacy(cache: Any) -> list[tuple[Any, Any]]:
    from kvt.cache_adapter import to_legacy_cache

    return [(k, v) for k, v in to_legacy_cache(cache)]


def run_full(model: Any, ids: list[int], keep: int, *, cap: tuple | None = None) -> tuple[Any, list, Any]:
    """Model over the whole ``ids``: (logits of the last ``keep`` positions, legacy cache, captured)."""
    import torch

    from kvt.decode import model_device

    x = torch.tensor([ids], device=model_device(model), dtype=torch.long)
    if cap is not None:
        with Capture(model, *cap) as data:
            out = model(input_ids=x, use_cache=True, logits_to_keep=keep)
    else:
        data = None
        out = model(input_ids=x, use_cache=True, logits_to_keep=keep)
    return out.logits[0], _legacy(out.past_key_values), data


def run_tail(model: Any, tail: list[int], prefix: list, *, cap: tuple | None = None) -> tuple[Any, list, Any]:
    """Model decodes ``tail`` on a prefix legacy cache (kvt.decode.decode_boundary, the eval path; the prefix tensors are
    not modified): (logits of every tail position, legacy cache of prefix + tail, captured)."""
    import torch

    from kvt.decode import decode_boundary, model_device

    x = torch.tensor([tail], device=model_device(model), dtype=torch.long)
    if cap is not None:
        with Capture(model, *cap) as data:
            out = decode_boundary(model, x, list(prefix))
    else:
        data = None
        out = decode_boundary(model, x, list(prefix))
    return out.logits[0], _legacy(out.past_key_values), data


def bridged(m: Models, art: Any, ctx_ids: list[int]) -> list:
    """A prefills the context, its cache is mapped into B (kvt.arm.bridge_cache, as kvt.task_stage2.student_rows)."""
    import torch

    from kvt.arm import bridge_cache
    from kvt.decode import model_device

    with torch.inference_mode():
        c = m.A(input_ids=torch.tensor([ctx_ids], device=model_device(m.A), dtype=torch.long), use_cache=True,
                logits_to_keep=1).past_key_values
        out = list(bridge_cache(m.A, m.B, art, c, bridge="mapped", source_rope=m.srope, target_rope=m.trope))
    del c
    return out


def native_prefix(m: Models, ctx_ids: list[int]) -> list:
    from kvt.arm import native_prefix_cache
    import torch

    return list(native_prefix_cache(m.B, torch.tensor([ctx_ids], dtype=torch.long)))


# ============================================================================================ items
def bench_items(bench: str, n: int) -> list[Any]:
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    src = "quality_d50q10_think" if bench == "quality_short" else bench
    return R.REASON_BENCHES[src].load()[:n]


def tf_items(m: Models, bench: str, n: int) -> tuple[list[Any], dict]:
    """TraceItems (kvt.task_stage2) of the first ``n`` eval items with 8B's native response (merged eval rows)."""
    from kvt import reason as R
    from kvt.task_stage2 import TraceItem, build_trace_items

    items = bench_items(bench, n)
    if bench == "quality_short":
        from kvt.benchmarks import get_specs, load_benchmark_rows
        from kvt.benchmarks.spec import with_letter_options
        from kvt.evaluate_benchmark import _split_tokens

        spec = with_letter_options(get_specs(["quality_d50q10"])[0])
        rows = {r.exact_id: r for r in load_benchmark_rows(spec, examples=500)}
        out = []
        for it in items:
            row = rows[it.id]
            ctx, tail = _split_tokens(m.tok, row)
            letters = [m.tok.encode(c, add_special_tokens=False) for c in row.choices]
            assert all(len(x) == 1 for x in letters), row.choices
            # the response token (8B's letter) is set after the native forward (row q_len-1 does not depend on it)
            out.append((TraceItem(id=it.id, doc_id=row.context[:64], ids=tuple(ctx + tail + [letters[0][0]]),
                                  split=len(ctx), q_len=len(tail), t_len=1), [x[0] for x in letters], it))
        return out, {"items": len(items), "used": len(out)}
    b = R.REASON_BENCHES[bench]
    rows = eval_rows(bench, "B", {it.id: it for it in items})
    tis, info = build_trace_items(m.tok, items, rows, TRACE_TOKENS, thinking=b.thinking)
    by_id = {it.id: it for it in items}
    return [(ti, None, by_id[ti.id]) for ti in tis], {k: v for k, v in info.items() if k != "out_of_budget"} | \
        {"out_of_budget": len(info["out_of_budget"])}


# ============================================================================================ tf mode
def sample_continuation(m: Models, prefix: list, last_tok: int, start_pos: int, item_id: str, n_tok: int
                        ) -> list[int]:
    """Sample ``n_tok`` tokens after ``prefix`` (legacy cache of positions [0, start_pos)) + ``last_tok`` at start_pos:
    8B's plain-text continuation of the context, Qwen3 non-thinking sampling, special tokens banned, per-item stream."""
    import torch

    from kvt import reason as R
    from kvt.cache_adapter import create_dynamic_cache

    dev = m.device
    cache = create_dynamic_cache(tuple((k.to(dev), v.to(dev)) for k, v in prefix))
    u = R._uniforms(R.item_seed(0, item_id, "webcont"), n_tok)
    special = int(min(m.stop))
    out: list[int] = []
    feed, pos = last_tok, start_pos
    for i in range(n_tok):
        p = torch.tensor([pos], device=dev)
        o = m.B(input_ids=torch.tensor([[feed]], device=dev), past_key_values=cache, cache_position=p,
                position_ids=p[None], use_cache=True)
        cache = o.past_key_values
        lg = o.logits[0, -1].float().clone()
        lg[special:] = float("-inf")
        feed = int(R._pick(lg[None], torch.tensor([u[i]], device=dev), R.SAMPLING_NOTHINK)[0, 0])
        out.append(feed)
        pos += 1
    return out


def tf_item(m: Models, arts: dict[str, Any], labels: dict[str, str], ti: Any, letters: list[int] | None, it: Any,
            bench: str, doc_cache: dict) -> dict[str, Any]:
    import numpy as np
    import torch

    from kvt import reason as R

    t0 = time.time()
    dev = m.device
    ids = list(ti.ids)
    split, q_len, t_len = ti.split, ti.q_len, ti.t_len
    cont = len(ids) - split
    rows = slice(q_len - 1, q_len - 1 + t_len)
    qpos = torch.arange(split + q_len - 1, split + q_len - 1 + t_len, device=dev)
    L = SAMPLED_LAYERS
    rec: dict[str, Any] = {"id": ti.id, "doc_id": ti.doc_id, "split": split, "q_len": q_len, "t_len": t_len}
    arr: dict[str, Any] = {}

    # ---- native (teacher) over the whole item. Logits: use_cache=False, exactly kvt.task_stage2.teacher_rows (the
    # cached forward picks other bf16 kernels: KL ~1e-3 between the two teachers); K/V + captures: the cached forward
    logits, ncache, ncap = run_full(m.B, ids, cont, cap=(L, qpos, 0))
    del logits
    logits = m.B(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=cont).logits[0]
    t_rows = logits[rows].float()
    if letters is not None:  # quality_short: the response token = 8B's letter
        best = letters[int(t_rows[0, letters].argmax())]
        ids[-1] = best
    toks = torch.tensor(ids[split + q_len: split + q_len + t_len], device=dev)
    t_logp = torch.log_softmax(t_rows, dim=-1)
    del logits, t_rows
    ent = -(t_logp.exp() * t_logp).sum(-1)
    arr["native_entropy"] = ent
    arr["native_top1p"] = t_logp.max(-1).values.exp()
    arr["native_p_tok"] = t_logp.gather(-1, toks[:, None])[:, 0].exp()
    nat_top = t_logp.argmax(-1)
    fl = copy_flags(ids, split, split + q_len, alt=nat_top.tolist())
    for k, v in fl.items():
        arr[f"flag_{k}"] = np.asarray(v[:t_len], dtype=bool)
    if letters is not None:
        arr["letter_set"] = np.asarray(letters)
    qn = {l: queries(m.B.model.layers[l].self_attn, ncap[l]["h"], ncap[l]["cos"], ncap[l]["sin"]) for l in L}
    on_cap = {l: ncap[l]["o"] for l in L}
    del ncap
    nK = {l: ncache[l][0][0] for l in range(len(ncache))}  # [Hk, T, d]
    nV = {l: ncache[l][1][0] for l in range(len(ncache))}

    # sanity (recorded): recomputed native attention output vs the captured o_proj input, first layer, first 64 rows
    l0 = L[0]
    _, o_chk = attend(qn[l0][:64], nK[l0], nV[l0], qpos[:64])
    rec["recompute_err"] = float(((o_chk - on_cap[l0][:64]).norm(dim=-1) / on_cap[l0][:64].norm(dim=-1)).mean())

    # ---- H3 "web" queries: 8B's plain-text continuation of the same context prefix (once per document)
    web = doc_cache.get(("web", ti.doc_id, split))
    if web is None and bench != "quality_short":
        pre = [(k[:, :, :split - 1], v[:, :, :split - 1]) for k, v in ncache]
        wtoks = sample_continuation(m, pre, ids[split - 1], split - 1, ti.id, WEB_TOKENS)
        ctxpre = [(k[:, :, :split], v[:, :, :split]) for k, v in ncache]
        wpos = torch.arange(split, split + len(wtoks), device=dev)  # each cont token's query predicts the next one
        _, wcache, wcap = run_tail(m.B, wtoks, ctxpre, cap=(L, wpos, split))
        web = {"toks": wtoks, "pos": wpos,
               "q": {l: queries(m.B.model.layers[l].self_attn, wcap[l]["h"], wcap[l]["cos"], wcap[l]["sin"]) for l in L},
               "K": {l: wcache[l][0][0] for l in L}, "V": {l: wcache[l][1][0] for l in L}}
        del wcache, wcap, pre, ctxpre
        for k in [k for k in doc_cache if k[0] == "web"]:
            del doc_cache[k]
        doc_cache[("web", ti.doc_id, split)] = web

    # ---- arms on the split path: native_split (numerics floor) + every map
    arm_specs = [("native_split", None)] + [(lab, rc) for lab, rc in labels.items()]
    for lab, rc in arm_specs:
        key = (lab, ti.doc_id, split, tuple(ids[:split][-16:]))
        pref = doc_cache.get(key)
        if pref is None:
            for k in [k for k in doc_cache if k[0] == lab]:
                del doc_cache[k]
            pref = native_prefix(m, ids[:split]) if rc is None else bridged(m, arts[rc], ids[:split])
            doc_cache[key] = pref
        slog, mcache, mcap = run_tail(m.B, ids[split:], pref, cap=(L, qpos, split))
        tm = token_metrics(t_logp, slog[rows], toks)
        del slog
        for k, v in tm.items():
            arr[f"{lab}.{k}"] = v
        # query-independent context K/V error, every layer
        ke, kc, ve, vc = [], [], [], []
        for l in range(len(pref)):
            kn, km = nK[l][:, :split].float(), pref[l][0][0].float()
            vn, vm = nV[l][:, :split].float(), pref[l][1][0].float()
            ke.append(float((km - kn).norm() / kn.norm()))
            kc.append(float(torch.nn.functional.cosine_similarity(km, kn, dim=-1).mean()))
            ve.append(float((vm - vn).norm() / vn.norm()))
            vc.append(float(torch.nn.functional.cosine_similarity(vm, vn, dim=-1).mean()))
        rec[f"{lab}.kv"] = {"k_rel": ke, "k_cos": kc, "v_rel": ve, "v_cos": vc}
        # attention metrics on the sampled layers
        for li, l in enumerate(L):
            attn = m.B.model.layers[l].self_attn
            qm = queries(attn, mcap[l]["h"], mcap[l]["cos"], mcap[l]["sin"])
            mK, mV = mcache[l][0][0], mcache[l][1][0]
            iK = torch.cat([pref[l][0][0], nK[l][:, split:]], dim=1)
            iV = torch.cat([pref[l][1][0], nV[l][:, split:]], dim=1)
            dK = pref[l][0][0] - nK[l][:, :split]
            acc: dict[str, list] = {}
            for s in range(0, t_len, 128):
                e = min(t_len, s + 128)
                pn, on = attend(qn[l][s:e], nK[l], nV[l], qpos[s:e])
                pm, om = attend(qm[s:e], mK, mV, qpos[s:e])
                for k, v in compare_attn(pn, on, pm, om, split).items():
                    acc.setdefault(f"sys_{k}", []).append(v)
                del pm, om
                pi, oi = attend(qn[l][s:e], iK, iV, qpos[s:e])
                for k, v in compare_attn(pn, on, pi, oi, split).items():
                    if k != "mass_n":
                        acc.setdefault(f"iso_{k}", []).append(v)
                for k, v in logit_error(qn[l][s:e], dK, pn, split).items():
                    acc.setdefault(f"iso_{k}", []).append(v)
                del pn, on, pi, oi
            for k, v in acc.items():
                arr.setdefault(f"{lab}.{k}", torch.zeros(len(L), t_len, device=dev))[li] = torch.cat(v)
            if lab == "native_split" and li == 0:  # sanity: recomputed mapped-run output vs its captured o_proj input
                _, o2 = attend(qm[:64], mK, mV, qpos[:64])
                rec["recompute_err_split"] = float(((o2 - mcap[l]["o"][:64]).norm(dim=-1)
                                                    / mcap[l]["o"][:64].norm(dim=-1)).mean())
            # H3 web queries (iso only): native web queries on [mapped ctx ; native web tail] vs native
            if web is not None:
                wK, wV = web["K"][l], web["V"][l]
                wiK = torch.cat([pref[l][0][0], wK[:, split:]], dim=1)
                wiV = torch.cat([pref[l][1][0], wV[:, split:]], dim=1)
                pn, on = attend(web["q"][l], wK, wV, web["pos"])
                pi, oi = attend(web["q"][l], wiK, wiV, web["pos"])
                res = compare_attn(pn, on, pi, oi, split)
                res.update(logit_error(web["q"][l], dK, pn, split))
                for k, v in res.items():
                    arr.setdefault(f"{lab}.web_{k}", torch.zeros(len(L), len(web["toks"]), device=dev))[li] = v
                del pn, on, pi, oi
        for k in ("sys_mass_n", "web_mass_n"):  # native's own context mass: keep once (from native_split's pass)
            if f"{lab}.{k}" in arr:
                v = arr.pop(f"{lab}.{k}")
                if lab == "native_split":
                    arr[f"native.{k}"] = v
        del mcache, mcap
    del ncache, nK, nV

    # ---- 1.7B natively over the whole item; 8B with the context absent
    alog, _, _ = run_full(m.A, ids, cont)
    for k, v in token_metrics(t_logp, alog[rows], toks).items():
        arr[f"A.{k}"] = v
    del alog
    if bench == "quality_short":
        q_ids = ids[split:split + q_len]  # the letters tail alone (context absent)
        qsplit = 0
    else:
        q_ids, qsplit = R.build_ids(m.tok, it, with_context=False, thinking=R.REASON_BENCHES[bench].thinking)
    qfull = list(q_ids) + ids[split + q_len:]
    qlog, _, _ = run_full(m.B, qfull, t_len + 1)
    for k, v in token_metrics(t_logp, qlog[:t_len], toks).items():
        arr[f"Bq.{k}"] = v
    del qlog
    rec["web_tokens"] = len(web["toks"]) if web is not None else 0
    rec["seconds"] = round(time.time() - t0, 1)
    out = {k: (v.detach().float().cpu().numpy() if hasattr(v, "detach") else v) for k, v in arr.items()}
    for k in list(out):
        if out[k].dtype == np.float64:
            out[k] = out[k].astype(np.float32)
    return {"rec": rec, "arr": out}


def tf(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    m = Models(args.device)
    labels = maps_for(args.bench)
    od = OUT / "tf" / args.bench
    if args.bases:  # the stage-1 bases alone (no learned stage): generic (shared by the 3 generic maps) and task
        labels = {"generic_base": f"base:{GENERIC['kvlingo_old'][0]}", "task_base": f"base:{TASK[args.bench]}"}
        od = OUT / "tf_base" / args.bench
    arts = load_maps(args.device, sorted(set(labels.values())))
    items, info = tf_items(m, args.bench, args.n)
    od.mkdir(parents=True, exist_ok=True)
    (od / "info.json").write_text(json.dumps({"info": info, "labels": labels, "layers": SAMPLED_LAYERS}, indent=1))
    doc_cache: dict = {}
    todo = items[:args.smoke] if args.smoke else items
    for j, (ti, letters, it) in enumerate(todo):
        path = od / f"{j:03d}.npz"
        if path.exists() and not args.smoke:
            continue
        res = tf_item(m, arts, labels, ti, letters, it, args.bench, doc_cache)
        if args.check_tracekl:
            from kvt.task_stage2 import TraceKL

            tk = TraceKL(m.A, m.B, [ti])
            for lab, rc in labels.items():
                ref = tk.item_kl(arts[rc], 0)
                mine = float(np.mean(res["arr"][f"{lab}.kl"]))
                res["rec"][f"tracekl.{lab}"] = [ref, mine]
                print(f"  TraceKL check {lab}: TraceKL {ref:.6f} mine {mine:.6f}", flush=True)
            # where a difference comes from: the teacher forward (use_cache True here, False in TraceKL)?
            from kvt.distill import full_forward_kl
            from kvt.task_stage2 import student_rows

            s = student_rows(m.A, m.B, arts[list(labels.values())[-1]], ti, source_rope=m.srope, target_rope=m.trope)
            tk_t = tk.teacher(0).to(s.device)
            cont = len(ti.ids) - ti.split
            my_t = run_full(m.B, list(ti.ids), cont)[0][ti.rows]
            with torch.inference_mode():
                nc_t = m.B(input_ids=torch.tensor([list(ti.ids)], device=s.device), use_cache=False,
                           logits_to_keep=cont).logits[0][ti.rows]
            res["rec"]["teacher_check"] = {k: float(full_forward_kl(a, b_)) for k, (a, b_) in {
                "tk_vs_student": (tk_t, s), "mine_cache_vs_student": (my_t, s), "mine_nocache_vs_student": (nc_t, s),
                "tk_vs_mine_cache": (tk_t, my_t)}.items()}
            print(f"  teacher check (task map): {res['rec']['teacher_check']}", flush=True)
        np.savez_compressed(path, **res["arr"])
        (od / f"{j:03d}.json").write_text(json.dumps(res["rec"]))
        a = res["arr"]
        print(f"[tf] {args.bench} {j} {ti.id[:40]} split {ti.split} t {ti.t_len}: " + " ".join(
            f"{lab} {a[f'{lab}.kl'].mean():.3f}" for lab in ["native_split", *labels, "A", "Bq"]) +
            f" | recompute {res['rec']['recompute_err']:.4f} {res['rec'].get('recompute_err_split', -1):.4f} "
            f"| {res['rec']['seconds']}s, peak {torch.cuda.max_memory_allocated() / 1e9:.0f} GB", flush=True)
        torch.cuda.empty_cache()


# ============================================================================================ on-policy mode
def onpolicy_traj(m: Models, art: Any | None, ids: list[int], split: int, q_len: int, doc_cache: dict, label: str
                  ) -> dict[str, Any]:
    """Teacher-force one trajectory (ids = prompt + trajectory) through native 8B (prefix cache + tail, as the native
    eval arm) and, for a mapped arm, through its mapped cache. Per trajectory token."""
    import numpy as np
    import torch

    dev = m.device
    n = len(ids) - split - q_len
    rows = slice(q_len - 1, q_len - 1 + n)
    toks = torch.tensor(ids[split + q_len:], device=dev)
    out: dict[str, Any] = {}
    for kind in (("native", None),) + ((("mapped", art),) if art is not None else ()):
        key = (kind[0], label, tuple(ids[:split][-16:]), split)
        pref = doc_cache.get(key)
        if pref is None:
            for k in [k for k in doc_cache if k[0] == kind[0]]:
                del doc_cache[k]
            pref = native_prefix(m, ids[:split]) if kind[1] is None else bridged(m, kind[1], ids[:split])
            doc_cache[key] = pref
        lg, _, _ = run_tail(m.B, ids[split:], pref)
        out[kind[0]] = lg[rows]
        del lg
    res: dict[str, list] = {}
    for s in range(0, n, 1024):
        e = min(n, s + 1024)
        tl = torch.log_softmax(out["native"][s:e].float(), dim=-1)
        res.setdefault("nat_logp", []).append(tl.gather(-1, toks[s:e, None])[:, 0])
        res.setdefault("nat_entropy", []).append(-(tl.exp() * tl).sum(-1))
        res.setdefault("nat_top", []).append(tl.argmax(-1))
        if "mapped" in out:
            sl = torch.log_softmax(out["mapped"][s:e].float(), dim=-1)
            res.setdefault("map_logp", []).append(sl.gather(-1, toks[s:e, None])[:, 0])
            res.setdefault("kl", []).append((tl.exp() * (tl - sl)).sum(-1))
            del sl
        del tl
    arr = {k: torch.cat(v).cpu().numpy() for k, v in res.items()}
    fl = copy_flags(ids, split, split + q_len, alt=arr["nat_top"].tolist())
    for k, v in fl.items():
        arr[f"flag_{k}"] = np.asarray(v[:n], dtype=bool)
    return arr


def onpolicy(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from kvt import reason as R
    from kvt.task_stage2 import response_text

    from kvt import reason_benches  # noqa: F401  (registers the benches)

    m = Models(args.device)
    b = R.REASON_BENCHES[args.bench]
    items = R.REASON_BENCHES[args.bench].load()
    by_id = {it.id: it for it in items}
    labels = {"B": None, "A": None, **maps_for(args.bench), **extra_maps(args.bench, list(EXTRA))}
    if args.labels:
        labels = {k: v for k, v in labels.items() if k in args.labels}
    arts = load_maps(args.device, sorted({rc for rc in labels.values() if rc}))
    for lab, rc in labels.items():
        od = OUT / "onpolicy" / args.bench / lab
        od.mkdir(parents=True, exist_ok=True)
        if not (OUT / "results" / args.bench / f"{lab if rc is None else rc}.first.jsonl").exists():
            print(f"[onpolicy] {args.bench} {lab}: no staged result file, skipped", flush=True)
            continue
        rows = eval_rows(args.bench, lab if rc is None else rc, by_id)
        order = [it for it in items if it.id in rows][:args.n] if args.n else [it for it in items if it.id in rows]
        if args.smoke:
            order = order[:args.smoke]
        meta_path = od / "meta.jsonl"
        done = set()
        if meta_path.exists() and not args.smoke:
            done = {json.loads(x)["id"] for x in meta_path.read_text().splitlines()}
        doc_cache: dict = {}
        t0 = time.time()
        for j, it in enumerate(order):
            if it.id in done:
                continue
            row = rows[it.id]
            text = row["text"] if b.thinking else response_text(row["text"])
            traj = m.tok.encode(text, add_special_tokens=False)
            if args.max_tokens:
                traj = traj[:args.max_tokens]
            ids, split = R.build_ids(m.tok, it, thinking=b.thinking)
            q_len = len(ids) - split
            if not traj:
                continue
            arr = onpolicy_traj(m, arts[rc] if rc else None, ids + traj, split, q_len, doc_cache, lab)
            np.savez_compressed(od / f"{hashlib.sha1(it.id.encode()).hexdigest()[:16]}.npz", **arr)
            meta = {"id": it.id, "doc": it.meta.get("doc_id", it.context[:64]), "split": split, "q_len": q_len,
                    "n": len(traj), "outcome": row.get("outcome"), "correct": row.get("correct"),
                    "pass": row.get("pass"), "looped": row.get("looped"), "finished": row.get("finished"),
                    "retried": row.get("retried"), "gen_tokens": row.get("gen_tokens"),
                    "file": hashlib.sha1(it.id.encode()).hexdigest()[:16]}
            if not args.smoke:
                with meta_path.open("a") as f:
                    f.write(json.dumps(meta) + "\n")
            if j % 10 == 0 or args.smoke:
                p = np.exp(arr["nat_logp"])
                print(f"[onpolicy] {args.bench} {lab} {j}/{len(order)} n {len(traj)} onset.01 {onset(p, .01)} "
                      f"kl {arr['kl'].mean() if 'kl' in arr else float('nan'):.3f} outcome {row.get('outcome')} "
                      f"({time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.0f} GB)", flush=True)
        torch.cuda.empty_cache()


# ============================================================================================ re-anchor mode
def reanchor(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    from kvt import arm as arm_mod
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    bench = args.bench
    b = R.REASON_BENCHES[bench]
    items = b.load()
    by_id = {it.id: it for it in items}
    m = Models(args.device)
    labels = {k: v for k, v in maps_for(bench).items() if k in args.labels}
    arts = load_maps(args.device, sorted(set(labels.values())))
    od = OUT / "reanchor" / bench
    od.mkdir(parents=True, exist_ok=True)
    for lab, rc in labels.items():
        meta = [json.loads(x) for x in (OUT / "onpolicy" / bench / lab / "meta.jsonl").read_text().splitlines()]
        sel = []
        for mt in meta:
            if mt["outcome"] == "correct":
                continue
            arr = np.load(OUT / "onpolicy" / bench / lab / f"{mt['file']}.npz")
            o = onset(np.exp(arr["nat_logp"]), args.thr)
            if o >= 0:
                sel.append((mt, o))
        sel = sel[:args.per_map]
        print(f"[reanchor] {bench} {lab}: {len(sel)} failed trajectories with an onset (thr {args.thr})", flush=True)
        path = od / f"{lab}.jsonl"
        have = ({(r["id"], r["cache"], r.get("point", "onset")) for r in map(json.loads, path.read_text().splitlines())}
                if path.exists() else set())
        rows = eval_rows(bench, rc, by_id)
        for cache_kind in ("native", "mapped"):
            prepared = []
            for mt, o in sel:
                it = by_id[mt["id"]]
                traj = m.tok.encode(rows[it.id]["text"], add_special_tokens=False)
                ids, split = R.build_ids(m.tok, it, thinking=b.thinking)
                for point in args.points:
                    k = o if point == "onset" else int(point)
                    if (it.id, cache_kind, point) in have or k + 16 > len(traj):
                        continue
                    prefix = traj[:k]
                    budget = min(8192, R.CONTEXT_CAP - len(ids)) - len(prefix)
                    prepared.append((it, ids, split, prefix, o, budget, point))
            if not prepared:
                continue

            def start(ids: list[int], split: int, prefix: list[int], kind: str = cache_kind) -> tuple[Any, Any]:
                t = torch.tensor([ids[:split]], dtype=torch.long)
                if kind == "native":
                    c = arm_mod.native_prefix_cache(m.B, t)
                else:
                    c = arm_mod.bridged_prefix_cache(m.A, m.B, arts[rc], t, bridge="mapped", source_rope=m.srope,
                                                     target_rope=m.trope)
                res = arm_mod.run_on_prefix(m.B, torch.tensor([ids[split:] + prefix], dtype=torch.long), c)
                return res.logits[0], res.cache

            out_rows = []

            def done(job: Any, g: list[int], fin: bool) -> None:
                it, ids, split, prefix, o, budget, point = job.key
                full = prefix + g
                text = m.tok.decode(full, skip_special_tokens=False)
                pred = b.extract(R.final_part(text)) if fin else None
                r = {"id": it.id, "map": lab, "cache": cache_kind, "point": point, "onset": o,
                     "prefix_tokens": len(prefix), "gen_tokens": len(g), "finished": fin, "pred": pred,
                     "gold": it.answer, "looped": (not fin) and R.is_looping(g)}
                r["outcome"] = R.outcome({**r, "correct": bool(fin and b.check(pred, it))})
                r["correct"] = r["outcome"] == "correct"
                r["orig_outcome"] = rows[it.id]["outcome"]
                out_rows.append(r)
                with path.open("a") as f:
                    f.write(json.dumps(r) + "\n")

            jobs = (R.GenJob(key=p, seed=R.item_seed(0, p[0].id, "reanchor"), length=len(p[1]) + len(p[3]),
                             budget=p[5], start=lambda p=p: start(p[1], p[2], p[3])) for p in prepared)
            mx = max(len(p[1]) + len(p[3]) + p[5] for p in prepared)
            st = R.generate(m.B, jobs, slots=min(args.slots, len(prepared)), cache_len=R.cache_len(mx, 0),
                            stop_ids=m.stop, on_done=done, compiled=False,
                            sampling=None if b.thinking else R.SAMPLING_NOTHINK, label=f"reanchor {lab} {cache_kind}")
            acc = np.mean([r["correct"] for r in out_rows]) if out_rows else float("nan")
            print(f"[reanchor] {lab} {cache_kind}: {len(out_rows)} items, solved {acc:.3f} ({st['wall_s']:.0f}s)",
                  flush=True)
            torch.cuda.empty_cache()


# ============================================================================================ K/V reconstruction
KVRECON_ARMS = ("kvlingo_old", "reason_nat4k", "fineweb1k", "task", "generic_base", "task_base", "mean",
                "shuffled:kvlingo_old", "shuffled:task")


def kv_metrics(M: Any, N: Any) -> dict[str, Any]:
    """Per head (M, N: [H, T, d] float, same tokens): relative error, raw cosine, explained variance R^2 = 1 -
    ||M - N||^2 / ||N - mean_t N||^2 and centred cosine cos(M - mu, N - mu) (mu = native per-head mean over tokens)."""
    import torch

    mu = N.mean(1, keepdim=True)
    err = (M - N).square().sum((1, 2))
    return {"rel": (err / N.square().sum((1, 2))).sqrt(),
            "cos": torch.nn.functional.cosine_similarity(M, N, dim=-1).mean(1),
            "r2": 1 - err / (N - mu).square().sum((1, 2)),
            "ccos": torch.nn.functional.cosine_similarity(M - mu, N - mu, dim=-1).mean(1)}


FINEWEB_HELDOUT_TOKENS = 8192


def kvrecon_items(bench: str, n: int) -> list[Any]:
    """Eval items, or for "fineweb_heldout" the first ``n`` distinct haystack texts of the needle2 set (FineWeb rows
    200k-250k: reserved, never in any map's training data; each carries one planted needle sentence)."""
    if bench != "fineweb_heldout":
        return bench_items(bench, n)
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    rows = json.loads((root / "kvt-raw" / "needle" / "v2" / "needle.json").read_text())["rows"]
    out, seen = [], set()
    for r in rows:
        if r.get("length") == FINEWEB_HELDOUT_TOKENS and r["context"][:200] not in seen:
            seen.add(r["context"][:200])
            out.append(r["context"])
        if len(out) == n:
            break
    return out


def kvrecon(args: argparse.Namespace) -> None:
    """Context K/V reconstruction vs 8B native with floors (mean predictor, token-shuffled mapped K/V) and centred
    metrics, per layer and KV head. Keys compared RoPE-free (8B's RoPE stripped from both). The first context token
    (<|im_start|>, an attention-sink outlier) is excluded."""
    import numpy as np
    import torch

    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    m = Models(args.device)
    gen = {k: v[0] for k, v in GENERIC.items()}
    for bench in args.benches:
        b = R.REASON_BENCHES.get(bench)
        if bench == "fineweb_heldout":  # no task map: generic maps, their shared base and the floors
            rcs = {**gen, "generic_base": f"base:{gen['kvlingo_old']}"}
            arms = [a for a in KVRECON_ARMS if a not in ("task", "task_base", "shuffled:task")]
        else:
            rcs = {**gen, "task": TASK[bench], "generic_base": f"base:{gen['kvlingo_old']}",
                   "task_base": f"base:{TASK[bench]}"}
            arms = list(KVRECON_ARMS)
        if args.extra:  # 1015 controls into kvrecon_<names>/
            rcs = extra_maps(bench, args.extra)
            arms = list(rcs) + [f"shuffled:{x}" for x in rcs]
        arts = load_maps(args.device, sorted(set(rcs.values())))
        od = OUT / ("kvrecon" + (f"_{'_'.join(args.extra)}" if args.extra else "")) / bench
        od.mkdir(parents=True, exist_ok=True)
        (od / "info.json").write_text(json.dumps({"arms": arms, "rcs": rcs}))
        for j, it in enumerate(kvrecon_items(bench, args.n)):
            path = od / f"{j:03d}.npz"
            if path.exists():
                continue
            if isinstance(it, str):  # held-out FineWeb text: raw tokens (the generic maps' training format)
                ctx = m.tok.encode(it, add_special_tokens=False)[:FINEWEB_HELDOUT_TOKENS]
                split = len(ctx)
            else:
                ids, split = R.build_ids(m.tok, it, thinking=b.thinking)
                ctx = ids[:split]
            pos = torch.arange(split, device=m.device)
            content = lambda c: [(m.trope.strip_keys(k.to(m.device), pos)[0, :, 1:].float(),  # noqa: E731
                                  v.to(m.device)[0, :, 1:].float()) for k, v in c]
            nat = content(native_prefix(m, ctx))
            mapped = {lab: content(bridged(m, arts[rc], ctx)) for lab, rc in rcs.items()}
            g = torch.Generator().manual_seed(j)
            perm = torch.randperm(split - 1, generator=g).to(m.device)
            out: dict[str, Any] = {}
            for arm in arms:
                per = {f"{kind}_{met}": [] for kind in ("k", "v") for met in ("rel", "cos", "r2", "ccos")}
                for l in range(len(nat)):
                    for kind, idx in (("k", 0), ("v", 1)):
                        N = nat[l][idx]
                        if arm == "mean":
                            M = N.mean(1, keepdim=True).expand_as(N)
                        elif arm.startswith("shuffled:"):
                            M = mapped[arm.split(":")[1]][l][idx][:, perm]
                        else:
                            M = mapped[arm][l][idx]
                        for met, v in kv_metrics(M, N).items():
                            per[f"{kind}_{met}"].append(v)
                for k, v in per.items():
                    out[f"{arm}.{k}"] = torch.stack(v).cpu().numpy()  # [layers, heads]
            np.savez_compressed(path, **out)
            print(f"[kvrecon] {bench} {j} T={split}: " + " ".join(
                f"{a} K r2 {out[f'{a}.k_r2'].mean():.3f} V r2 {out[f'{a}.v_r2'].mean():.3f}" for a in arms[:6]),
                flush=True)
            del nat, mapped
            torch.cuda.empty_cache()


# ============================================================================================ K/V swap generation
SWAP_CONDITIONS = {"KnVn": ("native", "native"), "KgVg": ("gen", "gen"), "KgVn": ("gen", "native"),
                   "KnVg": ("native", "gen"), "KtVg": ("task", "gen"), "KgVt": ("gen", "task")}
FIRST_PASS = {"zebralogic": (4096, 8192), "deveval": (1024, 4096)}  # (first max_new, retry max_new) of the evals


def swap(args: argparse.Namespace) -> None:
    """Generate with HYBRID context caches -- keys from one source, values from another (native 8B / the generic map /
    the task map) -- under the eval protocol: first pass at the eval's max_new (item stream salt ""), out-of-budget
    items retried at the larger budget (salt "retry_of_max_new=<first>"), the eval's sampling. KnVn = 8B native and
    KgVg = the generic map reproduce the eval arms (same seeds; up to bf16 numerics)."""
    import torch

    from kvt import arm as arm_mod
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    bench = args.bench
    b = R.REASON_BENCHES[bench]
    items = b.load()[:args.n]
    m = Models(args.device)
    rcs = {"gen": maps_for(bench)[args.generic], "task": TASK[bench]}
    arts = load_maps(args.device, sorted(set(rcs.values())))
    first, mx = FIRST_PASS[bench]
    od = OUT / "swap" / bench
    od.mkdir(parents=True, exist_ok=True)
    (od / "info.json").write_text(json.dumps({"generic": args.generic, "rcs": rcs, "n": args.n,
                                              "first_max_new": first, "max_new": mx}))
    pre: dict[str, Any] = {}

    def prefix(ids: list[int], split: int, ksrc: str, vsrc: str) -> list:
        if pre.get("ids") != ids[:split]:
            pre.clear()
            t = torch.tensor([ids[:split]], dtype=torch.long)
            pre["ids"] = ids[:split]
            pre["native"] = arm_mod.native_prefix_cache(m.B, t)
            for src, rc in rcs.items():
                pre[src] = arm_mod.bridged_prefix_cache(m.A, m.B, arts[rc], t, bridge="mapped", source_rope=m.srope,
                                                        target_rope=m.trope)
        return [(pre[ksrc][l][0], pre[vsrc][l][1]) for l in range(len(pre["native"]))]

    for cond in args.conditions:
        ksrc, vsrc = SWAP_CONDITIONS[cond]
        for phase, salt in (("first", ""), ("retry", f"retry_of_max_new={first}")):
            path = od / f"{cond}.{phase}.jsonl"
            have = R.read_results(path) if path.exists() else {}
            if phase == "first":
                todo = [it for it in items if it.id not in have]
            else:
                fr = R.read_results(od / f"{cond}.first.jsonl", b, {it.id: it for it in items})
                todo = [it for it in items if fr.get(it.id, {}).get("outcome") == "out_of_budget"
                        and it.id not in have]
            if not todo:
                continue
            prepared = [(it, *R.build_ids(m.tok, it, thinking=b.thinking)) for it in todo]
            budget = (lambda ids: first) if phase == "first" else (lambda ids: min(mx, R.CONTEXT_CAP - len(ids)))

            def start(ids: list[int], split: int) -> tuple[Any, Any]:
                res = arm_mod.run_on_prefix(m.B, torch.tensor([ids[split:]], dtype=torch.long),
                                            tuple(prefix(ids, split, ksrc, vsrc)))
                return res.logits[0], res.cache

            def done(job: Any, g: list[int], fin: bool, path: Path = path) -> None:
                it, ids, split = job.key
                text = m.tok.decode(g, skip_special_tokens=False)
                row = {"id": it.id, "cond": cond, "phase": phase, "finished": fin, "looped": (not fin) and R.is_looping(g),
                       "gen_tokens": len(g), "pred": None, "correct": False, "text": text}
                with path.open("a") as f:
                    f.write(json.dumps(row) + "\n")

            jobs = (R.GenJob(key=p, seed=R.item_seed(0, p[0].id, salt), length=len(p[1]), budget=budget(p[1]),
                             start=lambda p=p: start(p[1], p[2])) for p in prepared)
            clen = R.cache_len(max(len(p[1]) for p in prepared), max(budget(p[1]) for p in prepared))
            st = R.generate(m.B, jobs, slots=min(args.slots, len(prepared)), cache_len=clen, stop_ids=m.stop,
                            on_done=done, compiled=False, sampling=None if b.thinking else R.SAMPLING_NOTHINK,
                            label=f"swap {bench} {cond} {phase}")
            print(f"[swap] {bench} {cond} {phase}: {len(prepared)} items ({st['wall_s']:.0f}s)", flush=True)
            pre.clear()
            torch.cuda.empty_cache()
        fr = R.read_results(od / f"{cond}.first.jsonl", b, {it.id: it for it in items})
        rt = od / f"{cond}.retry.jsonl"
        merged = R.merge_retry(fr, R.read_results(rt, b, {it.id: it for it in items})) if rt.exists() else fr
        acc = sum(r["correct"] for r in merged.values()) / max(1, len(merged))
        print(f"[swap] {bench} {cond}: n {len(merged)} correct {acc:.3f} outcomes "
              f"{ {o: sum(r['outcome'] == o for r in merged.values()) for o in R.OUTCOMES} }", flush=True)


# ============================================================================================ P1: teacher-forced controls
TF2_HYB = {"KgVn": ("gen", "native"), "KnVg": ("native", "gen"), "KtVg": ("task", "gen"), "KgVt": ("gen", "task")}
TF2_PERT = ("Kres", "Vres", "Kiso", "Viso", "Kiso@V", "Viso@K", "KViso")


def sampler_hazard(t_logp: Any, s_logits: Any, sampling: dict) -> tuple[Any, Any]:
    """Per row: probability that the arm's eval SAMPLER (temperature / top-k / top-p, as kvt.reason._pick) emits a
    token native 8B gives p < .01 (h_tf), and the arm's T=1 probability mass on such tokens (tail1)."""
    import torch

    low = t_logp.exp() < 0.01
    top = torch.topk(s_logits.float() / sampling["temperature"], sampling["top_k"], dim=-1)
    probs = torch.softmax(top.values, dim=-1)
    probs = probs * (torch.cumsum(probs, dim=-1) - probs < sampling["top_p"])
    probs = probs / probs.sum(-1, keepdim=True)
    h = (probs * low.gather(-1, top.indices).float()).sum(-1)
    tail1 = (torch.softmax(s_logits.float(), dim=-1) * low.float()).sum(-1)
    return h, tail1


def ctx_out(p: Any, V: Any, split: int) -> Any:
    """Context-renormalised attention output sum_ctx p v / sum_ctx p, per head, flattened [n, Hq*d]."""
    import torch

    n, hq, _ = p.shape
    hk = V.shape[0]
    pc = p[..., :split]
    pc = pc / pc.sum(-1, keepdim=True).clamp_min(1e-30)
    return torch.einsum("nkgt,ktd->nkgd", pc.reshape(n, hk, hq // hk, split), V[:, :split].float()).reshape(n, -1)


def iso_block(qn: Any, nK: Any, nV: Any, aK: Any, aV: Any, qpos: Any, split: int) -> dict[str, Any]:
    """Native queries on [arm context K/V ; native tail K/V] vs native: full and context-renormalised output error, JS,
    attention-logit error, context mass (chunked over queries)."""
    import torch

    iK = torch.cat([aK, nK[:, split:]], dim=1)
    iV = torch.cat([aV, nV[:, split:]], dim=1)
    dK = aK - nK[:, :split]
    acc: dict[str, list] = {}
    for s in range(0, len(qpos), 128):
        e = min(len(qpos), s + 128)
        pn, on = attend(qn[s:e], nK, nV, qpos[s:e])
        pi, oi = attend(qn[s:e], iK, iV, qpos[s:e])
        r = compare_attn(pn, on, pi, oi, split)
        cn, ci = ctx_out(pn, nV, split), ctx_out(pi, iV, split)
        r["ctx_err"] = (ci - cn).norm(dim=-1) / cn.norm(dim=-1).clamp_min(1e-30)
        r.update(logit_error(qn[s:e], dK, pn, split))
        for k, v in r.items():
            acc.setdefault(k, []).append(v)
        del pn, on, pi, oi
    return {k: torch.cat(v) for k, v in acc.items()}


def perturbed(m: Models, nat: list, gen: list, split: int, kind: str, seed: int) -> list:
    """Native context cache with a matched-magnitude perturbation (per layer and KV head; position 0 = the attention
    sink keeps the generic map's own residual). Keys are perturbed RoPE-free (8B RoPE stripped, perturbed, re-applied).
    Kres / Vres: the generic map's residual (mapped - native) token-shuffled within the context (its covariance, no
    alignment). Kiso / Viso: isotropic Gaussian noise with the residual's Frobenius norm. Kiso@V: key noise at the VALUES'
    relative error (||dV|| / ||V||) x ||K||; Viso@K: value noise at the keys' relative error. KViso: Kiso + Viso."""
    import torch

    pos = torch.arange(split, device=m.device)
    g = torch.Generator(device=m.device).manual_seed(seed)
    perm = torch.randperm(split - 1, generator=g, device=m.device) + 1
    out = []
    for (nk, nv), (gk, gv) in zip(nat, gen):
        ck, cg = m.trope.strip_keys(nk, pos).float(), m.trope.strip_keys(gk, pos).float()
        V, GV = nv.float(), gv.float()
        rk, rv = cg - ck, GV - V

        def iso(x: Any, norm: Any) -> Any:  # per head: noise over tokens 1.. scaled to `norm` [H]
            z = torch.randn(x[:, :, 1:].shape, generator=g, device=x.device)
            z = z * (norm / z.square().sum((2, 3)).sqrt().clamp_min(1e-30))[..., None, None]
            return torch.cat([x[:, :, :1], z], dim=2)

        nrk, nrv = rk[:, :, 1:].square().sum((2, 3)).sqrt(), rv[:, :, 1:].square().sum((2, 3)).sqrt()
        relk = nrk / ck[:, :, 1:].square().sum((2, 3)).sqrt()
        relv = nrv / V[:, :, 1:].square().sum((2, 3)).sqrt()
        dk = torch.zeros_like(ck)
        dv = torch.zeros_like(V)
        if kind == "Kres":
            dk = torch.cat([rk[:, :, :1], rk[:, :, perm]], dim=2)
        elif kind == "Vres":
            dv = torch.cat([rv[:, :, :1], rv[:, :, perm]], dim=2)
        elif kind in ("Kiso", "KViso"):
            dk = iso(rk, nrk)
        if kind in ("Viso", "KViso"):
            dv = iso(rv, nrv)
        if kind == "Kiso@V":
            dk = iso(rk, relv * ck[:, :, 1:].square().sum((2, 3)).sqrt())
        if kind == "Viso@K":
            dv = iso(rv, relk * V[:, :, 1:].square().sum((2, 3)).sqrt())
        out.append((m.trope.apply_keys(ck + dk, pos).to(nk.dtype), (V + dv).to(nv.dtype)))
    return out


def tf2_item(m: Models, arts: dict[str, Any], ti: Any, bench: str, j: int, controls: bool,
             rcs: dict[str, str] | None = None) -> dict[str, Any]:
    """P1 teacher-forced pass: per arm token KL / top-1 / sampler hazard / T=1 tail mass on 8B's own response, and iso
    attention metrics (incl. the context-renormalised output error) under response AND web queries. Arms: native_split,
    the 4 maps, 1.7B (logits only); with ``controls``: the hybrid K/V caches and the matched-magnitude perturbations of
    the native cache (generic = reasoning-chat map)."""
    import numpy as np
    import torch

    from kvt import reason as R

    t0 = time.time()
    dev = m.device
    ids = list(ti.ids)
    split, q_len, t_len = ti.split, ti.q_len, ti.t_len
    cont = len(ids) - split
    rows = slice(q_len - 1, q_len - 1 + t_len)
    qpos = torch.arange(split + q_len - 1, split + q_len - 1 + t_len, device=dev)
    L = SAMPLED_LAYERS
    sampling = R.SAMPLING if R.REASON_BENCHES[bench].thinking else R.SAMPLING_NOTHINK
    _, ncache, ncap = run_full(m.B, ids, cont, cap=(L, qpos, 0))
    logits = m.B(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=cont).logits[0]
    t_logp = torch.log_softmax(logits[rows].float(), dim=-1)
    del logits
    toks = torch.tensor(ids[split + q_len:split + q_len + t_len], device=dev)
    arr: dict[str, Any] = {}
    h, tail = sampler_hazard(t_logp, t_logp, sampling)
    arr["native.h_tf"], arr["native.tail1"] = h, tail
    qn = {l: queries(m.B.model.layers[l].self_attn, ncap[l]["h"], ncap[l]["cos"], ncap[l]["sin"]) for l in L}
    del ncap
    nat_ctx = [(k[:, :, :split], v[:, :, :split]) for k, v in ncache]
    # web queries (same context prefix; 8B's own plain-text continuation; same seed stream as the tf pass)
    pre = [(k[:, :, :split - 1], v[:, :, :split - 1]) for k, v in ncache]
    wtoks = sample_continuation(m, pre, ids[split - 1], split - 1, ti.id, WEB_TOKENS)
    wpos = torch.arange(split, split + len(wtoks), device=dev)
    _, wcache, wcap = run_tail(m.B, wtoks, nat_ctx, cap=(L, wpos, split))
    wq = {l: queries(m.B.model.layers[l].self_attn, wcap[l]["h"], wcap[l]["cos"], wcap[l]["sin"]) for l in L}
    del pre, wcap
    prefixes: dict[str, list] = {"native_split": native_prefix(m, ids[:split])}
    gen_lab = "reason_nat4k"
    rcs = rcs if rcs is not None else maps_for(bench)
    for lab, rc in rcs.items():
        prefixes[lab] = bridged(m, arts[rc], ids[:split])
    if controls:
        src = {"native": nat_ctx, "gen": prefixes[gen_lab], "task": prefixes["task"]}
        for name, (ks, vs) in TF2_HYB.items():
            prefixes[name] = [(src[ks][l][0], src[vs][l][1]) for l in range(len(nat_ctx))]
        for kind in TF2_PERT:
            prefixes[kind] = perturbed(m, nat_ctx, prefixes[gen_lab], split, kind, seed=j)
    for lab, pref in prefixes.items():
        slog, _, _ = run_tail(m.B, ids[split:], pref)
        sl = slog[rows]
        del slog
        for k, v in token_metrics(t_logp, sl, toks).items():
            arr[f"{lab}.{k}"] = v
        h, tail = sampler_hazard(t_logp, sl, sampling)
        arr[f"{lab}.h_tf"], arr[f"{lab}.tail1"] = h, tail
        del sl
        if lab == "native_split":
            continue
        for li, l in enumerate(L):
            nK, nV = ncache[l][0][0], ncache[l][1][0]
            aK, aV = pref[l][0][0], pref[l][1][0]
            for qname, q, qp, kk, vv in (("resp", qn[l], qpos, nK, nV),
                                         ("web", wq[l], wpos, wcache[l][0][0], wcache[l][1][0])):
                r = iso_block(q, kk, vv, aK, aV, qp, split)
                for k, v in r.items():
                    arr.setdefault(f"{lab}.{qname}_{k}", torch.zeros(len(L), len(qp), device=dev))[li] = v
    alog, _, _ = run_full(m.A, ids, cont)
    for k, v in token_metrics(t_logp, alog[rows], toks).items():
        arr[f"A.{k}"] = v
    h, tail = sampler_hazard(t_logp, alog[rows], sampling)
    arr["A.h_tf"], arr["A.tail1"] = h, tail
    del alog
    out = {k: v.detach().float().cpu().numpy() for k, v in arr.items()}
    out = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in out.items()}
    rec = {"id": ti.id, "split": split, "q_len": q_len, "t_len": t_len, "web_tokens": len(wtoks),
           "controls": controls, "seconds": round(time.time() - t0, 1)}
    return {"rec": rec, "arr": out}


def tf2(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    m = Models(args.device)
    rcs = maps_for(args.bench)
    od = OUT / "tf2" / args.bench
    if args.extra:  # 1015 controls only (null / oracle), into tf2_<names>/
        rcs = extra_maps(args.bench, args.extra)
        od = OUT / f"tf2_{'_'.join(args.extra)}" / args.bench
    arts = load_maps(args.device, sorted(set(rcs.values())))
    items, info = tf_items(m, args.bench, args.n)
    od.mkdir(parents=True, exist_ok=True)
    (od / "info.json").write_text(json.dumps({"info": info, "rcs": rcs, "layers": SAMPLED_LAYERS,
                                              "controls": args.controls, "generic_for_controls": "reason_nat4k"}))
    todo = items[:args.smoke] if args.smoke else items
    for j, (ti, _letters, _it) in enumerate(todo):
        path = od / f"{j:03d}.npz"
        if path.exists() and not args.smoke:
            continue
        res = tf2_item(m, arts, ti, args.bench, j, args.controls, rcs=rcs)
        np.savez_compressed(path, **res["arr"])
        (od / f"{j:03d}.json").write_text(json.dumps(res["rec"]))
        a = res["arr"]
        labs = ["native_split", *rcs] + (list(TF2_HYB) + list(TF2_PERT) if args.controls else []) + ["A"]
        print(f"[tf2] {args.bench} {j} t {ti.t_len}: " + " ".join(f"{x} {a[f'{x}.kl'].mean():.3f}/h{a[f'{x}.h_tf'].mean():.4f}"
                                                                for x in labs) +
              f" | {res['rec']['seconds']}s peak {torch.cuda.max_memory_allocated() / 1e9:.0f} GB", flush=True)
        torch.cuda.empty_cache()


# ============================================================================================ round-2 readout
def arm_rows(bench: str, arm_file: str, items_by_id: dict[str, Any]) -> dict[str, dict]:
    """Merged (first pass + budget retry) eval rows of a kvt.reason arm whose result files match ``arm_file`` (a glob
    under the round-2 local reason store or OUT/results)."""
    import glob

    from kvt import reason as R

    b = R.REASON_BENCHES[bench]
    files = sorted(glob.glob(arm_file))
    first = [f for f in files if "retry_of_max_new" not in _header(Path(f)).get("settings", {})
             and not f.endswith(".scores.jsonl")]
    retry = [f for f in files if "retry_of_max_new" in _header(Path(f)).get("settings", {})]
    if len(first) != 1 or len(retry) > 1:
        raise ValueError(f"{arm_file}: expected 1 first-pass (+<=1 retry) file, got {files}")
    fr = R.read_results(Path(first[0]), b, items_by_id)
    rows = R.merge_retry(fr, R.read_results(Path(retry[0]), b, items_by_id)) if retry else fr
    # DevEval pass@1 joined from the score files (by id + text sha256), as eval_rows does for staged arms
    for f in first + retry:
        sc = Path(f[:-len(".jsonl")] + ".scores.jsonl")
        if sc.exists():
            for line in sc.read_text().splitlines():
                r = json.loads(line)
                row = rows.get(r.get("id"))
                if row is not None and "pass" in r and \
                        r.get("text_sha256") == hashlib.sha256(row["text"].encode()).hexdigest():
                    row["pass"] = bool(r["pass"])
    return rows


def readout(args: argparse.Namespace) -> None:
    """Mechanism readout on N eval items for several maps: teacher-forced KL on 8B's own response (first --tokens
    tokens) and KL / native log p along each map's OWN eval trajectory (same cap), + 8B question-only KL (for F)."""
    import numpy as np
    import torch

    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401
    from kvt.mapper import load_mapper_artifact

    bench = args.bench
    b = R.REASON_BENCHES[bench]
    items = b.load()[:args.n]
    by_id = {it.id: it for it in items}
    m = Models(args.device)
    arms = {}
    for spec in args.arms:
        name, mapper, rows_glob = spec.split("=", 2)
        arms[name] = (load_mapper_artifact(mapper, device=args.device), arm_rows(bench, rows_glob, by_id))
    nat_rows = eval_rows(bench, "B", by_id)
    od = OUT / "readout" / bench / "-".join(arms)
    od.mkdir(parents=True, exist_ok=True)
    T = args.tokens
    for j, it in enumerate(items):
        path = od / f"{j:03d}.npz"
        if path.exists():
            continue
        ids, split = R.build_ids(m.tok, it, thinking=b.thinking)
        q_len = len(ids) - split
        resp = m.tok.encode(nat_rows[it.id]["text"], add_special_tokens=False)[:T]
        full = ids + resp
        cont = len(full) - split
        rows = slice(q_len - 1, q_len - 1 + len(resp))
        toks = torch.tensor(resp, device=m.device)
        with torch.inference_mode():
            t_logp = torch.log_softmax(m.B(input_ids=torch.tensor([full], device=m.device), use_cache=False,
                                           logits_to_keep=cont).logits[0][rows].float(), dim=-1)
        out: dict[str, Any] = {}
        q_ids, _ = R.build_ids(m.tok, it, with_context=False, thinking=b.thinking)
        qlog, _, _ = run_full(m.B, list(q_ids) + resp, len(resp) + 1)
        out["Bq.tf_kl"] = token_metrics(t_logp, qlog[:len(resp)], toks)["kl"]
        del qlog
        npref = native_prefix(m, ids[:split])
        for name, (art, rws) in arms.items():
            pref = bridged(m, art, ids[:split])
            slog, _, _ = run_tail(m.B, ids[split:] + resp, pref)
            out[f"{name}.tf_kl"] = token_metrics(t_logp, slog[rows], toks)["kl"]
            del slog
            if it.id in rws:
                own = m.tok.encode(rws[it.id]["text"], add_special_tokens=False)[:T]
                if own:
                    orows = slice(q_len - 1, q_len - 1 + len(own))
                    otoks = torch.tensor(own, device=m.device)
                    nlog, _, _ = run_tail(m.B, ids[split:] + own, npref)
                    tl = torch.log_softmax(nlog[orows].float(), dim=-1)
                    del nlog
                    mlog, _, _ = run_tail(m.B, ids[split:] + own, pref)
                    r = token_metrics(tl, mlog[orows], otoks)
                    out[f"{name}.own_kl"] = r["kl"]
                    out[f"{name}.own_natp"] = tl.gather(-1, otoks[:, None])[:, 0].exp()
                    del mlog, tl
            del pref
        np.savez_compressed(path, **{k: v.float().cpu().numpy() for k, v in out.items()})
        if j % 10 == 0:
            print(f"[readout] {bench} {j}: " + " ".join(f"{k} {float(v.mean()):.3f}" for k, v in out.items()
                                                       if k.endswith("_kl")), flush=True)
        torch.cuda.empty_cache()


# ============================================================================================ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("stage")
    p.add_argument("--extra", nargs="*", default=None, choices=sorted(EXTRA))
    p = sub.add_parser("tf")
    p.add_argument("--bench", required=True, choices=TF_BENCHES)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--check-tracekl", action="store_true")
    p.add_argument("--bases", action="store_true", help="arms = the stage-1 bases (generic, task) -> OUT/tf_base")
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("onpolicy")
    p.add_argument("--bench", required=True, choices=ONPOLICY_BENCHES)
    p.add_argument("--n", type=int, default=0, help="first N eval items (0 = every item with a row)")
    p.add_argument("--labels", nargs="*", default=None)
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("reanchor")
    p.add_argument("--bench", default="zebralogic")
    p.add_argument("--labels", nargs="*", default=["kvlingo_old", "reason_nat4k", "fineweb1k"])
    p.add_argument("--per-map", type=int, default=40)
    p.add_argument("--thr", type=float, default=0.01)
    p.add_argument("--points", nargs="*", default=["onset", "1024", "4096"],
                   help="where to hand over: 'onset' and/or absolute trajectory positions")
    p.add_argument("--slots", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("tf2")
    p.add_argument("--bench", required=True, choices=ONPOLICY_BENCHES)
    p.add_argument("--extra", nargs="*", default=None, choices=sorted(EXTRA))
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--controls", action="store_true", help="hybrid K/V caches + matched-magnitude perturbations")
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("kvrecon")
    p.add_argument("--benches", nargs="+", default=["zebralogic", "deveval", "qmsum", "quality_d50q10_think"])
    p.add_argument("--extra", nargs="*", default=None, choices=sorted(EXTRA))
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("swap")
    p.add_argument("--bench", default="zebralogic", choices=sorted(FIRST_PASS))
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--generic", default="reason_nat4k", choices=sorted(GENERIC))
    p.add_argument("--conditions", nargs="+", default=list(SWAP_CONDITIONS))
    p.add_argument("--slots", type=int, default=40)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("readout")
    p.add_argument("--bench", default="zebralogic")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--arms", nargs="+", required=True, help="name=mapper_file=result_glob")
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("summarize")
    p.add_argument("--plots", default="plots")
    args = ap.parse_args(argv)
    if args.mode == "stage":
        stage(args)
    elif args.mode == "tf":
        tf(args)
    elif args.mode == "onpolicy":
        onpolicy(args)
    elif args.mode == "reanchor":
        reanchor(args)
    elif args.mode == "readout":
        readout(args)
    elif args.mode == "tf2":
        tf2(args)
    elif args.mode == "kvrecon":
        kvrecon(args)
    elif args.mode == "swap":
        swap(args)
    else:
        from why_long_summary import summarize  # tools/why_long_summary.py

        summarize(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
