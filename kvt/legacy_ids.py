"""LEGACY sweep config-id grammar (the 10-06/10-08 campaign's `tools/sweep1006.py` ids).

Kept verbatim so every historical id resolves to EXACTLY the calibration preset + `kvt learn` flags it was run
with (store keys depend on them). New code should build typed configs instead (`kvt/runconfig.py`); this module
is the bridge: ``kvt.runconfig.from_legacy_id(cfg)`` calls ``parse`` and then resolves the result into explicit
fields. Grammar (all tokens optional unless shown):

  ridge | rwridge | ridge<L>k[_s<S>] | <id>@<preset>      closed-form ridge (rw = retrieval-weighted)
  hf[<L>k]_d<N>[_t<T>][_h<H>][_cs<C>k][_e<E>][_v<V>][_nocal]
      HeteroFold: Recolor base on fineweb-<L>k (default 1k); attention calibration on N docs (+H held-out),
      tail T, calibration context C k tokens, E epochs; _nocal = Recolor only; _v<V> = store-key version tag
  hf4k_d50                                               HeteroFold on fineweb-4k, 50 calibration docs
  kv_r<R>_d<D>[_B<B>k][_L<L>k][_D<D>k][_c<C>][_s<S>][_ctr][_nod][_v<V>][_k|_ao|_am|_hs|_e<w>...]
      KVLingo: relative-depth ridge base (fineweb-<B>k), rank-R adapter distilled on D docs at L k tokens
      (drawn from docs reaching D k tokens), continuation C (default 128), S steps (default 400), _ctr centered
      ridge, _nod base only, loss-weight tokens (p = decimal point)
  <inner>@<preset>  -> the same method/learned-stage knobs on another BASE preset (calib = preset + "-" + tag)

HIDDEN DEFAULTS of this grammar (made explicit by kvt/runconfig.py): KVLingo steps 400, continuation 128,
rank/docs (16, 200) for the bare "fineweb-1k" store slot; HeteroFold n == 50 with no other token -> the base
preset itself (no tag); hf at 1k with only _d<N> -> historical preset "fineweb-1k-docs<N>".
"""

from __future__ import annotations

import re


def parse(cfg: str) -> dict:
    # generic "<cfg>@<preset>": the same method/learned-stage knobs on another BASE preset.
    if "@" in cfg:
        inner, preset = cfg.split("@", 1)
        c = dict(parse(inner))
        c["calib"] = preset if c["method"] in ("ridge", "rwridge") else f"{preset}-{inner.replace('_', '-')}"
        c["preset"] = preset
        return c
    if cfg == "ridge":
        return dict(method="ridge", calib="fineweb-1k", learn=[], family="ridge", docs=50)
    if cfg == "rwridge":
        return dict(method="rwridge", calib="fineweb-16k-s16", learn=[], family="ridge", docs=50, L=16)
    # closed-form ridge on fineweb-<L>k docs [stride S]; rwridge = retrieval-weighted ridge (kvt/rwridge.py)
    m = re.fullmatch(r"(rw)?ridge(\d+)k(?:_s(\d+))?", cfg)
    if m:
        calib = f"fineweb-{m[2]}k" + (f"-s{m[3]}" if m[3] else "")
        return dict(method="rwridge" if m[1] else "ridge", calib=calib, learn=[], family="ridge", docs=50, L=int(m[2]))
    if cfg == "hf4k_d50":
        return dict(method="heterofold", calib="fineweb-4k", learn=[], family="hf4k", docs=50, L=4)
    # HeteroFold: hf_d<N> (1k calibration) or hf<L>k_d<N>, optional _t<T> attention-calibration tail
    # optional _nocal: Recolor base only (--no-calibrate) -- isolates the learned attention calibration
    # optional _e<E>: calibration passes over the docs (default 4) -> steps = E x N docs
    # optional _v<N>: store-key version tag (forces a fresh fit under the current doc-selection code)
    m = re.fullmatch(r"hf(?:(\d+)k)?_d(\d+)(?:_t(\d+))?(?:_h(\d+))?(?:_cs(\d+)k)?(?:_e(\d+))?(?:_v(\d+))?(_nocal)?", cfg)
    if m:
        L, n, t = int(m[1] or 1), int(m[2]), int(m[3]) if m[3] else None
        h, cs = (int(m[4]) if m[4] else None), (int(m[5]) if m[5] else None)
        ep = int(m[6]) if m[6] else None
        hver = m[7]
        m = [*m.groups()[:5], m[8]]
        m = [None, *m]
        base = "fineweb-1k" if L == 1 else f"fineweb-{L}k"
        nocal = bool(m[6])
        plain = t is None and h is None and cs is None and ep is None and not nocal and not hver
        if n == 50 and plain:
            calib = base
        elif L == 1 and plain:
            calib = f"fineweb-1k-docs{n}"  # (historical name; same as the generic tag scheme)
        else:
            calib = f"{base}-hf-d{n}" + (f"-t{t}" if t else "") + (f"-h{h}" if h else "") + (f"-cs{cs}k" if cs else "") \
                + (f"-e{ep}" if ep else "") + (f"-v{hver}" if hver else "") + ("-nocal" if nocal else "")
        learn = ([] if n == 50 else ["--attn-cal-train", str(n)]) + (["--attn-tail", str(t)] if t else []) \
            + (["--attn-cal-heldout", str(h)] if h else []) + (["--attn-cal-seq-len", str(cs * 1024)] if cs else []) \
            + (["--attn-cal-epochs", str(ep)] if ep else []) \
            + (["--no-calibrate"] if nocal else [])
        return dict(method="heterofold", calib=calib, learn=learn, family="hf" if L == 1 else "hf4k",
                    docs=n, L=L, tail=t or 64)
    # KVLingo: kv_r<R>_d<D>, optional _L<L>k (distill doc length), _c<C> (continuation), _s<S> (steps)
    # optional _B<L>k: relative-depth ridge BASE fit on fineweb-<L>k (default 1k) -- covers more positions
    # optional _nod: base only (no Stage-2 distillation, --no-calibrate) -- isolates what distillation adds
    # optional _ctr: centered ridge base (--center-ridge; the paper's map is uncentered/no-bias)
    # optional _D<k>k: pick distill docs among those reaching <k>k tokens, then truncate (same docs across _L)
    # optional _v<N>: store-key version tag (forces a fresh fit under the current doc-selection code)
    # optional loss tokens (new methods; weights use p for a decimal point, e.g. ao0p5):
    #   _k<w> final-logit KL weight (default 1), _ao<w> per-layer attention-output MSE, _am<w> per-layer
    #   attention-map KL, _hs<w> per-layer hidden-state MSE, _e<N> per-layer terms on every N-th layer
    lossm = re.search(r"((?:_(?:k|ao|am|hs|e)\d+(?:p\d+)?)+)$", cfg)
    loss_toks = re.findall(r"_(k|ao|am|hs|e)(\d+(?:p\d+)?)", lossm.group(1)) if lossm and cfg.startswith("kv_") else []
    if loss_toks:
        cfg = cfg[: lossm.start()]
    m = re.fullmatch(r"kv_r(\d+)_d(\d+)(?:_B(\d+)k)?(?:_L(\d+)k)?(?:_D(\d+)k)?(?:_c(\d+))?(?:_s(\d+))?(_ctr)?(_nod)?"
                     r"(?:_v(\d+))?", cfg)
    if m:
        r, d = int(m[1]), int(m[2])
        B, L, c, st = int(m[3] or 1), int(m[4] or 1), int(m[6] or 128), int(m[7] or 400)
        Dk = int(m[5] or 0)
        ctr, nod, ver = bool(m[8]), bool(m[9]), m[10]
        extra = (f"-L{L}k" if L != 1 else "") + (f"-D{Dk}k" if Dk else "") + (f"-c{c}" if c != 128 else "") \
            + (f"-s{st}" if st != 400 else "") + ("-ctr" if ctr else "") + ("-nod" if nod else "") \
            + (f"-v{ver}" if ver else "") + "".join(f"-{k}{v}" for k, v in loss_toks)
        default = (r, d) == (16, 200) and not extra and B == 1
        learn = [] if default else ["--distill-rank", str(r), "--distill-docs", str(d)]
        learn += (["--distill-seq-len", str(L * 1024)] if L != 1 else []) + \
                 (["--distill-cont", str(c)] if c != 128 else []) + (["--distill-steps", str(st)] if st != 400 else []) + \
                 (["--distill-draw-len", str(Dk * 1024)] if Dk else []) + \
                 [x for k, v in loss_toks for x in ({"k": "--distill-loss-kl", "ao": "--distill-loss-attn-out",
                  "am": "--distill-loss-attn-map", "hs": "--distill-loss-hidden", "e": "--distill-loss-every"}[k],
                  v.replace("p", "."))]
        if ctr:
            learn = learn + ["--center-ridge"]
        if nod:
            learn = learn + ["--no-calibrate"]
        if default:
            learn = []
        base = "fineweb-1k" if B == 1 else f"fineweb-{B}k"
        return dict(method="ridge_distill", family="kv", rank=r, docs=d, B=B, L=L, cont=c, steps=st,
                    calib="fineweb-1k" if default else f"{base}-kv-r{r}-d{d}{extra}", learn=learn)
    raise SystemExit(f"unknown cfg id {cfg!r}")
