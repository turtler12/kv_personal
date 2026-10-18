"""1016 why round 4: STREAMING stage-1 (ridge base) fitter for the data-scaling / capacity experiment.

``kvt learn`` materializes both models' captures of the base docs (~262 KB per row; a 4M-row fit would need ~1 TB).
This tool instead loads BOTH models once on one GPU (1.7B + 8B bf16, ~20 GB), captures each window's content cache with
the SAME function the capture store wraps (kvt.calibration.capture_content_cache: RoPE-stripped keys, raw values, every
``stride``-th position), feeds the rows straight into the float64 sufficient statistics of kvt.suffstats
(MomentAccumulator: full source Gram over ALL 28 source layers x 8 KV heads x 128, cross moments with ALL 36 target
layers -- 30.7 GB K+V on the GPU) and discards the captures. At each snapshot token count it saves the moments and solves
capacity rungs from them (each a mapper artifact, kvt.mapper.save_mapper_artifact).

Capacity rungs (``--rungs``), all uncentered no-bias ridge, lambda = 0.01 (hard rule), float32 solve, read off the SAME
moments (kvt.distill.fit_relative_depth_base(moments=...) -- the exact stage-1 code of ``kvt learn --map-method
ridge_distill`` with kv_center_ridge False):
  k<nu>   relative-depth band of width nu: target layer t is matched to source depth c(t) = t * 27/35 and gets the nu
          source layers nearest c(t) (kvt.layer_selection.relative_depth_scores; for ridge_distill "k" IS nu, e.g.
          rc-3ba4's "base nu2" = mapper-k2). ALL-HEADS-AS-FEATURES: one shared solve per (target layer, K|V) whose
          design is every KV head of the selected layers (p = nu x 8 x 128), so target head h sees all 8 source KV
          heads of the nu layers -- this is what the existing ridge_distill base does. k28 = every source layer.
  ph<nu>  PER-HEAD variant of the same band: target head h sees only source head h of the nu layers (p = nu x 128);
          stored as an ordinary artifact whose other-head weight rows are zero (same mapping code path).

Cheaper high-capacity rungs (only when requested, e.g. ``--rungs sp4,sp8,pca1024,pca2048``; not in the default list):
  sp<nu>  nu source layers SPREAD over depth (spread_layers): the target's relative-depth nearest source layer n(t)
          (= k1's layer) always, plus nu-1 others at the midpoints of nu-1 equal bins of the source depth range,
          anchor a_j = (j + 1/2) * S/(nu-1) - 1/2 (j = 0..nu-2, S = 28; exact rationals), each anchor taking the
          nearest not-yet-chosen layer != n(t) (ties -> lower index), anchors in increasing j. sp8 -> n(t) + layers
          {1,5,9,13,17,21,25} (an anchor's layer is replaced by its nearest free neighbour when it is n(t)); sp4 ->
          n(t) + {4,13,23}. The set is ordered by kvt's relative-depth rank (|s - c(t)|, ties lower), so sp<S> = k<S>
          exactly. Solver: the k<nu> code verbatim (fit_relative_depth_base(moments=...)) with layer scores that rank
          exactly this set first; all heads as features (p = nu x 1024); TargetLayerMap.source_layers = the set.
  pca<r>  SHARED input projection: per cache kind (K maps read source K features, V maps source V features -- the
          two accumulators -- so one P_K and one P_V), eigendecompose the FULL all-layer raw (uncentered) source Gram
          G = sum x x^T [28672, 28672] (fp64, the matrix the uncentered ridge uses) and keep its top-r eigenvectors
          P [28672, r] (ONE eigendecomposition per kind serves every pca rung of a solve call). Per (target layer,
          kind): ridge from z = P^T x to the 1024 outputs, i.e. Gram P^T G P (= diag of the top-r eigenvalues up to
          rounding), cross P^T (sum x y^T), same kvt ridge_from_moments call as k<nu> (float32 solve, uncentered,
          lambda = 0.01 ABSOLUTE added to the unnormalized projected Gram -- kvt adds 0.01 to the row-SUM Gram, no
          per-row scaling; with P orthonormal this is exactly the original-space ridge restricted to span(P), and
          r = 28672 reproduces k28). The map is linear: W_eff = P B [28672, 1024], saved as an ordinary all-layer
          artifact (source layers in k28's relative-depth order per target layer, rows permuted to match), so the
          eval path applies it exactly but at k28 cost. Factorized cost per token (multiply-adds):
          2 x 28672 r (P_K, P_V; shared by all target layers) + 72 x r x 1024 (36 target layers x K|V).

Inputs (exactly one; docs are consumed in file order, deterministic, resumable):
  --stream F.jsonl        rows {"text", ...}: text.strip() tokenized by the 1.7B tokenizer, add_special_tokens=False,
                          no chat wrap (= how kvt FineWeb base docs become token ids; rc-3ba4: chat_wrap false).
                          Docs are cut into --doc-tokens windows (--long-docs split, default: consecutive windows, a
                          remainder kept if >= --min-window) or truncated to one window (--long-docs truncate).
  --ids F.jsonl           rows {"ids": [...]} used verbatim (written by the ``tokens`` subcommand).
  --from-run-config RC    the exact base TRAIN docs kvt selects for that run config (kvt.calibration.
                          select_calibration_tokens on rc.calibration_spec(); slow CPU selection -> prefer ``tokens``
                          once, then --ids).
  --contexts B[:N]        DIAGNOSTIC ONLY (never a candidate map): the context span of the first N eval items of
                          reason bench B (deveval | zebralogic), exactly kvt.reason.build_ids(tok, item,
                          thinking=bench.thinking)[:split]; use --stride 1 --skip-first 1 (token 0 = <|im_start|>, the
                          attention-sink outlier the kvrecon R^2 excludes).

Outputs (LOCAL disk, --out DIR):
  moments_<T>.pt          float64 K and V accumulator states at snapshot T (30.7 GB; --keep-moments all|latest|none)
  base_<T>_<rung>.safetensors   one mapper artifact per rung (sizes: k1 .3 GB, k2 .6, k4 1.2, k8 2.4, k28 8.5 GB;
                          ph<nu> / sp<nu> as k<nu>; pca<r> as k28)
  state.json / ckpt.pt    resume state (stream offset + rolling moments checkpoint every --ckpt-minutes)
  log.jsonl               throughput + per-snapshot timings

Commands:
  CUDA_VISIBLE_DEVICES=0 python tools/why_scale.py fit --stream S.jsonl --stride 16 --snapshots 650000,6500000,65000000
      --out /root/r4/scale/NAME [--max-tokens N] [--doc-tokens 4096] [--rungs k1,k2,k4,k8,k28,ph2,ph28]
  python tools/why_scale.py tokens --from-run-config rc.json --out ids.jsonl          (CPU; exact kvt selection)
  python tools/why_scale.py tokens --contexts deveval:500 --out ids.jsonl             (CPU)
  python tools/why_scale.py solve --moments DIR/moments_T.pt --rungs k2 --out DIR     (re-solve rungs from moments)
  python tools/why_scale.py solve --moments DIR/moments_T.pt --rungs sp4,sp8,pca1024,pca2048,pca4096 --out DIR
      (GPU; pca: one fp64 eigh of the 28672^2 source Gram per kind, ~25 GB on top of the 30.7 GB moments)
  python tools/why_scale.py compare A.safetensors B.safetensors                       (max rel weight diff)
  CUDA_VISIBLE_DEVICES=0 python tools/why_scale.py r2 --bench deveval --n 50 --maps a.safetensors b.safetensors
      mean centred K/V R^2 of each map vs 8B native (as tools/why_long_output.py kvrecon: RoPE-free keys, token 0
      excluded; per item mean over layers x heads, then mean over items)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PREFILL, DECODE = "1.7B", "8B"
LAMBDA = 0.01  # hard rule (RunConfig refuses others)
DEFAULT_RUNGS = "k1,k2,k4,k8,k28,ph2,ph28"
STATE_FIELDS = ("gxx", "gxy", "gyy", "sum_x", "sum_y", "shift_x", "shift_y")


def log(msg: str) -> None:
    print(f"[why_scale {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================================ inputs -> windows
def tokenizer() -> Any:
    from kvt.registry import load_tokenizer

    return load_tokenizer(PREFILL)


def split_windows(ids: list[int], doc_tokens: int, min_window: int, long_docs: str) -> list[list[int]]:
    """Windows of one doc: ``split`` = consecutive doc_tokens windows (remainder kept if >= min_window); ``truncate`` =
    the first doc_tokens tokens. Docs shorter than min_window give no window."""
    if long_docs == "truncate":
        w = ids[:doc_tokens]
        return [w] if len(w) >= min_window else []
    out = [ids[i:i + doc_tokens] for i in range(0, len(ids), doc_tokens)]
    return [w for w in out if len(w) >= min_window]


def stream_windows(path: str, tok: Any, *, doc_tokens: int, min_window: int, long_docs: str,
                   start: tuple[int, int] = (0, 0)) -> Iterator[tuple[tuple[int, int], list[int]]]:
    """((line, window), ids) of a text jsonl, in file order, from offset ``start`` (lines before it not tokenized)."""
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if line_no < start[0] or not line.strip():
                continue
            text = json.loads(line)["text"].strip()
            ids = tok.encode(text, add_special_tokens=False)
            for w, win in enumerate(split_windows(ids, doc_tokens, min_window, long_docs)):
                if (line_no, w) >= start:
                    yield (line_no, w), win


def ids_windows(docs: Any, start: tuple[int, int] = (0, 0)) -> Iterator[tuple[tuple[int, int], list[int]]]:
    for i, ids in enumerate(docs):
        if (i, 0) >= start:
            yield (i, 0), list(ids)


def read_ids_file(path: str) -> Iterator[list[int]]:
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)["ids"]


def run_config_docs(rc_path: str) -> list[list[int]]:
    """The exact base TRAIN docs ``kvt learn`` selects for this run config (selection docs are not fitted)."""
    from kvt import basecache
    from kvt.calibration import select_calibration_tokens
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(Path(rc_path).read_text()))
    train, sel = select_calibration_tokens(rc.calibration_spec(), tokenizer())
    log(f"run config {rc.run_hash()}: {len(train)} train docs x {len(train[0])} tokens; selection {len(sel)}; "
        f"tokens_sha {basecache.tokens_digest(train, sel)[:16]} (kvt base-cache key field)")
    return [list(d) for d in train]


def context_docs(spec: str) -> list[list[int]]:
    """Context spans of the first N items of a reason bench: kvt.reason.build_ids(...)[:split]."""
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401  (registers the benches)

    bench, _, n = spec.partition(":")
    b = R.REASON_BENCHES[bench]
    items = b.load()
    items = items[:int(n)] if n else items
    tok = tokenizer()
    out = []
    for it in items:
        ids, split = R.build_ids(tok, it, thinking=b.thinking)
        out.append(ids[:split])
    log(f"contexts {bench}: {len(out)} items, {sum(map(len, out))} tokens")
    return out


# ============================================================================================ moments state
def acc_state(acc: Any) -> dict[str, Any]:
    st = {f: getattr(acc, f).detach().cpu() for f in STATE_FIELDS}
    st.update(n=int(acc.n), source_layers=acc.source_layers, target_layers=acc.target_layers,
              kv_heads=acc.kv_heads, source_dim=acc.source_dim, target_dim=acc.target_dim)
    return st


def acc_from_state(st: dict[str, Any], device: Any) -> Any:
    from kvt.suffstats import MomentAccumulator

    acc = MomentAccumulator.__new__(MomentAccumulator)  # no zero-allocation: the state tensors are moved in
    acc.source_layers, acc.target_layers = int(st["source_layers"]), int(st["target_layers"])
    acc.source_kv_heads = acc.target_kv_heads = int(st["kv_heads"])  # (kv_heads is a read-only property)
    acc.source_dim, acc.target_dim = int(st["source_dim"]), int(st["target_dim"])
    acc.src_block, acc.tgt_block = acc.source_kv_heads * acc.source_dim, acc.target_kv_heads * acc.target_dim
    acc.p, acc.q = acc.source_layers * acc.src_block, acc.target_layers * acc.tgt_block
    import torch

    acc.device = torch.device(device)
    for f in STATE_FIELDS:
        setattr(acc, f, st[f].to(acc.device))
    acc.n = int(st["n"])
    return acc


def save_moments(path: Path, acc_k: Any, acc_v: Any, meta: dict[str, Any]) -> float:
    import torch

    t0 = time.time()
    need = 2 * 8 * (acc_k.p * acc_k.p + acc_k.p * acc_k.q + acc_k.target_layers * acc_k.tgt_block ** 2)
    free = shutil.disk_usage(path.parent).free
    if free < need + 20e9:
        raise OSError(f"{path.parent}: {free / 1e9:.0f} GB free < {need / 1e9:.0f} GB moments + 20 GB margin")
    tmp = path.with_name(path.name + ".part")
    torch.save({"k": acc_state(acc_k), "v": acc_state(acc_v), "meta": meta}, tmp)
    os.replace(tmp, path)
    return time.time() - t0


def load_moments(path: str | Path, device: Any) -> tuple[Any, Any, dict[str, Any]]:
    import torch

    d = torch.load(str(path), map_location="cpu", mmap=True, weights_only=True)
    return acc_from_state(d["k"], device), acc_from_state(d["v"], device), d["meta"]


# ============================================================================================ rungs
def parse_rungs(spec: str) -> list[tuple[str, int]]:
    """``k<nu>`` / ``ph<nu>`` / ``sp<nu>`` / ``pca<r>`` -> [(kind, nu or r)]."""
    out = []
    for r in spec.split(","):
        r = r.strip()
        kind = next((k for k in ("pca", "sp", "ph", "k") if r.startswith(k)), None)
        if kind is None or not r[len(kind):].isdigit() or int(r[len(kind):]) < 1:
            raise ValueError(f"bad rung {r!r}")
        out.append((kind, int(r[len(kind):])))
    return out


def spread_layers(source_layers: int, target_layers: int, target_layer: int, nu: int) -> tuple[int, ...]:
    """The ``sp<nu>`` source-layer set of one target layer (module docstring), in kvt's relative-depth rank order."""
    from fractions import Fraction

    from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers

    S = int(source_layers)
    if not 1 <= nu <= S:
        raise ValueError(f"nu must be in [1, {S}]")
    order = select_top_k_source_layers(relative_depth_scores(S, target_layers), target_layer=target_layer, k=S)
    chosen = {order[0]}  # the relative-depth nearest layer (= k1)
    m = nu - 1
    for j in range(m):
        a = Fraction(2 * j + 1, 2) * Fraction(S, m) - Fraction(1, 2)
        chosen.add(min((s for s in range(S) if s not in chosen), key=lambda s: (abs(s - a), s)))
    return tuple(s for s in order if s in chosen)


def spread_scores(source_layers: int, target_layers: int, nu: int) -> tuple[Any, ...]:
    """Relative-depth layer scores with every layer outside the sp<nu> set pushed below all set members, so kvt's
    select_top_k_source_layers(k=nu) returns exactly spread_layers(...) (in the same relative-depth order)."""
    import dataclasses

    from kvt.layer_selection import relative_depth_scores

    sets = {t: set(spread_layers(source_layers, target_layers, t, nu)) for t in range(target_layers)}
    out = []
    for sc in relative_depth_scores(source_layers, target_layers):
        if sc.source_layer not in sets[sc.target_layer]:
            pen = sc.mean_r2 - 1e6
            sc = dataclasses.replace(sc, key_r2=pen, value_r2=pen, mean_r2=pen)
        out.append(sc)
    return tuple(out)


def raw_cross(acc: Any, ty: Any) -> Any:
    """Raw (uncentered) cross moment sum x y^T [p, d] of ALL source features and target feature indices ``ty``."""
    import torch

    n = float(acc.n)
    sy = acc.sum_y.index_select(0, ty)
    xm, ym = acc.shift_x + acc.sum_x / n, acc.shift_y.index_select(0, ty) + sy / n
    return acc.gxy.index_select(1, ty) - torch.outer(acc.sum_x, sy) / n + n * torch.outer(xm, ym)


def _symmetrize_(g: Any, block: int = 4096) -> None:
    """g <- (g + g^T) / 2 in place, block by block (no full-size temporary)."""
    p = int(g.shape[0])
    for i in range(0, p, block):
        ii = slice(i, min(i + block, p))
        g[ii, ii] = 0.5 * (g[ii, ii] + g[ii, ii].transpose(0, 1))
        for j in range(i + block, p, block):
            jj = slice(j, min(j + block, p))
            avg = 0.5 * (g[ii, jj] + g[jj, ii].transpose(0, 1))
            g[ii, jj] = avg
            g[jj, ii] = avg.transpose(0, 1)


def source_eig(acc: Any, r_max: int) -> dict[str, Any]:
    """Top-``r_max`` eigenpairs of the full raw source Gram G = sum x x^T (float64): ``P`` [p, r_max] (columns by
    descending eigenvalue), ``gz`` = P^T G P [r_max, r_max] (symmetrized), ``evals`` (all, descending), ``trace``."""
    import torch

    t0 = time.time()
    n = float(acc.n)
    xm = acc.shift_x + acc.sum_x / n
    g = acc.gxx.clone()
    g.addr_(acc.sum_x, acc.sum_x, alpha=-1.0 / n)  # centered sum
    g.addr_(xm, xm, alpha=n)  # + N mean mean^T = raw sum x x^T (the algebra of raw_block)
    _symmetrize_(g)
    # cuSOLVER's fp64 syevd cannot size its workspace at p = 28,672 (CUSOLVER_STATUS_INVALID_VALUE): LAPACK on the host
    evals, evecs = torch.linalg.eigh(g.cpu())
    evals, evecs = evals.to(g.device), evecs[:, -r_max:].to(g.device)
    P = evecs.flip(-1).contiguous()
    del evecs
    evals = evals.flip(0)
    gz = P.transpose(0, 1) @ (g @ P)
    gz = 0.5 * (gz + gz.transpose(0, 1))
    trace = float(torch.diagonal(g).sum())
    del g
    log(f"source eig ({acc.p}x{acc.p} fp64, top {r_max}): {time.time() - t0:.0f}s; energy captured "
        + ", ".join(f"r{r} {float(evals[:r].sum()) / trace:.6f}" for r in sorted({512, 1024, 2048, 4096, r_max}) if r <= r_max))
    return {"P": P, "gz": gz, "evals": evals, "trace": trace}


def pca_maps(acc_k: Any, acc_v: Any, r: int, eig: dict[str, dict[str, Any]],
             ridge_lambda: float = LAMBDA) -> list[Any]:
    """pca<r> rung (module docstring): per (target layer, kind) ridge on z = P_r^T x, W_eff = P_r B, rows permuted to
    the k28 relative-depth layer order of that target layer."""
    import dataclasses

    import torch

    from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers
    from kvt.mapper import TargetLayerMap, _head_maps_from_ridge
    from kvt.ridge import ridge_from_moments

    S, T = acc_k.source_layers, acc_k.target_layers
    scores = relative_depth_scores(S, T)
    layer_maps = []
    for t in range(T):
        sel = select_top_k_source_layers(scores, target_layer=t, k=S)
        maps = {}
        for kind, acc in (("key", acc_k), ("value", acc_v)):
            e = eig[kind]
            P = e["P"][:, :r]
            ty = torch.arange(t * acc.tgt_block, (t + 1) * acc.tgt_block, device=acc.device)
            zxy = P.transpose(0, 1) @ raw_cross(acc, ty)  # [r, 1024]
            fit = ridge_from_moments(e["gz"][:r, :r], zxy, None, None, acc.n, regularization=ridge_lambda,
                                     solve_dtype="float32", center=False)
            w = (P @ fit.coef.to(torch.float64)).index_select(0, acc.source_index(sel)).to(torch.float32)
            fit = dataclasses.replace(fit, coef=w, x_mean=torch.zeros(acc.p, dtype=torch.float32))
            maps[kind] = _head_maps_from_ridge(fit, target_heads=acc.kv_heads, target_dim=acc.target_dim,
                                               selected_layers=sel, target_layer=t, kind=kind,
                                               ridge_lambda=ridge_lambda)
            del zxy, fit, w
        layer_maps.append(TargetLayerMap(target_layer=t, source_layers=sel, key_maps=maps["key"],
                                         value_maps=maps["value"]))
    return layer_maps


def raw_block(acc: Any, ix: Any, ty: Any) -> tuple[Any, Any, Any]:
    """Raw (uncentered) moments sum x x^T [p, p] and sum x y^T [p, d] of arbitrary source feature indices ``ix`` and
    target feature indices ``ty`` -- the algebra of MomentAccumulator.blocks(center=False), float64."""
    import torch

    n = float(acc.n)
    sx, sy = acc.sum_x.index_select(0, ix), acc.sum_y.index_select(0, ty)
    xx = acc.gxx.index_select(0, ix).index_select(1, ix) - torch.outer(sx, sx) / n
    xy = acc.gxy.index_select(0, ix).index_select(1, ty) - torch.outer(sx, sy) / n
    xx = 0.5 * (xx + xx.transpose(0, 1))
    xm = acc.shift_x.index_select(0, ix) + sx / n
    ym = acc.shift_y.index_select(0, ty) + sy / n
    return xx + n * torch.outer(xm, xm), xy + n * torch.outer(xm, ym), ym


def per_head_maps(acc_k: Any, acc_v: Any, nu: int, ridge_lambda: float = LAMBDA) -> list[Any]:
    """Per-head relative-depth band: target head h <- source head h of the nu selected layers (uncentered ridge,
    float32 solve), embedded in the all-heads design layout (other heads' rows zero)."""
    import torch

    from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers
    from kvt.mapper import LinearHeadMap, TargetLayerMap
    from kvt.ridge import ridge_from_moments

    S, T, H, D = acc_k.source_layers, acc_k.target_layers, acc_k.kv_heads, acc_k.source_dim
    Dt = acc_k.target_dim
    scores = relative_depth_scores(S, T)
    layer_maps = []
    for t in range(T):
        sel = select_top_k_source_layers(scores, target_layer=t, k=nu)
        p = len(sel) * H * D
        maps: dict[str, list[Any]] = {}
        for kind, acc in (("key", acc_k), ("value", acc_v)):
            heads = []
            for h in range(H):
                pos = torch.cat([torch.arange(j * H * D + h * D, j * H * D + (h + 1) * D) for j in range(len(sel))])
                ix = torch.cat([torch.arange(s * H * D + h * D, s * H * D + (h + 1) * D) for s in sel]).to(acc.device)
                ty = torch.arange(t * H * Dt + h * Dt, t * H * Dt + (h + 1) * Dt, device=acc.device)
                xx, xy, ym = raw_block(acc, ix, ty)
                fit = ridge_from_moments(xx, xy, None, ym, acc.n, regularization=ridge_lambda, solve_dtype="float32",
                                         center=False)
                W = torch.zeros(p, Dt, dtype=torch.float32)
                W[pos] = fit.coef.detach().cpu()
                heads.append(LinearHeadMap(weights=W.contiguous(), x_mean=torch.zeros(p, dtype=torch.float32),
                                           y_mean=fit.y_mean.detach().cpu().contiguous(), source_layers=sel,
                                           target_layer=t, target_head=h, kind=kind, ridge_lambda=ridge_lambda))
                del xx, xy, fit
            maps[kind] = heads
        layer_maps.append(TargetLayerMap(target_layer=t, source_layers=sel, key_maps=tuple(maps["key"]),
                                         value_maps=tuple(maps["value"])))
    return layer_maps


def solve_rung(acc_k: Any, acc_v: Any, kind: str, nu: int, meta: dict[str, Any],
               eig: dict[str, dict[str, Any]] | None = None) -> Any:
    """The rung's artifact. ``k`` / ``sp``: kvt's ridge_distill stage-1 base code verbatim (+ learn's metadata).
    ``pca``: ``nu`` is the rank r; ``eig`` = {"key": source_eig(acc_k, >= r), "value": ...} (computed if None)."""
    import dataclasses

    from kvt.distill import fit_relative_depth_base
    from kvt.layer_selection import relative_depth_scores
    from kvt.mapper import TransferMapArtifact
    from kvt.registry import resolve
    from kvt.suffstats import SCHEME

    sp, tp = resolve(PREFILL), resolve(DECODE)
    ids = dict(source_model_id=sp.model_id, source_revision=sp.revision, target_model_id=tp.model_id,
               target_revision=tp.revision)
    extra = {"why_scale_rung": f"{kind}{nu}", **{f"why_scale_{k}": str(v) for k, v in meta.items()}}
    if kind == "pca":
        if not 1 <= nu <= acc_k.p:
            raise ValueError(f"pca rank must be in [1, {acc_k.p}]")
        if eig is None or any(e["P"].shape[1] < nu for e in eig.values()):
            eig = {"key": source_eig(acc_k, nu), "value": source_eig(acc_v, nu)}
        energy = {k: float(e["evals"][:nu].sum()) / e["trace"] for k, e in eig.items()}
        return TransferMapArtifact(layer_maps=tuple(pca_maps(acc_k, acc_v, nu, eig)), source_kv_heads=acc_k.kv_heads,
                                   head_dim=acc_k.source_dim, metadata={
                                       "fit": "ridge_distill", "stage": "base", "center": "false",
                                       "stage1_stats": SCHEME, "layer_scheme": "pca-shared-projection",
                                       "nu": str(acc_k.source_layers), "pca_rank": str(nu),
                                       "pca_energy_key": f"{energy['key']:.8f}",
                                       "pca_energy_value": f"{energy['value']:.8f}", "center_ridge": "False",
                                       "ridge_lambda": str(LAMBDA), **extra}, **ids)
    if not 1 <= nu <= acc_k.source_layers:
        raise ValueError(f"nu must be in [1, {acc_k.source_layers}]")
    if kind in ("k", "sp"):
        S, T = acc_k.source_layers, acc_k.target_layers
        scores = relative_depth_scores(S, T) if kind == "k" else spread_scores(S, T, nu)
        base = fit_relative_depth_base(None, None, None, None, layer_scores=scores, k=nu, ridge_lambda=LAMBDA,
                                       standardize=False, center=False, moments=(acc_k, acc_v), **ids)
        scheme = "relative-depth" if kind == "k" else "relative-depth-spread"
        return dataclasses.replace(base, metadata={**base.metadata, "layer_scheme": scheme, "nu": str(nu),
                                                   "center_ridge": "False", **extra})
    return TransferMapArtifact(layer_maps=tuple(per_head_maps(acc_k, acc_v, nu)), source_kv_heads=acc_k.kv_heads,
                               head_dim=acc_k.source_dim, metadata={
                                   "fit": "ridge_distill", "stage": "base", "center": "false", "stage1_stats": SCHEME,
                                   "layer_scheme": "relative-depth-per-head", "nu": str(nu), "center_ridge": "False",
                                   **extra}, **ids)


def solve_all(acc_k: Any, acc_v: Any, rungs: list[tuple[str, int]], out: Path, tag: str,
              meta: dict[str, Any]) -> dict[str, Any]:
    import torch

    from kvt.decode import empty_cuda
    from kvt.mapper import save_mapper_artifact

    timings = {}
    r_max = max([nu for kind, nu in rungs if kind == "pca"], default=0)
    eig = None  # one eigendecomposition per kind, shared by every pca rung (computed at the first one)
    for kind, nu in rungs:
        t0 = time.time()
        if kind == "pca" and eig is None:
            eig = {"key": source_eig(acc_k, r_max), "value": source_eig(acc_v, r_max)}
        art = solve_rung(acc_k, acc_v, kind, nu, meta, eig)
        path = out / f"base_{tag}_{kind}{nu}.safetensors"
        save_mapper_artifact(art, path)
        timings[f"{kind}{nu}"] = {"s": round(time.time() - t0, 1), "path": str(path), "digest": art.digest(),
                                  "bytes": path.stat().st_size}
        log(f"rung {kind}{nu}: {timings[f'{kind}{nu}']['s']}s -> {path} ({path.stat().st_size / 1e9:.2f} GB)")
        del art
        if torch.cuda.is_available():
            empty_cuda()
    del eig
    return timings


class RowBuffer:
    """Captured rows of consecutive windows (``[layers, 1, kv heads, rows, dim]`` per model and kind; the first
    ``skip`` captured rows of each window dropped), concatenated along rows and fed to the (K, V) accumulators."""

    def __init__(self, skip: int = 0) -> None:
        self.skip, self.parts, self.rows = int(skip), [], 0

    def add(self, sk: Any, sv: Any, tk: Any, tv: Any) -> None:
        s = self.skip
        self.parts.append((sk[:, 0, :, s:], sv[:, 0, :, s:], tk[:, 0, :, s:], tv[:, 0, :, s:]))
        self.rows += max(0, int(sk.shape[3]) - s)

    def flush(self, acc_k: Any, acc_v: Any) -> int:
        import torch

        n = self.rows
        if n:
            for acc, i in ((acc_k, 0), (acc_v, 1)):
                acc.update(torch.cat([p[i] for p in self.parts], dim=2),
                           torch.cat([p[i + 2] for p in self.parts], dim=2))
        self.parts, self.rows = [], 0
        return n


# ============================================================================================ fit
def _fingerprint(args: argparse.Namespace) -> str:
    keys = ("stream", "ids", "from_run_config", "contexts", "stride", "doc_tokens", "min_window", "long_docs",
            "skip_first", "dtype")
    return hashlib.sha256(json.dumps({k: getattr(args, k) for k in keys}, sort_keys=True).encode()).hexdigest()[:16]


class Fitter:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.rungs = parse_rungs(args.rungs)
        self.snapshots = sorted(int(float(s)) for s in args.snapshots.split(",")) if args.snapshots else []
        self.fp = _fingerprint(args)
        self.acc_k = self.acc_v = None
        self.tokens = self.rows = self.windows = 0
        self.offset = (0, 0)  # next window to process
        self.done_snaps: list[int] = []
        self.snap_tokens = -1  # token count at the last snapshot
        self.moments_file: str | None = None
        self.elapsed = 0.0
        self.logf = open(self.out / "log.jsonl", "a")

    def _event(self, **kw: Any) -> None:
        self.logf.write(json.dumps({"t": time.time(), **kw}) + "\n")
        self.logf.flush()

    # -- state ---------------------------------------------------------------------------------------------------
    def _write_state(self) -> None:
        st = {"fingerprint": self.fp, "offset": list(self.offset), "tokens": self.tokens, "rows": self.rows,
              "windows": self.windows, "snapshots_done": self.done_snaps, "snap_tokens": self.snap_tokens,
              "moments": self.moments_file,
              "elapsed_s": self.elapsed,
              "args": {k: v for k, v in vars(self.args).items() if not callable(v)}}
        tmp = self.out / "state.json.part"
        tmp.write_text(json.dumps(st, indent=1))
        os.replace(tmp, self.out / "state.json")

    def resume(self) -> None:
        sp = self.out / "state.json"
        if not sp.exists() or self.args.no_resume:
            return
        st = json.loads(sp.read_text())
        if st["fingerprint"] != self.fp:
            raise SystemExit(f"{sp}: written with different input/stride/window settings (fingerprint "
                             f"{st['fingerprint']} != {self.fp}); use a new --out or --no-resume")
        if not st.get("moments"):
            log("state.json without moments -> starting from scratch")
            return
        self.acc_k, self.acc_v, _meta = load_moments(st["moments"], self.args.stats_device)
        self.offset = tuple(st["offset"])
        self.tokens, self.rows, self.windows = st["tokens"], st["rows"], st["windows"]
        self.done_snaps, self.moments_file, self.elapsed = st["snapshots_done"], st["moments"], st["elapsed_s"]
        self.snap_tokens = st.get("snap_tokens", -1)
        log(f"RESUMED from {st['moments']}: {self.tokens} tokens, {self.rows} rows, next window {self.offset}, "
            f"snapshots done {self.done_snaps}")
        for s in self.snapshots:  # crashed after a snapshot's moments were saved but before its rungs were solved
            if s <= self.tokens and s not in self.done_snaps and Path(st["moments"]).name == f"moments_{s}.pt":
                log(f"snapshot {s}: moments saved but rungs missing -> solving now")
                solve_all(self.acc_k, self.acc_v, self.rungs, self.out, str(s), {**self._meta(), "snapshot": s})
                self.done_snaps.append(s)
                self.snap_tokens = self.tokens
                self._write_state()

    def _meta(self) -> dict[str, Any]:
        a = self.args
        src = a.stream or a.ids or a.from_run_config or f"contexts:{a.contexts}"
        return {"tokens": self.tokens, "rows": self.rows, "windows": self.windows, "source": src, "stride": a.stride,
                "doc_tokens": a.doc_tokens if a.stream else "", "long_docs": a.long_docs if a.stream else "",
                "skip_first": a.skip_first, "fingerprint": self.fp}

    def checkpoint(self, snapshot: int | None) -> None:
        """Moments + offset to local disk. A snapshot file doubles as the checkpoint; the rolling ckpt.pt is dropped
        once a newer file exists; --keep-moments latest drops the previous snapshot's moments."""
        if snapshot is None:
            path = self.out / "ckpt.pt"
        elif self.args.keep_moments == "none":
            path = self.out / "ckpt.pt"
        else:
            path = self.out / f"moments_{snapshot}.pt"
        secs = save_moments(path, self.acc_k, self.acc_v, self._meta())
        prev, self.moments_file = self.moments_file, str(path)
        self._write_state()
        if prev and prev != str(path) and (Path(prev).name == "ckpt.pt" or self.args.keep_moments == "latest"):
            Path(prev).unlink(missing_ok=True)
        log(f"moments -> {path} ({path.stat().st_size / 1e9:.1f} GB, {secs:.0f}s)")
        self._event(kind="checkpoint", path=str(path), secs=secs, tokens=self.tokens)

    # -- main loop -----------------------------------------------------------------------------------------------
    def windows_iter(self) -> Iterator[tuple[tuple[int, int], list[int]]]:
        a = self.args
        if a.stream:
            return stream_windows(a.stream, tokenizer(), doc_tokens=a.doc_tokens, min_window=a.min_window,
                                  long_docs=a.long_docs, start=self.offset)
        if a.ids:
            return ids_windows(read_ids_file(a.ids), self.offset)
        if a.from_run_config:
            return ids_windows(run_config_docs(a.from_run_config), self.offset)
        return ids_windows(context_docs(a.contexts), self.offset)

    def run(self) -> None:
        import torch

        from kvt.calibration import capture_content_cache
        from kvt.registry import load_model
        from kvt.suffstats import MomentAccumulator

        a = self.args
        self.resume()
        pending = [s for s in self.snapshots if s not in self.done_snaps and s > self.tokens]
        if a.max_tokens and self.tokens >= a.max_tokens:
            log("max tokens already reached")
            return
        dev = torch.device(a.device)
        t0 = time.time()
        src = load_model(PREFILL, device=a.device, dtype=a.dtype).model.eval()
        tgt = load_model(DECODE, device=a.device, dtype=a.dtype).model.eval()
        log(f"models loaded in {time.time() - t0:.0f}s; stats on {a.stats_device}")

        # tokenization on a background thread (overlaps the GPU)
        q: queue.Queue = queue.Queue(maxsize=256)

        def producer() -> None:
            try:
                for item in self.windows_iter():
                    q.put(item)
            finally:
                q.put(None)

        threading.Thread(target=producer, daemon=True).start()
        skip = (a.skip_first + a.stride - 1) // a.stride  # captured rows at positions < skip_first
        buf = RowBuffer(skip)
        run_start, last_log, last_ckpt = time.time(), time.time(), time.time()
        tok_at_start, tok_at_log = self.tokens, self.tokens
        fwd_s = acc_s = 0.0

        def flush() -> None:
            nonlocal acc_s
            ta = time.time()
            self.rows += buf.flush(self.acc_k, self.acc_v)
            torch.cuda.synchronize()
            acc_s += time.time() - ta

        exhausted = False
        while True:
            item = q.get()
            if item is None:
                exhausted = True
                break
            (line, w), ids = item
            if a.max_tokens and self.tokens + len(ids) > a.max_tokens:
                ids = ids[:a.max_tokens - self.tokens]
            if len(ids) <= a.skip_first:
                self.offset = (line, w + 1)
                continue
            tf = time.time()
            sk, sv = capture_content_cache(src, [ids], stride=a.stride, dtype=a.dtype, device=dev)
            tk, tv = capture_content_cache(tgt, [ids], stride=a.stride, dtype=a.dtype, device=dev)
            fwd_s += time.time() - tf
            if self.acc_k is None:
                kw = dict(source_layers=sk.shape[0], target_layers=tk.shape[0], kv_heads=sk.shape[2],
                          source_dim=sk.shape[4], target_dim=tk.shape[4], device=a.stats_device)
                need = MomentAccumulator.bytes_for(**{k: v for k, v in kw.items() if k != "device"})
                log(f"moments: {2 * need / 1e9:.1f} GB float64 K+V on {a.stats_device}")
                self.acc_k, self.acc_v = MomentAccumulator(**kw), MomentAccumulator(**kw)
            buf.add(sk, sv, tk, tv)
            self.tokens += len(ids)
            self.windows += 1
            self.offset = (line, w + 1)
            hit_snap = bool(pending) and self.tokens >= pending[0]
            if buf.rows >= a.chunk_rows or hit_snap:
                flush()
            now = time.time()
            if now - last_log > a.log_every:
                rate = (self.tokens - tok_at_log) / (now - last_log)
                log(f"{self.tokens:,} tokens ({self.rows:,} rows, {self.windows} windows) | {rate:,.0f} tok/s now, "
                    f"{(self.tokens - tok_at_start) / (now - run_start):,.0f} avg | fwd {fwd_s:.0f}s acc {acc_s:.0f}s "
                    f"| gpu {torch.cuda.max_memory_allocated() / 1e9:.0f} GB peak")
                self._event(kind="progress", tokens=self.tokens, rows=self.rows, rate_now=rate,
                            rate_avg=(self.tokens - tok_at_start) / (now - run_start), fwd_s=fwd_s, acc_s=acc_s)
                last_log, tok_at_log = now, self.tokens
            if hit_snap:
                snap = pending.pop(0)
                self.elapsed += time.time() - run_start
                run_start, tok_at_start = time.time(), self.tokens
                self.snapshot(snap)
                last_ckpt = time.time()
                if not pending and not a.continue_after_snapshots and not a.max_tokens:
                    break
            elif a.ckpt_minutes and now - last_ckpt > 60 * a.ckpt_minutes:
                flush()
                self.elapsed += time.time() - run_start
                run_start, tok_at_start = time.time(), self.tokens
                self.checkpoint(None)
                last_ckpt = time.time()
            if a.max_tokens and self.tokens >= a.max_tokens:
                break
        flush()
        self.elapsed += time.time() - run_start
        if self.acc_k is None:
            raise SystemExit("no rows were accumulated")
        if self.tokens > self.snap_tokens and (exhausted or a.max_tokens):
            self.snapshot(self.tokens)  # final snapshot (stream end / max tokens)
        log(f"done: {self.tokens:,} tokens, {self.rows:,} rows in {self.elapsed:.0f}s "
            f"({self.tokens / max(self.elapsed, 1e-9):,.0f} tok/s incl. snapshots)")

    def snapshot(self, snap: int) -> None:
        import torch

        log(f"SNAPSHOT {snap:,} (actual {self.tokens:,} tokens, {self.rows:,} rows)")
        t0 = time.time()
        if self.args.keep_moments != "none" or self.args.ckpt_minutes:
            self.checkpoint(snap)
        t1 = time.time()
        timings = solve_all(self.acc_k, self.acc_v, self.rungs, self.out, str(snap), {**self._meta(), "snapshot": snap})
        self.done_snaps.append(snap)
        self.snap_tokens = self.tokens
        self._write_state()
        rec = {"kind": "snapshot", "snapshot": snap, "tokens": self.tokens, "rows": self.rows,
               "moments_s": round(t1 - t0, 1), "solve_s": round(time.time() - t1, 1), "rungs": timings,
               "elapsed_s": self.elapsed, "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9}
        self._event(**rec)
        (self.out / f"snapshot_{snap}.json").write_text(json.dumps(rec, indent=1))


def cmd_fit(args: argparse.Namespace) -> None:
    n_in = sum(bool(x) for x in (args.stream, args.ids, args.from_run_config, args.contexts))
    if n_in != 1:
        raise SystemExit("give exactly one of --stream / --ids / --from-run-config / --contexts")
    if args.stream and not args.doc_tokens:
        raise SystemExit("--stream needs --doc-tokens")
    args.stats_device = args.stats_device or args.device
    Fitter(args).run()


# ============================================================================================ other commands
def cmd_tokens(args: argparse.Namespace) -> None:
    from kvt import basecache

    docs = run_config_docs(args.from_run_config) if args.from_run_config else context_docs(args.contexts)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_name(out.name + ".part"), "w") as f:
        for d in docs:
            f.write(json.dumps({"ids": d}) + "\n")
    os.replace(out.with_name(out.name + ".part"), out)
    meta = {"docs": len(docs), "tokens": sum(map(len, docs)), "train_tokens_sha": basecache.tokens_digest(docs, []),
            "source": args.from_run_config or args.contexts}
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=1))
    log(f"-> {out}: {meta}")


def cmd_solve(args: argparse.Namespace) -> None:
    acc_k, acc_v, meta = load_moments(args.moments, args.device)
    tag = args.tag or str(meta.get("tokens"))
    solve_all(acc_k, acc_v, parse_rungs(args.rungs), Path(args.out), tag, {**meta, "resolved_from": args.moments})


def compare_artifacts(a_path: str, b_path: str) -> dict[str, float]:
    """max over tensors of max|a - b| / max|b| (weights), and the global relative Frobenius difference."""
    from safetensors import safe_open

    worst, num, den, worst_name = 0.0, 0.0, 0.0, ""
    with safe_open(a_path, "pt") as fa, safe_open(b_path, "pt") as fb:
        ka, kb = set(fa.keys()), set(fb.keys())
        if ka != kb:
            raise ValueError(f"tensor names differ: {sorted(ka ^ kb)[:5]}")
        for name in sorted(ka):
            x, y = fa.get_tensor(name).double(), fb.get_tensor(name).double()
            d = (x - y).abs().max().item()
            scale = y.abs().max().item()
            num += (x - y).square().sum().item()
            den += y.square().sum().item()
            if name.endswith(".weights") and scale > 0 and d / scale > worst:
                worst, worst_name = d / scale, name
    return {"max_rel_weight_diff": worst, "worst_tensor": worst_name, "rel_frobenius": (num / max(den, 1e-300)) ** .5}


def cmd_compare(args: argparse.Namespace) -> None:
    from kvt.mapper import load_mapper_artifact

    res = compare_artifacts(args.a, args.b)
    la = [(m.target_layer, m.source_layers) for m in load_mapper_artifact(args.a).layer_maps]
    lb = [(m.target_layer, m.source_layers) for m in load_mapper_artifact(args.b).layer_maps]
    res["same_source_layers"] = la == lb
    print(json.dumps(res, indent=1))


def cmd_r2(args: argparse.Namespace) -> None:
    """Mean centred K/V R^2 of each map vs 8B native on the first N eval contexts (tools/why_long_output.py kvrecon
    protocol: kvt.arm.bridge_cache, keys RoPE-free via 8B's RoPE, token 0 excluded, R^2 per (layer, head), mean over
    layers x heads per item, then mean over items)."""
    import numpy as np
    import torch

    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401
    from kvt.mapper import load_mapper_artifact
    from why_long_output import Models, bridged, kv_metrics, native_prefix

    m = Models(args.device)
    b = R.REASON_BENCHES[args.bench]
    items = b.load()[:args.n]
    arts = {Path(p).stem: load_mapper_artifact(p, device=args.device) for p in args.maps}
    res: dict[str, dict[str, list[float]]] = {k: {"k": [], "v": []} for k in arts}
    for j, it in enumerate(items):
        ids, split = R.build_ids(m.tok, it, thinking=b.thinking)
        ctx = ids[:split]
        pos = torch.arange(split, device=m.device)
        content = lambda c: [(m.trope.strip_keys(k.to(m.device), pos)[0, :, 1:].float(),  # noqa: E731
                              v.to(m.device)[0, :, 1:].float()) for k, v in c]
        nat = content(native_prefix(m, ctx))
        for lab, art in arts.items():
            mp = content(bridged(m, art, ctx))
            for kind, idx in (("k", 0), ("v", 1)):
                r2 = torch.stack([kv_metrics(mp[l][idx], nat[l][idx])["r2"] for l in range(len(nat))])
                res[lab][kind].append(float(r2.mean()))
            del mp
        del nat
        torch.cuda.empty_cache()
        if (j + 1) % 10 == 0:
            log(f"r2 {args.bench}: {j + 1}/{len(items)}")
    summary = {lab: {"K_r2": float(np.mean(v["k"])), "V_r2": float(np.mean(v["v"])), "n": len(v["k"])}
               for lab, v in res.items()}
    for lab, s in summary.items():
        print(f"{args.bench} n={s['n']}  {lab:40s}  K R2 {s['K_r2']:.4f}  V R2 {s['V_r2']:.4f}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"summary": summary, "per_item": res}, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--stream")
    f.add_argument("--ids")
    f.add_argument("--from-run-config")
    f.add_argument("--contexts", help="deveval[:N] | zebralogic[:N] (diagnostic in-sample ceiling only)")
    f.add_argument("--stride", type=int, required=True)
    f.add_argument("--snapshots", default="", help="comma list of token counts (e.g. 650000,6500000,65000000)")
    f.add_argument("--max-tokens", type=int, default=0)
    f.add_argument("--doc-tokens", type=int, default=4096, help="--stream only: window length")
    f.add_argument("--min-window", type=int, default=1024, help="--stream only: shortest window kept")
    f.add_argument("--long-docs", choices=("split", "truncate"), default="split")
    f.add_argument("--skip-first", type=int, default=0, help="drop captured rows at token positions < N per window")
    f.add_argument("--rungs", default=DEFAULT_RUNGS)
    f.add_argument("--out", required=True)
    f.add_argument("--device", default="cuda:0")
    f.add_argument("--stats-device", default="")
    f.add_argument("--dtype", default="bfloat16")
    f.add_argument("--chunk-rows", type=int, default=4096)
    f.add_argument("--keep-moments", choices=("all", "latest", "none"), default="all")
    f.add_argument("--ckpt-minutes", type=float, default=45.0, help="rolling moments checkpoint (0 = off)")
    f.add_argument("--log-every", type=float, default=60.0)
    f.add_argument("--continue-after-snapshots", action="store_true")
    f.add_argument("--no-resume", action="store_true")
    f.set_defaults(fn=cmd_fit)
    t = sub.add_parser("tokens")
    t.add_argument("--from-run-config")
    t.add_argument("--contexts")
    t.add_argument("--out", required=True)
    t.set_defaults(fn=cmd_tokens)
    s = sub.add_parser("solve")
    s.add_argument("--moments", required=True)
    s.add_argument("--rungs", default=DEFAULT_RUNGS)
    s.add_argument("--out", required=True)
    s.add_argument("--tag", default="")
    s.add_argument("--device", default="cuda:0")
    s.set_defaults(fn=cmd_solve)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.set_defaults(fn=cmd_compare)
    r = sub.add_parser("r2")
    r.add_argument("--bench", required=True)
    r.add_argument("--n", type=int, default=50)
    r.add_argument("--maps", nargs="+", required=True)
    r.add_argument("--out", default="")
    r.add_argument("--device", default="cuda:0")
    r.set_defaults(fn=cmd_r2)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
