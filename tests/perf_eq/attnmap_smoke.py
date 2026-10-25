"""Smoke of the round-5 stage-2 objective / adapter knobs on top of sup1k_tok (branch attnmap-r5). Not a pytest file.

``sup1k_tok_attn`` adds ``stage2.loss.terms.attn_map`` (layer_every 4: Qwen3-8B layers 3, 7, ..., 35 = 9 layers);
``sup1k_tok_mlp`` swaps ``stage2.adapter`` lowrank -> mlp (hidden 16). On ``--n`` examples (default 2) at the
recipe's longest shape (prefix 8192 = prompt_cap, continuation 1024) through the real stage-2 code
(``PairObjective``, ``TrainableMap``) it prints JSON lines:

1. ``step0``: per example the KL term and the attn_map term (weight 1) of the UNTRAINED adapter (= the stage-1 map),
   and the W rule: ``W = 0.5 * mean KL / mean attn_map`` rounded to 2 significant digits (the weighted term is half
   the KL at step 0);
2. ``time``: seconds of one example's forward + backward (one example per forward: the per-layer trace is never
   packed) for the KL-only objective (teacher memo warm, as the pipeline's disk memo makes it) and the KL + W attn_map
   objective (the teacher's traced forward runs every visit), the peak memory above the loaded models (CUDA), the
   plan's estimate (``Footprint.example`` + ``trace_bytes``) and the s/step at eff_batch 8 (8 such examples: an
   upper bound, real prompts are 1k-8k);
3. ``mlp``: the mlp adapter (hidden 16, gelu_erf, init_std 0.02) at init == the base map (its step-0 KL == the
   lowrank's), and its KL-only forward + backward time and memory;
4. ``PASS`` / ``FAIL``: finite terms, no OOM, mlp step 0 == lowrank step 0 (rel 1e-3), attn s/step <= 12 (4x the
   current ~3 s/step; CUDA only).

GPU (the real pair, ONE free GPU, ~45-60 GB at 8k; the s1_tok stage-1 map = sup1k_tok's stage-1 base, read only)::

    source /root/kvc/scripts/env.sh; cd /root/kvc_attnmap-r5
    CUDA_VISIBLE_DEVICES=<free gpu> HF_HUB_CACHE=/dev/shm/hf-hub KVT_HOT=/dev/shm/kvt-attnsmoke \\
      KVT_DURABLE=/dev/shm/kvt-attnsmoke-dur $UV_PROJECT_ENVIRONMENT/bin/python tests/perf_eq/attnmap_smoke.py \\
      --base /root/kvt/maps/qwen3-1.7b__qwen3-8b/d71811be55fe0340/map.safetensors

``--device cpu --step0-only``: the step-0 terms and W of the real pair on the CPU (no timing). ``--examples-npz``
reads real stage-2 examples (``kvt.fit`` examples file) instead of the repo-markdown text; the longest ``--n`` train
prefixes are used.

CPU tiny (the same code paths on a tiny fp32 Qwen3 pair with token features; no GPU, no weights)::

    CUDA_VISIBLE_DEVICES= .venv/bin/python tests/perf_eq/attnmap_smoke.py --tiny
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import torch

from kvt.config.schema import AttnMapTerm, KLTerm, LossConfig, LowRankAdapter, MlpAdapter
from kvt.data.base import Example
from kvt.maps import tokfeat
from kvt.maps.trainable import TrainableMap
from kvt.train.batching import PairObjective, Stage2Speed, footprint, per_layer_layers, trace_bytes
from kvt.train.loss_terms import LOSS_TERMS
from kvt.train.teacher import TeacherCache

GiB = 2 ** 30
KIND = "embed_t_tm1"
EFF_BATCH = 8
CURRENT_S_PER_STEP = 3.0     # sup1k_tok's stage-2 median s/step (round-4 fit logs, 3.22)
LOWRANK = LowRankAdapter(rank=16, init_std=0.02, alpha=None, train_means=False)
MLP = MlpAdapter(hidden=16, activation="gelu_erf", init_std=0.02, train_means=False)


def sig2(x: float) -> float:
    return float(f"{x:.2g}")


def loss_config(attn: float | None, layer_every: int) -> LossConfig:
    terms: dict[str, object] = {"kl": KLTerm(weight=1.0, divergence="forward", teacher_topk=None)}
    if attn is not None:
        terms["attn_map"] = AttnMapTerm(weight=attn, layer_every=layer_every)
    return LossConfig(terms=terms, reduce="example_mean")


# ------------------------------------------------------------------------------------------------- inputs
def text_examples(tok, n: int, prefix: int, cont: int) -> list[Example]:  # noqa: ANN001
    """``n`` examples of ``prefix`` + ``cont`` consecutive tokens of the repo's own markdown (real text, no data)."""
    text = "\n\n".join(p.read_text() for p in sorted(Path(".").glob("*.md")) + sorted(Path("docs").glob("*.md"))
                       + sorted(Path("reports").glob("*.md")))
    ids = tok.encode(text, add_special_tokens=False)
    need = n * (prefix + cont)
    if len(ids) < need:
        raise SystemExit(f"only {len(ids)} tokens of text for {n} x {prefix + cont}")
    out = []
    for i in range(n):
        seq = ids[i * (prefix + cont):(i + 1) * (prefix + cont)]
        out.append(Example(id=f"md{i}", prefix=tuple(seq[:prefix]), cont=tuple(seq[prefix:]), thinking=None,
                           group=f"md{i}"))
    return out


def npz_examples(path: str, n: int) -> list[Example]:
    import io

    import numpy as np

    from kvt.fit import _read_examples

    data = _read_examples(np.load(io.BytesIO(Path(path).read_bytes())))
    lens = sorted(len(e.prefix) for e in data.train)
    print(json.dumps({"examples_npz": path, "n_train": len(data.train), "prefix_mean": round(sum(lens) / len(lens)),
                      "prefix_p50": lens[len(lens) // 2], "prefix_max": lens[-1]}), flush=True)
    return sorted(data.train, key=lambda e: -len(e.prefix))[:n]


def real_pair(args: argparse.Namespace):  # noqa: ANN201
    """Qwen3-1.7B -> Qwen3-8B on ``--device`` (the receiver in train mode, the source with sup1k_tok's token features)
    and the stored stage-1 map ``--base`` (read only)."""
    from kvt.config.load import load_model
    from kvt.config.schema import SpeedConfig
    from kvt.maps.artifact import SlotMap
    from kvt.models import registry
    from kvt.models.base import Placement

    if not args.base:
        raise SystemExit("--base <stage-1 map with token features> is required for the real pair")
    speed = SpeedConfig()
    src = registry.load(load_model("qwen3-1.7b"), Placement((args.device,)), speed=speed)
    tgt = registry.load(load_model("qwen3-8b"), Placement((args.device,)), train=True, speed=speed)
    tokfeat.enable(src, KIND)
    base = SlotMap.load(Path(args.base))
    if tokfeat.map_kind(base) != KIND:
        raise SystemExit(f"the base map reads token features {tokfeat.map_kind(base)!r}, not {KIND!r}")
    exs = npz_examples(args.examples_npz, args.n) if args.examples_npz else \
        text_examples(tgt.tok, args.n, args.prefix, args.cont)
    return src, tgt, base.to(tgt.input_device), exs


def tiny_pair(args: argparse.Namespace):  # noqa: ANN201
    from tests.stage2.conftest import toy_examples, toy_map
    from tests.stage2.test_attn_map_r5 import tiny_qwen3, with_tokens

    src, tgt = tiny_qwen3(Path(tempfile.mkdtemp(prefix="attnsmoke-")))
    hidden = int(tokfeat.table(src).shape[1])
    tokfeat.enable(src, KIND)
    base = with_tokens(toy_map(src, tgt, centered=False), hidden)
    exs = list(toy_examples(args.n, seed=11, vocab=97, prefix=(40, 48), cont=(16, 16)))
    return src, tgt, base, exs


# ------------------------------------------------------------------------------------------------- measures
def terms(obj: PairObjective, tm: TrainableMap, ex: Example, cfg: LossConfig) -> dict[str, float]:
    """Each term's value (weight 1) of ``ex`` under ``cfg``'s terms (no grad), as ``PairObjective.losses`` builds them."""
    with torch.no_grad():
        hidden, t_tr = obj._teacher_forward(ex, cfg)
        teacher = obj._pack_teacher(ex, hidden)
        student, s_tr = obj.student([ex], tm, map_dtype=None, heldout=False, cfg=cfg)
        student.trace, teacher.trace = obj._pack_traces(ex, s_tr, t_tr)
        return {k: float(LOSS_TERMS[k].fn(t, student, teacher)[0]) for k, t in cfg.terms.items()}


def sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def timed(obj: PairObjective, tm: TrainableMap, ex: Example, cfg: LossConfig, dev: torch.device,
          reps: int) -> dict[str, object]:
    """Best-of-``reps`` seconds of one forward + backward (after a warm call that also fills the teacher memo) and the
    peak memory above the allocation at entry (CUDA)."""
    def once() -> None:
        tm.zero_grad(set_to_none=True)
        obj.losses([ex], tm, cfg).sum().backward()

    try:
        once()
        sync(dev)
        if dev.type == "cuda":
            base = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
        best = math.inf
        for _ in range(reps):
            sync(dev)
            t0 = time.perf_counter()
            once()
            sync(dev)
            best = min(best, time.perf_counter() - t0)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"s": "OOM", "peak_gib": "OOM"}
    peak = round((torch.cuda.max_memory_allocated(dev) - base) / GiB, 2) if dev.type == "cuda" else None
    return {"s": round(best, 3), "peak_gib": peak}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true", help="CPU tiny Qwen3 pair (no weights)")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--prefix", type=int, default=8192)
    ap.add_argument("--cont", type=int, default=1024)
    ap.add_argument("--layer-every", type=int, default=4)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--base", default=None, help="a stored stage-1 map with token features (read only)")
    ap.add_argument("--examples-npz", default=None, help="kvt.fit examples file (read only)")
    ap.add_argument("--device", default="cuda:0", help="real pair: cuda:0 (one free GPU) or cpu")
    ap.add_argument("--step0-only", action="store_true", help="only the step-0 terms and W (e.g. the real pair on CPU)")
    args = ap.parse_args()
    if args.tiny:
        args.layer_every = min(args.layer_every, 2)
    src, tgt, base, exs = (tiny_pair if args.tiny else real_pair)(args)
    dev = torch.device(tgt.input_device)
    slots = [s.name for s in tgt.cache.slots if s.trainable and s.name in base.target_slots()]
    speed = Stage2Speed(recompute=False, src_cache_bytes=0)
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=8.0, host_gb=8.0, disk_dir=None, device=dev),
                        teacher_topk=None, speed=speed, device=dev, memo_train=True)
    n_layers = tgt.cache.n_layers
    traced_layers = per_layer_layers(n_layers, args.layer_every)
    torch.manual_seed(0)
    lowrank = TrainableMap(base, LOWRANK, slots, device=dev)
    probe = loss_config(1.0, args.layer_every)
    fp = footprint(src, tgt, probe=True)
    extra = trace_bytes(tgt, probe)
    assert extra is not None
    print(json.dumps({"pair": f"{src.spec.name} -> {tgt.spec.name}", "device": str(dev),
                      "token_features": tokfeat.kind_of(src), "traced_layers": list(traced_layers),
                      "examples": [[len(e.prefix), len(e.cont)] for e in exs]}), flush=True)

    # 1. step 0 and the W rule
    rows = [terms(obj, lowrank, e, probe) for e in exs]
    kl0 = sum(r["kl"] for r in rows) / len(rows)
    at0 = sum(r["attn_map"] for r in rows) / len(rows)
    W = sig2(0.5 * kl0 / at0) if at0 > 0 else float("nan")
    print(json.dumps({"step0": [{k: round(v, 5) for k, v in r.items()} for r in rows], "kl_mean": round(kl0, 5),
                      "attn_map_mean": round(at0, 5), "W_rule": "0.5 * KL / attn_map at step 0", "W": W}), flush=True)
    est = {f"{len(e.prefix)}+{len(e.cont)}": {"footprint_gib": round(fp.example(e, recompute=False) / GiB, 2),
                                             "trace_extra_gib": round(extra(e) / GiB, 2)} for e in exs}
    print(json.dumps({"plan_estimate": est}), flush=True)
    if args.step0_only:
        return

    # 2. time + memory: KL only vs KL + W attn_map
    out: dict[str, dict[str, object]] = {}
    for name, cfg in (("kl", loss_config(None, args.layer_every)), ("kl+attn", loss_config(W, args.layer_every))):
        per = [timed(obj, lowrank, e, cfg, dev, args.reps) for e in exs]
        est = [round((fp.example(e, recompute=False) + (extra(e) if name != "kl" else 0)) / GiB, 2) for e in exs]
        secs = [p["s"] for p in per if isinstance(p["s"], float)]
        out[name] = {"per_example": per, "plan_estimate_gib": est,
                     "s_per_step_at_eff_batch_8": round(EFF_BATCH * max(secs), 2) if len(secs) == len(per) else "OOM"}
        print(json.dumps({"time": name, **out[name]}), flush=True)

    # 3. mlp adapter: step 0 == the base map; KL-only time + memory
    torch.manual_seed(0)
    mlp = TrainableMap(base, MLP, slots, device=dev)
    kl_cfg = loss_config(None, args.layer_every)
    mrows = [terms(obj, mlp, e, kl_cfg)["kl"] for e in exs]
    mlp_eq = max(abs(a - r["kl"]) / max(r["kl"], 1e-9) for a, r in zip(mrows, rows, strict=True))
    mt = [timed(obj, mlp, e, kl_cfg, dev, args.reps) for e in exs]
    n_lr = sum(p.numel() for p in lowrank.parameters() if p.requires_grad)
    n_mlp = sum(p.numel() for p in mlp.parameters() if p.requires_grad)
    print(json.dumps({"mlp": {"step0_kl": [round(v, 5) for v in mrows], "max_rel_vs_lowrank_step0": f"{mlp_eq:.2e}",
                              "per_example": mt, "params": n_mlp, "lowrank_params": n_lr}}), flush=True)

    # 4. verdict
    finite = all(math.isfinite(v) for r in rows for v in r.values()) and math.isfinite(W)
    no_oom = all(p["s"] != "OOM" for o in out.values() for p in o["per_example"]) and all(p["s"] != "OOM" for p in mt)
    s_attn = out["kl+attn"]["s_per_step_at_eff_batch_8"]
    fast = dev.type != "cuda" or (isinstance(s_attn, float) and s_attn <= 4 * CURRENT_S_PER_STEP)
    ok = finite and no_oom and mlp_eq < 1e-3 and fast
    print(json.dumps({"finite": finite, "no_oom": no_oom, "mlp_step0_equal": mlp_eq < 1e-3,
                      "attn_s_per_step": s_attn, "kill_above_s_per_step": 4 * CURRENT_S_PER_STEP,
                      "W": W, "verdict": "PASS" if ok else "FAIL"}), flush=True)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
