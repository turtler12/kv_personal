"""fixmaps-gemma round 1 GPU smoke: the stage-2 ``attn_out`` term on the Gemma-4-31B's 10 global layers.

Real pair Gemma-4-E4B -> Gemma-4-31B on ONE GPU, loaded as ``kvt.fit`` loads it (token features, type bands), the
recipe's real stage-2 examples (the ``--n`` longest train prefixes), the real stage-2 code (``PairObjective``,
``TrainableMap``) on a stored base map (``--base``, read only; untrained adapter = the base). Prints JSON lines:

1. ``layers``: the traced layers of the recipe's per-layer term vs the receiver's full-attention layers;
2. ``step0``: per example KL and attn_out (weight 1) and the W rule ``W = 1.0 x mean KL / mean attn_out`` (2 sig.);
3. ``time``: one example's forward + backward, KL only (teacher memo warm) vs KL + W attn_out (traced teacher forward
   every visit), peak memory above the loaded models, and s/step at eff_batch 8 (8 x the longest example: an upper
   bound) -- on ONE GPU; TP 2 splits the receiver's work over two;
4. ``PASS`` / ``FAIL``: finite terms, traced layers == global layers, no OOM.

    CUDA_VISIBLE_DEVICES=3 python scripts/fixg_r1_smoke.py \\
        --base /root/kvt/maps/gemma-4-e4b__gemma-4-31b/b8437603d47f1de5/map.safetensors
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import torch

PAIR = "gemma-4-e4b__gemma-4-31b"
MAP = "sup1k_tad_nu4_p128_tok_aoutg"
GiB = 2 ** 30
EFF_BATCH = 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--heldout", action="store_true", help="the --n longest HELD-OUT examples, terms only (no timing)")
    ap.add_argument("--maps", default="", help="terms only: comma list of name=map.safetensors to score (no timing)")
    a = ap.parse_args()

    from kvt.config.schema import LossConfig, SpeedConfig
    from kvt.fit import Models, config_context, fit_inputs, stage2_data
    from kvt.maps.artifact import SlotMap
    from kvt.maps.trainable import TrainableMap
    from kvt.train.batching import PairObjective, Stage2Speed, per_layer_layers
    from kvt.train.loss_terms import LOSS_TERMS
    from kvt.train.teacher import TeacherCache

    ctx = config_context((PAIR,), (MAP,))
    fi = fit_inputs(ctx, PAIR, MAP)
    m = fi.method
    loss: LossConfig = m.stage2.loss
    print(json.dumps({"run_key": fi.run_key, "stats_key": fi.stats_key, "stage1_key": fi.stage1_key,
                      "terms": {k: str(v) for k, v in loss.terms.items()}}), flush=True)
    data = stage2_data(fi)
    exs = sorted(data.heldout if a.heldout else data.train, key=lambda e: -len(e.prefix))[:a.n]
    t0 = time.time()
    src, tgt = Models(fi, SpeedConfig(), train=True, devices=("cuda:0",))()
    dev = torch.device(tgt.input_device)
    print(json.dumps({"loaded_s": round(time.time() - t0), "examples": [[len(e.prefix), len(e.cont)] for e in exs],
                      "alloc_gib": round(torch.cuda.memory_allocated(dev) / GiB, 1)}), flush=True)

    every = loss.terms["attn_out"].layer_every
    traced = list(per_layer_layers(tgt.cache.n_layers, every))
    full = sorted(tgt.lay.full)
    print(json.dumps({"layers": {"traced": traced, "full_attention": full, "equal": traced == full}}), flush=True)

    if a.maps:
        return score_maps(a, src, tgt, dev, exs, unit := replace(loss, terms={k: replace(t, weight=1.0)
                                                                              for k, t in loss.terms.items()}), m)
    base = SlotMap.load(Path(a.base)).to("cpu")
    slots = [s.name for s in tgt.cache.slots if s.trainable and s.name in base.target_slots()]
    torch.manual_seed(0)
    tm = TrainableMap(base, m.stage2.adapter, slots, device=dev, tp=None)
    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=8.0, host_gb=8.0, disk_dir=None, device=dev),
                        teacher_topk=None, speed=Stage2Speed(recompute=False, src_cache_bytes=0), device=dev,
                        memo_train=True)
    unit = replace(loss, terms={k: replace(t, weight=1.0) for k, t in loss.terms.items()})
    kl_only = replace(loss, terms={"kl": loss.terms["kl"]})

    rows = []
    for e in exs:
        with torch.no_grad():
            hidden, t_tr = obj._teacher_forward(e, unit)
            teacher = obj._pack_teacher(e, hidden)
            student, s_tr = obj.student([e], tm, map_dtype=None, heldout=False, cfg=unit)
            student.trace, teacher.trace = obj._pack_traces(e, s_tr, t_tr)
            r = {k: float(LOSS_TERMS[k].fn(t, student, teacher)[0]) for k, t in unit.terms.items()}
            per = {i: float(LOSS_TERMS["attn_out"].fn(replace(unit.terms["attn_out"], layer_every=1),
                                                      _only(student, i), _only(teacher, i))[0])
                   for i in sorted(s_tr.attn_out)}
            r["per_layer"] = {str(i): round(v, 4) for i, v in per.items()}
            r["shapes"] = list(next(iter(s_tr.attn_out.values())).shape)
        rows.append(r)
        print(json.dumps({"example": [len(e.prefix), len(e.cont)], **{k: (round(v, 5) if isinstance(v, float) else v)
                                                                       for k, v in r.items()}}), flush=True)
        del hidden, t_tr, teacher, student, s_tr
        torch.cuda.empty_cache()
    kl0 = sum(r["kl"] for r in rows) / len(rows)
    ao0 = sum(r["attn_out"] for r in rows) / len(rows)
    W = float(f"{kl0 / ao0:.2g}") if ao0 > 0 else float("nan")
    print(json.dumps({"step0": {"kl_mean": round(kl0, 5), "attn_out_mean": round(ao0, 5),
                                "W_rule": "1.0 x mean KL / mean attn_out at step 0", "W": W}}), flush=True)

    weighted = replace(loss, terms={**loss.terms, "attn_out": replace(loss.terms["attn_out"], weight=W)})
    out = {}
    for name, cfg in (("kl", kl_only), ("kl+aout", weighted)):
        per_ex = []
        for e in exs:
            try:
                def once() -> None:
                    tm.zero_grad(set_to_none=True)
                    obj.losses([e], tm, cfg).sum().backward()
                once()
                torch.cuda.synchronize(dev)
                base_alloc = torch.cuda.memory_allocated(dev)
                torch.cuda.reset_peak_memory_stats(dev)
                best = math.inf
                for _ in range(a.reps):
                    t1 = time.perf_counter()
                    once()
                    torch.cuda.synchronize(dev)
                    best = min(best, time.perf_counter() - t1)
                per_ex.append({"s": round(best, 2),
                               "peak_gib": round((torch.cuda.max_memory_allocated(dev) - base_alloc) / GiB, 1)})
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                per_ex.append({"s": "OOM", "peak_gib": "OOM"})
        secs = [p["s"] for p in per_ex if isinstance(p["s"], float)]
        out[name] = {"per_example": per_ex,
                     "s_per_step_eff8_upper": round(EFF_BATCH * max(secs), 1) if len(secs) == len(per_ex) else "OOM"}
        print(json.dumps({"time": name, **out[name]}), flush=True)
    finite = all(math.isfinite(r["kl"]) and math.isfinite(r["attn_out"]) for r in rows) and math.isfinite(W)
    no_oom = all(p["s"] != "OOM" for o in out.values() for p in o["per_example"])
    ok = finite and no_oom and traced == full
    print(json.dumps({"finite": finite, "no_oom": no_oom, "layers_ok": traced == full, "W": W,
                      "verdict": "PASS" if ok else "FAIL"}), flush=True)
    return 0 if ok else 1


def score_maps(a, src, tgt, dev, exs, unit, m) -> int:  # noqa: ANN001
    """Per map: the KL and attn_out (weight 1) of each example, untrained adapter = the map itself."""
    from kvt.maps.artifact import SlotMap
    from kvt.maps.trainable import TrainableMap
    from kvt.train.batching import PairObjective, Stage2Speed
    from kvt.train.loss_terms import LOSS_TERMS
    from kvt.train.teacher import TeacherCache

    obj = PairObjective(src, tgt, TeacherCache(gpu_gb=8.0, host_gb=8.0, disk_dir=None, device=dev),
                        teacher_topk=None, speed=Stage2Speed(recompute=False, src_cache_bytes=0), device=dev,
                        memo_train=True)
    for spec in a.maps.split(","):
        name, path = spec.split("=", 1)
        base = SlotMap.load(Path(path)).to("cpu")
        slots = [s.name for s in tgt.cache.slots if s.trainable and s.name in base.target_slots()]
        torch.manual_seed(0)
        tm = TrainableMap(base, m.stage2.adapter, slots, device=dev, tp=None)
        rows = []
        for e in exs:
            with torch.no_grad():
                hidden, t_tr = obj._teacher_forward(e, unit)
                teacher = obj._pack_teacher(e, hidden)
                student, s_tr = obj.student([e], tm, map_dtype=None, heldout=False, cfg=unit)
                student.trace, teacher.trace = obj._pack_traces(e, s_tr, t_tr)
                r = {k: float(LOSS_TERMS[k].fn(t, student, teacher)[0]) for k, t in unit.terms.items()}
                r["per_layer"] = {str(i): round(float(LOSS_TERMS["attn_out"].fn(
                    replace(unit.terms["attn_out"], layer_every=1), _only(student, i), _only(teacher, i))[0]), 4)
                    for i in sorted(s_tr.attn_out)}
            rows.append(r)
            del hidden, t_tr, teacher, student, s_tr
            torch.cuda.empty_cache()
        print(json.dumps({"map": name, "examples": [[len(e.prefix), len(e.cont)] for e in exs],
                          "kl_mean": round(sum(r["kl"] for r in rows) / len(rows), 5),
                          "attn_out_mean": round(sum(r["attn_out"] for r in rows) / len(rows), 5),
                          "kl": [round(r["kl"], 4) for r in rows], "attn_out": [round(r["attn_out"], 4) for r in rows],
                          "per_layer_mean": {k: round(sum(r["per_layer"][k] for r in rows) / len(rows), 4)
                                             for k in rows[0]["per_layer"]}}), flush=True)
        del tm
    return 0


def _only(side, i: int):  # noqa: ANN001, ANN202
    """A copy of a Student/TeacherOut whose trace holds layer ``i`` alone (per-layer attn_out values)."""
    from kvt.models.base import PerLayerTrace

    return replace(side, trace=PerLayerTrace(attn_out={i: side.trace.attn_out[i]}))


if __name__ == "__main__":
    raise SystemExit(main())
