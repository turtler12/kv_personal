"""copykl checks on the pod (not a pytest file; prints JSON lines). Three modes:

* ``rows <examples-*.npz> ...`` (CPU): per cached stage-2 example set (``kvt.fit`` hot tokcache), its prompt set and
  the copy-row fraction of the supervised rows (``loss_terms.copy_rows``) over the first 50 train examples, at
  copy_ngram 1 / 2 / 3 / 4 / 6 / 8, and per family (example id prefix).
* ``smoke <examples-*.npz> [n_examples] [steps]`` (one GPU): Qwen3 1.7B -> 8B on a 2-doc synthetic stage-1 base (as
  ``stage2_r4_gpu_check.py``), ``n`` real examples (default 4) from the set: ``steps`` optimizer steps (AdamW, the
  recipe's lr, every example per step, packed as the planner packs) with copy_weight 0 and 20, the two runs'
  steps interleaved so drift hits both alike; the median s/step of each, losses, the copy-row fraction and the held-out
  KL of the examples unweighted vs copy-weighted.
* ``gains <moments.safetensors>`` (CPU, read-only): the sup1k stage-1 solve with ``k_gain = "variance"`` on the real
  moments; the per-(layer, head) gain distribution.
"""

from __future__ import annotations

import io
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

PAIR = "qwen3-1.7b__qwen3-8b"


def _read(path: str):  # noqa: ANN202
    from kvt.fit import _read_examples

    return _read_examples(np.load(io.BytesIO(Path(path).read_bytes())))


def rows(paths: list[str]) -> None:
    from kvt.train.loss_terms import copy_rows

    for p in paths:
        data = _read(p)
        exs = list(data.train[:50])
        out: dict[str, object] = {"file": Path(p).name, "prompt_set": data.notes.get("prompt_set"),
                                  "n_examples": len(exs),
                                  "mapped": "context" if any(e.loss_rows is not None for e in exs) else
                                  "context+instruction (every row supervised)",
                                  "prefix_tokens_median": statistics.median(len(e.prefix) for e in exs)}
        for k in (1, 2, 3, 4, 6, 8):
            flags = [f for e in exs for f, m in zip(copy_rows(e.prefix, e.cont, k), e.mask, strict=True) if m]
            out[f"copy_frac_n{k}"] = round(sum(flags) / len(flags), 4)
        fam: dict[str, list[bool]] = {}
        for e in data.train:
            f = e.id.split("-")[0].split(":")[0]
            fam.setdefault(f, [])
            if len(fam[f]) < 50 * 1024:
                fam[f].extend(x for x, m in zip(copy_rows(e.prefix, e.cont, 2), e.mask, strict=True) if m)
        out["copy_frac_n2_by_family"] = {f: round(sum(v) / len(v), 4) for f, v in sorted(fam.items()) if v}
        t0 = time.perf_counter()
        for e in data.train[:50]:
            copy_rows(e.prefix, e.cont, 2)
        out["copy_rows_ms_per_example"] = round((time.perf_counter() - t0) * 1000 / 50, 2)
        print(json.dumps(out), flush=True)


def smoke(path: str, n: int, steps: int) -> None:
    from dataclasses import replace

    from kvt.config.load import load_pair
    from kvt.maps.trainable import TrainableMap
    from kvt.perf import Perf
    from kvt.train.batching import PairObjective, resolve_speed
    from kvt.train.loss_terms import kl_copy, reduce_weights
    from kvt.train.teacher import TeacherCache

    data = _read(path)
    exs = sorted(data.train[:200], key=lambda e: len(e.prefix))[100:100 + n]       # mid-length real rows
    pf = Perf(load_pair(PAIR, maps=("sup1k_copykl",)), "sup1k_copykl", 2)
    pf.stage1(2, context_len=2048)
    s2 = pf.method.stage2
    weight, ngram = kl_copy(s2.loss)
    assert weight == 20.0 and ngram == 2, (weight, ngram)
    src, tgt = pf.src, pf.tgt
    dev = tgt.input_device
    slots = [s.name for s in tgt.cache.slots if s.trainable and s.name in pf.base.target_slots()]
    speed = resolve_speed(pf.speed, src=src, tgt=tgt, train=exs, heldout=exs, device=dev)
    memo = TeacherCache(gpu_gb=2, host_gb=8, disk_dir=None, device=dev)
    runs = {}
    for cw in (0.0, weight):
        torch.manual_seed(0)
        tmap = TrainableMap(pf.base.to(dev), s2.adapter, slots, device=dev)
        cfg = replace(s2.loss, terms={"kl": replace(s2.loss.terms["kl"], copy_weight=cw)})
        obj = PairObjective(src, tgt, memo, teacher_topk=None, speed=speed, device=dev, memo_train=True,
                            copy_weight=cw, copy_ngram=ngram)
        opt = torch.optim.AdamW([p for p in tmap.parameters() if p.requires_grad], lr=s2.optim.lr, weight_decay=0.0)
        runs[cw] = {"tmap": tmap, "cfg": cfg, "obj": obj, "opt": opt, "s": [], "loss": []}
    flags = [f for e in exs for f in runs[weight]["obj"].copy_flags(e)]
    print(json.dumps({"examples": [[e.id, len(e.prefix), sum(e.mask)] for e in exs], "speed": speed.record(),
                      "packs": runs[weight]["obj"].packs(exs), "copy_rows": sum(flags), "rows": len(flags),
                      "copy_frac": round(sum(flags) / len(flags), 4)}), flush=True)
    for step in range(steps):
        for cw in (runs if step % 2 == 0 else reversed(list(runs))):
            r = runs[cw]
            obj, tmap, cfg = r["obj"], r["tmap"], r["cfg"]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with tgt.grad_context():
                w = reduce_weights(cfg.reduce, exs)
                total = 0.0
                for pack in obj.packs(exs):
                    vals = obj.losses([exs[i] for i in pack], tmap, cfg).unbind(0)
                    loss = sum(v * w[i] for i, v in zip(pack, vals, strict=True))
                    loss.backward()
                    total += float(loss)
                torch.nn.utils.clip_grad_norm_([p for p in tmap.parameters() if p.requires_grad], 1.0)
                r["opt"].step()
                r["opt"].zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            r["s"].append(time.perf_counter() - t0)
            r["loss"].append(round(total, 5))
    out = {}
    for cw, r in runs.items():
        steady = r["s"][1:]                                    # step 0 fills the teacher memo (first visit)
        out[f"copy_weight={cw:g}"] = {"s_per_step_median": round(statistics.median(steady), 3),
                                      "s_per_step": [round(x, 3) for x in r["s"]], "losses": r["loss"],
                                      "heldout_kl": round(r["obj"].heldout_kl(exs, r["tmap"]), 5),
                                      "heldout_kl_unweighted": round(runs[0.0]["obj"].heldout_kl(exs, r["tmap"]), 5)}
    out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
    print(json.dumps(out), flush=True)


def gains(path: str) -> None:
    from dataclasses import replace

    from kvt.config.load import load_globals, load_models, load_pair
    from kvt.methods.base import Stage1Context
    from kvt.methods.reldepth_ridge import _solve
    from kvt.models.base import feature_groups, routing
    from kvt.models.registry import adapter_class, cache_spec
    from kvt.stats.moments import load_moments
    from kvt.store.checkpoint import Checkpoint

    pair = load_pair(PAIR, maps=("s1_kgain",))
    method = pair.maps["s1_kgain"].method
    models = load_models()
    src, tgt = models[pair.source], models[pair.receiver]
    sc, tc = cache_spec(src), cache_spec(tgt)
    route = routing(adapter_class(src.adapter), adapter_class(tgt.adapter), sc, tc)
    groups = feature_groups(route, sc)
    t0 = time.perf_counter()
    m = load_moments(Path(path), "cpu")
    print(json.dumps({"loaded_s": round(time.perf_counter() - t0, 1), "n_docs": m.n_docs, "stride": m.stride}),
          flush=True)
    _ = load_globals()
    logs: list[str] = []
    tmp = Path("/tmp/copykl-gains-ckpt")
    ctx = Stage1Context(pair=pair, map_name="s1_kgain", method=method, src_spec=src, tgt_spec=tgt, src_cache=sc,
                        tgt_cache=tc, routing=route, groups=groups, docs=lambda: None, moments=lambda: m,  # type: ignore[arg-type]
                        captures=lambda: None, models=lambda: (None, None),  # type: ignore[arg-type]
                        ckpt=Checkpoint("gains", {"t": 1}, root=tmp), speed=None, log=logs.append)  # type: ignore[arg-type]
    t0 = time.perf_counter()
    s = _solve(replace(method.stage1, k_gain="variance"), ctx, every_choice=False)
    g = s.rec["k_gain"]["gains"]                                                  # type: ignore[index]
    flat = sorted(x for v in g.values() for x in v)
    q = lambda f: round(flat[min(len(flat) - 1, int(f * len(flat)))], 3)          # noqa: E731
    per_layer = {t: round(statistics.mean(v), 3) for t, v in g.items()}
    print(json.dumps({"solve_s": round(time.perf_counter() - t0, 1), "n": len(flat), "min": round(flat[0], 3),
                      "p10": q(0.1), "p25": q(0.25), "median": q(0.5), "p75": q(0.75), "p90": q(0.9),
                      "max": round(flat[-1], 3), "mean": round(statistics.mean(flat), 3),
                      "at_upper_clip": sum(x >= 4.0 for x in flat), "at_lower_clip": sum(x <= 1.0 for x in flat),
                      "layer_mean": per_layer, "per_head": g, "nrmse_train_k_unscaled_note":
                      "gain^2 = 1 / in-sample R^2 of the head", "log": logs}), flush=True)


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "rows":
        rows(args)
    elif mode == "smoke":
        smoke(args[0], int(args[1]) if len(args) > 1 else 4, int(args[2]) if len(args) > 2 else 7)
    elif mode == "gains":
        gains(args[0])
    else:
        raise SystemExit(f"unknown mode {mode}")
