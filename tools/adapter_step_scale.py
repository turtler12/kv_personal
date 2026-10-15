"""First-step update scale of KVLingo adapters (lr matching across adapter forms / ranks).

For each arm (adapter, rank, lr) runs ONE optimizer step of kvt.distill.distill_artifact on the same docs (the run
config's learned-stage draw, cut to --n-train train + --n-heldout held-out docs; steps=1 -> the full lr on that step,
the same warmup factor for every arm), seeded identically (U and the linear A draw the same init), and measures how
much the per-token map output moved on the held-out docs' source caches:

    rel = ||y_after - y_before||_F / ||y_before||_F     per target layer and kind (B's RoPE-free K / V space)

reported per kind as the mean over layers (and the absolute RMS change). AdamW's first step is lr * g / (|g| + eps)
elementwise, so the change is ~linear in lr and the ratio between arms gives the lr that matches their effective step.

    python tools/adapter_step_scale.py --run-config cfg.json --base <ridge_distill_base>.safetensors \
        --arms linear:256:7.5e-5 mlp:256:7.5e-5 mlp:256:1.5e-4 --device cuda:0
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--base", required=True, help="the ridge_distill base artifact (safetensors)")
    ap.add_argument("--prefill", default="1.7B")
    ap.add_argument("--decode", default="8B")
    ap.add_argument("--arms", nargs="+", required=True, help="adapter:rank:lr, e.g. linear:256:7.5e-5 mlp:256:1.5e-4")
    ap.add_argument("--n-train", type=int, default=8, help="train docs (= one step of eff_batch docs)")
    ap.add_argument("--n-heldout", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    import torch

    from kvt import distill as D
    from kvt.mapper import load_mapper_artifact, map_source_cache_to_target_cache
    from kvt.runconfig import RunConfig

    for k in ("KVT_DISTILL_BATCH", "KVT_DISTILL_EVAL_BATCH"):  # per-doc path: held-out caches seen one by one
        os.environ.pop(k, None)
    rc = RunConfig.from_dict(json.loads(Path(a.run_config).read_text()))
    base_cfg = rc.stage_configs()[1]
    base = load_mapper_artifact(a.base, device="cpu")
    print(f"run config rc-{rc.run_hash()}: {rc.slug()}", flush=True)

    caches: dict[int, list] = {}  # held-out doc index -> its source content cache (CPU, float32)
    orig = D.DocObjective._source_layers

    def spy(self, prefix, di):
        layers = orig(self, prefix, di)
        if di is not None and di >= a.n_train and di not in caches:
            caches[di] = [(l.keys.detach().float().cpu(), l.values.detach().float().cpu()) for l in layers]
        return layers

    results = []
    for arm in a.arms:
        adapter, rank, lr = arm.split(":")
        cfg = dataclasses.replace(base_cfg, adapter=adapter, distill_rank=int(rank), lr=float(lr), steps=1,
                                  eval_every=1, distill_docs=a.n_train, heldout_docs=a.n_heldout,
                                  eff_batch=a.n_train, stopping="early_stop", lr_schedule="constant",
                                  es_patience=100, max_train_docs=None)
        snaps: dict[int, object] = {}
        torch.manual_seed(a.seed)
        with mock.patch.object(D.DocObjective, "_source_layers", spy):
            D.distill_artifact(a.prefill, a.decode, base, k=rc.kv_nu, calibration=rc.calibration_spec(),
                               device=a.device, dtype=a.dtype, config=cfg,
                               snapshot=lambda step, kl, art: snaps.__setitem__(step, (kl, art)), snapshot_every=1)
        (kl0, art0), (kl1, art1) = snaps[0], snaps[1]
        stats = {"key": [], "value": []}
        absd = {"key": [], "value": []}
        for di in sorted(caches):
            src = caches[di]
            y0 = map_source_cache_to_target_cache(src, art0, source_rope=None, target_rope=None)
            y1 = map_source_cache_to_target_cache(src, art1, source_rope=None, target_rope=None)
            for l0, l1 in zip(y0, y1):
                for kind, t0, t1 in (("key", l0.keys, l1.keys), ("value", l0.values, l1.values)):
                    d = (t1 - t0).double()
                    stats[kind].append(float(d.norm() / t0.double().norm()))
                    absd[kind].append(float(d.pow(2).mean().sqrt()))
        row = {"arm": arm, "adapter": adapter, "rank": int(rank), "lr": float(lr), "heldout_kl_step0": kl0,
               "heldout_kl_step1": kl1, "docs": len(caches)}
        for kind in ("key", "value"):
            row[f"{kind}_rel_change"] = sum(stats[kind]) / len(stats[kind])
            row[f"{kind}_rms_change"] = sum(absd[kind]) / len(absd[kind])
        results.append(row)
        print(json.dumps(row), flush=True)
    ref = results[0]
    print(f"\nratio vs {ref['arm']} (relative output change after one step; ~linear in lr):")
    for r in results:
        rk, rv = r["key_rel_change"] / ref["key_rel_change"], r["value_rel_change"] / ref["value_rel_change"]
        print(f"  {r['arm']:>22}: key {rk:.3f}  value {rv:.3f}  -> lr for ratio 1: key {r['lr'] / rk:.3g} "
              f"value {r['lr'] / rv:.3g}   (held-out KL {r['heldout_kl_step0']:.5f} -> {r['heldout_kl_step1']:.5f})")
    if a.out:
        Path(a.out).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
