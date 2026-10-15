#!/usr/bin/env python
"""2-doc GPU smoke for the 1016 manifold distill arms (CLAUDE.md rule 7: CPU test -> GPU smoke -> queue).

Loads the CACHED 1015v_nu4 stage-1 base (ridge_distill_base-*.safetensors from the base cache), runs a few
distill steps of one arm on 2 train docs + 1 held-out doc, and prints the held-out KL curve + peak memory.
No store writes. Usage (nipun, KVT_SHARD="q25-72B=cuda:0,1,2"):

    python tools/smoke_manifold.py --arm onpolicy|moment|muon --device cuda:3 \
        --base ~/kvt/mappers/q25-7B-to-q25-72B/_base_cache/ridge_distill_base-e3f1fd21f70dc693.safetensors

The recolor arm's stage 1 is exercised separately (it needs a base FIT, not a distill knob): --arm recolor
fits the Recolor base on the SMALL smoke calibration docs via kvt learn's internal path and distils 2 steps.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["onpolicy", "moment", "muon", "plain"])
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--base", required=True, help="cached stage-1 base safetensors (nu4 uncentered)")
    ap.add_argument("--run-config", default="sweeps/1015v_nu4.json", help="champion config: calibration spec source")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--docs", type=int, default=2)
    a = ap.parse_args()

    import torch

    from kvt.distill import DistillConfig, distill_artifact
    from kvt.mapper import load_mapper_artifact
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(Path(a.run_config).read_text()))
    _attn, champ_cfg = rc.stage_configs()
    knobs = {
        "plain": {},
        "onpolicy": dict(onpolicy_frac=1.0),  # 1.0 so the smoke definitely exercises the rollout path
        "moment": dict(moment_weight=0.01),
        "muon": dict(optimizer="muon", lr=0.02),
    }[a.arm]
    cfg = dataclasses.replace(
        champ_cfg, steps=a.steps, distill_docs=64, heldout_docs=1, max_train_docs=a.docs,
        eff_batch=2, eval_every=1, es_patience=10, **knobs,
    )
    base = load_mapper_artifact(a.base, device="cpu")
    print(f"[smoke] arm={a.arm} base={Path(a.base).name} steps={cfg.steps} docs={a.docs} knobs={knobs}", flush=True)
    t0 = time.time()
    art = distill_artifact("q25-7B", "q25-72B", base, k=4, calibration=rc.calibration_spec(),
                           device=a.device, dtype="bfloat16", config=cfg)
    dt = time.time() - t0
    meta = {k: v for k, v in art.metadata.items() if k.startswith("distill_")}
    print(f"[smoke] DONE in {dt:.0f}s; metadata: {json.dumps(meta, indent=1)[:2000]}", flush=True)
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"[smoke] cuda:{i} peak alloc {torch.cuda.max_memory_allocated(i) / 2**30:.1f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
