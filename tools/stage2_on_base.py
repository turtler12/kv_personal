"""Run a RunConfig's own KVLingo stage 2 (its DistillConfig unchanged: data, budget, early stop, seed) on top of an
EXTERNAL stage-1 base mapper file, e.g. a tools/why_scale.py base fit on far more generic tokens than the config's
base corpus. Diagnostic arm builder for 1015 round 4 (one knob vs the config: the stage-1 base data volume).

    python tools/stage2_on_base.py --run-config /root/r4/G4.json --base-file <why_scale base_..._k16.safetensors> \
        --k 16 --name G4n16s65 --out /root/r4/maps

The artifact goes to --out/<name>.safetensors (+ <name>.json: run config, base file + digest, k, timing). Evaluate with
kvt.reason arms ``A->B@file:<name>`` (KVT_REASON_MAPPER_ROOT=--out) or tools/why_round3.py tfx file arms.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-config", required=True, help="RunConfig JSON whose stage 2 is used unchanged")
    ap.add_argument("--base-file", required=True, help="stage-1 base mapper file (replaces the config's base fit)")
    ap.add_argument("--k", type=int, required=True, help="source-layer band of the base file (kv_nu)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="/root/r4/maps")
    ap.add_argument("--smoke", type=int, default=0, help="N train docs / 2 held-out / 2 steps (code check)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--unseeded", action="store_true", help="skip the run config's seed (the pre-1019 behaviour)")
    a = ap.parse_args(argv)

    from kvt.distill import distill_artifact
    from kvt.mapper import load_mapper_artifact, save_mapper_artifact
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads(Path(a.run_config).read_text()))
    cfg = rc.stage_configs()[1]
    if rc.seed is not None and not a.unseeded:  # as kvt.learn.learn: adapter init + batch order from the config seed
        import random

        import numpy as np
        import torch

        random.seed(rc.seed)
        np.random.seed(rc.seed)
        torch.manual_seed(rc.seed)
        torch.cuda.manual_seed_all(rc.seed)
    if a.smoke:
        cfg = dataclasses.replace(cfg, distill_docs=a.smoke, heldout_docs=2, steps=2, eval_every=1, eff_batch=2)
    base = load_mapper_artifact(a.base_file, device=a.device)
    srcs = {tuple(l.source_layers) for l in base.layer_maps}
    if max(len(s) for s in srcs) != a.k:
        raise SystemExit(f"--k {a.k} but the base file uses up to {max(len(s) for s in srcs)} source layers")
    print(f"[stage2-on-base] {a.name}: run config {rc.run_hash()} ({rc.slug()}); base {a.base_file} "
          f"({base.digest()[:12]}), k {a.k}; stage 2 steps {cfg.steps}x{cfg.eff_batch}", flush=True)
    t0 = time.time()
    art = distill_artifact("1.7B", "8B", base, k=a.k, calibration=rc.calibration_spec(), device=a.device,
                           dtype="bfloat16", config=cfg)
    art = dataclasses.replace(art, metadata={**art.metadata, "stage2_on_base": a.name, "base_file": a.base_file,
                                             "base_digest": base.digest(), "run_config": rc.run_hash()})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.name}{'-smoke' if a.smoke else ''}.safetensors"
    save_mapper_artifact(art, path)
    rec = {"name": a.name, "run_config": rc.to_dict(), "base_file": a.base_file, "base_digest": base.digest(), "k": a.k,
           "seeded": rc.seed is not None and not a.unseeded,
           "digest": art.digest(), "smoke": a.smoke, "seconds": round(time.time() - t0),
           "distill_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(cfg).items()}}
    path.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"[stage2-on-base] {a.name}: saved {path} digest {art.digest()[:12]} ({rec['seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
