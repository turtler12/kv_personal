"""1015 round 2 — training against wandering (reports/1015_why_long_output.md, "Round 2").

Continue a generic KVLingo map (default the best generic, rc-3ba4e6d11ff0) with ONE knob changed, all task-free:

  M1  --source student            supervised turns = the MAPPED model's own thinking-mode rollouts (8B on the init map's
                                  cache of the AM prompt + chat tail; DAgger-style exposure-bias fix); teacher = 8B native
                                  on those exact tokens (KL(native || mapped) along the map's own trajectory)
  C   --source policy             the matched off-policy control: 8B NATIVE rollouts on the same prompts (only knob vs M1:
                                  who samples the supervised tokens)
  M2  --source student --divergence reverse   M1's rollouts, training loss KL(mapped || native)

Shared by every arm (the design review's fixes): the same init (the init run's FINAL map is the stage-2 base, a fresh
rank-16 adapter on top starts exactly at it), the same AM prompts / rows (the init run's reasoning-chat rows, prompt
cap kept = distill_seq_len - continuation_len of the init run), rollout cap --cap (2k), steps / lr / schedule / seed /
early stopping, and the IDENTICAL held-out selection set (heldout_source="student": the init map's own rollouts on the
held-out AM prompts, sampled once and cached; selection uses the forward KL in every arm). Loops are kept (not cut) in
every arm and counted (kvt.distill.natural_policy_stats). Rollouts run on the bf16 eval path (kvt.arm); the map trains
in fp32 (as every KVLingo stage 2).

The artifact goes to --out/<name>.safetensors (+ <name>.json record: init run + digest, the full DistillConfig, rollout
stats) and is evaluated with kvt.reason arms ``A->B@file:<name>`` (KVT_REASON_MAPPER_ROOT=--out).

    KVT_POLICY_STORE=/dev/shm/why_long_store/policy_cont python tools/onpolicy_distill.py --name m1_r1 --source student
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", default="rc-3ba4e6d11ff0", help="run whose FINAL map initialises the new stage 2")
    ap.add_argument("--init-file", default=None, help="a mapper file instead of --init (e.g. a round-1 map)")
    ap.add_argument("--source", choices=["student", "policy", "next"], required=True)
    ap.add_argument("--divergence", choices=["forward", "reverse"], default="forward")
    ap.add_argument("--cap", type=int, default=2048, help="rollout cap (continuation_len) -- same in every arm")
    ap.add_argument("--out", default="/dev/shm/why_long_maps")
    ap.add_argument("--k", type=int, default=None, help="source-layer band of the init map (default: the init run's kv_nu)")
    ap.add_argument("--steps", type=int, default=None, help="stage-2 step budget (default: the init run's; early stop kept)")
    ap.add_argument("--smoke", type=int, default=0, help="N train docs / 2 held-out / 2 steps (code check)")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)

    from kvt.distill import distill_artifact
    from kvt.mapper import load_mapper_artifact, save_mapper_artifact
    from kvt.runconfig import RunConfig
    from why_long_output import GENERIC, OUT, STORES

    st = dict(GENERIC.values()).get(a.init, "shared")
    rc = RunConfig.from_dict(json.loads((STORES[st] / "runconfigs" / f"{a.init}.json").read_text()))
    d0 = rc.stage_configs()[1]
    if not d0.data.startswith("reasoning:") or d0.chat_layout != "prompt" or d0.continuation_mode != "natural":
        raise SystemExit(f"{a.init}: needs a reasoning-chat prompt-layout natural stage 2")
    prompt_cap = d0.distill_seq_len - d0.continuation_len
    cfg = dataclasses.replace(d0, continuation_source=a.source, heldout_source="student", divergence=a.divergence,
                              continuation_len=a.cap, distill_seq_len=prompt_cap + a.cap)
    if a.steps:
        cfg = dataclasses.replace(cfg, steps=a.steps)
    k = a.k if a.k is not None else rc.kv_nu
    if a.smoke:
        cfg = dataclasses.replace(cfg, distill_docs=a.smoke, heldout_docs=2, steps=2, eval_every=1, eff_batch=2)
    maps = json.loads((OUT / "maps.json").read_text())
    init_path = a.init_file or maps[a.init]["local"]
    base = load_mapper_artifact(init_path, device=a.device)
    if not a.init_file and base.digest() != maps[a.init]["digest"]:
        raise SystemExit("init map digest mismatch")
    spec = rc.calibration_spec()
    print(f"[onpolicy-distill] {a.name}: init {a.init_file or a.init} ({base.digest()[:12]}), source {a.source}, "
          f"divergence {a.divergence}, cap {a.cap}, prompt cap {prompt_cap}, docs {cfg.distill_docs}+"
          f"{cfg.heldout_docs}, steps {cfg.steps}x{cfg.eff_batch}", flush=True)
    t0 = time.time()
    art = distill_artifact("1.7B", "8B", base, k=k, calibration=spec, device=a.device, dtype="bfloat16",
                           config=cfg)
    art = dataclasses.replace(art, metadata={**art.metadata, "why1015_arm": a.name, "why1015_init": a.init_file or a.init,
                                             "why1015_init_digest": base.digest()})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.name}{'-smoke' if a.smoke else ''}.safetensors"
    save_mapper_artifact(art, path)
    rec = {"name": a.name, "init": a.init_file or a.init, "init_digest": base.digest(), "digest": art.digest(),
           "source": a.source, "divergence": a.divergence, "cap": a.cap, "smoke": a.smoke, "k": k,
           "distill_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(cfg).items()},
           "metadata": dict(art.metadata), "seconds": round(time.time() - t0)}
    path.with_suffix(".json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"[onpolicy-distill] {a.name}: saved {path} digest {art.digest()[:12]} ({rec['seconds']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
