"""Trajectory of a learned stage: the map saved every N optimizer steps (not only the best checkpoint).

For early-stopping studies: train a KVLingo distillation (``ridge_distill``) or HeteroFold calibration
(``heterofold``) exactly as ``kvt learn --run-config`` would (same base fit, shared base cache, same learned-stage
config), with optional overrides of the training amount and the lr schedule, and save the WHOLE map at step 0 (the
base) and every ``--snapshot-every`` steps, plus the per-snapshot held-out loss the stage itself computes. Nothing is
written to the mapper store; everything goes to ``--out-dir``:

    config.json        the run config + overrides + the exact stage configs used
    step<NNNNN>.safetensors, trajectory.jsonl ({step, heldout, path, digest} per snapshot), best.safetensors

    python tools/trajectory.py --run-config rc.json --prefill 1.7B --decode 4B --steps 1600 --n-train 2000 \\
        --lr-schedule constant --snapshot-every 80 --out-dir /dev/shm/lot/traj/kv_1.7B-4B
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    import random

    import numpy as np
    import torch

    from kvt import basecache
    from kvt.calibration import select_calibration_tokens
    from kvt.learn import _fit_recolor_stage, _fit_relative_depth_stage, _tokenizer
    from kvt.mapper import save_mapper_artifact
    from kvt.registry import resolve
    from kvt.runconfig import RunConfig, from_legacy_id

    ap = argparse.ArgumentParser(prog="tools/trajectory.py")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-config")
    src.add_argument("--legacy-id")
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--steps", type=int, default=None, help="KVLingo: optimizer steps")
    ap.add_argument("--n-train", type=int, default=None, help="learned-stage training docs")
    ap.add_argument("--epochs", type=int, default=None, help="HeteroFold: epochs")
    ap.add_argument("--context-len", type=int, default=None, help="learned-stage doc length")
    ap.add_argument("--lr-schedule", choices=["cosine", "constant"], default=None, help="KVLingo only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snapshot-every", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fit-device", default="cuda:0")
    a = ap.parse_args(argv)

    rc = (RunConfig.from_dict(json.loads(Path(a.run_config).read_text())) if a.run_config
          else from_legacy_id(a.legacy_id))
    over = {k: v for k, v in (("steps", a.steps), ("n_train", a.n_train), ("epochs", a.epochs),
                              ("context_len", a.context_len)) if v is not None}
    if a.lr_schedule is not None:
        if rc.method != "ridge_distill":
            raise ValueError("--lr-schedule applies to KVLingo (ridge_distill) only; HeteroFold uses a constant lr")
        over["lr_schedule"] = a.lr_schedule  # a typed DistillStage field (early_stop refuses anything but constant)
    if over:
        rc = dataclasses.replace(rc, learned=dataclasses.replace(rc.learned, **over), store_tag=None,
                                 legacy_id="", _preset="", _flags=())
    rc = dataclasses.replace(rc, seed=a.seed)
    attn_cfg, distill_cfg = rc.stage_configs()
    if distill_cfg is not None and distill_cfg.stopping != "early_stop":  # early_stop keeps its own check cadence
        distill_cfg = dataclasses.replace(distill_cfg, eval_every=a.snapshot_every)  # held-out KL at every snapshot

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({
        "argv": sys.argv, "prefill": a.prefill, "decode": a.decode, "run_config": rc.to_dict(), "slug": rc.slug(),
        "attn_calib_config": dataclasses.asdict(attn_cfg) if attn_cfg is not None else None,
        "distill_config": dataclasses.asdict(distill_cfg) if distill_cfg is not None else None,
        "snapshot_every": a.snapshot_every}, indent=1, default=str))
    print(f"[trajectory] {rc.slug()} -> {out}", flush=True)

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)

    spec, dtype = rc.calibration_spec(), "bfloat16"
    source_pin, target_pin = resolve(a.prefill), resolve(a.decode)
    train_tokens, selection_tokens = select_calibration_tokens(spec, _tokenizer(a.prefill, a.device, dtype))
    common = dict(spec=spec, device=a.device, dtype=dtype, source_pin=source_pin, target_pin=target_pin,
                  train_tokens=train_tokens, selection_tokens=selection_tokens)
    tok_sha = basecache.tokens_digest(train_tokens, selection_tokens)
    log = (out / "trajectory.jsonl").open("a")

    def snapshot(step: int, heldout: float, art) -> None:
        path = out / f"step{step:05d}.safetensors"
        save_mapper_artifact(art, path)
        row = {"step": step, "heldout": heldout, "path": str(path), "digest": art.digest()}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(f"[trajectory] step {step}: held-out {heldout:.5f} -> {path.name}", flush=True)

    if rc.method == "ridge_distill":
        from kvt.distill import distill_artifact

        bkey, bfields = basecache.base_key("ridge_distill_base", a.prefill, a.decode, spec, ridge_lambda=rc.ridge_lambda,
                                           standardize=False, dtype=dtype,
                                           fit_device_type=torch.device(a.fit_device).type, tokens_sha=tok_sha,
                                           nu=distill_cfg.nu, center_ridge=distill_cfg.center_ridge)
        cached = basecache.load("ridge_distill_base", a.prefill, a.decode, bkey)
        if cached is not None:
            base = cached[0]
        else:
            base, nrmse = _fit_relative_depth_stage(a.prefill, a.decode, cfg=distill_cfg, nu=distill_cfg.nu,
                                                    ridge_lambda=rc.ridge_lambda, standardize=False,
                                                    fit_device=a.fit_device, **common)
            basecache.save("ridge_distill_base", a.prefill, a.decode, bkey, base, bfields, heldout_nrmse=nrmse)
        best = distill_artifact(a.prefill, a.decode, base, k=distill_cfg.nu, calibration=spec, device=a.device,
                                dtype=dtype, config=distill_cfg, snapshot=snapshot, snapshot_every=a.snapshot_every)
    elif rc.method == "heterofold":
        from kvt.attn_calib import calibrate_artifact

        stats_device = torch.device(a.fit_device) if torch.device(a.fit_device).type != "cpu" else None
        bkey, bfields = basecache.base_key("heterofold_base", a.prefill, a.decode, spec, ridge_lambda=rc.ridge_lambda,
                                           standardize=False, dtype=dtype,
                                           fit_device_type="cpu" if stats_device is None else stats_device.type,
                                           tokens_sha=tok_sha, radius=4, solve_dtype="float32")
        cached = basecache.load("heterofold_base", a.prefill, a.decode, bkey)
        if cached is not None:
            base = cached[0]
        else:
            base, nrmse = _fit_recolor_stage(a.prefill, a.decode, stats_device=stats_device, **common)
            basecache.save("heterofold_base", a.prefill, a.decode, bkey, base, bfields, heldout_nrmse=nrmse)
        best = calibrate_artifact(a.prefill, a.decode, base, k=0, calibration=spec, device=a.device, dtype=dtype,
                                  config=attn_cfg, snapshot=snapshot, snapshot_every=a.snapshot_every)
    else:
        raise ValueError(f"no learned stage for method {rc.method!r}")
    save_mapper_artifact(best, out / "best.safetensors")
    print(f"[trajectory] done; best (stage's own selection) -> {out / 'best.safetensors'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
