"""Generate sweeps/1018_g2n8_3b_xl.json: round-5 W-3B5 one-knob variant of 1018_g2n8_3b.

ONE KNOB = total stage-2 data x4 (results/round5-20261017/PLAN.md, W-3B5):
  - data: reasoning:generic-selfstudy-q25 -> reasoning:<xl corpus> (W-DATA5's XL build,
    5,520 prompts, scaling-stream side, zero overlap with the round-4 corpus or pool)
  - n_train 1280 -> 5120, n_heldout 100 -> 400 (same 10:1-ish split discipline, 4x)
  - steps cap 640 -> 1280 (early stop unchanged: patience 4, eval every 5 -- same
    passes-per-doc BUDGET of 1.0 at the cap; round-4 stopped at 170/640 anyway)

Everything else is byte-identical to tools/make_g2n8_3b_sweep.py's build() (stage-1
ridge base nu8 uncentered on domain:generic-mix 200+32 x 32k stride16; rank16, ctx
12,288, cont 2048 natural/next, eff_batch 8, lr 3e-4 constant, seed 0). The stage-1
base cache (ee5289781cb38934 on hannah) is corpus-independent and MUST be a hit.

Generate on a host with the generic-mix pool built (hannah), after W-DATA5's corpus
commit lands:

    python tools/make_g2n8_3b_xl_sweep.py [--selfstudy-name generic-selfstudy-q25-xl]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from kvt import domain

import sys
sys.path.insert(0, str(Path(__file__).parent))
from make_g2n8_3b_sweep import build  # noqa: E402  (the round-4 recipe, verbatim)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfstudy-name", default="generic-selfstudy-q25-xl",
                    help="W-DATA5's registered XL corpus name (see round-5 swarm broadcast)")
    ap.add_argument("--out", type=Path, default=Path("sweeps/1018_g2n8_3b_xl.json"))
    ap.add_argument("--allow-unbuilt", action="store_true")
    a = ap.parse_args()

    rc16 = build("generic-selfstudy-q25")  # round-4 reference for the diff assertion
    rc = build("generic-selfstudy-q25")
    rc = replace(rc, learned=replace(rc.learned, data=f"reasoning:{a.selfstudy_name}",
                                     n_train=5120, n_heldout=400, steps=1280))
    rc = replace(rc, store_tag=f"g2n8-3b-{rc.canonical_tag().rsplit('-', 1)[-1]}")

    # one-knob assertion: only data/n_train/n_heldout/steps (+ derived corpus) may differ
    d16, dxl = rc16.to_dict(), rc.to_dict()
    allowed = {"data", "n_train", "n_heldout", "steps"}
    diff = {k for k in d16["learned"] if d16["learned"][k] != dxl["learned"][k]}
    if diff - allowed:
        raise AssertionError(f"XL variant changed more than the data knob: {sorted(diff - allowed)}")
    if d16["base"] != dxl["base"] or d16["kv_nu"] != dxl["kv_nu"] or d16["seed"] != dxl["seed"]:
        raise AssertionError("XL variant touched stage-1/base fields")

    pool_rev = domain.pin("generic-mix").revision
    if pool_rev == "unbuilt" and not a.allow_unbuilt:
        raise SystemExit("generic-mix pool is not built locally: calib_key would not replay. "
                         "Generate on hannah or pass --allow-unbuilt for a hash-less draft.")
    d = rc.to_dict()
    if pool_rev == "unbuilt":
        d.pop("calib_key", None)
        d.pop("run_hash", None)
        d["_draft"] = "generic-mix pool unbuilt: calib_key/run_hash omitted; regenerate on hannah"
    a.out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(f"wrote {a.out}  (pool revision: {pool_rev})")
    print("slug:", rc.slug())


if __name__ == "__main__":
    main()
