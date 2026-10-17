"""Generate sweeps/1018_g2n8_14b_r64_xl.json: round 5 W-14B5 — the round-4 r64 champion config
(sweeps/1018_g2n8_14b_r64.json, rc-2f2679dbc092) with ONE knob: total stage-2 data ×4.

Hypothesis (results/round5-20261017/PLAN.md): the 14B line is DATA-STARVED — its ν8 mapper has
1.34B params trained on the same 1,380-prompt corpus as the 3B's 336M (tokens-per-mapper-param
falls 4× from 3B to 14B). Round-4 r64 only TIED the old champion (pooled .740). This arm fits
r64 on W-DATA5's XL self-study corpus (5,520 prompts = 4×1,380, scaling-stream side, zero
overlap with the round-4 corpus or the base pool).

The "one knob" is the stage-2 corpus SIZE, which by construction moves four linked fields:

  - learned.data        reasoning:generic-selfstudy-q25 -> reasoning:<XL name>  (W-DATA5 pins it)
  - learned.n_train     1280 -> 5120   (×4 — holds the 1280/100 train:heldout ratio class)
  - learned.n_heldout   100  -> 400    (×4)
  - learned.steps       640  -> 1280   (cap only; eff_batch 8 -> 640 steps/pass at 5120 docs, so
                        1280 = 2 passes. Round-4 r64 early-stopped at 95/640 — the cap is sized
                        so early stop, not the cap, decides)

EVERYTHING else is byte-identical to the r64 config (same base fit -> same stage-1 cache
71ba12a9b17cb716 on nipun: basecache.base_key hashes no stage-2 fields, stage 1 is free).

Run on nipun AFTER W-DATA5's corpus + registry pin land (calib_key embeds the generic-mix pool
sha256 pin b446e0d3..., built under HF_HOME=/home/ubuntu/hf there):

    HF_HOME=/home/ubuntu/hf python tools/make_g2n8_14b_r64_xl.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from kvt import domain
from kvt.runconfig import RunConfig

R64 = Path("sweeps/1018_g2n8_14b_r64.json")  # the round-4 champion this arm is one knob away from
XL_SCALE = 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfstudy-name", default="generic-selfstudy-q25-xl",
                    help="stage-2 XL corpus name (W-DATA5's committed registry entry decides)")
    ap.add_argument("--out", type=Path, default=Path("sweeps/1018_g2n8_14b_r64_xl.json"))
    ap.add_argument("--allow-unbuilt", action="store_true",
                    help="write a draft without calib_key/run_hash when the pool is not built locally")
    a = ap.parse_args()

    pool_rev = domain.pin("generic-mix").revision
    if pool_rev == "unbuilt" and not a.allow_unbuilt:
        raise SystemExit("generic-mix pool is not built locally: calib_key would not replay. "
                         "Run this on the fit host (nipun, HF_HOME=/home/ubuntu/hf) or pass --allow-unbuilt.")

    r64_dict = json.loads(R64.read_text())
    if pool_rev == "unbuilt":  # draft mode off the fit host: the stored calib_key cannot rebuild here
        r64_dict = {k: v for k, v in r64_dict.items() if k not in ("calib_key", "run_hash")}
    rc64 = RunConfig.from_dict(r64_dict)  # on the fit host: rebuild-checked against rc-2f2679dbc092
    xl = replace(rc64, store_tag=None, learned=replace(
        rc64.learned,
        data=f"reasoning:{a.selfstudy_name}",
        n_train=rc64.learned.n_train * XL_SCALE,       # 1280 -> 5120
        n_heldout=rc64.learned.n_heldout * XL_SCALE,   # 100 -> 400
        steps=rc64.learned.steps * 2,                  # cap 640 -> 1280: early stop decides, not the cap
    ))
    xl = replace(xl, store_tag=f"g2n8-14b-{xl.canonical_tag().rsplit('-', 1)[-1]}")

    from kvt.sweeps import diff
    allowed = {"learned.data", "learned.n_train", "learned.n_heldout", "learned.steps", "store_tag"}
    extra = set(diff(rc64, xl)) - allowed
    if extra:
        raise AssertionError(f"XL variant changed more than the declared knob: {sorted(diff(rc64, xl))}")
    if xl.store_tag == rc64.store_tag or (pool_rev != "unbuilt" and xl.calib_key() == rc64.calib_key()):
        raise AssertionError("XL variant collides with the r64 store slot")

    if pool_rev == "unbuilt":
        d = xl.to_dict()
        d.pop("calib_key", None)
        d.pop("run_hash", None)
        d["_draft"] = "generic-mix pool unbuilt: calib_key/run_hash omitted; regenerate on the fit host"
    else:
        d = xl.to_dict()
    a.out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(f"wrote {a.out}  (pool revision: {pool_rev})  store_tag {xl.store_tag}")
    print("  slug:", xl.slug())


if __name__ == "__main__":
    main()
