"""Generate sweeps/1018_g2n8_7b_long.json: the round-5 W-7B long-doc arm (declared knob: stage-2 PROMPT LENGTH
DISTRIBUTION, after the ctx24k vacuity proof in results/round5-20261017/ROUND5-7B-CTX24K.md).

Knob vs sweeps/1018_g2n8_7b_xl.json (the XL data-scaling arm, itself a precise null):
  - data: reasoning:generic-selfstudy-q25-xl -> reasoning:generic-selfstudy-q25-long (same five families /
    templates / decontam / q25 non-thinking responses, context cap 7,500 -> 21,000, prompt cap 8,192 -> 22,528,
    disjoint stream-side units; rev pinned by W-7B6-long's build).
  - n_train 5120 -> 1280, n_heldout 400 -> 100 (back to round-4 volume: the XL arm proved volume is a precise
    null on this line, so the long arm uses the round-4 row count; steps cap stays 1280).
  - context_len 12,288 -> 24,576: included WITH the data knob per the ctx24k vacuity proof -- context_len is only
    a doc cap, so raising it is part of making long docs reach the mapper, not a second independent knob.
  - EVERYTHING else identical: stage 1 untouched -> the round-4 base cache (corpus-independent key) reuses verbatim.

    python tools/make_g2n8_7b_long_sweep.py [--allow-unbuilt]

Fails loudly when the generic-mix pool is unbuilt (calib_key would not replay) unless --allow-unbuilt.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from kvt import domain
from kvt.sweeps import diff

from make_g2n8_7b_sweep import build  # the round-4 7B recipe, verbatim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfstudy-name", default="generic-selfstudy-q25-long",
                    help="long-doc stage-2 corpus name (W-7B6-long's pinned manifest decides)")
    ap.add_argument("--out", type=Path, default=Path("sweeps/1018_g2n8_7b_long.json"))
    ap.add_argument("--allow-unbuilt", action="store_true",
                    help="write a draft without calib_key/run_hash when the pool is not built locally")
    a = ap.parse_args()

    r4 = build("generic-selfstudy-q25")  # round-4 reference for the knob-discipline assertions
    xl = replace(r4, learned=replace(build("generic-selfstudy-q25-xl").learned,
                                     n_train=5120, n_heldout=400, steps=1280))

    rc = build(a.selfstudy_name)
    rc = replace(rc, learned=replace(rc.learned, context_len=24576, steps=1280))
    rc = replace(rc, store_tag=f"g2n8-7b-{rc.canonical_tag().rsplit('-', 1)[-1]}")

    # Knob discipline: vs the XL arm the change is {data, volume back to r4, context cap}; vs round-4 it is
    # {data, context cap, steps cap} -- the declared knob (prompt length distribution + its enabling doc cap).
    extra_xl = set(diff(xl, rc)) - {"learned.data", "learned.n_train", "learned.n_heldout",
                                    "learned.context_len", "store_tag"}
    if extra_xl:
        raise AssertionError(f"long variant changed more than declared vs XL: {sorted(diff(xl, rc))}")
    extra_r4 = set(diff(r4, rc)) - {"learned.data", "learned.context_len", "learned.steps", "store_tag"}
    if extra_r4:
        raise AssertionError(f"long variant changed more than declared vs round-4: {sorted(diff(r4, rc))}")
    # Stage-1 identity => base-cache reuse (base_key ignores the store tag):
    assert not any(k.startswith("base") or k.startswith("kv_") for k in diff(r4, rc)), \
        f"stage-1 fields drifted: {sorted(diff(r4, rc))}"

    pool_rev = domain.pin("generic-mix").revision
    if pool_rev == "unbuilt" and not a.allow_unbuilt:
        raise SystemExit("generic-mix pool is not built locally: calib_key would not replay. "
                         "Build/rsync the pool first or pass --allow-unbuilt for a hash-less draft.")

    d = rc.to_dict()
    if pool_rev == "unbuilt":
        d.pop("calib_key", None)
        d.pop("run_hash", None)
        d["_draft"] = "generic-mix pool unbuilt: calib_key/run_hash omitted; regenerate after the corpus lands"
    a.out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(f"wrote {a.out}  (pool revision: {pool_rev})  store_tag {rc.store_tag}")
    print("  slug:", rc.slug())


if __name__ == "__main__":
    main()
