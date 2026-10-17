"""Generate sweeps/1018_g2n8_7b_xl.json (+ the ctx24k secondary): round-5 W-7B5 data-scaling arms.

ONE KNOB from sweeps/1018_g2n8_7b.json (results/round5-20261017/PLAN.md): total stage-2 data x4.
  - data: reasoning:generic-selfstudy-q25 -> the XL corpus (W-DATA5's selfstudy-q25-XL, 5,520 prompts,
    scaling-stream side, zero overlap with the round-4 corpus; name/rev pinned by W-DATA5's broadcast).
  - n_train 1280 -> 5120, n_heldout 100 -> 400, early-stop cap steps 640 -> 1280
    (round 4 ran 4.0 passes/doc with early stop at 200/640; the XL cap gives 2.0 passes/doc,
    strictly more optimization budget in absolute steps -- the stop is converged, not budget-bound).
  - EVERYTHING else identical: stage 1 (domain:generic-mix 200+32 x 32k s16, nu8 uncentered, lambda .01)
    is untouched, so the round-4 base cache (corpus-independent key, kvt/basecache.py) reuses verbatim.

Secondary config 1018_g2n8_7b_xl_ctx24k.json: ONE knob on top of XL (distill context 12,288 -> 24,576).
Run ONLY if the XL primary beats round-4's .757 pooled. Memory arithmetic in ROUND5-7B.md.

    python tools/make_g2n8_7b_xl_sweep.py [--selfstudy-name generic-selfstudy-q25-xl] [--allow-unbuilt]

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
    ap.add_argument("--selfstudy-name", default="generic-selfstudy-q25-xl",
                    help="XL stage-2 corpus name (W-DATA5's committed manifest decides; see swarm broadcast)")
    ap.add_argument("--out", type=Path, default=Path("sweeps/1018_g2n8_7b_xl.json"))
    ap.add_argument("--out-ctx24k", type=Path, default=Path("sweeps/1018_g2n8_7b_xl_ctx24k.json"))
    ap.add_argument("--allow-unbuilt", action="store_true",
                    help="write drafts without calib_key/run_hash when the pool is not built locally")
    a = ap.parse_args()

    r4 = build("generic-selfstudy-q25")  # round-4 reference for the one-knob diff assertion

    def xl() -> object:
        rc = build(a.selfstudy_name)
        return replace(rc, learned=replace(rc.learned, n_train=5120, n_heldout=400, steps=1280))

    rc_xl = xl()
    rc_xl = replace(rc_xl, store_tag=f"g2n8-7b-{rc_xl.canonical_tag().rsplit('-', 1)[-1]}")
    rc_24k = replace(xl(), learned=replace(xl().learned, context_len=24576))
    rc_24k = replace(rc_24k, store_tag=f"g2n8-7b-{rc_24k.canonical_tag().rsplit('-', 1)[-1]}")

    # One-knob discipline (same assertion style as make_g2n8_14b_sweep.py):
    extra = set(diff(r4, rc_xl)) - {"learned.data", "learned.n_train", "learned.n_heldout",
                                    "learned.steps", "store_tag"}
    if extra:
        raise AssertionError(f"XL variant changed more than the data knob: {sorted(diff(r4, rc_xl))}")
    extra24 = set(diff(rc_xl, rc_24k)) - {"learned.context_len", "store_tag"}
    if extra24:
        raise AssertionError(f"ctx24k variant changed more than context: {sorted(diff(rc_xl, rc_24k))}")
    # Stage-1 identity => base-cache reuse (base_key ignores the store tag):
    assert not any(k.startswith("base") or k.startswith("kv_") for k in diff(r4, rc_xl)), \
        f"stage-1 fields drifted: {sorted(diff(r4, rc_xl))}"

    pool_rev = domain.pin("generic-mix").revision
    if pool_rev == "unbuilt" and not a.allow_unbuilt:
        raise SystemExit("generic-mix pool is not built locally: calib_key would not replay. "
                         "Build/rsync the pool first or pass --allow-unbuilt for a hash-less draft.")

    for out, rc in ((a.out, rc_xl), (a.out_ctx24k, rc_24k)):
        d = rc.to_dict()
        if pool_rev == "unbuilt":
            d.pop("calib_key", None)
            d.pop("run_hash", None)
            d["_draft"] = "generic-mix pool unbuilt: calib_key/run_hash omitted; regenerate after the corpus lands"
        out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
        print(f"wrote {out}  (pool revision: {pool_rev})  store_tag {rc.store_tag}")
        print("  slug:", rc.slug())


if __name__ == "__main__":
    main()
