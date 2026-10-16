"""Generate sweeps/1018_g2n8_14b.json (G2n8 recipe verbatim, rank 16) and sweeps/1018_g2n8_14b_r64.json
(single knob: rank 16 -> 64) for the W-FIT-14B round-4 line (q25-14B -> q25-72B on nipun).

Construction (recipe-as-unit, PLAN port decisions):
  rc-3ba4e6d11ff0 (tests/kvt/data/) -> kvt.generic_data.g_configs -> G2 (base.corpus domain:generic-mix,
  extra_pool cleared; stage-2 data reasoning:generic-selfstudy, continuation_source policy, min_response 0)
  then the G2n8 knobs exactly as reports/1016_canonical_generic_map.md states them:
    kv_nu 2 -> 8          (the n8 in G2n8; 48->80 relative-depth bands come from the machinery at fit time)
    learned.steps 160 -> 640  (early-stop cap "patience 4, cap 640 steps"; G2n8 stopped at 115)
  and the ONE declared Qwen2.5 port deviation (PLAN port decision #2, documented in ROUND4-14B.md):
    learned.continuation 4096 -> 2048  (no thinking mode; their non-think median was 766)
  store_tag family g2n8-* per the round-4 discipline (no 1013-slot collisions).

run_hash is pool-independent. calib_key depends on the generic-mix pool sha256 (kvt.domain pin), so this
script must be RE-RUN ON THE FIT HOST after W-DATA's pool lands (it refuses to write an 'unbuilt' key
unless --allow-unbuilt, which writes calib_key as computed for provenance only).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kvt.generic_data import g_configs  # noqa: E402
from kvt.runconfig import RunConfig  # noqa: E402
from kvt.sweeps import diff  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-unbuilt", action="store_true",
                    help="write configs before the generic-mix pool is built (calib_key NOT final)")
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    base = RunConfig.from_dict(json.loads((root / "tests/kvt/data/rc_3ba4e6d11ff0.json").read_text()))
    _, g2 = g_configs(base)

    g2n8 = dataclasses.replace(
        g2, kv_nu=8,
        learned=dataclasses.replace(g2.learned, steps=640, continuation=2048),
        store_tag="g2n8-14b-r16", legacy_id="", _preset="", _flags=())
    got = set(diff(g2, g2n8))
    want = {"kv_nu", "learned.steps", "learned.continuation", "store_tag"}
    if not got <= want:
        raise AssertionError(f"more than the declared knobs changed: {sorted(got - want)}")

    r64 = dataclasses.replace(g2n8, learned=dataclasses.replace(g2n8.learned, rank=64),
                              store_tag="g2n8-14b-r64", legacy_id="", _preset="", _flags=())
    if set(diff(g2n8, r64)) - {"learned.rank", "store_tag"}:
        raise AssertionError(f"r64 variant changed more than rank: {sorted(diff(g2n8, r64))}")

    for name, rc in (("1018_g2n8_14b.json", g2n8), ("1018_g2n8_14b_r64.json", r64)):
        try:
            d = rc.to_dict()
        except Exception as e:  # pool sidecar missing entirely
            raise SystemExit(f"{name}: cannot compute calib_key (generic-mix pool not built here): {e}")
        unbuilt = "unbuilt" in json.dumps(d) or not (root / "kvt").exists()
        # pin check: an unbuilt pool yields revision 'unbuilt' inside the calibration spec, not the dict;
        # detect by recomputing with the domain pin
        from kvt import domain
        rev = domain.pin("generic-mix").revision
        if rev == "unbuilt" and not a.allow_unbuilt:
            raise SystemExit(f"{name}: generic-mix pool revision is 'unbuilt' -> calib_key {rc.calib_key()} "
                             "is NOT final. Re-run on the fit host after the pool lands, or --allow-unbuilt.")
        out = root / "sweeps" / name
        out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
        print(f"{name}: rc-{rc.run_hash()}  calib_key {rc.calib_key()}  store_tag {rc.tag()}"
              f"{'  [calib_key PROVISIONAL: pool unbuilt]' if rev == 'unbuilt' else ''}")
        print(f"  slug: {rc.slug()}")
    print("changed vs G2 (verbatim +declared port knobs): "
          + "; ".join(f"{k}: {v[0]!r} -> {v[1]!r}" for k, v in diff(g2, g2n8).items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
