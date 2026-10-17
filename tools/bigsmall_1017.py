"""1017 big->small pilot: the run config of "8B prefills -> map -> 1.7B decodes" = G2n8-sup1k (rc-8660e1807241) with
ONLY the direction and the stage-2 teacher changed (reports/1017_big_to_small.md).

    python tools/bigsmall_1017.py --parent /path/rc-8660e1807241.json --out /root/bs/bigsmall.json

* Direction (pair 8B -> 1.7B) is NOT a run-config field: it is the `kvt learn --prefill 8B --decode 1.7B` pair (store
  dir 8B-to-1.7B). Stage 1 = the same relative-depth ridge (nu 8, uncentered, lambda .01) on the same docs, now
  source 8B (36 layers) -> target 1.7B (28 layers): c(t) = t * 35 / 27.
* learned.teacher = "8B": KL(8B native over prompt + continuation || 1.7B on the mapped prompt cache); the supervised
  turns are sampled by the teacher (8B), i.e. the stored 8B turns cut at 1,024 (as sup1k), never 1.7B samples.
Prints the full held-fixed list (every base / learned / run field equal to the parent) and the changed fields."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def build(parent: dict, rank: int | None = None) -> tuple[object, object]:
    """(parent, new): new = parent with learned.teacher = "8B" (unless already set) and, with ``rank``, learned.rank
    (round-2 arm b: the parent is then the big->small pilot and rank is the one knob)."""
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(parent)
    kw = {"teacher": "8B"} if rank is None else {"rank": rank}
    new = dataclasses.replace(rc, learned=dataclasses.replace(rc.learned, **kw), store_tag=None)
    return rc, new


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=None, help="round 2 (b): parent = the pilot, change learned.rank only")
    a = ap.parse_args(argv)
    parent = json.loads(Path(a.parent).read_text())
    rc, new = build(parent, a.rank)
    d0, d1 = rc.to_dict(), new.to_dict()
    print(f"parent rc-{rc.run_hash()}: {rc.slug()}\nnew    rc-{new.run_hash()}: {new.slug()}\n")
    print("HELD FIXED (identical to the parent):")
    for sect in ("base", "learned"):
        for k in sorted(set(d0[sect]) | set(d1[sect])):
            if d0[sect].get(k) == d1[sect].get(k):
                print(f"  {sect}.{k} = {d0[sect].get(k)!r}")
    for k in ("method", "ridge_lambda", "k_candidates", "kv_nu", "kv_center_ridge", "seed", "learned_corpus"):
        assert d0[k] == d1[k], k
        print(f"  {k} = {d0[k]!r}")
    print("CHANGED:")
    for sect in ("base", "learned"):
        for k in sorted(set(d0[sect]) | set(d1[sect])):
            if d0[sect].get(k) != d1[sect].get(k):
                print(f"  {sect}.{k}: {d0[sect].get(k)!r} -> {d1[sect].get(k)!r}")
    if a.rank is None:
        print("  pair (kvt learn --prefill/--decode, not a config field): 1.7B -> 8B  =>  8B -> 1.7B (store dir 8B-to-1.7B)")
    print("  store_tag (derived from the learned stage): "
          f"{d0['store_tag']} -> {d1['store_tag']}")
    print("DECLARED COUPLINGS forced by the direction: stage-1 source/target layer counts (8B 36 -> 1.7B 28 layers, "
          "c(t) = t*35/27, 8 nearest source layers); the docs are tokenized by the 8B tokenizer (identical to the "
          "1.7B's); the student (decode) is the 1.7B, so the map's output space is the 1.7B's KV (28 x 8 x 128).")
    assert [k for k in set(d0["learned"]) | set(d1["learned"]) if d0["learned"].get(k) != d1["learned"].get(k)] \
        == (["teacher"] if a.rank is None else ["rank"])
    assert d0["base"] == d1["base"]
    Path(a.out).write_text(json.dumps(d1, indent=1, sort_keys=True))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
