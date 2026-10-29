"""fixmaps-gemma round 3: summarize scripts/fixg_r3_attn.py output (per-arm attention metrics over the global layers,
share of the canon -> natg gap closed, the norm audit distributions).

    python scripts/fixg_r3_summarize.py /root/kvt/fixg/r3/stepA.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict

METRICS = ("r", "ov8", "ov32", "ent", "mass8", "rms", "std", "ctx_mass", "rel_err", "rel_err_c", "v_rel_err",
           "mass8x", "head_mass", "tv", "kl")


def main() -> int:
    recs = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
    items = [r for r in recs if r["kind"] == "item"]
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # arm -> layer -> metric -> [per item]
    nat = defaultdict(lambda: defaultdict(list))                       # layer -> metric -> [per item] (native ref)
    seen = set()
    for r in items:
        for li, m in r["per_layer"].items():
            for k in METRICS:
                by[r["arm"]][li][k].append(m[k])
            if (r["item"], li) not in seen:
                seen.add((r["item"], li))
                for k in ("ent_nat", "mass8_nat", "rms_nat", "std_nat", "ctx_mass_nat", "mass8x_nat", "head_mass_nat"):
                    nat[li][k].append(m[k])
    arms = list(dict.fromkeys(r["arm"] for r in items))
    layers = sorted(by[arms[0]], key=int)
    n_items = len({r["item"] for r in items})
    mean = lambda v: sum(v) / len(v)   # noqa: E731

    def lm(arm: str, k: str) -> float:
        return mean([mean(by[arm][li][k]) for li in layers])

    print(f"items {n_items}; layers {layers}")
    print("native reference (mean over layers): " + ", ".join(
        f"{k} {mean([mean(nat[li][k]) for li in layers]):.4f}" for k in ("ent_nat", "mass8_nat", "rms_nat", "std_nat",
                                                                          "ctx_mass_nat", "mass8x_nat",
                                                                          "head_mass_nat")))
    c8, n8 = lm("canon", "mass8"), lm("natg", "mass8") if "natg" in arms else float("nan")
    c32, n32 = lm("canon", "ov32"), lm("natg", "ov32") if "natg" in arms else float("nan")
    x8, nx8 = lm("canon", "mass8x"), lm("natg", "mass8x") if "natg" in arms else float("nan")
    ctv, ntv = lm("canon", "tv"), lm("natg", "tv") if "natg" in arms else float("nan")
    print("\n| arm | r | top-8 ov | top-32 ov | entropy | mass nat top-8 | gap closed (mass8) | gap closed (ov32) | "
          "mass nat top-8 no sink | gap closed (mass8x) | head mass | TV | gap closed (TV) | KL(nat||arm) | "
          "logit rms | logit std | rel k_g err | rel centered err | rel v err |")
    print("|---|" + "---|" * 19)
    for a in arms:
        g8 = (lm(a, "mass8") - c8) / (n8 - c8)
        g32 = (lm(a, "ov32") - c32) / (n32 - c32)
        gx = (lm(a, "mass8x") - x8) / (nx8 - x8)
        gtv = (lm(a, "tv") - ctv) / (ntv - ctv)
        print(f"| {a} | {lm(a, 'r'):.3f} | {lm(a, 'ov8'):.3f} | {lm(a, 'ov32'):.3f} | {lm(a, 'ent'):.3f} | "
              f"{lm(a, 'mass8'):.3f} | {g8:+.0%} | {g32:+.0%} | {lm(a, 'mass8x'):.3f} | {gx:+.0%} | "
              f"{lm(a, 'head_mass'):.3f} | {lm(a, 'tv'):.3f} | {gtv:+.0%} | {lm(a, 'kl'):.3f} | "
              f"{lm(a, 'rms'):.2f} | {lm(a, 'std'):.2f} | "
              f"{lm(a, 'rel_err'):.3f} | {lm(a, 'rel_err_c'):.3f} | {lm(a, 'v_rel_err'):.3f} |")
    for k in ("mass8", "mass8x", "head_mass", "tv", "ov32", "ent", "r", "rel_err"):
        print(f"\nper layer {k}:")
        print("| arm | " + " | ".join(f"L{li}" for li in layers) + " |")
        print("|---|" + "---|" * len(layers))
        for a in arms:
            print(f"| {a} | " + " | ".join(f"{mean(by[a][li][k]):.3f}" for li in layers) + " |")
        if k in ("mass8", "ent", "mass8x", "head_mass"):
            kk = k + "_nat"
            print("| native | " + " | ".join(f"{mean(nat[li][kk]):.3f}" for li in layers) + " |")
    for r in recs:
        if r["kind"] == "knorm_w":
            print("\nk_norm weights (global layers):")
            for li, w in r["per_layer"].items():
                print(f"  L{li}: {w}")
        if r["kind"] == "audit_pooled" and r["arm"] in ("canon", "aoutg", "norm", "dir", "x1.25"):
            print(f"\naudit pooled {r['arm']} (p10/p50/p90 over tokens x heads x items): {r['all_layers_q10_50_90']}")
            if r["arm"] == "canon":
                for name, per in r["per_layer_q10_50_90"].items():
                    print(f"  {name}: " + "  ".join(f"L{li} {per[li]}" for li in sorted(per, key=int)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
