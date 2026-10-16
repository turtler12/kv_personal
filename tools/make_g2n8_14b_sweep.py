"""Generate sweeps/1018_g2n8_14b.json (+ _r64 one-knob variant): the G2n8 recipe ported to the
Qwen2.5-14B -> 72B line (round 4, W-FIT-14B).

SUPERSEDES sweeps/overrides/gen_1018_g2n8_14b.py (hog's staging, commit 31775890): that generator
was authored BEFORE the q25 port landed (2355ede9) and emitted lily's stage-2 data semantics
(data "reasoning:generic-selfstudy", continuation_source "policy" = in-fit sampling). Round 4 uses
the PRE-GENERATED q25-72B corpus (PLAN port decision 3): data "reasoning:generic-selfstudy-q25",
continuation_source "next" — identical to the committed 3B/7B configs. This file is the 3B/7B
generator with only the line-specific fields changed (out path, store_tag prefix 'g2n8-14b',
ν8 bands 48 -> 80) plus the declared r64 one-knob variant (round-2 found r64 optimal on the OLD
14B recipe; recipe-as-unit rule says rank16 runs FIRST, r64 only if rank16 lands close).

Port of rc-55454b9da9ab (reports/1016_canonical_generic_map.md) per results/round4-20261016/PLAN.md:
  - stage 1: ridge base on domain:generic-mix, 200 train + 32 select docs x 32,768 tokens, stride 16,
    kv_nu 8 (relative-depth band 48 -> 80 layers), uncentered, lambda .01.
  - stage 2: KVLingo rank-16 distillation on the pre-generated q25-72B self-study corpus
    (chat prompt layout, natural continuation capped at 2,048 — PLAN decision 2), n 1280 + 100
    held out, context 12,288, eff_batch 8, lr 3e-4 constant (5% warmup), grad clip 1.0, early stop
    on held-out KL (every 5 steps, patience 4, cap 640), seed 0.
  - store_tag family g2n8-* (PLAN: must not collide with 1013-recipe slots).

Run on the fit host AFTER the generic-mix pool is built (calib_key embeds the pool sha256 pin):

    python tools/make_g2n8_14b_sweep.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from kvt import domain
from kvt.runconfig import BaseFit, DistillStage, RunConfig


def build(selfstudy_name: str) -> RunConfig:
    base = BaseFit(
        corpus="domain:generic-mix",
        n_train=200,
        n_select=32,
        context_len=32768,
        stride=16,
        draw_len=0,
        scan_limit=240,  # the whole pool (5 families x 48 docs); 200 + 32 selected from it
        extra_pool="",
        reseed=0,
        chat_wrap=False,
        dedupe=False,
    )
    learned = DistillStage(
        n_train=1280,
        n_heldout=100,
        context_len=12288,
        draw_len=0,
        steps=640,
        rank=16,
        continuation=2048,  # PLAN decision 2: non-thinking responses, cap 2,048 (lily non-think median 766)
        eff_batch=8,
        lr=3e-4,
        weight_decay=0.0,
        warmup_frac=0.05,
        grad_clip=1.0,
        init_std=0.02,
        eval_every=5,
        train_means=False,
        teacher_topk=None,
        loss_kl=1.0,
        loss_attn_out=0.0,
        loss_attn_map=0.0,
        loss_hidden=0.0,
        loss_every=1,
        max_train_docs=None,
        lr_schedule="constant",
        stopping="early_stop",
        es_patience=4,
        doc_overlap="allow",
        data=f"reasoning:{selfstudy_name}",
        chat_layout="prompt",
        continuation_mode="natural",
        continuation_source="next",  # pre-generated 72B responses in the corpus (lily used in-fit "policy")
    )
    return RunConfig(
        method="ridge_distill",
        base=base,
        learned=learned,
        k_candidates=(1, 2, 4),
        kv_nu=8,
        kv_center_ridge=False,
        store_tag=None,  # set below: g2n8-* family
        seed=0,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfstudy-name", default="generic-selfstudy-q25",
                    help="stage-2 corpus name (W-DATA's committed manifest decides)")
    ap.add_argument("--out", type=Path, default=Path("sweeps/1018_g2n8_14b.json"))
    ap.add_argument("--out-r64", type=Path, default=Path("sweeps/1018_g2n8_14b_r64.json"))
    ap.add_argument("--allow-unbuilt", action="store_true",
                    help="write a draft without calib_key/run_hash when the pool is not built locally")
    a = ap.parse_args()

    pool_rev = domain.pin("generic-mix").revision
    if pool_rev == "unbuilt" and not a.allow_unbuilt:
        raise SystemExit("generic-mix pool is not built locally: calib_key would not replay. "
                         "Build/rsync the pool first or pass --allow-unbuilt for a hash-less draft.")

    rc16 = build(a.selfstudy_name)
    rc16 = replace(rc16, store_tag=f"g2n8-14b-{rc16.canonical_tag().rsplit('-', 1)[-1]}")
    rc64 = replace(build(a.selfstudy_name),
                   learned=replace(build(a.selfstudy_name).learned, rank=64))
    rc64 = replace(rc64, store_tag=f"g2n8-14b-{rc64.canonical_tag().rsplit('-', 1)[-1]}")

    from kvt.sweeps import diff
    extra = set(diff(rc16, rc64)) - {"learned.rank", "store_tag"}
    if extra:
        raise AssertionError(f"r64 variant changed more than rank: {sorted(diff(rc16, rc64))}")

    for out, rc in ((a.out, rc16), (a.out_r64, rc64)):
        if pool_rev == "unbuilt":
            d = rc.to_dict()
            d.pop("calib_key", None)
            d.pop("run_hash", None)
            d["_draft"] = "generic-mix pool unbuilt: calib_key/run_hash omitted; regenerate after the corpus lands"
        else:
            d = rc.to_dict()
        out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
        print(f"wrote {out}  (pool revision: {pool_rev})  store_tag {rc.store_tag}")
        print("  slug:", rc.slug())


if __name__ == "__main__":
    main()
