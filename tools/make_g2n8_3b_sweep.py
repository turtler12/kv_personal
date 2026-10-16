"""Generate sweeps/1018_g2n8_3b.json: the G2n8 recipe ported to the Qwen2.5-3B -> 72B line (round 4, W-FIT-3B).

Port of rc-55454b9da9ab (reports/1016_canonical_generic_map.md) per results/round4-20261016/PLAN.md:
  - stage 1: ridge base on domain:generic-mix, 200 train + 32 select docs x 32,768 tokens, stride 16,
    kv_nu 8 (relative-depth band 36 -> 80 layers), uncentered, lambda .01.
  - stage 2: KVLingo rank-16 distillation on the PRE-GENERATED q25-72B self-study corpus
    (chat prompt layout, natural continuation capped at 2,048 tokens -- PLAN decision 2: Qwen2.5 has no
    thinking mode, all rows non-thinking; responses are in the corpus so continuation_source="next",
    NOT "policy" like lily's in-fit sampling), n 1280 + 100 held out, context 12,288, eff_batch 8,
    lr 3e-4 constant (5% warmup), grad clip 1.0, early stop on held-out KL (every 5 steps, patience 4,
    cap 640 steps), seed 0.
  - store_tag family g2n8-* (PLAN: must not collide with 1013-recipe slots).

Run AFTER the round4-g2n8 branch has landed and the generic-mix pool + self-study corpus are built
(the calib_key embeds the pool's sha256 pin):

    python tools/make_g2n8_3b_sweep.py [--selfstudy-name generic-selfstudy-q25] [--out sweeps/1018_g2n8_3b.json]

It fails loudly when the pool is unbuilt ('unbuilt' revision) rather than writing a non-replayable record.
"""

from __future__ import annotations

import argparse
import json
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
                    help="stage-2 corpus name (W-DATA's committed manifest decides; see swarm broadcast)")
    ap.add_argument("--out", type=Path, default=Path("sweeps/1018_g2n8_3b.json"))
    ap.add_argument("--allow-unbuilt", action="store_true",
                    help="write a draft without calib_key/run_hash when the pool is not built locally")
    a = ap.parse_args()

    from dataclasses import replace

    rc = build(a.selfstudy_name)
    # g2n8-* store family (PLAN discipline): readable prefix + the canonical config hash suffix,
    # so the slot can never collide with a 1013-recipe kv-* tag.
    rc = replace(rc, store_tag=f"g2n8-3b-{rc.canonical_tag().rsplit('-', 1)[-1]}")

    pool_rev = domain.pin("generic-mix").revision
    if pool_rev == "unbuilt" and not a.allow_unbuilt:
        raise SystemExit("generic-mix pool is not built locally: calib_key would not replay. "
                         "Build/rsync the pool first or pass --allow-unbuilt for a hash-less draft.")
    if pool_rev == "unbuilt":
        d = rc.to_dict()
        d.pop("calib_key", None)
        d.pop("run_hash", None)
        d["_draft"] = "generic-mix pool unbuilt: calib_key/run_hash omitted; regenerate after the corpus lands"
    else:
        d = rc.to_dict()
    a.out.write_text(json.dumps(d, indent=1, sort_keys=True) + "\n")
    print(f"wrote {a.out}  (pool revision: {pool_rev})")
    print("slug:", rc.slug())


if __name__ == "__main__":
    main()
