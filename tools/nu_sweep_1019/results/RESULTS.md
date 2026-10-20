# 1019 ν sweep: does stage-1 validation predict stage-2 validation? (Qwen3-1.7B → 8B)

One knob: `kv_nu` (source layers per target layer) on the canonical generic recipe G2n8-sup1k
(`rc-8660e1807241`: generic-mix pool 200 × 32k base docs, stride 16, uncentered ridge λ .01; stage 2 = rank-16 KL
adapter on 8B's stored 1k turns over generic-selfstudy v1, 1,280 train / 100 held-out rows, early stop p4/every5).
One H200, 2026-10-20. No evals.

- Stage 1: ONE streaming moment pass (`tools/why_scale.py fit --from-run-config`, 6,553,600 tokens / 409,600 rows =
  the recipe's base_samples), every rung solved from the same moments (ν 2 later from the saved moments).
- Stage 2: `tools/stage2_on_base.py` (the run config's own stage 2 unchanged) per ν, two runs sharing the GPU.
- Stage-1 val = the base's held-out KL on stage 2's 100 held-out rows (stage-2 step −1 check).
  Stage-2 val = best held-out KL on the same rows (early-stopped checkpoint).

| ν | stage-1 val | stage-2 val (best @ step) | early stop | stage-2 wall |
|---|---|---|---|---|
| 2 | .5705 | — (stage 1 only) | — | — |
| 4 | .4376 | .1132 @ 174 | 195 | ~60 min (shared GPU) |
| 8 | .3202 | **.1081** @ 94 | 115 | ~43 min (shared) |
| 12 | .2766 | .1095 @ 94 | 115 | ~50 min (shared) |
| 16 | .2630 | .1138 @ 95 | 115 | ~46 min (mostly alone) |

Plot of stage-1 val vs ν: `1019_nu_stage1_val.png`.

## Reading
- Stage 1 improves strictly with ν, with diminishing returns (−.133, −.118, −.044, −.014 per rung).
- Stage 2 compresses ν 4–16 to a .006 spread (8 ≈ 12 ≈ 4 ≈ 16), i.e. ties under "winning = clearly winning".
  Stage-1 val does NOT predict the stage-2 ordering among ν ≥ 4.

## Caveats
- `stage2_on_base.py` ran UNSEEDED (kvt learn seeds from rc.seed; fixed on this branch in 85f1aef0 but not used by
  these four arms). The ν 8 refit missed canonical sup1k (.1081 @ stop 115 vs .1037 @ stop 205; canonical seed gap
  .0008, but stop step varied 160–205 across seeds), so run-to-run noise here may be ~.004 — the same size as the
  ν gaps. No replicate seeds.
- The ν 8 why_scale base ≈ canonical kvt-learn base (rel. Frobenius .09%, same bands; max element diff 9.6% in one head).
- Long generic validation (`why_round3 longval`) was started and stopped at 119/900 (user stopped the pod); no
  long-val numbers. Partial outputs copied to the volume.
- Selection is on held-out KL only; no eval scores for these maps.

## Where things are
- Volume: `/workspace/lambda_OT/kvt/nu1019/` — `maps/sup1k_n{4,8,12,16}.safetensors` (+ .json), `s1/base_6553600_k{2,4,8,12,16}.safetensors`,
  `logs/`, `runconfigs/`, `why_long_partial/`. Moments (31 GB) were NOT kept.
- Code: branch `nu-sweep-1019` (off `backup/pre-cleanup-20261019`), kit `tools/nu_sweep_1019/`.
