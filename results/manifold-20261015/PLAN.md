# 1016 — Manifold campaign: forcing the mapped cache toward B's native manifold

Branch `manifold-1015` (cut from `medha-72b` @ 2f0ced31). Started 2026-10-15.
Owner request: run (A) manifold-constraint arms, (B) refresh/anchor-token sweep,
(C) on-policy rollout distillation, (D) the cheap layer-selection sizing probe.

## Fixed baselines (from results/qwen72b-source-sweep-20261015/, letters n=150, ctx split, paired)

| arm | QuALITY | ContractNLI |
|---|---|---|
| q25-7B native (A) | .707 | .507 |
| q25-72B native (B) | .880 | .767 |
| 72B question-only floor (Bq) | .456 | .468 |
| 7B→72B generic v0 (1013 recipe) | .520 | .533 |
| **7B→72B ν4 (1015v_nu4) = champion** | **.680** | **.687** |
| 14B→72B rank64 (14B best) | .720 | .660 |

All new arms are evaluated on the same protocol: `kvt evaluate-benchmark`,
`--option-format letters`, n=150, `--transfer-split ctx`, quality_d50q10 +
contractnli_d50q10, seed 0, paired rows. Success metric: beat the ν4 champion;
report normalized recovered headroom (A→B − A)/(B − A).

## Arms

### Worker 1 — inference-time (hannah, no training)
Base mapper: the 1015v_nu4 7B→72B artifact already on hannah.
1. **Anchor/refresh tail recompute**: bridge ctx cache for positions [0, L−m),
   B natively recomputes the last m ctx tokens on top. m ∈ {0, 16, 64, 256, 1024}.
2. **Sink-native splice**: first s=16 positions replaced by B's exact native
   cache of tokens[0:16] (B prefill of 16 tokens), mapped cache for the rest.
3. **Per-head norm matching**: per (layer, head, kind) mean-log-RMS stats from
   B native prefills of 16 held-out FineWeb docs; rescale mapped K/V per head.
4. Best-anchor + norm-match combined (if 1–3 land early).

### Worker 2 — training-time (deepseek_host GPUs 4–7 + nipun)
All single-knob on top of the 1015v_nu4 recipe (7B source), seed 0:
1. **On-policy rollout distillation** (`1016_onpolicy`): per doc with prob 0.5,
   student (B + mapped cache + current adapter) samples 128 continuation tokens
   (temp 0.6 / top-p 0.95 like eval); teacher logits computed on the SAME
   sampled tokens with native cache; forward KL on them. Other docs teacher-forced.
2. **Moment/manifold penalty** (`1016_moment01`, `1016_moment001`): loss +=
   λ · Σ_layers (||μ_mapped−μ_native||² + ||diagΣ_mapped−diagΣ_native||²) per kind,
   native moments from the stage-1 target suffstats. λ ∈ {0.1, 0.01}.
3. **Recolor-base hybrid** (`1016_recolor_base`): KVLingo distill on a Recolor
   (moment-matching) stage-1 base instead of the uncentered ridge base.
4. **Muon on the adapter factors** (`1016_muon`): optimizer swap Adam→Muon
   (Newton–Schulz orthogonalized update), lr re-tuned by one check.
Priority order as listed; ~2–4 h each on 4×H100 (72B student sharded on 3).

### Worker 3 — layer-selection sizing probe (megha + one 72B capture slot)
Captures: 32 FineWeb docs, L2048, stride 16, content space (RoPE-stripped K, V)
for q25-7B (28L), q25-14B (48L), q25-72B (80L). Metrics per (source layer s,
target layer t, kind): feature-space **linear CKA**; plus same-head ridge R²
for 14B (8 KV heads = B's 8). Deliverable: heatmaps + for each target layer the
top-4 source layers vs the ν4 relative-depth window (overlap fraction); verdict
on whether learned selection is worth a training run.

## Discipline
- deepseek_host GPUs 0–3 run the 14B final learn job: NEVER touch; use
  CUDA_VISIBLE_DEVICES=4,5,6,7 there.
- One knob per arm; seed 0; record config JSON + mapper SHA-256 + git SHA per run.
- Results land in results/manifold-20261015/ (this directory), raw JSONs under
  raw/, one REPORT.md at the end. Nothing deleted; failures archived with reason.
