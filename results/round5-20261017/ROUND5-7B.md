# ROUND 5 — W-7B5: q25-7B → q25-72B G2n8 + XL corpus (2026-10-17)

Owner: W-7B5 (puppy). Branch: round4-g2n8. Fit host: deepseek (8×H100, idle at claim).
Goal: close the −.050 QuALITY residual to 14B native; convert round-4 parity
(pooled −.008 CI [−.048, +.032] @ 1.17× TTFT) into strict dominance. Knob: stage-2 corpus ×4.

## Staging (while blocked on W-DATA5's XL corpus broadcast)

- **Configs**: `tools/make_g2n8_7b_xl_sweep.py` → `sweeps/1018_g2n8_7b_xl.json`
  (ONE knob from 1018_g2n8_7b: data → XL corpus, n_train 1280→5120, n_heldout 100→400,
  early-stop cap 640→1280 = 2.0 passes/doc; diff-asserted in the generator) +
  `sweeps/1018_g2n8_7b_xl_ctx24k.json` (ONE knob on top: distill context 12,288→24,576;
  run ONLY if XL pooled > .757). Final regeneration after the corpus name/rev is pinned.
- **Stage-1 base cache reuse VERIFIED on deepseek**: the base key is corpus-independent
  (kvt/basecache.py: CalibrationSpec without tag + tokens digest). Untagged calib key of the
  XL config = `61f5081fd07e` = `base_calib_key` of the cached round-4 ν8 base
  (`ridge_distill_base-d00d0fd229ae7680`, nu 8, scan 240, fp64 suffstats, fit cpu,
  heldout NRMSE .3668). No stage-1 code drift 9d69f7d1..HEAD in basecache/learn/calibration/
  capstore/domain/registry/runconfig (`git diff --stat` empty). Stage 1 will be a cache HIT.

## ctx24k memory arithmetic (pre-authored; decides shard layout BEFORE any launch)

Round-4 observation (w7b_fit log): ctx 12,288, train device (cuda:3) peak
**alloc 43.7 GiB / reserved 45.0 GiB**; 72B student sharded over 3 GPUs
(KVT_SHARD q25-72B=cuda:0,1,2, frac 0.72 → 57.6 GB weight cap/GPU, ~45 GB weights/GPU
actual, ~35 GB physical headroom/GPU for its activations at 12k).

Train device decomposition: q25-7B weights bf16 ≈ 15.2 GiB (context-independent) +
≈ 28.5 GiB context-dependent (7B capture/activations, map tensors, mapped-cache staging).
Context-dependent terms are ~linear in ctx ⇒ 24,576:

    projected train-dev alloc ≈ 15.2 + 2 × 28.5 = **72.2 GiB** (reserved ≈ 74+)

→ ~90% of an H100's 80 GB: **marginal / likely OOM with allocator fragmentation**, and the
3-GPU 72B shard's per-GPU headroom (~35 GB) also absorbs 2× the 72B's activation+cache
footprint. Decision: do NOT attempt ctx24k on the round-4 4-GPU slice.

**ctx24k shard plan (5 GPUs)**: `CUDA_VISIBLE_DEVICES=0,1,2,3,4`,
`KVT_SHARD="q25-72B=cuda:0,1,2,3"` (weights ≈ 34 GB/GPU, headroom ≈ 46 GB/GPU — 2×
activation scale fits comfortably), train `--device cuda:4` (dedicated 80 GB for the
projected 72.2 GiB; KVT_DISTILL_RECOMPUTE default on, expandable_segments set).
Fallback if the train device still OOMs: ctx 16,384 (projected 15.2 + 1.33×28.5 ≈ 53 GiB,
safe) and document the knob change. Throughput estimate: 33 s/step × ~2 (ctx) ≈ 66 s/step.

## Gate (round-4 row reproduction) — PASSED

1018_g2n8_7b QuALITY m1024+sink1 n150, recomputed on a FRESH cache root
(`KVT_CACHE_ROOT=~/kvt/cache-r5gate`, GPUs 4-7, repo @ 787b0c68): **.773333 — exact match**
to round-4 (A→A .7067, B→B .880 also identical). Eval-path numerics unchanged.
Raw: `raw/7b/gate_q_m1024_sink1_recompute.json`. Note: the first attempt trivially cache-hit
in 19 s (the per-prompt result cache is keyed by mapper digest + exact ids, so a hit is
provably identical work); the fresh-root rerun is the honest gate.

## Results

**Fit** (`sweeps/1018_g2n8_7b_xl.json`, rc-99db43373379, calib e654ea5bda7d, corpus 9052ec40,
store g2n8-7b-00714e04; deepseek GPUs 0-3, launched 19:11 UTC):
- Stage 1: **base cache HIT** (`d00d0fd229ae7680`, heldout NRMSE .3668) as verified — zero recompute.
- Stage 2: 5,120+400 docs, **supervised 3,872,804 tokens = 4.03× round-4's 961,481** (knob is clean).
  ctx 12,288, gpu_peak alloc 24.4 GiB (lower than round-4's 43.7 — the larger heldout set streams).
  Base heldout KL 5.9290 → **EARLY STOP 190/1280, best KL 0.1232 @ step 170**
  (round-4: 0.1221 @ 180 — but on a DIFFERENT 400-doc heldout; not directly comparable).
  ~142 s/step amortized (4× heldout checks dominate). Digest **10f1d3c7e5c0**.

**Evals** (letters n=150 ctx seed 0; raw/7b/):

| arm | quality_d50q10 | contractnli_d50q10 | longhealth_test | bamboo_paperqa_16k |
|-----|----------------|--------------------|-----------------|--------|
| XL m0 (bare) | .527 | .360 | .633 | .702 |
| XL m1024 (bare) | .340 | .407 | .493 | .357 |
| XL m0+sink1 | .713 | .673 | .693 | .833 |
| **XL m1024+sink1 (primary)** | **.760** | **.760** | **.707** | **.833** |
| round-4 m1024+sink1 | .773 | .760 | .727 | .833 |
| 7B source native (A→A) | .707 | .507 | .813 | .821 |
| 72B native (B→B) | .880 | .767 | .860 | .869 |

- **Δ(XL − round-4) at n150: Q −.013, CNLI .000, LH −.020, bamboo .000 — the 4× corpus moved
  NOTHING outside noise on the 7B line.** sink1 remains mandatory (bare m1024 near chance).
- Pooled n150 Q+CNLI = .760 ≥ .757 trigger → n=300 + dominance extension launched.
- One eval cell (LH m1024+sink1) needed a retry: transient HF Hub ReadTimeout, clean on rerun.

**n=300 extension** (n150 pooled .760 ≥ .757 trigger): QuALITY **.773**, CNLI **.730**
(round-4: .780/.733). Pooled .7517 — *below* round-4's .757 on the same rows.

**Δ(XL − round-4), paired doc-clustered bootstrap on the same n=300 rows**
(raw/7b/delta_xl_vs_r4.json): Q −.007 [−.027, +.013], CNLI −.003 [−.023, +.017];
**POOLED −.005 CI [−.018, +.008], P(>)=.241 — the 4× corpus produced a precisely-measured
ZERO.** This is the 7B (mid-size) data-scaling point: tokens-per-mapper-param rose from
.0014 to .0058 and the mapper didn't care; early stop landed at ~the same step (170 vs 180)
with ~the same heldout KL (.1232 vs .1221). On this line, stage-2 data is NOT the binding
constraint — consistent with the converged early stop already seen in round 4.

**Dominance vs 14B native** (raw/7b/dominance_g2n8_7b_xl_vs_14b.json, n=600 paired):
per-bench Q −.057 [−.107, −.007], CNLI +.030 [−.027, +.083];
**POOLED −.013 CI [−.052, +.025], P(>)=.245 → PARITY, not strict dominance** —
statistically indistinguishable from round-4's −.008 [−.048, +.032] on the same rows.
The −.050 QuALITY residual did not close.

**ctx24k secondary: NOT RUN.** The trigger (XL beats round-4's .757 pooled) failed at
n=300 (.7517 < .757; paired Δ negative). Config + 5-GPU shard plan remain staged
(sweeps/1018_g2n8_7b_xl_ctx24k.json) if the coordinator wants the context-capacity knob
tested despite the data-knob null.

**TTFT: inherited** from round 4 (same mapper architecture, same ν8 map FLOPs, same eval
pipeline): m1024 2,803 ms vs 14B native 3,267 ms → still 1.17× faster at parity quality.

**Verdict: NULL RESULT for data scaling on the 7B line — Δ(XL − round-4) pooled
−.005 [−.018, +.008]. Round-4's parity-at-1.17×-speed stands as the 7B headline; strict
dominance was NOT achieved, and the residual is concentrated in QuALITY (−.057). For the
3-point scaling read: the 7B mid-size point contributes Δ ≈ 0 with a tight CI, so any
data-scaling curve must come from the 14B (most data-starved) line.**

Raw: `raw/7b/` (gate recompute, fit log, 8 bare anchors, 8 sink1 n150 cells, n300,
dominance, paired delta). Mapper on deepseek:
`~/kvt/mappers/q25-7B-to-q25-72B/mapper-k8-l0.01-s16-std0-e654ea5bda7d-ridge_distill.safetensors`
(digest 10f1d3c7e5c0).
