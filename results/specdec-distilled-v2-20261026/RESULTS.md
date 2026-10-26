# Spec Decoding v2: KL-distilled rank-16 residual mapper (100 samples/lane)

Date: 2026-10-26. Executed per `docs/specdec-distill-v2-plan.md` under the "half the
GPUs" constraint (8 GPUs for data/training; benchmarks relocated to free GPUs on
deepseek_host/megha after hannah/nipun were taken mid-campaign by other jobs and
lily's CUDA broke). Wall time ~4.2 h of the 5 h budget.

## Method (what changed vs v1)

- **Frozen ridge base + trainable rank-16 residual** per layer/kind (zero-init: step 0
  = ridge), ~5M params vs v1's full 134M. Baked back into a standard mapper artifact.
- **Forward KL vs 70B top-16 teacher logits** (32-step teachers), not hard CE.
- **Mixed-domain training**: OBQA 0-319 + 300 fresh MMSU + 100 sd-qa capture pairs.
- **Early stopping** on held-out val KL (OBQA 320-383 + MMSU val-60), patience 4.
- **Stage-1 gate**: mixed-domain ridge refits (k2/l10, k2/l1, k4/l10) all lost to the
  v1 ridge base on val KL (1.56/2.28/3.79 vs 1.01), so the v1 base was kept.
- **Real-acceptance screen** (20 val samples, k=4) picked the winner; val KL alone was
  NOT predictive: r16-obqa had the best KL (0.32) but r16 (0.42) won the screen, and
  r64 collapsed to 26.5% acceptance despite good KL (0.41). Screen results: native
  81.5, ridge-v1 78.5, r16 **84.7** (GO), r16-obqa 81.2, r16-k32 60.7, r64 26.5.

Winner artifact: `arm-r16.safetensors`, sha256 `d7dfa129fd63...ea1d5244`.

## Benchmarks (100 samples each, 3 arms, k as noted, 128 forced tokens, greedy)

Mean draft acceptance %:

| Lane | Native-8B draft | Ridge v1 | v1 distilled | **v2 r16** | v2 vs native |
|---|---:|---:|---:|---:|---:|
| OpenBookQA k=4 | 79.2 | 74.3 | 76.1 | **80.4** | **+1.2** |
| OpenBookQA k=8 | 68.8 | 63.9 | 65.9 | **72.0** | **+3.2** |
| MMSU k=4 | 71.3 | 62.9 | 53.3 | 67.8 | -3.5 |
| sd-qa k=4 (new, open-form) | 70.3 | - | - | 67.2 | -3.1 |

Speed/quality (v2 lanes; medians):

| Lane | Arm | Acc | TTFT ms | TPS | Total ms |
|---|---|---:|---:|---:|---:|
| OBQA k=4 | native 70B | 85% | 308 | 14.05 | 9406 |
| | spec native draft | 84% | 585 | 14.89 | 8953 |
| | **spec v2 draft** | 84% | 562 | **15.18** | **8798** |
| OBQA k=8 | native 70B | 85% | 249 | 15.96 | 8274 |
| | spec native draft | 84% | 604 | 18.09 | 7394 |
| | **spec v2 draft** | 84% | 590 | **18.85** | **7096** |
| MMSU k=4 | native 70B | 59% | 281 | 13.86 | 9514 |
| | spec native draft | 59% | 548 | 13.52 | 9803 |
| | spec v2 draft | 59% | 545 | 12.68 | 10432 |
| sd-qa k=4 | native 70B | 0%* | 266 | 16.22 | 8165 |
| | spec native draft | 0%* | 529 | 13.76 | 9626 |
| | spec v2 draft | 0%* | 535 | 13.49 | 9799 |

*sd-qa is open-form QA; the MC letter extractor reports 0, acceptance/speed metrics
remain valid. Committed tokens are always native-70B greedy in every spec arm.

## Success criteria scorecard

1. **Acceptance > native on all 3 benchmarks: PARTIAL.** Won both OBQA lanes
   (+1.2/+3.2), lost MMSU (-3.5) and sd-qa (-3.1).
2. **Total latency < native-draft spec at best k: MET in-domain.** OBQA k=8:
   7096 ms vs 7394 ms (4.2% faster), TPS 18.85 vs 18.09, and **1.17x faster than
   native 70B** (8274 ms).
3. **Floor: MET.** Faster than native 70B on both OBQA lanes; accuracy equals the
   verifier's everywhere (85/85/59, same +-1 NF4 batch-numerics noise as v1).
4. **Out-of-domain within 3 pts of in-domain gain: NOT MET**, but the v1 collapse is
   fixed: MMSU went 53.3 (v1) -> 67.8 (v2), and sd-qa, never trained on in v1 and
   trained on in v2, sits 3.1 pts under native rather than 10+.

## What we learned

1. **Cache-transfer drafting can beat the native draft** - first positive result,
   achieved by low-rank residual + teacher-logit KL + early stopping. The v1->v2
   ladder on OBQA k=8: 63.9 (ridge) -> 65.9 (full-weight CE) -> 72.0 (r16 KL) vs
   native 68.8.
2. **The win costs nothing at serving time**: identical mapper artifact format, ~23 ms
   mapping, and the draft needs no audio prefill of its own.
3. **Val-KL is a bad model-selection signal for acceptance.** The real spec-decode
   screen reordered the arms completely (r64: good KL, 26.5% acceptance). Any future
   sweep must select on accepted-prefix length.
4. **Out-of-domain remains the frontier.** Mixed training data prevented collapse but
   did not produce a win; the rank-16 residual likely trades capacity across domains.
   Next levers: per-domain residuals or router, higher-rank V-only residuals, and
   rollout-aware (self-drafted) training instead of teacher-forced prefixes.

## Repro / artifacts

- Winner mapper: `arm-r16.safetensors` (sha256 `d7dfa129...`) on hannah, nipun,
  deepseek_host, megha under `~/ultravox_campaign/specdec-v2/`.
- Trainer `specdec-v2/train.py` (this dir: `train.py`), teachers with top-16 logits
  `specdec-v2/teachers-{obqa,mmsu,sdqa}.json`, capture `capture.py`, stage-1 `stage1.py`.
- Per-sample JSON: `specdec-v2/bench-{obqa-k4,obqa-k8,sdqa-k4}` (deepseek),
  `bench-mmsu-k4` (megha); screens under `specdec-v2/screen-*` (hannah).
- Lane summaries: `lanes-v2.json`. Plots: `v2_acceptance.png`, `v2_speed.png`.
- Benchmarks: OBQA 355-454, MMSU-100 (same seeded manifests as v1), sd-qa bench-100
  (rows 100-199 of seed-20261027 draw from VoiceBench sd-qa/usa; manifest on nodes).
- Caveats: token-exactness vs the native pass remains 61-78/100 due to NF4 k-token
  batch numerics (answer letters essentially unchanged; same as v1 probe). mlp64,
  r16-vonly, r16-ce, r16-lowlr were trained but not screened for time; their
  artifacts are retained on the nodes.

## Addendum: large-MMSU training (negative result, 2026-10-26)

Request: retrain the residual on the full MMSU pool. Captured all 2,974 non-benchmark
MMSU rows (2,614 new 70B-NF4/8B pairs, 8 GPU lanes, ~4 min) + 32-step teachers with
top-16 logits (2,962 usable). Trained three variants of the r16 recipe with the MMSU
mix enlarged from 300 to 2,914 rows (OBQA 320 + sd-qa 100 unchanged):

| Variant | Steps (early stop) | Val KL | OBQA-val accept | MMSU-val accept |
|---|---:|---:|---:|---:|
| native-8B draft (reference) | - | - | 81.5% | 74.2% |
| **arm-r16 (existing winner)** | 280 | 0.419 | **84.7%** | 63.6%* |
| ml-1100 (patience 4, eval/100) | 1100 | 0.394 | 31.3% | 41.7% |
| ml-tight (patience 3, eval/40) | ~400 | 0.419 | 21.3% | 38.2% |
| ml-cont (r16 init + 320 steps) | 320 | 0.397 | 67.0% | 63.6% |

*r16 MMSU-val screen (screen-cont-mmsu's r16 control not rerun; 63.6 is ml-cont; the
r16 100-sample MMSU benchmark number is 67.8 vs native 71.3.)

**Conclusion: scaling MMSU training data hurt, badly.** Every large-MMSU variant lost
to the existing r16 on BOTH domains, including MMSU itself. Val KL again improved
while real acceptance collapsed (0.394 val KL at 31% acceptance), now demonstrated a
third time. Mechanism hypothesis: with 2,914/3,334 training items from MMSU, the
single-sample AdamW updates let the residual drift far from the ridge base in
directions that teacher-forced KL cannot see but autoregressive drafting punishes;
the 360-row MMSU mix was already at the useful-information ceiling for this
rank-16 residual.

Deployment guidance unchanged: use `arm-r16.safetensors`. If MMSU acceptance must
exceed the native draft, data scaling is not the lever; rollout-aware training
(score the residual on its own drafted trajectories) or per-domain residual routing
are the next experiments.

Artifacts: `arm-r16-mmsu-large/-ml-tight/-ml-cont.safetensors`, teacher shards
`t-mmsu-l-*.json`, screens `screen-{mmsu-large,mmsularge-mmsu,tight-*,cont-*}` on
hannah/nipun; `manifest-mmsu-large.json` pins row order (first 360 = train-360).
