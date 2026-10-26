# Plan v2: Make cache-initialized drafting WIN speculative decoding (5-hour budget, 20 H100s)

Goal: the mapped-8B draft must **beat the native-8B draft on acceptance rate** by enough to
lower total latency, measured rigorously (100 samples/benchmark), with exact 70B-quality output
(verification guarantees this; "accurate output" = committed tokens are always native-70B greedy).

## Why v1 failed (evidence)

| Problem | Evidence | Fix (from lily's canonical recipe + our data) |
|---|---|---|
| Full 134M-param training overfit | MMSU acceptance 62.9%→53.3% after distill | Freeze ridge stage 1; train a **rank-16 low-rank residual** (~1M params, step 0 = ridge) |
| Hard CE on 16 greedy tokens, 1 domain | OBQA +2 pts, MMSU −9.6 | **Forward KL vs 70B logits**, mixed-domain data |
| No stopping criterion | fixed 600 steps | Held-out KL every 5 steps, **patience 4, keep best** |
| Weak stage-1 base (78.1% val vs prior 87.5%) | fresh ridge fit | Stage-1 sweep: ν∈{2,4}, λ∈{0.01,1,10}, centered/uncentered |

## Hardware (20 H100)

- hannah 192.222.53.65 (4x) — lane A: capture + stage-1 sweep + training
- nipun 192.222.53.87 (4x) — lane B: capture + training variants
- deepseek_host 209.20.157.40 (8x) — lane C: teacher logits + benchmark farm
- megha 192.222.52.111 (2x) + lily 68.209.74.213 (2x) — lane D: benchmark lanes
(All have warm HF caches; setup script is idempotent.)

## Timeline (hard stops; total ≤ 5 h)

### T+0:00–0:45 — Data expansion (parallel, all nodes)
- Capture paired 70B-NF4/8B caches for **+300 MMSU rows** (disjoint from benchmark-100) and
  **+200 VoiceBench sd-qa rows** (new out-of-domain probe). 455 OBQA already captured.
- Teacher generation: 70B greedy tokens AND **top-64 logits** (for KL), 32 steps/sample,
  all ~950 training samples, sharded over 12 GPUs.
- Freeze manifests: train = OBQA 0–319 + MMSU-train 300 + sdqa-train 100;
  val = OBQA 320–383 + MMSU-val 60; benchmarks = OBQA 355–454, MMSU-100 (as v1), **sd-qa 100** (untouched).

### T+0:45–1:30 — Stage-1 sweep (6 arms, 6 GPUs, ~15 min each)
`(ν, λ, center) ∈ {2,4}×{0.01,10}×{T,F}` minus dominated cells → 6 fits on mixed-domain
captures. Select on **val boundary-NLL + 16-token teacher agreement** (not task accuracy).
Gate: best arm ≥ ridge-v1 agreement, else keep v1 base.

### T+1:30–3:00 — Stage-2 residual sweep (8 variants, 8 GPUs, ~25 min each)
All: frozen stage-1 base + trainable residual, forward-KL vs 70B top-64 logits,
AdamW 3e-4, eff-batch 8, cap 640 steps, held-out KL every 5 steps, patience 4.

| Arm | Residual | Data | KL tokens |
|---|---|---|---|
| r16-mix | rank 16 | full mix | 16 |
| r16-mix-k32 | rank 16 | full mix | 32 |
| r64-mix | rank 64 | full mix | 16 |
| r16-obqa | rank 16 | OBQA only (domain-ablation control) | 16 |
| r16-mix-vonly | rank 16, V-cache only | full mix | 16 |
| mlp-mix | 2-layer MLP bottleneck 64 | full mix | 16 |
| r16-mix-ce | rank 16, hard-CE loss (loss ablation) | 16 |
| r16-mix-lowlr | rank 16, lr 1e-4 | full mix | 16 |

Select ONE winner on **val acceptance proxy** (mean accepted-prefix length against teacher
tokens on val-124), never on benchmark data.

### T+3:00–3:30 — Acceptance screen (go/no-go)
Winner vs native-8B draft vs ridge-v1 on 20 val samples, k=4, real spec-decode loop.
**Gate: winner acceptance > native-8B draft.** If it fails, ship the honest negative result
with the two ablation controls (data + loss) explaining why.

### T+3:30–4:40 — Full benchmarks (6 lanes, parallel)
100 samples each, 3 arms (native-70B, spec-native-draft, spec-distilled-draft), 128 tokens:
- OBQA k=4, k=8 (hannah), MMSU k=4, k=8 (nipun), sd-qa k=4 (deepseek), best-k ridge-v1
  rerun control (megha). Exactness asserted per sample.

### T+4:40–5:00 — Report
Consolidated tables + plots (acceptance, TPS, total latency, TTFT, accuracy), committed.

## Success criteria

1. Primary: distilled-draft **mean acceptance > native-draft** on all 3 benchmarks.
2. Secondary: distilled-draft **median total latency < native-draft** at its best k.
3. Floor (must hold): total latency < native 70B; accuracy == native 70B's per benchmark.
4. Out-of-domain (sd-qa) acceptance within 3 pts of in-domain gain (no v1-style collapse).

## Risks / fallbacks

- **Theoretical ceiling**: the mapped cache can at best make the 8B emulate the 70B's
  distribution; if the 8B head can't express it, acceptance saturates. The r64/MLP arms test
  whether capacity is the binding constraint.
- Teacher-logit storage too big → fall back to top-16 logits.
- Stage-1 sweep finds nothing → reuse v1 ridge, spend the saved 45 min on 2 more stage-2 arms
  (r16-mix-k64tok, r16-mix-attnout).
- A node dies → deepseek_host absorbs benchmark lanes (8 GPUs).

## Artifacts

- `~/ultravox_campaign/specdec-v2/` on each node; final results + plots committed to
  `results/specdec-distilled-v2-<date>/` with per-sample JSON, manifests, mapper SHA-256s.
