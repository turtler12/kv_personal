# ROUND 3 — Beat the native ladder (10-hour campaign, 2026-10-16)

Owner goal: a transfer arm that **strictly dominates a pre-existing native model** on
(quality, TTFT) — faster AND better, with CI support. Current state: we replicate ladder
points (7B+sink1+anc1k = .740 @ 3224ms ≈ 14B native .744 @ 3267ms) but never dominate.

## The frontier we must break (32k TTFT, mean QuALITY+CNLI letters)

| native | TTFT ms | quality | dominance condition for a transfer arm |
|---|---|---|---|
| 1.5B | 497 | .510 | <497ms AND >.510 (hopeless: A prefill alone ~500ms) |
| **7B** | **1453** | **.607** | **<1453ms AND >.607** ← 3B line target |
| **14B** | **3267** | **.744** | **<3267ms AND >.744** ← 7B line target (we are .004/.43s away!) |
| 32B | 5805 | .800 | <5805ms AND >.800 ← 14B line target (needs +.06, hard) |
| 72B | 12180 | .824 | <12180ms AND >.824 ← 32B line long shot |

## Synthesis: what 2 rounds established (16 arms, 5 falsified families)

- WORKS: anchor m≈1024 (+.05-.13 QuALITY); rank for deep sources / ν for shallow; sink1
  for 7B; len4096 for 7B (+.12 QuALITY, never composed successfully at fixed budget).
- DEAD: moment/Recolor/Muon/on-policy; layer-selection in all 3 forms (even
  proxy-winning variants lose eval); more steps/rank at L1024 (overfits 160-step optimum).
- KEY OPEN IDEA: **anchor-aware distillation** — train the map in exactly the deployed
  configuration (tail natively recomputed by B during training, loss on continuation).
  Composes len4096 (needed: mapped prefix must exceed anchor m) with the anchor;
  plausibly re-opens the failed len4096+knob compositions because the objective changes.
- ENGINEERING HEADROOM: 7B pipeline overhead = 2223 − 1453 = **770ms** (vs 1.5B's 403ms)
  in strip/map/reapply/transfer/decode. Packed-map path exists (`pack_linear_mapper`)
  but eval may not use it. Cutting overhead to ~400ms moves 7B+anc1k to ~2850ms.

## Attack vectors (parallel workers)

### W-A (deepseek 8×H100): anchor-aware distillation, 7B — THE quality lever
Two parallel fits (4 GPUs each, B sharded on 3):
- A1 `1017_aa7b_m1024_L4096`: nu4 base, distill docs L4096 cont128, student maps
  prefix [0, s−1024) and runs B over the last 1024+128 tokens on the mapped cache
  (loss on final 128 rows only). Eval ± sink1 at anchor m=1024.
- A2 `1017_aa7b_m512_L2048`: same at m=512/L2048 → a FASTER arm (~2.7s total).
Target: mean > .744 at ≤3267ms ⇒ **dominates 14B native**.

### W-B (hannah 4×H100): TTFT engineering on the transfer pipeline
Profile the 770ms overhead (PhaseTimer breakdown: A prefill / strip / map / transfer /
reapply / per-layer moves / B decode), switch eval+bench to the packed map path, overlap
H2D with compute, then re-measure end-to-end @32k (m=0 and m=1024). Also one quality
check: KVT_MAP_FP32=1 on the champion (free quality?). Target: overhead ≤ 450ms.

### W-C (nipun 4×H100): new 3B→72B line — the fast-tier shot
Qwen2.5-3B-Instruct (36L, 2 KV heads × 128): registry pin + tok-gate, nu4 recipe,
letters eval ± anchor m∈{0,512,1024}, TTFT measured. 3B native @32k ≈ ~750ms ⇒
transfer ≈ 1.2s, +anc512 ≈ 1.7s. Target: quality > .607 at < 1453ms ⇒ **dominates 7B
native**. (Risk: 2-KV-head sources were weak for 1.5B; 3B has 2× the width.)

### W-A2 (yash 8×A100): anchor-aware 14B (quality-only; NEVER timing on A100)
Same code as W-A once pushed: 14B r64 base, L4096, m=1024. Target: quality > .800
(→ with hannah-measured TTFT, dominate 32B native). Stretch goal.

### W-D (megha+david+lily, 2×H100 each): make any win CLAIMABLE
- n=300 letters reruns of champions + the NATIVE comparison arms on the SAME rows
  (paired dominance bootstrap: transfer vs 14B-native per-document deltas).
- Generalization: add bamboo_paperqa_16k + longhealth_test letters to champions
  (a 2-bench win is not a result; 4-bench is).
- 14B/7B native rows run on 1 GPU; 72B-needing rows: verify 72B serves d50q10
  lengths on a 2×H100 shard, else queue on deepseek/nipun as fits finish.

## Schedule (hard stop T+9.5h, report by T+10h)
- T0–T0:30 spawn; T0–T4 fits + engineering + 3B line + replicates
- T+4.5h MID-CHECKPOINT: reallocate everything to whatever vector is winning
- T+8h final evals/timing; T+9.5h REPORT + frontier v6 + dominance verdicts

## Rules
Protocol unchanged (letters n=150/300, ctx split, seed 0, paired rows, reproduction
gates). One knob per arm. A100 numbers never enter timing tables. Dominance claims
require: paired per-doc bootstrap CI of (transfer − native) > 0 on quality AND measured
TTFT strictly lower on the same 3×H100 class. Results → results/round3-20261016/.
