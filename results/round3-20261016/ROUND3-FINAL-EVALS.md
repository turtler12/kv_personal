# ROUND 3 — FINAL EVALS: fp32 composition + longhealth confound (eval-only slot)

Owner: zebra. Host deepseek (209.20.157.40, 8×H100, two 4-GPU banks,
`KVT_SHARD="q25-72B=cuda:0,1,2"` per bank), checkout `~/kv_aa` @ `c47aab92` (the full
branch head incl. flamingo's `KVT_MAP_FP32` streaming path and raccoon's W-A code —
note: the host's local hub repo `~/kv_cache` was 30+ commits stale; synced via
`final-evals-sync` before any run). NO TRAINING. Protocol: exact 1015 (letters, ctx
split, seed 0, n=150 → n=300 extension, paired rows; gates A→A .707/.507 and
B→B .880/.767 reproduced on every run). Dominance via `tools/dominance_stats.py`
(dolphin's harness, doc-clustered 10k bootstrap, dolphin's committed native rows).
Raw: `raw/final-*.json`.

## ARM 1 — fp32 map composition on the 7B champion (rc-6bd2e414ba68, digest `0c871984b15c`)

Question: flamingo measured fp32-map +.074 CNLI on the PLAIN champion (bf16 .613 →
fp32 .687 at m=0). Does it compose with sink1 + anchor m=1024 (bf16 best: .760/.720
n150, .780/.673 n300)?

| arm | QuALITY | CNLI | pooled | bf16 reference |
|---|---|---|---|---|
| fp32+sink1+anc1k, n=150 | .760 | .720 | .740 | .760/.720 (IDENTICAL headline) |
| fp32+sink1+anc1k, n=300 | .780 | .677 | .728 | .780/.673 (+.003 CNLI only) |
| fp32+anc1k (no sink1), n=150 | .753 | .693 | .723 | .753/.680 (+.013 CNLI) |

**Verdict: fp32 does NOT compose.** With sink1+anc1k the headline is row-for-row a
wash (120/150 CNLI rows differ at the NLL level — fp32 is genuinely applied — but
accuracy is unchanged at n=150 and +.003 CNLI at n=300). The +.074 CNLI that fp32 buys
on the plain champion is the SAME failure mode sink1 already fixes: both knobs repair
the bf16 map's damage to early-position/sink structure, and they are redundant, not
additive. Without sink1, fp32 recovers only +.013 of its +.074 (the anchor also
overlaps). The "last 14B-tier dominance candidate" is dead:

| pooled Δ vs 14B native (dominance harness, `raw/final-dominance-final-evals.json`) | Δ | 95% CI | P(>) |
|---|---|---|---|
| fp32+sink1+anc1k, n=300 | **−.037** | [−.078, +.005] | .041 |
| fp32+anc1k, n=150 | −.020 | [−.070, +.030] | .22 |
| bf16 sink1+anc1k, n=300 (control, replicates W-D digit-for-digit) | −.038 | [−.078, +.003] | .032 |

No pooled CI>0; n150 pooled .740 < the pre-registered .75 extension bar (n300 run
anyway for the record: Δ −.037, same as bf16). Since fp32 costs +474ms TTFT
(flamingo: 2720 → ~3194ms at m=1024), the bf16 champion strictly Pareto-dominates the
fp32 composition. **Recommend: never pay for fp32 in any arm that has sink1.**

## ARM 2 — longhealth confound split (7B champion, bf16)

The 4-bench kill shot (W-D: champion .550 on longhealth vs its own 7B source .800) had
two candidate explanations. Ran the missing cell: plain ctx (m=0) at n=150.

| arm | longhealth n=150 | note |
|---|---|---|
| A→A (7B native) | .813 | gate |
| A→B ctx, m=0 (this run) | **.553** | `raw/final-arm2_longhealth_m0_n150.json` |
| A→B ctx+sink1+win1024 (flamingo/W-D, n=200) | .550 | existing |
| B→B (72B native) | .860 | gate |

**Verdict: transfer-fails-format.** m=0 ≈ m=1024 (.553 vs .550) — the anchor is not
eating context. Token-length check: longhealth contexts are 10.4k–12.8k tokens
(median 12.1k, none ≤2048), so the "docs are short, m=1024 ate them" hypothesis is
also directly falsified. The mapped cache itself loses what longhealth needs
(per-patient numeric detail), uniformly across anchor settings. The m=256 bonus arm is
moot and was not run. Fixing longhealth requires a mapper-side change (e.g. calib data
with clinical/numeric structure), not an anchor-size change.

## ARM 3 — fp32 composition on the 3B m1024+sink1 arm (octopus's mapper, digest `100b5b178a4b`, rsynced nipun→deepseek)

Hoped: fp32 pushes the .682-pooled @2144ms point to ~.70+. Measured (n=150):

| arm | QuALITY | CNLI | pooled | bf16 reference (W-C) |
|---|---|---|---|---|
| 3B fp32+sink1+anc1k | .687 | .713 | .700 | .687/.713 (IDENTICAL) |

Same non-composition as the 7B: headline exactly equals bf16. vs 7B native the pooled
win stays CI-grade (+.093 [+.050,+.137], P=1.000 at n=150, consistent with W-C's n=300
+.078) but that is the bf16 arm's win — fp32 adds nothing and would add ~.5s TTFT.
vs 14B native: pooled −.043 [−.097,+.010], P=.060 — not a 14B-tier arm either way.
**Keep the 3B arm bf16.**

## Round-level takeaways

1. **fp32-map quality is sink1-redundant.** flamingo's +.074 CNLI finding is real but
   it is an alternative, more expensive repair of the same pathology sink1 fixes for
   one token of prefill. Composed gain ≈ 0 at both 3B and 7B sources. Close the knob.
2. **The 7B-vs-14B gap is confirmed at −.037 pooled** (three independent arms/replicates
   now agree to ±.001). No eval-time composition of existing mappers reaches it.
3. **longhealth is a mapper problem, not an anchor problem** (m=0 = m=1024, docs 12k
   tokens). Any round-4 recipe targeting 4-bench dominance must change calibration
   data or objective, not deployment knobs.

Raw (this dir): `raw/final-arm1_fp32_sink1_win1024_n{150,300}.json`,
`raw/final-arm1_fp32_win1024_n150.json`, `raw/final-arm2_longhealth_m0_n150.json`,
`raw/final-arm3_3b_fp32_sink1_win1024_n150.json`,
`raw/final-dominance-{fp32-arms,final-evals}.json`.
Arms cited: `A->B(ctx+sink1+win1024+fp32map)@rc-6bd2e414ba68#0c871984b15c` (7B),
`A->B(ctx+win1024+fp32map)@rc-6bd2e414ba68#0c871984b15c` (7B no-sink),
`A->B(ctx)@rc-6bd2e414ba68#0c871984b15c` (longhealth m0),
`A->B(ctx+sink1+win1024+fp32map)@rc-6bd2e414ba68#100b5b178a4b` (3B).
