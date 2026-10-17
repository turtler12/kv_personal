# ROUND 4 — Cross-line summary table (2026-10-17)

G2n8 recipe (generic-mix ν8 uncentered base + q25 self-study stage-2 distill, converged early
stop, rank 16) ported from lily's 1.7B→8B result to all three Qwen2.5→72B lines. Sources:
ROUND4-{7B,3B,14B,EVALFARM}.md + raw/. Benches: letters, seed 0, ctx split.

## Headline arms

| line (source→72B) | headline arm | QuALITY | CNLI | pooled(Q,C) | LongHealth | bamboo | TTFT @32k (rig, session) | target native | dominance verdict (pooled Δ, CI95) |
|---|---|---|---|---|---|---|---|---|---|
| **3B** (hare) | anchor **m128+sink1** | .693 (n300) | .663 (n300) | **.678** (n300) | .587 (n150) | .810 (n84) | **1401 ms** (hannah, final mapper) / **1410 ms** (deepseek 4-7, final mapper, 2nd rig) | 7B native: pooled .616 (n300 paired), TTFT 1453 ms (hannah) / 1462 ms (deepseek, same session) | **STRICT DOMINANCE: Δ=+.062 [+.027, +.097], P(Δ>0)=1.000, AND TTFT lower on BOTH rigs** |
| **7B** (poodle) | anchor **m1024+sink1** | .780 (n300) | .733 (n300) | .757 (n300) | .727 (n150) | .833 (n84) | **2803 ms** (deepseek 0-2, final mapper, same-session 14B native 3267 ms) | 14B native: pooled .765 (n300 paired) | **PARITY: Δ=−.008 [−.048, +.032], P(Δ>0)=.343** — at 1.17× faster TTFT, ~5× cheaper prefill |
| **14B** (vole) | pending | — | — | — | — | — | — | 32B native (budget 5805 ms class) | **PENDING** — fit done, anchor evals running on nipun at table time (04:22 UTC); see ROUND4-14B.md when it lands |

Per-bench honesty (3B claim): CNLI-carried (+.150 [+.097, +.203]); QuALITY is a statistical
tie (−.027 [−.073, +.020]). 7B claim: Q −.050 [−.100, .000], CNLI +.033 [−.030, +.093].

## Two-rig TTFT confirmation (3B final folded mapper df1904e25d27, @32k, 10 reps, p50)

| arm | hannah cuda:3 (hare) | deepseek 4-7 (this task) | evalfarm stage-1-only (deepseek 4-7) | agreement |
|---|---|---|---|---|
| m=0 | 1124 | 1131 | 1131 | ✓ (<1%) |
| m=64 | 1340 | 1347 | — | ✓ |
| m=128 | **1401** | **1410** | 1410 | ✓ |
| m=129 (sink1 TTFT proxy: +1 prefill token) | — | 1389 | — | ✓ (cost nil, as claimed) |
| 7B native (same session) | 1453 | 1462 | 1462 | ✓ |

**Two-rig verdict: CONFIRMED.** The dominance TTFT leg reproduces on an independent rig:
deepseek margin at m128 = 52 ms (1410 vs 1462, 3.6%), identical to hannah's 52 ms (1401 vs
1453). All arms agree across rigs within <1% (a small ~7-9 ms constant rig offset affects
transfer and native alike, so the margin is rig-invariant) and match the evalfarm's earlier
stage-1-only numbers exactly (identical map FLOPs, as predicted). m129's p50 landing below
m128 confirms sink1's one extra prefill token costs nothing measurable.
Raw: `raw/ttft-confirm/ttft-3b-g2n8-final-deepseek47.json`,
`ttft-native-7b-deepseek47-session2.json`.

## 4-bench context (n=150 unless noted; A→A / B→B references)

| | QuALITY | CNLI | LongHealth | bamboo |
|---|---|---|---|---|
| 3B native (A→A) | .660 | .287 | .725 (n200) | .821 |
| 7B native (A→A) | .707 | .507 | .813 | .821 |
| 72B native (B→B) | .880 | .767 | .860 | .869 |
| 3B G2n8 m128+sink1 | .653 | .647 | .587 | .810 |
| 7B G2n8 m1024+sink1 | .773 | .760 | .727 | .833 |

## Round-4 recipe findings (both completed lines)

1. **sink1 is load-bearing under ν8+mix**: bare anchors collapse to near/below m0 on both
   lines; splicing B's native sink token recovers +.33 to +.5 pooled at the same m.
2. **LongHealth coverage recovery CONFIRMED** (PLAN secondary): 7B .550→.727, 3B ≈.31→.587/.600.
3. Converged early stop worked on both lines (KL .1221 @ 7B, .1613 @ 3B — line bests).
4. CNLI .760 (n150, 7B line) is the best 7B-source number ever recorded.

TTFT provenance: all timing numbers same-session native baselines, tools/ttft_bench.py /
ttft_native.py, 10 reps / 3 warmups, packed path, H100 shard class matched per rig.
