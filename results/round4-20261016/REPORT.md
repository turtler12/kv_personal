# REPORT — Round 4: G2n8 port to Qwen2.5→72B (2026-10-16/17)

Branch `round4-g2n8` (lily merged into manifold-1015 + q25 port). 9 workers, ~9 wall hours.
Goal: port lily's canonical generic map v2 (G2n8: generic-mix ν8 base + self-study stage-2 +
converged early stop) to the 3B/7B/14B→72B lines and re-attempt native-ladder dominance.
Protocol: letters, ctx split, seed 0, paired rows, reproduction gates, dominance via
doc-clustered bootstrap on committed full-n native rows, TTFT measured H100-only.

## 🏆 Headline: FIRST STRICT DOMINANCE of the project

**3B G2n8 + anchor m128 + sink1 strictly dominates Qwen2.5-7B-Instruct native:**
- Quality: pooled(Q,CNLI) Δ=+.062, CI95 [+.027, +.097], P(Δ>0)=1.000 (n=300 paired)
- Speed: 1401 ms vs 1453 ms @32k — **confirmed on a second rig** (1410 vs 1462; identical
  52 ms margin; sink1 cost unmeasurable)
- Split disclosed: CNLI-carried (+.150 CI-separable); QuALITY statistical tie (−.027
  [−.073,+.020]) — round-3's significant −.066 deficit is CLOSED.
- Panels: LongHealth .587 (recovered from round-3 collapse; still below 7B-native .813 —
  the honest pooled-4 caveat), bamboo .810.

## Verdict table (all lines)

| line | headline arm | pooled n300 | 4-bench | TTFT @32k | vs target | verdict |
|---|---|---|---|---|---|---|
| **3B** | m128+sink1 | **.678** | LH .587 / bam .810 | **1401/1410 (2 rigs)** | 7B native .616 @1453/1462 | **STRICT DOMINANCE** |
| **7B** | m1024+sink1 | .757 | LH .727 / bam .833 | 2803 | 14B native .765 @3267 | **PARITY** (−.008 [−.048,+.032]) at 1.17× faster — 80% of the old −.038 gap closed |
| 14B | r64 m1024+sink1 | .740 (n150) | LH .733 / bam .821 | 4679 | 32B native .794 | no dominance; pooled-2 ties the old champion, **pooled-4 best-ever 14B arm** (no collapse bench) |

## What the port established (three-line replicated unless noted)

1. **Coverage was the binding data constraint.** The generic-mix + self-study corpus fixed
   both round-3 blockers simultaneously: QuALITY deficits (3B: −.066→tie) and the LongHealth
   collapse (7B .550→.727, 3B recovered, 14B .553→.733 at r64). "Transfer-fails-format" was
   really "transfer-was-never-trained-on-multi-speaker/structured contexts".
2. **sink1 is load-bearing under ν8**: bare anchor arms collapse to chance (7B .307, 3B .317,
   14B .253); the 1-token native sink splice recovers +.3–.5 pooled at zero measurable TTFT.
   The interaction FLIPPED on 14B vs round-2 (old map: sink1 hurt). Mechanism: wider bands
   inject more of the pathological position-0 KV (W5-diag norms 30–40×).
3. **ν8 was never "bad" — FineWeb was.** Round-1's ν8 rejection was a data artifact, exactly
   as the lily report's coverage analysis predicted.
4. **Held-out distill KL STILL doesn't rank across lines**: 14B had the best KL (.1009) and
   the worst evals (.587) — now demonstrated on self-study data too (round-0..3 showed it on
   FineWeb). It remains valid only for checkpoint selection within a run.
5. **14B capacity story completes**: rank16 regression (.587) → r64 recovers exactly the old
   champion (.740) with the collapse bench fixed. The mapping layer, not data, binds the
   largest source; rank is its knob (r64 peak, r128 overshoot per round-2).
6. **Stage-1 suffstats are ν-independent** (accumulator = full source Gram): ν sweeps are
   free at stage-1. 7B ν8 base solved in 630 s on CPU.

## Costs and engineering notes
- 72B self-study generation: 1,380 prompts in ~10 min on 4 vLLM shards (pre-generated once,
  shared by all lines; per-row seeds + params in manifest for byte-reproducibility).
- ν8 map TTFT cost vs ν4: +75–80 ms @32k (measured early via stage-1-only bases — the
  eval-farm trick that answered budget questions hours before any fit finished).
- lily host (68.209.74.213) GPUs down all round (fabric manager, CUDA 802) — needs console
  reboot. Hosts lack GitHub/inter-host auth; all code/artifacts relayed via control host.

## Open items (ranked)
1. 3B pooled-4 dominance: LongHealth .587 vs 7B-native .813 is the remaining gap — next
   data-coverage iteration (more structured/medical-record-like families) or per-bench anchor.
2. 7B strict dominance vs 14B native: −.050 QuALITY is the whole residual — sink1-aware
   distillation (train WITH the spliced sink) or m2048 anchor are the declared one-knob arms.
3. Port G2n8 to the 1.5B line (never re-fit since round 0; the fast-extreme of the frontier).
4. Seed replicate of the 3B strict-dominance fit (single fit seed; eval rows are n=300 but
   the mapper itself is one draw).
5. lily's exposure-amplification diagnosis applies to our generation-regime evals (untested
   at 72B): letters-mode claims hold; generation claims need their drift metric first.

## Artifacts
ROUND4-{DATA,7B,3B,14B,EVALFARM}.md, SUMMARY-TABLE.md, raw/ (60+ JSONs: eval ladders,
dominance verdicts, two-rig TTFT, corpus manifests), sweeps/1018_g2n8_*.json, the merged
round4-g2n8 branch (lily ∪ manifold capabilities, both test suites green).
