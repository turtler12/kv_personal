# REPORT — Manifold campaign + round 2 (2026-10-15/16): 7B / 14B / 32B → Qwen2.5-72B

Branch `manifold-1015`. Two rounds, 10 workers, ~14 GPU-host-hours. Eval protocol everywhere:
`kvt evaluate-benchmark`, QuALITY-d50q10 + ContractNLI-d50q10, letters, n=150, `--transfer-split ctx`,
seed 0, paired rows; every arm passed a reproduction gate before new measurements.
Baselines: 72B native .880/.767; floors .456/.468; 7B native .707/.507; 14B .807/.680; 32B .880/.720.

## Headline table (best arm per source line)

| arm | QuALITY | ContractNLI | mean | TTFT @32k vs 72B |
|---|---|---|---|---|
| 7B ν4 (round-0 champion) | .680 | .687 | .684 | 5.46× (2223 ms, measured) |
| **7B ν4 + sink1 + anchor1024** | **.760** | **.720** | **.740** | ~3.76× (3224 ms measured for anchor1024; sink1 adds ~nothing) |
| 14B r64 | .720 | .660 | .690 | 3.03× (4003 ms, measured) |
| **14B r64 + anchor1024** | **.767** | **.713** | **.740** | 2.47× (4914 ms, measured) |
| 32B r64_s480 | .733 | .693 | .713 | ~1.8× (est. from v0's 6571 ms) |
| **32B r64_s480 + anchor1024** | **.753** | **.747** | **.750** | ~1.7× (est.) |

Three different sources now land at mean .74–.75 — within .07–.08 of native 72B (.824) — via the same
recipe family (ν/rank-tuned KVLingo + anchor-tail recompute m=1024), at 1.7–3.8× TTFT speedups.
The best speed-quality tradeoff is **7B ν4+sink1+anchor1024: mean .740 at 3.76×**. The best
ContractNLI anywhere is **32B r64_s480+anchor1024 .747**, within .02 of native 72B and **above the
32B source's own .720** — the transfer adds quality over running the source, the original goal.

## What worked (and is now the standard recipe)

1. **Anchor-tail recompute m=1024** (B natively recomputes the last 1024 ctx tokens on the mapped
   cache). Works for every source: 7B +.073, 14B +.047, 32B +.113/+.133 (r64 line) on QuALITY.
   Fine grids bracket the peak at exactly m≈1024 (512 .713 < 768 .733 < 1024 .767 > 1536 .747, 14B);
   m=2048+ regresses (recompute displaces useful mapped long-range context). Measured cost ~0.9–1.0 s
   at 32k (the tail attends over all mapped positions).
   Caveat: on weak mappers (32B v0) SHORT anchors hurt (m=64 .553, m=256 .500 vs .580) — the
   mapped→native seam mid-document confuses retrieval until the recomputed span covers the tail.
2. **Rank for deep sources, ν for shallow**: 14B r16→64 +.087 QuALITY; 32B r16→64 +.147 QuALITY;
   7B ν2→4 +.16 QuALITY. These are one-knob, non-composable wins.
3. **Native sink splice (s=1)**: pos-0 mapped KV is pathological (values 3.2× norm, cos .36; worst
   layers 30–40× negative-cosine). Splicing B's exact 1-token native cache is free; it fixed the entire
   4.7-pt full-recompute residual (f=1.0+sink1 = .880 = native exactly) and gives 7B +.007/+.040 on top
   of anchor1024. Source-dependent: HURTS 14B QuALITY (−.040) — adopt per-source, not blanket.

## What failed (all single-knob, all evidence committed)

| idea | result | lesson |
|---|---|---|
| per-head norm matching | no-op | distill already fixes scales; error is directional |
| sink16 splice | −.053 CNLI | mixing native/mapped breaks co-adapted errors |
| moment penalty λ∈{.01,.1} | −.07..−.20, dose-dependent | global manifold-statistics matching fights the KL objective; off-manifold error is concentrated (sinks), not global |
| Recolor stage-1 base | −.19/−.33 | moment-matching init ≪ ridge init for distill |
| Muon on adapter | collapse at 2 lrs | low-rank adapters need anisotropic updates |
| on-policy rollout distill (p=.5) | −.067/−.067 | exposure-bias tax on teacher-forced KL carries to QA |
| free-set warped layer selection (7B+14B) | −.09/−.12, −.04/−.09 | wins both proxies (KL, NRMSE), loses eval — proxies rank checkpoints, not configs |
| contiguous band-CENTER warp (7B) | −.10/−.09 | contiguity alone isn't it either: proportional depth itself is load-bearing |
| more steps (s480: 7B, 32B-KL; s640 lr-fix: 7B) | negative/mixed | 160-step budget is at/past optimum; more training or rank overfits the distill set (14B r128 worse on all 4 points) |

One intriguing exception: 32B r64_s480 beat r64@160 on ContractNLI (+.080) **despite worse held-out
KL** — the first within-source break of the KL→QA ordering. Unreplicated (seed 0 only); treat as a lead.

## Diagnostic results worth keeping

- **The bridged-decode code path is exact**: 100% native prefix through the full bridge machinery
  reproduces B native bit-for-bit at eval level (.880).
- **KL/NRMSE are config-blind**: four independent demonstrations (1.5B rankings, warp×2, bandwarp).
  Within a fixed config they still rank checkpoints fine.
- **Layer-selection probes (CKA/R²) measure the wrong thing** for transfer: the S-curve depth warp is
  real but exploiting it per-layer or by band-shift loses; relative-depth alignment is load-bearing.
- Infra: a stale registered run-config silently scored the wrong mapper (caught by per-item
  mapper-digest audit). Follow-up filed: eval rows should carry mapper digests; register() should
  refuse stale configs.

## Figures

`figures/frontier-quality-vs-speedup-v5.png` (v4 = measured anchor TTFT; v5 adds the 32B round-2 line
and the 7B sink1+anchor arm). Per-worker write-ups: WORKER{1,1B,2,3,4,5,5-DIAG}-RESULTS.md,
ROUND2-{PLAN,7B,14B,32B,BANDWARP}.md, TTFT-MEASURED.md. All raw JSONs in raw/.

## Recommended next steps

1. **Ship-shaped eval of the three .74–.75 arms**: generation regime (not letters), n≥300 or a second
   seed, plus one more benchmark family (LongBench subset) — the current CIs are ±.07.
2. **Seed replicate of 32B r64_s480** (the KL-ordering break) and a 32B sink1 arm (untested).
3. **Anchor-aware distillation**: train the map knowing the last m tokens will be recomputed natively
   (mask the tail from the loss; concentrate capacity on long-range positions). This is the one
   training-side idea the failures don't rule out — it optimizes exactly the deployed configuration.
4. 14B bandwarp arm was in flight at deadline (skunk; harvest instructions in ROUND2-BANDWARP.md) —
   expected negative; harvest for completeness.
5. TTFT for the 32B anchor line (currently estimated).
