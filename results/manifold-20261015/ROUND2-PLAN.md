# 1016 round 2 — 4-hour parallel iteration (7B / 14B / 32B → 72B)

Owner request 2026-10-16 01:35Z: keep iterating ~4 h, all GPUs free, parallelize;
add a 32B→72B line.

## What round 1 established (apply, don't re-litigate)
- Anchor-tail recompute m≈1024 is the one reliable win (QuALITY esp.); m=2048+
  displaces useful mapped context. Sink token 0 is pathological; native sink splice
  is exact and free (only matters near full recompute so far).
- Capacity is the binding training knob for big sources (14B: r16→r64 = +.09/+.05);
  ν4 binds for 7B (28 layers); global-moment/manifold losses, Recolor base, Muon,
  on-policy, warped windows: all negative. Held-out distill KL rank-orders arms
  within a source.
- Eval protocol everywhere: letters n=150, ctx split, QuALITY+ContractNLI, seed 0.

## Round-2 arms (one worker per source, one host each)

### Worker 32B — deepseek_host (8×H100), new line
Baseline: 32B→72B v0 (1013 recipe, k2 r16): .580/.667. 32B native: .880/.720.
1. `1016_32b_r64`: rank 16→64 (capacity was the win for the other deep source).
   Stage-1 base cache exists (`ridge_distill_base-5b5f7d1a73df8d9d`); reuse it.
   Note: 32B stage-1 moments needed CPU fit historically; the base is already fit,
   so only the distill stage runs (GPU).
2. Anchor sweep m ∈ {64, 256, 1024} × {existing v0 mapper, then the r64 mapper}.
3. If time: `1016_32b_r64_s480` (steps 160→480; 64-layer source may need longer).

### Worker 14B — hannah (4×H100), push the champion
Baseline: r64 .720/.660; +anchor1k .767/.713 (campaign best).
1. `1016_14b_r128`: rank 64→128 (test whether capacity is still unsaturated).
2. Fine anchor grid on the EXISTING r64 mapper: m ∈ {512, 768, 1536} both benches
   (bracket the m=1024 optimum; round 1 only had 256/1024/2048).
3. sink1-native + anchor1024 combo on r64 (free, removes the pathological token).
4. If r128 lands and beats r64: anchor m=1024 on r128.

### Worker 7B — nipun (4×H100), close the gap differently
Baseline: ν4 .680/.687; +anchor1k .753/.680.
1. `1016_7b_nu4_r64_s640_lr15`: round 1 showed nu4+r64 underfits at 160 steps and
   budget alone (steps640, lr 3e-4) did not rescue it — try lr 1.5e-4 WITH steps 640
   (gentler late training often fixes exactly this composition failure mode).
2. Fine anchor grid on ν4: m ∈ {512, 768, 1536} both benches.
3. `1016_7b_nu4_steps480`: ν4 alone, 3x steps (never tried: steps480 was only run
   on the v0-composition stack).
4. If time: sink1+anchor1024 on ν4.

### Coordinator extras (megha, 2×H100)
- Measured end-to-end 32k TTFT for the anchor arms (A prefill + map + B recompute
  of m tokens + 1-token decode) to replace the estimated points in the frontier.
  (Needs a 72B host slot at the end: run on whichever of hannah/nipun frees first;
  megha hosts source-side timing.)

## Discipline
Round-1 rules apply (single knob, seed 0, SHAs + configs committed, raw JSONs in
results/manifold-20261015/raw/, write-ups per worker: ROUND2-{32B,14B,7B}.md).
Hard stop: report whatever exists at ~4 h. Frontier v4 + REPORT.md at the end.
