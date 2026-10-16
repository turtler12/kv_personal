# Round 2 — Worker 32B: 32B→72B anchor grid + rank-64 capacity arm

Branch `manifold-1015`, host deepseek_host (8×H100). Code 98901342 (checkout ~/kv_32b,
shared mapper store KVT_ROOT=~/kvt). Eval protocol as everywhere: `kvt evaluate-benchmark`,
letters, n=150, `--transfer-split ctx`, quality_d50q10 + contractnli_d50q10, seed 0, paired
rows (A→A 32B .880/.720, B→B 72B .880/.767 reproduced on every row; floors .456/.468).

## Headline table (A→B ctx accuracy)

| arm | QuALITY | ContractNLI | notes |
|---|---|---|---|
| 32B native (A→A) | .880 | .720 | |
| 72B native (B→B) | .880 | .767 | |
| **v0 mapper (1013 recipe, k2 r16, rc-a11b3dc31fd7)** | **.580** | **.667** | m=0 gate reproduced exactly |
| v0 + anchor m=64 | .553 | .667 | QuALITY WORSE |
| v0 + anchor m=256 | .500 | .660 | QuALITY worse still |
| v0 + anchor m=1024 | **.693** | **.693** | +.113 / +.027 |
| r64 (1016_32b_r64, rc-a8f1502cbf38) | .727 | .613 | KL .1853; QuALITY +.147, ContractNLI −.054 |
| **r64 + anchor m=1024** | **.740** | **.740** | best 160-step line |
| r64_s480 (1016_32b_r64_s480, rc-a49e49ef820c) | .733 | .693 | early stop @125, KL .2067 |
| **r64_s480 + anchor m=1024** | **.753** | **.747** | campaign-best 32B line |

## Arm 1 — anchor-tail recompute on the v0 mapper (no training)

`tools/anchor_eval.py`, m ∈ {0, 64, 256, 1024}, prefill q25-32B decode q25-72B,
run-config `sweeps/1015_generic_kvlingo.json` (run_hash a11b3dc31fd7 = the stored v0
selection config; mapper mapper-k2-l0.01-s16-std0-6d7310934058-ridge_distill).

- Gate: m=0 reproduces .580/.667 exactly. ✓
- m=1024 is again the reliable QuALITY win (+.113 → .693), consistent with 7B (+.073)
  and 14B (+.047) round-1 anchors; ContractNLI gets a smaller +.027.
- NEW for this source: small anchors HURT QuALITY (m64 .553, m256 .500 vs .580).
  7B/14B never showed a non-monotonic dip this deep. Interpretation: the v0 32B mapper's
  mapped tail is better than a short native re-anchor boundary — recomputing a short
  suffix creates a mapped→native seam mid-document that confuses retrieval until the
  recomputed span is long enough (1024) to cover the question-relevant tail.

## Arm 2 — rank 16→64 (1016_32b_r64)

Single-knob capacity arm on the v0 recipe (`sweeps/1016_32b_r64.json`, distill rank 16→64,
everything else identical; run_hash a8f1502cbf38 — same hash family as the 14B
`1015v_rank64.json` precedent). Stage-1 base reused from cache
`ridge_distill_base-5b5f7d1a73df8d9d` (held-out NRMSE 0.4149; the fit requires
`--fit-device cpu` + `KVT_STAGE1_MOMENTS=force` to rebuild the cached key — without
those flags it recomputes stage-1 from scratch and OOMs on a 4-GPU layout).

Only the distill stage ran (~40 min on GPUs 0-3, ~14 s/step): 160/160 steps, no early stop,
best held-out distill KL **0.1853 @ step 159** (v0 r16 reference: 0.200), still descending at
the cap. Mapper digest `3b3ad3415344`, store
`mapper-k2-l0.01-s16-std0-2757de4fa3c3-ridge_distill.safetensors`.

Eval (m=0): QuALITY **.727** (+.147 over v0 .580 — capacity, not fidelity, was binding for
this source too, same as 14B r16→r64), but ContractNLI **.613** (−.054 vs v0 .667). The
rank-64 adapter buys narrative QA headroom at some cost on the contracts bench, mirroring
the 14B r64 pattern (.720/.660: QuALITY up, ContractNLI below its champion).

With anchor m=1024 the trade disappears: **.740/.740**, the best 32B→72B numbers of the
campaign on both benches (vs 32B native .880/.720 and 72B native .880/.767 — ContractNLI is
now ABOVE the 32B source's own .720). Normalized recovered headroom on ContractNLI:
(.740−.720)/(.767−.720) = 0.43 above the source. KL ordering holds again:
.1853 → .727 QuALITY vs .200 → .580.

## Arm 3 — rank 64 + steps 480 (1016_32b_r64_s480)

`sweeps/1016_32b_r64_s480.json` (rank 64, steps 160→480, lr unchanged; run_hash
a49e49ef820c). Early-stopped at step 125/480 (patience 4), best held-out KL **0.2067 @ 105**.
Note the longer schedule means a longer warmup (warmup_frac 0.05 → 24 steps vs 8), so this is
NOT r64 trained longer — the lr trajectory differs, and it stopped EARLIER (125 vs 160) at a
WORSE held-out KL (.2067 vs .1853). Mapper digest `802e46ab74bb`.

Eval: **.733/.693** at m=0 — despite the worse KL, it beats r64's .727/.613 on ContractNLI by
+.080 and roughly matches on QuALITY. With anchor m=1024: **.753/.747**, the campaign-best
32B→72B line on both benches (ContractNLI above the 32B source's own .720; QuALITY at the 7B
+anchor champion level, ContractNLI well above every other source line).

This is the first clean break in the "held-out distill KL rank-orders QA" rule within a
source: KL .2067 > .1853 but QA is equal-or-better, driven entirely by ContractNLI. The
r64@160 checkpoint may be mildly overfit to the fineweb distill distribution in a way that
hurts contracts; the earlier-stopping s480 schedule avoids it. Worth a seed-1 replicate
before leaning on this.

## Reproducibility
- Configs: `sweeps/1016_32b_r64.json` (+ `sweeps/1016_32b_r64_s480.json`, authored for the
  optional step-extension arm).
- Raw JSONs: `raw/anchor-q25-32B-q25-72B-{quality,contractnli}_d50q10-m{0,64,256,1024}.json`
  (v0 mapper), `raw/anchor-r64-...-m{0,1024}.json` (r64), `raw/anchor-r64s480-...-m{0,1024}.json`
  (r64_s480), fit logs `raw/w32_fit_1016_32b_r64{,_s480}.log`, eval logs `raw/w32_anchor_{v0,r64,s480}.log`.
- Sharding: fit on GPUs 0-3 (`KVT_SHARD="q25-72B=cuda:0,1,2;q25-32B=cuda:2,3"`, driver
  cuda:3); evals on GPUs 4-7 (`KVT_SHARD="q25-72B=cuda:0,1,2"`, driver cuda:3 within the
  visible set). Note: 32B source + 72B driver share won't fit one 80GB card during learn;
  the 2-GPU 32B shard is required.
