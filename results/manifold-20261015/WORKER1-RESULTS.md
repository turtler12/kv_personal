# Worker 1 — inference-time manifold arms (anchor recompute, sink splice, per-head norm matching)

Date 2026-10-15. Host hannah (4×H100), repo @ `47bd3104a74a90138a6a25a6c7d9096f03820a4a` (branch
`manifold-1015`), eval code commit `6d9a212c` (+ `47bd3104` wrapper fix).
Base mapper: 1015v_nu4 champion, run config `sweeps/1015v_nu4.json` (rc-6bd2e414ba68),
artifact `mapper-k4-l0.01-s16-std0-8570ac5a27d7-ridge_distill.safetensors`,
SHA-256 `4f406f00a692d8b519cdfe62c0f7d91f8473c0508158ae32ce64d42f4b2ab235`.

Protocol identical to the 1015 sweep: `kvt evaluate-benchmark`, prefill q25-7B → decode q25-72B
(sharded cuda:0,1,2, driver cuda:3), `--option-format letters`, `--transfer-split ctx`, n=150,
seed 0 rows, benchmarks quality_d50q10 + contractnli_d50q10. One knob per arm. No training.

**Correctness gates.** 13 new CPU exactness tests (`tests/kvt/test_manifold_arms.py`: splice
geometry, window-split clamps, norm-match math/idempotence) pass locally and on hannah; a fresh
`KVT_CACHE_ROOT` 10-example recompute of the m=0 arm matched the cached rows exactly; the full
m=0 point reproduces the champion baseline exactly (.680 / .687).

## Accuracy (n=150, acc; paired Δ vs the ν4 ctx baseline, 95% CI from 2000 whole-document bootstrap resamples, 15 docs × 10 questions)

| arm | QuALITY | Δ paired [CI] | ContractNLI | Δ paired [CI] |
|---|---|---|---|---|
| ν4 baseline (m=0 gate) | **.680** | — | **.687** | — |
| anchor m=16 (`win16`) | .687 | +.007 [−.040, +.047] | .647 | −.040 [−.073, .000] |
| anchor m=64 (`win64`) | .720 | **+.040 [+.007, +.073]** | .680 | −.007 [−.047, +.033] |
| anchor m=256 (`win256`) | .707 | +.027 [−.027, +.080] | .660 | −.027 [−.073, +.020] |
| anchor m=1024 (`win1024`) | **.753** | **+.073 [+.007, +.140]** | .680 | −.007 [−.060, +.047] |
| sink splice s=16 (`sink16`) | .713 | +.033 [−.020, +.080] | .633 | **−.053 [−.093, −.013]** |
| per-head norm match (`hnm`) | .687 | +.007 [−.053, +.067] | .680 | −.007 [−.053, +.033] |
| combo win1024 + hnm | .733 | +.053 [−.020, +.127] | .693 | +.007 [−.067, +.073] |

Reference points: 7B native .707/.507, 72B native .880/.767 (results/qwen72b-source-sweep-20261015).
Normalized recovered headroom (A→B − A)/(B − A) of the best arm per bench: QuALITY win1024
(.753 − .707)/(.880 − .707) = **.27** (champion was −.15); ContractNLI combo .693 → **.72**
(champion .69).

## Read

1. **Anchor recompute helps QuALITY, does nothing for ContractNLI.** QuALITY rises
   monotonically-ish with m (best +7.3 pts at m=1024, CI excludes 0; m=64 also significant at
   +4.0). ContractNLI is flat-to-negative at every m. QuALITY contexts are ~5k-token stories whose
   question-relevant content is spread out; recomputing the recency window natively seems to fix
   B's local attention structure. ContractNLI answers hinge on specific clauses anywhere in the
   contract, so a native tail doesn't target them.
2. **Sink splice s=16 is a wash and actively hurts ContractNLI** (−5.3 pts, CI excludes 0).
   Replacing mapped sink positions with B's exact native sink keys evidently perturbs the
   attention balance the distilled mapper was trained around rather than fixing it.
3. **Per-head norm matching is a no-op on accuracy** (±0.7 pts, tight CIs around 0). The ν4
   distill stage apparently already fixes per-head scale well enough that a global per-head RMS
   correction has nothing left to correct. Stats file:
   `raw/headnorm-q25-72B-16x2048.json` (16 held-out FineWeb selection docs × 2048 tokens).
4. **Combo (win1024 + hnm) ≈ win1024 alone** on QuALITY and the nominal best ContractNLI arm
   (.693), but its CIs include 0 on both; no evidence of synergy.
5. **Cost.** Anchor recompute at m=256 adds ~40 ms to the ~540 ms end-to-end ctx arm
   (1.07×; median of 3 docs × 3 reps, CUDA-synced, quality letters docs,
   `raw/latency-anchor-m256.json`). m=1024 costs proportionally more B-prefill but stays far
   below a full B prefill of the ~5k-token context.

## Verdict

The only clear winner is **anchor-tail recompute with a large window (m=1024) on QuALITY**
(+7.3 pts paired, CI positive) at modest inference cost; it still doesn't move ContractNLI, so
it is a benchmark-dependent patch, not a general manifold fix. Sink splice: reject. Per-head
norm matching: reject (no effect). The remaining .13 of QuALITY headroom and essentially all
ContractNLI headroom need training-time arms (Worker 2).

## Artifacts

- raw per-run JSONs: `raw/anchor-*.json`, `raw/sink16-*.json`, `raw/hnm-*.json`,
  `raw/combo-win1024-hnm-*.json` (also on hannah `~/results/manifold-20261015/`)
- paired-bootstrap deltas: `raw/paired-deltas.json`
- head-norm stats: `raw/headnorm-q25-72B-16x2048.json`
- latency: `raw/latency-anchor-m256.json`
- code: `kvt/arm.py` (`splice_native_sink`, `head_log_rms_stats`, `match_head_norms`),
  `kvt/evaluate_benchmark.py` (`split_ctx_window`, `--head-norm-stats`), `tools/anchor_eval.py`,
  `tools/capture_headnorm.py`, `tests/kvt/test_manifold_arms.py`
