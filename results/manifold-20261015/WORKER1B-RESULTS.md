# Worker 1b — anchor-tail saturation sweep (QuALITY only)

Date 2026-10-15, follow-up to WORKER1-RESULTS.md. Host hannah (4×H100), branch
`manifold-1015`, code commit `fec4e53c` (adds `--native-window-frac`: per-document
m = int(L·frac), same clamp to L−1 as integer m; +3 CPU tests, 16/16 pass locally and
on hannah). Same protocol and artifact as Worker 1: quality_d50q10, letters, n=150,
ctx split, prefill q25-7B → decode q25-72B (KVT_SHARD cuda:0,1,2, driver cuda:3),
ν4 mapper rc-6bd2e414ba68, seed 0. ContractNLI not rerun (flat/negative in Worker 1).

## Accuracy vs anchor window (paired Δ vs ν4 ctx baseline .680; 2000 whole-document bootstrap resamples, 15 docs × 10 q)

| arm | QuALITY | Δ paired [95% CI] | median added TTFT ms vs m=0 |
|---|---|---|---|
| m=0 (baseline) | .680 | — | 0 (TTFT 529 ms) |
| m=64 (W1) | .720 | +.040 [+.007, +.073] | ~small |
| m=256 (W1) | .707 | +.027 [−.027, +.080] | ~40 |
| m=1024 (W1, re-timed) | .753 | +.073 [+.007, +.140] | +205 |
| m=2048 | .767 | +.087 [+.007, +.167] | +463 |
| **m=4096** | **.833** | **+.153 [+.093, +.213]** | +988 (TTFT 1519 ms, 0.88× native) |
| f=0.5 (L/2, median w 3327) | .800 | +.120 [+.073, +.167] | +799 |
| f=1.0 (L−1, recompute all) | .833 | +.153 [+.087, +.227] | +1647 (TTFT 2174 ms > B native 1320 ms) |

References: B native (72B) .880 [.827, .933]; A native (7B) .707. Normalized recovered
headroom of m=4096: (.833 − .707)/(.880 − .707) = **.73** (W1 best was .27 at m=1024).
Latency: inline single-shot TTFT (`--latency`, `ttft-inline-v1`), per-item paired median,
n=150; full analysis in `raw/anchor-saturation-analysis.json`.

## Degradation at m ≥ L (clamping, verified)

`split_ctx_window` clamps w = min(m, L−1) so A always keeps ≥1 bridged token: there is no
full-native fallback, the "recompute everything" arm still consumes a 1-token mapped
prefix. QuALITY d50q10 context lengths (q25-72B tokenizer): 15 docs, min 3309 / median
6654 / max 7551 tokens. Per-arm effective windows (`raw/anchor-saturation-analysis.json`):
m=4096 clamps 1 doc (the 3309-token one, to 3308); f=1.0 clamps all 15 docs to L−1;
m=1024/2048 and f=0.5 never clamp. So m=4096 and f=1.0 are near-identical arms on the
short doc but differ on long docs (4096 vs up to 7550 recomputed tokens) — and score
identically (.8333), see below.

## Read

1. **The curve saturates around m≈4096, below native.** .680 → .753 (1024) → .767 (2048)
   → .833 (4096) → .833 (f=1.0, L−1). The sanity arm (recompute everything, A contributes
   one token) lands at .833, NOT at B native .880: the expected "native-equivalent" check
   fails by ~4.7 pts. The residual is attributable to the remaining mapped prefix tokens
   (even 1 mapped token at position 0 — an attention-sink position — plus RoPE/geometry of
   decoding on a bridged cache) rather than to mapped content, since f=1.0 has essentially
   no mapped content left. Anchor recompute therefore cannot close the last ~.05 of the
   gap; its ceiling on QuALITY is ≈.83.
2. **Knee of the tradeoff: m≈2048.** Added TTFT grows linearly with recomputed
   tokens (~0.23 ms/token of B prefill): m=1024 +205 ms (1.8× faster TTFT than native B),
   m=2048 +463 ms (1.33×), f=0.5 +799 ms (1.03×, break-even), m=4096 +988 ms (0.88× —
   already slower than native TTFT), f=1.0 +1647 ms (0.64×). So every arm past ~f=0.5 is
   dominated on latency by just running B natively; the useful operating range is
   m ≤ ~3000 (below TTFT parity) and the best quality-per-added-ms points are m=1024
   and m=2048. (Caveat: TTFT ignores the memory/prefill saving of reusing A's cache when
   A's prefill is already sunk, e.g. cascade serving — there m=4096 can still make sense.)
3. **f=0.5 (.800) sits between m=2048 and m=4096**, consistent with its median effective
   window of 3327: accuracy tracks recomputed-token count, not the fraction per se.

## Verdict

Anchor-tail recompute on QuALITY saturates at **.833 (~73% of the 7B→72B headroom)
around m≈4096**, and provably cannot reach native (.880) even at m=L−1. But by m=4096 the
arm's TTFT already exceeds native B's (0.88×): as a latency-saving arm it only makes sense
at m ≤ ~2048 (.767, 1.33× faster) or m=1024 (.753, 1.8× faster); beyond ~f=0.5 it is
dominated by running B natively unless A's prefill cost is sunk.

## Artifacts

- raw: `raw/anchor-q25-7B-q25-72B-quality_d50q10-{m2048,m4096,f0.5,f1}.json`
  (each includes inline TTFT fields), `raw/anchor-latency-rerun-{m0,m1024}.json`
  (re-timed W1 points, accuracies reproduce W1 exactly: .680 / .753)
- analysis (paired deltas, per-item latency medians, doc lengths, effective windows):
  `raw/anchor-saturation-analysis.json` (`tools/anchor_saturation_report.py`)
- code: `kvt/evaluate_benchmark.py` (`--native-window-frac`), `tools/anchor_eval.py`
  (`--anchor-fracs`), `tests/kvt/test_manifold_arms.py` (+3 window_frac tests)
