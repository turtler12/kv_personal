# Post-hoc H100 latency benchmark

This directory is separate from the immutable historical result. It measures the selected rank-8 residual checkpoint after the original run because that run did not instrument constructor, backward, or residual-only inference timing.

## Observed result

Real 1,023-token WikiText prefix, Qwen3-4B sibling models, selected checkpoint, k=8 ridge mapper, FP32 residual, and one NVIDIA H100 80 GB:

| Phase | p50 | p95 |
|---|---:|---:|
| Residual only | 16.572 ms | 16.691 ms |
| Ridge only | 73.741 ms | 74.124 ms |
| Ridge + residual | 90.078 ms | 91.998 ms |
| Construct module, load already-resident CPU state, transfer to H100 | 4.462 ms | 4.524 ms |
| Ridge transfer including one target boundary token | 97.225 ms | 100.916 ms |
| Ridge + residual transfer including one target boundary token | 114.178 ms | 146.115 ms |
| Full target-model prefill baseline | 27.780 ms | 27.848 ms |

The residual adds 16.337 ms to the mapper median, or 22.2% over ridge alone. In the public phase benchmark, it adds 16.953 ms to end-to-end transfer p50, or 17.4%. The corrected transfer is 4.11x slower than full target prefill in this implementation on H100, so it does not satisfy a latency-based production case despite the 11.05% relative KL32 reduction.

## Scope and provenance

- The benchmark uses the project's `synchronized_benchmark` and `benchmark_transfer_phases` interfaces, actual model checkpoints, the selected residual checkpoint, actual k=8 mapper, actual WikiText chunk 101, production cache mapping/residual functions, and an actual target-model boundary decode.
- The baseline callable is a full target-model prefill. It is not target-cache reinjection.
- Source prefill is excluded from transfer timing by the public API.
- GPU 0 was occupied by an unrelated functional benchmark. Both source and target models for this benchmark were resident on otherwise isolated GPU 1. Source prefill happens before timing. All timed mapping, residual, boundary, and target-prefill work runs on GPU 1.
- This is H100 evidence. Declared product latency gates target L40S, so these numbers are a hardware deviation and must not be used as L40S gate results.
- Production worktree HEAD was `d08c0c9a65e36068d242c29fccf440f3e81507d5` with uncommitted files. Exact remote source and input-artifact hashes are recorded in `PROVENANCE.json`; hashes for the preserved local evidence are in `SHA256SUMS`.
- The constructor measurement excludes `torch.load` disk I/O. It starts from the CPU checkpoint payload already resident in memory.
- `latency.json` contains every raw synchronized timing sample.

## Public acceptance boundary

The saved residual latency cell was also passed to the project's public `build_verdict_report` interface with the real sibling-arm evaluation and six passed implementation gates. The official default interface correctly rejected it with `latency result prefix 1023 does not match 8192`, because the declared acceptance path requires an 8,192-token L40S result. As a clearly labeled diagnostic only, applying the same numeric thresholds at 1,023 tokens passed the 250 ms p50 and 400 ms p95 absolute limits but failed both 2x speedup gates: observed speedups were 0.243x p50 and 0.191x p95. `public-verdict.json` preserves those checks and caveats.

## FLOP context

The residual's two rank-8 linear projections for keys and values across 36 layers cost 1,179,648 MAC per token, or 2,359,296 FLOP per token under the two-FLOP-per-MAC convention. At 1,023 tokens this is 2.414 GFLOP for the matrix multiplies. Including explicitly countable RoPE arithmetic and additions gives about 2.715 GFLOP, excluding trigonometric lookup/generation, casts, allocation, and memory traffic. The 16.6 ms latency despite low FLOPs reflects many small per-layer kernels, RoPE, casts, Python dispatch, allocation, and memory traffic rather than dense-matmul compute saturation.

## Historical timing caveat

The original run did not time `loss.backward()` separately. The selected 80 training steps took 452.238 seconds including prefills, 32-step rollouts, backward, optimizer updates, periodic validation, and checkpointing. No honest isolated backward duration can be recovered from the preserved artifacts.
