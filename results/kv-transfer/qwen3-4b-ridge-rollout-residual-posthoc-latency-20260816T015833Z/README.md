# Post-hoc H100 residual latency benchmark

This directory is separate from the immutable historical experiment. The original run did not instrument constructor, backward, or residual-only inference latency, so these are post-hoc measurements using the selected checkpoint and mapper.

## Corrected measurements

Both comparisons use the same integration boundary as the public latency pipeline:

1. The source model has already produced a cache for the first `N-1` tokens.
2. Transfer maps that cache and applies the residual NN.
3. The target model processes token `N` using the transferred cache.
4. The baseline instead performs a fresh target-model prefill of all `N` tokens. It never reinjects a target cache.

| H100 p50 phase | 1,024 tokens | 8,192 tokens |
|---|---:|---:|
| Residual NN only | 16.850 ms | 21.626 ms |
| Ridge mapper only | 75.917 ms | 209.186 ms |
| Ridge + residual mapping | 92.169 ms | 230.612 ms |
| Ridge transfer, including target boundary token | 100.305 ms | 235.921 ms |
| Ridge + residual transfer, including target boundary token | 117.311 ms | 256.692 ms |
| Fresh target prefill | 28.404 ms | 237.002 ms |

At 1,024 tokens, adding the residual increases integrated transfer by `117.311 - 100.305 = 17.006 ms`, or **16.95%**. Corrected transfer is **4.13x the latency** of fresh target prefill at that short prefix.

At 8,192 tokens, adding the residual increases transfer by `256.692 - 235.921 = 20.770 ms`, or **8.80%**. Corrected transfer is **1.083x the latency** of fresh target prefill. The earlier 4.11x statement was therefore specific to the 1K prefix and must not be generalized to long prefixes.

## Correction to preliminary evidence

The preliminary post-hoc benchmark reported 97.225 ms ridge transfer, 114.178 ms corrected transfer, and 27.780 ms prefill. Those measurements used the right real models, mapper, checkpoint, cache, boundary decode, synchronization, and hardware, but labeled the `N-1 = 1,023` mapped-cache length as the prefix and prefetched only those 1,023 tokens in the baseline. The corrected public boundary uses a 1,023-token mapped cache plus one boundary token versus a full 1,024-token target prefill. The corrected figures are 100.305 ms, 117.311 ms, and 28.404 ms. The conclusion is nearly unchanged, but the corrected numbers supersede the preliminary ones.

## Public acceptance behavior

`public-verdict.json` passes the real 8,192-token H100 cell through the project's public `build_verdict_report` interface with the real sibling evaluation and six passed implementation gates.

- Transfer p50: **256.692 ms**, fails the `<= 250 ms` gate.
- Transfer p95: **256.829 ms**, passes the `<= 400 ms` gate.
- Speedup p50: **0.923x**, fails the `>= 2x` gate.
- Speedup p95: **0.928x**, fails the `>= 2x` gate.

The prefix and integration boundaries are acceptance-aligned. Hardware remains a declared deviation because product gates target L40S, while this benchmark used an H100 80 GB.

## Scope and provenance

- Real Qwen3-4B sibling checkpoints, selected rank-8 residual checkpoint, k=8 ridge mapper, and real WikiText validation tokens were used.
- Timed work ran on otherwise isolated H100 GPU 1. An unrelated process used GPU 0.
- Source prefill is excluded, exactly as specified by the public latency API.
- `latency.json` contains all corrected 1,024-token samples. `latency-8k.json` contains all 8,192-token samples.
- `benchmark.py` and `benchmark-8k.py` are the exact benchmark drivers.
- Exact remote source and input hashes are in `PROVENANCE.json`; local evidence hashes are in `SHA256SUMS`.

## FLOP context

The rank-8 residual has 1,179,648 parameters and costs 2,359,296 FLOP per cache token under the two-FLOP-per-MAC convention. Its matrix multiplies therefore cost about 2.414 GFLOP at 1,023 mapped tokens and 19.325 GFLOP at 8,191 mapped tokens. Explicitly countable RoPE and addition work raises these estimates, while trigonometric lookup, casts, allocation, and memory traffic are excluded.

## Historical training caveat

The historical run did not time `loss.backward()` separately. Its selected 80 steps took 452.238 seconds including prefills, 32-step rollouts, backward, optimizer updates, validation, and checkpointing. An isolated historical backward duration cannot be recovered.
