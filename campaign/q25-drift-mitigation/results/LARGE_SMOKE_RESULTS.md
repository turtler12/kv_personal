# Q25 drift mitigation large smoke confirmation

## Protocol

The larger smoke test evaluates the same deterministic first **100 examples per benchmark** on ARC-Challenge, QuALITY, ContractNLI, and LongHealth. Every arm uses letter scoring. Native 3B, native 7B, refreshed 3B→72B transfer, and native 72B are compared on the exact same rows. The frozen transfer control with the original 128-token refresh is also rerun to measure the mitigation effect.

## Aggregate result

| Configuration | Four-task mean |
|---|---:|
| Native 3B | 0.6075 |
| Native 7B | 0.6750 |
| Frozen transfer, refresh 128 | 0.5100 |
| Frozen transfer, refresh 2,048 | **0.6000** |
| Native 72B | 0.8875 |

The 2,048-token receiver refresh improves the frozen transfer control by **+0.090 absolute** and **+17.6% relative**. The improvement replicates at five times the pilot sample size, but refreshed transfer remains 0.0075 below native 3B, 0.075 below native 7B, and 0.2875 below native 72B.

## Per benchmark

| Benchmark | Native 3B | Native 7B | Transfer + refresh 128 | Transfer + refresh 2,048 | Native 72B | Refresh gain |
|---|---:|---:|---:|---:|---:|---:|
| ARC-Challenge | 0.81 | 0.91 | 0.29 | 0.29 | 0.97 | +0.00 |
| QuALITY | 0.66 | 0.70 | 0.60 | **0.75** | 0.90 | +0.15 |
| ContractNLI | 0.22 | 0.27 | 0.54 | **0.69** | 0.80 | +0.15 |
| LongHealth | 0.74 | 0.82 | 0.61 | **0.67** | 0.88 | +0.06 |

## Interpretation

- Native refresh helps the three context-bearing tasks, with the largest gains on QuALITY and ContractNLI.
- ARC-Challenge is unchanged because its short-prompt form has no long context suffix for the 2,048-token receiver refresh to recompute.
- Refreshed transfer beats native 3B and native 7B on QuALITY and ContractNLI, but loses badly on ARC-Challenge and trails both on LongHealth.
- This confirms a task-conditional mitigation, not strict dominance or a general replacement for native inference.

## Evidence boundary

This is a 400-row, four-benchmark smoke confirmation per arm. It is materially stronger than the n=20 pilot, but it is not the full 12-benchmark campaign and does not include an aggregate paired bootstrap because the public evaluation artifact stores benchmark aggregates rather than per-example outcomes.
