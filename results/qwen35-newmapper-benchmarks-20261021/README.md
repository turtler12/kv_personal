# Qwen3.5-9B → Qwen3.8-27B learned-mapper benchmark checkpoint

Checkpoint: 2026-10-21 12:23 PDT

## What is being compared

All mapped arms use the repository's public `kvt evaluate-benchmark` interface with the same source and receiver models, BF16, `ctx` transfer, and M0 unless stated otherwise.

- **KL control**: stage-2 continuation-KL refinement without an explicit DeltaNet-state term.
- **State 0.03**: continuation KL plus a 0.03-weight typed DeltaNet recurrent-state objective.
- **Transition 0.10**: continuation KL plus a differentiable one-step native receiver transition objective.

## Completed real evaluator results

| Benchmark | n | Qwen3.5 native | Qwen3.8 native | KL control mapped | State 0.03 mapped | Transition 0.10 mapped |
|---|---:|---:|---:|---:|---:|---:|
| HellaSwag | 500 | 85.0% | 89.2% | **68.0%** | 66.8% | running |
| PIQA | 500 | 88.2% | 88.8% | running | **76.8%** | running |
| ARC-Challenge | 500 | 95.2% | 98.4% | 92.2% | **93.0%** | running |
| QuALITY M0 | 500 | 81.2% | 88.4% | **68.0%** | 66.4% | 66.0% |
| BAMBOO PaperQA M0 | 84 | 85.7% | 88.1% | **85.7%** | running | running |

On the three currently matched benchmarks, the control averages **76.1%** mapped accuracy and State 0.03 averages **75.4%**. State-aware training improves ARC by 0.8 points, but loses 1.2 points on HellaSwag and 1.6 points on QuALITY. This is not yet evidence that the state loss improves downstream transfer.

## Active hypotheses

The campaign now occupies all 12 H100s on Deepseek and Hannah, in addition to the still-running jobs on Nipun, Megha, and David:

1. Complete the three-way M0 comparison on short QA, ContractNLI, BAMBOO, and LongHealth.
2. Test all three learned objectives on LongBench2.
3. Test whether replaying a native 1,024-token suffix repairs the handoff on QuALITY, BAMBOO, and LongHealth.

The first attempted recycled launches used a fresh cache root and exposed a missing LongBench2 raw-cache dependency. Those processes were stopped and relaunched against the populated canonical host caches. The repaired jobs were verified with 69–73 GB HBM residency per GPU and no immediate tracebacks.

## Current conclusion

The learned artifacts are real and executable, but **no DeltaNet-aware objective has beaten the KL control overall yet**. The strongest completed result is KL-control BAMBOO at **85.7% mapped versus 88.1% receiver-native**, or **96.2% chance-adjusted retention**. Candidate selection remains open until the matched long-context and native-repair rows finish.

## Evidence

Raw evaluator logs are in `raw/`. `SHA256SUMS` freezes the current completed evidence. Training artifact provenance and objectives are documented in `../qwen35-component-replay-full-20261020/training-launch-20261021.md`.
