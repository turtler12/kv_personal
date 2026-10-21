# Qwen3.5-9B → Qwen3.8-27B learned-mapper benchmark checkpoint

Checkpoint: 2026-10-21 12:30 PDT

## What is being compared

All mapped arms use the repository's public `kvt evaluate-benchmark` interface with the same source and receiver models, BF16, `ctx` transfer, and M0 unless stated otherwise.

- **KL control**: stage-2 continuation-KL refinement without an explicit DeltaNet-state term.
- **State 0.03**: continuation KL plus a 0.03-weight typed DeltaNet recurrent-state objective.
- **Transition 0.10**: continuation KL plus a differentiable one-step native receiver transition objective.

## Completed real evaluator results

| Benchmark | n | Qwen3.5 native | Qwen3.8 native | KL control mapped | State 0.03 mapped | Transition 0.10 mapped |
|---|---:|---:|---:|---:|---:|---:|
| HellaSwag | 500 | 85.0% | 89.2% | 68.0% | 66.8% | **70.6%** |
| PIQA | 500 | 88.2% | 88.8% | pending | **76.8%** | 69.2% |
| ARC-Challenge | 500 | 95.2% | 98.4% | 92.2% | **93.0%** | 92.2% |
| QuALITY M0 | 500 | 81.2% | 88.4% | **68.0%** | 66.4% | 66.0% |
| ContractNLI M0 | 500 | 67.4% | 67.6% | **58.0%** | 56.0% | **58.0%** |
| BAMBOO PaperQA M0 | 84 | 85.7% | 88.1% | **85.7%** | **85.7%** | **85.7%** |
| LongHealth M0 | 200 | 85.5% | 85.5% | 81.0% | 80.0% | **81.5%** |

Across the six fully matched benchmarks, mapped accuracy averages **75.5% control**, **74.7% State 0.03**, and **75.7% Transition 0.10**. Chance-adjusted retention averages **81.3%**, **79.5%**, and **81.6%**, respectively. Transition-aware training currently edges the control by only 0.2–0.3 points overall, which is too small to call a robust win. Its clearest gain is HellaSwag (+2.6 points over control), while its PIQA result is substantially worse than State 0.03.

## Active hypotheses

The campaign now occupies all 12 H100s on Deepseek and Hannah, in addition to the still-running jobs on Nipun, Megha, and David:

1. Complete the three-way M0 comparison on short QA, ContractNLI, BAMBOO, and LongHealth.
2. Test all three learned objectives on LongBench2.
3. Test whether replaying a native 1,024-token suffix repairs the handoff on QuALITY, BAMBOO, and LongHealth.

The first recycled launches exposed two integration assumptions: LongBench2 expected its canonical raw-data cache, and evaluator result caching defaulted to the unwritable `/workspace/lambda_OT` path. The first failures were preserved in the remote logs. All jobs were repaired by using the populated model/data cache plus an explicit per-job writable `KVT_CACHE_ROOT`; the v3 launches were verified with 52–73 GB HBM residency and no immediate tracebacks.

## Current conclusion

The learned artifacts are real and executable. **Transition-aware training is the current numerical leader, but only marginally:** 75.7% average mapped accuracy versus 75.5% for the KL control across six matched benchmarks. The explicit state-only objective is currently worse overall. The strongest individual result remains all three candidates on BAMBOO at **85.7% mapped versus 88.1% receiver-native**, or **96.2% chance-adjusted retention**. Final selection remains open until LongBench2 and the 1,024-token native-repair rows finish.

## Evidence

Raw evaluator logs are in `raw/`. `SHA256SUMS` freezes the current completed evidence. Training artifact provenance and objectives are documented in `../qwen35-component-replay-full-20261020/training-launch-20261021.md`.
