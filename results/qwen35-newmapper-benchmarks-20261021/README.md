# Qwen3.5-9B → Qwen3.8-27B learned-mapper benchmark checkpoint

Checkpoint: 2026-10-21 12:42 PDT

## What is being compared

All mapped arms use the repository's public `kvt evaluate-benchmark` interface with the same source and receiver models, BF16, `ctx` transfer, and M0 unless stated otherwise.

- **KL control**: stage-2 continuation-KL refinement without an explicit DeltaNet-state term.
- **State 0.03**: continuation KL plus a 0.03-weight typed DeltaNet recurrent-state objective.
- **Transition 0.10**: continuation KL plus a differentiable one-step native receiver transition objective.

## Completed real evaluator results

| Benchmark | n | Qwen3.5 native | Qwen3.8 native | KL control mapped | State 0.03 mapped | Transition 0.10 mapped |
|---|---:|---:|---:|---:|---:|---:|
| HellaSwag | 500 | 85.0% | 89.2% | 68.0% | 66.8% | **70.6%** |
| PIQA | 500 | 88.2% | 88.8% | 69.8% | **76.8%** | 69.2% |
| ARC-Challenge | 500 | 95.2% | 98.4% | 92.2% | **93.0%** | 92.2% |
| QuALITY M0 | 500 | 81.2% | 88.4% | **68.0%** | 66.4% | 66.0% |
| ContractNLI M0 | 500 | 67.4% | 67.6% | **58.0%** | 56.0% | **58.0%** |
| BAMBOO PaperQA M0 | 84 | 85.7% | 88.1% | **85.7%** | **85.7%** | **85.7%** |
| LongHealth M0 | 200 | 85.5% | 85.5% | 81.0% | 80.0% | **81.5%** |
| LongBench2 M0 | 97 | 50.5% | 55.7% | **43.3%** | 39.2% | **43.3%** |

Across all eight matched benchmarks, mapped accuracy averages **70.75% control**, **70.49% State 0.03**, and **70.81% Transition 0.10**. Transition-aware training leads the control by only **0.06 accuracy points**, which is effectively a tie and far below benchmark uncertainty. Its clearest gain is HellaSwag (+2.6 points over control), while the state-only objective is strongest on PIQA but trails on most other rows.

## Native-suffix repair result

Replaying the final 1,024 prompt tokens natively is a much larger and more consistent improvement than changing the learned objective:

| Benchmark | Candidate | M0 | +1,024 native tokens | Change |
|---|---|---:|---:|---:|
| QuALITY | control | 68.0% | 75.8% | **+7.8** |
| QuALITY | State 0.03 | 66.4% | 75.6% | **+9.2** |
| QuALITY | Transition 0.10 | 66.0% | 75.8% | **+9.8** |
| BAMBOO | all three | 85.7% | 88.1% | **+2.4** |
| LongHealth | control | 81.0% | 86.5% | **+5.5** |
| LongHealth | State 0.03 | 80.0% | 86.0% | **+6.0** |
| LongHealth | Transition 0.10 | 81.5% | 84.5% | **+3.0** |

The 1,024-token repair reaches receiver-native accuracy on BAMBOO, and reaches or slightly exceeds it on LongHealth for the control and state variants. This indicates that local handoff-state mismatch is currently a larger problem than the choice among these three training objectives.

## Follow-up

The full eight-benchmark comparison and the matched native-repair experiments are complete. The useful next experiment is a focused training ablation with multiple seeds and smaller transition-loss weights, rather than another broad sweep of the current artifacts.

The recycled launches exposed two integration assumptions: LongBench2 expected its canonical raw-data cache, and evaluator result caching defaulted to the unwritable `/workspace/lambda_OT` path. The failed attempts were preserved in remote logs. Jobs were repaired by using the populated model/data cache plus explicit writable `KVT_ROOT` and per-job `KVT_CACHE_ROOT`; the public evaluator then emitted all LongBench2 and native-repair results successfully.

## Current conclusion

The learned artifacts are real and executable. Transition-aware training and the simpler KL control are **effectively tied** across eight benchmarks: 70.81% versus 70.75% average mapped accuracy. That 0.06-point difference does not justify promoting the added transition objective. The operational recommendation is therefore:

1. **Use the KL-control artifact as the current default mapper.**
2. **Use a 1,024-token native suffix repair for long-context handoffs.** This yields gains of 2.4–9.8 points and is the dominant improvement observed.
3. Continue transition-aware training only as a research ablation, ideally with multiple seeds and transition weights below 0.10.

The strongest repaired results are BAMBOO at **88.1% mapped, equal to receiver-native**, and LongHealth control at **86.5% mapped versus 85.5% receiver-native**. All planned candidate and repair cells are complete.

## Evidence

Raw evaluator logs are in `raw/`. `SHA256SUMS` freezes the current completed evidence. Training artifact provenance and objectives are documented in `../qwen35-component-replay-full-20261020/training-launch-20261021.md`.
