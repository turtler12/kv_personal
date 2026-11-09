# Qwen3.5-4B to Qwen3.8-27B coding benchmark campaign

Date: 2026-11-09

## Scope

This campaign completes every coding benchmark currently registered in KVT for the source-native Qwen3.5-4B, exact `sup1k_s2_tok` mapped cache, and receiver-native Qwen3.8-27B arms.

- DevEval: n=100, previously completed.
- HumanEval: n=100, previously completed.
- Sanitized MBPP: all 257 test tasks, completed in this campaign.
- BigCodeBench: deterministic n=100 subset, completed in this campaign.

All scores use each benchmark's real KVT public generation and isolated code-execution scoring path.

## Results

| Benchmark | n | Source | Mapped | Receiver | Mapped minus source | Mapped / receiver |
|---|---:|---:|---:|---:|---:|---:|
| DevEval | 100 | 0.370 | 0.450 | 0.480 | +0.080 | 93.8% |
| HumanEval | 100 | 0.770 | 0.900 | 0.960 | +0.130 | 93.8% |
| MBPP | 257 | 0.782 | 0.825 | 0.872 | +0.043 | 94.6% |
| BigCodeBench | 100 | 0.440 | 0.550 | 0.600 | +0.110 | 91.7% |

### New benchmark confidence intervals

| Benchmark | Arm | Mean | 95% CI |
|---|---|---:|---:|
| MBPP | source | 0.782 | [0.732, 0.833] |
| MBPP | mapped | 0.825 | [0.778, 0.872] |
| MBPP | receiver | 0.872 | [0.829, 0.911] |
| BigCodeBench | source | 0.440 | [0.340, 0.533] |
| BigCodeBench | mapped | 0.550 | [0.446, 0.647] |
| BigCodeBench | receiver | 0.600 | [0.500, 0.692] |

## Selection

HumanEval remains the clearest benchmark for the mapping, with the largest mapped-minus-source gain at +0.130 and a mapped score of 0.900. Among the newly run evaluations, BigCodeBench is the better discriminator: the map gains +0.110 over source while retaining 91.7% of receiver performance. MBPP is the higher-accuracy benchmark, but its +0.043 mapped gain is smaller.

## Execution notes

- Source and receiver runs used the Lily benchmark pod without disturbing its unrelated GPU service.
- Exact mapped-cache runs used Hannah's two free H100s. Runtime TP2 was pinned for mapped MBPP and BigCodeBench after a one-GPU decode-kernel OOM was reproduced.
- BigCodeBench used the transferred pinned scorer environment, its frozen data pin, Python 3.10.22, and the harness-required isolated `/nonexistent_path` directory.
- Final generated artifacts reported `status: ok` with no result flags or notes.
- The final main and breakdown bar charts now include MBPP and BigCodeBench. Their title explicitly states that MBPP uses n=257 while the other displayed evaluations use n=100.

Raw plot JSON artifacts in this directory are the acceptance evidence for each newly completed arm.
