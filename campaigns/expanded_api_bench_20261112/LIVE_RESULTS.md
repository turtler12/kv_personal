# Expanded API benchmark campaign

Provisional snapshot generated 2026-11-12 19:30 UTC. Active checkpoints continue to append, so partial sample sizes are shown explicitly.

## Matrix

ARC-Chat, ContractNLI, BAMBOO, LongHealth, QMSum, CowText, HumanEval, MBPP, BigCodeBench, and MATH-500.

## Qwen native control

| Benchmark | Result | Status |
|---|---:|---|
| ARC-Chat | 97/100 = 97.0% | N=100 complete |
| ContractNLI | 79/100 = 79.0% | N=100 complete |
| BAMBOO | 74/84 = 88.1% | Full available population complete |
| LongHealth | 72/100 = 72.0% | N=100 complete |
| QMSum | 0.4933 mean | 98 canonically scored, 2 context exclusions |
| CowText | 0.6400 mean | 100 canonically scored |
| HumanEval | 0.9300 pass rate | 100 canonically scored |
| MBPP | 0.8700 pass rate | 100 canonically scored |
| BigCodeBench | 0.6000 pass rate | 100 canonically scored |
| MATH-500 | 0.5385 | 13 scored, N=100 run active |

## Mapped Qwen 27B

The mapped endpoint reports `prefill.mapped=true`, map digest `3b5ecb09a147fd9b`, and Qwen3.5-4B mapped prefill into Qwen3.8-27B.

| Benchmark | Result | Status |
|---|---:|---|
| ARC-Chat | 10/10 = 100% | Clean answer-first P1 |
| ContractNLI | 6/10 = 60% | Clean answer-first P1 |
| BAMBOO | 9/10 = 90% | Clean answer-first P1 |
| LongHealth | 8/10 = 80% | Clean answer-first P1 |
| QMSum | 0.4065 mean | 95 canonically scored, 5 infrastructure/context exclusions |
| CowText | 0.6000 mean | 10 canonically scored in clean P1 |
| HumanEval | 0.9000 pass rate | 10 canonically scored in clean P1 |
| MBPP | 0.7000 pass rate | 10 canonically scored in clean P1 |
| BigCodeBench | 0.6000 pass rate | 10 canonically scored |
| MATH-500 | 0.8000 | 10 canonically scored |

Mapped external P1 and mapped letter P1 are complete. Both mapped external and letter N=100 expansions are active. Earlier mapped files containing connection and malformed-header failures are retained only as infrastructure diagnostics and are superseded by clean retries in aggregate reporting.

## GLM

OpenRouter GLM-5.3 P1 has produced strong initial results:

| Benchmark | Result | Status |
|---|---:|---|
| ARC-Chat | 10/10 = 100% | P1 complete |
| ContractNLI | 6/9 = 66.7% | 1 transient no-text exclusion |
| BAMBOO | 7/9 = 77.8% | 1 transient no-text exclusion |
| LongHealth | 9/9 = 100% | 1 transient no-text exclusion |
| QMSum | 0.4788 mean | 10 canonically scored |
| CowText | 0.8889 mean | 9 scored, 1 transient exclusion |
| HumanEval | 1.000 pass rate | 7 scored, 3 transient exclusions |
| MBPP | 1.000 pass rate | 9 scored, 1 transient exclusion |
| BigCodeBench | 1.000 pass rate | 5 scored, 5 transient exclusions |
| MATH-500 | 1.000 | 9 scored, 1 transient exclusion |

The OpenRouter P1 generation pass is complete. Seven bounded task-specific repair clients are rerunning rows affected by transient no-text responses, and successful replacements will supersede exclusions without increasing the target sample. The local 8-H100 GLM-5.3 receiver P1 is running nine task-specific clients in parallel, with 42 clean rows currently observed across the task-specific files and no endpoint errors. The local receiver is a native receiver comparison, not a fresh mapped-GLM result. Fresh mapped GLM is blocked because the source-prefill service is unavailable and the shared receiver GPUs cannot be repurposed safely.

## Reproducibility

Raw JSONL checkpoints, canonical scorer outputs, endpoint provenance, source hashes, duplicate/retry diagnostics, and paired item deltas are aggregated by `aggregate_report.py`. Report tests currently pass 10 focused cases. No shared model service was stopped for this campaign.
