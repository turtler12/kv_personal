# Expanded API benchmark campaign

Provisional snapshot generated 2026-11-12 22:59 UTC. The mapped MATH-500 checkpoint remains active, so its partial sample size is shown explicitly.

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
| MATH-500 | 0.5700 | 100 canonically scored |

## Mapped Qwen 27B

The mapped endpoint reports `prefill.mapped=true`, map digest `3b5ecb09a147fd9b`, and Qwen3.5-4B mapped prefill into Qwen3.8-27B.

| Benchmark | Result | Status |
|---|---:|---|
| ARC-Chat | 97/100 = 97% | N=100 complete |
| ContractNLI | 61/100 = 61.0% | N=100 complete |
| BAMBOO | 75/84 = 89.3% | Full available population complete |
| LongHealth | 76/100 = 76.0% | N=100 complete |
| QMSum | 0.4065 mean | 95 canonically scored, 5 infrastructure/context exclusions |
| CowText | 0.6500 mean | 100 canonically scored, N=100 complete |
| HumanEval | 0.9100 pass rate | 100 canonically scored, N=100 complete |
| MBPP | 0.8800 pass rate | 100 canonically scored, N=100 complete |
| BigCodeBench | 0.5500 pass rate | 100 canonically scored, N=100 complete |
| MATH-500 | 0.6053 | 38 canonically scored, N=100 active |

Mapped QMSum, CowText, HumanEval, MBPP, BigCodeBench, LongHealth, ARC-Chat, ContractNLI, and the full BAMBOO population are complete. BAMBOO slightly exceeds native, 89.3% versus 88.1%; CowText is 0.6500 versus native 0.6400; MBPP is 88% versus native 87%; LongHealth is 76% versus native 72%; HumanEval is close to native, 91% versus 93%; BigCodeBench is 55% versus native 60%; ContractNLI trails native, 61% versus 79%. Mapped MATH-500 is the final active N=100 domain at 23/38, remaining above the frozen 30% quality floor and currently above native's final 57%. Earlier mapped files containing connection and malformed-header failures are retained only as infrastructure diagnostics and are superseded by clean retries in aggregate reporting.

## GLM

OpenRouter GLM-5.3 P1 has produced strong initial results:

| Benchmark | Result | Status |
|---|---:|---|
| ARC-Chat | 10/10 = 100% | P1 complete |
| ContractNLI | 6/10 = 60% | P1 complete after clean repair |
| BAMBOO | 7/9 = 77.8% | 1 transient no-text exclusion |
| LongHealth | 9/9 = 100% | 1 transient no-text exclusion |
| QMSum | 0.4788 mean | 10 canonically scored |
| CowText | 0.9000 mean | 10 scored after clean repair |
| HumanEval | 1.000 pass rate | 8 scored, 2 transient exclusions |
| MBPP | 1.000 pass rate | 9 scored, 1 transient exclusion |
| BigCodeBench | 1.000 pass rate | 6 scored, 4 transient exclusions |
| MATH-500 | 1.000 | 9 scored, 1 transient exclusion |

The OpenRouter P1 generation pass is complete. Corrected reasoning-enabled task-specific repair clients are replacing transient no-text rows without increasing the target sample. The first incompatible repair attempt was early-stopped after uniform HTTP 400 responses and is retained only as infrastructure diagnostics.

Local 8-H100 GLM-5.3 receiver P1 is complete across all ten tasks: ARC-Chat 10/10, ContractNLI 6/10, BAMBOO 7/10, LongHealth 8/10, QMSum 0.6264 on 10 canonically scored rows, CowText 0.3889 on 9 scored rows with one length exclusion, HumanEval 0.8000 on 10 rows, MBPP 0.9000 on 10 rows, MATH-500 0.9000 on 10 rows, and BigCodeBench 0.2000 on 10 rows. No endpoint errors were observed. The local receiver is a native receiver comparison, not a fresh mapped-GLM result. Fresh mapped GLM is blocked because the source-prefill service is unavailable and the shared receiver GPUs cannot be repurposed safely.

## Reproducibility

Raw JSONL checkpoints, canonical scorer outputs, endpoint provenance, source hashes, duplicate/retry diagnostics, and paired item deltas are aggregated by `aggregate_report.py`. Equal-quality primary rows are preserved over reruns, while successful repairs replace only failed rows. Report tests currently pass 11 focused cases. No shared model service was stopped for this campaign.
