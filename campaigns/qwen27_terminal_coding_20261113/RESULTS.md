# Native-small vs mapped-27B coding benchmarks

## Canonical coding results

| Benchmark | Native small | Mapped 27B path | Native N | Mapped N |
|---|---:|---:|---:|---:|
| HumanEval | 78.0% | 91.0% | 100 | 100 |
| MBPP | 44.0% | 88.0% | 100 | 100 |
| BigCodeBench | 21.0% | 55.0% | 100 | 100 |

## Terminal-Bench 2.0

| Arm | Scored | Pass rate | Infra errors | Status |
|---|---:|---:|---:|---|
| Native small Qwen3.5-4B | 11 | 9.1% | 0 | early-stopped below frozen 20% floor |
| Mapped Qwen3.5-4B KV to Qwen3.8-27B | 10 | 10.0% | 3 | early-stopped below frozen 20% floor |

Terminal-Bench 2.0 contains 89 unique tasks. The planned 100-trial result was 89 unique tasks plus 11 matched repeats, but the frozen quality rule permits early stopping after 10 scored trials below 20%.

## Data-quality checks

- Native small Qwen3.5-4B HumanEval: 100 generated rows, 0 endpoint errors, 100 canonically scored.
- Native small Qwen3.5-4B MBPP: 100 generated rows, 0 endpoint errors, 100 canonically scored.
- Native small Qwen3.5-4B BigCodeBench: 100 generated rows, 0 endpoint errors, 100 canonically scored.
- Mapped Qwen3.5-4B KV to Qwen3.8-27B HumanEval: 100 generated rows, 0 endpoint errors, 100 canonically scored.
- Mapped Qwen3.5-4B KV to Qwen3.8-27B MBPP: 100 generated rows, 0 endpoint errors, 100 canonically scored.
- Mapped Qwen3.5-4B KV to Qwen3.8-27B BigCodeBench: 100 generated rows, 0 endpoint errors, 100 canonically scored.

## Interpretation

- Coding accuracy is from canonical execution scorers, not generation-time summaries.
- Endpoint and harness failures are reported separately from model-quality failures.
- Terminal-Bench arms stop after at least 10 scored trials when pass rate remains below 20%.
