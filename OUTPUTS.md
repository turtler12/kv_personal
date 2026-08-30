# KV-transfer + speculative-decoding experiment outputs

## Final status

**Pipeline works, deployment hypothesis fails.** The real Qwen3-8B→Qwen3-32B mapped cache can be injected and used for speculative screening, but the mapped output is not target quality. Exact revalidation is slower and more expensive than native Qwen3-32B.

## Setup

- 2 × H100 80GB, one model per GPU
- Qwen3-8B draft on `cuda:0`
- Qwen3-32B target on `cuda:1`
- BF16 greedy decoding, fixed 24 output tokens
- Four prompts, including one long repeated-context prompt
- Two measured repetitions after one warmup
- Proposal widths `k ∈ {1,2,4,8}`
- Raw results: `results/kv-transfer-speculative-20260830/`

## Investigation graphs

![TTFT and throughput by proposal width](results/kv-transfer-speculative-20260830/latency_throughput.svg)

![Acceptance and native-output equality](results/kv-transfer-speculative-20260830/acceptance_quality.svg)

## Main results

Values are medians over eight prompt/repetition rows per width. Acceptance is token weighted.

| k | Arm | TTFT ms | Total ms | TPS | Draft accept | Native-output equality |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Native 32B | 36.93 | 821.39 | 29.22 | n/a | 100% |
| 1 | Standard exact speculative | 108.96 | 1976.87 | 12.14 | 78.1% | 100% |
| 1 | Mapped approximate | 175.83 | 2280.17 | 10.53 | 39.6% | **0%** |
| 1 | Hybrid exact revalidation | 245.89 | 3884.40 | 6.18 | 79.2% | 100% |
| 2 | Native 32B | 37.43 | 844.29 | 28.43 | n/a | 100% |
| 2 | Standard exact speculative | 135.17 | 1886.20 | 12.75 | 67.9% | 75% |
| 2 | Mapped approximate | 204.34 | 2522.92 | 9.52 | 25.3% | **0%** |
| 2 | Hybrid exact revalidation | 278.80 | 3818.34 | 6.32 | 54.3% | 75% |
| 4 | Native 32B | 36.82 | 833.17 | 28.81 | n/a | 100% |
| 4 | Standard exact speculative | 171.85 | 1946.32 | 12.40 | 53.2% | 75% |
| 4 | Mapped approximate | 241.78 | 2846.70 | 8.44 | 15.8% | **0%** |
| 4 | Hybrid exact revalidation | 310.94 | 4103.49 | 5.92 | 32.3% | 75% |
| 8 | Native 32B | 37.15 | 836.18 | 28.70 | n/a | 100% |
| 8 | Standard exact speculative | 251.08 | 2348.12 | 10.36 | 39.9% | 100% |
| 8 | Mapped approximate | 320.08 | 3885.65 | 6.19 | 8.6% | **0%** |
| 8 | Hybrid exact revalidation | 389.78 | 4794.57 | 5.10 | 19.2% | 75% |

### Native 8B reference

| Arm | Median TTFT | Median total latency | Median TPS | Long-prompt TTFT |
|---|---:|---:|---:|---:|
| Native Qwen3-8B | **20.64 ms** | **464.40 ms** | **51.68** | **75.87 ms** |
| Native Qwen3-32B | 37.22 ms | 831.52 ms | 28.86 | 298.13 ms |

## Long-prompt finding

At k=1, the mapped approximate arm reached its first token in 245.08 ms on the long prompt versus 299.24 ms for native 32B, an 18.1% provisional improvement. It did **not** preserve native output. The exact hybrid took 578.40 ms, 93.3% slower than native 32B. This directly shows why provisional TTFT and committed target-quality TTFT must not be conflated.

## Quality and correctness

- Mapped approximate output equality: **0/32** across the full width sweep.
- Standard speculative equality: **28/32**.
- Hybrid exact-revalidation equality: **26/32**.
- Width-1 standard and hybrid paths matched 8/8, but the same arithmetic prompt produced deterministic BF16 counterexamples at wider verifier blocks.
- Example first mismatch at k=2, token 14: native token `18`, block-verified token `23`.
- The disagreement changes with block width, indicating batched-versus-tokenwise BF16 numerical sensitivity around close logits. Therefore this implementation cannot claim bitwise native-greedy equivalence for all widths.

## Representative output

Prompt: `Explain in one sentence why the sky appears blue.`

- Native Qwen3-32B: `The sky appears blue due to Rayleigh...`
- Standard speculative: same native sequence in the smoke.
- Mapped approximate: `The sun emits light in a wide range...`
- Hybrid exact revalidation: same native sequence in the smoke, but slower.

## Cost interpretation

Native 32B uses one H100 during generation. Standard speculation and the hybrid use both H100s. Their wall latency is already 2.3× to 5.7× native in the median rows above, so GPU-seconds per committed token are necessarily worse even before charging for cache transfer. The hybrid also performs mapped target work and exact target work on the same target GPU, which serializes the supposed shortcut.

## Reproduction

```bash
cd /home/ubuntu/kv_cache
export PYTHONPATH=$PWD/research/router:$PWD/research
export HF_HOME=/home/ubuntu/.cache/huggingface
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=$PWD/research/kv-transfer/.venv/bin/python

$PY -m router.research.real_kv_transfer.qwen3_speculative_greedy_benchmark \
  --config configs/kv-transfer/qwen3-8b-to-32b.yaml \
  --mapper artifacts/qwen3-8b-to-32b-20260819T030800Z/fit/mapper-k1.safetensors \
  --output results/kv-transfer-speculative-20260830/matrix-k4.json \
  --prompts-file results/kv-transfer-speculative-20260830/prompts.txt \
  --proposal-length 4 --max-new-tokens 24 \
  --warmups 1 --repetitions 2 \
  --draft-device cuda:0 --target-device cuda:1 --dtype bfloat16
```

Tests:

```bash
python3 -m pytest -q \
  research/tests/real_kv_transfer/test_qwen3_speculative_greedy_benchmark.py
# 11 passed locally and remotely
```

## Artifact index

- `aggregate.json`: matrix aggregates
- `matrix-k{1,2,4,8}.json`: full measured result rows
- `native-draft-baseline.json`: five-arm rerun including native 8B
- `four-arm-smoke.json`: first end-to-end hybrid smoke
- `injection-smoke.json`: real mapped-cache injection check
- `prompts.txt`: exact prompt suite

## Recommendation

Do not deploy this Qwen3-8B→32B mapper plus exact-revalidation design. The only measured TTFT gain is provisional and wrong-quality. For an exact system, use native Qwen3-32B or optimize conventional speculation independently. Revisit KV transfer only after a mapper substantially improves next-token fidelity and the target runtime can build the exact cache concurrently without contending with mapped verification.
