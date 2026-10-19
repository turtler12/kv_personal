# Qwen3 1.7B → 8B serving benchmark on one H200

**Run date:** 2026-10-19  
**Mapper:** G2n8-sup1k (`rc-8660e1807241`), semantic digest `b77057a5a59c…`  
**Hardware:** one NVIDIA H200, BF16, fused map, source and target co-resident

![Benchmark overview](benchmark.png)

## Bottom line

- **Short-prompt TTFT is 44–46 ms p50** at 34–51 prompt tokens. P95 is 55–66 ms.
- At **13.35k prompt tokens**, TTFT is **293–295 ms p50** and 300–305 ms p95.
- Sustained greedy decode is **49–52 tokens/s p50** for fixed-length short and long outputs.
- All **61 live SSE performance requests succeeded**. Classification, arithmetic reasoning, and long-context retrieval returned the expected answers.
- In the service-format quality pilot, the mapped arm generally sits between the 1.7B and native 8B, but recovery is uneven. It improves over 1.7B on HellaSwag, ARC-Challenge, BAMBOO PaperQA, and LongHealth; ties ContractNLI; and regresses on PIQA and QuALITY.
- The quality pilot does **not** justify a broad quality-equivalence claim with native 8B. Short-task macro accuracy is `.597` mapped vs `.567` 1.7B and `.820` 8B. Long-task macro accuracy is `.470` mapped vs `.440` 1.7B and `.640` 8B, with wide `n=20` intervals and an unstable LongBench v2 slice.
- This pilot also does **not reproduce Lily's canonical quality chart**. It uses chat-format prompts and 20–100 items, while Lily uses historical text-format prompts and 84–500 items. Only 4 of 8 canonical mapped-arm estimates fall inside this pilot's confidence intervals. See [`lily-quality-comparison.md`](lily-quality-comparison.md) for the exact per-benchmark comparison.

## Live service performance

Measurements are at the localhost OpenAI-compatible SSE client boundary. TTFT starts before the HTTP request and ends on the first non-empty answer or reasoning delta. Decode TPS is measured after the first token. There is no WAN or SSH-tunnel latency in these numbers.

| profile | requests | prompt tokens p50 | completion tokens p50 | TTFT p50 | TTFT p95 | decode TPS p50 |
|---|---:|---:|---:|---:|---:|---:|
| chat | 15 | 34 | 32 | 43.72 ms | 63.04 ms | 51.01 |
| classification | 10 | 37 | 1 | 44.90 ms | 54.70 ms | n/a |
| fixed decode | 12 | 47 | 96 | 44.52 ms | 65.76 ms | 51.67 |
| reasoning | 10 | 51 | 64 | 45.89 ms | 62.38 ms | 49.37 |
| long-prefix retrieval | 8 | 13,351 | 6 | 293.17 ms | 304.95 ms | 41.62 |
| long fixed decode | 6 | 13,361 | 96 | 294.69 ms | 300.13 ms | 49.66 |

The long-prefix TPS number is based on only six completion tokens and is less stable than the fixed-decode rows. The two 96-token rows are the better decode-throughput measurements.

## Quality pilot

This uses Lily's repository-native deterministic benchmark loaders and scoring path:

- `--option-format chat`, matching the Qwen3 service chat template with thinking disabled.
- `--transfer-split full`, matching production where the 1.7B source prefills the complete prompt.
- Native 1.7B, mapped 1.7B→8B, and native 8B are scored on the same selected items.
- Short tasks use `n=100` each. Long tasks use `n=20` each because full-prompt native and mapped scoring at 16k–28k is expensive on a single GPU.

| benchmark | context | reasoning | n | 1.7B native | mapped 1.7B→8B | 8B native | mapped − 1.7B | mapped − 8B |
|---|---|---|---:|---:|---:|---:|---:|---:|
| HellaSwag | short | off | 100 | .38 [.29, .48] | .45 [.35, .55] | .73 [.64, .81] | +.07 | −.28 |
| PIQA | short | off | 100 | .79 [.71, .87] | .75 [.67, .83] | .90 [.84, .96] | −.04 | −.15 |
| ARC-Challenge | short | off | 100 | .53 [.43, .63] | .59 [.49, .69] | .83 [.75, .90] | +.06 | −.24 |
| QuALITY | long | off | 20 | .60 [.40, .80] | .45 [.25, .65] | .85 [.70, 1.00] | −.15 | −.40 |
| ContractNLI | long | off | 20 | .40 [.20, .60] | .40 [.20, .60] | .80 [.60, .95] | .00 | −.40 |
| BAMBOO PaperQA 16k | long | off | 20 | .50 [.30, .70] | .65 [.45, .85] | .75 [.55, .90] | +.15 | −.10 |
| LongHealth | long | off | 20 | .50 [.30, .70] | .70 [.50, .90] | .70 [.50, .90] | +.20 | .00 |
| LongBench v2 28k | long | off | 20 | .20 [.05, .40] | .15 [.00, .30] | .10 [.00, .25] | −.05 | +.05 |

The LongBench v2 slice is below its `.25` chance line for all three arms, including native 8B. Treat it as a noisy or format-sensitive pilot result, not evidence that the mapped arm beats 8B.

## Correctness checks in the performance profiles

- Classification returned exactly `READ` in every run.
- The arithmetic prompt returned `180 requests` in every run.
- The 13.35k-token retrieval prompt returned `amber` in every run.
- Fixed-decode profiles produced the requested repeated token through the configured output cap.
- Every performance profile had zero HTTP or SSE parsing failures.

## Reproduction

The live latency runner is the existing Lily tool:

```bash
python research/kv-transfer/benchmark_openai_sse.py \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --model kvt-qwen3-1.7b-to-8b \
  --profile long_fixed_decode \
  --concurrency 1 --repetitions 6 --output-cap 96 \
  --output results.json
```

The quality invocation was:

```bash
python -m kvt --device cuda:0 --dtype bfloat16 --json evaluate-benchmark \
  --prefill 1.7B --decode 8B \
  --benchmarks hellaswag piqa arc_challenge \
  --examples 100 --include-direct --transfer-split full --option-format chat \
  --map-method ridge_distill --mapper-file G2n8sup1k --gpus 1
```

The long group used the same command with `--examples 20` and:

```text
quality_d50q10 contractnli_d50q10 bamboo_paperqa_16k longhealth_test longbench2_28k
```

Regenerate `summary.json` and `benchmark.png` with:

```bash
python tools/summarize_serving_benchmark.py \
  results/serving-qwen3-1p7b-to-8b-h200-20261019
```

## Limitations and next runs

1. **No same-process native-8B TTFT/TPS baseline was collected in this pass.** The performance table is absolute mapped-service performance. Quality does include native 8B.
2. Concurrency is one because the production service serializes GPU access. A queueing/load test should be a separate campaign.
3. Long quality uses only 20 examples per benchmark, so intervals are wide.
4. This service-format chat pilot is not numerically interchangeable with the full receiver-ladder chart, which uses larger samples and its campaign-specific scoring protocol.
5. Reasoning-on generation, DevEval, QMSum, MATH-500, and BigCodeBench were not rerun here. The arithmetic reasoning profile is only a correctness and latency smoke test.
6. Measurements are from the same host. Add expected network and tunnel latency for user-observed TTFT.

Raw request rows and evaluator outputs are under `raw/`; exact environment and artifact identity are in `metadata.json`.
