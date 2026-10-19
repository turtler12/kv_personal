# Cross-provider TTFT and TPS benchmark

**Run date:** 2026-10-19  
**Client boundary:** direct HTTPS to providers; SSH tunnel to the RunPod H200 KVT service  
**Workload:** reasoning off, concurrency 1, cache-busted prefix, 160-token output cap

![Provider comparison](provider-comparison.png)

## Results

| provider | model | context | valid / requests | prompt tokens p50 | TTFT p50 | TTFT p95 | effective TPS p50 | streaming decode TPS p50 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| KVT 1.7B→8B | `kvt-qwen3-1.7b-to-8b` | short | 5 / 5 | 82 | 621.3 ms | 639.9 ms | 42.5 | 51.7 |
| KVT 1.7B→8B | `kvt-qwen3-1.7b-to-8b` | long | 3 / 3 | 13396 | 1225.0 ms | 1438.7 ms | 36.6 | 52.2 |
| OpenAI | `gpt-4.1-nano` | short | 5 / 5 | 63 | 393.4 ms | 617.8 ms | 153.3 | 232.2 |
| OpenAI | `gpt-4.1-nano` | long | 3 / 3 | 13379 | 677.9 ms | 706.7 ms | 107.2 | 212.5 |
| Anthropic | `claude-haiku-4-5-20251001` | short | 5 / 5 | 66 | 388.1 ms | 432.6 ms | 113.7 | 155.8 |
| Anthropic | `claude-haiku-4-5-20251001` | long | 2 / 3 | 13380 | 531.5 ms | 569.8 ms | 102.6 | 155.0 |
| DeepSeek | `deepseek-flash` | short | 5 / 5 | 62 | 693.7 ms | 984.7 ms | 139.5 | 351.2 |
| DeepSeek | `deepseek-flash` | long | 3 / 3 | 13379 | 947.8 ms | 1330.3 ms | 124.4 | 384.7 |

## Interpretation

- **TTFT is user-observed from this client.** KVT includes the SSH tunnel and WAN path to RunPod. The earlier on-host KVT campaign measured roughly 44 ms short and 295 ms at 13k context, so the tunnel/network boundary dominates this comparison.
- **Effective TPS is the most conservative cross-provider throughput number.** It is provider-reported completion tokens divided by total wall time, so it includes TTFT.
- **Streaming decode TPS excludes time before the first streamed output.** It is useful within a provider, but tokenizers and SSE chunking differ across providers.
- Anthropic Haiku rejected one of three long prompts as a suspected jailbreak. That row remains in the raw file and is excluded from latency summaries, leaving two valid long samples.

## Benchmark contract

- Short profile: a small prompt requesting repeated `latency` output.
- Long profile: the same decode workload after a repeated context, producing about 13.4k tokens for KVT/OpenAI/DeepSeek and 13.38k for Anthropic Haiku 4.5.
- A unique nonce is inserted at the start of each measured user message to prevent prefix-cache reuse.
- One warmup is excluded. Short has five measured requests. Long has three measured requests.
- Output validity requires at least 64 provider-reported completion tokens and only the requested repeated word, allowing a truncated final word at the token cap.

## Reproduction

```bash
python tools/benchmark_provider_streaming.py \
  --provider openai --endpoint https://api.openai.com/v1/chat/completions \
  --model gpt-4.1-nano --api-key-env OPENAI_API_KEY --require-api-key \
  --profile fixed_decode --repetitions 5 --warmup 1 --output-cap 160 \
  --output results.json
```

Regenerate this report with:

```bash
python tools/summarize_provider_benchmark.py results/provider-ttft-tps-20261019
```

## Limitations

1. These are different models and different tokenizers, not a same-model provider comparison.
2. Sample sizes are small: five short and three long requests per provider, with two valid Anthropic long requests.
3. KVT uses an SSH tunnel while public providers use direct HTTPS and globally distributed front doors.
4. No concurrency or sustained load test was run. Results are serial request latency only.
5. Cache busting avoids repeated-prefix acceleration but does not control undocumented provider scheduling or batching.

Raw rows are under `raw/`; exact campaign settings and model IDs are in `metadata.json`.
