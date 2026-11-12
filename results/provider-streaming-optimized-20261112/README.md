# One Triangle optimized public benchmark

Date: 2026-11-12

## Method

- Public HTTPS endpoints, cache-busted prompts, streaming where supported
- Concurrency: 1 for provider latency comparisons
- Maximum output: 160 tokens
- Short context: 1 warmup plus 5 measured requests
- Long context: 1 warmup plus 3 measured requests
- Medians below include only outputs that passed the benchmark validity check

## Streaming latency and decode rate

| Provider / model | Context | Valid | TTFT median | Wall median | Decode rate |
|---|---:|---:|---:|---:|---:|
| One Triangle Qwen3-8B | short | 2/5 | 231.6 ms | 3296.5 ms | 51.9 tok/s |
| OpenAI gpt-4o-mini | short | 5/5 | 553.3 ms | 2585.5 ms | 79.3 tok/s |
| Anthropic claude-haiku-4-5-20251001 | short | 5/5 | 359.4 ms | 1382.4 ms | 155.5 tok/s |
| DeepSeek deepseek-flash | short | 5/5 | 916.7 ms | 1430.0 ms | 302.7 tok/s |
| One Triangle Qwen3-8B | long | 3/3 | 676.0 ms | 3656.9 ms | 53.7 tok/s |
| OpenAI gpt-4o-mini | long | 3/3 | 1412.5 ms | 2499.8 ms | 151.8 tok/s |
| Anthropic claude-haiku-4-5-20251001 | long | 3/3 | 421.8 ms | 1452.7 ms | 154.9 tok/s |
| DeepSeek deepseek-flash | long | 3/3 | 1329.0 ms | 1814.8 ms | 312.9 tok/s |

## 27B throughput validation

The optimized Qwen3.8-27B service uses a four-slot microbatch worker.

- Two simultaneous short requests completed in one approximately 8.4 second engine batch, versus roughly 20 seconds if served serially.
- Four simultaneous short requests completed in one approximately 9.4 second engine batch. The full public path completed all four in 13.2 seconds with 96 tokens each.
- Four simultaneous approximately 13k-context requests completed without OOM. Engine time was 20.7 seconds and client latency was approximately 23.5 seconds including queueing.
- Single-request 27B latency remains approximately 10.1 seconds for short context and 11.9 seconds for long context at 96 output tokens.

## Conclusion

One Triangle Qwen3-8B had the best measured short-context TTFT. On long context it beat OpenAI and DeepSeek on TTFT but trailed Anthropic. It did not lead decode throughput or total response time. The short-output validity result, 2 of 5, also requires model-quality and stopping-behavior work before making a broad production superiority claim.

The immediate safe infrastructure and batching improvements are deployed. The main remaining speed bottleneck is autoregressive decode. Material further gains likely require a more invasive decode engine change such as speculative decoding with the loaded 1.7B draft model, a CUDA-graphable preallocated decode loop, or continuous batching. Qwen3.8-27B also needs generator-level token streaming before it can expose honest SSE streaming.
