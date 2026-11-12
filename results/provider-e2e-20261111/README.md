# Public provider end-to-end benchmark, 2026-11-11

## Method

- Client: macOS development machine using direct public HTTPS endpoints
- Concurrency: 1
- One warmup plus three measured requests per model/profile
- Cache-busting nonce at the start of every prompt
- Output cap: 96 provider-reported tokens
- Short context: about 50 to 65 prompt tokens
- Long context: about 13,360 to 13,380 prompt tokens
- One Triangle endpoint: stable customer gateway, which buffers the full response and does not stream

## Median end-to-end results

| Provider/model | Short wall time | Short effective TPS | Short valid | Long wall time | Long effective TPS | Long valid |
|---|---:|---:|---:|---:|---:|---:|
| One Triangle Qwen3-8B | 2.105 s | 45.2 | 2/3 | 2.252 s | 42.6 | 3/3 |
| One Triangle Qwen3.8-27B | 9.381 s | 10.2 | 3/3 | 12.129 s | 7.9 | 3/3 |
| OpenAI GPT-4o mini | 1.529 s | 62.8 | 3/3 | 3.923 s | 24.5 | 3/3 |
| Anthropic Claude Haiku 4.5 | 1.003 s | 95.7 | 3/3 | 1.746 s | 55.0 | 0/3 |
| DeepSeek Flash | 1.076 s | 89.2 | 3/3 | 1.928 s | 49.8 | 3/3 |

## Interpretation

- Qwen3-8B is not competitive on the short prompt. It is about 38% slower than GPT-4o mini and about 96% slower than DeepSeek Flash.
- Qwen3-8B becomes more competitive on the 13k-token prompt. It is about 43% faster than GPT-4o mini and about 17% slower than DeepSeek Flash.
- Claude Haiku's long-context latency is not a valid quality comparison because all three measured responses rejected the synthetic repeated context as prompt injection.
- Qwen3.8-27B is not currently speed-competitive. Its median full-response latency was 9.4 seconds short and 12.1 seconds long.
- One Triangle's customer gateway does not expose streaming, so customers receive no visible first-token latency benefit. It waits for the complete decode before returning. Streaming is the highest-priority latency fix.
- One Qwen3-8B short response echoed the prompt and stopped after 52 tokens, so the short-profile validity rate was 2/3.

## Artifacts

- `results.json`: One Triangle, Anthropic, DeepSeek, and the deprecated OpenAI attempt
- `openai-gpt-4o-mini.json`: replacement OpenAI run using an available model
- `run.log`: request-level timings

The original OpenAI comparison model, `gpt-4.1-nano`, returned `model_not_found` because it has been deprecated. It was replaced with the available `gpt-4o-mini` model using the same workload.

## Follow-up validation

- A fresh virtual environment installed the published customer SDK directly from the GitHub customer branch.
- SDK calls through the stable Cloudflare hostname returned exact `SDK_OK` output for both `qwen3-8b` and `qwen3.8-27b`.
- Public integration failures behaved correctly: missing authentication returned 401, unsupported model and oversized token limits returned 400, and wrong content type returned 415.
- Supplying `stream: true` returned 400 because the gateway rejects unknown fields. This independently confirms that the customer API currently cannot stream.
- Independent aggregation reproduced every stored median and validity count. Long-profile prompt counts ranged from 13,359 to 13,381 across tokenizers, a spread of 22 tokens.

## Remaining limitations

- Three measured requests per cell are enough for a directional check, not a production capacity claim.
- Models and tokenizers differ, so this is a customer-experience comparison rather than a same-model serving comparison.
- The run is serial and does not test concurrency, queueing, sustained load, cold starts, or failure recovery.
- Full-response latency is comparable across rows, but One Triangle TTFT is unavailable at the customer boundary until streaming is implemented.
