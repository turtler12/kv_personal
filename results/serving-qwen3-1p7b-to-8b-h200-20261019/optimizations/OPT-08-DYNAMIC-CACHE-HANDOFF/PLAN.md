# OPT-08: Preserve the target boundary DynamicCache

## Hypothesis

The target boundary forward already returns a fully constructed Transformers `DynamicCache`. The production serving path immediately converted that cache to a detached legacy tuple and then rebuilt another `DynamicCache` before greedy decoding. Preserving the exact cache object should remove redundant per-layer detach, tuple materialization, and reconstruction work from the TTFT path without changing model math.

## Change

- Add a serving-specific `run_on_prefix_dynamic` entry point.
- Share the existing boundary forward with the legacy `run_on_prefix` path.
- Keep all research and evaluation callers on the existing detached legacy result.
- In `KVTChatRuntime.generate`, use the exact `output.past_key_values` object returned by the boundary forward.
- Do not change mapping, logits, token selection, stop handling, streaming, cleanup, model revisions, tokenizer, or Lily mapper weights.

## Acceptance gates

1. Exact response and reasoning hashes in matched baseline/candidate H200 pairs.
2. At least 5% p50 TTFT improvement on the short chat workload.
3. No long-prefix TTFT regression and no 128-token full-request regression.
4. OpenAI JSON and SSE paths, malformed input, model validation, context limits, four concurrent callers, disconnect recovery, and health remain functional.
5. A 1,000-request cache-busted soak has zero request errors, one exact-output group, no HBM growth, and healthy idle state afterward.
6. Focused serving, metrics, provider-streaming, and SSE benchmark tests pass.

## Environment

- GPU: NVIDIA H200
- Source: `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Target: `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`
- Mapper SHA-256: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Tokenizer SHA-256: `8f69e7e0b56b8bc284018da04d3536a7b76ed917acca2a72daebb7ff8d11a931`
- Dtype: BF16
- Fused Lily mapper: enabled
