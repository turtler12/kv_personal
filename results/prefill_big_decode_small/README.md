# Large prefill, small decode: Qwen3 results

All plots use the same legend:

- **Blue:** Qwen3-8B native prefill and decode
- **Orange:** Qwen3-32B prefill, mapped cache, Qwen3-8B decode
- **Green:** Qwen3-32B native prefill and decode

## Quality

![Held-out quality with all three arms](quality_accuracy.png)

**Conclusion:** Native 32B was best on both tasks at 79.6% HellaSwag and 81.1% PIQA, while 32B→8B reached only 62.1% and 76.3% and trailed native 32B by 17.5 points (95% CI 14.8–20.2) and 4.8 points (CI 2.4–7.1), respectively.

## Cold time to first token

![Cold TTFT](performance_ttft.png)

**Conclusion:** 32B→8B cold TTFT was 193–3,059 ms across 1K–16K prefixes, about 9–15% slower than native 32B at 168–2,807 ms because it paid the same large-model prefill plus cache transfer and mapping.

## Decode throughput

![Decode throughput](performance_decode_tps.png)

**Conclusion:** 32B→8B decoded at 46.8–48.0 tokens/s, effectively matching native 8B at 46.4–47.9 tokens/s and running 68–94% faster than native 32B at 24.1–28.6 tokens/s.

## Active-compute cost

![Active GPU compute](cost_active_gpu_seconds.png)

**Conclusion:** Counting only GPU time attributable to each request, rather than charging the mapped arm for two fully reserved H100s, 32B→8B consumed 1.55–4.67 active GPU-seconds versus native 32B's 2.37–5.42 GPU-seconds. This is the apples-to-apples compute comparison for a shared serving pool. It is an estimate from measured phase times: source prefill and 8B decode are counted once, while cache mapping/transfer is counted on both participating GPUs. It is not a claim that the mapped request ran on one physical GPU.

## Provenance

- Quality uses the exact same 1,000 HellaSwag and 1,000 PIQA examples for all three arms.
- Native-32B accuracy and per-example outputs are in [`native32-quality.json`](native32-quality.json).
- Paired 10,000-resample confidence intervals are in [`quality-comparison.json`](quality-comparison.json).
- The original systems evidence is in [`../kv-transfer/qwen3-32b-to-8b-three-arm-20260825T212500Z`](../kv-transfer/qwen3-32b-to-8b-three-arm-20260825T212500Z/three-arm-summary.md).
- Regenerate the images with `uv run --project research/kv-transfer --locked python results/prefill_big_decode_small/generate_graphs.py`.
