# A Better Quality–Latency Point for Real-Time Audio Models

## Result in three sentences

KV-cache transfer raised held-out audio accuracy from **69.0% to 81.7%** while preserving **59.64 decode tokens per second** on the frozen 8B decoder.  
It produced an audio plus 128-token response in **2.38 seconds**, which is **3.72× faster** and an estimated **73% cheaper** than running the native 70B model.  
It does not beat native 8B time to first token, so its clearest use is latency-sensitive voice applications that need substantially better quality than an 8B model without paying full 70B generation cost.

## What was tested

- **Source:** Ultravox 70B in NF4 on H100 GPU 0.
- **Target:** frozen Ultravox 8B in BF16 on H100 GPU 1.
- **Transfer:** selected source KV layers move directly between GPUs, then a quantization-aware packed ridge mapper creates the 8B cache.
- **Quality set:** untouched VoiceBench OpenBookQA audio examples 384–454, evaluated once after development.
- **Latency protocol:** sample 386, one warmup, five measured repetitions, and exactly 128 generated tokens.
- **Excluded from latency:** model loading.

## Final measurements

| Path | Held-out accuracy | TTFT | Decode TPS | Audio + 128 tokens | Estimated cost / 1M requests |
|---|---:|---:|---:|---:|---:|
| Native Ultravox 8B | 49/71, **69.0%** | **44.2 ms** | **63.82** | **2.035 s** | **$2,369** |
| Previous serialized 70B→8B | 58/71, **81.7%** | 339.9 ms | 63.64 | 2.335 s | $8,154 |
| **Co-resident KV transfer** | 58/71, **81.7%** | **229.9 ms** | **59.64** | **2.380 s** | **$5,540** |
| Native Ultravox 70B | 64/71, **90.1%** | 169.6 ms | 14.63 | 8.853 s | $20,607 |

Cost is a capacity-normalized busy-time estimate using **$4.19 per H100-hour**. It excludes loading, idle capacity, storage, networking, and taxes.

## 1. The quality–latency operating point

![Quality and total response latency frontier](01_quality_latency_frontier.png)

The transfer path gains **12.7 accuracy points** over native 8B and retains **90.6%** of native-70B accuracy. Its **2.38-second** response time is close to native 8B and far below the **8.85-second** native-70B response.

## 2. Where first-token time is spent

![Transferred TTFT waterfall](02_ttft_waterfall.png)

| TTFT component | Median time | Share of measured TTFT |
|---|---:|---:|
| Audio processing | 3.2 ms | 1.4% |
| Source host-to-GPU | 0.3 ms | 0.1% |
| 70B NF4 audio prefill | 179.7 ms | 78.2% |
| Selected KV GPU transfer | 5.2 ms | 2.3% |
| Packed mapping | 22.9 ms | 10.0% |
| Target cache construction | 0.2 ms | 0.1% |
| First 8B token | 17.0 ms | 7.4% |
| Median aggregation difference | 1.4 ms | 0.6% |
| **End-to-end TTFT** | **229.9 ms** | **100%** |

The component values are medians measured separately, so their sum differs from the median end-to-end TTFT by 1.4 ms. The 70B prefill now dominates TTFT. Further transport and mapper optimization can help, but beating native-8B TTFT requires a faster teacher prefill, cached/reused prefixes, or moving large-model enrichment off the synchronous request path.

## 3. Cost of each operating point

![Estimated cost per million requests](03_cost_per_million_requests.png)

The transfer path is estimated at **$5,540 per million** audio plus 128-token responses. That is about **73% below native 70B**, while delivering **4.08× its decode throughput**, but it remains more expensive than native 8B.

## What this enables

- **Voice agents:** higher answer quality than an 8B model with near-8B generation speed.
- **Call-center assistants:** stronger reasoning and instruction following without native-70B response latency.
- **Audio question answering:** a tunable middle tier between cheap 8B inference and expensive 70B inference.
- **Adaptive routing:** use native 8B for simple requests and KV transfer only when a quality-sensitive request justifies the extra 186 ms of TTFT.
- **Prefix reuse:** amortize the expensive source prefill across repeated system prompts, shared conversation context, or batched sessions.

## Implications and next experiments

1. **Quality can be transferred without slowing every generated token.** The mapper runs at the cache boundary, then generation continues through the unchanged 8B decoder.
2. **Quantization must be represented during mapper training.** A BF16-trained mapper applied to NF4 source activations collapsed development accuracy to 46.9%; NF4-aware fitting restored the public-path result to 87.5% on development data.
3. **The next bottleneck is the teacher, not cache transport.** Source prefill consumes about 78% of TTFT, while direct KV movement takes only 5.2 ms.
4. **Best next directions:** reuse enriched prefixes, overlap prefill and mapping, test a smaller or sparse teacher, and route only quality-sensitive requests through transfer.

## Reproducibility notes

The reported quality result comes from a one-time untouched 71-example evaluation. The complete campaign also exercised the public two-H100 interface, split sealing, artifact hashes, quantization mismatch, mapper numerical parity, invalid invocations, deterministic PNG generation, and **516 passing isolated tests**. Machine-readable metrics and raw evidence remain one directory above this blog folder in `co_resident_summary.json` and `raw/co-resident-nf4/`.
