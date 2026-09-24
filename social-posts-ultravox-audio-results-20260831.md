# Social posts: Ultravox audio KV-cache transfer results

**Prepared:** August 31, 2026  
**Status:** Ready for review  
**Topic:** OneTriangle's strongest recent audio KV-cache transfer result

> **Editorial interpretation:** “Best recent results” means the strongest publication-ready measured result: the co-resident Ultravox 70B→8B handoff. Pending prospective audio candidates and the newer Qwen TTFT result are not headlined because they do not yet have a complete quality and end-to-end win.

## LinkedIn post

We found a better quality-latency operating point for real-time audio AI.

In our strongest recent Ultravox result, a 70B model read the audio once. We transferred its KV cache and used a frozen 8B model to generate the response.

On a one-time, 71-example VoiceBench OpenBookQA evaluation:

- Accuracy increased from **69.0% with native 8B to 81.7% with KV transfer**
- The audio plus 128-token response completed in **2.38 seconds**, compared with **8.85 seconds for native 70B**
- Decode throughput reached **59.64 tokens/second**, compared with **14.63 tokens/second for native 70B**
- Estimated busy-time compute cost was **73% lower than native 70B**

That gives us **3.72x faster responses than native 70B**, while retaining **90.6% of its measured accuracy** and generating at close to native-8B speed.

The key idea is simple: use the larger model to create richer context, then pay the smaller model's cost for every generated token after the handoff.

This does not beat native 8B time to first token. The 70B audio prefill still adds latency. The win is a new middle point: substantially better measured quality than native 8B without paying native-70B generation latency.

The most useful engineering lesson was that quantization matters. A mapper trained on BF16 activations failed when the 70B source ran in NF4. Refitting the mapper on NF4 caches restored the result.

We are continuing prospective VoiceBench evaluation across broader audio tasks before making production-quality claims.

#AI #Inference #VoiceAI #MachineLearning

---

## X/Twitter thread

### 1/5

> 1/5 We found a better quality-latency point for real-time audio AI.
>
> An Ultravox 70B model reads the audio, transfers its KV cache, and a frozen 8B model generates the answer.
>
> Result: much closer to 70B quality at near-8B generation speed.

### 2/5

> 2/5 On a one-time 71-example VoiceBench OpenBookQA evaluation:
>
> Native 8B: 69.0% accuracy  
> 70B→8B KV transfer: 81.7%  
> Native 70B: 90.1%
>
> The handoff recovered 12.7 accuracy points over native 8B and retained 90.6% of measured 70B accuracy.

### 3/5

> 3/5 The latency result:
>
> 70B→8B transfer: 2.38s  
> Native 70B: 8.85s
>
> Both include audio processing plus 128 generated tokens.
>
> That is a 3.72x faster response, with 59.64 decode tok/s versus 14.63 for native 70B.

### 4/5

> 4/5 The key is that mapping happens once.
>
> The 70B model builds richer audio context. We transfer selected KV layers, map them into the 8B cache, then every new token comes from the frozen 8B decoder.
>
> Large-model context. Small-model generation speed.

### 5/5

> 5/5 The honest caveat: this does not beat native 8B time to first token. The 70B audio prefill still costs ~180ms.
>
> The win is a new middle tier: better measured quality than 8B, 3.72x faster than 70B, and an estimated 73% lower busy-time compute cost than 70B.

---

## Suggested visuals

1. **LinkedIn and post 1/5:** `results/ultravox-70b-to-8b-audio-20260830/blog/01_quality_latency_frontier.png`
2. **Post 3/5:** `results/ultravox-70b-to-8b-audio-20260830/blog/02_ttft_waterfall.png`

3. **Post 5/5:** `results/ultravox-70b-to-8b-audio-20260830/blog/03_cost_per_million_requests.png`

## Claim boundaries and source notes

- Quality comes from the one-time 71-example VoiceBench OpenBookQA evaluation originally held untouched for final evaluation. Those rows have since been reused, so this is historical evidence, not a new prospective result.
- Timing uses one audio sample, one warmup, five measured repetitions, and exactly 128 generated tokens. Model loading is excluded.
- The **73% lower cost** figure is a capacity-normalized busy-time estimate using **$4.19 per H100-hour**. It excludes loading, idle capacity, storage, networking, and taxes.
- The transfer path used two H100 80GB GPUs with a co-resident NF4 Ultravox 70B source and BF16 Ultravox 8B decoder.
- Broader prospective VoiceBench evaluation is still pending. Do not describe this as production-wide quality, a latency SLA, or proof that the transfer beats native 8B latency.
- Primary evidence: `results/ultravox-70b-to-8b-audio-20260830/CO_RESIDENT_NF4_RESULTS.md`
- Latest campaign status: `results/ultravox-audio-optimization-20260831/FINAL_RESULTS.md`
