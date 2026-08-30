# Successful two-H100 Ultravox latency experiment

## What changed

The winning design keeps both models resident on the two H100s:

1. Ultravox 70B runs in bitsandbytes NF4 on GPU 0 and produces the audio-prefix KV cache.
2. Only the 64 source layers used by the mapper cross directly to GPU 1 in memory.
3. A quantization-aware ridge mapper, trained on NF4 source caches, creates the 8B cache with a GPU-resident packed kernel.
4. The frozen BF16 Ultravox 8B generates the response.

This removes safetensors serialization, rereading, and verification from the request path. It also fixes the severe quality collapse observed when the BF16-trained mapper was applied to NF4 source activations.

## Final result

Quality uses the untouched VoiceBench OpenBookQA audio split, indices 384–454. Timing uses sample 386, one warmup, five measured runs, and exactly 128 generated tokens. Model loading is excluded.

| Path | Accuracy | TTFT | Decode TPS | Audio + 128 tokens |
|---|---:|---:|---:|---:|
| Native Ultravox 8B | 49/71, 69.0% | **44.2 ms** | **63.82** | **2.035 s** |
| Previous serialized 70B→8B | 58/71, 81.7% | 339.9 ms | 63.64 | 2.335 s |
| **Co-resident NF4-aware 70B→8B** | **58/71, 81.7%** | **229.9 ms** | **59.64** | **2.380 s** |
| Native Ultravox 70B | 64/71, 90.1% | 169.6 ms | 14.63 | 8.853 s |

### Why this is a successful experiment

- It cuts transfer TTFT by **32.4%**, from 339.9 ms to 229.9 ms, with identical untouched final accuracy.
- Against native 70B, it is **3.72× faster** for an audio plus 128-token response and has **4.08× higher decode TPS**.
- It retains **90.6% of native-70B accuracy** and loses 6 of 71 answers, while using the fast frozen 8B decoder.
- Against native 8B, it gains **12.7 accuracy points**, retains **93.5% of decode TPS**, and costs 17.0% more total response time.

This does not beat native 8B TTFT. The 70B NF4 audio prefill alone is about 180 ms, so that is not possible for a cold request with this teacher. The win is the quality/latency operating point: much closer to 70B quality at roughly 8B generation speed.

## TTFT breakdown

| Component | Median |
|---|---:|
| Audio processing | 3.2 ms |
| Source host-to-GPU | 0.3 ms |
| 70B NF4 audio prefill | 179.7 ms |
| Selected-cache GPU transfer | 5.2 ms |
| Packed quantization-aware mapping | 22.9 ms |
| Target cache materialization | 0.2 ms |
| First 8B token | 17.0 ms |
| **End-to-end TTFT** | **229.9 ms** |

The source prefill is now 78% of TTFT. Further mapper or transport work has limited upside unless the source model is accelerated.

## Cost estimate

Using $4.19 per H100-hour and measured busy time:

| Path | Estimated cost / 1M 128-token requests | Estimated cost / 1M decode tokens |
|---|---:|---:|
| Native 8B, 1 H100 | $2,369 | $18.24 |
| Previous transfer, 3 H100 allocation | $8,154 | $54.87 |
| **Co-resident transfer, 2 H100** | **$5,540** | **$39.03** |
| Native 70B, 2 H100 | $20,607 | $159.13 |

These are capacity-normalized busy-time estimates. They exclude model loading, idle capacity, storage, network, and taxes.

## Important failed experiments and lessons

- Applying the BF16 mapper to NF4 activations collapsed development accuracy to **30/64, 46.9%**. Quantization-aware refitting restored it to **56/64, 87.5%** through the public path.
- Int8 source inference was slower than NF4 on this workload and produced an incorrect timing-sample answer.
- Direct 70B→1B and 8B→1B mapping did not preserve enough quality.
- Exact 1B-draft speculative decoding was slower than native 8B. Wider approximate proposals caused token drift.
- A nonlinear cache-reconstruction residual slightly improved cache MSE but reduced task accuracy from 56/64 to 55/64.
- The first fused affine BF16 mapper suffered cancellation error. The centered packed kernel gives exact BF16 parity and a standalone **7.425× mapping speedup**.

## Artifacts and graphs

- Machine-readable summary: `co_resident_summary.json`
- Raw quality and latency: `raw/co-resident-nf4/`
- Quality: `co_resident_quality.png`
- TTFT: `co_resident_ttft.png`
- TPS: `co_resident_tps.png`
- Total response latency: `co_resident_total_latency.png`
- TTFT components: `co_resident_ttft_components.png`
- Cost: `co_resident_cost.png`
- Regenerate all PNGs: `python3 co_resident_report.py`
