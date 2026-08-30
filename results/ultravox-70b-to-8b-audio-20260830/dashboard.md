# Ultravox 70B → 8B KV-transfer results

| Quality gain | Decode TPS retained | TTFT | Estimated request cost |
|---:|---:|---:|---:|
| **+12.7 points** | **99.81%** | **7.69× slower** | **11.53× higher** |

## Normalized three-way benchmark

| Arm | Accuracy | TTFT | Decode TPS | Audio + 128 tokens |
|---|---:|---:|---:|---:|
| Native 8B | 69.0% | 44.2 ms | 63.82 | 2.035 s |
| 70B→8B KV | 81.7% | 339.9 ms | 63.64 | 2.335 s |
| Native 70B | 90.1% | 169.6 ms | 14.63 | 8.853 s |

![Three-way accuracy](three_way_accuracy.png)

![Three-way TTFT](three_way_ttft.png)

![Three-way decode TPS](three_way_tps.png)

![Three-way 128-token total time](three_way_total_128_tokens.png)

> Timing is the median of five runs after one warmup on real audio sample 386.
> Model loading is excluded. Transfer includes the serialized source and target
> pipeline but uses local disk as a transport proxy, with network time excluded.

## Quality

![Heldout quality](quality_comparison.png)

## Paired output outcomes

![Paired output outcomes](paired_output_outcomes.png)

## Decode throughput

![Decode TPS](latency_tps.png)

## Time to first token

![TTFT](latency_ttft.png)

## TTFT component breakdown

![TTFT components](ttft_components.png)

## Estimated warm-request compute cost

![Cost per million requests](cost_per_million_requests.png)

## Estimated decode-token compute cost

![Cost per million decode tokens](cost_per_million_decode_tokens.png)

> Cost estimate uses Lambda's public prices observed 2026-08-30: $4.19 per H100-hour for the 2× source instance and $4.29 per hour for a 1× target instance. It excludes model loading, network time, idle capacity, storage, taxes, and output decoding after the first token. See `cost_estimate.json` for exact assumptions.
