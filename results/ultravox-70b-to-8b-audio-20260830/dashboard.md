# Ultravox 70B → 8B KV-transfer results

| Quality gain | Decode TPS retained | TTFT | Estimated request cost |
|---:|---:|---:|---:|
| **+12.7 points** | **99.81%** | **7.69× slower** | **11.53× higher** |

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
