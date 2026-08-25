# Qwen3 32B-prefill to 8B-decode preliminary results

## Headline

The quality-transfer hypothesis is **rejected for this mapper and protocol**. The mapped 8B arm is worse than native 8B on HellaSwag and does not improve PIQA.

## Held-out quality

| Task | 8B native | 32B→8B | Paired delta | 95% CI |
|---|---:|---:|---:|---:|
| hellaswag | 0.726 | 0.621 | -0.105 | [-0.129, -0.082] |
| piqa | 0.783 | 0.763 | -0.020 | [-0.040, +0.001] |

WikiText: mapped PPL 27.90 versus native-8B 8.30; mapped next-token agreement 48.4%; mapped 32-token rollout agreement 4.54%.

## Systems

| Prefix tokens | Arm | TTFT p50 ms | Decode TPS p50 | Total p50 ms | Needle success |
|---:|---|---:|---:|---:|---:|
| 1023 | 8b_native | 59.33 | 47.86 | 1375.55 | 0% |
| 1023 | 32b_to_8b_mapped | 193.41 | 48.00 | 1507.88 | 0% |
| 1023 | 32b_native | 167.65 | 28.55 | 2373.92 | 0% |
| 4095 | 8b_native | 173.17 | 47.93 | 1486.96 | 100% |
| 4095 | 32b_to_8b_mapped | 640.72 | 47.58 | 1964.70 | 0% |
| 4095 | 32b_native | 577.20 | 27.31 | 2884.38 | 100% |
| 8191 | 8b_native | 345.83 | 46.40 | 1703.66 | 100% |
| 8191 | 32b_to_8b_mapped | 1364.03 | 47.94 | 2679.93 | 0% |
| 8191 | 32b_native | 1236.58 | 26.10 | 3649.91 | 100% |
| 16383 | 8b_native | 747.28 | 46.88 | 2091.08 | 0% |
| 16383 | 32b_to_8b_mapped | 3058.85 | 46.77 | 4405.78 | 0% |
| 16383 | 32b_native | 2806.82 | 24.09 | 5421.69 | 100% |

Cold 32B→8B TTFT includes 32B prefill, cache transfer/mapping, and the first 8B token. Decode TPS excludes the first token and uses fixed 64-token generation.

### Cost inputs

| Prefix tokens | Arm | Active GPU-s p50 | Reserved GPU-s p50 |
|---:|---|---:|---:|
| 1023 | 8b_native | 1.376 | 1.376 |
| 1023 | 32b_to_8b_mapped | 1.547 | 3.016 |
| 1023 | 32b_native | 2.374 | 2.374 |
| 4095 | 8b_native | 1.487 | 1.487 |
| 4095 | 32b_to_8b_mapped | 2.041 | 3.929 |
| 4095 | 32b_native | 2.884 | 2.884 |
| 8191 | 8b_native | 1.704 | 1.704 |
| 8191 | 32b_to_8b_mapped | 2.820 | 5.360 |
| 8191 | 32b_native | 3.650 | 3.650 |
| 16383 | 8b_native | 2.091 | 2.091 |
| 16383 | 32b_to_8b_mapped | 4.672 | 8.812 |
| 16383 | 32b_native | 5.422 | 5.422 |

Active GPU-seconds count only phases using a GPU. Reserved GPU-seconds count both H100s for the mapped arm's wall time. Dollar cost is `GPU-seconds / 3600 × provider USD per GPU-hour`. No dollar total is claimed because the provider rate was not frozen.

## Evidence boundary

- 32B-native task accuracy was not measured by the frozen quality evaluator.
- Systems sweep uses one real-corpus retrieval prompt per length and three measured repetitions after one warmup.
- Dollar cost is not reported because no provider USD/GPU-hour rate was frozen; GPU-seconds and a conversion formula are reported.
- The 16K cell initially exposed full-logit prefill OOM; the bounded-logit rerun passed and the failed log is retained.
