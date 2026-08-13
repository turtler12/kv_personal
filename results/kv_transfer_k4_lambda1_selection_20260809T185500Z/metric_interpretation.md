# Stabilized k=4 metric interpretation

Run: `qwen3-0p6b-to-1p7b-k4-lambda1-selection-20260809T185500Z`
Source: `evaluation.json` and `verdict.json`

## Summary

| Metric | Observed | Meaning |
|---|---:|---|
| Next-token top-1 agreement | 0.6200 | The mapped-cache target and normal target chose the same most-likely next token on 62 of 100 prompts. |
| Mean raw task retention | 0.8931 | The mapped-cache target retained 89.31% of the normal target's benchmark accuracy, averaged across HellaSwag and PIQA. |
| Mean floor-normalized task retention | 0.7641 | After subtracting each benchmark's chance floor, the mapped-cache target retained 76.41% of the normal target's above-chance accuracy. |

These metrics answer different questions. Top-1 agreement measures token-level behavioral similarity. Task retention measures benchmark accuracy. Raw retention is not the mapped model's accuracy by itself.

## Next-token top-1 agreement

For each prompt:

```text
top1_match = 1 if argmax(mapped logits) == argmax(oracle logits), otherwise 0
agreement = mean(top1_match)
```

The oracle is the same target model using its own normally computed KV cache. The mapped system is the target model using the transferred KV cache. The observed agreement was `0.62`, with a 95% bootstrap interval of `0.53` to `0.71`.

This is a TrustRouter diagnostic and is not the NVIDIA paper's headline downstream-accuracy-retention metric.

## Raw task retention

For each benchmark:

```text
raw retention = mapped accuracy / oracle accuracy
```

| Benchmark | Mapped accuracy | Oracle accuracy | Raw retention |
|---|---:|---:|---:|
| HellaSwag | 0.512 | 0.594 | 0.512 / 0.594 = 0.8620 |
| PIQA | 0.684 | 0.740 | 0.684 / 0.740 = 0.9243 |
| Arithmetic mean | | | **0.8931** |

Thus `0.8931` means 89.31% of the target's raw benchmark accuracy was retained. It does not mean the mapped model achieved 89.31% accuracy.

## Floor-normalized task retention

Raw retention gives credit for accuracy obtainable by chance. Floor normalization removes that baseline:

```text
floor-normalized retention = (mapped accuracy - chance floor)
                             / (oracle accuracy - chance floor)
```

| Benchmark | Chance floor | Calculation | Floor-normalized retention |
|---|---:|---|---:|
| HellaSwag | 0.25 | `(0.512 - 0.25) / (0.594 - 0.25)` | 0.7616 |
| PIQA | 0.50 | `(0.684 - 0.50) / (0.740 - 0.50)` | 0.7667 |
| Arithmetic mean | | | **0.7641** |

Therefore `0.7641` means the transfer retained 76.41% of the target model's capability above chance. This is stricter than the 89.31% raw-retention figure and missed TrustRouter's predeclared `0.80` floor-normalized-retention gate.

The run also missed the independent `0.80` top-1-agreement gate, so the public verdict was `quality_failure` and latency was skipped.
