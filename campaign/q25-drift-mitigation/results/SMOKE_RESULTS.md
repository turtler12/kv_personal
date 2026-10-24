# Q25 drift-mitigation smoke results

## Result

The reliable mitigation in this smoke campaign is **receiver-side native refresh**, not either newly trained mapper.

| Configuration | Four-task mean | Change vs frozen transfer at window 128 |
|---|---:|---:|
| 3B native | 0.6875 | +0.3000 |
| 72B native | 0.9125 | +0.5250 |
| Frozen transfer, window 128 | 0.3875 | control |
| Anchor-aware smoke mapper, window 128 | 0.2750 | -0.1125 |
| Rollout/value-only MLP smoke mapper, window 128 | 0.3000 | -0.0875 |
| Frozen transfer, window 512 | 0.3875 | +0.0000 |
| **Frozen transfer, window 2,048** | **0.5375** | **+0.1500** |

The 2,048-token refresh improves the transfer mean by **38.7% relative**, but it still does not reach the 3B native mean. It should be used as a high-risk fallback, not presented as strict dominance.

## Per-task refresh effect

| Benchmark | Window 128 | Window 512 | Window 2,048 |
|---|---:|---:|---:|
| ARC-Challenge | 0.15 | 0.15 | 0.15 |
| QuALITY | 0.55 | 0.50 | 0.70 |
| ContractNLI | 0.40 | 0.45 | 0.65 |
| LongHealth | 0.45 | 0.45 | 0.65 |

The larger native suffix helps context-dependent tasks but cannot repair ARC-Challenge, where this protocol transfers the full short prompt and has no long context suffix to refresh.

## Why the training losses were misleading

Both smoke fits sharply improved their own held-out final-logit KL:

- anchor-aware: 4.1078 to 0.5938, an 85.5% reduction
- rollout/value-only MLP: 3.7725 to 0.6616, an 82.5% reduction

Neither improvement transferred to the benchmark screen. The anchor candidate regressed ContractNLI and LongHealth. The rollout candidate modestly improved ARC-Challenge but regressed QuALITY and ContractNLI. Held-out KL on 4 documents is therefore not a sufficient promotion metric. Promotion must require paired task quality.

## Protocol and limitations

- Real `kvt evaluate-benchmark` interface, direct mapper artifacts, letters-mode scoring
- 20 examples per benchmark, 80 paired examples per configuration
- native sink 1, with native windows 128, 512, or 2,048
- smoke fits used 16 train and 4 held-out documents for 20 steps
- intervals are wide at this sample size, so this rejects the trained candidates and supports a refresh direction, but does not replace the full 12-benchmark campaign

Raw JSON results and the machine-readable decision are stored beside this report.
