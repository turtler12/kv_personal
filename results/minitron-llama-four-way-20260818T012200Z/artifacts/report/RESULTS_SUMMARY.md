# Minitron 4B → Llama 3.1 8B KV-transfer study

## Executive result

The tuned learned method improved held-out cache quality over direct transfer, but it did not match native Llama prefilling. The selected method was **direct cache transfer plus a rank-8 linear residual**, not ridge. On 64 untouched WikiText-103 validation prompts, it reduced KL32 from **0.20051 to 0.18138**, a **9.54% improvement**, and increased top-1 agreement from **81.84% to 82.52%**. The paired learned-minus-direct KL32 difference was **-0.01913 ± 0.00378 SE** with a 95% interval of **[-0.02654, -0.01172]** and wins on **54/64** prompts.

Ridge-only mapping was strongly harmful here: KL32 **0.37489**, top-1 **75.10%**, and it lost to direct on **60/64** paired prompts. It was also slower than both direct and the learned residual.

## Experiment inventory

- Exact direction: `nvidia/Llama-3.1-Minitron-4B-Width-Base` → `NousResearch/Meta-Llama-3.1-8B`.
- 20-arm screen over direct/ridge bases, ridge k ∈ {1,2,4}, residual ranks {4,8,16,32}, linear/quadratic residuals, feature modes, learning rates {1e-4,3e-4,1e-3}, and MSE warm-up {0,20}.
- 4 checkpoints per top-six arm and 6 alpha values, for 24 checkpoint sweeps and 120 positive-alpha candidate cells.
- Top two configurations retrained with three fixed seeds each on a disjoint partition.
- Two common checkpoints per arm were swept over alpha across all three seeds, producing 12 confirmation sweeps.
- Final selection was frozen before 64 WikiText-103 held-out prompts were loaded.
- TTFT used CUDA synchronization, 20 warm-ups, 50 measured repetitions, and real FineWeb tokens at prefix lengths 128, 256, 1024, 2048, 4096, and 8192.

## Frozen learned configuration

| Hyperparameter | Value |
|---|---:|
| Base | direct transfer |
| Residual | linear |
| Rank | 8 |
| Feature | direct base cache |
| Learning rate | 1e-3, cosine |
| KV-MSE warm-up | 20 steps |
| Selected checkpoint | step 120 |
| Residual scale | 0.75 |
| Confirmation seeds | 20260818, 20260819, 20260820 |
| Mean confirmation KL32 | 0.0700022 |
| Mean confirmation base KL32 | 0.0817566 |

## Held-out quality

| Method | KL32 ↓ | SE | Top-1 agreement ↑ | Paired result |
|---|---:|---:|---:|---|
| Native Llama prefill | 0 | 0 | 100% | Oracle reference |
| Learned direct + residual | **0.18138** | 0.02159 | **82.52%** | Beats direct on 54/64 |
| Direct transfer | 0.20051 | 0.02361 | 81.84% | Baseline |
| Ridge-only k=1 | 0.37489 | 0.03340 | 75.10% | Loses to direct on 60/64 |

The learned residual recovered **9.54%** of the direct-to-native KL gap. Its top-1 gain over direct was **0.684 percentage points**. Learned-minus-ridge paired KL32 was **-0.19351 ± 0.01924 SE**.

## Online TTFT with a resident source cache

| Prefix | Direct | Learned | Ridge | Native prefill | Learned speedup vs native |
|---:|---:|---:|---:|---:|---:|
| 128 | 13.94 ms | 29.20 ms | 32.30 ms | 13.40 ms | 0.46× |
| 256 | 14.05 ms | 29.45 ms | 32.66 ms | 14.36 ms | 0.49× |
| 1,024 | 14.27 ms | 29.15 ms | 33.07 ms | 34.17 ms | 1.17× |
| 2,048 | 14.50 ms | 29.66 ms | 33.12 ms | 68.31 ms | 2.30× |
| 4,096 | 15.39 ms | 30.35 ms | 34.14 ms | 140.47 ms | 4.63× |
| 8,192 | 16.99 ms | 38.25 ms | 46.21 ms | 302.69 ms | **7.91×** |

Direct is the TTFT winner whenever its lower quality is acceptable. Learned transfer becomes faster than native prefill at roughly 1K tokens. At 8K, direct is **17.82×** and learned is **7.91×** faster than native online TTFT.

## Cold-context latency including Minitron prefill

| Prefix | Direct | Learned | Ridge | Native Llama prefill |
|---:|---:|---:|---:|---:|
| 128 | 26.81 ms | 41.81 ms | 45.24 ms | 13.40 ms |
| 256 | 27.12 ms | 42.56 ms | 45.80 ms | 14.36 ms |
| 1,024 | 37.23 ms | 43.23 ms | 45.81 ms | 34.17 ms |
| 2,048 | 58.70 ms | 66.68 ms | 69.18 ms | 68.31 ms |
| 4,096 | 108.04 ms | 119.67 ms | 124.63 ms | 140.47 ms |
| 8,192 | 220.62 ms | 241.56 ms | 251.05 ms | 302.69 ms |

When source prefilling is not already paid for, the learned method crosses native near 2K tokens. At 8K it is still **1.25×** faster end to end.

## Cost and memory

Successful tuning and selection consumed **8,338 H100 GPU-seconds = 2.32 H100-hours**:

| Phase | GPU-seconds | GPU-hours |
|---|---:|---:|
| Screen | 3,628 | 1.008 |
| Screen alpha validation | 1,391 | 0.386 |
| Three-seed confirmation | 1,982 | 0.551 |
| Confirmation alpha validation | 1,337 | 0.371 |

This excludes the retained ridge fitting campaign, failed startup-only attempts, held-out measurement, and TTFT measurement. The selected ridge artifact is **270,998,168 bytes (258.4 MiB)**. The residual checkpoint is **12,590,205 bytes (12.0 MiB)** with **1,048,576 learned parameters**.

Incremental allocated VRAM at 8K was approximately **5.96 GiB direct**, **6.96 GiB ridge**, **9.34 GiB learned**, and **7.96 GiB native**. At 256 tokens it was 0.217, 0.248, 0.322, and 0.279 GiB, respectively.

## Fundamental observations and exploitable mechanism

1. **The useful correction is a low-rank residual on direct KV, not ridge.** Every final metric favors direct over ridge, while a rank-8 linear residual consistently corrects direct KV. Cross-width headwise ridge projection appears to destroy information that remains usable under direct cache injection.
2. **The learned overhead is mostly a fixed transfer cost at moderate lengths.** It adds about 15 ms over direct through 4K, then grows to about 21 ms at 8K. Native prefilling grows much faster with context length, creating the long-context crossover.
3. **The selected direct-base method currently loads the 258 MiB ridge artifact only for dimensions and provenance.** The ridge weights are not applied by the selected base. Packaging a metadata-only direct descriptor could remove that deployment artifact without changing the learned calculation.
4. **There is a real Pareto frontier.** Native dominates at short context because it is both perfect quality and faster. Direct dominates TTFT at long context but has more quality loss. Learned transfer trades roughly 15–21 ms for a statistically stable 9.54% KL improvement over direct.
5. **Ridge is dominated.** It is worse in held-out quality and slower online than both direct and learned transfer, so there is no observed deployment regime where ridge-only is preferred.

## Scientific caveats

- Quality is oracle-forced 32-token KL and top-1 agreement, not task accuracy, free-generation quality, or perplexity.
- Native quality is the exact target-cache reference by definition, so its KL32 is 0 and top-1 agreement is 1.
- The requested pair was tested exactly, but NVIDIA Minitron 4B Width is a width-pruned/distilled derivative of the Llama 3.1 8B lineage. This does not establish transfer between fully unrelated same-architecture checkpoints.
- The original WikiText revision pin contained a one-character typo. It was corrected to the immutable repository SHA before any held-out sample loaded or metric was produced, and the amendment is preserved with the final artifacts.
- The online TTFT comparison assumes the source cache is already resident. Cold-context numbers include Minitron prefilling and should be used when that assumption does not hold.

## Artifacts and graphs

- `quality.png` / `quality.svg`: four-way quality.
- `ttft_vs_prefix.png` / `ttft_vs_prefix.svg`: synchronized p50 TTFT by context length.
- `quality_vs_ttft_256.png` / `.svg`: 256-token quality/latency frontier.
- `training_selection_cost.png` / `.svg`: GPU-seconds by phase.
- `sweep_controlled_ablations.png` / `.svg`: matched LR, rank, base, and MSE warm-up ablations.
- `sweep_all_arms.png` / `.svg`: all 20 screening arms ranked with full hyperparameter labels.
- `sweep_quality_frontier.png` / `.svg`: screening KL32 versus top-1 agreement.
- `sweep_arms.csv`: machine-readable configuration and result for every screening arm.
- `summary.json`, `quality.csv`, `ttft.csv`, `worker_cost.csv`: machine-readable results.
- `remote-snapshots/`: complete per-host raw campaign artifacts and checkpoints.
- `inputs/ridge/`: exact k={1,2,4} mapper candidates.
