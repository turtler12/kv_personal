# Qwen3-30B sibling KV-transfer experiment

## Result

Tested exact-architecture Qwen3-30B-A3B siblings in the Instruct → Thinking direction on 28 frozen WikiText windows. Lower oracle-forced rollout KL32 is better.

| Variant | Mean KL32 ± SE | Top-1 agreement | Change from its base |
|---|---:|---:|---:|
| Direct cache transfer | 0.020145 ± 0.003161 | 0.9308 | baseline |
| Static ridge | **0.017956 ± 0.002170** | **0.9353** | 10.86% below direct |
| Direct + rollout NN | 0.018833 ± 0.002832 | 0.9342 | 6.51% below direct |
| Ridge + rollout NN | 0.018333 ± 0.002150 | 0.9286 | **2.10% above ridge** |

The preregistered conclusions are:

- **Static ridge succeeds by the point estimate**, but its paired 95% interval versus direct crosses zero: mean gain 0.002189, 95% CI [-0.000877, 0.005254], 19 wins / 9 losses, two-sided paired t p=0.155.
- **The direct-base rollout NN succeeds**: mean gain 0.001312, 95% CI [0.000318, 0.002307], 20 wins / 8 losses, p=0.0116.
- **Stacking the rollout NN on ridge does not succeed**: mean gain -0.000377, 95% CI [-0.001023, 0.000268], 11 wins / 17 losses, p=0.241. It is 2.10% worse than static ridge.
- Ridge + NN is still 8.99% below direct, but that gain comes from the ridge base rather than a demonstrated benefit from stacking.

At this scale and data budget, **static ridge has the best held-out mean**. The rollout-trained correction improves unmapped cache transfer, but the 4B result that a residual improves ridge does not replicate on these 30B siblings.

## What was tested

- Source: `Qwen/Qwen3-30B-A3B-Instruct-2507` at `0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe`
- Target: `Qwen/Qwen3-30B-A3B-Thinking-2507` at `144afc2f379b542fdd4e85a1fcd5e1f79112d95d`
- Architecture: Qwen3 MoE, 48 layers, 4 KV heads, head dimension 128, shared raw-token vocabulary and RoPE configuration
- Hardware: 2 × NVIDIA H100 80GB for fitting/training; one H100 for the resumable sequential final evaluation
- Precision: bfloat16 model execution; float64 ridge solve
- Evaluation: 28 unique 1,024-token WikiText validation windows, 32 oracle-forced rollout steps per sample and variant
- Primary metric: mean KL divergence over the 32 target next-token distributions

The four variants use exactly the same frozen samples and target oracle logits. The sequential evaluator captures source caches once, then evaluates all variants from the same target prefill, avoiding cross-run model or sample drift.

## Mapper and NN training

The static mapper is a per-layer, same-head standardized ridge transform fit from 32 FineWeb sequences, with four sequences reserved for selection. The selected `k=1` mapper uses the corresponding source layer for every target layer. Its serialized artifact is 203,446,520 bytes.

Each rollout NN is a rank-8 linear residual applied independently to K and V at all 48 layers and four KV heads:

`mapped_cache = base_cache + B(A(base_cache))`

It has 786,432 learned parameters total. The target model is frozen. For each training example, the source cache is injected into the target, the target is rolled out for 32 oracle-forced steps, and gradients minimize KL against the target model's normal-prefill distributions. The direct-base NN starts from the unchanged source cache. The ridge-base NN starts from the frozen ridge-mapped cache.

Training used 32 FineWeb examples and a frozen four-example validation set. Checkpoints were saved every five steps. Before any successful final-set row existed, the preregistered selection rule chose:

- Direct-base residual: step 5, rank 8, LR 1e-3
- Ridge-base residual: step 70, rank 8, LR 3e-4 through step 40 then 1e-4

Approximate H100 wall times, including repeated model loading, were 5.4 minutes for the ridge pipeline, 17 minutes for the 40-step direct residual, 34 minutes for the 80-step ridge residual, and 14.4 minutes for the final sequential evaluation. Downloads are excluded.

## Why the outcomes differ

The paired evidence supports a limited mechanistic interpretation:

- The direct residual's gain strongly tracks error left by direct transfer: Pearson r=0.72. It appears to spend capacity on the hardest direct-transfer samples.
- Ridge itself also helps the hardest direct-transfer samples disproportionately: r=0.80 between direct error and ridge gain.
- After ridge, the residual gain has almost no relationship to remaining ridge error: r=0.13. Its mean effect is negative and it loses on 17 of 28 samples.
- The frozen four-sample validation curve is noisy. Direct-base validation is best at step 5 and degrades afterward; ridge-base changes are small across checkpoints. This makes small-data checkpoint selection fragile.

A plausible explanation is that ridge already removes most of the low-dimensional systematic mismatch that this rank-8 linear residual can learn from 32 examples. The remaining error may need more data, a different objective, nonlinear capacity, or sample-conditioned mapping. This is evidence-supported interpretation, not causal proof.

## Integrity and reproducibility

- Exact protocol and all pre-measurement amendments: [`protocol.json`](protocol.json)
- Raw paired rows: [`sequential-final/final_rows.jsonl`](sequential-final/final_rows.jsonl)
- Evaluator summary: [`sequential-final/final_summary.json`](sequential-final/final_summary.json)
- Independent recomputation: [`independent_stats.json`](independent_stats.json)
- Analysis and graph source: [`analyze_and_plot.py`](analyze_and_plot.py)
- Remote artifact and cache checksums: [`SHA256SUMS`](SHA256SUMS)
- Local bundle checksums: [`LOCAL_SHA256SUMS`](LOCAL_SHA256SUMS)

Independent verification confirmed 28 unique sample IDs and input hashes, exact row order against the frozen cache manifest, hashes for all 28 remote source-cache shards, hashes for all retrieved lightweight final artifacts, and selected mapper/checkpoint provenance. Recomputed means exactly match the evaluator summary.

Large artifacts remain on `ubuntu@192.222.52.220` under `/home/ubuntu/kv-runs/qwen3-30b-sibling-20260816T004950Z/`. The mapper and selected checkpoints are authenticated by `SHA256SUMS`; all intermediate checkpoints remain in the same run tree.

## Figures

- [`30b-four-way-explanation.png`](30b-four-way-explanation.png) and [SVG](30b-four-way-explanation.svg): four-way result, paired per-sample effects, and relationship to residual base error
- [`30b-optimization-curves.png`](30b-optimization-curves.png) and [SVG](30b-optimization-curves.svg): frozen validation trajectories and selected checkpoints

## Caveats

This is a controlled `n=28` mechanistic experiment, not a production benchmark. Samples are correlated windows from one corpus, confidence intervals are paired t intervals without multiplicity correction, and selection used only four validation examples. Raw-token compatibility was verified, but the siblings have different chat templates and no chat formatting was used. The static-ridge point estimate is best, yet its paired interval versus direct includes zero. A larger multi-corpus evaluation and a larger training/validation set are needed before making a scaling claim.
