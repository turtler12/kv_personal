# Isolated held-out per-target adaptive-k result

Run: `qwen3-adaptive-k-lambda10-20260810T001700Z`  
Hardware: NVIDIA H100 80GB HBM3  
Model pair: Qwen3-0.6B → Qwen3-1.7B  
Fit: FP64 ridge solve, λ=10, candidate k ∈ {1,2,3,4}

## Protocol

The maps were fit on the existing 50 FineWeb-Edu calibration sequences. The 25 disjoint selection prompts were split before analysis into 12 tuning prompts and 13 confirmation prompts.

For each prompt, target layer, and candidate k, only that target layer's mapped cache was changed. Every other target cache layer remained at the k=1 baseline. The measured response was that layer's attention-output cosine against the native target-model oracle. This removes the main confound in comparing four global-k models.

For each target layer, the declared selection rule was the smallest k within one standard error of the highest tuning mean. The confirmation partition was not used to select k.

## Result

**Recommended k is 1 for all 28 target layers.** No target layer showed enough tuning evidence to justify the extra features and cost of k=2, 3, or 4 under the predeclared one-standard-error rule.

- Selected-k frequency: k=1: 28, k=2: 0, k=3: 0, k=4: 0
- Mean selected k: 1.000
- Mean confirmation cosine regret versus the post-hoc confirmation winner: 0.004252
- Strict tuning point-estimate winners: k=1 for 15 layers, k=2 for 11, k=3 for 2, k=4 for 0
- Strict tuning and confirmation winners agreed on 18 of 28 layers

The point-estimate winners vary, but those small gains were not strong enough to survive the uncertainty-aware complexity rule. Treating the confirmation winner as the answer would leak confirmation data into model selection.

## Global-k check

| k | Held-out attention cosine | Held-out next-token NLL |
|---:|---:|---:|
| 1 | 0.826191 | **3.984427** |
| 2 | 0.826100 | 4.083816 |
| 3 | 0.824384 | 4.044439 |
| 4 | 0.817492 | 3.998360 |

The independent global comparison also selects k=1.

## Artifacts

- `adaptive_k_ablation_isolated.json`: complete layer-level statistics
- `adaptive_k_ablation_isolated.md`: compact layer table
- `fit/adaptive_k_interventions.json`: raw isolated intervention measurements
- `adaptive_k_selected_layers.png`: heatmap with the selected source layer outlined per target
