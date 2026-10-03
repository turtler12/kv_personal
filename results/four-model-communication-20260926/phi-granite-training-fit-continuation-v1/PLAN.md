# Prospective Phi-to-Granite pure-KL TRAIN fitting continuation

Status: prospective and outcome-blind. This study continues only the independently accepted cumulative-512 `pure_kl` endpoint from the completed 16-case Phi-to-Granite TRAIN fitting diagnostic. The choice mirrors the fixed-budget Qwen-to-Phi continuation and does not claim that pure KL won the prior H100 comparison: the KL-plus-cache endpoint was comparable. No DEV cohort is used, and the study cannot certify quality, generalization, routing, or promotion.

## Fixed intervention

- Input checkpoint: the physical cumulative-512 pure-KL adapter, SHA-256 `d3a9de9ea448a0fea4e43c36c589ddce1d5a07ef0bb5a92a8fef684376a6b17d` (616,454,201 bytes).
- Data: the identical 16 article-disjoint TRAIN cases, exact order, and the already captured Phi source tensors. No source recapture and no Phi source-model load are allowed.
- Optimization: construct a fresh AdamW optimizer (`lr=1e-5`, `eps=1e-6`, weight decay `.01`, `foreach=false`); optimizer state is explicitly not resumed. Run exactly 1,536 additional pure-KL updates, 96 exact 16-case repeats, for cumulative step 2,048. Save only the fixed final endpoint.
- Objective: `KL(P_native || Q_mapped)` with CE=0 and cache-MSE=0. The declaration retains `weight_sweep:false`.
- Resource boundary: unchanged H100 UUID, 44 GiB allocator limit, 43 GiB sampled process ceiling, persistent lock, protected service, deterministic eager FP32 Granite execution, and the accepted post-update and post-case lifetime barriers. Barrier samples establish memory only at their observation points and do not claim an unsampled process peak.

## Frozen evaluation

After the cumulative-2048 endpoint is frozen and the fresh optimizer is deallocated, evaluate exactly two checkpoints on the same TRAIN cases: cumulative-512 start and cumulative-2048 endpoint. Each has 16 rows. Native-full/native-cached parity, mapped source-only proof, physical pre-adapter zero, shuffled-source, and frozen-untrained controls remain mandatory. Native prefix state is never supplied to mapped arms.

The primary fitting criterion is mean native KL <= .02 in both the short and long buckets at cumulative step 2,048. This is an optimization and expressivity diagnostic on exposed TRAIN examples only.

For each bucket that still fails .02, compute the final 16 continuation-epoch OLS slope and the relative improvement from the first to last of the final 8 epoch means. A failing bucket is descriptively plateau-consistent only when slope >= -1e-4 and final-8 relative improvement <5%; otherwise it remains descriptively declining. These summaries do not change the primary result or select a checkpoint.

## Interpretation and lifecycle

- Fit in both buckets: fitting reached on this TRAIN cohort by the fixed cumulative-2048 endpoint.
- Failure with continued decline: the fixed budget ended before a plateau was established; this does not establish eventual fit.
- Failure with plateau-consistent traces: fitting was not demonstrated under this checkpoint, objective, optimizer reset, and budget; it does not prove structural impossibility.

All controls are descriptive. Correct-source fitting alone does not prove source-conditioned transfer if controls also fit. The endpoint is not selected for later work by this study. `quality_certified`, `route_qualified`, `qualification_allowed`, and `promotion_allowed` remain false.

The inner execution timeout is 4,200 seconds; training and evaluation stage bounds are 3,000 and 900 seconds. The operator timeout is 4,260 seconds. Cleanup evidence is required on success and failure.
