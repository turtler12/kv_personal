# Prospective pure-KL TRAIN fitting continuation

Status: prospective and outcome-blind. This study continues only the accepted `pure_kl` endpoint from the completed 16-case TRAIN fitting diagnostic. It does not reuse or inspect any DEV cohort and cannot certify quality, generalization, routing, or promotion.

## Fixed intervention

- Input checkpoint: the physical 512-update pure-KL adapter, SHA-256 `8ba4677b8af3c0a65e908819b42093e775ffa713d87996f4742e9c57b9746c90` (392,225,017 bytes).
- Data: the identical 16 article-disjoint TRAIN cases, exact order, already captured Qwen source tensors, and identical Phi rendering. No recapture and no source-model load are allowed.
- Optimization: construct a fresh AdamW optimizer (`lr=1e-5`, `eps=1e-6`, weight decay `.01`, `foreach=false`); optimizer state is explicitly not resumed. Run exactly 1,536 additional pure-KL updates, 96 exact 16-case repeats, for cumulative step 2,048. Save only the fixed final endpoint.
- Objective: `KL(P_native || Q_mapped)` with CE=0 and cache-MSE=0. The original objective declaration retains `weight_sweep:false`.
- Resource boundary: unchanged GH200 UUID, 44 GiB allocator limit, existing process and disk ceilings, persistent lock, protected service, deterministic eager FP32 Phi execution, and post-update memory barriers.

## Frozen evaluation

After the cumulative-2048 endpoint is frozen and the fresh optimizer is deallocated, evaluate exactly two checkpoints on the same TRAIN cases: the accepted cumulative-512 start and cumulative-2048 endpoint. Each has 16 rows. The native-full/native-cached parity proof, mapped source-only proof, physical pre-adapter zero, shuffled-source, and frozen-untrained controls remain mandatory. Native prefix state is never supplied to mapped arms.

The primary fitting criterion is mean native KL <= .02 in both the short and long buckets at cumulative step 2,048. This is an expressivity/optimization diagnostic on exposed TRAIN examples only.

For each bucket that still fails .02, compute the final 16 continuation-epoch OLS slope and the relative improvement from the first to last of the final 8 epoch means. A failing bucket is descriptively plateau-consistent only when slope >= -1e-4 and final-8 relative improvement <5%; otherwise it remains descriptively declining. These plateau summaries do not change the primary fit result and do not select a checkpoint.

## Interpretation and lifecycle

- Fit in both buckets: fitting reached on this TRAIN cohort by the fixed cumulative-2048 endpoint.
- Failure with continued decline: the fixed budget ended before a plateau was established; this does not establish eventual fit.
- Failure with plateau-consistent traces: fitting was not demonstrated under this checkpoint, objective, optimizer reset, and budget; it does not prove structural impossibility.

All controls are descriptive. Correct-source fitting alone does not prove source-conditioned transfer if controls also fit. The endpoint is never selected for any later task by this study. `quality_certified`, `route_qualified`, `qualification_allowed`, and `promotion_allowed` remain false.

The inner execution timeout is 2,400 seconds; training and evaluation stage bounds are 1,800 and 600 seconds. The operator timeout is 2,460 seconds. Cleanup evidence is required on success and failure.
