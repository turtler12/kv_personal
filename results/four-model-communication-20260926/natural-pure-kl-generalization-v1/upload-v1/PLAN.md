# Prospective broad pure-KL generalization study

Status: frozen before training or DEV model outcomes. This study tests held-out generalization after one broad pure-KL pass. It cannot certify quality, routing, qualification, or promotion.

## Fixed intervention

Start from the accepted natural-scale cumulative-2048 adapter `0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37`, not either 16-case fitting endpoint. Reuse exactly the 2,048 natural-scale TRAIN cases and their existing physical Qwen captures in the original order. Do not load Qwen or recapture those cases. Construct fresh AdamW state and run exactly one 2,048-update pass with pure `KL(P_native || Q_mapped)`; CE and cache-MSE coefficients are zero and `weight_sweep:false`. No intermediate checkpoint is evaluated or selected. Freeze the sole endpoint and deallocate the optimizer before DEV evaluation.

## Fresh DEV

The 64 DEV cases are frozen outcome-blind with seed 2026100110: 32 per approximately-256/approximately-512 Phi-prefix bucket. Their article identities exclude every article exposed anywhere in the results inventory, including all prior route, TRAIN, DEV, heldout, fitting, Phi→Granite, and four-model cohorts. They are never optimized. Only these 64 new DEV source prefixes are captured. Evaluate the fixed start and endpoint on all rows, retaining native full/cached parity, correct source, physical pre-adapter zero, within-bucket shuffled source, and frozen-untrained mapper controls. Tiny deterministic native-parity failures are recorded and fail their gate but do not abort remaining descriptive rows.

## Prospective generalization gates

For each 32-case bucket, the endpoint must: (1) reduce mean native KL by at least .10 versus start; (2) lower KL on at least 20/32 paired cases; (3) have mean mapped NLL degradation versus start no greater than .05; (4) have no more than 8/32 cases with NLL degradation greater than .10; (5) beat physical-zero, shuffled-source, and frozen-untrained controls on both KL and NLL on at least 20/32 cases; and (6) pass native parity on all 32 cases. All gates are conjunctive in both buckets.

Report absolute endpoint mean native KL and mean mapped NLL delta against the unchanged .02 references separately; those absolute values do not qualify or promote the endpoint. Classify valid evidence as `PURE_KL_GENERALIZATION_SUPPORTED`, `PURE_KL_HARMFUL_TRADEOFF` when KL criteria pass but NLL preservation fails, or `PURE_KL_GENERALIZATION_NOT_SUPPORTED`. Invalid execution remains separate.

## Operations

Training stage deadline 2,400 seconds, DEV source capture 900 seconds, evaluation 1,200 seconds, inner deadline 4,800 seconds, operator deadline 4,860 seconds. Preserve the accepted GH200 UUID, 44 GiB allocator/process/disk ceilings, persistent lock and protected service. Require post-update/case memory barriers, physical source/checkpoint hashes before and after, frozen Phi and adapter manifests, strict-zero cleanup, and exclusive lifecycle receipts.
