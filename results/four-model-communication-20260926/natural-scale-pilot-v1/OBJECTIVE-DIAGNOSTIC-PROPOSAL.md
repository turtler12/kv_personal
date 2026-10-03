# Objective diagnostic proposal after a negative scale result

## Question and recommendation

If the running 2,048-unique pilot is valid and fails its frozen scientific gates, the next experiment should be a **no-update component-gradient audit on a new TRAIN-only cohort**. It should precede another training run. This is the smallest experiment that can distinguish loss-component scaling or conflict from a weak path through the adapter's representation and position parameters without spending a new DEV cohort or changing the frozen objective.

The present evidence favors this ordering, but does not select either explanation. In the earlier repeated-document run, CE and teacher KL decreased together while normalized cache MSE barely moved; CE and KL also usually moved together on the retired DEV cohort. That is evidence against a simple scalar CE-versus-KL tradeoff, but scalar values do not reveal gradient direction. The current loss is exactly

`CE + KL(P_native || P_mapped) + 0.02 * normalized_cache_MSE`

followed by one global clip at norm `1.0` ([train_core.py](train_core.py)). The adapter first chooses one fixed source layer per receiver layer, concatenates it with source layer zero, projects to a rank-256 latent, applies sparse token alignment with geometry-conditioned FiLM scale and shift, and independently decodes each receiver layer ([mesh_adapter.py](mesh_adapter.py)). Thus both objective scaling and the fixed layer/token representation remain plausible.

## Frozen audit cohort and checkpoints

Before reading the scale result, freeze 32 new WikiText TRAIN articles, 16 in each established prefix-length bucket. They must be disjoint by article hash from every historical TRAIN, DEV, heldout, native-calibration, and diagnostic cohort. Within each bucket, select eight cases from each half of the frozen Phi-prefix-token distribution. Bind article identity, Qwen and Phi rendered IDs, target IDs, geometry, shuffled-source donor, and capture hashes before model execution.

Audit two immutable checkpoints only:

1. the common step-4608 parent;
2. the sole step-2048 endpoint, only if the running study is execution-valid and scientifically negative.

The scale DEV rows must not enter case selection, thresholds, checkpoint choice, or interpretation of individual audit cases. If the scale run is invalid, stop and repair its execution boundary before this audit. Do not substitute an intermediate checkpoint.

For every checkpoint and case, retain the existing frozen native-full/native-cache parity, correct-source mapping, physical pre-adapter zero, within-bucket shuffled source, and frozen-untrained-mapper arms. Require the same source-only traces, suffix-only recipient traces, target-ID bindings, frozen model and adapter manifests, and strict cleanup used by the pilot. These arms remain preservation evidence; they are not used to tune component weights.

## Measurements

Run the normal teacher and mapped forwards once per component evaluation with the same FP32 Phi runtime, 64 target tokens, source capture, sparse alignment plan, and frozen adapter state. Perform no optimizer step and do not modify Adam state. Recompute the forward for each component rather than retaining a multi-component graph across cases.

For CE, teacher KL, and normalized cache MSE separately, compute exact gradients with respect to:

- mapped prefix content before `content_to_cache`;
- all trainable adapter parameters together;
- each predeclared parameter group: `encoder`; `decoder+bias`; `residual_down+residual_up`; and the four `film_*` position parameters.

Record finite component values, unweighted gradient norms, the MSE norm after multiplying by `0.02`, pairwise cosine similarities, and the norm and direction of the weighted combined gradient. Also record per-target-layer mapped-content gradient norms and normalized cache residual MSE. Reduce exact gradient dot products group by group on CPU so that the audit does not require three full parameter-gradient copies on GPU. Delete each graph and all gradient tensors before the next component.

For the combined frozen objective, record the pre-clip norm and implied clip scale. Global clipping rescales the combined direction uniformly, so component cosines must be measured before clipping. Report, but do not gate on, the fraction of combined squared norm in each parameter group.

All 32 cases must have positive finite mapped-content and total parameter-gradient norms for CE and KL. MSE may be small, but its raw gradient must be finite; a zero raw MSE gradient on any case is an execution failure because the mapped content and native prefix content are unequal in the established implementation.

## Prospective decision rules

All classifications require exact inventory, finite arithmetic, frozen manifests, native-cache parity, source-only and physical-zero proofs, unchanged target IDs, and strict cleanup.

Classify `CE_KL_GRADIENT_CONFLICT_SUPPORTED` only when both conditions hold at the step-2048 endpoint:

- CE-versus-KL total-parameter cosine is negative on at least `24/32` cases; and
- its median is at most `-0.10` overall and is below zero in each length bucket.

This result authorizes one later matched objective contrast on fresh TRAIN and fresh DEV. It does not choose a weight. The later contrast must compare the unchanged objective with one frozen alternative while holding data, updates, initialization, capacity, optimizer, and evaluation fixed.

Otherwise classify `CE_KL_GRADIENT_CONFLICT_NOT_SUPPORTED`. Then evaluate the following descriptive discriminator:

- `CACHE_TERM_EFFECTIVELY_INERT` when the median ratio `||0.02*g_MSE|| / ||g_CE + g_KL||` is at most `0.05` overall and in both buckets, with the ratio at most `0.10` on at least `24/32` cases.
- `CACHE_TERM_ACTIVE` otherwise.

This rule identifies whether the cache term can materially steer the current update. It does not authorize increasing its coefficient. A larger coefficient could damage native-relative logits even when cache residual falls.

Independently report a representation-path diagnostic. Mark `POSITION_PATH_WEAK` only if CE and KL conflict is not supported and, for both CE and KL, the `film_*` group receives at most `1%` of total squared parameter-gradient norm on at least `24/32` cases while mapped-content gradients remain positive in every target layer. Mark `LAYER_PATH_CONCENTRATED` only if at least `75%` of mapped-content gradient squared norm falls in the same predeclared quarter of target layers on at least `24/32` cases for both CE and KL. These thresholds are diagnostic flags, not quality gates. Either flag supports a later fixed architecture contrast; absence of both leaves representation insufficiency unresolved.

If CE/KL conflict is unsupported, the cache term is not inert, and neither representation-path flag fires, classify `AUDIT_INCONCLUSIVE` and stop. Do not respond by adding epochs, increasing rank, changing layer routing, or sweeping weights on this cohort.

## Follow-up authorized by each result

- `CE_KL_GRADIENT_CONFLICT_SUPPORTED`: run one matched two-arm objective experiment. The alternative should remove hard-label CE and retain teacher KL plus the unchanged `0.02` cache MSE. This directly tests whether hard-label and teacher distributions compete; it is preferable to a weight sweep.
- `CACHE_TERM_EFFECTIVELY_INERT` without CE/KL conflict: run one matched two-arm objective experiment comparing the unchanged objective with a single predeclared cache coefficient. Choose that coefficient from a separate TRAIN-only calibration so its median weighted MSE gradient norm matches, but does not exceed, the median `||g_CE+g_KL||`; freeze it before optimization. Do not use DEV to select it.
- `POSITION_PATH_WEAK` or `LAYER_PATH_CONCENTRATED` without objective conflict: keep the objective unchanged and test one architecture contrast that changes only the implicated path. For a weak position path, compare the current learned FiLM path with a frozen identity-position control. For concentrated layer gradients, compare the current fixed source-layer selection with one predeclared learnable source-layer simplex initialized to exact current routing. Do not change both paths together.

Every training follow-up must use new TRAIN and another fresh DEV cohort, preserve physical-zero, shuffled-source, and untrained-mapper controls, and retain all current relative and absolute quality gates without relaxation. Passing any diagnostic or follow-up authorizes only a fresh confirmation; it does not certify quality, qualify a route, or permit promotion.

## Evidence and limitations

Evidence from the implementation:

- CE, KL, and cache MSE share one graph and are summed before one global clip; the current trace records only the combined pre-clip norm, so it cannot establish component dominance or conflict.
- The cache loss is normalized by fixed adapter `y_scale` and weighted by `0.02`; its scalar trajectory alone cannot show whether its gradient is negligible.
- The adapter has distinct layer projection, decoder/residual, and geometry-conditioned FiLM parameter groups, allowing the proposed groupwise audit without changing the model.
- Token alignment is a fixed sparse row-stochastic plan derived from renderer geometry. The audit can localize weak gradients or residuals, but it cannot prove that an alternative alignment would generalize.

Hypotheses remaining after a negative scale result:

- CE and teacher KL may conflict in parameter space despite correlated scalar values.
- The cache term may be too weak to steer updates, or it may be active but unable to overcome a representation floor.
- Fixed source-layer selection or the learned position path may restrict useful gradients.

The audit distinguishes these hypotheses only enough to choose one controlled follow-up. It cannot establish capacity limits, optimal weights, or route quality by itself.
