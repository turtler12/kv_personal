# TRAIN-only objective and gradient diagnostic

This no-update GPU experiment follows the valid negative 2,048-unique Qwen-to-Phi scale study. It investigates the training objective before another training run. It is neither heldout evaluation nor route qualification. All earlier failed results, source-only traces, physical pre-adapter zero controls, and quality thresholds remain unchanged.

## Fixed inputs and scope

Use the already frozen 32 new WikiText TRAIN articles: 16 per prefix bucket, eight per within-bucket Phi-prefix half, selection seed 2026100104, exactly 64 scored Phi continuation tokens per case. The cohort was frozen before reading the scale outcome and is disjoint from every scanned prior cohort, including all 2,112 scale and 160 Phi-to-Granite articles. Its file SHA is b1203f5a05f4c05e18be21d2e5cfd7afbaf0fa97516c4d8c0fe764c8f4d75b0b. Do not replace cases after inference.

Audit two fixed adapters: original parent step4608 SHA222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137, and the completed scale step2048 SHA0bbb5ecbc3182170fa43cff360ee07739add3fa8ea94c8396c0d7cf63193ad37. The second checkpoint is a failed development endpoint, not a promoted model. There is no optimizer, parameter update, checkpoint selection, or DEV access.

Capture 32 fresh Qwen FP16 source prefixes on GH200, with source-only traces and immutable capture hashes. Unload Qwen with strict-zero CUDA cleanup before loading frozen Phi FP32/eager. For each adapter and case preserve the existing native full/cached, correct-source, physical pre-adapter zero, shuffled-source, and frozen default mapper measurements and suffix-only receiver proofs. The independently seeded default mapper copies normalization only. Both adapters and both base models must remain byte-identical to their initial manifests.

## Primary measurement: objective versus fidelity target

For a scored token, let P be native Phi's probability distribution, Q the mapped distribution, and y the reference token. The current equal-weight CE plus teacher-KL terms have matching mean-over-64 normalization. Ignoring their constant and the separate cache term,

    CE(y,Q) + KL(P||Q) = -sum_i (P_i + 1[i=y]) log Q_i + constant.

Its unconstrained output-distribution minimizer is Q*=(P+onehot(y))/2. It generally differs from P. This is an analytic property of the objective, not an empirical proof that it caused the entire observed gap: the adapter constraint, cache term, optimizer, and finite training alter the realized solution.

Record for all 64 tokens in every case native reference probability p=P_y and:

    KL(P||Q*) = (1-p)*log(2) + p*log(2*p/(1+p))
    CE(y,Q*)  = -log((1+p)/2).

Define the p=0 product by continuity as zero, and p=1 KL as zero. Also record their equal-weight sum. Cross-check this formula against a full-distribution calculation in tests. Preserve native reference log-probability separately so softmax underflow does not fabricate infinite native CE.

Reduce by arithmetic mean over 64 tokens, then equal-weight mean over the 16 cases in each bucket. Require the native quantities to match across adapters. Classify `EQUAL_WEIGHT_OUTPUT_TARGET_MISMATCH` if the mean analytic KL at Q* is strictly above 0.02 in both buckets; otherwise use `OUTPUT_TARGET_MISMATCH_INCONCLUSIVE_AT_THIS_COHORT`. Report the per-case and per-bucket values regardless of classification. This 0.02 comparison diagnoses coherence with the existing target; it does not change or satisfy a quality gate.

A positive diagnostic supports one later matched contrast of the unchanged loss against `KL(P_native||Q_mapped) + 0.02*normalized_cache_MSE`, keeping initialization, data, updates, optimizer, capacity, and controls fixed and using fresh TRAIN and fresh DEV. It does not select a weight, authorize a sweep, or establish that removing CE will work.

## Supporting measurements: component gradients

For CE, teacher KL, and normalized prefix-cache MSE, recompute each mapped forward graph independently with identical frozen state and targets. Detached native teacher tensors may be reused; any repeated teacher must have exact reference parity. Compute finite, graph-connected gradients with respect to mapped prefix content and every adapter parameter. Transfer detached gradients to CPU between components; retain no multiple component graphs on GPU.

Record exact float64-reduced squared norms, dot products, and cosines for all parameters, the four existing parameter groups (encoder; decoder plus bias; residual; position FiLM), mapped content, and per-target-layer content. Record the 0.02-weighted MSE norm, CE+KL and combined raw-gradient norms, implied global clip scale at 1.0, and group contributions. Include exact output-logit gradients `(Q-onehot(y))/64` and `(Q-P)/64` as reference measurements.

Zero parameter gradients are a possible scientific dead-path observation, not an execution failure. Represent undefined zero-norm cosines and zero-denominator ratios as null with explicit flags. Keep finite/shape/connectivity checks. Nonzero cache residual implies a nonzero gradient with respect to mapped content under this squared-error formula, but not necessarily a nonzero adapter-parameter gradient.

All gradient comparisons are descriptive. They describe pre-optimizer objective gradients; they do not reconstruct AdamW update directions, adaptive moments, or decoupled weight decay. The earlier proposal's cosine-count, cache-inertness, position-path, and layer-concentration thresholds are superseded as decision gates. Do not use them to authorize automatic coefficient calibration or architecture changes.

## Execution limits and acceptance

Use the existing GH200 UUID, protected service25085, persistent lock with original device64769/inode19190451 (never unlink), 50GiB free-memory admission, 44GiB allocator cap, 48GiB own-process cap, 64GiB host/RSS bounds, and 30GiB disk reserve. Bound source to600 seconds, recipient to1200 seconds, and the complete run to1800 seconds. Require exclusive new outputs, verified code/data/checkpoint hashes, finite tensors, exact case order and token geometry, frozen-state equality, complete two-adapter by32-case measurements and gradient rows, all controls, strict-zero cleanup, owned-process exit, and unchanged protected service.

An incomplete or malformed run is execution-invalid and is preserved separately from a scientific diagnostic outcome. Neither outcome certifies quality or qualifies any of the 48 requested paths. The original absolute 0.02 fidelity diagnostics and full route qualification criteria remain in force. After this audit the 32 articles remain TRAIN-only diagnostic inputs; they cannot be represented as fresh heldout evidence.
