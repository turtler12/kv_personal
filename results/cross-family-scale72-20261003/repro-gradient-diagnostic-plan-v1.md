# V10/V11 first-update gradient reproducibility diagnostic

## Purpose

Determine whether the V10/V11 step-512 mismatch begins in CUDA backward computation, without changing either failed campaign, applying an optimizer update, or reading development/final outcomes.

The existing evidence narrows the boundary:

- V10 and V11 use the same first 512 case IDs, frozen data, paired-capture metadata, FP64 ridge records, and exact step-0 mapper state.
- Their first update has bit-equal loss, CE, and MSE, but different pre-clip gradient norms: `0.4162384271621704` versus `0.4165791869163513`.
- The norm is below the clip threshold `1.0`, so clipping cannot explain the first difference.
- Forward metrics diverge on update 2. The V11 schedule-only driver change therefore does not explain the first raw-gradient difference.

This supports a CUDA-backward hypothesis; it does not yet prove it.

## Fixed inputs and fail-closed provenance

Run only on the original H100 host, where the private captures and checkpoints already reside. Bind and verify before loading tensors:

- immutable V10 source/config/train `DONE.json` and exact V10 `step-00000.pt` payload;
- V10 capture manifest and paired-capture-context metadata;
- original case `train-202620030-0038-t256`, counterfactual case `train-202620030-0038-t256-counterfactual`, and capture files `0409.pt` and `0409-counterfactual.pt`;
- the frozen train/counterfactual JSON hashes and the case-to-capture mapping;
- model/tokenizer manifests, runtime placement, PyTorch/CUDA versions, GPU UUIDs, source hashes, and diagnostic-script hash.

Reject existing output, any hash mismatch, a non-residual-only mapper policy, trainable affine parameters, missing captures, or unexpected case/question/token counts. Load no development or final data. Export statistics and hashes only; private tensors remain on the host.

## Exact replay

Use a diagnostic-local backward routine matching [`train_update`](../../research/router/research/real_kv_transfer/cross_family_scale.py#L86) through line 141:

1. Load V10 step 0 into the mapper and verify every mapper tensor against the checkpoint.
2. Apply the recorded residual-only policy: only `down` and `up` require gradients; `weight`, `bias`, and normalization/selection state remain frozen.
3. Restore captured CPU and CUDA RNG states, clear every gradient with `set_to_none=True`, and verify the frozen source and target have no gradients.
4. Process the original and counterfactual contexts sequentially, with all eight questions per context, the same `0.5` context weighting, normalized CE, cache MSE, teacher forcing, and backward order used by production.
5. Stop immediately after the final `loss.backward`. Do not call `clip_grad_norm_` or `optimizer.step`.
6. Record raw gradients, release graphs, reload the exact step-0 mapper state, restore RNG state, and repeat.

Do not call production `train_update` directly because it clips and updates at lines 142–145. Do not change attention implementation, dtype, cache construction, question order, loss, or device placement.

For each `down` and `up` layer gradient, record shape, dtype, finiteness, nonzero count, SHA-256 of canonical contiguous FP32 bytes, L2 norm, max absolute value, and sum/sum-of-squares accumulated in FP64. For each pair of trials record exact equality, differing element count, maximum and mean absolute difference, relative L2 error, RMSE, and cosine similarity. Compute the global raw norm from FP64 sums without mutating gradients, and compare it with the recorded V10/V11 first-update norms.

Use two fresh processes for the decisive comparison. A same-process reset is a useful first check, but exactness there would not explain the already observed cross-process campaign difference.

## Diagnostic arms

Run two independent trials for each policy:

1. **Recorded policy:** exactly the current V10 runtime flags. This tests whether identical inputs reproduce the gradient divergence.
2. **Deterministic-error policy:** before CUDA initialization, set `torch.use_deterministic_algorithms(True, warn_only=False)`, retain float32 matmul precision `highest` and TF32 disabled, and record `torch.are_deterministic_algorithms_enabled()` plus all relevant backend flags. The installed PyTorch 2.7 documentation says unsupported nondeterministic operations raise rather than silently changing behavior and warns that this switch alone may not ensure full reproducibility.

Pinned PyTorch documentation also states that CUDA 10.2+ matrix operations may require `CUBLAS_WORKSPACE_CONFIG=:4096:8` or `:16:8`. If the deterministic arm reports that requirement, preserve the error, then run one separately declared arm with `:4096:8` set before process/CUDA initialization. Do not introduce other environment, attention-backend, or precision changes.

## Acceptance and interpretation

- **Recorded-policy gradients differ; deterministic-policy gradients are exact:** causal evidence supports CUDA nondeterminism in the backward path. A recovery experiment may use the deterministic policy, but it must be a new immutable protocol and fresh campaign.
- **Deterministic policy raises:** preserve the exact operation/error. Do not silently substitute kernels or relax the V11 proof. A separate reviewed kernel-policy diagnostic is required.
- **Both policies differ:** deterministic mode is insufficient; isolate the first differing layer/question with the same fixed inputs before another training campaign.
- **Both policies are exact:** repeat the recorded arm across fresh processes and compare runtime/GPU/backend provenance. The campaign difference then lies outside the replayed backward boundary.

No outcome in this diagnostic validates V11 or permits development/final evaluation. V11 remains failed and immutable.

## Smallest scientifically clean recovery

If the deterministic arm is exact, predeclare one new runtime-policy factor and rerun all GPU stages from a fresh FP64 ridge fit and fresh AdamW state. Preserve data, residual-only rank 64, learning rate `7.5e-6`, two-pass order, 1,024 updates, losses, checkpoint cadence, selection, quality gates, controls, and paired timing.

The exact shared-checkpoint proof must compare the 1,024-update candidate with a new 512-update deterministic control started from the same ridge state and run under the same deterministic policy. It must not compare against V10, which used the earlier nondeterministic policy. Require exact equality at steps 0, 128, 256, 384, and 512 before any development evaluation. Keep the unused final set sealed until all unchanged development gates pass.
