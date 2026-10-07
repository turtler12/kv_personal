# Fixed-weight input-normalization diagnostic

Prospective implementation plan. A single bounded GPU run may proceed after independent review of this plan, its frozen data selection, implementation, and resource projection. This is a training-data diagnostic, with no route qualification, winner, or follow-on training authorized by its result.

## Evidence and question

The accepted direct-map evaluation lost all 64 paired comparisons against its control. The subsequent accepted cache-error diagnostic found substantially larger errors at most layers. That comparison changed both weights and routing. Inspection of `direct_map_initialization.py` establishes that the earlier intervention loaded the step-2496 checkpoint and changed only `selected`: it retained the original layer-specific input means, scales, and learned transformations.

Test whether recalibrating input means and scales reduces the mismatch conditional on the fixed direct route. Do not rerun full initialization: that would also refit the decoder and target statistics while retaining trained bias and residual parameters.

## Fixed arms and data

Construct each arm independently by strict-loading the same accepted step-2496 state, before any forward pass:

- A: original normalized-depth route and original input statistics.
- B: frozen direct route and original input statistics. Only `selected` may differ from A.
- C: frozen direct route and source-only recalibrated input statistics. Only `x_mean` and `x_scale` may differ from B.

All floating parameters, encoder, decoder, bias, residual weights, target means/scales, model state, and RNG state must be identical across arms before measurement, apart from the explicitly permitted input buffers. Prove exact state manifests and before/after freeze identities. No optimizer, gradient, ridge solve, checkpoint write, or target-based calibration is permitted.

Use the accepted TRAIN960 order and source manifest. The calibration split is the first 16 cases in each prefix bucket; measurement is the next 16 in each bucket. Preserve their relative accepted order. This produces 32 calibration and 32 measurement cases, with 16 approximately-256 and 16 approximately-512 cases in each split. Assert case, article, and source-file disjointness. Freeze exact case IDs, original steps, source records, provenance bindings, and split hashes before any tensor-value access. These are already-used training cases, not fresh held-out quality evidence.

The accepted data SHA-256 is `9860b6072800e92749486fbeffe310ac86405844724991e60cee229eed7ea1db`; the accepted source-manifest SHA-256 is `08da5e54b4064bfe08dd8ea9b2eec5a47874ec9d077b516759a60cb546bb8d9c`.

## Source-only estimator

Render target token geometry and align each calibration source content using the accepted sparse alignment implementation. Rendering and alignment use tokenization metadata only; calibration executes no target-model forward and reads no native target content, labels, suffix scores, or measurement-case tensors.

Use the existing initialization sampling rule: maximum token budget 16,384, 32 documents, 512 sampled positions per document or all positions when shorter. Indices are `torch.linspace(0, T-1, min(512,T)).long()` in the frozen document order. For each target layer concatenate the selected source-layer vector and source-layer-zero vector, then concatenate documents in order. Every sampled token has equal weight; documents can contribute different row counts when shorter than 512.

Compute the per-coordinate arithmetic mean and sample standard deviation (`correction=1`), then `clamp_min(0.01)` on the standard deviation. Arithmetic is FP32 on CPU, with `statistics_device="cpu"` recorded in the proof. Calibration captures must be frozen CPU tensors of exact shape `[36,T,2048]`; resulting input statistics have shape `[40,1,4096]`. Reject nonfinite inputs/results, fewer than two total rows, or unexpected shapes; do not omit rows. Only C's input means and scales are written. Freeze every arm in evaluation mode with all parameters having `requires_grad=False` before measurement. Calibration may change these buffers at all 40 layers, including layers whose route index did not change. Thus C−B also contains the effect of using a different calibration sample; it is not uniquely an estimate of route-specific stale statistics.

## Measurement and controls

Stream the 32 measurement cases in their frozen order, one case at a time. Create isolated native full-continuation logits and native prefix K/V in memory before executing any arm. Freeze the reference tensors for that case. Check native cached-suffix parity against native full logits with KL tolerance 1e-5, absolute NLL difference 1e-4, and exact agreement on all 64 scored argmax tokens, preserving the accepted continuation-scoring domain.

For A, B, and C in that order, execute mapped correct-source and physically zeroed pre-adapter source cached suffixes. Validate the exact source identity, prefix/suffix IDs, cache geometry, and trace. Neither mapped path may run a target prefix or receive native target content. Record correct-source and source-zero KL/NLL for every arm. Wrong-source and seeded controls are explicitly `not_replayed`; previous endpoint controls are not evidence for these new adapter states. No quality claim may be made.

Use the accepted FP64 cache-error computation for every target layer and both K/V halves: uncentered residual SSE divided by coordinate-centered native SST. Reject nonfinite values and nonpositive SST without epsilon or clipping. Preserve all 96 arm/case rows and 7,680 scalar layer/component measurements. Report every layer/component in both buckets, without ranking or selecting layers.

For each case/arm, define pooled cache error as the sum of its 80 SSE values divided by the sum of its 80 SST values. For each bucket report (1) the mean of its 16 case errors, (2) pooled SSE/SST over all its cases, (3) each layer/component's mean error and pooled SSE/SST, and (4) paired B−A, C−B, and C−A differences and strict improvement counts. Also report per-bucket mean correct-source and source-zero KL/NLL and paired differences.

Define normalization-recalibration support only if C has lower mean case error AND lower pooled cache error than B in both buckets, and at least 9 of 16 case-error improvements per bucket. Functional recovery additionally requires lower mean correct-source KL, at least 9 of 16 paired KL improvements, and no increase in mean NLL delta in each bucket. Report these as diagnostic conditions; neither is route qualification. Report recovery fraction `(B-C)/(B-A)` for each aggregate descriptively, with null for exactly zero denominator, no clipping, and no hypothesis-test or population-generalization claim.

B−A is the route intervention conditional on the original normalization. C−B is normalization recalibration conditional on the direct route. These are sequential, potentially interacting interventions, not an additive causal decomposition. A−C records the remaining difference after recalibration. Even a pass does not establish an optimal layer map.

## Execution bounds and stop

Reuse existing source files and the common checkpoint through same-file-descriptor, no-follow, pre/post-stat guarded loads. Check exactly 64 source identities plus the common checkpoint. Historical files must never be rehashed, copied, or transferred. Persist only code/configuration, traces, scalar metrics, and metadata; write no tensors or native references.

Keep the original GH200 UUID, lock, empty external-owner baseline, deterministic settings, and disabled TF32. Keep the existing 600-second outer and 480-second inner deadlines, 44-GiB allocator cap, 43-GiB process-GPU cap, 64-GiB RSS cap, 64-GiB host-available floor, and 30-GiB disk reserve. A shape-based resource projection must cover calibration storage, one native case, one device-resident adapter, references, metrics, and metadata before launch. Do not increase a bound to rescue a failed run.

Validate code/configuration and source stat identities without CUDA first. Inspect current local and remote processes before the sole dispatch. Preserve unrelated H100 service PID68068. On any error preserve evidence and clean up only this task's state. Collect metadata once after clean exit and reaping; independently replay the saved result and controls. Stop this diagnostic after acceptance regardless of outcome. Any subsequent training or fresh quality evaluation requires a separate evidence-supported proposal.
