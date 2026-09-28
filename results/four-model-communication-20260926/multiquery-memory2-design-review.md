# Multiquery decoder-memory repair review

## Verdict

Replacing the decoder's full-width out-of-place additions and denormalization with in-place operations on the newly allocated decoder output is a feasible, bounded repair. It preserves the adapter function, parameters, optimizer schedule, query objective, cache conversion, and source-only receiver path. The failed run remains failed evidence: it completed 499 updates, produced no scheduled post-training development checkpoint, and must not supply a restart checkpoint or quality claim.

The next probe must include `mesh-relation-32-d7f7bca41690130e492545e4`, the exact step-500 failure case and the global maximum Phi-prefix case in the 1,536-document training set. The previous relation probe case had 1,309 target tokens; this case has 1,321, which is enough to explain why the earlier 20-step probe did not exercise the failing allocation.

## Allocation diagnosis

The failure occurred in [`DirectedAdapter.decode`](../../research/router/research/real_kv_transfer/mesh_adapter.py#L80), on the line that computes the residual matrix multiplication and out-of-place sum. For the failed shape `[32, 1321, 6144]`, one float32 full-width tensor is 1,038,876,672 bytes, exactly **990.75 MiB**, matching the rejected MPS allocation. The traceback does not distinguish whether that allocation was requested by the residual matrix multiplication or the subsequent sum. Independently, once the primary decoder result and residual projection result exist, `output + residual` requires another full-width destination.

The current decoder has four avoidable full-width allocations:

- `bmm + bias` allocates the matrix-product output and a second broadcast-add result;
- `output + residual` allocates an avoidable 990.75 MiB destination; the traceback cannot identify whether this destination or the preceding residual matrix multiplication was the rejected allocation;
- `output * y_scale` allocates another full-width result;
- the final `+ y_mean` allocates another full-width result.

One returned full-width prediction is unavoidable because cache construction, receiver loss, and normalized cache MSE consume it. The repair should reuse that tensor rather than trying to eliminate it.

## Safe in-place boundary

One safe implementation is:

1. allocate `output = torch.bmm(latent, decoder)`;
2. apply `output.add_(bias)`;
3. compute the residual branch with the original matrix multiplication;
4. apply `output.add_(residual_projection)`;
5. apply `output.mul_(y_scale).add_(y_mean)`.

This does not mutate `latent`, source content, alignment messages, parameters, or normalization buffers. `output` is a fresh non-leaf matrix-product result with no earlier consumer. Addition backward does not need the overwritten output values. `y_scale` and `y_mean` are registered buffers without gradients, so multiplication backward needs the unchanged scale but does not need the pre-multiplication output to compute a scale gradient. The residual matrix-product backward needs its inputs, not its full-width result. These properties make the proposed reuse compatible with autograd.

Keep SiLU out of place for this repair. Its `[layers,tokens,residual_rank]` activation is small relative to `[layers,tokens,target_width]`, and changing its mutation behavior adds autograd risk without addressing the observed 990.75 MiB failure.

Compared with the old expression, in-place residual accumulation preserves the original residual matrix multiplication and avoids the new full-width sum destination. The theoretical live-tensor reduction at the failed expression is therefore one **990.75 MiB** tensor. Reusing the same output through bias and denormalization also avoids later full-width temporaries, although allocator behavior means those savings should not be added mechanically to predict total process memory. If this exact repair still fails on the bound case, token-chunked decode is the next bounded option; it is more invasive and should not be added before evidence requires it.

## Required equivalence tests

Tests should compare the repaired decoder to the original expression using identical nontrivial random parameters and inputs:

- outputs in float64 and float32, including nonzero bias, residual weights, means, and nonuniform positive scales;
- gradients for latent, decoder, bias, residual-down, and residual-up under a nonuniform upstream tensor, rather than only `output.sum()`;
- `torch.autograd.gradcheck` in float64;
- complete `DirectedAdapter` and `PositionAwareAdapter` forward/backward paths so sparse alignment gradients remain covered;
- anomaly detection or an ordinary second backward construction to catch in-place version-counter failures;
- unchanged state-dict keys and checkpoint loading.

Exact equality is reasonable where operation order is unchanged; otherwise use tight dtype-appropriate tolerances. The acceptance criterion is equivalent values and gradients, not merely finite gradients.

## Stronger execution probe

The replacement probe should restart from the original `mps-qwen-phi-train-v2/best.pt`, never from the failed run. Preserve online supervision, eight factual queries, one optimizer step per prefix, the loss weights, seed, FP16/eager receiver, MPS fraction 0.75, and empty-cache cadence 1.

Add the exact failed case to the already frozen stress panel and bind its identifiers:

- case ID `mesh-relation-32-d7f7bca41690130e492545e4`;
- frozen case SHA256 `b0bd0226861d9f85adf6da1c7ba16876e072da59b9c6fa2c87dd08af1ca660e9`;
- source capture tensor SHA256 `a4abe62ddf7a0e449acb523d558dc76e43a55d356a78e845b9eae5d21a3403ce`;
- Qwen prefix length 1,251 and Phi prefix length 1,321;
- eight query microbatches under the multiquery objective.

Run at least 20 optimizer updates over the expanded panel, with the failed case appearing in the first complete pass and at least twice overall. Require every query forward/backward, finite losses and gradients, one clip and optimizer step per prefix, no MPS OOM, no sustained active swapping, and successful cleanup telemetry. Record the actual visit sequence and assert that the bound case completed all eight queries. A probe that only covers the old 1,309-token relation case is insufficient.

The probe is execution evidence only. It cannot promote a checkpoint, modify development thresholds, or rescue the 499-step failed run. After it passes, the full 6,144-step experiment should restart from the original warm start with a new output directory and retain the existing development-selection and promotion gates unchanged.

## Source-only and qualification invariants

This repair is internal tensor reuse inside the learned adapter. It does not add native target-prefix forwarding, target cache fallback, prefix replay, new training labels, or inference inputs. Existing suffix-only trace assertions, source-zero controls, development screen, fresh held-out protocol, and model-quality certification remain unchanged and must be rerun through their normal gates.

## Final patch review

Reviewed final implementation SHA256 `35accbea3d1d27eba1dd5c710c60a5de76845d5a06688e2846e4c0ebec674070` and adapter-test SHA256 `4f47d20643804eb6b29ff4c5aec6d1e988355662c392382eae57b1a890d8854c`. No CPU correctness blocker was found.

The patch uses `add_` for bias, the original residual `bmm` followed by `output.add_`, and `mul_`/`add_` for denormalization. This preserves the original matrix-multiplication operators and algebra while removing no gradient edge. The public API, parameter and buffer names, shapes, state dict, and checkpoint format are unchanged. The committed equivalence test covers zero and nonzero residual branches, identity and nonuniform normalization, nonzero bias/means, a nonuniform upstream gradient, source gradients, and every parameter gradient. Existing tests exercise PositionAwareAdapter gradients and checkpoint round trips.

Fresh independent verification passed 43 adapter, mixer, and campaign tests, Ruff, and Pyright. An additional float64 `torch.autograd.gradcheck` of the patched decoder with all parameters nontrivial also passed. These CPU results establish mathematical/autograd equivalence; they do not establish MPS kernel memory behavior. The bound 1,321-token MPS stress probe remains the required execution gate before restarting full training.
