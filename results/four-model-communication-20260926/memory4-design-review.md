# Memory4 layerwise receiver-cache design review

## Verdict

Proceed with a receiver-training-only path that decodes each target layer independently and inserts the resulting key/value pair directly into `DynamicCache`. This is the smallest exact-gradient change that targets the repeated receiver-backward request whose byte count equals one float32 `[32, tokens, 6144]` tensor. It preserves the adapter formula, target RoPE, CE/KL and MSE objectives, eight-query accumulation, global clipping, optimizer update, suffix-only receiver use, and all evaluation and transport paths.

This is a falsifiable allocation repair, not a claim that the MPS internal operator is known or that the repair must eliminate all memory pressure. The memory3 diagnosis localizes the failure to query index 6 after the split MSE backward completed, but the Python traceback does not identify the internal autograd node. The unchanged bound probe remains necessary.

## Why the change is targeted

The current receiver branch creates `predicted = map_content(...)` and therefore one monolithic `[target_layers, target_tokens, target_width]` adapter output before `content_to_cache` iterates over it. `DirectedAdapter.decode` performs batched matrix products across all target layers and returns this full tensor. At the failed geometry, that float32 output is exactly 972 MiB. Backward through the frozen receiver can consequently request an equally shaped output gradient or temporary.

The target cache is intrinsically layer-indexed. `content_to_cache` already converts one layer at a time, and `DynamicCache` stores each layer separately. Decoding a tuple of 32 independent `[tokens, 6144]` tensors lets receiver backward deliver and consume decoder-output gradients by layer rather than through one contiguous full-width autograd edge. A shared `[layers, tokens, rank]` latent and its gradient remain; at rank 256 they are about 24 times narrower than target content. Decoder and other parameter gradient buffers also remain and continue to accumulate across queries.

The layer outputs still total roughly the same number of elements, and the receiver must retain the complete cache during its forward. The expected saving is therefore the removal of a single contiguous full-content output/gradient boundary, not elimination of all cache storage. This distinction should be reflected in operational claims and probe interpretation.

## Required implementation shape

1. Add a per-layer decoder that accepts the already encoded/aligned latent and executes the existing operations independently for each target layer: decoder product, bias addition, nonlinear residual product, `y_scale` multiplication, and `y_mean` addition. Preserve the operation order and in-place arithmetic where valid.
2. Add a mapping helper that follows the existing v1 or position-aware alignment path through the shared latent, then returns a fixed-length tuple or list of `[target_tokens, target_width]` tensors. It must not call the existing full `decode` method.
3. Add cache conversion that validates the sequence length, per-layer shape, dtype, device, token count, and target geometry; computes target RoPE once; and updates a fresh `DynamicCache` directly from each layer. It must not stack or concatenate layers. Per-layer K/V concatenation for rotary and pass-through head dimensions is expected and does not recreate `[L,T,W]`.
4. Use this path only for the train-time receiver CE/KL branch. Keep the monolithic `map_content` path for normalized prefix MSE, evaluation, transport, and checkpoint compatibility. No adapter parameter names, shapes, or checkpoint schema need change.
5. Delete all layer-output, cache, receiver-output, and loss aliases after each query backward. Keep the existing one `zero_grad`, one finite global clip, and one optimizer step per prefix.

For numerical fidelity, a one-layer slice should use the same batched primitives with a singleton layer dimension when practical. A different but mathematically equivalent matrix-multiplication kernel may cause low-order floating-point differences and must be judged with tight tolerances rather than byte equality.

## Allocation traps that would defeat the repair

- `tuple(adapter.decode(latent))`, `adapter.decode(latent).unbind(0)`, or slicing the result of the current `forward`: all first allocate the full `[L,T,W]` tensor.
- `torch.stack(decoded_layers)` or concatenating layer tensors before cache construction: this recreates the same full output and autograd edge.
- Refactoring sequence input back through existing `content_to_cache` by stacking it internally: this only moves the allocation.
- Retaining both a layer tuple and a reconstructed monolithic tensor for logging, validation, or loss computation.
- Creating one preallocated `[L,T,W]` destination and writing layer results into its views. The storage and incoming gradient are still monolithic.
- Returning views whose `_base` or underlying storage is a full `[L,T,W]` decode result. Tests should detect this, rather than checking only the public tuple shape.

`DynamicCache` itself does not stack layers. In the installed Transformers implementation, each `DynamicLayer` stores its own keys and values and appends suffix states along the sequence dimension. That per-layer concatenation is required receiver behavior and does not recreate a cross-layer content tensor.

## Objective and autograd correctness

Let each target-layer content be `D_l(z_l, theta_l)`. The old receiver objective differentiates `Q(D_0, ..., D_31)`. Supplying independently computed `D_l` tensors to the corresponding cache layers evaluates the same scalar function. Reverse-mode accumulation still produces the sum of every layer's contribution to shared upstream alignment/encoder parameters and each parameter slice. PyTorch may accumulate those contributions in a different order, so the result is mathematically equivalent but not promised bitwise identical.

The separately completed normalized MSE backward remains monolithic and unchanged. Its parameter gradients must remain accumulated while all receiver queries run. Receiver CE and KL must remain divided by query count; MSE remains applied exactly once and is not divided by query count. There must be no clipping, optimizer step, scheduler action, parameter mutation, or extra `zero_grad` between these backwards.

The target model remains frozen. Gradient flow through the cache must stay enabled; wrapping conversion or receiver forward in `no_grad`, detaching a layer, copying through `torch.tensor`, or serializing the cache would silently invalidate training.

## Required tests

1. **Decoder forward equivalence:** with nonzero decoder, bias, residual, means, scales, and position-aware FiLM parameters, compare every independent layer output with the corresponding slice of current `map_content` for varied layer/token dimensions.
2. **Cache equivalence:** convert monolithic and layerwise outputs through a real tiny target model. Compare every cache K/V tensor, target receiver logits, CE, and KL with tight tolerances. Cover rotary dimensions and the existing architecture-specific pass-through behavior where applicable.
3. **All-gradient equivalence:** through a real tiny frozen receiver, compare every adapter parameter gradient for monolithic versus layerwise receiver paths. Include encoder, decoder, bias, residual matrices, all FiLM parameters, and normalization-sensitive inputs. Do not test only decoder gradients.
4. **Training-step equivalence:** reproduce the actual schedule: separately backward one normalized MSE, then run multiple sequential receiver query backwards with equal-query scaling, one global clip, and one AdamW step. Compare all accumulated gradients, clip norm, and post-step parameters. Eight queries is the production shape; at least one test should use that count.
5. **No-monolith structural regression:** prove the layerwise mapping does not invoke `DirectedAdapter.decode` or `map_content`, and that returned layers do not share storage with a hidden `[L,T,W]` base. Prove layerwise cache conversion does not call `torch.stack` or otherwise emit a tensor with shape `[L,T,W]`. Shape-only API assertions are insufficient.
6. **Failure handling:** reject the wrong number of layers, mixed token lengths, wrong widths, non-floating tensors, mixed devices/dtypes, empty layers, and nonfinite geometry where the existing path rejects it.
7. **Protocol regression:** retain the campaign's suffix-only forward assertions: cache present, exact prefix cache length, only suffix input forwarded, and no native target prefix generation. Evaluation and transport should continue to use the unchanged monolithic API and produce the same traces.
8. **Phase evidence:** emit `receiver_map_complete`, `receiver_forward_complete`, and `receiver_backward_complete` with step, case, query index/count and MPS allocated/driver counters. A later failure must be localizable without inferring completion from the next query marker.

The strongest structural allocation test can use a CPU dispatch/profiling hook around only the layerwise mapping and cache-conversion boundary and fail if any operation returns `[L,T,W]`. A simpler acceptable combination is monkeypatching the monolithic decoder to raise, prohibiting `torch.stack` during conversion, and checking each output's backing storage size.

## Probe and stop condition

Restart the unchanged 0.75-memory-fraction, 212-update/1,472-query probe from the original V2 warm start. Require all query objectives and optimizer steps to complete with finite values, validate the new phase journal exactly, and perform the existing separate sustained-operational-pressure assessment. Preserve all memory1, memory2, and memory3 failures as immutable evidence. Probe success is execution evidence only; it does not certify quality or change the original scientific promotion gates.

If layerwise decoding still produces a full-content-shaped receiver-backward request, the next exact-gradient fallback is a two-stage VJP: treat independent per-layer cache tensors as receiver inputs, obtain their gradients, then recompute adapter layers and apply those gradients layer by layer before the one global clip/step. That is materially more complex and should remain evidence-triggered.

## Evidence reviewed

- `memory4-oom-diagnosis.json` SHA256 `8f1cd680eeda53b2ed4f3fa422d7b0dac84209f01a10c5e496569c231c1d2437`
- `memory4-oom-diagnosis.md` SHA256 `f7ebf07fb555dda4c199eb88a67d020a032de3a305bc2a6351177c034234f26e`
- Frozen failing campaign source recorded by the diagnosis: SHA256 `c9dfb8e74fd0d99c6e340918e82acf3003cc4e42c9160aeee74a6a7be64a496f`
- Frozen adapter source recorded by the diagnosis: SHA256 `35accbea3d1d27eba1dd5c710c60a5de76845d5a06688e2846e4c0ebec674070`
- Frozen architecture source recorded by the diagnosis: SHA256 `71782e6b0d8f5203818760dfe4a3ec438c4ec3f3fe8ee1eeb4ccb7a6d30db209`

No correctness blocker exists in the proposed design. Final readiness depends on reviewing the concrete implementation against this contract, passing the CPU equivalence and structural-allocation tests, and completing the bound MPS probe.
