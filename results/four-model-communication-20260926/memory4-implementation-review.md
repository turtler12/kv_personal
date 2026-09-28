# Memory4 implementation review

## Verdict

No correctness blocker was found. The implementation matches the bounded memory4 design for the active `PositionAwareAdapter` v2 training path: it decodes independent target layers, constructs `DynamicCache` without cross-layer stacking, preserves the split MSE plus CE/KL objective and single optimizer update, and leaves inference, transport, checkpoint state, and the deliberately out-of-scope `CausalMixerAdapter` bulk path unchanged.

The patch is ready for the frozen memory4 execution probe after its launcher, verifier, and provenance bindings are complete. This verdict certifies source-level mathematical and protocol equivalence only. The probe must still show that the allocation change resolves the observed MPS failure and has acceptable sustained operational pressure.

Reviewed source hashes:

- `mesh_adapter.py`: `9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840`
- `mesh_architectures.py`: `21422064c47aa9c8616365ada997199973da93a4d8c915b353bcb75359ce7ed6`
- `mesh_campaign.py`: `2d2045d303bb3827c9dfb41404c78c447737712511381fd02ee6fc502073d5af`

## Allocation-path review

`DirectedAdapter.decode_layers` iterates over the shared `[layers,tokens,rank]` latent and performs decoder, bias, residual, scale, and mean operations independently for each layer. It does not call the bulk `decode`, allocate a `[layers,tokens,target_width]` destination, stack layer results, or return views of a hidden bulk decoded tensor. The only `unbind` is on the much narrower latent tensor, which is expected.

`map_content_layers` preserves both supported mappings. For the active position-aware checkpoint, it calls the existing encoder and sparse geometry-conditioned `align_latent`, then the independent decoder. The linear adapter path retains its prior dense token alignment before encoding. Exact-type guards deliberately reject unsupported subclasses instead of silently applying a wrong mapping.

`content_layers_to_cache` materializes only a Python tuple of tensor references. It validates layer count, uniform `[tokens,width]` shape, device, dtype, floating type, and target geometry, computes target rotary angles once, and updates a fresh `DynamicCache` one layer at a time. Its concatenations are confined to one layer's key rotary/pass-through dimensions. It never stacks layers. The legacy `content_to_cache` now delegates through `content.unbind(0)`, preserving the bulk public API and gradients without copying or changing its caller contract.

The layer outputs still contain the same total number of decoded elements, and the target cache remains complete. The concrete improvement is removal of the single contiguous full-width decoded output and its corresponding full-width autograd boundary. Shared latent and parameter-gradient buffers remain. Therefore the implementation directly targets the 972 MiB shape signature without claiming a reduction equal to all layer data.

One optional later optimization is to delete the Python `predicted` tuple immediately after cache construction if probe evidence shows residual pressure. The current alias retains the separate outputs until backward, but it does not recreate a monolithic allocation and is not a correctness or probe blocker.

## Objective and gradient review

The campaign continues to run `backward_prefix_mse` once on query zero through the unchanged bulk mapping. It materializes the detached MSE scalar and releases native-target aliases before rebuilding the receiver graph. For `PositionAwareAdapter`, every receiver query now uses `map_content_layers` and `content_layers_to_cache`; the frozen receiver still receives only the suffix and translated prefix cache.

`scaled_query_loss` remains unchanged: CE and KL are averaged equally over the configured query count, and MSE is included once without query-count division. Each receiver query calls backward independently, accumulating with the previously completed MSE gradients. The outer step retains one `zero_grad`, one finite global clip, and one AdamW step. No detach, `no_grad`, serialization, intermediate clip, or parameter mutation interrupts cache-to-adapter gradients.

The real tiny-receiver test compares the layerwise/split schedule against the original bulk joint graph for one and three queries. It exercises nonzero encoder, decoder, bias, residual, normalization, and all position-aware FiLM parameters, then compares every adapter parameter gradient, global clip norm, and post-AdamW parameters with tight tolerances. Three sequential queries are sufficient to exercise accumulation and ordering; adding the production count of eight would improve exact schedule coverage but is not required to establish the algebraic invariant.

## Source-only and cache protocol review

The source input remains the frozen source capture plus alignment plan. The receiver path constructs target-shaped K/V from translated layers and forwards only the question/answer-prefix suffix. Existing assertions still require cache presence, exact rendered prefix cache length, exact suffix input length, zero prefix tokens forwarded, and no native target prefix use or generation. The layerwise change does not load target prefix content or add a hidden fallback.

Target RoPE and model dtype conversion are identical to the prior cache conversion. `DynamicCache` retains independent per-layer K/V tensors and appends receiver suffix states along the sequence axis. Existing architecture round-trip tests continue through the delegated bulk wrapper, and the new direct layer test runs a real tiny frozen Llama receiver and proves finite gradients reach every independent content layer while receiver model parameters remain frozen.

Evaluation, transport, source-only acceptance traces, and inference APIs continue using the bulk `map_content`/`content_to_cache` surface. No checkpoint parameters or buffers were added, removed, or renamed; `decode_layers` is parameter-free. Existing state dictionaries and warm-start checkpoints therefore remain compatible.

`CausalMixerAdapter` intentionally remains on the bulk receiver path. The campaign dispatch is explicit. This does not weaken the memory4 repair for the failed experiment because its frozen adapter is `PositionAwareAdapter` v2; it does mean memory4 evidence must not be generalized to mixer checkpoints.

## Tests and observations

The targeted structural test monkeypatches `torch.stack` to fail during layerwise mapping and compares every layer with the bulk result. Direct code inspection additionally confirms there is no hidden bulk `decode`, preallocated full-width destination, cross-layer concatenation, or full-width backing storage. The cache test independently rejects stacking and sends the resulting cache through a real tiny receiver before backward.

The combined objective test covers the most important invariant: split MSE gradients plus sequential layerwise receiver CE/KL gradients equal the old joint bulk graph across every adapter parameter, clipping, and optimizer update. The full reported `real_kv_transfer` run of 1,234 passed and one skipped, plus clean Ruff and configured Pyright, supplies broad regression coverage. Fresh independent targeted execution during this review produced 66 passed tests in 3.08 seconds, and targeted Ruff passed.

Two nonblocking coverage observations remain:

1. The structural tests prohibit `torch.stack`, while backing-storage size is established by direct source inspection rather than a storage-size assertion. The implementation is clear enough that this does not create uncertainty about the current allocation path.
2. The campaign emits `receiver_backward_complete` with MPS allocated/driver counters, but not separate map-complete and forward-complete markers proposed in the design review. Existing `query_start`, Python traceback location, prefix-MSE marker, and backward-complete marker still distinguish whether a query finished. Extra phase markers would improve future allocator diagnosis but are not needed for objective correctness or the bound probe's completion criterion.

## Probe requirements

The next execution must restart from the original frozen V2 warm start in a new directory under the unchanged 0.75 MPS memory fraction and schedule. It must complete all 212 updates and 1,472 query objectives, verify one receiver-backward completion for every query, preserve finite losses and gradients through each optimizer step, and pass the separate operational-pressure review. Memory1, memory2, and memory3 failure artifacts remain immutable and cannot supply a restart checkpoint or quality evidence.

Probe success is execution evidence only. Scientific selection, heldout evaluation, source-zero controls, and promotion thresholds remain unchanged.
