# Bridge Retarget Implementation Map

This is a read-only implementation map for a separately planned bridge from the existing Qwen3 source to a newly eligible Granite, OLMo2, or Qwen3 recipient. It does not authorize data generation, model execution, training, or evaluation.

## Current source and recipient selection

- `results/four-model-communication-20260926/learned-source-layer-routing-v1/corpus.py:428-473` renders exactly the `qwen3` and `phi3` tokenizer views, and uses Phi3 to derive answer-token seams.
- `results/four-model-communication-20260926/learned-source-layer-routing-v1/corpus.py:683-716` fixes source content to Qwen3 `[36,T,2048]` with native FP16 execution and target content to Phi3 `[32,T,6144]` with native FP32 execution.
- `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing_capture.py:38-80` revalidates those exact geometries. Its capture loop at `:88-175` renders both sides but stores only Qwen3 source-prefix content.
- `results/four-model-communication-20260926/learned-source-layer-routing-v1/capture_driver.py:138-172` obtains the source through `device.build_runtime(..., "source")`, directly selects the `phi3` target tokenizer, and records that no recipient was loaded.
- `results/four-model-communication-20260926/counterfactual-logit-diagnostic/cuda-fp32-v1/cuda_device.py:242-261` requires the Qwen3 and Phi3 identities. Its runtime geometry gate at `:483-497` fixes Qwen3 `(36 layers, 8 KV heads, head_dim 128)` and Phi3 `(32 layers, 32 KV heads, head_dim 96)`. `:500-568` maps the source stage to Qwen3 FP16 and the recipient stage to Phi3 FP16-basis/FP32 execution.
- `results/four-model-communication-20260926/paired-source-coverage-v1/pair_training_stage.py:184-186` requires the exact Phi3 recipient identity on `cuda:0`.
- `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing_recipient.py:14-16` pins the Qwen3/Phi3 identities and current Qwen3-to-Phi3 parent checkpoint. Loading and endpoint serialization at `:78-139` and `:230-352` preserve those identities and dimensions.
- `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing_stage.py:104-133` fixes prepared geometry to `[36,2048] -> [32,6144]`.
- `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing_driver.py:20-55` and `:248-315` pin the parent checkpoint, prepared data, runtime implementation, and protocol closure.

## Reusable model-independent boundaries

- `results/four-model-communication-20260926/mps-qwen-phi-train-multiquery-v1-memory4/execution-mesh_architectures.py:18-62` already supports `granite`, `olmo2`, `qwen3`, and `phi3`, deriving layer, KV-head, head-dimension, and rotary geometry from the pinned model config.
- `results/four-model-communication-20260926/mps-qwen-phi-train-multiquery-v1-memory4/execution-mesh_architectures.py:151-235` already removes RoPE when packing source cache content and reapplies the recipient's RoPE when reconstructing a `DynamicCache`. Retargeting should reuse this behavior rather than introduce another rotation transform.
- `results/four-model-communication-20260926/mps-qwen-phi-train-multiquery-v1-memory4/execution-mesh_campaign.py:166-180` constructs a runtime from a manifest alias and is not intrinsically Phi-specific.
- `results/four-model-communication-20260926/mps-qwen-phi-train-multiquery-v1-memory4/execution-mesh_adapter.py:35-107` and `:166-239` parameterize `DirectedAdapter` and `PositionAwareAdapter` by source and target dimensions.
- `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing.py:29-100` and `:119-142` derive routing dimensions from the adapter. The router is not intrinsically Phi-specific.
- `results/four-model-communication-20260926/paired-source-coverage-v1/pair_training_stage.py:350-415` provides the reusable recipient bridge: teacher rendering, adapter-to-content mapping, generic `content_to_cache(content, runtime.model)`, and a cached suffix-only receiver call.
- `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing_stage.py:199-223` replaces only the mapping boundary while retaining the frozen suffix-forward interface.

## Proof obligations to retain

- Keep capture source-only: `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing_capture.py:118-139` binds source-prefill derivation and source geometry; the recipient must remain absent from capture execution.
- Preserve physical source-zero before the adapter: `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing_stage.py:306-327` constructs `zeros_like(matching.source)` and passes that tensor through `runtime.map_source`.
- Preserve source-only receiver execution: `results/four-model-communication-20260926/paired-source-coverage-v1/pair_training_stage.py:378-406` requires a past cache, exact cache length and input-ID hash, zero forwarded prefix tokens, and no native or generated recipient prefix.
- Preserve the independent journal: `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing_execution.py:170-209` records exact suffix IDs and cache length. `:296-327` validates ordered purposes, all physical source-zero calls, and graph connectivity of every cached training K/V tensor.

## Minimal retarget surface

1. Generate a new prepared artifact using Qwen3 source rendering and the selected recipient tokenizer, geometry, and answer seams. Do not alter the retired prepared artifact.
2. Reuse existing Qwen3 source captures only if the new prepared artifact proves identical source prefix IDs, semantic coordinates, content geometry, model identity, and artifact bindings. Otherwise create a fresh source-only capture set.
3. Add a reviewed recipient runtime boundary for the selected Granite, OLMo2, or Qwen3 manifest. It must pin model files, identity, execution dtype, attention implementation, geometry, and parameter domain.
4. Construct and train a new target-shaped `PositionAwareAdapter`. The existing step-116 Qwen3-to-Phi3 checkpoint cannot be reused because its target identity, layer count, target width, normalization buffers, and learned parameters are target-specific.
5. Version the recipient, prepared-data, stage, driver, endpoint, and protocol identity/geometry gates. Avoid compatibility fallbacks that silently accept the old Phi3 records.
6. Retain the pre-adapter physical-zero control and the exact cached suffix-forward proof without weakening their inventories.

## Memory and architecture assumptions

- Current source artifacts are CPU FP32 tensors shaped `[36,T,2048]`; `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing_recipient.py:142-213` verifies the corpus and opens at most one source pair at a time.
- The current recipient is fully resident on CUDA in FP32, with FP16-valued checkpoint coefficients, as enforced by `results/four-model-communication-20260926/counterfactual-logit-diagnostic/cuda-fp32-v1/cuda_device.py:539-568`.
- Recipient cache-content width is `2 * KV_heads * head_dim`. The adapter parameter and activation footprint scales with target layer count and target width; the router has `source_layers * target_layers` FP32 weights, currently `36 * 32 = 1152`.
- A Qwen3 recipient would have cache geometry `[36,T,2048]` under the current pinned Qwen3 config. Granite and OLMo2 dimensions must be taken from their independently pinned configs and runtime observations.
- Recipient parameter residency, logits, mapped content, live differentiable cache, and optimizer state dominate the uncertain CUDA peak. Existing Phi3 memory ceilings are not evidence for another recipient; each candidate needs a fresh admission calculation and execution-only memory probe.

This map identifies implementation boundaries only. Native eligibility does not establish bridge quality, training benefit, or safe reuse of the existing Qwen3-to-Phi3 adapter.
