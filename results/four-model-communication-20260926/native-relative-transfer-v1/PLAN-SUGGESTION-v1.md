# Native-relative transfer diagnostic: compact implementation suggestion

## Scope

Run a fresh, inference-only mechanism diagnostic for the existing Qwen-to-Phi bridge. Use 32 previously unexposed WikiText articles, one contiguous prefix and exactly 64 scored continuation tokens per article. Preserve all rows and controls. This study performs no training, checkpoint selection, route qualification, or quality certification.

The frozen trained endpoint is:

- local: `results/four-model-communication-20260926/mps-qwen-phi-train-multiquery-v1-memory4/step-04608.pt`
- existing GH200 path: `/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/inputs/mps-qwen-phi-train-multiquery-v1-memory4/step-04608.pt`
- bytes: `392225205`
- SHA-256: `222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137`
- schema/step: `mesh-directed-adapter/v2`, step `4608`
- geometry: Qwen source `36 x token x 2048`; Phi target `32 x token x 6144`; rank `256`; residual rank `64`
- identities: `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` to `microsoft/Phi-3.5-mini-instruct@2fe192450127e6a83f7441aef6e3ca586c338b77`

The frozen initialization control is the matching step-zero checkpoint from the same run:

- local: `results/four-model-communication-20260926/mps-qwen-phi-train-multiquery-v1-memory4/initial.pt`
- bytes: `392224569`
- SHA-256: `287050a1b0c2ea7917fc65769d9ac3f0506318fcb7c4a8d2b2e4560f7bff9370`
- schema/step: `mesh-directed-adapter/v2`, step `0`

Stage that exact initialization file as a new bound input; do not synthesize a random adapter at evaluation time.

## Fresh data

Regenerate 32 cases from the pinned public corpus `Salesforce/wikitext`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, configuration `wikitext-103-raw-v1`. Use the test article partition from `mesh_data.load_wikitext_cases`, a new frozen seed, `prefix_chars=1024`, and `continuation_chars=512`. Reject every article hash present in any prior natural train/dev manifest. Do not filter by tokenizer length, loss, teacher behavior, or model outcome after the cohort is frozen.

The exact pinned parquet inputs are currently absent locally. Before generation, re-stage and hash-check both files named in `.omx/context/four-model-corpus-20260926.json`. Existing derived natural JSON files are exposed and cannot be called fresh.

For every case and every participating tokenizer, run the existing `render_natural(..., scored_tokens=64)` before inference and bind the prefix IDs, one decoder-seed ID, 64 target IDs, text hashes, geometry hashes, and exact case order. Fail the preparation if any model exceeds the frozen context ceiling; do not replace individual cases after model execution.

Create the wrong-source control with one deterministic derangement of the 32 frozen cases. Freeze the permutation before inference. Each receiver keeps its own decoder seed and 64 target IDs while the mapped source cache comes from the paired different article. Prefer pairs with the same Qwen source-prefix token count; otherwise the protocol must bind both geometries and may not describe the control as exact-geometry matched.

## Minimal execution path

Reuse the frozen files rather than adding another runtime framework:

- `execution-mesh_rendering.py`, SHA-256 `267cdde5f3754e62c9f2f409ea8293b53c838ae9d8011cf1e89cf5d7a3e5fded`: `render_natural` and alignment geometry.
- `execution-mesh_campaign.py`, SHA-256 `2d2045d303bb3827c9dfb41404c78c447737712511381fd02ee6fc502073d5af`: `ModelRuntime.capture`, `continuation_logits`, `continuation_nll`, `load_adapter`, `content_to_cache`, and `map_content`.
- `execution-mesh_adapter.py`, SHA-256 `9ecff4481e3e849f7f1992339661f79386681f6d22b87dddf78e727b96182840`: the exact `PositionAwareAdapter` implementation.
- `counterfactual-logit-diagnostic/cuda-fp32-v1/cuda_device.py`, SHA-256 `b339f85ce0caaeb152a91433077b87f6df4da0af98e2dc9b9af64184c0751c48`: separate source/recipient loaders, Qwen FP16 execution, Phi FP16-checkpoint-to-FP32/eager execution, memory/process gates, physical parameter manifests, cleanup, and the checked step-4608 adapter loader.
- `pair_evaluate.py`, SHA-256 `222cbc2cda9f534f550a0090b8b5962b5d401d526a52f997b0bc7dc10ce22a34`: the established source-only map, pre-adapter zero, target-cache construction, suffix-only hook, frozen-adapter proof, and per-case cleanup pattern.

On GH200, process each case sequentially:

1. Load Qwen with the bound CUDA source runtime, render the source article, capture only its prefix cache, persist or retain the verified CPU source content, then unload Qwen.
2. Load Phi with the bound CUDA recipient runtime and load both bound adapters as finite FP32 CUDA modules. Record recipient and adapter manifests before evaluation.
3. Obtain the native Phi teacher logits from the complete Phi prefix plus the same 64 continuation inputs.
4. Map the correct Qwen source content through step 4608 and score the same Phi continuation inputs with only the mapped cache.
5. Repeat with the frozen wrong-source content, a physically zero source tensor before the adapter, and the step-zero adapter.
6. Recheck all recipient and adapter manifests, release every cache/logit tensor, synchronize, empty the CUDA cache, and enforce the existing allocated/reserved/own-process ceilings after every case and at exit.

The source-zero record must prove `content_abs_max == 0` before `map_content`. Every mapped control must prove cache present, target prefix tokens forwarded `0`, no native prefix use, the same decoder seed and 64 target IDs, and the bound source case/hash. Keep the trained and step-zero adapters frozen.

## Measurements

Use native Phi as the only distribution teacher for Qwen-to-Phi. Compute, per case and arm:

- token-normalized continuation NLL over the same 64 Phi target IDs;
- exact `KL(P_native_phi || P_arm)` over the Phi vocabulary, averaged over the 64 positions;
- paired NLL and KL differences for trained-correct versus wrong-source, source-zero, and step-zero-correct;
- finite-logit, target-ID, source-only-forward, physical-zero, and frozen-parameter evidence.

Compute the KL from full-vocabulary FP32 logits with `log_softmax`/`softmax` in bounded case-sized chunks. Stream sufficient statistics and hashes; retaining every full-logit tensor for every arm is unnecessary.

Native Granite and OLMo results on H100 are descriptive 64-token NLL references only. Their vocabularies differ from Phi, so they must not enter the Phi teacher KL or serve as controls for the Qwen-to-Phi adapter. A duplicate native Phi reference may run on H100, but the primary teacher should run in the GH200 Phi runtime used for the mapped arms. If cross-host Phi logits are compared, require exact tokenizer/target IDs and recipient coefficient manifests plus a predeclared numerical tolerance.

## Interpretation and stop conditions

This endpoint was trained on structured factual prompts, while the proposed data are raw natural continuations. The run is therefore a domain-shift mechanism diagnostic. A negative result cannot distinguish a generally unusable bridge from an adapter specialized to its training prompt family.

Do not use the failed native-roster absolute-accuracy gates, promote an endpoint, retrain, tune thresholds, or remove cases. Stop and preserve the run if the teacher, correct-source, and wrong-source distributions are indistinguishable; if any source-only/zero/frozen/runtime proof fails; if the fresh corpus pin cannot be verified; or if resource/lifecycle evidence fails. Report every case and each control separately, with `quality_certified=false` and `promotion_allowed=false`.

