# OLMo2 to Granite: fixed route generalization study

Draft only. No new GPU phase is authorized by this document until exact data, inputs, code, resource bounds, and independent prospective review are frozen. The task's existing user authorization covers code/config/evaluation deployment to the two named servers. This study uses H100 GPU1 on 192.222.52.111; no MPS, tensor transport, duplicate job, service termination, or replacement of the existing GPU lock.

## Question and endpoints

Does one fixed epoch of pure-KL training improve this exact OLMo2-to-Granite adapter on an untouched, globally excluded 64-article cohort? This is one fixed architecture and schedule, with no intermediate checkpoint selection, additional epochs, threshold changes, or adaptive study extension. Source family, tokenization, geometry, and compression differ from preceding Phi/Qwen experiments, so this study cannot isolate source-family causality or prove optimal layer correspondence.

Prerequisites are independently accepted OLMo source feasibility and a positive result under the already frozen 64-update TRAIN-fit gate. The bounded fit completed in 400.797 seconds; it is independently accepted by receipt e1327b930c8384630334c6af373e79be013fd3c4939305ba4500c43bb9b45f7f as FIT_IMPROVED (mean TRAIN KL5.6588232517 to0.8579288498,4/4 improvements). A positive fit is engineering/training evidence only. Its 64-update endpoint must never be used as this study's initialization.

Freeze the existing 2,048 TRAIN identities and order, the explicit 16 initializer identities and digest, and the exact current 64-candidate audit order. The 64 candidates are balanced 32 per prefix bucket and eight per Granite-prefix quartile. The authoritative exposure closure replays 779 metadata inputs and excludes 13,076 article identities, with zero candidate overlap. Do not reselect after observing the fit or any subsequent result. The local freezer must bind the independently accepted fit, original TRAIN source, candidate audit, exposure closure, exact tokenizer/render receipts, and final cases/exclusions/construction/readiness files before any new source capture.

## Fixed computation

Source: `allenai/OLMo-2-1124-7B-Instruct@470b1fba1ae01581f270116362ee4aa1b97f4c84`; artifact manifest `450cd11eddc2eaf4285a0b89c58f5588bd348bef68ea0c53aef4c8f69e023400`. Use FP16 checkpoint loading followed by FP32 CUDA execution, eager attention, frozen eval parameters, actual 32 layers / 32 KV heads / 128 head dimension. Pack post-key-normalization keys after removing only RoPE, and unchanged values; source width is 8,192.

Recipient: `ibm-granite/granite-3.3-8b-instruct@51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`; artifact manifest `696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a`. Use the accepted BF16-load to FP32-execution helper, preserving the known small Q/K coefficients. Require exact model/parameter/precision manifests and frozen recipient state.

Reuse only the accepted `initialized-start` and original `seeded-untrained` adapter checkpoints. Bind their physical hashes, complete parameter manifests, normalization state, initializer proof, exact 16 initialization IDs, and 40-entry normalized-depth mapping. Architecture is unchanged PositionAwareAdapter: 32 source layers, source width 8,192, 40 recipient layers, recipient width 2,048, latent rank 256, nonlinear residual width 64, 194,908,160 parameters. Preserve sparse alignment, positional features, physical source-zero and fixed wrong-source resampling semantics. The normalized-depth map is a baseline, not an optimality claim.

Train from the immutable initialized-start with a fresh AdamW (empty state/step zero), lr 1e-5, eps 1e-6, weight decay .01, betas .9/.999, foreach false, gradient norm clip 1. Exactly 2,048 pure-KL updates in the original TRAIN order; 64 scored continuation tokens per case. Recipient teacher forward may read the full TRAIN prefix; every mapped recipient forward is suffix-only over translated source cache. Keep source/recipient frozen, verify connected finite cache gradients, and retain the exact schedule and provenance traces. Seed 2026100222, deterministic algorithms, TF32 off, CUBLAS workspace `:4096:8`.

## Three immutable phases

1. **Source capture:** reference the 20 accepted fit source files in place. Capture only the other 2,028 TRAIN plus 64 new DEV prefixes, producing exactly 2,092 new source tensors. No Granite model, adapter, continuation outcome, or recipient DEV evaluation runs in this phase. Freeze a combined manifest over all 2,112 identities, with exact rendered input digests, cache geometry/domain, traces, and file bindings. Hash each new serialized file once when finalized; never copy or rehash the 20 accepted source tensors. Verify unchanged OLMo parameters, strict-zero CUDA cleanup, process exit, original lock release, and preserved service. Independent physical closure hashes only the 2,092 new files once, with at most four CPU streaming hash workers; historical files receive stat/crosslink checks only. Transfer metadata only.
2. **Training:** after capture acceptance, verify the complete immutable source manifest and initialized-start lineage. Run the exact 2,048-update schedule with online native Granite teacher supervision; do not store 2,048 redundant Granite prefix-cache or teacher-logit files. Publish one endpoint, verify frozen recipient and exact update lineage, discard optimizer state from memory, and require strict-zero cleanup. A later failure must not force source recapture.
3. **Evaluation:** only after the endpoint is frozen, create and freeze shared native-reference logits for all 64 DEV cases. Evaluate both the immutable initialized-start and endpoint on that same reference set. Preserve native full/cached parity, mapped correct source, physical pre-adapter all-zero source, fixed within-bucket wrong source using correct-geometry resampling, and the original seeded-untrained adapter. Freeze the wrong-source permutation before any capture. No DEV forward may influence training. Require source-only receiver traces, finite metrics, frozen state, physical evidence, and strict-zero cleanup.

Every phase receives its own immutable output directory, exact payload/config hashes, admission, launch/exit records, resource log, completion marker, and independent acceptance. Reuse accepted phases through their bindings instead of rerunning them. Invalid or failed phases remain preserved, without changing scientific gates. Any recovery must use an additive, separately reviewed execution plan.

## Gates fixed before DEV use

For each 32-case bucket separately, compare the endpoint to initialized-start:

- Mean relative KL improvement at least .10.
- At least 20/32 paired KL improvements.
- Mean NLL degradation at most .05, and at most eight cases with NLL degradation above .10.
- At least 20 cases beat all three causal controls on both KL and NLL.
- Native full/cached parity on all 32 cases, preserving the existing KL/NLL/argmax tolerances.

Retain the independent absolute references of mean native-to-mapped KL at most .02 and mean native-relative NLL delta at most .02. Relative success with absolute failure remains unqualified. Freeze exact harmful/NOT_SUPPORTED classification and comparison formulas from the accepted coverage comparator before any DEV capture; do not infer certification from training loss, relative gains, controls alone, representation R-squared, or transport correctness. Every quality, route qualification, promotion, and winner-selection flag stays false until complete protocol-v2 route certification separately passes. Multi-hop and round-trip paths remain unqualified.

## Capacity and time bounds

Preserve GPU1 UUID `GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e`, protected PID68068, original lock `/home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock` device64769/inode30718008. Require at least50GiB free at phase admission,44GiB allocator cap,43GiB own-GPU cap,64GiB host-RSS cap and64GiB available host memory, plus30GiB untouched disk reserve. Check actual resource bounds through each phase; never kill unrelated processes, clear global caches, replace the lock, or silently raise caps.

The prospective complete cohort has830832 source tokens and871190495232 raw bytes. Excluding the accepted20 reused cases leaves862976999424 raw new source bytes. Replay these arithmetic claims from the final frozen data. Reserve a 1TiB maximum of new study writes plus the separate30GiB untouched reserve, with upfront free-space admission and per-write caps. Existing source/adapter files are references, not copies. Native DEV logits are bounded by1GiB; one new adapter endpoint is approximately786MB, plus explicitly bounded metadata and logs. Forbid temporary tensor duplication. Preserve the earlier2.494TB all-prefixes-1024 bound as historical feasibility evidence; the final cohort's actual TRAIN maxima are639 OLMo and720 Granite tokens (fit maxima639 and708), not1024.

Source capture hard bound7200s, inner deadline7080s; includes model load, capture, serialization, finalization, model verification, and cleanup. Physical closure has a separately frozen CPU-only bound and does not hold GPU resources. Training and evaluation timeouts must be frozen from measured fit timings before their launch:64 updates took61.2763s; the two four-case evaluations took5.5726s and5.4045s. Source-only20-case prefill/copy timing was4.0579s, source load26.6571s, target load23.1209s, and initialization31.5076s. These are component measurements, not an end-to-end or four-model completion ETA. Include checkpoint IO, verification, and cleanup margins explicitly when freezing phase configs.

This draft does not launch a job or claim a qualified route.
