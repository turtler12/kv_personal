# Planned runtime for the counterfactual diagnostic

This is a design for later implementation, not execution evidence or launch readiness. The active alignment benchmark owns the GPU. Do not load another model onto MPS while that process is running. The diagnostic is development research on the failed step-04608 checkpoint; it cannot qualify or promote a route.

## Purpose and scope

Use the fixed 32-case selection to measure how changing source facts changes Phi's preference between the original and counterfactual gold answers. Keep the selected checkpoint, questions, cases, and scoring thresholds fixed before any diagnostic forward pass. The intervention changes multiple facts in the source document jointly; it does not isolate the queried record's causal contribution. Subtracting the measured source-zero contrast controls that geometry-only contrast, not every possible confound. A weak output effect does not prove information erasure, and a preference between two nominated answers does not establish preference over the entire vocabulary.

Use the existing Qwen-to-Phi adapter, semantic alignment, and cache conversion functions. Do not introduce a new mapping, retrain, use native Phi prefix replay in a mapped arm, or use this diagnostic to claim transport correctness. Native prefix processing is permitted only in separately labeled native references.

## Preparation without model execution

The tokenization manifest uses only the frozen local tokenizers and configuration files. It binds the selected cases, model identities, tokenizer/configuration bytes, renderer code, exact prompt token IDs, semantic geometry, and teacher answer token IDs. Verify the token boundary by tokenizing each complete prompt plus each gold answer, not by tokenizing the answer alone. Verify that the question suffix and gold content IDs are common across the original/counterfactual and relevant control prompts. Fail on a mismatch; do not substitute or filter cases.

Bind the final scorer, protocol, tokenization manifest, adapter checkpoint, runtime source, and imported core sources in a launch manifest after review. The initial pre-review protocol is preserved and must not be treated as runtime-ready.

## Stage A: source captures

Run a source-only process with Qwen loaded and Phi absent. For each original and counterfactual document, render the frozen source prefix, prefill Qwen once, and capture inverse-RoPE content with the existing `cache_to_content` path. Record all source forward inputs and the exact frozen prefix hash. Do not forward the question or gold answers during source capture.

Persist CPU content tensors and a manifest with shape, dtype, model identity, prefix IDs hash, semantic geometry, token positions, and file/content hashes. Source content has 36 layers and width 2,048; it is not indexed as though it had Phi's 32 layers. Zero-source artifacts are created by zeroing the source content before the translator while preserving that variant's complete geometry. Record finite tensor checks and zero nonzero-count/max-absolute-value/norm evidence from actual tensors.

Compute original/counterfactual source perturbation norms in FP32, with all 36 ordered layers represented. Compute each aggregate Frobenius component from the sum of squared layer components. Preserve original and counterfactual semantic geometry separately: their character offsets can differ even when token count, shape, dtype, and token positions agree.

Complete and exit this process before Stage B loads Phi. Persist an exit record and verify the source process is gone. This avoids simultaneous Qwen and Phi model residency and leaves a reusable, inspectable source capture boundary.

## Stage B: mapping and recipient scoring

Load Phi and the frozen selected adapter only. Recheck source artifact hashes before using them. Map both original/counterfactual source content and their source-zero counterparts through the unchanged adapter and each variant's frozen semantic alignment. The Phi content width is 6,144 over 32 layers. Map results are immutable CPU artifacts; target-zero is produced from the target content and remains a separate control from zero-source.

Capture each native Phi prefix once for the split-native reference in separately labeled native-prefill traces. Preserve the actual native K/V tensors for that reference. Do not unnecessarily inverse-rotate and re-rotate native K/V: that would introduce a numerical transformation into the native-cache baseline. Require split-native/full-native parity for both variants and both nominated golds: maximum absolute per-token selected-log-probability difference at most 0.01 nat, and absolute difference in D at most 0.02 nat/token. Require identical generated content IDs and the same stop-token validity. Save per-token deltas. A parity failure excludes that case from the diagnostic ratio and counts against the fixed eligibility minimums; a systematic artifact or trace mismatch invalidates the run. Neither native reference is evidence that a mapped arm works.

Every physical row runs three independent calls: teacher-original, teacher-counterfactual, and greedy generation. Each call obtains a fresh execution cache from its immutable cache artifact. IDs label calls and fresh cache instances; Python memory-address reuse is not evidence of cache reuse. Test the cache factory's copying behavior with actual tensors, including a mutation of one returned cache that cannot affect the stored artifact or another returned cache.

For mapped, source-zero, target-zero, and split-native calls, the target's first forwarded tokens are the common question suffix. The full-native reference forwards prefix plus suffix; no-context forwards the manifest's `empty_ids`. Teacher forcing appends the nominated answer content as required for causal next-token scoring and scores the complete answer plus one primary EOS. Inspect token alignment and number of scored logits explicitly. Gold IDs are evaluator inputs and must not enter source caches or production cache messages.

Teacher scores use FP32 `log_softmax`, retain per-token selected log probabilities, and derive their finite sum and mean over all content-plus-EOS tokens. Means can differ from sums when the two answers tokenize to different lengths; this is intentional and predeclared.

Greedy decoding preserves the frozen generation configuration's stopping behavior. Phi's halting IDs are 32007, 32001, and 32000; the diagnostic accepts 32007 and 32001 as valid answer terminators and records a padding stop at 32000 as invalid EOS. Teacher forcing always appends the primary EOS 32007. Retain generated content IDs and the actual stop token separately, and derive exactness from token IDs rather than a supplied answer string.

For each teacher/generation call, save observed forward hooks, input hashes, initial cache length, and immutable artifact/prefix hashes before and after execution, all bound to its physical instance and artifact IDs. Every mapped/source-zero/target-zero target forward must have a cache, zero prefix tokens forwarded, and false native-prefix flags. Each split-native call binds its native-prefill artifact trace separately from its cache-based recipient trace; the latter forwards zero native-prefix tokens. Full-native must prove that its first call forwards the frozen prefix plus suffix and any teacher inputs. No-context must prove an absent initial cache and exactly the frozen empty prompt plus any teacher inputs. Native capture traces remain separate. Appended suffix tokens in an execution `DynamicCache` are expected; the stored artifact and its original prefix must remain unchanged.

Compute original/counterfactual perturbation norms for mapped and source-zero-mapped content separately, with all 32 recipient layers represented. Use independent layer domains rather than zipping source and target layers. Preserve per-layer components so the CPU scorer can reconstruct aggregate components and relative norms.

## Storage and memory bounds

Keep source and mapped content artifacts in FP32, matching the existing content-conversion path, and actual native K/V in FP16. Derive exact source storage from the frozen 64 source-prefix lengths before launch. Process one case at a time and one recipient arm/call at a time. Resident cache/artifact copies have a 2 GiB budget, separate from model weights; check their actual tensor sizes. Do not retain all mapped/native caches in RAM.

Use a case-local temporary spool of at most 4 GiB for mapped and native tensors. Compute original/counterfactual norm components by reading corresponding layers in bounded blocks, not by loading both full case inventories at once. Persist the source captures, scalar/per-token evidence, trace records, tensor hashes, and reconstruction provenance. Delete only explicitly temporary spool files after their evidence is durable and validated; preserve the current failed case's spool. Do not persist duplicate zero tensors: bind their deterministic zero derivation and verify the constructed tensors directly. Mapped outputs from zero-source are generally nonzero and still need their own evidence.

Reserve at least 30 GiB of free disk before launch, including the computed source-capture requirement, one 4 GiB spool, durable result records, and headroom. Refuse the run if the computed requirement exceeds that reservation. Recheck free disk before Stage B and at case boundaries; stop with preserved partial evidence before exhausting the reservation. A future implementation may choose a smaller measured working set but must not silently increase these ceilings after an allocation or disk failure.

## Execution and verification boundary

Before a real run, implement and test the runtime, inspect it independently, and freeze all bindings. The supervisor must acquire a nonblocking exclusive lock on the existing persistent `results/cache-alignment-optimization-20260928/.mps-benchmark.lock`, then check known/other project GPU processes. Never unlink or replace the lock file. Hold the same lock across the entire two-stage run, passing the open lock descriptor to each model subprocess so a supervisor failure cannot release exclusivity while a child remains alive. Record lock path, descriptor handoff, acquisition, PID identities, and process exits. This diagnostic and the current alignment benchmark must not run concurrently.

Keep the existing 0.75 MPS memory cap and bounded cleanup after physical calls and case boundaries; do not raise it to bypass an out-of-memory failure. Record process-bound power assertion, logs, exit status, and memory observations, with sampled values distinguished from peaks and system paging distinguished from exclusive process attribution.

Use a new output directory and preserve any partial or failed attempt. Require all 384 physical rows, the 32 wrong-source aliases to the corresponding existing counterfactual mapped rows, exact case inventory, and verified runtime provenance. No wrong-source rerun is needed. Score only the complete frozen diagnostic. Report all exclusions and category results, and retain `quality_certified=false` and `promotion_allowed=false` regardless of its descriptive classification.

CPU metadata validation cannot prove actual tensor zeroing, cache reconstruction, or absence of mutation. Those claims remain outstanding until the runtime implements them and real tensor tests and execution traces are reviewed. A small execution probe, if needed, requires its own frozen scope and provides no quality certification.
