# Frozen endpoint native-relative continuation diagnostic

The previous native factual screen failed, so no bridge training is authorized from that screen. This separate prospective study tests the existing Qwen3→Phi3 cache translator on raw natural continuations. It measures teacher fidelity and source dependence without a native exact-answer floor. It is a 32-document development diagnostic, not route qualification, and a negative result cannot establish general bridge failure outside this domain shift.

## Frozen data and endpoint

Use cases-v1.json: 32 fresh article-disjoint WikiText DEV documents (16 approximately-256 and 16 approximately-512 prefix buckets; actual model-specific counts are recorded). The preparer excluded 1,396 previously exposed article hashes without consulting model outcomes. All four tokenizer renderings were frozen before measurement. Every row scores the same 64 target tokens after one unscored continuation seed. No rows are selected or dropped by outcomes. This cohort becomes exposed DEV after this run and cannot later be called fresh heldout.

The frozen adapter is the already-staged PositionAwareAdapter step-04608.pt, SHA256 222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137. It was trained on structured factual prefixes; no retraining occurs. Qwen source loads FP16 and retains its original buffers. Phi, Granite and OLMo load FP16 then execute frozen FP32/eager, matching the established native reference runtime. Checkpoint files are verified before loading; all floating model state tensors are hashed before and after measurement. Direct code/config/evaluation files and the adapter checkpoint are rechecked at completion.

## Parallel GPU assignments

GH200 captures only Qwen prefix KV content (source RoPE removed), unloads Qwen, then runs Phi native/full, native cached, mapped correct source, physical source-zero, mismatched source and fresh default-weight mapper controls. The recipient receives only the 64 continuation input tokens in every cache arm. A source capture never forwards continuation or target-prefix model state. Every source cache is generated on that server and retained with identity, article, geometry and byte hashes.

H100 GPU1 runs native full/cache parity references for Phi, Granite and OLMo sequentially. The second Phi run checks host consistency. Granite/OLMo native NLLs are descriptive within their tokenizers; their logits and token NLLs cannot be directly compared to Phi or used to claim communication.

The mismatched donor is a frozen within-bucket document derangement. Its de-RoPE content is linearly resampled along its source-token axis to the correct-source token count (align_corners=False), then passed through exactly the correct-source alignment plan and trained adapter. This is a corrupted-source control, not valid semantic alignment. The physical-zero control zeros all source content before the adapter. The fresh mapper uses seed 2026093004 and the exact adapter class/dimensions, copies only selected-layer and x/y normalization buffers, and copies no learned parameters. It is a default-weight control with parent normalization, not the original training initialization checkpoint.

## Prospective interpretation

Execution validity requires 32 complete cases per assigned model; finite metrics; exactly 64 labels; exact frozen token IDs; full source and suffix-only traces; unchanged frozen model/adapter tensors; complete process exit and cleanup; and no omitted failed evidence. Native cached parity requires exact greedy argmax, absolute NLL difference <= 0.0001, and absolute teacher KL <= 0.00001 for each document. Maximum raw logit difference is recorded descriptively. Invalid execution is not a quality result.

After valid execution, report per-document and per-bucket mean NLL and KL(P_native_Phi || P_arm), all full vocabulary. Diagnostic fidelity support requires, in each bucket, mapped-minus-native mean NLL <= 0.02 nats/token and mean teacher KL <= 0.02 nats/token. Diagnostic source-dependence support requires mapped correct source to have strictly lower mean NLL and strictly lower mean teacher KL than each of physical-zero, mismatched-source and default-weight mapper, separately in each bucket. These descriptive small-cohort criteria are not statistical certification. Report all criteria separately; do not replace them with a weighted average. No criterion authorizes training or promotion automatically.

Cross-host Phi consistency requires identical case inventory, prefix counts, target IDs, native argmax and model parameter manifests, with max NLL difference <= 0.001. Exact native-logit hashes are reported but not required. No cross-model KL is computed.

Original 48-route qualification gates, sample sizes, source-zero protocol and failed factual evidence remain unchanged. Even if this diagnostic passes, routes_qualified remains zero. A failure is preserved and informs the next separate training/architecture study, with new prospective development data as needed.

## Resource and timing contract

One task job per host under the existing persistent lock; never unlink it. Preserve unrelated services 25085 and 68068. Admit only with >=50 GiB free GPU and >=64 GiB host available memory, cap CUDA allocator at44 GiB/own GPU process at48 GiB, own RSS64 GiB and disk reserve30 GiB. Models run sequentially per GPU; release all CUDA allocations between them. A detached monitor limits each host to3600 seconds and may terminate only its own child process group. No local MPS work or new GPU rental.

Recorded source-prefill and mapping/cache-construction times are diagnostic synchronized components. They are not a TTFT speedup comparison. No latency or quality improvement claim follows merely from running this study.
