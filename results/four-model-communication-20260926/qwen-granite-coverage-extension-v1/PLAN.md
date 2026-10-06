# Qwen3 → Granite: fixed coverage-extension plan

This is a prospective plan for extending the independently accepted Qwen3→Granite adapter fit. It was written without running a model, reading a new DEV outcome, launching a GPU job, or selecting a checkpoint from results. Data availability is established locally; implementation, payload review, fresh remote admission, execution, collection, and independent acceptance remain separate future phases. All quality, qualification, route, promotion, and winner flags remain false.

## Fixed starting state and architecture

Start only from the accepted Qwen→Granite fit endpoint at step 64: SHA-256 `0a4ef148ca330a493d107d6e36d914a1f813b934e0a4fa459190b20ff3e3e620`, 278,287,545 serialized bytes. Bind the accepted fit result `2f90b5cfdeeafe36da49139c3a5d4756eda7c5625e2505441df3ce2b206cb827`, physical closure `00d1da66511d4747a4bd7d1ed0dcd041040759d83aa24f2483b81ea41dbd2a49`, and independent acceptance. The initialized-start and seeded-untrained checkpoints are historical references and controls, not alternative training starts.

Use Qwen/Qwen3-4B-Instruct-2507 at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, artifact manifest `52d0a66a307d90bb89140cf33f967debafade77164c925e0b3bf69ddc8f9d553`, and Granite 3.3 8B Instruct at revision `51dd4bc2ade4059a6bd87649d68aa11e4fb2529b`, artifact manifest `696ec44a0e05f3f599c9157a9daa70e5d08fa2a5723a5bf69e08020f9b121e0a`. Preserve the accepted execution domains, tokenizer pins, source key normalization, sparse alignment, FiLM path, layer-zero anchor, rank 256, residual rank 64, and `PositionAwareAdapter(36, 2048, 40, 2048)`. Preserve normalized-depth target-to-source mapping `round(i*35/39)`: `[0,1,2,3,4,4,5,6,7,8,9,10,11,12,13,13,14,15,16,17,18,19,20,21,22,22,23,24,25,26,27,28,29,30,31,31,32,33,34,35]`. No architecture, layer-map, seed, or precision sweep is allowed.

## Frozen fresh data

Selection seed is `2026100303`; runtime seed remains `2026100222`. The CPU-only selector reused the pinned WikiText parquet, tokenizers, renderers, and tested Granite-prefix quartile matcher. It selected DEV before TRAIN and excluded every explicit SHA-256 article identity found under the supported singular or plural identity fields in the recorded four-model JSON/JSONL studies.

- Historical registry: 15,252 unique article hashes from 841 bound regular metadata files.
- Explicit exclusions include all 20 accepted Qwen→Granite fit articles and all 64 prior Qwen→Granite generalization articles.
- New DEV: 64 article-unique cases, 32 per prefix bucket and 8 per Granite-prefix quartile per bucket.
- New TRAIN: 512 article-unique cases, 256 per prefix bucket and 64 per Granite-prefix quartile per bucket.
- Cross-split and historical overlap: zero.
- Selection used tokenization and metadata only. It read no tensor cache, model output, loss, correctness, or DEV measurement.

Freeze the full rows in `data-audit-v1/candidate-selection-audit-v1.json`. Preserve DEV order exactly. Preserve its within-bucket cyclic next-case wrong-source derangement and evidence. Freeze the one-pass TRAIN order by ascending `(sha256('2026100303:training-order:' + case_id), case_id)`, then number steps 1–512. Insufficient data, a changed dependency, overlap, render mismatch, or a changed balance is a failed prerequisite rather than permission to substitute cases.

Completeness is limited to recorded SHA-256 identities under the audited keys and files. It cannot establish undocumented, out-of-tree, non-JSON, or unrecognized-key exposures.

## Source capture and fixed training

Capture all 576 Qwen prefixes fresh and source-only. Prove the Qwen forward consumes exactly the frozen prefix IDs; capture the accepted 36-layer, 2,048-wide FP32 source representation; remove only the accepted native RoPE component; freeze the source manifest; then unload Qwen and require zero allocated and reserved CUDA bytes before Granite loads. This capture may include DEV because it is label- and outcome-blind, but the operative training manifest must contain exactly the frozen TRAIN512. It must exclude every DEV64 entry, and training must not load any DEV source tensor or tensor value until endpoint 576 is frozen and the training phase is independently accepted. Do not reuse prior source captures or native references. The only accepted historical tensors permitted are the stat- and manifest-bound step-64 starting endpoint and seeded-untrained control specified above; they remain read-only except that training creates a separate mutable copy of the starting adapter.

Train the accepted step-64 adapter for exactly one pass of 512 ordered updates. Instantiate a fresh AdamW with empty state, learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, `foreach=False`, and gradient clipping at `1.0`. Do not resume optimizer state. Use only `KL(P_native || P_mapped)` over exactly 64 continuation tokens. Compute the Granite native teacher for each TRAIN case during its single update; do not persist TRAIN native-logit tensors. Require finite positive cache and adapter gradients, mapped cached-suffix execution with zero recipient prefix tokens forwarded, frozen Qwen and Granite parameters, no source mutation, and the existing deterministic/runtime/resource checks. No early stopping, interim evaluation, adaptive retry, hyperparameter change, or checkpoint selection is allowed.

Save only the final adapter state as `extended_endpoint`, with `prior_updates: 64`, `added_updates: 512`, `cumulative_updates: 576`, `optimizer_steps: 512`, `fresh_optimizer: true`, and `optimizer_state_resumed: false`. Independently validate it before DEV access. The accepted step-64 checkpoint and seeded-untrained control must retain their physical identities and tensor manifests.

## Frozen DEV evaluation and gates

After training is independently accepted, create and freeze 64 fresh Granite native references before evaluating either candidate. Evaluate `current_endpoint` (accepted step 64) and `extended_endpoint` (step 576) on the identical DEV64, native references, donors, and order. Each row has the same five arms: `native_cached`, `mapped_correct_source`, `physical_source_zero`, `within_bucket_wrong_source`, and `seeded_untrained`. Require physical pre-adapter source zero, accepted wrong-source geometry/resampling, source-only transfer, and cached-suffix-only recipient execution.

All 64 native-cache parity rows for both candidates must satisfy KL ≤ `1e-5`, absolute native-relative NLL delta ≤ `1e-4`, and 64/64 argmax agreement. Reject nonfinite values and mapped KL below `-1e-5`. Model, checkpoint, source, control, process, resource, lifecycle, and strict-zero-cleanup checks are validity gates before scientific comparison.

Replay the frozen relative comparator separately in each 32-case bucket:

1. mean `KL_current − KL_extended ≥ 0.10`;
2. at least 20/32 cases have strictly lower extended KL;
3. mean extended-minus-current native-relative NLL delta ≤ `0.05`;
4. at most 8/32 cases have native-relative NLL degradation greater than `0.10`;
5. extended strictly beats all three controls in both KL and NLL on at least 20/32 identical cases.

Report the descriptive absolute targets separately: extended mean KL ≤ `0.02` and extended mean native-relative NLL delta ≤ `0.02`, in both buckets. Do not fold these absolute targets into the relative truth table or silently weaken either family. Relative support with an absolute-target miss must remain explicit and unqualified. No result from this study alone changes any of the five false qualification flags.

## Exact projected tensor and storage bounds

The selected 576 Qwen prefixes total 234,058 tokens. The projection uses tensor shapes and frozen token counts only; no tensor was created or model-forward measurement used.

- 576 FP32 source captures, shape `[36, prefix_tokens, 2048]`: 69,026,512,896 raw bytes.
- 64 FP32 native references, shape `[1, 64, 49159]`: 805,421,056 raw bytes.
- One final adapter checkpoint: 278,282,560 raw state bytes for 69,079,040 trainable parameters plus the accepted stored state inventory.
- Total: exactly 641 projected new tensor files and 70,110,216,512 raw bytes (65.295 GiB).
- Conservative serialized upper bound: `ceil(raw_bytes × 1.10) + 641 × 2 MiB` = 78,465,512,596 bytes (73.077 GiB).
- Runtime-only parameter, gradient, and two-moment AdamW allocation: 1,105,264,640 bytes. No optimizer checkpoint is persisted.

Before any remote work, require at least 110,677,767,316 free disk bytes so the serialized upper bound and separate 30 GiB reserve both hold. Current remote storage capacity has not been re-observed, so data availability passes while remote storage admission remains pending. GPU ownership, service baselines, lock identity, allocator/RSS/host-memory ceilings, runtime versions, deterministic algorithms, disabled TF32, and `CUBLAS_WORKSPACE_CONFIG=:4096:8` also require fresh prelaunch evidence. Preserve unrelated processes and artifacts.

## Evidence and stop conditions

Freeze and independently review the implementation, config, plan, selection, exposure registry, dependency bindings, storage arithmetic, exact payload inventory, and actual remote CPU validation before launch. Collection must verify an exact new tensor inventory before hashing, hash new files once within a bound, stat accepted historical checkpoints without hashing or transporting them, transfer metadata only, prove owned processes absent and the original lock released, and preserve failures without implicit retry.

Stop before GPU execution if any dependency, case, article identity, tokenizer/render digest, schedule, donor, checkpoint, resource, capacity, or payload binding differs. Stop after a valid independently accepted evaluation; further training or tuning requires a new prospective plan.
