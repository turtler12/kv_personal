# Next experiment: natural-continuation distillation adaptation

## Rationale and scope

The completed natural-continuation diagnostic shows a usable but inaccurate bridge. In the approximately-256 and approximately-512 buckets, the frozen step-4608 mapper's mean mapped-minus-native NLL gaps are `0.60735` and `0.45813` nats/token, and its mean teacher KL values are `0.79995` and `0.79017`. Correct-source mapping is nevertheless better than physical source-zero, shuffled-source, and fresh-mapper controls on both metrics in both buckets. The next experiment should therefore adapt the existing mapper to natural continuation fidelity. Another prompt-format sweep or another source-sensitivity objective would not address the observed error.

This is a prospective development pilot. It cannot qualify a route, certify quality, or revise the failed `0.02` absolute diagnostic criteria. It trains one fixed endpoint and uses a fresh validation cohort only after that endpoint is frozen.

## Data contract

- Keep the completed diagnostic's 32 documents as exposed DEV. They are not optimization data, validation data, heldout evidence, or a model-selection input for this pilot.
- Freeze 128 new article-disjoint WikiText **TRAIN** documents from the TRAIN partition with seed `2026100101`: 64 approximately-256 and 64 approximately-512.
- Freeze 32 additional article-disjoint WikiText **DEV validation** documents with seed `2026100102`: 16 approximately-256 and 16 approximately-512. TRAIN and DEV validation must be mutually disjoint and must exclude every previously exposed article hash, including the completed diagnostic's 32 articles, before tokenization.
- Selection is outcome-blind. Bind the full 128/32 inventories before source capture, and do not replace a case after any inference or training result exists.
- Each case uses one frozen continuation seed and exactly 64 scored target tokens. Bind Qwen and Phi token IDs, rendered text hashes, prefix geometry, article hashes, and the within-bucket shuffled-source derangement before execution.
- Capture 160 new source tensors with the already validated FP16 Qwen source-only implementation: 128 TRAIN and 32 DEV validation. The old 32 diagnostic tensors are not reused because they belong to exposed DEV documents rather than the new TRAIN inventory. Require exact file SHA-256, serialized bytes, article identity, input-ID hash, and geometry for every new tensor. Qwen is unloaded before Phi training or evaluation. Validation outcomes are not inspected until the step-512 endpoint is saved and hashed.

## Fixed training execution

- Initialize from `step-04608.pt`, SHA-256 `222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137`.
- Train the adapter only. Phi remains frozen FP32/eager; all source captures remain frozen and gradient-free.
- Run exactly 512 optimizer updates: four deterministic epochs over the 128 TRAIN cases, one case per update. Freeze the complete four-epoch order before loading models. There is no checkpoint selection.
- Use a fresh AdamW optimizer with learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, `foreach=false`, and global gradient clipping at `1.0`. Do not restore optimizer or RNG state. The lower learning rate is prospective protection against the prior mixed 64-update pilot, whose four-document natural NLL gap increased from `0.44636` to `0.52779` at learning rate `3e-5`.
- For every update, call the frozen online Phi supervision path once on the native prefix plus the 64 continuation tokens. It produces detached native logits and detached native prefix-cache content in one target forward. Map the matching Qwen source once and run one graph-connected, source-only cached Phi suffix forward on the same 64 tokens.
- Minimize the existing token-normalized objective:

  `CE(mapped, labels) + KL(Phi_native || mapped) + 0.02 * normalized_prefix_cache_MSE`

  CE and KL each cover all 64 tokens. The cache MSE is the existing geometry-normalized scalar. Do not add ranking, crossed-source, prompt-format, or factual losses.
- The exact execution totals are 512 teacher-supervision calls, 512 mapped cached recipient calls, 512 source mappings, and 512 optimizer steps. All 512 steps must have finite CE, KL, MSE, total loss, and positive finite pre-clip gradient norm. Every TRAIN case must appear exactly once per epoch. The endpoint coefficient manifest must differ from the parent; Phi and all source tensors must remain unchanged.
- Save immutable step-0, step-256, and step-512 checkpoints for recovery and audit. Step 256 is ineligible for evaluation or selection. Step 512 is the sole endpoint.

## Frozen validation and decision rule

After step 512 is saved and hashed, evaluate the parent and endpoint on the same 32 fresh DEV validation cases. For each checkpoint and case, record native full, native cached, mapped correct-source, physical source-zero, shuffled-source, and fresh default-mapper results. The native full/cached parity, suffix-only cache traces, physical pre-adapter zero proof, frozen-parameter manifests, and exact 64-token inventory remain mandatory.

Report NLL and full-vocabulary `KL(P_native_Phi || P_arm)` per case and per bucket. The pilot supports a follow-up fresh heldout study only if all of these prospective checks pass:

1. All 32 cases and all arms are complete and finite; execution, cleanup, lineage, source-only, and native cache-parity checks pass.
2. In **each** bucket, step 512 improves the mean mapped-minus-native NLL gap by at least `0.10` nats/token relative to the parent on this same frozen cohort.
3. In **each** bucket, step 512 improves mean teacher KL by at least `0.10` relative to the parent.
4. In **each** bucket, at least `10/16` cases improve both mapped-minus-native NLL and teacher KL from parent to endpoint.
5. In **each** bucket at step 512, correct-source mapping has strictly lower mean NLL and strictly lower mean teacher KL than each of physical source-zero, shuffled-source, and fresh-mapper controls. At least `10/16` cases must also beat all three controls on both metrics.
6. Parent and endpoint native Phi rows are identical within the existing native cache-parity tolerances. This confirms that the measured change is in the mapper path rather than the frozen recipient.

The old absolute `<=0.02` NLL-gap and KL criteria are reported unchanged and separately. Passing the relative pilot checks does not satisfy those criteria, qualify a route, or authorize promotion. If the run is valid but any prospective check fails, preserve the negative result and stop tuning on this validation cohort. A subsequent objective, capacity, or architecture change requires new validation data.

## Resource and lifecycle bounds

Use the existing persistent CUDA lock and preserve unrelated services. Run source capture and recipient training/evaluation sequentially, never concurrently. Stream one source tensor per training update and release it before opening the next. Admit storage from the exact declared serialized sizes of all 160 new captures and all planned checkpoints, while retaining the 30 GiB reserve; do not assume the completed diagnostic's compression or byte total. Keep the established admission floors and ceilings: at least 50 GiB free GPU memory, at least 64 GiB available host memory, 44 GiB allocator cap, 48 GiB own GPU-process cap, and 64 GiB RSS cap. Bound the source-capture stage to 1,200 seconds and the recipient stage to 2,400 seconds under owned process-group monitors. Preserve all partial rows and failure evidence; publish `DONE` only after checkpoint reload, final binding revalidation, strict zero-allocation cleanup, child exit zero, and lock release.
