# Alignment collision diagnostic v001

This is a fixed, zero-training development diagnosis after the failed v008
comparison. It tests one established constraint: the pointwise mapper must emit
identical raw K/V wherever target positions share the same source alignment
index. Whether that constraint materially harms retrieval is still a hypothesis.
Earlier failures at exactly aligned nonce characters rule out a complete
explanation based only on boundary lag.

Use exactly the already observed DEV indices36–41 at each of16,384 and32,768,
two lookup, two composition and two prose cases per length. Bind the complete
existing v008 control case file and all12 selected case hashes before execution.
Retain every case; no FINAL data, replacement, filtering, optimization or mapper
checkpoint selection. Original prompts, scoring, tokenizers and model revisions
remain fixed.

Run three arms, then repeat the entire comparison once independently:

- A: full-prompt native receiver.
- B: genuine native prefix capture with raw projections, then reconstruction of
  those same projections and receiver suffix/decode. Compare the genuine native
  prefix cache with its reconstructed cache in memory before further use.
- C: the same raw projections after replacing content positions sharing source
  alignment index i with their group arithmetic mean. Apply independently for
  each layer, channel, K and V before key normalization and RoPE. Accumulate means
  in FP32 and cast once to the original BF16. Preserve prologue and singleton
  groups bitwise. B and C use the same split-forward path and original positions.

Use the unchanged suffix, greedy decoding, original EOS and64-token limit.
Also evaluate identical forced answer histories: encode the original expected
answer with the receiver tokenizer, append its first EOS, and retain logits
predicting every expected token. Gold text is used only for this explicitly
diagnostic teacher-forced measurement, never injected into greedy generation.
Retain actual first and forced-history logits, greedy IDs, termination, exact
scores, actual forward/cache-position/position-id traces, per-layer cache and
projection differences, collision sizes and fact-span intersections. Preserve
native collision-group raw rows, projected means and index maps for independent
recomputation. Record frozen model evidence and repeat agreement.

Preserve the known full-native versus split-native punctuation mismatch under
the original integrity gate. It cannot become a pass because answer scores agree.
C-versus-B measures a narrower intervention on the same split path. Repeated
loss of at least2/4 lookup/composition answers at a budget supports a material
contribution on that diagnostic panel. Loss at both budgets supports a contribution
at both lengths. Zero losses across all eight hard cases down-ranks this mechanism;
intermediate or nonreproducible effects are inconclusive. These are descriptive
development decision rules, not statistical significance or campaign success.
Stop after the fixed panel; do not tune projection or expand cases after outcomes.

C is a privileged target-cache intervention. It is neither a deployable translator
nor a task-quality upper bound. Its receiver context prefill belongs exclusively
to diagnostic controls. No mapped serving arm is added or allowed to prefill the
receiver, and no original transfer or native integrity gate changes.

Use only frozen BF16 SDPA receiver weights on Lily CUDA1, high FP32 matmul
precision, source tokenizer on CPU, no source LM or optimizer. Acquire all four
existing campaign/per-GPU locks and verify idle exact GPU UUIDs; never queue,
duplicate or preempt. CPU preparation is bounded to600seconds/8GiB RSS and must
validate pinned assets, exact cases, both token streams, alignment and lengths.
GPU worker is bounded to1800seconds/64GiB group RSS,65GiB per-device peak allocation
and16GiB retained artifacts; retain partial evidence on failure. Reuse reviewed
binding/supervisor mechanisms and deploy immutable new files only. Implementation
and actual resource feasibility remain to be verified before GPU admission.
