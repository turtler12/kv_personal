# Counterfactual logit diagnostic protocol v4

This folder defines a pure-standard-library selection, evidence schema, and scorer for a later GPU diagnostic. Runtime/model execution is unimplemented. The CPU scorer validates recorded metadata; it cannot prove that runtime tensors were actually zeroed, that a model produced the submitted log probabilities, or that live cache tensors were immutable. Every selection, protocol, and report remains `quality_certified=false` and `promotion_allowed=false`.

The pre-review `selection.json` and `protocol.json` remain unchanged as protocol v1 evidence. The first reviewed artifacts remain as `selection-v2.json` and `protocol-v2.json`; v3 adds native-cache parity. `selection-v4.json` and `protocol-v4.json` add globally unique physical-row artifact identity and feasible Frobenius bounds.

## Frozen inputs and inventory

`scorer.py prepare` verifies the frozen dataset manifest, all 128 `dev-exact.json` cases, checkpoint `step-04608.pt`, and `tokenization-v1.json`. It reconstructs the lexicographically first eight IDs in fixed category order `comparison`, `lookup`, `prose`, `relation` without outcome filtering. Preparation refuses to overwrite an existing selection or protocol.

The v2 protocol freezes 192 primary physical rows: `split_native`, `mapped`, and `source_zero` under original and counterfactual contexts for 32 cases. Split-native is the native-cache oracle. Another 192 auxiliary rows cover `full_native`, `zero_target`, and `no_context`. The control-role registry declares all four controls. `wrong_source` is only an alias to the counterfactual mapped row and never creates a physical execution.

The protocol freezes every classifier threshold: native validity, denominator and norm eligibility, per-case R/E labels, aggregate medians and fractions, category sufficiency, and the conditional generation-mismatch gate. Loading reconstructs the selection from the bound 128 cases and rejects any protocol schema, binding, inventory, alias, control, or threshold-key change.

## Token and geometry binding

`tokenization-v1.json` binds target gold content IDs, target question and empty suffixes, and original/counterfactual source and target geometry. Its internal canonicalization is intentionally the tokenizer-preparation scheme; protocol and selection retain their original canonicalization scheme.

The receiver vocabulary is 32064. Generation halts on the native ordered stop list `[32007, 32001, 32000]`; valid diagnostic EOS is `[32007, 32001]`, so pad token 32000 halts native decoding but never counts as EOS. Teacher gold contains no stop/pad tokens and appends exactly one pinned primary EOS 32007. The scorer requires the bound gold content, IDs, counts, hashes, a per-token selected-log-probability list, `math.fsum`, and mean over content plus EOS. Every recorded log probability must be finite and at most the frozen positive tolerance.

Generation records content IDs and the actual native stop token. Exactness is derived by matching bound gold content IDs. EOS is derived from the accepted diagnostic stop set. Recorded exact/EOS flags must match those derived values; pad remains EOS-false.

Every geometry digest is recomputed from its fields. Source geometry is fixed to Qwen's 36-layer, 8-KV-head, 128-head-dimension layout with float32 content width 2048. Target geometry is fixed to Phi's 32-layer, 32-KV-head, 96-head-dimension layout with float32 content width 6144. Prefix IDs, suffix IDs, empty IDs, token positions, shapes, dtypes, and their hashes are bound. Original and counterfactual semantic hashes may differ, while model shape, prefix count, dtype, and token positions must remain equivalent. Every primary row for a variant must equal that variant's full bound geometry. Source-zero also records an applied FP32 intervention with post-zero Frobenius norm exactly zero.

## Execution and perturbation evidence

Each physical row has exactly three execution records keyed `teacher-original`, `teacher-counterfactual`, and `generation`. Instance, fresh-cache, trace, and physical-row artifact IDs are globally unique. A cached row binds one immutable artifact identity, content hash, and prefix hash; all three executions must use that same artifact while retaining distinct fresh-cache IDs. Reusing an artifact ID in another physical row fails even when its hashes match, and conflicting hashes fail explicitly. The nonphysical wrong-source alias creates no artifact. Appended DynamicCache suffix state is outside the immutable stored-artifact proof.

Every execution records its ordered forward calls, exact input IDs and hash, cache presence before and after, forwarded-prefix count, source-only flag, and initial cache length. Teacher forcing has one call with question suffix plus bound gold content; EOS remains a label and is not forwarded. Full-native prepends the native prefix and no-context uses the bound empty IDs. Generation first forwards the prompt, then one previously generated content token per subsequent call; a stopped generation has one final call that predicts the recorded native stop, while a capped generation has no call after its last content token.

All mapped and source-zero calls are source-only, cache-present, forward zero target prefix tokens, and report no used or generated native target prefix. Split-native scoring calls are cache-present with zero forwarded prefix and false runtime native-prefix flags. Their native prefix was produced by a separate bound prefill trace with no initial cache, the actual prefix count, true native-prefix flags, and the same row artifact. Full-native forwards and generates native context without an initial cache. Zero-target is cache-present with exact-zero intervention evidence and false native-prefix flags. No-context starts without a cache, uses the separately bound empty suffix, and has no native context.

Perturbation evidence has three independent blocks: Qwen source with 36 ordered layers, Phi mapped with 32, and Phi zero with 32. Each block records per-layer `diff_norm`, `a_norm`, `b_norm`, and relative norm using FP32 accumulation evidence. Aggregate components must equal the square root of the sum of squared per-layer components. Per-layer and aggregate components must satisfy `|a-b| <= diff <= a+b` within the frozen scale-relative FP32 tolerance `1e-5 * max(a+b, diff, 1e-12)`; when both endpoint norms are zero, difference must be exactly zero. Relative norms use the frozen scale-based denominator floor and are recomputed as `diff / max((a+b)/2, 1e-12)`.

## Scoring and interpretation

For each context row, D is mean log probability of original gold plus EOS minus mean log probability of counterfactual gold plus EOS. The scorer computes `S_native`, `S_mapped`, `S_zero`, `S*=S_mapped-S_zero`, `R=S*/S_native`, and `E=max(0,r_mapped-r_zero)/max(r_source,1e-12)`. It never divides below the frozen native-valid floor.

Before a case may normalize by `S_native`, split-native is compared with full-native under both variants and both gold strings. The maximum per-token selected-log-probability difference must be at most 0.01 nat, each context's D difference must be at most 0.02 nat/token, and generated content IDs plus actual stop validity must match. Parity failures are reported and exclude the case without rerendering or filtering it; the usual 24-total and four-per-category sufficiency gates still apply. Structural trace or artifact violations fail the complete run.

The report includes every case and exclusion; native/full parity maxima and reasons; eligible and excluded counts; per-category R and E medians; R/E label fractions; all-arm exact, EOS, and exact-plus-EOS rates; and mapped generation rates restricted to eligible cases. The conditional-signal/generation-mismatch suffix uses eligible mapped exact-plus-EOS accuracy.

This is a two-nominated-gold preference diagnostic. The counterfactual changes the whole fact document jointly rather than isolating only the queried fact. It does not establish overall decoder preference, infer information erasure from a near-zero effect, quality-certify a model, or authorize promotion.
