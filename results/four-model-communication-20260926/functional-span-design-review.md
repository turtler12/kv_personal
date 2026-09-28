# Functional-span oracle design review

## Recommendation

Run a paired, per-prefix functional optimization oracle on the same frozen 12-case panel:

1. **Containing-span arm:** optimize independent coefficients in the validated float64-SVD normalized decoder row span.
2. **Unrestricted-cache arm:** optimize the complete target content cache from the same mapped initialization.

Freeze Phi3 and the selected V2 checkpoint. Fit only native-teacher KL on predeclared calibration suffixes. Seal the original exact question suffixes and the original 64-token natural continuations until one final evaluation after calibration-only checkpoint selection.

The unrestricted arm is essential. If it cannot recover behavior under the same calibration and optimizer budget, a negative span result is primarily an optimization/calibration failure and cannot support a span-capacity conclusion.

All arms remain target-oracle diagnostics: `oracle_target_prefill_used=true`, `quality_certified=false`, and `checkpoint_promotion_allowed=false`. Every Phi3 call must start with a complete candidate prefix cache and forward suffix tokens only.

## Frozen inputs and arms

Bind the selected step-4608 checkpoint SHA, the existing 12-case selection SHA, manifest and model-artifact hashes, paired capture hashes, float64 basis report SHA, script SHA, calibration-manifest SHA, optimizer settings, and runtime arguments before execution.

Use four evaluation arms:

- `mapped`: unchanged source-derived selected checkpoint output;
- `oracle_functional_span`: calibration-optimized independent coefficients in the decoder's optimistic containing span;
- `oracle_functional_full_cache`: calibration-optimized unrestricted content cache;
- `oracle_native_cache`: archived native control.

Earlier Euclidean projections need not be rerun; bind their completed summary as prior evidence. Process exactly one case and one optimized arm at a time.

## Parameterization

Use the normalized-coordinate basis from the completed float64 control. For each layer, let `B_l` be the orthonormal row basis of `concat(decoder_l, residual_up_l)`, `s_l = y_scale_l`, and `c_l = bias_l * s_l + y_mean_l`.

For the span arm, optimize `a[l, token, rank]` and construct

`content_l = c_l + (a_l @ B_l) * s_l`.

Initialize `a` by projecting the mapped cache into this basis. Because every actual decoder output lies in the containing span, reconstruction of the mapped cache must pass a strict recorded tolerance before optimization.

For the unrestricted arm, optimize a float32 content tensor initialized as an exact clone of the mapped cache. Do not initialize either arm from native cache or a native projection. This makes step zero identical and prevents the oracle from receiving native prefix coordinates directly; native information enters only through calibration teacher logits.

The containing-span arm is still more permissive than the actual V2 decoder. Its 320 coefficients are independent, while the decoder couples residual coefficients to the latent through `silu(latent @ residual_down)`. A positive span result therefore justifies a later actual-decoder latent test; it does not establish attainability by the present mapper.

## Exact-case calibration

The document, instruction, and cached prefix remain byte-identical. Only the suffix question changes. Render every calibration query through the frozen Phi3 native renderer and assert that its `prefix_ids`, prefix geometry, and prefix hash exactly equal the sealed evaluation rendering.

For **lookup, prose, and relation**, identify the record key named by the sealed original question and exclude it. Build seven calibration questions, one for each other record, using the category's existing fixed grammar. The optimizer receives each alternative suffix plus its teacher-forced answer positions. It never receives the original question tokens, original answer IDs, or original gold.

For **comparison**, seal the original global-maximum question. Build seven deterministic, semantically valid ranking queries:

1. the global minimum among all eight candidates;
2. the maximum among the first deterministic partition of the seven non-winning candidates;
3. the maximum among the complementary non-winning partition;
4. the minimum in the first partition;
5. the minimum in the second partition;
6. which label scores higher in the first deterministic non-winner pair;
7. which label scores higher in the second deterministic non-winner pair.

No calibration maximum query may include the held-out global winner. Partition and pair membership must be derived from frozen record order, not model output. The all-candidate minimum is allowed because it exercises every record without training the held-out maximum decision.

Before optimization, require the native cache to answer every alternative exact calibration query correctly under conservative exact scoring. If this preflight fails, preserve the result and mark that case's calibration design invalid; do not silently remove or replace probes after seeing outcomes.

For each alternative suffix, precompute detached native Phi3 teacher logits using the archived native prefix cache and suffix-only forwarding. Optimize temperature-1 KL over answer-token positions, averaged first over tokens and then equally over calibration queries. Gold CE may be recorded as a diagnostic but must not be added to the optimization loss.

## Natural-case calibration

The original decoder seed and 64 target IDs must remain inaccessible to calibration code. Enforce this with a two-phase interface:

- the calibration builder receives only the frozen prefix IDs/hash, native prefix cache, and fixed probe definitions;
- the original continuation manifest is loaded only after optimized parameters are frozen and the calibration-selected state has been restored.

Use three fixed generic probe suffixes, predeclared identically for all four articles, such as:

- `\n\nSummary:`
- `\n\nMain topic:`
- `\n\nKey facts:`

For each probe, start from the archived native prefix cache, forward the fixed probe, greedily generate eight deterministic teacher tokens, then precompute detached teacher logits over those generated positions. Candidate caches receive the same probe and teacher-forced generated suffix tokens. The held-out article continuation is never read to create, filter, select, or score probes.

Record probe text, token IDs, generated teacher IDs, and hashes before optimization. These probes are deliberately generic and independent of the held-out continuation. Individual vocabulary-token overlap with the held-out continuation is irrelevant; the prohibited operation is reading or using the held-out continuation sequence during fitting.

The probes are an imperfect calibration distribution. A negative natural result may mean the generic prompts do not constrain raw-continuation behavior. This is why the unrestricted full-cache comparator and exact calibration panel are required.

## Optimization schedule

Use the same deterministic optimizer family, step count, probe order, gradient clipping, and calibration-only selection rule for both optimized arms:

- 64 steps per case per optimized arm;
- cycle calibration suffixes in frozen order, with an offset derived only from case ID;
- frozen Phi3 parameters, eager attention, no model-weight gradients;
- temperature-1 teacher KL as the sole fit objective;
- finite-loss and finite-gradient checks every step;
- calibration-loss measurements at steps 0, 16, 32, 48, and 64;
- choose the lowest mean calibration-KL state, breaking exact ties toward the earlier step;
- evaluate the sealed suffix exactly once after selection.

PyTorch Adafactor without weight decay is the strongest practical common optimizer under the memory bound because its factored second moment avoids two full optimizer-state tensors for the unrestricted cache. Predeclare one learning rate and clipping rule using CPU/tiny fixtures, not the 12 evaluation suffixes. If Adafactor support differs on MPS, use stateless clipped SGD for both arms rather than giving the two arms different optimizers.

The unrestricted parameter at the maximum observed 337 prefix tokens is about 0.247 GiB in float32; its gradient is another 0.247 GiB. A float16 native-format cache is about 0.123 GiB. Factored optimizer state is small relative to those tensors. Keep native teacher logits on CPU, transfer only the current suffix teacher, avoid retaining native content during optimization, delete every arm's graph and parameters before the next arm, and empty the MPS cache between arms. Set the MPS process memory fraction to at most `0.75` and record allocated/driver memory before and after every step. Abort rather than silently reducing tokens, layers, cases, or steps after an allocation failure.

## Sealed evaluation

After calibration-only state selection:

- exact cases: run the original frozen question once, report conservative generation correctness, gold teacher CE, and paired native logits diagnostics;
- natural cases: load the original frozen continuation manifest for the first time and report NLL over its original 64 targets;
- all calls: require `cache_present=true`, initial `cache_seq_length` equal to the frozen prefix length, `prefix_tokens_forwarded=0`, `used_native_prefix=false`, `generated_native_prefix=false`, positive input counts, and exact cache-length progression.

Predeclare the same descriptive rescue screen used by the projection controls: 8/8 exact and mean paired native natural-NLL delta at most 0.02, with all four natural documents scoring exactly 64 tokens. This remains descriptive and unqualified.

## Interpretation matrix

- **Span passes; full passes:** behaviorally useful points exist in the containing span under this calibration. Output rank is not the next change. Test actual coupled-decoder latent attainability, then source-to-latent prediction.
- **Span fails; full passes:** under matched fitting, useful full caches are reachable but the containing span is restrictive on this panel. This supports testing a wider or different output parameterization, while remaining finite-panel evidence rather than an impossibility proof.
- **Span passes; full fails:** treat the comparison as optimizer instability or parameterization unfairness. A subset should not be easier to interpret as more expressive than its superset; do not draw a capacity conclusion.
- **Span fails; full fails:** calibration suffixes, optimizer, or 64-step budget are insufficient. Do not attribute failure to the span.

Partial improvements are descriptive. A negative optimized-span result still does not mathematically prove that no useful cache exists in the span because optimization is finite and nonconvex downstream behavior is only sampled by the calibration suffixes.

## Main critiques and safeguards

- The experiment uses target-native teacher behavior per prefix and can never qualify a source-only route.
- Independent span coefficients form an optimistic superset of actual decoder outputs.
- Alternative exact questions are strong within-prefix probes, but only two prefixes per category are present.
- Generic natural probes may not predict raw next-token continuation quality.
- Per-prefix optimization can memorize calibration suffix behavior. Disjoint sealed suffix evaluation is therefore mandatory.
- The unrestricted arm has many more parameters and can be harder to optimize in 64 steps. Its failure invalidates a negative capacity reading; its success is the useful comparator.
- No arm may inspect final qualification data, alter the frozen 12-case selection, or use an evaluation suffix for early stopping, hyperparameter choice, retry selection, or probe replacement.

Any later transferable experiment must discard the per-prefix oracle parameters and derive the receiver cache solely from source KV plus approved structural geometry.

## Accepted implementation refinements

The final implementation choices are valid with the following interpretation limits:

- Initialize both optimized arms at the same mapped cache. For the span arm, derive coefficients by projecting the mapped normalized content into the validated basis and require reconstruction tolerance. For the unrestricted arm, optimize the mapped normalized content directly. This is a cleaner comparison than native-projection initialization.
- Adam at learning rate `0.01`, gradient clipping at `1.0`, exactly 64 updates, and the fixed step-64 result are acceptable for both arms. Fixing the final step avoids any hidden selection on evaluation suffixes. Record per-step calibration KL and gradient norms, but do not retrospectively choose an earlier step.
- The unrestricted arm's approximately 1 GiB parameter, gradient, and Adam state fits the stated `0.75` fraction of a 20 GiB MPS budget. Process one prefix and arm at a time, clean the allocator every update, and run the proposed four-step worst-prefix smoke before the full job. The smoke may validate memory, finiteness, trace contracts, and loss movement; it must not read sealed evaluation suffixes or tune learning rate, step count, probes, or thresholds.
- Native correctness on calibration probes should be **recorded rather than required**. The oracle objective is `KL(native || candidate)`, so reproducing native behavior remains well-defined even when native generation is semantically wrong. Require finite native logits, deterministic teacher sequences, valid suffix-only traces, and complete probe coverage. Report native calibration exact accuracy by category/query type and flag low accuracy as weakened calibration relevance.
- For a native-generated calibration sequence, optimize only positions belonging to the generated continuation. Include an EOS target if EOS was actually generated, then stop; never score padding or logits after EOS. Teacher logits must be detached before candidate optimization.
- Exact calibration may mention facts contained in the same document. The prohibited leakage is the original evaluation question/answer token sequence, not reuse of the frozen prefix facts. Natural probe construction must remain unable to access the original continuation text, decoder seed, or 64 target IDs.

The unrestricted comparator is decisive only **pairwise**. A span failure for a prefix is evidence of a span restriction only when the unrestricted arm, under the same calibration suffixes and update schedule, rescues that same prefix's sealed evaluation behavior. Aggregate unrestricted success cannot explain a span failure on a different prefix. Report paired exact rescue for each of eight cases and paired natural NLL deltas for each of four documents before summarizing means.

The final experiment evaluates suffix generalization within the same 12 prefixes. It does not evaluate independent-prefix generalization, source-to-cache prediction, or transferable communication. Even a complete functional-span rescue remains an oracle result and only selects the next source-only experiment.
