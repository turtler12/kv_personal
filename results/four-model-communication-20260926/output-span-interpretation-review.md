# Output-span oracle interpretation review

Recorded: 2026-09-27T06:29:08Z

## Decision

The completed raw-Euclidean oracle does **not** establish that the scaled V2 decoder span is incapable. It establishes only that, on the frozen 12-case development panel, the raw-Euclidean nearest projection of the native Phi3 cache into the checkpoint's float32 numerical containing span did not preserve native behavior.

The smallest next control is the prepared matched comparison using float64 SVD rank selection and both raw-coordinate and `y_scale`-normalized nearest projections on the same checkpoint, cases, captures, and suffixes. This should run before widening the decoder or changing the adapter architecture.

## What the completed result supports

The controls are internally coherent: native cache was 8/8 exact with mean natural NLL 1.68278; mapped cache was 2/8 with exact teacher CE 0.65324 and paired native NLL delta +0.69248; raw projected native was 2/8 with CE 2.38110 and NLL delta +1.00804. All 36 rows completed, and the recorded 94 receiver calls had a pre-existing cache, zero forwarded prefix tokens, no native-prefix use, and no generated native prefix.

The projection substantially improved coordinate error over the learned mapped cache: mean per-layer raw/normalized MSE fell from 0.63296/1.21369 to 0.15149/0.33827. Behavior nevertheless worsened. This is direct evidence that raw Euclidean cache distance, and even the recorded normalized MSE as a descriptive correlate, is not monotonically aligned with Phi3 suffix behavior on this panel. It also explains why failure of one nearest-cache projection cannot be treated as an existence proof against the span.

The result is consistent with the earlier evidence rather than superseding it. Native replacement of either cache half improved natural NLL but did not rescue exact generation, while all-native cache did. The CPU capacity probe found a local rank bottleneck at layer 0 but no global rank-256 diagnosis at sampled middle/final layers. Together these results point to distributed, direction-sensitive errors; they do not isolate output rank as the sole cause.

## What “decoder span” means here

For each target layer, the diagnostic forms the affine containing space with center

`bias * y_scale + y_mean`

and directions given by rows of

`concat(decoder, residual_up) * y_scale`.

Every actual V2 decoder output lies in this space, but the converse need not hold. Actual coefficients are coupled: the decoder-row coefficients are the latent vector, while residual-row coefficients are `silu(latent @ residual_down)`. The projection allows those 320 coefficients to vary independently. It is therefore an optimistic containing space, not the exact nonlinear image of the learned decoder.

The original float32 SVD also projected into an approximate numerical subset: 29 layers retained rank 320, layers 0 and 2 retained 319, and layer 1 retained 315. Seven directions were discarded under tolerances as large as about 0.010. A negative result from that basis cannot be described as failure of the complete algebraic span.

## Outcome-specific interpretation

### If a float64 full-span projection succeeds

Success under either metric means that a particular oracle-derived point in this checkpoint's numerical containing space preserves useful native behavior on the frozen panel. It would argue against widening output rank as the immediate next change and would show that float32 truncation or projection metric materially affected the original conclusion.

It would **not** show that the current nonlinear decoder can attain that point, that source KV and geometry can predict its coefficients, that training can find them, or that the result generalizes beyond the 12 cases. The projected arm uses target-native cache content and remains an oracle-only, non-promotable diagnostic.

The smallest discriminating follow-up would freeze the checkpoint decoder and optimize one latent tensor per oracle training prefix through the **actual coupled decoder**. Evaluate the resulting cache on disjoint suffix questions/continuation segments for that same prefix, with Phi3 forwarding suffix tokens only. If this actual-decoder oracle approaches native behavior, the remaining problem is source-to-latent prediction/optimization rather than the containing output space. If it does not, the independent-coefficient containing span was too optimistic.

### If both float64 projections fail

Failure would rule out two well-defined nearest-native choices on this panel: minimum raw squared error and minimum `y_scale`-normalized squared error. It would be stronger evidence that ordinary cache-reconstruction losses select behaviorally poor points, and it would reduce the plausibility that the original result was caused only by float32 rank truncation.

It still would not prove that every point in the containing space fails. Receiver behavior is nonlinear and non-monotonic in cache coordinates; the already observed farther-but-better mapped cache demonstrates that fact.

The smallest discriminating follow-up would be a **functional span oracle** on the same frozen panel: optimize independent span coefficients against native teacher logits on calibration suffixes, then score disjoint suffix questions/continuation segments. Keep target-native information confined to this explicitly oracle, non-promotable diagnostic; require every Phi3 call to start from the candidate full-prefix cache and forward suffix tokens only. A positive result shows behaviorally useful span points exist but Euclidean reconstruction does not find them. A negative result is stronger finite-panel evidence for changing the output parameterization, while still not a mathematical impossibility proof because optimization and calibration coverage are finite.

Any subsequent transferable experiment must derive its cache solely from source KV plus approved structural geometry and must evaluate on prefixes/suffixes excluded from target-oracle fitting.

## Review of the prepared float64 projection control

The projection math is correct for the stated comparison:

- raw projection uses the row space of `concat(decoder, residual_up) * y_scale`;
- normalized projection divides `(native-center)` by positive `y_scale`, projects into the unscaled row space, then rescales;
- float64 SVD uses a shape-scaled float64 tolerance and records the complete singular spectrum;
- the script checks transformed-span agreement, rank agreement, float32 runtime-basis reconstruction, fixed checkpoint/selection hashes, 48 exact rows, native controls, and oracle/non-promotion flags.

The initial review found that the post-arm assertion tested only `used_native_prefix`. The projection-control owner corrected it before execution. Every forward, generation, and teacher trace now fails closed unless `used_native_prefix` and `generated_native_prefix` are false, `prefix_tokens_forwarded == 0`, a cache is present, the initial cache length equals the frozen rendered prefix length, and later cache lengths advance by the observed input count. The final control also binds the imported base script, predeclared hypothesis, manifest, cases, captures, training completion/selection, and complete runtime arguments. It rejects nonfinite or nonpositive `y_scale` before SVD. Fresh owner verification reported Ruff clean, Pyright zero diagnostics, four CPU tests passed, and validate-only success over 12 cases without loading a language model or GPU.

## Claim boundary

No output-span oracle result can qualify or promote the scaled checkpoint. All projection arms use archived target-native prefix content. Their valid role is choosing the next bounded source-only experiment; qualification still requires source-only cache construction, independently loaded transport, suffix-only receiver traces, and the full frozen acceptance gates.
