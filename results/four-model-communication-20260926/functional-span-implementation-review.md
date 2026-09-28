# Functional-span oracle implementation review

Reviewed the final CPU-visible implementation of `functional-span-oracle/run.py`, `parameterization.py`, `prepare_calibration.py`, the sealed calibration manifest, hypothesis, and focused tests. No GPU job or language model was launched during this review.

## Verdict

No launch blocker remains for the bounded execution probe. The implementation supports the predeclared diagnostic and preserves its interpretation as target-prefill oracle evidence only. It cannot qualify a source-only transfer checkpoint, and every output carries `oracle_target_prefill_used=true`, `quality_certified=false`, and `checkpoint_promotion_allowed=false`.

## Findings

- **Held-out isolation:** the fit process consumes the whitelisted calibration manifest and bound capture tensors. The original exact and natural files are first loaded by `load_heldout_after_fits`, after an exact 12-case × 2-arm fitted inventory has been saved to `FITS_FROZEN.json`. Missing or incomplete inventories fail before the loader runs. The generated calibration manifest contains neither an original exact question/answer nor natural continuation text/IDs; tests compare serialized data against the original cases.
- **Probe boundaries:** lookup, prose, and relation use seven non-held-out record queries. Comparison uses seven queries that omit the held-out global-maximum question from fitting. Natural fitting uses only the three fixed generic suffixes and native continuations generated from those suffixes. Expected answers for alternative exact probes are diagnostic only and do not enter the KL loss.
- **Causal teacher construction:** native generation updates `past_key_values` on every step, uses the runtime's complete EOS-ID set, and includes an emitted EOS while excluding later positions. The single teacher forward receives `suffix + generated[:-1]`; its final `len(generated)` logits align with the greedy targets. Candidate logits use the same causal shift. The objective is `KL(native || candidate)` at temperature 1.
- **Initialization and optimization:** both fitted arms start from the same reconstructed projection of the mapped cache. The span arm optimizes coefficients; the unrestricted arm optimizes the identical reconstructed cache in normalized coordinates. Reconstruction error is recorded and capped. Phi and the adapter have gradients disabled, mapped initialization is detached, and Adam contains only the parameterization's tensors. `content_to_cache` casts constructed K/V to the frozen Phi model dtype on every forward, so the receiver observes native float16 cache tensors while gradients remain connected to float32 oracle parameters.
- **Artifact and lineage binding:** the runner verifies checkpoint path/SHA/step, hypothesis SHA, preparation-code SHA, frozen model identity and artifact manifest, capture roots plus index/config/DONE hashes, every capture tensor and index entry, the selected-case hashes, source file hashes, and the completed 32-layer rank-320 numerical-basis report through its summary's `basis_sha256`. Optimized tensors are reloaded with file SHA, schema, case/arm, flags, finiteness, rank, and content digest checks before evaluation.
- **Suffix-only enforcement:** calibration generation, teacher forwards, candidate forwards, and final evaluation traces must report a preexisting cache, zero prefix tokens forwarded, no native/generated prefix replay, the exact initial prefix length, and monotonically correct cache progression. Original held-out evaluation starts only after all fitted artifacts are frozen and reloaded.
- **Runtime bound:** MPS initialization supplies the 0.75 limit as both the generic and MPS-specific memory fraction. The two-case execution probe deterministically covers the maximum `P+Q` case and maximum `Q*(P+Q)` case, runs four updates per arm, and returns without held-out evaluation. Completed steps are flushed immediately to `calibration-training.jsonl`, retaining diagnostics if a later step fails.

## Interpretation limits

- This is a per-prefix target-cache oracle. A rescue establishes functional feasibility for these sealed prefixes and the chosen calibration procedure; it does not demonstrate prediction from the source cache.
- Failure of both fitted arms remains compatible with an inadequate probe set, optimizer, or 64-step budget. Span failure with unrestricted-cache rescue is the useful evidence for a parameterization limitation. Calibration-probe errors should be reported because they weaken negative conclusions.
- The full run must still require the native control to achieve 8/8 exact and score all 64 tokens on each natural document. Results are descriptive over 12 prefixes and have no checkpoint-promotion effect.

## Verification

- Frozen input validation, without GPU/model load: 12-case calibration manifest and all bound checkpoint, hypothesis, model, capture, and basis artifacts validated successfully.
- `pytest -q .../test_calibration.py .../test_parameterization.py .../test_run.py` → **15 passed**.
- `ruff check` over the three modules and three test files → **all checks passed**.
- `PYTHONPATH=research pyright --pythonpath research/kv-transfer/.venv/bin/python` over the same files → **0 errors, 0 warnings**.
- Reviewed runner SHA: `f81eb5b9e55357ec944c88fdbeaff19cdd89b716c09baa1b3ac48eb7794f855d`.
- Sealed calibration manifest SHA: `6438e7ade023443b771f5da44dd381498f4ec8684e789c3933adcde76b349759`.
- Hypothesis SHA: `ce4638bf644cbea5682f52de4feb1512b67ea202f812fb7f1ca89c862de16b29`.
