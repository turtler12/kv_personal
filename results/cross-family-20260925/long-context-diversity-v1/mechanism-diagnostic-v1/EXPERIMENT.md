# Target-only cache intervention experiment

This is a TRAIN-only mechanism diagnostic, not route qualification or a speed benchmark.
The CPU-prepared 24-case artifact and original PLAN remain unchanged. This document fixes
the numerical design before any diagnostic model execution. Implementation, exact file
bindings, resource admission and independent execution review must also pass before launch.

## Fixed execution

- Use all 24 prepared cases, without outcome filtering or replacement. They are distinct
  training bases with six cases per length bucket. The six 90-token cases contain no filler.
- Load only the frozen Qwen3-4B-Instruct-2507 target, FP16/eager on MPS, and the selected
  step256 FP32 rank64 cache translator. Load one verified compressed training capture at
  a time. Its BF16 source content is already unrotated and aligned to target positions.
  Do not load a source model or use the stored native target tensor as a donor.
- For each case, a fresh native target prefix prefill creates the live post-RoPE donor.
  Construct the mapped cache with the archived mapper/cache reconstruction helpers and
  key normalization disabled. The captured-source baseline is not assumed equivalent
  to a live-source baseline.
- Execute five arms: `native`, `mapped`, `fact_hybrid`, `nonfact_hybrid`, `native_clone`.
  Hybrids copy K and V for all heads/layers at exactly the prepared positions. The final
  arm copies every native row into a cloned mapped cache, exercising the same helper.
- Two repeats per case and arm give 240 scored executions. Start from the listed arm
  order and rotate left by `(case_index + repeat) % 5`. No random order or selection.
- Every scored execution begins with an independent deep copy of the arm's cache and
  forwards only the case suffix, followed by greedy decoding for at most 16 new tokens.
  Capture actual model pre-hooks including token IDs, cache length, device and dtype.
  Prefix forwarding is allowed only for the explicitly labeled native donor prefill.
- Save the last-suffix logits as a CPU FP32 vocabulary vector for every scored execution.
  Compute first-gold-token NLL from that saved vector using CPU `torch.log_softmax`.
  Independently replay this calculation during scoring. Check finite values throughout.
- Record native/mapped cache fingerprints before and after interventions/executions,
  verify unselected rows are exact, and verify original caches remain immutable. Record
  initial/final frozen parameter and buffer identities and actual runtime dtypes. No
  optimizer, parameter updates, model selection, or training occurs.

## Validity gates

All 240 unique scheduled rows, all logits and corresponding forward/cache evidence must
exist. Duplicate/missing cases, repeats or arms invalidate the diagnostic. Across repeats,
require maximum absolute last-suffix logit difference at most 1e-5, gold NLL difference
at most 1e-5, and identical generated IDs and EOS termination. Apply the same conditions
to `native_clone` versus `native` for each case and repeat. Gate failures remain evidence
and cannot be repaired by dropping rows or relaxing thresholds after inspecting results.

The complete runner and lifecycle must additionally pass provenance, finite/frozen-state,
native parity and resource checks. CPU preparation approval alone does not satisfy them.

## Fixed descriptive analysis

For each case, average NLL over its two repeats. Compute `mapped - intervention` NLL
improvements for fact, nonfact and full-native interventions, and `nonfact - fact` as
the paired fact-specific contrast. Include all 24 cases and negative or zero headroom.
Report every case, pooled and length-bucket mean/median, positive/zero/negative counts,
and percentile 95% bootstrap intervals for means using 10,000 resamples of case indices
with NumPy `default_rng(20261008)`. Use fresh initialization for each reported contrast
and stratum. Repeats are numerical checks, not independent examples. Length strata have
different bases; only within-case arm contrasts are paired.

Secondary output is exact stripped, lowercased color plus EOS, retaining the individual
generated IDs/text and termination. Average repeated exact flags per case, then across
cases; the repeat validity gate should make each case's flag identical across repeats.

A positive fact-versus-nonfact contrast can motivate a local cache-mapping hypothesis;
benefit confined to full-native replacement can motivate a distributed-error hypothesis.
These are exploratory interpretations. Oracle replacements, headers/instruction controls,
training-case ceilings, and small strata limit them. No effect size or interval promotes
a checkpoint, establishes general answer quality, or qualifies any mesh route.

## Resource and lifecycle requirements

Use the permanent MPS lock without unlinking it, refuse conflicting jobs, and keep the
running heldout recovery untouched. One verified decoded shard requires at most
174,575,621 bytes of scratch; 240 FP32 vocabulary vectors require 145,858,560 payload
bytes. Bound serialized logit storage at 140 MiB and other output at 64 MiB. Keep a
30 GiB free-disk reserve and 1 GiB headroom: admission needs at least 33,674,481,669
bytes free, with exact remaining-output/scratch accounting checked between cases.
Use an exclusive output directory, durable partial artifacts, a bounded child timeout,
inherited lock ownership, and independently verified process release. Any empirical
launch margin required by the final protocol is additional to this floor.

Before this diagnostic was launched, the preceding heldout recovery produced all its
measurements but failed its final disk admission. It admitted 37,483,585,536 bytes and
observed 31,540,572,160 bytes at the failed gate. The next protocol conservatively adds
that full 5,943,013,376-byte observed decline to this diagnostic's storage floor, requiring
39,617,495,045 bytes at launch. It binds the preceding failure, terminal exit, independent
completed-measurement audit and process release explicitly. Successful measurement
auditing does not change the preceding run's failed resource status.
