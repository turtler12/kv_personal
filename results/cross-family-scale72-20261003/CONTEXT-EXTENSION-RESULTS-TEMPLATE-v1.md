# Context extension: reporting template

This is a prospective template. It contains no observed context-extension quality,
latency, completion, or acceptance claim. Populate it only from completed,
hash-bound evidence after independent local validation.

## Observed result

[State protocol completion separately from scientific quality. Identify any failed
length or control and retain that result. Give the selected checkpoint, measured
lengths, and the canonical validation hash. Do not replace an unsuccessful point
with a rerun or a different checkpoint.]

The fixed mapper is expanded-facts step 512, SHA256
`6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2`.
The protocol trains no new parameters and selects no new checkpoint.

## Quality and controls

[For each 8K, 16K, and 32K total budget, report native, dense-transfer, and
sparse-transfer correct counts out of 64 and the sparse/native percentage-point
gap. Report exact dense/sparse generated-ID, termination, and observed terminal-EOS
parity separately from correctness. Report native/split-native equivalence.]

[Report wrong-source and wrong-native original/counterfactual correctness, plus
source-zero, target-zero, and no-context correctness. Explain whether the controls
support using the supplied facts. Quality uses unique cases; three timing repeats
do not triple its denominator.]

The planned measurement is 64 fresh factual bases shared across three lengths,
with one fixed question per base: 192 cases. Query slots are balanced eight bases
per slot; filler placement is fixed per base, with 22 before, 21 after, and 21 after
the fourth fact. The counterfactual changes the queried answer. Describe any
cross-length error changes using paired bases, without claiming a proven cause.

## Latency and capacity

[Report per-length native/dense/sparse first-logit medians and paired savings from
matched case/repeat observations. Compute savings per pair before aggregating;
do not substitute a ratio of independent medians. Any uncertainty interval must
respect repeated observations of the same base. Exclude smoke, warmup, and
instrumented control timing from the paired benchmark.]

Timing includes fresh source prefill and cold preprocessing through the first
answer logit. It excludes model loading and full-answer decoding. Transfer uses
four H100s; the native receiver occupies three. Preserve the original placement,
BF16 models, folded BF16 mapper, layer chunk size eight, and SDPA configuration.

[Report actual source/prefix/suffix ranges, unused budget, and peak GPU memory.
Name any runtime failure and the last successfully completed stage.]

The 8,192/16,384/32,768 labels are **total target-token budgets**, including the
question suffix and eight reserved decode tokens. They are not exact prefix
lengths. Qwen's unchanged limit is 32,768 positions without RoPE scaling; the
source limit is 131,072. The new 8K point controls for the fresh data and budget
definition, so it is not a direct replacement for the preceding final's 8K point.
Three separate smoke cases use one fresh base across the three budgets. They test
capacity but do not guarantee the worst measured source length or memory demand.

## Scope and evidence

This is synthetic eight-record recall. The mapper was trained through 8K;
16K and 32K test context extrapolation, not general-language capability. More
padding does not add more factual records. Bases repeat across lengths, so those
observations are dependent. Generation seed `202610067` and the sample plan were
fixed before outcomes. The exclusion audit must confirm both original and
counterfactual identities are disjoint from the complete historical/current
registry, expanded training, and consumed-final identity coverage. No old final
case file is opened by this preparation.

Delivery requires the completed four-stage supervisor/exit graph, all 28
allowlisted artifacts, the independent CPU proof, and the local canonical
validation. Record actual source, preparation, checkpoint, row, proof, and
validation hashes. The expected raw products are 2,880 measured rows and 45 smoke
rows; keep them separately labeled in the raw bundle with the actual summaries,
provenance, safe generation projection, and hash index. Preserve poor-quality
completed results. Do not export private case files, schedules, input token arrays,
checkpoints, tensors, or logs.

[Link the completed raw bundle, independently checked quality/latency figures,
canonical validation, CPU proof, and transfer receipt. State visual verification
only when a separate review actually performed it. Keep the preceding final
report and its artifacts unchanged.]
