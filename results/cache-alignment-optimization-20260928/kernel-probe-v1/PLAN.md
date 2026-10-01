# Alignment kernel diagnostic

This is a small, deliberately selected failure diagnostic for the completed
alignment benchmark. It cannot establish accuracy, general numerical
equivalence, speed improvements, or qualify a mesh route. No training or default
change is allowed. Preserve the completed benchmark and its failed gates.

The completed benchmark had identical generated answers across all five arms,
but 216 sparse comparisons failed the original numerical limits. Raw source
cache differences were zero; differences first appeared after alignment.
Sparse application was also slower than dense application in the metadata-hit
comparison. Compact BMM matched dense output in one production-shaped CPU case,
but not every CPU case, and its CPU timing regressed. These observations justify
testing reduction kernels; they do not establish the cause of the MPS error.

## Fixed scope

Use the original checkpoint, tokenizers, precision, attention backends, prompt
format, generation limit, model references, and source-only receiver path from
`gpu-protocol-v1.json`. Four cases were selected after inspecting failures:

- `test-256-02`, `mapped`: a 256-token logit failure.
- `test-512-14`, `mapped`: a 512-token logit and KL failure.
- `test-1024-13`, `wrongsource`: the largest observed logit difference.
- `20271021-115`, `wrongsource`: the largest observed KL difference.

The four mandatory arms are the original dense construction/application,
direct sparse construction with the existing reducer, direct sparse
construction with compact BMM, and direct sparse construction followed by
dense GEMM. The last arm deliberately restores the original reduction
operation to separate construction from application. Its dense matrix still
has quadratic storage cost; it is a compatibility diagnostic, not a claimed
solution for arbitrary context lengths.

Use one resident experiment, one excluded warmup per arm, and one measured
pipeline per arm per selected case. This produces 4 warmups and exactly 16
measured rows. Rotate arm order across the four cases. All measured arms use
sequential cold preprocessing: no CPU/GPU overlap and no metadata hits.
Untimed preparation must compare sparse-to-dense alignment weights exactly
against the original dense construction for each selected prefix, then clear
preprocessors before the timed execution. Wrong-source selection must match the
completed benchmark. Every measured arm performs a fresh source prefill.

The first-logit timer synchronizes only its pipeline boundaries. Model loading,
warmups, weight comparisons, cache clearing, evidence serialization, and later
generation are outside that timing. With one measurement per pair, timing is
descriptive only.

## Evidence and unchanged numerical checks

Keep full first-logit tensors and their hashes; raw/aligned/mapped tensor error
summaries; generated token IDs, EOS, answer; actual receiver call traces; and
the timing boundary. Check the exact 16-row inventory and frozen input hashes.
Compare each arm's outputs with both its new dense reference and the completed
benchmark's dense row. Also compare the new dense first logits with the frozen
historical dense first logits to check reference reproducibility. Numerical
limits remain maximum first-logit absolute
difference at most 0.05 and FP32 KL(dense || candidate) at most 1e-5. Generated
IDs, EOS, answers, and source-only trace invariants must match exactly.

Retain failures per arm and case, including the current sparse baseline; an
experimental candidate passing this diagnostic does not erase the full
benchmark's failure. The next acceptance experiment, if warranted, must still
use the full inventory and original speed/quality-preservation gates.

## Launch boundary

Preparation, fake-runtime tests, and review are CPU-only and may proceed while
the counterfactual diagnostic runs. Do not load models or run MPS during this
work. Before a later GPU launch, require the active counterfactual diagnostic's
terminal marker, process exit, and an independently evaluated release bound to
its terminal evidence. Acquire the same persistent GPU lock and reject any
existing model job. Never unlink the lock or duplicate a running job.

Freeze a separate protocol and independent launch review binding this plan,
runner, tests, BMM candidate, parent protocol and its 18 bindings, and the
completed benchmark's raw rows and score. Record the four selected historical
dense logit files with their case/control, confined evidence path, and SHA from
the bound raw row. Verify each hash before loading it or loading any model;
missing or mismatched evidence blocks execution. Mutations of the reducer must be
scoped to one arm and restored with `finally`, including exceptions. Run
offline, preserve failed artifacts, and keep `quality_certified`,
`promotion_allowed`, and `speed_gate_applied` false.
