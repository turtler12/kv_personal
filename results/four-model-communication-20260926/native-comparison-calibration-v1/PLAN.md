# Native comparison calibration v1 — frozen execution plan

## Scope

This is a native-recipient template calibration only. It contains no optimization,
heldout, adapter training, route evaluation, or quality certification. All 144
native directions must be measured; cases cannot be removed after outcomes.

The frozen data contains 24 fresh semantic pairs balanced across 8, 16, and 32
rows. Each pair appears in three layouts with identical keys, colors, scores,
eligibility flags, answers, instruction, and question:

1. `reference`: every row carries explicit `eligibility=eligible|context` markup.
2. `sections`: eligible and context rows are placed in clearly titled sections.
3. `table`: a compact `eligibility | key | score | color` table.

Each layout has 24 cases and 48 original/counterfactual directions. Each row-count
cell has 16 directions. Original and counterfactual answers each contain every
color exactly three times per layout. The 72 nested `case` objects supply the
exact `instruction`, `document`, `counterfactual_document`, and `question` fields
consumed by the frozen `runtime.render`/`render_case` API.

## Frozen calibration decision

A layout qualifies only if native teacher-forced full answer+primary-EOS and
bounded greedy exact-answer evidence jointly pass:

- at least **44/48** directions overall; and
- at least **14/16** directions at each of 8, 16, and 32 rows.

All layouts run completely. Among qualifying layouts choose, in order: highest
exact+EOS count, highest worst row-count count, then the fixed order
`reference`, `sections`, `table`. If none qualifies, stop without training.

Calibration selects a template family only. It does not certify route quality or
a routing mechanism. Before any training, generate a fresh disjoint full cohort
and require the same predeclared native floor in a complete native-only preflight.
Calibration cases must never enter that cohort, training, DEV, or heldout data.

## Evidence and safety

`prepare_calibration.py` performs an outcome-blind novelty audit against the
previous 6,250-case exposure inventory plus the retired 64-case routing corpus,
recomputes every unique eligible maximum, proves cross-layout semantic equality,
and publishes a canonical payload hash. `validate_payload` and `summarize_rows`
are pure CPU APIs usable on the remote host before Torch import. Actual runtime
must additionally call `validate_rendered_case` (or enforce the same checks) for
both variants to bind prefix/suffix geometry and answer-token boundaries before
native inference.

The separate protocol and independent launch review authorize only this bounded native calibration. The data-only payload remains non-executable by itself.

## Runtime and evidence closure

Use the already-staged frozen Phi recipient through the existing CUDA FP32 runtime,
with all model parameters frozen. No source model, adapter, cache upload, or optimizer
is used. Record all 144 directions in payload order. For each direction collect one
full native teacher forward, then bounded native greedy generation (at most eight
forwards), for a maximum of 1,296 total forwards. Store gold and predicted token IDs,
finite teacher NLL, top-five logits, termination, input digests, and audited native
forward traces. Exact+EOS requires correct teacher tokens including primary EOS,
correct greedy answer tokens, and greedy termination. The greedy stop token itself
is omitted by the frozen runtime and must not be inferred.

Before inference validate every original/counterfactual render and answer seam,
paired prefix lengths and suffix/empty token equality, and the runtime context limit.
Hash the complete recipient parameter manifest before and after all measurements.
Require identical manifests and no parameter gradients. Store render-preflight.json,
measurements.jsonl, result.json, DONE.json, launch/exit records and CUDA resource logs.
Preserve any failed evidence. No repeated calibration after a negative result.

Admission requires 64 GiB free GPU memory, a 52 GiB allocator limit, 60 GiB observed
process ceiling, and 30 GiB disk reserve. Acquire the existing persistent task lock;
never unlink it. Preserve protected service PID 25085 and all unrelated processes.
The detached launcher has a 1,800-second failure timeout and stops only its own child
process group. Final cleanup must show zero allocated and reserved CUDA memory.

A passing format supplies only a candidate format for a separately generated fresh
full cohort; the native preflight for that full cohort is at least 60/64 directions
overall, 14/16 in each category, and 28/32 per variant, in each of its optimization
and internal-validation splits. Require that preflight before translator training.
No native-only result changes the 0/48 communication qualification count.
