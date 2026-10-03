# Native comparison calibration v1 — draft execution plan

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

No GPU execution or native outcomes are authorized by this draft.
