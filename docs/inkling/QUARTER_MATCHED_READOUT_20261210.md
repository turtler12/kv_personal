# Fixed-quarter native blocks plus calibrated Mini gaps

This is a separate development candidate, `blocks-quarter-matched-readout`.
It combines the frozen `blocks-quarter` cache with
`mini-matched-readout-values` on exactly the same 12 questions and original
output budgets. It has no measured answer quality or serving latency yet.

For every global attention bank and TP rank, replace **only** the original
positions skipped by the fixed-quarter native-block policy. Both K and V come
from the frozen calibrated Mini donor at those positions. Preserve the native
opening, selected native blocks, and every local-attention and short-convolution
state byte-for-byte. The policy depends only on fixed block indices; there is no
question-conditioned selection or output-dependent routing.

`inkling_quarter_readout_overlay.py` checks identical frozen plans, original
prefix hashes, model/layout identities, native block-policy code, donor mapping,
calibrated-key/parent-value/weight provenance and all eight rank files. Each
published item proves exact signed-bit preservation of 2,176 non-global state
groups, 128 native global openings, and every native block interval. Every
modified interval must equal the corresponding donor interval exactly. Published
cache files are reloaded through the normal rank validator.

The script can consume native quarter items incrementally. It persists a proof
per UID, validates prior publications on resumption, and never overwrites a
partial rank generation. `mapping-complete.json` and the variant's `complete.json`
are written only after all twelve inputs are materialized. Partial input
availability must not become a smaller quality denominator.

Host paths:

- Native: `/home/ubuntu/inkling-fixed-block-dev-20261210/run/blocks-quarter/blocks-quarter`
- Donor: `/home/ubuntu/inkling-joint-value-20261210/dev12/mini-matched-readout-values`
- Output: `/home/ubuntu/quality-hillclimb-20261210/quarter-matched-readout-dev12`
- Frozen runtime: `/home/ubuntu/quality-hillclimb-20261210/quarter-matched-readout-code-v2`

Materialization uses CPU only. Generated-answer evaluation requires its own
coordinated GPU slot. This candidate does not inherit the original quarter
route's answer scores, speed measurement, or final-state serving gate. Compare
its actual answers against unchanged quarter on the same twelve inputs to
attribute any improvement specifically to calibrated global gap K/V.

## Materialized evidence

All 12 items completed on CPU on 2026-12-10. The 96 target rank files total
6,292,451,472 bytes including receipts. Across the panel the checks preserved
26,112 non-global groups, 1,536 global openings and 4,352 native intervals;
11,520 skipped intervals changed and matched the calibrated donor exactly.

- Plan: `20bd33395198fba5d1388cc9813713329de51e63c33dbb12448f0088c31e661a`.
- Mapping: `203f79bde7271203be83c49def134426c5f468ab3c40b9abbfe250d3c2e8b6ed`.
- Recipe: `7616cb2e9c3e305e85d5f6332d6a681f25e0186982a7f99086baa46c72011772`.

The first preflight stopped before publishing any tensors because identity was
passed positionally to a keyword-only validator. Its artifacts were preserved;
the corrected immutable v2 runtime produced the complete panel above. These
checks prove cache composition, not generated-answer retention or serving speed.

## Portable answer evaluation

`inkling_quarter_readout_package.py` creates an isolated single-case queue for
the existing `inkling_dev_decoder_queue` runner. It hardlinks and hashes all 96
rank tensors, verifies each original question hash, unchanged generation budget
and eight physical-load receipts in the exact quarter answer control, and
includes the paired native Mini/Small answers. The package retains all twelve
items; it does not select questions based on the control outcomes. Five tests
cover successful matching and rejected token, budget, rank and completeness
mismatches.

Prepared package: `/home/ubuntu/quality-hillclimb-20261210/quarter-matched-readout-qa-package`.
Its `queue/READY.json` pins the queue, mappings, controls and all rank-file hashes.
`CODE_MANIFEST.json` pins source and engine configuration. Only the trained
candidate needs new decoding; the native and original-quarter answers are
preserved controls. Moving the package to another host preserves relative queue
and tensor paths. GPU scheduling remains an independent explicit grant.

The original quarter control scored exactly `5.5 / 12`, tying the previous best
reference, and therefore failed the preregistered **strictly greater** optional
RULER100 promotion rule. Half scored `4.75 / 12` and also failed. Neither result
establishes the new calibrated candidate's quality.
