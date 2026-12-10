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
