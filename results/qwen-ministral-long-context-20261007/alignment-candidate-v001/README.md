# Alignment candidate v001

This is a local, unpublished source snapshot for a controlled `boundary-v1`
versus `overlap-v1` experiment. It has no deployment helper and is not part of
the pending v004 payload.

Both policies are selected before calibration and remain fixed for ridge
capture, mapper training and evaluation. Checkpoints pin the alignment mode,
versioned semantics and implementation hashes; missing or mismatched identity
is rejected. Legacy checkpoints are not accepted by this candidate.

`overlap-v1` reuses the repository sparse overlap planner and application. It
selects and transfers one bounded sparse edge chunk at a time and never creates
a dense token-by-token matrix. Crossing source-token states are diagnosed. Such
states may contain future information relative to one target token, but only
from the already available prefix used to construct the plan.

CPU tests cover boundary parity, sparse output and gradient equivalence to a
small dense oracle, calibration/translation policy agreement, checkpoint
identity refusal, prefix-only plan construction and suffix-only receiver
forwarding with a tiny frozen model.

Run the tests in an isolated process with the candidate directory before the
repository research path on `PYTHONPATH`, as recorded in
`SOURCE-PROVENANCE.json`. The test module asserts that experiment, modeling,
tokenization and alignment imports all resolve inside this snapshot.

Remaining limitations: this snapshot has not been run with either production
tokenizer/model, on GPU, or at a real 16K/32K context. It establishes machinery
and fail-closed provenance only; it provides no quality, latency, memory or
final-set result.

The runtime still requires exactly two visible GPUs per candidate, with source
and mapper on logical cuda:0 and receiver on cuda:1. The campaign admits paired
candidates only on physical GPUs0–3 under the existing shared lock. Sparse
chunking bounds alignment temporaries; it does not remove the full mapped K/V
output or its training graph. Peak CUDA memory must be measured before a long
comparison. The earlier receiver-memory growth remains unresolved on GPU.

The pending upload approval names the original seven v004 scripts. This snapshot
and the reused sparse helper are outside that payload. No upload or GPU launch
follows from these local checks.
