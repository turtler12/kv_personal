# Paired fact-supervision experiment

Prepared October 14, 2026 before either candidate has run. Deployment admission
still requires the completed prior training audit, exact initial checkpoint,
reviewed immutable candidate hashes, CPU tests, and available locked GPUs.

The current mapper loses nonce retrieval and composition despite finite training.
Test whether concentrating part of the cache-reconstruction loss on annotated
training facts improves transfer. Keep both LMs frozen and keep inference free
of target context prefill or fact metadata.

Run two candidates sequentially from the same selected joint256 checkpoint.
Each gets 128 fresh updates: 64 at 16K and 64 at 32K, indices 188–251 per budget
after verifying that all earlier training stopped at index 187. Use seed
20261016, a fresh AdamW optimizer, LR 3e-6, joint mapper training, the existing
answer CE/KL, clipping at 1, and cache-loss coefficient 0.05. Preserve every
attempt and checkpoint. Both candidates receive exactly the same training cases.

Control: retain the existing 128 uniformly spaced cache positions unchanged.
Treatment: use 64 uniformly spaced positions plus 64 positions from the complete
annotated factual records. Allocate the factual quota evenly across records,
derive overlap from actual target-token offsets and original character spans,
and account for the target prologue. Deterministic repeated sampling is allowed
when a record has fewer tokens than its quota; retain duplicate counts and all
selected positions. Invalid/missing spans fail admission or training.

Compare the fixed step-128 endpoints on a fresh development panel: indices
12–35 at each long length, 24 cases per budget with eight cases per task. The
existing indices 0–11 may continue to be logged during training, but they do not
select the paired endpoints. Do not inspect intermediate checkpoints on the new
panel. Retain native, split-native, mapped, zero, wrong-source, no-context and
source arms and all generated IDs, EOS and forward traces.

Advance the treatment only if it gains at least 2/24 exact answers over control
at each length, gains at least one composition exact answer at each length, and
loses no lookup or prose exact answers within either length. Otherwise record
that this bounded experiment did not support the change. Native prerequisites
and reconstruction checks must pass before interpreting the transfer comparison.
Report paired uncertainty; these small development counts do not establish final
scientific success.

These are development selection criteria. Every original final acceptance gate,
minimum case count, natural-document requirement and latency requirement remains
unchanged. Existing final outcomes remain unread. An immutable execution manifest
must bind the actual code and initial checkpoint before launching either arm.
