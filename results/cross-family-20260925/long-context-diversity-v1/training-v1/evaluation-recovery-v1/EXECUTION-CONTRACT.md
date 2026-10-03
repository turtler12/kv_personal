# Evaluation-only recovery after the disk admission failure

The original `training-v1/mps-v1` experiment completed all 512 training
updates, froze checkpoint selection at step 256, and published nine of its
fourteen complete development measurement groups. It failed before the
no-context arm when free disk space (33,723,490,304 bytes) was below the
training-phase admission requirement (33,729,007,621 bytes). All original
artifacts, including FAILED and exit records, remain immutable.

This is a separately reviewed operational continuation of the same frozen
development experiment. It performs no training, checkpoint selection,
checkpoint writes, capture decoding, capture loading, new data generation,
or change to scientific thresholds. A new exclusive output directory and
new lifecycle records identify the recovery. Original failure records are
never converted to successful completion.

## Fixed inputs and exact continuation

Hash bindings cover the original protocol, code, model inventories,
tokenizers, runtime, candidates, frozen selection, original v8 and selected
checkpoint, all nine completed measurements, data and independent reviews.
Before GPU execution, validate the nine measurements with the unchanged
original development scorer and confirm selection is the already frozen
step 256 checkpoint. Before completion, recheck the actual recovery protocol
file, all direct/preparation/implementation bindings, original measurements,
model configurations and tokenizer files. Full model weight inventories
are hashed before model load; completion checks the loaded base parameter
versions, gradient absence and frozen runtime invariants rather than
rehashing all weight files. Record file and canonical-object protocol
digests under distinct names.

The remaining groups are executed exactly once in original order:

1. `reference-no_context`, with the selected checkpoint loaded.
2. `baseline-wrong_source`, with original v8 loaded.
3. `baseline-sourcezero`, with original v8 loaded.
4. `selected-wrong_source`, with the selected checkpoint loaded.
5. `selected-sourcezero`, with the selected checkpoint loaded.

Use the original evaluator, strict exact-answer-plus-EOS transformation,
case order, maximum generation length, dtypes, attention implementation,
token alignment and cache construction. Record actual source and target
forward input hashes and cache geometry, and physically zero source
content before the mapper. Recipient suffix-only inputs remain mandatory
on mapped arms. Baseline control measurements remain mandatory descriptive
evidence; the unchanged selected-mapper control thresholds determine
advancement. No test or gate is weakened based on observed outcomes.

## Cross-process consistency prerequisite

Before remaining groups, run eight separate native parity cases: query
indices 0 and 7 from the first development base at each of the four length
buckets, preserving original case order. IDs are frozen in the recovery
protocol before execution. Compare generated token IDs and termination
exactly with the original native measurement, and require absolute
first-token gold NLL difference at most 1e-6. Validate actual forward input
hashes and cache/decode geometry. Runtime and model state must match the
original experiment. Any parity mismatch stops recovery before remaining
groups. The eight repeated cases are reported separately and are not
additional independent evidence or part of the 14,336 unique development
measurements.

## Storage and lifecycle

Evaluation creates no decoded training spool or new checkpoint. Its
prospective admission budget is 30 GiB retained reserve + 256 MiB new
journals/results + 1 GiB concurrency headroom = 33,554,432,000 bytes.
The reserve and headroom are unchanged from training. The unused training
spool/checkpoint allowances are zero for this phase because those
operations are absent. Check capacity after model load, before each arm,
and before final completion; fail rather than delete evidence or bypass
the guard. Credit the bytes already committed inside the new recovery
output against its 256 MiB allowance: require free bytes plus committed
recovery bytes to meet the phase budget, and enforce committed bytes at
most 256 MiB. This retains the 30 GiB reserve and 1 GiB headroom while
reserving the remaining unwritten journal allowance. Preserve all originals.

Acquire the same permanent MPS lock (device 16777232, inode 175999365),
never unlink it, and refuse conflicting jobs or existing output. Keep an
isolated process group, bounded 21,600-second child and 21,900-second
supervisor, and durable failure/exit records. Preserve unrelated processes
and remote services. No uploads are part of this recovery.

## Combined development result

Record an explicit source manifest of nine original and five new groups.
Assemble them in the original frozen scorer's fourteen-label order and use
its unchanged `expected_reuse(256)` mapping. Reuse is explicit, never
presented as independent repetitions. The unchanged development scorer
must validate all 14,336 unique rows and every required control before
publishing the combined score. Native parity is separate. Verify unchanged
base parameters, original v8, selected checkpoint and selection bindings.

Passing development is only eligibility for a separately frozen fresh
heldout experiment. Neither recovery completion, reference controls,
training loss nor development accuracy qualifies any four-model route or
establishes preserved quality or serving latency. Full task remains 0/48
qualified until route-specific evidence meets its predeclared requirements.
