# Sparse-construction / dense-GEMM compatibility benchmark

## Purpose and limits

This benchmark tests one narrow compatibility candidate: construct the frozen
cross-family token alignment through the direct sparse interval sweep, then
materialize that plan as a dense matrix and apply it with the original dense
matrix multiplication. It asks whether sparse construction can preserve the
original reduction arithmetic across the complete frozen GPU inventory while
retaining the latency improvement required by the original protocol.

The preceding four-case kernel probe was selected after inspecting failures.
Its zero first-logit error for this candidate is useful diagnostic evidence,
but it is not quality certification, speed certification, or evidence for the
unselected cases. This benchmark therefore restores the complete predeclared
inventory and every original gate. `quality_certified`, `latency_certified`,
`promotion_allowed`, `training_allowed`, and `network_allowed` are always false,
including after a passing run. The score instead records three separate booleans:
`compatibility_preservation_passed`, `frozen_range_latency_gates_passed`, and
`compatibility_accepted`. The last is true only when the first two are true and
the inventory, provenance, memory, and execution-contract checks all pass; it
does not change any certification or promotion field.

This candidate intentionally gives up the optimized application's linear
storage bound. If target and source prefix lengths are `T` and `S`, every
application materializes `T * S` weights. Its matrix storage is
`T * S * element_size` bytes and is quadratic when both tokenizations grow
together. The benchmark must report the actual matrix shape, dtype, element
size, matrix bytes, sparse-plan bytes, and accounted live bytes for
each measured mapped row. Passing this experiment would establish compatibility
for the frozen context range only. It would not make dense materialization safe
for arbitrary or substantially longer contexts.

## Frozen inputs and additive implementation

Do not edit any file bound by `gpu-protocol-v1.json`, the completed `mps-v1`
benchmark, the kernel probe, or their reviews and evidence. Provenance is an
acyclic chain. The prepared protocol binds only pre-existing inputs plus the new
plan, candidate, runner, and tests. Its sidecar records the completed protocol
file SHA-256. The independent review binds the protocol and sidecar. The launch
record binds the reviewed protocol, sidecar, review, and prerequisite releases.
The exit record binds the protocol, sidecar, review, launch, and terminal
evidence. The final release binds the protocol, sidecar, review, launch, exit,
score, rows, and terminal marker. No artifact binds itself or a later artifact.

The protocol must bind by resolved path and SHA-256:

- `gpu-protocol-v1.json`, its sidecar, and all 18 bindings copied exactly from
  that protocol;
- `kernel-probe-v1/protocol-v3.json`, its sidecar, and all 30 files in its
  binding inventory copied exactly, including the four historical dense-logit
  tensors; duplicated parent/probe entries must compare equal as canonical
  `(resolved_path, sha256)` pairs or preparation fails rather than choosing one;
- the frozen archived implementation, checkpoint, tokenizer artifacts,
  configurations, length and held-out protocols, historical rows, and every
  historical output already named by the parent protocol;
- the new plan, runner, tests, and compatibility candidate;
- the completed kernel-probe score, raw rows, first-logit evidence,
  terminal marker, and independent verification as diagnostic provenance only.

Record file byte sizes in a separate protocol inventory for audit and allocation
planning. Do not include bytes in canonical duplicate equality because original
parent binding records do not contain that field. Every bound file is streamed
and checked before any torch import, tensor load, model initialization, or GPU
guard acquisition.

Use a small additive compatibility module with a plainly named function such as
`apply_sparse_plan_with_dense_gemm(features, sparse_plan)`. It must call the
frozen sparse plan's public `to_dense()` and then the same `torch.matmul`
operation used by the frozen dense alignment helper. It may not reconstruct or
copy the overlap algorithm, change weights, reorder tokens, lower precision,
drop edges, or cache a dense alignment matrix across physical calls.

Use an isolated runner wrapper around the frozen benchmark implementation.
For sparse compatibility arms, select the reducer by overriding exactly
`cross_family_fast_pipeline.apply_alignment` with a scoped context manager; the
candidate reducer records its own physical call. For dense arms, the frozen
pipeline bypasses that function and calls its module-local `torch.matmul`.
Instrument dense application by replacing only
`cross_family_fast_pipeline.torch` with a scoped proxy that delegates every
attribute to the real torch namespace and overrides only `matmul` to validate
and record only O(1) scalar physical-call and matrix metadata. The sparse
candidate reducer likewise records only O(1) scalar metadata plus a plan
reference before its matmul. After the post-pipeline device synchronization and
timer stop, finalize the row by walking unique plan storage and computing its
digest; this work is outside every arm's timer and does not retain the dense
matrix. Never mutate global
`torch.matmul` or any torch namespace held by model modules. Restore the exact
pipeline module attributes in `finally`, including exceptions. No import alias
or second reducer reference may bypass these scopes. Reuse the frozen
`PrefixPreprocessor`, mapped-prefill path, experiment loader, generation loop,
scoring definitions, and synchronization boundaries. Do not monkeypatch the
parent protocol in place and do not reuse an old arm name for new arithmetic.
The new protocol gets its own schema, arm inventory, hashes, sidecar, output
directory, and independent launch review.

## Exact inventory and arms

Run all 256 parent cases: the 64 frozen length cases and 192 frozen held-out
cases. Run all eight parent controls for every case:

`mapped`, `native`, `split_native`, `wrong_native`, `no_context`, `sourcezero`,
`targetzero`, and `wrongsource`.

Use five explicit arms, yielding exactly `256 * 8 * 5 = 10,240` measured rows:

1. `dense-construction-dense-gemm-sequential-cold`
2. `sparse-construction-dense-gemm-sequential-cold`
3. `sparse-construction-dense-gemm-overlap-cold`
4. `dense-construction-dense-gemm-metadata-hit`
5. `sparse-construction-dense-gemm-metadata-hit`

The first and fourth arms are the unchanged dense references. The other three
use direct sparse construction and dense-GEMM application. Native and no-context
controls continue through their frozen reference paths; they are still emitted
under every arm, as in the parent benchmark, so the exact row inventory and arm
pairing remain auditable. Mapped, source-zero, target-zero, and wrong-source
controls must perform a real source prefill on every measured arm.

Every row records `alignment_applied`, `alignment_constructor`,
`alignment_reducer`, `alignment_call_count`, and `matrix_metadata`. For mapped
controls in dense arms, alignment is applied once with constructor `dense` and
reducer `dense-gemm`. For mapped controls in compatibility arms, alignment is
applied once with constructor `sparse` and reducer `sparse-to-dense-gemm`.
`sourcezero` performs that one reduction and then zeros the aligned content;
`targetzero` performs that one reduction, runs the mapper, and then zeros mapped
target content. `wrongsource` swaps to the frozen wrong prefix and invokes the
mapped pipeline control, with one alignment application. `native`,
`split_native`, `wrong_native`, and `no_context` stay on their frozen reference
paths in every arm: `alignment_applied` is false, call count is zero, constructor
and reducer are `none`, and `matrix_metadata` and every candidate-memory field
are null. Any other event order or call count fails the row.
For each applied row, `matrix_metadata` contains target and source dimensions,
shape, dtype, element size, `matrix_bytes`, `sparse_plan_bytes` (null for dense
construction), `accounted_live_bytes`, the 8 MiB ceiling, and the bound preflight
variant digest. These values describe the actual physical application, not arm
intent inferred after execution.

Cold preprocessors are cleared outside the timer. Metadata-hit arms are
prepopulated outside the timer and must still copy out the plan and run source
prefill. An overlap arm overlaps only the same CPU preparation work allowed by
the parent contract; it does not overlap model jobs and does not imply a resident
source cache. Dense conversion and GEMM occur inside the measured pipeline in
all compatibility arms. No stage duration may be subtracted to simulate work.

## Pairing, ordering, and timing

Use one resident frozen experiment. Reuse the parent case order and deterministic
balanced five-arm rotations, replacing parent arm identities with the explicit
compatibility names above. Each case/control comparison is paired within that
resident experiment. Preserve the parent precision, attention backends,
generation cap, tokenization, prompt rendering, synchronization, and source-only
receiver behavior.

Run each of the four frozen excluded warmup cases (90, 256, 512, and 1024 target
token buckets) once per arm before measurement, for 20 excluded warmup pipelines.
Warmups must execute the real arm. They do not enter row counts, numerical gates,
or latency samples. Model load, warmups, cache clearing or prepopulation,
protocol validation, evidence serialization, and post-first-logit generation
stay outside the first-logit pipeline timer exactly where the parent contract
places them.

Persist every raw timing and use paired per-case ratios. Do not discard outliers,
rerun selected failures, or replace failed samples. Report sequential-cold and
metadata-hit ratios descriptively. The unchanged acceptance speed gate is the
mapped `sparse-construction-dense-gemm-overlap-cold` pipeline divided by the
paired `dense-construction-dense-gemm-sequential-cold` pipeline: median ratio
must be strictly less than `0.95` independently in each 256, 512, and 1024
length bucket, with all 16 expected pairs present in every bucket. The 90-token
bucket is reported but remains outside the original speed gate.

## Memory preflight and accounting

The dense alignment-matrix ceiling is exactly `8 * 1024 * 1024` bytes (8 MiB)
per application. Before protocol preparation can succeed, a CPU-only preflight
must tokenize and construct sparse plans for all 512 required prefix variants:
the original and wrong prefix for each of the 256 frozen cases. For every plan,
compute `T * S * plan.weight.element_size()` from its actual target count, source
count, and weight dtype. Every variant must be at most 8 MiB. One oversized,
missing, invalid, or duplicate variant fails preparation; cases cannot be
skipped, filtered, truncated, reselected, or assigned a different dtype.

Bind the complete 512-row preflight manifest and its internal canonical digest.
At runtime, rederive and check the expected matrix shape, dtype, and bytes before
every dense allocation, and require them to match the bound variant. Allocation
above 8 MiB is rejected before `to_dense()` is called.

Define `sparse_plan_bytes` as exact unique tensor-storage bytes owned by the plan,
including index, weight, and cached grouping-metadata tensors. Enumerate all
plan-owned tensors, identify storage by device plus storage identity, and sum
each underlying storage's full `untyped_storage().nbytes()` once even when views
alias it. Record the component names and storage identities used in the sum.
`matrix_bytes` is the dense matrix's actual `numel() * element_size()`.
`accounted_live_bytes` is the sum of unique tensor storages simultaneously live
and owned by this compatibility application at the evidence point, including
the sparse plan and dense matrix, with aliases counted once. This is deterministic
accounting, not a measured allocator peak, process RSS, or a claim about all
framework/device overhead. Report those three fields separately and never label
`accounted_live_bytes` as allocator peak.

## Preservation and scoring

Before timed work for every distinct selected prefix, reconstruct the sparse
plan as dense and require bitwise equality with the frozen dense alignment
matrix. Record indices, shapes, dtypes, edge counts, SHA-256 digests, and maximum
and RMS weight differences. Preparation is untimed, and both preprocessors are
cleared afterward so it cannot create a metadata hit.

For all 10,240 rows retain first-logit tensors and hashes; raw, aligned, and
mapped content error summaries; generated token IDs; EOS; decoded and normalized
answer; gold and control classification; actual target forward lengths;
prefix-forwarded flags; pipeline timing; dense-matrix memory accounting; and
post-timer absolute-zero evidence (`nonzero_count` and FP32 L2 norm) from the
real aligned and mapped tensors. Require aligned content to have count and norm
exactly zero for every source-zero row, and mapped content to have count and norm
exactly zero for every target-zero row. These absolute checks apply independently
to every arm, so identical mistakes in both reference and candidate arms fail.
Reject missing, duplicate, nonfinite, nonpositive, or nonserializable evidence.
Preserve every failure and finish the complete inventory before the score
verdict when execution remains valid.

For each case/control, compare every compatibility arm with its paired fresh
dense reference,
`dense-construction-dense-gemm-sequential-cold`. This arm is the sole canonical
numeric, output, trace, classification, tensor, logit, and historical reference
for every other arm, including
`dense-construction-dense-gemm-metadata-hit`. Require exact equality of generated IDs, EOS, answer,
classification fields, and receiver call trace. Compute FP32
`KL(p_dense || p_candidate)` from full first logits. The unchanged numerical
limits are:

- maximum first-logit absolute difference at most `0.05`;
- first-logit KL at most `1e-5`.

Also compare the new dense reference directly with every frozen historical
output named by the parent protocol, with exact generated IDs, EOS, and answer.
For all four historical dense-logit bindings from the kernel protocol, compare
the current canonical dense arm's full logits directly with the bound tensor and
apply the unchanged maximum-absolute `0.05` and FP32
`KL(p_historical || p_current) <= 1e-5` limits. Retain per-comparison evidence and
errors. Absence of any one of the four tensors is a failure rather than evidence
to synthesize.
Retain the parent's frozen aggregate baselines and source-only trace checks. No
answer agreement can waive a tensor, logit, KL, trace, inventory, or speed failure.

Set `compatibility_preservation_passed` only when every provenance, inventory,
control-order, trace, output, tensor, logit, KL, historical, finite-evidence,
and memory check passes. Set `frozen_range_latency_gates_passed` only when all
three strict paired latency gates pass with their exact samples. Set
`compatibility_accepted` only when both booleans are true. Regardless of those
values, `quality_certified`, `latency_certified`, `promotion_allowed`,
`training_allowed`, and `network_allowed` remain false in protocol, score,
terminal marker, exit record, release, and independent verification.

Compatibility acceptance requires every preservation gate and all three strict
latency gates.
A pass would qualify only this opt-in compatibility implementation over the
frozen 256-case range. It would not qualify the current sparse reducer, erase
the completed benchmark failure, establish long-context quality, or authorize
a default change without a separate promotion decision.

## CPU verification before launch

Before preparing the GPU protocol, add CPU tests for the isolated wrapper and
runner integration:

- dense-reference output and input-gradient comparison across variable sequence
  lengths, duplicate spans, zero-width tokens, empty or fallback cases, padding,
  noncontiguous leading dimensions, and chunk boundaries;
- proof that construction uses the frozen sparse constructor while application
  calls `to_dense()` and `torch.matmul`, with no call to the frozen dense
  constructor in compatibility arms;
- a real dense-plan sentinel through the frozen pipeline proving its physical
  alignment uses the module-local torch proxy's `matmul`, records exactly one
  call, leaves global and model torch namespaces untouched, and restores the
  original pipeline torch namespace after both success and exception;
- exact arm naming and `10,240`-row schedule, 20 excluded warmups, balanced
  rotations, cold clears, metadata prepopulation, and overlap flags;
- reducer restoration on success and exception, full evidence retention,
  nonfinite failure handling, historical binding drift, protocol drift, and
  output-directory initialization;
- sentinel event-order tests for mapped, source-zero, target-zero, wrong-source,
  native, split-native, wrong-native, and no-context paths; these assert the
  exact constructor/reducer/call-count metadata, post-alignment source zeroing,
  post-mapper target zeroing, wrong-prefix mapped invocation, false reference
  alignment flags, and null reference memory evidence;
- exact 512-variant CPU preflight coverage, rejection instead of skipping at
  8 MiB plus one byte, runtime rejection before `to_dense()`, exact
  `T * S * element_size` matrix bytes, aliased/view tensor storage counted once,
  distinct storage counted once each, grouping metadata included, and
  `accounted_live_bytes` clearly separated from allocator-peak measurements;
- provenance-DAG tests that reject cycles, future-artifact bindings, changed
  path/SHA pairs, unequal duplicate parent/probe bindings, sidecar drift, and
  attempts to make certification or promotion fields true.

Run targeted pytest, Ruff, and Pyright with CPU thread limits. These tests do not
load real model weights and cannot certify MPS numerics or latency.

## Launch and review boundary

Preparation is CPU-only. Freeze the candidate, runner, tests, plan, protocol,
sidecar, and all inherited bindings before independent review. A launch review
must confirm exact hashes, inventory, thresholds, arm semantics, memory ceiling,
failure retention, and that no frozen source was edited.

Acquire the same persistent GPU lock used by the parent benchmark. Before any
torch/model import or weight load, require terminal markers, exit records, and
independent releases for every earlier queued GPU experiment, including the
native parity probe. The native parity probe retains GPU-queue priority; this
compatibility benchmark cannot launch first, displace it, or overlap it. Reject
live source, recipient, supervisor, or benchmark
processes and reject any other model job. Never poll from the runner, unlink the
lock, overlap experiments, download artifacts, or contact a remote service.
The launch command supplies only the native-parity release path. The runner
freezes the expected schema as
`counterfactual-native-parity-experiment-release/v1`; callers cannot substitute
a schema. The final independent launch review can be authored only after that
release exists and must bind its resolved path, SHA-256, and frozen schema. The
runner compares all three, then requires `evaluation_valid` and
`processes_verified_exited` true; independent review true; every quality,
latency, promotion, training, and network flag false; actual exit-marker,
exit-record, review, raw-row, and score hashes; and all recorded PIDs exited
before loading the frozen benchmark module or importing model code. The release
uses the literal evidence-binding keys `raw_rows`, `score`, `exit_marker`,
`exit_record`, and `review`, each containing a resolved path and SHA-256.

Run once from the reviewed protocol. Preserve `DONE` or `FAILED`, exit record,
raw rows, tensors, score, environment and process evidence, and immutable source
snapshots. An independent verifier must recompute hashes, exact inventory,
numerical gates, historical comparisons, trace invariants, memory accounting,
and the three paired latency gates before any interpretation or follow-on work.
