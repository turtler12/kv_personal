# Authorized prefill optimization experiments

User explicitly requested execution of the saved optimization plan on available
GPUs, preserving any GPUs currently running experiments. They also authorized
freeing space, but no existing service has been stopped and no prior result
deleted. Original two-pair scaling work remains required.

## Hardware and admission

Inspected all four user-listed hosts using strict known-host SSH. DeepSeek
209.20.157.40 has an eight-H100 service occupying all GPUs. The two H100s on
68.209.74.213 have vLLM plus an existing research process; leave them alone.
The GH200 on192.222.58.253 has about51GiB free and an idle Lingbot service.
The two H100s on192.222.52.111 are still running the original32B heldout test;
wait for supervisor completion/process exit and free-memory admission before
launching any new GPU workload there. Preserve Ultravox PID68068.

The previous reported14B times used H100 GPUs, not CPU inference. Source and
mapper onGPU0, Qwen14 onGPU1; CPU tokenization/alignment-plan work is included.

## New work and files

Plan: `.omx/plans/cross-family-prefill-speed-20261001.md`.
New inference modules: cross_family_optimized.py, cross_family_speed_experiments.py,
cross_family_layer_pipeline.py. Existing immutable src-v4 campaigns unchanged.
Optimized serial code/tests complete; pipeline and evaluation harness under
active implementation. Parent added sparse-alignment ablations and compulsory
cold-metadata behavior;8 focused tests passed, Ruff clean.

Server root for new work: `/home/ubuntu/cross-family-speed-20261002` on both
the H100 and GH200 hosts. Runtime on each is existing
`/home/ubuntu/model-mesh-20260926/runtime/bin/python` (torch2.7,HF4.57.3).
Local tests: `research/kv-transfer/.venv/bin/python` (torch2.9.1,HF4.57.3).

GH200 public model preparation PID429266 downloads source NousResearch mirror
at d10aef7999a2b5ba950ab3974312feeedbfe0b77 and Qwen14 at
40c069824f4251a91eefaf281ebe4c544efd3e18; inspect download-status.json,
models-ready.json/download-FAILED.json and download.log before launching.
GH200 is reserved for receiver-only tests that use public model weights.

Automatic approval review rejected copying the trained translator checkpoint
between the two servers, stating an unverified destination/private-artifact
risk. Do not bypass this rejection. User was informed. Safer execution keeps
checkpoint-based experiments on their original H100 host after32B finishes;
GH200 receiver-only tests do not need that checkpoint.

Selected frozen14B mapper: original H100
`/home/ubuntu/cross-family-scale-20261001/campaign-v2/14b-full/best.pt`, step256.
Original train/dev/test/warmup-cases.json and selection.json reside beside it.

CPU-only prepare_final.py PID394816 finished freezing64 new factsets at each
of128/256/512/1024/2048/4096/8192 tokens (448cases) on the H100 host before
optimization outcomes. final-cases.json and final-manifest.json exclude all
original/swapped identities of the historical four splits. These are synthetic
recall cases. Longer contexts use the original checkpoint as extrapolation,
not a claim of trained/general-language quality. Independently validate hashes
and exclusions after retrieval. Never retune based on fresh final outcomes.

## Completion obligations

Actually execute and validate: precision, metadata overlap, dense versus sparse
alignment, cache construction, receiver static/compiled execution, layer-group
pipelining, and context-length comparisons. A failed/incompatible candidate
is a recorded outcome; preserve traces/errors and use a new version for fixes.
For each successful runtime configuration, use the same checkpoint for quality
and boundary-only paired latency. Count source prefill, CPU preparation, copies
and target question processing; no hidden reused source or metadata caches.
Keep profiled stage timing separate from uninstrumented whole-request timing.
Optimize native receiver fairly and report GPU resources; GH200 timings cannot
be directly compared against the historical H100 measurements.

Original32B completion/validation/reporting is still pending; original record:
`results/cross-family-scale-20261001/CONTINUATION.md`. Update the existing
heartbeat to cover both original completion and this newly authorized work,
remaining quiet while unchanged/non-actionable. Pause only when all requested
experiments have been handled and results delivered.

## Verified launches and early evidence

Existing heartbeat was extended to cover this newly authorized work as well
as original32B completion, same10minute schedule and quiet-notification policy.
Fresh manifest independently checked:448rows,64perbucket,128original/swapped
new identities, zero overlap with552historical identities; all hashes match.
Evidence: independent-manifest-validation.json.

GH200 receiver-supervisor-v1 (PID429716) ran eager/compile attempts, both failed
before GPU model loading because accelerate was absent. Preserved receiver-
eager-v1 and receiver-compile-v1. Fixed single-device loader to plain PyTorch
CPU load then `.to(cuda:0)`; no packages or existing services changed.
Successor receiver-src-v2 / supervise_receiver_v2.py (supervisor429822)
completed eager and compile attempts, exit0. Frozen4developmentcases,5repeats,
samepublicQwenweights. Local evidence under remote-evidence/gh200.

Eager/static1025-token diagnostic: dynamic suffix38.79ms, static38.49ms;
native fullforward66.03ms (GH200 only). Static cache alone gives negligible
question-pass improvement. Compile attempt is NOT a qualified compiled timing:
recompile_limit8 was hit, later cases fell back to eager; first1025dynamic
median19.26ms but static~4590ms included repeatedcompilation. Preserve this
negative/runtime evidence. Independent-receiver-v2-validation.json records
the limitation. Receiver successor with onecase/process and reused empty
static buffers plus compilation counters is being implemented by evaluator.

H100 supervisor `/home/ubuntu/cross-family-speed-20261002/supervise_h100.py`,
PID395058, is queued in status `waiting_for_original32B`. Its src-v1 bundle
was deployed and it starts serial-v1 only after original32B DONE, oldPID394220
exits, and free memory≥26GiB GPU0/34GiB GPU1. It uses the frozen step256 mapper,
original dev2factsets/bucket×8questions, all serial ablations, profiling,
2K/4K/8K diagnostics and fresh final64cases/bucket. Source/mapperGPU0,targetGPU1.
Do not duplicate this supervisor or launch another benchmark concurrently.
New code went through14focusedtests and Ruff. Original32B lastcheck5560/6144
heldoutrows, no error; inspect live status rather than this stale count.

Layer pipeline now has actual HF decoder loops and CUDA events/stream handling,
FP32/TF32 group2/group8 candidates and a standalone runner. Independent review
found prefix-KV cross-stream lifetime and final-timing/control issues; runtime
agent is fixing them before deployment. It is NOT yet deployed or queued.

Original32B completed and results were independently validated/delivered.
H100 serial-v1 started PID395198 at1790910302 under supervisor395058 after
safe admission. Inspect serial-v1/events.jsonl and log for progress. It uses
the original14B best checkpoint; no private artifact was moved betweenhosts.
GH200 receiver-v3 code/supervisor uploaded and launched, adding static_reuse,
compilation counters and separateprocesses per method on one1025-token case.
Inspect receiver-status.json and receiver-supervisor-v3.log; v2 remains intact.

## Latest verified state (2026-10-02, after receiver-v3)

Original14B and32B experiments are COMPLETE, independently validated and
reported; their raw evidence and32B audit are in the original continuation.
Do not rerun either original campaign.

GH200 receiver-v3 completed all five processes, exit0. Raw rows, summaries,
logs and traces retrieved under `remote-evidence/gh200/receiver-*-v3`.
`validate_receiver_v3.py` independently recomputes all medians, top1 parity,
compilation-counter deltas and stable cache storage; audit saved as
`independent-receiver-v3-validation.json` (passed).
On the same fixed development prompt (1025prefix +20question tokens,5repeats):
eager static_reuse suffix38.119ms; compiled static_reuse16.290ms.
Compiled dynamic suffix19.652ms. Both compiled runs had zero timed
compilations and no fallback warning; static_reuse retained buffer addresses
while resetting/refilling prefix contents on every request. Native compiled
fullforward~60.8ms. Fresh-object compiled static still hit recompile_limit8;
its~4768ms suffix median is NOT a qualified steady-state measurement.
Top1 matched throughout; BF16 logit differences exist. This is one-prompt
receiver-only evidence, not transferred-cache quality or full-path speedup.
User was told the38.1→16.3ms result with this limitation.

H100 serial-v1 remains active PID395198 (supervisor395058). Last verified
stage: development `compile_optimized_tf32`, started1790910726.6929.
Do not launch duplicate serial jobs or inspect final outcomes to retune.

Pipeline code final review found and fixed a CUDA lifetime bug: retain and
record_stream the actual tensors RETURNED by DynamicCache.update, since HF
allocates fresh cat outputs. A regression asserts their storage identity.
Parent reran focused tests:16passed,1CUDA-onlyskip. Agent broader54passed,
2skips. This is not yet a real-GPU pipeline correctness certificate.
Frozen38-file `pipeline-v1.tar.gz` + `pipeline-v1-manifest.json` deployed to
H100 `pipeline-src-v1`; every remote hash verified before launch.
Supervisor `/home/ubuntu/cross-family-speed-20261002/supervise_pipeline_v1.py`
PID396011 is VERIFIED `waiting_for_serial` at1790910770. It waits for
serial-v1 DONE and exclusive h100.lock plus26/34GiB free admission, then
starts pipeline-v1 on source/mapperGPU0 and receiverGPU1. It never stops
another service. Child inherits GPU lock so supervisor death cannot allow
another lock-respecting campaign to overlap it.
Inspect `pipeline-status.json`, `pipeline-v1.log`, `pipeline-v1.exit.json`
and `pipeline-supervisor-v1-FAILED.json`. Preserve failures in place; use
a new source/output/supervisor version for repairs. Do not bypass memory
admission or the checkpoint transfer rejection.

Pipeline trial evaluates manual synchronous parity and group2/group8 with
FP32/TF32, selects only exact development-token/EOS finite candidates,
profiles actual CUDA interval overlap, then evaluates the frozen448cases
through8192tokens with original_serial/native/pipeline balanced triples,
3timingrepeats and wrong-source/source-zero controls. Final quality counts
unique cases (repeat0), and per-length serial parity must be inspected.

Next: monitor serial completion/failure and pipeline admission; retrieve raw
rows and independently validate totals, controls, checkpoint SHA and paired
timings. Receiver compilation is not yet integrated into the full translated
pipeline; compare an equivalently optimized native baseline before any
deployment-speed claim. GH200 receiver-only measurements must not be directly
combined with H100 stage medians. Existing10minute heartbeat remains ACTIVE
for these pending experiments and must not be paused yet.

## Recovery v3 queued after 03:24 UTC heartbeat

serial-v1 completed all development/profile/suffix/length stages but FAILED
before any final outputs at1790910816: `validate_disjoint_final_cases` rejected
the deliberately repeated base facts across context-length buckets. Its
supervisor and pipeline-v1 supervisor both exited; their old status JSON
files are stale (`running`/`waiting_for_serial`). Read FAILED/exit evidence,
not those stale status strings. No final outcomes were produced or used.

Independent evaluator retrieved small serial-v1 raw artifacts under
`remote-evidence/h100/serial-v1/`; `independent-validation.json` reproduces
selection and diagnostics. All11 variants matched original generated tokens
and EOS on64 development questions, all64correct. Frozen winner:
`optimized_bf16`, median mapped63.564ms vs original72.518ms across192timings.
Nearest competitor compile_optimized_tf32 was64.318ms; sequential variant
blocks and the small margin do not establish robust superiority of one winner.
selection.json SHA256:
`e7b5262a34ed27e090b6e9aa75a11bf5de36e2da78ef08741529067f4a244a0d`.
Long-context DEVELOPMENT diagnostics used only2uniquecases/length,3timingreps:
2048 optimized141.10ms/native121.84ms/original177.77ms;
4096 optimized256.25ms/native243.18ms/original334.50ms;
8192 optimized571.06ms/native517.24ms/original724.92ms.
All2/2correct but far too small for heldout/general-language claims. This
shows20–23% implementation improvement over original translation while still
slower than native Qwen. User was told the qualified development finding.

Runtime validator repair accepts the same directional original/swapped pair
across different buckets, while still rejecting within-bucket duplicates,
changed/reversed pairs, duplicate IDs, and any identity from historical
train/dev/test/warmup. Frozen final-cases.json remains unchanged (SHA8dfc00ea…).
Parent reran15focusedtests, allpassed, and remote CPU preflight admits all448
rows with the original protocol. Only validator and tests changed from the
reviewed pipeline source; no mapper/evaluator/selection/inference math changed.

Recovery src-v2 had a CPU-only packaging failure before any GPU launch:
the subset bundle accidentally included the full repo package initializer,
which imports absent artifacts.py. Preserve src-v2 and
recovery-v2-cpu-preflight-FAILED.json. Successor src-v3 restores the SAME empty
standalone __init__.py files used by successful original src-v1. All38remote
file hashes plus both entry-point imports and full final-manifest admission
passed in CPU-only `recovery-v3-cpu-preflight.json`. No v2supervisor was started.

AUTHORITATIVE ACTIVE SUCCESSOR:
H100 `/home/ubuntu/cross-family-speed-20261002/supervise_recovery_v3.py`,
supervisor PID397448. Verified status at1790911728:
`waiting_for_gpu_admission`, next `serial-final-v3`.
Another task's Phi→Granite pilot PID396789 appeared onGPU1 after our original
serial-v1 exited. It is unrelated and MUST NOT be stopped or overlapped.
Ultravox service PID68068 remains preserved. Recovery waits for noGPUcompute
PIDs except68068, memory≥26/34GiB, and shared h100.lock before EACH stage.
It does not treat~648MiB use by396789 as permission to overlap experiments.

Sequence: `serial-final-v3` uses --stage final --selected-variant optimized_bf16
with the existing frozen selection/checkpoint/448rowmanifest; after DONE/exit0,
`pipeline-v3` runs its development selection/profile/final. Both use src-v3,
new output directories and the same original best.pt. No development rerun or
retuning is authorized by this repair. Both child stages inherit the shared
GPU lock. Supervisor has24hour admission deadline and will preserve failures.

Inspect `recovery-v3-status.json`, `recovery-v3-supervisor.log`,
`recovery-v3-FAILED.json`, `serial-final-v3*`, `pipeline-v3*` as they appear.
Do not relaunch the superseded v1/v2 supervisors. Existing heartbeat remains
ACTIVE. After completed results, retrieve rows and validate independently;
64basefactsets are reused at7lengths, so448rows are not448independentfactsets.

Prepared `validate_serial_final.py` for the eventual completed serial-final-v3
retrieval. Run locally with `--result-dir <retrieved-serial-final-v3>`; it
defaults to the frozen finalmanifest and local original14B protocol, requires
DONE/noFAILED, recomputes quality/control/perbucket metrics and3repeat paired
timing, checks raw tokens/EOS/finite values and hashes, and compares summaries.
It distinguishes `validation_passed` (sound data/recomputation) from
`quality_acceptance_passed` (quality/control thresholds). A valid negative
experiment must be reported honestly, not retrained or treated as corrupted.
Synthetic448-case audit plus missingDONE/warmupleak/lowquality sanity checks
passed; parent verified partial serial-v1 is rejected and compiled the script.
Still no final GPU outcomes have been inspected.

Heartbeat06:00UTC: unrelated PID396789 has exited. Recovery397448 safely
admitted serial-final-v3 at1790919098.5869; child416859 is active, noFAILED
orDONE. Original quality448/448 and timing2688/2688 raw rows; selected
optimized_bf16 quality3584/3584 and timing769/2688 as of06:00:50UTC. Counts
only inspected, no partial scores. Ultravox68068 preserved; no unexpected
GPU PID at admission. Pipeline-v3 remains automatically sequenced afterward.

## Serial final complete and independently validated (06:11 UTC heartbeat)

serial-final-v3 exited0 at1790921292.6228, DONE present. Completed raw JSON/
JSONL and log retrieved to `remote-evidence/h100/serial-final-v3`, remote/local
SHA256s matched. `validate_serial_final.py` succeeded: validation_passed=true,
quality_acceptance_passed=true, reported summary exactly matches independent
recomputation. Details: `independent-validation.json` and compact companion.
Parent inspected audit and independently recounted mapped raw correctness.

Same frozen step256 checkpoint, selected optimized_bf16: original and optimized
mapped each446/448correct (99.5536%); native448/448. At128 both mapped62/64,
all remaining256–8192 lengths64/64. These are64new basefactsets, one question
each, reused at7lengths; NOT448independentfactsets or general-language evidence.
No training occurred, and historical94.5% must not be presented as improving
to99.55%: these are different testsets; both implementations score99.55% here.

Perlength median native / original mapped / optimized mapped first-logit ms:
128:29.42/63.97/60.52;256:29.22/65.53/61.46;512:38.83/73.89/65.36;
1024:66.36/102.41/84.42;2048:122.55/169.63/130.73;
4096:244.39/327.85/249.08;8192:518.61/728.04/572.77.
Within each variant, native/mapped alternated over3repetitions,1344pairs.
Optimized translated path remains slower than native at EVERY length;
paired overhead+105.35/+110.31/+68.27/+27.25/+6.75/+1.91/+10.50%.
Relative to original translation median, optimized reductions are
5.39/6.21/11.54/17.56/22.93/24.03/21.33%. Preserve the distinction between
ratios of medians and medians of per-pair ratios (compact audit has both).
Controls: native/split exact, wrong-source437/448 counterfactualcorrect,
wrong-native448/448, source-zero0/448, target-zero0/448, no-context28/448.
All global/perbucket quality/control gates pass.

User received a concise completion update:446/448unchanged;4K249ms vs328ms
original translation and244ms native; pipeline still running. Do not repeat
this on unchanged heartbeats. This benchmark uses BF16 PyTorch SDPA models;
compiled receiver evidence remains a separate GH200 microbenchmark. No full
deployment-speed or general-capability win has been established.

Pipeline-v3 safely started as PID417269 at1790921292.6777 under supervisor
397448, unexpectedGPU PIDs=[] at admission; onlyUltravox68068 preserved.
By06:11 its development completed1344rows and selected group8_tf32; profile
and finalmanifest exist, noFAILED. Final runner buffers rows until completion,
so missing final/rows.jsonl while process is alive is expected. Never start
a duplicate based on that missing file. Runtime agent is independently auditing
completed dev/profile artifacts; no partial final outcomes inspected.

## Pipeline development diagnosis, v4 queue, and v3 memory failure

Completed pipeline-v3 development independently validated: group8_tf32 selected
at82.124ms, all64development questions correct and exact generated tokens/EOS
vs original serial. Overall11.02%slower than FP32 serial and118.27%slower native.
Trace showed zero GPU0/GPU1 interval overlap for the profiled request. The
single host loop submitted receiver work before the next source group; per-layer
P2P copies ran on the source default stream. Profiling used record_shapes=True,
so trace overhead limits extrapolation to unprofiled performance.

A reviewed v4 fix was frozen BEFORE any predecessor final outcomes: source-group
lookahead, batched P2P copies with separate source-copy/destination-transfer
streams, explicit lifetime/events, matched mapper-only TF32 serial reference,
and record_shapes=False trace with case/token metadata. Local tests20passed,
1CUDA-onlyskip; broader43passed2skips, Ruff/Pyright clean; independent review
no blockers. Immutable deploy-v4.tar.gz/manifest and remote src-v4 contain38
hash-verified files, empty package initializers; CPU preflight passed448cases.
Supervisor417739 queued v4 behind v3; no GPU child started.

pipeline-v3 then FAILED at1790922349.8924 during final original_serial mapper
residual:2.50GiB requested onGPU0,2.44GiBfree,35.12GiBPyTorchallocated,
1.17GiBreserved-unused, preserved Ultravox68068 using39.68GiB. Child417269
exited1 at1790922350.7954. Final rows were buffered and no final score artifact
was written; no partial final outcomes used for tuning. Failed source/output
remain intact. Raw FAILED and final manifest retrieved; supervisor/error hashes
and contents saved in remote-evidence/h100/pipeline-v3-failure-and-v4-stop.json.

v4 supervisor correctly STOPPED at1790922379.9360 on predecessor FAILED;
its status/error/protocol are preserved. src-v4 is deployed but UNRUN. Neither
supervisor nor child is alive; only existing service68068 was using GPUs at
inspection1790922474. Do not restart v3/v4 or mistake stale states for active.

Root and runtime/evaluation agents are preparing a new v5 memory repair.
Independent inspection identifies completed async request buffers retained in
pipeline._inflight across native/serial comparison arms even after harness
synchronization; next pipeline call is the only retirement point. This is an
avoidable combined memory peak, unlike successful standalone serial-final-v3.
Fix must retire only completed GPU work, retain proper cross-stream lifetime,
preserve all frozen data/checkpoint/selection rules, and use new src/output.
No new v5 GPU run has been launched yet. Heartbeat remains ACTIVE.

## Authoritative successor v5 launched

New immutable remote source `src-v5` retires only event-complete `_inflight`
buffers after benchmark synchronization and before the next comparison arm.
Retirement is outside both first-forward and completion timing boundaries.
Warmup/profile also release completed buffers. No inference math, precision,
checkpoint, final manifest, or selection rule changed from reviewed v4.
Parent reviewed the v4-to-v5 diff: exactly runtime module, runner, and two tests.
Parent focused tests: 23 passed, 1 CUDA-only skipped. Runtime broader checks:
46 passed, 2 CUDA-only skips, Ruff/Pyright clean. Independent reviewer found no
blocker. All 38 remote hashes and CPU-only imports/frozen448cases passed.
Bundle deploy-v5.tar.gz SHA256:
`5cddeeb1cf739c51a2da3efe1e350c531d16f5da4b17b8877646ca064349a187`.

Root added `pipeline_memory_preflight_v5.py`: one original development factset
extended to8192tokens, all4pipeline candidates rotated with original_serial,
serial_tf32, native, and source-zero. Checks finite logits, exact nonzero
mapped/serial generated-token+EOS parity, and no retained completed requests;
records per-arm peak/live GPU memory. It never reads final outcomes or selects
on the extended case. A failure stops the queue and preserves evidence.

Supervisor `supervise_pipeline_recovery_v5.py` PID419125 launched at
1790922687.8843. Sequence: `pipeline-memory-v5`, then `pipeline-v5 --stage all`
ONLY on memory preflight DONE/exit0. It verifies exact inspected v3 FAILED
hash+exit, original frozen data and serial screening selection, retains shared
h100.lock and child lock inheritance, allows only preserved68068 compute PID,
and requires26/34GiB free before each process. No predecessor rerun, no service
stopped, no checkpoint copied. Inspect pipeline-recovery-v5-status.json,
pipeline-recovery-v5-FAILED.json, pipeline-memory-v5 and pipeline-v5 logs/results.
Do not relaunch v3/v4 or start another v5 while this supervisor is alive.

Independent final pipeline validator is being prepared as
`validate_pipeline_final.py`; require DONE/noFAILED and recompute unique-case
quality and balanced paired timing. Actual v5 GPU memory/overlap and final
quality/performance remain unverified until artifacts complete. Heartbeat ACTIVE.

v5 GPU memory preflight PASSED:24/24 arms completed, child419130 exit0 at
1790922722.1839. Parent retrieved raw rows and independently verified finite
logits, zero retained completed requests after EVERY arm, and exact generated
tokens/EOS across ALL nonzero arms including native. Largest allocated memory
31.051GiB GPU0 /33.209GiB GPU1; original serial31.051/30.673GiB. Frozen step256
hash matches. Evidence: remote-evidence/h100/pipeline-memory-v5/independent-validation.json.
This is one8K development factset and memory/correctness validation, not final
quality or a performance claim.

Full `pipeline-v5` automatically admitted and started PID419166 at
1790922722.2400, supervisor419125. It is ACTIVE; preserve it. Dev selection,
low-overhead trace and frozen448case final remain pending. No separate v4
GPU run occurred. User notified of memory repair and full evaluation start.

Pipeline-v5 development completed1536rows and selectedgroup8_tf32 on its own
original-development split. Selection retrieved/frozen before final completion
in pipeline-v5-frozen-selection-record.json (SHAc36a5aa5f2a1817b2488728f8c2debfbe691f42af1ab57431b8124a2dc4d7aae).
Current-run selection must be recomputed from its OWN dev rows; never force
v3 selection merely because that predecessor selected the same candidate.
V5 low-overhead trace reports420.44us overlap on1025target prefix+19question
tokens; independent raw trace audit is underway. Raw development/config/selection
retrieved, no final outcomes inspected. Full evaluation remains active.

V5 development/trace independent audit completed:
`pipeline-v5/development/independent-development-validation.json`.
All1536rows=64cases×3repeats×8methods correct, finite and generated-token/EOS
exact vs original and matched serial. group8_tf32 selection reproduces, only
0.117ms median margin over group8_fp32. Selected paired first-forward deltas:
+4.616ms vs original_serial, +6.702ms vs matched serial_tf32, +40.858ms native.
At1024: -4.858ms vs original, but +7.296ms matched TF32 and +32.683ms native.
Raw trace independently gives420.440us activity overlap,417.560us kernel-kernel,
126 short episodes(max26.879us);1.96%of smaller-device active time and0.56%of
selected median request. Real overlap exists but has no meaningful measured
end-to-end benefit on development. No additional optimization is being launched;
finish current frozen final and report this valid negative outcome honestly.
No final outcomes inspected. Selected same checkpoint/config remains fixed.

Final pipeline validator is READY (validate_pipeline_final.py). Its default
recomputes THIS run's development winner from the frozen original dev manifest:
2basecases/bucket,64expanded question IDs,8methods,3repetitions, exact bucket/
rotation coverage, finite logits, exact token/EOS eligibility and median rule.
No default v3-selection dependency remains. It binds final quality/timing to
that selected candidate and frozen checkpoint/data, audits unique-case controls
and3repeatpaired latencies, and distinguishes valid negative acceptance.
Real v5 development passed this checker. Regression selectinggroup2_fp32 (not
v3's winner) passes; removing a whole dev case fails with24missing rows.
Parent reran full valid fixture, failed-v3 rejection and partial-v5 missingDONE
rejection; recorded pipeline-validator-parent-checks.json. Agent Ruff/Pyright
and compile checks passed. Do not run full final audit until DONE exists.

Latest remote check1790923115.2731: supervisor state running, child419166 active,
noDONE/noFAILED; GPUcompute PIDs are exactly68068 and419166. Remote dev rows,
summary, selection and trace SHA256s match retrieved local copies. No final
outcomes inspected. Preserve current experiment. Retrieve final small JSON/
JSONL and validate/report at the next completed heartbeat; don't duplicate it.

Heartbeat06:49UTC: pipeline-v5 PID419166 remains active (17m30s elapsed),
supervisor419125 running, noDONE/noFAILED. Only own419166 and preserved68068
use GPUs. Final raw rows/summary are not yet written, expected buffered behavior.
No partial scores inspected and no intervention/duplicate launch. Existing
heartbeat remains active for eventual completion and independent final audit.

Heartbeat06:59UTC: pipeline-v5 still active at28m01s elapsed, CPU106%,
GPU utilization8%/41%, free11.4/12.9GiB; only419166+preserved68068 present.
NoDONE/noFAILED; final output buffering continues. No partial scores inspected,
no duplicates or intervention. Wait for completed artifacts before final audit.

## All requested experiments complete and reported

pipeline-v5 finished at1790924590.2779 (07:03:10UTC), exit0/DONE, noFAILED.
Parent retrieved final6272raw rows, manifest, summary and DONE; all six local
artifact SHA256s/sizes match remote originals (pipeline-v5-remote-final-hashes.json).
validate_pipeline_final.py passed validation AND every quality/control gate;
reported summary exactly matches independent recomputation. A separate evaluator
spot-audited raw rows and frozen selection: no duplicate keys, same checkpoint
all6272rows, samegroup8_tf32configuration for quality/timing, exact mapped vs
both serial token/EOS behavior on all1344timing observations.

Fresh final mapped446/448, original_serial446/448, serial_tf32446/448,
native448/448. Each mapped arm62/64at128,64/64at all256–8192buckets.
Wrong-source437/448 counterfactual correct; source-zero0/448. These are64new
factsets reused across7lengths; synthetic recall only, >1K extrapolation.

Median native / original FP32 serial / matched TF32 serial / pipeline ms:
128:39.36/83.12/83.03/87.67;256:38.84/83.38/83.34/88.19;
512:40.05/88.67/85.01/90.09;1024:67.31/114.01/102.27/110.37;
2048:123.37/181.81/158.37/159.75;4096:245.25/341.81/292.20/312.96;
8192:519.91/779.81/640.89/709.18.
Paired pipeline overhead vs same-precision TF32 serial by length:
5.53/5.84/5.98/8.02/0.99/7.15/10.51%; slower at EVERY length. Overall paired
median+6.2206ms/+6.2190%. Pipelining does not improve latency. Long-context
improvement vs original FP32 serial combines precision and scheduling and
must not be described as pure pipeline speedup. Native beats all these arms.

Consolidated results written to RESULTS.md; compact final audit is
pipeline-v5-final-compact.json, independent secondary check is
pipeline-v5-independent-spot-audit.json. Best earlier optimized BF16 serial
remains249.08ms vs its paired native244.39ms at4K (1.91%paired overhead),
compared to original327.85ms in that separate run. Do not combine timings
across serial/pipeline runs into a paired comparison. GH200 compilation result
remains receiver-only, not a validated integrated transfer optimization.

User notified final run complete, validation passed, quality preserved and
negative timing outcome; final concise response links RESULTS.md. Original14B,
original32B, precision/alignment/cache/metadata ablations, receiver compilation,
layer pipelining, and length comparisons are all handled. No further GPU job
launched; existing Ultravox68068 preserved. Heartbeat automation
finish-llama-to-qwen-scaling-runs was updated through the app to PAUSED with
all other saved fields preserved. No requested experiment work remains pending.
